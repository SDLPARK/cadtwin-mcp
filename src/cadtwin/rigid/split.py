"""Cut a CAD leaf into pieces, only after the user's yes (contract ``splits``)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from ..jsonio import canonical, empty_dir, read_json, sha256_file, write_json
from ..provenance import provenance

REST = "rest"
METHODS = ("planes", "solids", "pieces")
INSIDE = 0.995
COLORS = ("#2563eb", "#ea580c", "#16a34a", "#9333ea", "#0891b2", "#ca8a04")
UP = {"+X": [1, 0, 0], "-X": [-1, 0, 0], "+Y": [0, 1, 0], "-Y": [0, -1, 0], "+Z": [0, 0, 1], "-Z": [0, 0, -1]}
STATUS_ID = re.compile(r"^splits\[(.*)\]\.status$")


def region_errors(region) -> list[str]:
    if not isinstance(region, list) or not region:
        return ["region must be a non-empty list of half-spaces {point_m, normal}"]
    errors = []
    for k, half in enumerate(region):
        try:
            values = np.asarray([half["point_m"], half["normal"]], float)
            assert values.shape == (2, 3) and np.isfinite(values).all() and np.linalg.norm(values[1]) > 1e-12
        except (TypeError, KeyError, ValueError, AssertionError):
            errors.append(f"region[{k}] needs point_m and a non-zero normal, three finite numbers each")
    return errors


def method_errors(row: dict) -> list[str]:
    method = row.get("method", "planes")
    if method not in METHODS:
        return [f"method must be one of {METHODS}"]
    if method == "planes":
        return region_errors(row.get("region"))
    if method == "solids":
        solids = row.get("solids")
        ok = isinstance(solids, list) and solids and all(isinstance(k, int) and k > 0 for k in solids)
        return [] if ok else ["solids must list the leaf's solids for the piece, 1-based in part_step order"]
    path = Path(str(row.get("step_path") or ""))
    if not (path.is_absolute() and path.is_file()):
        return ["step_path must be the absolute path of a STEP file with the piece, cut from part_step's file"]
    actual = sha256_file(path)
    return [] if row.get("step_sha256") == actual else [f"step_sha256 must be the file's SHA-256 ({actual})"]


def definition(row: dict | None) -> str | None:
    if row is None:
        return None
    method = row.get("method", "planes")
    if method == "planes":
        return canonical({"select": row.get("select"), "region": row.get("region")})
    if method == "solids":
        return canonical({"select": row.get("select"), "method": method, "solids": row.get("solids")})
    return canonical({"select": row.get("select"), "method": method, "step_sha256": row.get("step_sha256")})


def approvals(contract_path: Path) -> dict[str, dict]:
    from .contract import history_paths

    history, log = history_paths(contract_path)
    found: dict[str, dict] = {}
    for line in log.read_text(encoding="utf-8").splitlines() if log.is_file() else []:
        entry = json.loads(line)
        for q in entry["questions"] if entry["actor"] == "human" else []:
            name = (STATUS_ID.match(str(q.get("id"))) or [None, None])[1]
            if name is None or q.get("status") != "applied":
                continue
            found.pop(name, None)
            if q.get("answer") == "yes":
                rows = read_json(history / f"v{entry['version']:03d}.json").get("splits") or []
                found[name] = {
                    "question_id": q["id"],
                    "version": entry["version"],
                    "time": entry["time"],
                    "text": q.get("text") or "yes",
                    "definition": definition(next((r for r in rows if r.get("name") == name), None)),
                }
    return found


def _volume(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return props.Mass()


def _half_box(point, normal, reach):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    u = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    u /= np.linalg.norm(u)
    corner = point - reach * (u + np.cross(normal, u))
    return BRepPrimAPI_MakeBox(
        gp_Ax2(gp_Pnt(*corner), gp_Dir(*normal), gp_Dir(*u)), 2 * reach, 2 * reach, reach
    ).Shape()


def _compound(shapes):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    compound, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(compound)
    for shape in shapes:
        builder.Add(compound, shape)
    return compound


def _scaled(shape, factor: float):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Pnt, gp_Trsf

    transform = gp_Trsf()
    transform.SetScale(gp_Pnt(0, 0, 0), factor)
    return BRepBuilderAPI_Transform(shape, transform, True).Shape()


def read_step_m(path: Path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader

    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError(f"STEP read failed: {path}")
    return _scaled(reader.OneShape(), 0.001)


def write_step_mm(shape, path: Path) -> Path:
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    writer = STEPControl_Writer()
    if writer.Transfer(_scaled(shape, 1000.0), STEPControl_AsIs) != IFSelect_RetDone or \
            writer.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"STEP write failed: {path}")
    return path


def cylinders(shape, limit: int = 24) -> list[dict]:
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopoDS import TopoDS

    from .inventory import _subshapes, bbox

    found: dict[tuple, dict] = {}
    for face in _subshapes(shape, TopAbs_FACE):
        surface = BRepAdaptor_Surface(TopoDS.Face_s(face))
        if surface.GetType() != GeomAbs_Cylinder:
            continue
        axis = surface.Cylinder().Axis()
        d = np.array([axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z()])
        d = d if d[np.argmax(np.abs(d))] > 0 else -d
        o = np.array([axis.Location().X(), axis.Location().Y(), axis.Location().Z()]) * 1000
        foot = o - (o @ d) * d
        box = bbox(face)
        span = [float(np.array(box[k]) * 1000 @ d) for k in ("min", "max")]
        key = (round(surface.Cylinder().Radius() * 1000, 3), *np.round(d, 4), *np.round(foot, 2))
        row = found.setdefault(key, {"radius_mm": key[0], "axis": np.round(d, 4).tolist(),
                                     "point_mm": np.round(foot, 2).tolist(), "along_axis_mm": [min(span), max(span)]})
        row["along_axis_mm"] = [round(min(row["along_axis_mm"][0], *span), 3),
                                round(max(row["along_axis_mm"][1], *span), 3)]
    return sorted(found.values(), key=lambda r: r["along_axis_mm"][0] - r["along_axis_mm"][1])[:limit]


def part_step(inventory_path: Path, leaf: str, output_path: Path) -> dict:
    from OCP.TopAbs import TopAbs_SOLID

    from .geometry import _read_brep
    from .inventory import _subshapes, bbox
    from .select import Index

    inventory_path, output_path = Path(inventory_path), Path(output_path)
    inventory = read_json(inventory_path)
    index = Index(inventory)
    found = {leaf} if leaf in index.occurrences else set(index.match_path(leaf).leaves)
    if len(found) != 1 or index.occurrences[next(iter(found))]["is_assembly"]:
        raise ValueError(f"{leaf!r} must name exactly one leaf")
    occurrence = index.occurrences[next(iter(found))]
    part = next(p for p in inventory["parts"] if p["part_id"] == occurrence["part_id"])
    if output_path.suffix.lower() not in (".step", ".stp") or output_path.exists():
        raise ValueError("output_path must be a new .step or .stp file")
    shape = _read_brep(inventory_path.parent / "shapes" / part["brep_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_step_mm(shape, output_path)

    def mm(box):
        return {k: np.round(np.array(box[k]) * 1000, 3).tolist() for k in ("min", "max")}

    return {"step_path": str(output_path), "leaf": occurrence["occurrence_id"], "unit": "mm",
            "frame": "the leaf's part frame; pieces cut from this file must stay in it",
            "volume_mm3": round(_volume(shape) * 1e9, 3), "bbox_mm": mm(part["bbox_local_m"]),
            "solids": [{"index": k, "volume_mm3": round(_volume(s) * 1e9, 3), "bbox_mm": mm(bbox(s))}
                       for k, s in enumerate(_subshapes(shape, TopAbs_SOLID), 1)],
            "cylinders": cylinders(shape)}


def _body(split: dict, shape, left, linear, shift, low, high, size):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.TopAbs import TopAbs_SOLID

    from .inventory import _subshapes

    method = split.get("method", "planes")
    if method == "solids":
        solids = _subshapes(shape, TopAbs_SOLID)
        if max(split["solids"]) > len(solids):
            raise ValueError(f"split '{split['name']}' names solid {max(split['solids'])}; the leaf has {len(solids)}")
        return _compound([solids[k - 1] for k in split["solids"]])
    if method == "pieces":
        piece = read_step_m(Path(split["step"]))
        inside = _volume(BRepAlgoAPI_Common(left, piece).Shape()) / max(_volume(piece), 1e-30)
        if inside < INSIDE:
            raise ValueError(f"only {inside:.1%} of piece '{split['name']}' lies in what is left of the part "
                             "(another frame or unit, or it overlaps an earlier piece)")
        return piece
    region = None
    for half in split["region"]:
        point = np.linalg.solve(linear, np.asarray(half["point_m"], float) - shift)
        normal = linear.T @ np.asarray(half["normal"], float)
        inside = _half_box(point, normal / np.linalg.norm(normal), 4 * (size + np.linalg.norm(point - (low + high) / 2)))
        region = inside if region is None else BRepAlgoAPI_Common(region, inside).Shape()
    return region


def cut(request: dict) -> dict:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_SOLID

    from .geometry import _faces_arrays, _read_brep
    from .inventory import _counts, _subshapes, _write_brep, bbox, matrix_location

    shape, matrix = _read_brep(Path(request["brep"])), np.asarray(request["world_matrix"], float)
    total = _volume(shape)
    if not total > 0:
        raise ValueError("the part has no closed volume and cannot be cut")
    box = bbox(shape)
    low, high = np.asarray(box["min"]), np.asarray(box["max"])
    size, linear, shift = float(np.linalg.norm(high - low)), matrix[:3, :3], matrix[:3, 3]
    methods = {s.get("method", "planes") for s in request["splits"]}
    if "solids" in methods and len(methods) > 1:
        raise ValueError("splits of one leaf by solids cannot be mixed with other methods")
    left, named, used = shape, [], set()
    for split in request["splits"]:
        body = _body(split, shape, left, linear, shift, low, high, size)
        if "solids" in methods:
            if used & set(split["solids"]):
                raise ValueError(f"split '{split['name']}' takes a solid of an earlier split")
            used |= set(split["solids"])
            named.append((split["name"], body))
            continue
        named.append((split["name"], BRepAlgoAPI_Common(left, body).Shape()))
        left = BRepAlgoAPI_Cut(left, body).Shape()
    if "solids" in methods:
        left = _compound([s for k, s in enumerate(_subshapes(shape, TopAbs_SOLID), 1) if k not in used])
    named.append((REST, left))
    pieces, place = [], matrix_location(matrix.tolist())
    for name, piece in named:
        volume = _volume(piece)
        if not (_subshapes(piece, TopAbs_SOLID) and volume > 0):
            raise ValueError(
                "the regions take the whole part"
                if name == REST
                else f"the region of split '{name}' does not reach the part"
            )
        row = {
            "name": name,
            "volume_m3": volume,
            "valid": bool(BRepCheck_Analyzer(piece).IsValid()),
            "bbox_world_m": bbox(piece.Moved(place)),
        }
        if request["mode"] == "preview":
            BRepMesh_IncrementalMesh(piece, max(size * 0.002, 1e-5), False, 0.35, True).Perform()
            vertices, triangles, _ = _faces_arrays(piece)
            row["mesh"] = [
                np.round((vertices @ linear.T + shift) * 1000, 2).ravel().tolist(),
                triangles.ravel().tolist(),
            ]
        else:
            row.update(
                _write_brep(piece, Path(request["out_dir"]) / f"{request['prefix']}_{name}.brep"),
                counts=_counts(piece),
                bbox_local_m=bbox(piece),
            )
        pieces.append(row)
    kept = sum(p["volume_m3"] for p in pieces) / total
    if abs(kept - 1) > 1e-3:
        raise ValueError(f"the pieces do not add up to the part (volume kept {kept:.6f})")
    result = {"volume_kept": kept, "pieces": pieces}
    if request["mode"] == "cut":
        result["step"] = _write_step(
            named, place, Path(request["out_dir"]).parent / f"{request['prefix']}.step"
        )
    return result


def _write_step(named, place, path: Path) -> str:
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_AsIs
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    XCAFDoc_DocumentTool.SetLengthUnit_s(doc, 1.0)
    root = tool.NewShape()
    TDataStd_Name.Set_s(root, TCollection_ExtendedString(path.stem))
    for name, piece in named:
        label = tool.AddShape(piece, False)
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(name))
        tool.AddComponent(root, label, place)
    tool.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    if not (writer.Transfer(doc, STEPControl_AsIs) and writer.Write(str(path)) == IFSelect_RetDone):
        raise RuntimeError(f"STEP write failed: {path}")
    return str(path)


def _run(request: dict, work: Path) -> dict:
    path, answer = write_json(work / "request.json", request), work / "result.json"
    answer.unlink(missing_ok=True)
    timeout = float(os.environ.get("CADTWIN_SPLIT_TIMEOUT_S", "600"))
    try:
        done = subprocess.run(
            [sys.executable, "-m", "cadtwin.rigid.split", str(path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"cutting took longer than {timeout:g} s (CADTWIN_SPLIT_TIMEOUT_S)") from exc
    if not answer.is_file():
        raise ValueError(
            "the cut process stopped: " + (done.stderr.strip().splitlines() or ["no output"])[-1]
        )
    result = read_json(answer)
    if "error" in result:
        raise ValueError(result["error"])
    return result


def _request(inventory: dict, inventory_path: Path, leaf: str, splits: list, rows: dict) -> dict:
    occurrence = next(o for o in inventory["occurrences"] if o["occurrence_id"] == leaf)
    part = next(p for p in inventory["parts"] if p["part_id"] == occurrence["part_id"])
    return {
        "brep": str(Path(inventory_path).parent / "shapes" / part["brep_path"]),
        "world_matrix": occurrence["world_matrix"],
        "splits": [{"name": s.name, "method": rows[s.name].get("method", "planes"), "region": rows[s.name].get("region"),
                    "solids": rows[s.name].get("solids"), "step": rows[s.name].get("step_path")} for s in splits],
    }


def _how(row: dict) -> str:
    method = row.get("method", "planes")
    if method == "solids":
        return f"its solids {row['solids']}"
    if method == "pieces":
        return f"cut with {row.get('cad_tool') or 'code'} ({Path(row['step_path']).name})"
    return "; ".join(f"normal {h['normal']} through {h['point_m']} m" for h in row["region"])


def _by_leaf(splits) -> dict:
    leaves: dict = {}
    for split in splits:
        leaves.setdefault(split.leaf, []).append(split)
    return leaves


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Split preview</title><style>
body{margin:0;display:flex;height:100vh;background:#fff;color:#101418;font:14px system-ui,sans-serif}
#view{flex:1;min-width:0}aside{width:320px;padding:16px;border-left:1px solid #e7e9ee;overflow:auto}
h1{font-size:17px;margin:0 0 8px}p{color:#5f6672}td{padding:4px;border-top:1px solid #e7e9ee}
i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:6px}
</style></head><body><div id="view"></div><aside><h1 id="t"></h1>
<p>Coloured pieces become parts of their own; grey is the rest. Normals point into each region.</p>
<table id="rows"></table><p id="regions" style="white-space:pre-line"></p></aside>
<script>__THREE__</script><script>__ORBIT__</script><script>
const D = __DATA__, view = document.getElementById("view");
document.getElementById("t").textContent = D.title;
document.getElementById("regions").textContent = D.regions.join("\\n");
const scene = new THREE.Scene(), box = new THREE.Box3();
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1));
for (const p of D.pieces) {
  const row = document.getElementById("rows").insertRow();
  row.insertCell().innerHTML = `<i style="background:${p.color}"></i>${p.name}`;
  row.insertCell().textContent = `${p.size} mm, ${p.cm3} cm3`;
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(p.mesh[0], 3));
  g.setIndex(p.mesh[1]);
  g.computeVertexNormals();
  const m = new THREE.Mesh(g, new THREE.MeshLambertMaterial({color: p.color, side: THREE.DoubleSide,
    transparent: p.rest, opacity: p.rest ? .45 : 1}));
  scene.add(m);
  box.expandByObject(m);
}
const c = box.getCenter(new THREE.Vector3()), r = box.getSize(new THREE.Vector3()).length() / 2 || 1;
const camera = new THREE.PerspectiveCamera(35, 1, r / 100, r * 100);
const renderer = new THREE.WebGLRenderer({antialias: true});
camera.up.set(...D.up);
const side = new THREE.Vector3(1, 1, 1).add(camera.up.clone().multiplyScalar(.3));
camera.position.copy(c).add(side.setLength(r * 3.2));
renderer.setPixelRatio(devicePixelRatio);
renderer.setClearColor(0xffffff);
view.appendChild(renderer.domElement);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.target.copy(c);
const fit = () => {
  renderer.setSize(view.clientWidth, view.clientHeight);
  camera.aspect = view.clientWidth / view.clientHeight;
  camera.updateProjectionMatrix();
};
addEventListener("resize", fit);
fit();
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
</script></body></html>"""


def previews(inventory_path: Path, doc: dict, plan, folder: Path, asked: list[str]) -> dict[str, dict]:
    inventory, assets = read_json(inventory_path), Path(__file__).with_name("review_assets")
    rows = {row.get("name"): row for row in doc.get("splits") or []}
    out = {}
    with tempfile.TemporaryDirectory() as work:
        for leaf, splits in _by_leaf(plan.splits).items():
            if not {s.name for s in splits} & set(asked):
                continue
            result = _run(
                {**_request(inventory, inventory_path, leaf, splits, rows), "mode": "preview"}, Path(work)
            )
            sizes = [
                np.subtract(p["bbox_world_m"]["max"], p["bbox_world_m"]["min"]) for p in result["pieces"]
            ]
            data = {
                "title": next(
                    o.get("product_name") or o["name"]
                    for o in inventory["occurrences"]
                    if o["occurrence_id"] == leaf
                ),
                "up": UP.get(plan.up_axis or "+Z"),
                "regions": [f"{s.name}: {_how(rows[s.name])}" for s in splits],
                "pieces": [
                    {
                        "name": p["name"],
                        "rest": p["name"] == REST,
                        "mesh": p["mesh"],
                        "color": "#9ca3af" if p["name"] == REST else COLORS[k % len(COLORS)],
                        "cm3": round(p["volume_m3"] * 1e6, 2),
                        "size": " x ".join(f"{v * 1000:.1f}" for v in s),
                    }
                    for k, (p, s) in enumerate(zip(result["pieces"], sizes, strict=True))
                ],
            }
            page = folder / f"split_{splits[0].name}.html"
            page.write_text(
                PAGE.replace("__THREE__", (assets / "three.min.js").read_text(encoding="utf-8"))
                .replace("__ORBIT__", (assets / "OrbitControls.js").read_text(encoding="utf-8"))
                .replace("__DATA__", json.dumps(data)),
                encoding="utf-8",
            )
            facts = [
                {
                    "name": p["name"],
                    "volume_m3": round(p["volume_m3"], 12),
                    "bbox_size_m": np.round(s, 6).tolist(),
                }
                for p, s in zip(result["pieces"], sizes, strict=True)
            ]
            out |= {
                s.name: {
                    "preview": str(page.resolve()),
                    "pieces": facts,
                    "volume_kept": round(result["volume_kept"], 9),
                }
                for s in splits
            }
    return out


def cut_inventory(
    inventory_path: Path, contract_path: Path, output_dir: Path, progress=lambda _: None
) -> dict:
    from .contract import ContractError, resolve_contract
    from .inventory import IDENTITY
    from .select import Index, identifier_for

    inventory_path, contract_path = Path(inventory_path).resolve(), Path(contract_path).resolve()
    inventory, doc = read_json(inventory_path), read_json(contract_path)
    if inventory.get("splits"):
        raise ValueError("this inventory is already cut; give its source inventory (split_from.path)")
    index = Index(inventory)
    plan = resolve_contract(doc, index, inventory["source"]["sha256"])
    if plan.errors:
        raise ContractError(plan.errors)
    yes, rows = approvals(contract_path), {row.get("name"): row for row in doc.get("splits") or []}
    waiting = [s.name for s in plan.splits if s.status != "confirmed"]
    chosen = [s for s in plan.splits if s.status == "confirmed"]
    refused = [
        f"split {s.name} is confirmed, but the user never answered yes to splits[{s.name}].status"
        for s in chosen
        if s.name not in yes
    ]
    refused += [
        f"split {s.name} changed after the user answered yes ({yes[s.name]['question_id']}); ask again"
        for s in chosen
        if s.name in yes and yes[s.name]["definition"] != s.definition
    ]
    if refused:
        raise ValueError("; ".join(refused))
    if not chosen:
        raise ValueError(
            "no split has the user's yes yet" + (f" (asked: {', '.join(waiting)})" if waiting else "")
        )

    output_dir = empty_dir(Path(output_dir).resolve())
    shapes = output_dir / "shapes"
    shapes.mkdir(parents=True, exist_ok=True)
    for part in inventory["parts"]:
        if part.get("brep_path"):
            source, target = inventory_path.parent / "shapes" / part["brep_path"], shapes / part["brep_path"]
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
    leaves = []
    with tempfile.TemporaryDirectory() as work:
        for number, (leaf, splits) in enumerate(_by_leaf(chosen).items(), 1):
            progress(f"cutting {leaf}")
            prefix = f"cut{number:03d}"
            result = _run(
                {
                    **_request(inventory, inventory_path, leaf, splits, rows),
                    "mode": "cut",
                    "out_dir": str(shapes),
                    "prefix": prefix,
                },
                Path(work),
            )
            occurrence = index.occurrences[leaf]
            occurrence.update(is_assembly=True, cut_into=[p["name"] for p in result["pieces"]])
            for p in result["pieces"]:
                part_id = f"{occurrence['part_id']}#{prefix}:{p['name']}"
                inventory["parts"].append(
                    {
                        "part_id": part_id,
                        "name": p["name"],
                        "is_assembly": False,
                        "error": None,
                        **{k: p[k] for k in ("brep_path", "brep_sha256", "counts", "bbox_local_m")},
                    }
                )
                inventory["occurrences"].append(
                    {
                        "occurrence_id": f"{leaf}/cut:{p['name']}",
                        "parent_id": leaf,
                        "part_id": part_id,
                        "name": p["name"],
                        "product_name": p["name"],
                        "instance_name": None,
                        "names_path": [*occurrence["names_path"], p["name"]],
                        "product_path": [*occurrence["product_path"], p["name"]],
                        "is_assembly": False,
                        "local_matrix": IDENTITY,
                        "world_matrix": occurrence["world_matrix"],
                        "error": None,
                        "bbox_world_m": p["bbox_world_m"],
                    }
                )
            leaves.append(
                {
                    "leaf": leaf,
                    "step": result["step"],
                    "volume_kept": result["volume_kept"],
                    "pieces": [{k: p[k] for k in ("name", "volume_m3", "valid")} for p in result["pieces"]],
                }
            )
    pieces = sum(len(c["pieces"]) for c in leaves)
    summary = inventory["summary"]
    summary.update(
        part_definitions=len(inventory["parts"]),
        occurrences=len(inventory["occurrences"]),
        leaf_occurrences=sum(not o["is_assembly"] for o in inventory["occurrences"]),
        leaf_part_definitions=summary.get("leaf_part_definitions", 0) + pieces,
        cut_pieces=pieces,
    )
    inventory["splits"] = [
        {
            **rows[s.name],
            "leaf": s.leaf,
            "definition": s.definition,
            "approved": {k: v for k, v in yes[s.name].items() if k != "definition"},
        }
        for s in chosen
    ]
    inventory["split_from"] = {
        "path": str(inventory_path),
        "sha256": sha256_file(inventory_path),
        "contract_sha256": sha256_file(contract_path),
    }
    inventory["limitations"].append(
        "Cut leaves: pieces cut where the user answered yes; the STEP file is unchanged."
    )
    inventory["provenance"] = provenance({"inventory": inventory_path, "contract": contract_path})
    path = write_json(output_dir / "inventory.json", inventory)
    index = Index(inventory)
    for leaf in leaves:
        for p in leaf["pieces"]:
            p["occurrence_id"] = f"{leaf['leaf']}/cut:{p['name']}"
            p["path"] = identifier_for(index, p["occurrence_id"])
    return {
        "inventory_path": str(path),
        "inventory_sha256": sha256_file(path),
        "cut": [s.name for s in chosen],
        "waiting": waiting,
        "leaves": leaves,
    }


def run_job(params: dict, progress) -> dict:
    if params.get("kind") == "part_step":
        return part_step(params["inventory_path"], params["leaf"], params["output_path"])
    return cut_inventory(params["inventory_path"], params["contract_path"], params["output_dir"], progress)


if __name__ == "__main__":
    request = Path(sys.argv[1])
    try:
        result = cut(read_json(request))
    except Exception as exc:  # noqa: BLE001
        result = {"error": f"{type(exc).__name__}: {exc}"}
    write_json(request.with_name("result.json"), result, indent=None)
