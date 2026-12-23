from __future__ import annotations

import base64
import html
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import trimesh

from ..jsonio import read_json
from .collision import corners
from .flexible import describe
from .removal import TOLERANCE, collision_files, removal_plans

ASSETS = Path(__file__).with_name("review_assets")
ASSET_FILES = ("three.min.js", "OrbitControls.js", "viewer.js", "LICENSE-three.txt")
VISUAL_BUDGET = 150_000
COLLISION_BUDGET = 80_000
SPACE_POINTS = 400
PREVIEW = {"revolute": math.radians(30), "continuous": math.pi, "prismatic": 0.05}


def _cluster(vertices: np.ndarray, faces: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    keys = np.floor(vertices / cell).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    counts = np.bincount(inverse)
    merged = np.zeros((len(counts), 3))
    np.add.at(merged, inverse, vertices)
    merged /= counts[:, None]
    faces = inverse[faces]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[keep]
    used, faces = np.unique(faces, return_inverse=True)
    return merged[used], faces.reshape(-1, 3)


def _decimate(vertices: np.ndarray, faces: np.ndarray, quota: int) -> tuple[np.ndarray, np.ndarray]:
    if len(faces) <= quota:
        return vertices, faces
    diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0))) or 1.0
    cell = diagonal / 3000
    while True:
        reduced, reduced_faces = _cluster(vertices, faces, cell)
        if len(reduced_faces) <= quota or cell > diagonal:
            return reduced, reduced_faces
        cell *= max(1.1, 1.05 * math.sqrt(len(reduced_faces) / quota))


def _b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def _mesh(vertices: np.ndarray, faces: np.ndarray) -> dict:
    small = len(vertices) < 65536
    return {"p": _b64(vertices.astype("<f4")), "i": _b64(faces.astype("<u2" if small else "<u4")),
            "it": "u16" if small else "u32", "n": int(len(faces))}


def _load_mesh(path: Path, origin: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.is_file():
        return None
    mesh = trimesh.load_mesh(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if not len(mesh.faces):
        return None
    return np.asarray(mesh.vertices, float) + origin, np.asarray(mesh.faces, np.int64)


def _evidence(rows) -> list[str]:
    return [" ".join(str(e[k]) for k in ("kind", "ref") if e.get(k)) + f": {e.get('text') or ''}"
            for e in rows or [] if isinstance(e, dict)]


def _joint(joint: dict, bodies: dict) -> dict:
    limits, values = joint.get("limits") or {}, joint.get("values") or {}
    lower, upper = limits.get("lower"), limits.get("upper")
    known = isinstance(lower, (int, float)) and isinstance(upper, (int, float)) and upper > lower
    ends = [values[k] for k in ("lower", "upper") if (values.get(k) or {}).get("status") == "assumed"]
    assumed = joint["type"] in ("revolute", "prismatic") and (not known or bool(ends))
    if joint["type"] == "continuous":
        lower, upper = -PREVIEW["continuous"], PREVIEW["continuous"]
    elif joint["type"] == "prismatic" and not known:
        lower, upper = 0.0, PREVIEW["prismatic"]
    elif not known:
        lower, upper = -PREVIEW["revolute"], PREVIEW["revolute"]
    origin = joint.get("origin_m") or (bodies.get(joint["child"]) or {}).get("frame_origin_world_m") \
        or [0, 0, 0]
    axis = np.asarray(joint.get("axis") or [1, 0, 0], float)
    axis = axis / (np.linalg.norm(axis) or 1.0)
    return {"name": joint["name"], "type": joint["type"], "parent": joint["parent"], "child": joint["child"],
            "axis": axis.round(9).tolist(), "origin": [float(v) for v in origin],
            "limits": [float(lower), float(upper)] if known else None, "lower": float(lower),
            "upper": float(upper), "assumed_range": assumed,
            "range_basis": "; ".join(e["basis"] for e in ends) or None, "actuated": joint.get("actuated"),
            "status": joint.get("status"),
            "evidence": _evidence(joint.get("evidence")),
            **{k: joint[k] for k in ("mimic", "orbit", "driver") if joint.get(k)}}


def _space_points(space: dict) -> tuple[list, list]:
    points = np.asarray(space.get("points_m") or [], float).reshape(-1, 3)
    bad = sorted(set(space.get("blocked_indices", [])) | set(space.get("unsupported_indices", [])))
    good = np.setdiff1d(np.arange(len(points)), bad)
    if len(good) > SPACE_POINTS:
        good = good[np.linspace(0, len(good) - 1, SPACE_POINTS).astype(int)]
    return points[good].round(6).tolist(), points[bad[:SPACE_POINTS]].round(6).tolist()


def _stability(report: dict) -> dict:
    found, tags = report.get("stability") or {}, {}
    for name, leaves in (found.get("broken") or {}).items():
        tags.setdefault(name, []).append(f"{len(leaves)} open-surface part{'s' * (len(leaves) > 1)}")
    for name in found.get("floating") or []:
        tags.setdefault(name, []).append("touches nothing")
    for name, reason in (found.get("unsupported") or {}).items():
        tags.setdefault(name, []).append(f"not held up: {reason}")
    return tags


def _interview(folder: Path, joints: list[dict], bodies: set) -> list[dict]:
    child = {j["name"]: j["child"] for j in joints}
    items = []
    for part in ("kinematics", "dynamics"):
        path = Path(folder) / f"{part}.json"
        for q in (read_json(path).get("questions") or []) if path.is_file() else []:
            names = q.get("targets") or ([q["target"]] if q.get("target") else [])
            names = names if isinstance(names, list) else [names]
            about = [n if n in bodies else child.get(n) for n in names if isinstance(n, str)]
            items.append({"n": len(items) + 1, "part": part, "id": q.get("id"), "text": q.get("question"),
                          "by": q.get("asked_by"), "bodies": [n for n in dict.fromkeys(about) if n]})
    return items


def _box(box: dict, rotation: np.ndarray) -> list:
    turned = np.array(corners(box["min"], box["max"])) @ rotation.T
    return [turned.min(0).round(6).tolist(), turned.max(0).round(6).tolist()]


def _changes(extras: dict, rotation: np.ndarray) -> dict | None:
    from .select import Index

    listed = read_json(extras["revisions_path"]) if extras.get("revisions_path") else None
    old = read_json(extras["compare_inventory_path"]) if extras.get("compare_inventory_path") else None
    if listed is None and old is None:
        return None
    new = read_json(extras["inventory_path"])
    index = Index(new)

    def leaf_boxes(inventory):
        return {o["occurrence_id"]: o for o in inventory["occurrences"] if not o["is_assembly"] and o["bbox_world_m"]}

    def label(o):
        return o.get("product_name") or o.get("name") or o["occurrence_id"]

    items, covered = [], set()
    for row in (listed.get("changes") if isinstance(listed, dict) else listed) or []:
        found = set()
        for selector in row.get("parts") or []:
            found |= index.match(selector).leaves
        covered |= found
        shown = [index.occurrences[leaf] for leaf in sorted(found) if index.occurrences[leaf]["bbox_world_m"]]
        items.append({"name": row.get("name"), "change": row.get("change"), "note": row.get("note"),
                      "estimate": row.get("estimate"), "parts": sorted({label(o) for o in shown})[:12],
                      "boxes": [_box(o["bbox_world_m"], rotation) for o in shown[:40]], "described": True})
    added = removed = []
    if old is not None:
        mine, theirs = leaf_boxes(new), leaf_boxes(old)
        theirs_low = np.array([o["bbox_world_m"]["min"] for o in theirs.values()]).reshape(-1, 3)
        theirs_high = np.array([o["bbox_world_m"]["max"] for o in theirs.values()]).reshape(-1, 3)
        free = np.ones(len(theirs_low), bool)
        added = []
        for leaf, o in mine.items():
            same = free & np.all(np.abs(theirs_low - o["bbox_world_m"]["min"]) <= 1e-4, 1) & \
                np.all(np.abs(theirs_high - o["bbox_world_m"]["max"]) <= 1e-4, 1)
            if same.any():
                free[np.flatnonzero(same)[0]] = False
            else:
                added.append(o)
        removed = [o for o, keep in zip(theirs.values(), free, strict=True) if keep]
        extra = [o for o in added if o["occurrence_id"] not in covered]
        if extra:
            items.append({"name": "not described by the agent", "change": "added or changed", "note":
                          "Parts that differ from the CAD before the revision but are in no listed change.",
                          "estimate": None, "parts": sorted({label(o) for o in extra})[:12],
                          "boxes": [_box(o["bbox_world_m"], rotation) for o in extra[:40]], "described": False})
        if removed:
            items.append({"name": "gone from the CAD", "change": "removed", "note":
                          "Parts of the CAD before the revision that are no longer there (shown where they were).",
                          "estimate": None, "parts": sorted({label(o) for o in removed})[:12],
                          "boxes": [_box(o["bbox_world_m"], rotation) for o in removed[:40]], "described": False})
    return {"items": items, "compared": old is not None, "added": len(added), "removed": len(removed)}


def review_data(package: Path, report: dict, extras: dict | None = None) -> dict:
    bodies_in = report["bodies"]
    visuals, collisions, total_visual = {}, {}, 0
    for name, body in bodies_in.items():
        origin = np.asarray(body["frame_origin_world_m"], float)
        loaded = _load_mesh(package / "meshes" / f"{name}_visual.stl", origin)
        if loaded:
            visuals[name] = loaded
            total_visual += len(loaded[1])
    for name, (vertices, faces) in list(visuals.items()):
        quota = max(400, int(VISUAL_BUDGET * len(faces) / max(total_visual, 1)))
        visuals[name] = _mesh(*_decimate(vertices, faces, quota))
    pieces_total, pieces_shown, collision_triangles = 0, 0, 0
    files = collision_files(package / "meshes")
    for name, body in bodies_in.items():
        origin = np.asarray(body["frame_origin_world_m"], float)
        parts = []
        for path in files.get(name, []):
            pieces_total += 1
            if collision_triangles + 4 > COLLISION_BUDGET:
                continue
            loaded = _load_mesh(path, origin)
            if loaded is None or collision_triangles + len(loaded[1]) > COLLISION_BUDGET:
                continue
            parts.append(loaded)
            collision_triangles += len(loaded[1])
            pieces_shown += 1
        if parts:
            offsets = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
            collisions[name] = _mesh(np.vstack([v for v, _ in parts]),
                                     np.vstack([f + o for (_, f), o in zip(parts, offsets, strict=True)]))
    joints = [_joint(j, bodies_in) for j in report["joints"]]
    started = time.perf_counter()
    plans = removal_plans(package, bodies_in, joints)
    removal = {"plans": plans, "seconds": round(time.perf_counter() - started, 3), "tolerance_m": TOLERANCE}
    supports = {plan["body"]: plan["support"] for plan in plans}
    tags = _stability(report)
    bodies = [{"name": name, "default": body["default"], "detachable": body["detachable"],
               "status": body["status"], "leaves": body["leaves"], "leaf_names": body["leaf_names"],
               "mass_kg": body["mass_kg"], "evidence": _evidence(body.get("evidence")),
               "support": supports.get(name), "stability": tags.get(name, []), "visual": visuals.get(name),
               "collision": collisions.get(name)}
              for name, body in bodies_in.items()]
    bodies += [{"name": j["child"], "carrier": True, "default": False, "detachable": False, "status": j.get("status"),
                "leaves": 0, "leaf_names": [], "mass_kg": 0.0, "evidence": [], "support": None, "stability": [],
                "visual": None, "collision": None}
               for j in joints if (j.get("orbit") or {}).get("part") == "u" and j["child"] not in bodies_in]
    for row in (report.get("flexible") or {}).get("parts") or []:
        mesh = _load_mesh(package / row["mesh"], np.zeros(3))
        bodies.append({"name": row["name"], "flexible": row["kind"], "default": False, "detachable": False,
                       "status": row["status"], "leaves": len(row["leaves"]),
                       "leaf_names": sorted({leaf.rsplit("/", 1)[-1] for leaf in row["leaves"]})[:12], "mass_kg": None,
                       "evidence": _evidence(row["evidence"]), "support": None, "stability": [describe(row)],
                       "visual": mesh and _mesh(*_decimate(*mesh, 20_000)), "collision": None})
    extras = extras or {}
    rotation = np.asarray((report.get("up_axis") or {}).get("rotation") or np.eye(4), float)[:3, :3]
    interview = _interview(Path(extras["interview_dir"]), joints, set(bodies_in)) \
        if extras.get("interview_dir") else None
    changes = _changes(extras, rotation) if extras.get("inventory_path") else None
    spaces = []
    for space in report["functional_spaces"]:
        good, bad = _space_points(space)
        spaces.append({"name": space["name"], "kind": space["kind"], "body": space.get("body"),
                       "passed": space["passed"], "probes": space.get("probes"),
                       "failed_probes": space.get("blocked", space.get("unsupported")),
                       "basis": space.get("basis"), "points": good, "bad_points": bad})
    contract = report.get("contract") or {}
    code = (report.get("provenance") or {}).get("code") or {}
    model = package.parent.name if package.name == report["variant"] else package.name
    return {"schema": "cadtwin_review.v1", "package": model, "variant": report["variant"],
            "version": (contract.get("history") or {}).get("versions"),
            "confirmed": bool(contract.get("confirmed")),
            "commit": (code.get("git_commit") or "")[:7] or None, "dirty": code.get("git_dirty"),
            "checks_passed": report["checks_passed"],
            "checks_failed": report["checks_failed"],
            "questions": [{"id": q["id"], "text": q["question"], "current": q.get("current") or {}}
                          for q in report.get("questions") or []],
            "interview": interview, "cad_changes": changes,
            "assumptions": report["assumptions"],
            "counts": {"bodies": len(bodies), "joints": report["counts"]["moving_joints"],
                       "spaces": len(spaces)},
            "collision_pieces": {"total": pieces_total, "shown": pieces_shown},
            "bodies": bodies, "joints": joints, "spaces": spaces, "removal": removal}


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
:root{{--bg:#f6f7f9;--panel:#fff;--ink:#1d2330;--muted:#5b6474;--line:#dde2ea;--accent:#2b6cb0;--ok:#1e824c;
--bad:#c0392b;--warn:#a0522d;--sel:#e8f0fa}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:13px/1.45 system-ui,"Segoe UI",sans-serif}}
header{{display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 18px;padding:10px 16px;
background:var(--panel);border-bottom:1px solid var(--line)}}
h1{{font-size:18px;margin:0}}h2{{font-size:13px;margin:0 0 6px}}h2 small{{color:var(--muted);font-weight:400}}
.muted{{color:var(--muted)}}.ok{{color:var(--ok)}}.bad{{color:var(--bad)}}.warn{{color:var(--warn)}}
main{{display:grid;grid-template-columns:minmax(0,1fr) 470px;gap:12px;padding:12px 16px;align-items:start}}
#left{{position:sticky;top:12px}}
#view{{position:relative;height:calc(100vh - 120px);min-height:360px;background:var(--panel);
border:1px solid var(--line);border-radius:6px;overflow:hidden}}
#view canvas{{display:block;width:100%;height:100%}}
#label{{position:absolute;pointer-events:none;background:rgba(255,255,255,.92);border:1px solid var(--line);
border-radius:4px;padding:1px 7px;font-size:12px;display:none;transform:translate(-50%,-130%);
white-space:nowrap}}
#caption{{position:absolute;left:10px;bottom:10px;background:rgba(255,255,255,.9);border-radius:4px;
padding:2px 8px;font-weight:600;color:var(--accent)}}#caption:empty{{display:none}}
#toolbar{{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;padding:8px 2px 0}}
#toolbar label{{white-space:nowrap}}
button{{font:inherit;padding:3px 12px;border:1px solid var(--line);border-radius:4px;background:var(--panel);
cursor:pointer}}button.primary{{background:var(--accent);color:#fff;border-color:var(--accent)}}
#side{{display:flex;flex-direction:column;gap:12px;min-width:0}}
.box{{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:10px 12px}}
table{{width:100%;border-collapse:collapse}}
th,td{{text-align:left;padding:3px 5px;border-top:1px solid var(--line);vertical-align:top}}
th{{color:var(--muted);font-weight:600;font-size:12px;border-top:0}}
td.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
tbody tr[data-body]{{cursor:pointer}}tr.sel td{{background:var(--sel)}}
tr.slider td{{border-top:0;padding-top:0}}tr.slider input{{width:calc(100% - 84px);vertical-align:middle}}
tr.slider span{{display:inline-block;width:80px;text-align:right;font-variant-numeric:tabular-nums}}
.sw{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;
border:1px solid rgba(0,0,0,.25)}}
.tag{{font-size:11px;color:var(--muted);margin-left:5px}}
ol,ul{{margin:0;padding-left:20px}}li{{margin:2px 0}}li .muted{{font-size:12px}}
@media (max-width:1000px){{main{{grid-template-columns:1fr}}#left{{position:static}}#view{{height:60vh}}}}
</style></head><body>
<header><h1 id="h-title"></h1><span id="h-meta" class="muted"></span><span id="h-checks"></span></header>
<main><section id="left"><div id="view"><div id="caption"></div><div id="label"></div></div>
<div id="toolbar"><button class="primary" id="play">Play all</button><button id="reset">Reset</button>
<label><input type="checkbox" id="t-collision"> Collision shapes</label>
<span id="c-note" class="muted"></span>
<label><input type="checkbox" id="t-spaces" checked> Functional spaces</label>
<label id="lift-box"><input type="checkbox" id="t-lift"> Remove detachables</label>
<span class="muted">Kinematic preview, not a simulation.</span></div></section>
<section id="side">
<div class="box" id="changes-box"><h2>CAD changes <small id="ch-count"></small></h2><ol id="changes"></ol></div>
<div class="box"><h2><span id="q-title">Open questions</span> <small id="q-count"></small></h2><ol id="questions"></ol></div>
<div class="box"><h2>Joints <small id="j-count"></small></h2><table id="joints"></table></div>
<div class="box"><h2>Bodies <small id="b-count"></small></h2><table id="bodies"></table></div>
<div class="box"><h2>Functional spaces <small id="s-count"></small></h2><table id="spaces"></table></div>
<div class="box"><h2>Assumptions</h2><ul id="assumptions"></ul></div>
</section></main>
<script src="review_data.js"></script>
<script src="three.min.js"></script>
<script src="OrbitControls.js"></script>
<script src="viewer.js"></script>
</body></html>
"""


def write_page(out: Path, data: dict) -> str:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "review_data.js").write_text(f"window.CADTWIN_REVIEW = {json.dumps(data, ensure_ascii=False)};\n",
                                        encoding="utf-8")
    for name in ASSET_FILES:
        shutil.copyfile(ASSETS / name, out / name)
    path = out / "review.html"
    path.write_text(PAGE.format(title=html.escape(f"Review: {data['package']}")), encoding="utf-8")
    return str(path)


def render_package(package_dir: Path, extras: dict | None = None) -> str:
    package = Path(package_dir)
    return write_page(package / "review", review_data(package, read_json(package / "report.json"), extras))
