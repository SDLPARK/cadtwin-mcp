import json
import math
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fixtures import bent_foil, box, cylinder, pipe, write_flexible_device, write_parts
from test_review import review_data
from test_rigid import good_contract, make_inventory

from cadtwin.jsonio import read_json, write_json
from cadtwin.rigid import build, flexible, server
from cadtwin.rigid.contract import ContractError, draft_contract, plan_summary, resolve_contract
from cadtwin.rigid.inventory import _write_brep, inventory_step
from cadtwin.rigid.select import Index

HERE = Path(__file__).resolve().parent
SEEN = [{"kind": "part_name", "ref": "CAD", "text": "named so in the CAD"}]


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv("CADTWIN_FLEXIBLE", "1")


def package(folder, shapes, rows, bodies=(), **contract):
    """Inventory and package of a small assembly: {name: shape}, with the flexible rows of its contract."""
    step = write_parts(folder / "device.step", shapes)
    inventory = inventory_step(step, folder / "inventory")["inventory_path"]
    doc = draft_contract(read_json(inventory))
    doc.update({"up_axis": {"axis": "+Z", "status": "inferred", "evidence": SEEN},
                "bodies": [{"name": b, "select": [{"name": n} for n in names], "evidence": SEEN} for b, names in bodies],
                "flexible": [{"material": None, "evidence": SEEN, **row} for row in rows], **contract})
    doc["collision"]["default"] = "box"
    build.build_package(inventory, doc, folder / "pkg")
    return read_json(folder / "pkg" / "flexible.json"), read_json(folder / "pkg" / "report.json")


def moved(shape, x, y, z=0.0):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf, gp_Vec

    shift = gp_Trsf()
    shift.SetTranslation(gp_Vec(x, y, z))
    return BRepBuilderAPI_Transform(shape, shift, True).Shape()


def elbow(corner, bend, radius):
    """The torus piece between a wire that comes up along Z and one that leaves along X."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    x, y, z = corner
    frame = gp_Ax2(gp_Pnt(x + bend, y, z - bend), gp_Dir(0, 1, 0), gp_Dir(-1, 0, 0))
    return BRepPrimAPI_MakeTorus(frame, bend, radius, math.pi / 2).Shape()


def strips(line, thickness, width):
    """A foil bent in flat strips along a line in XZ."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Pnt, gp_Vec

    line = np.array(line, float)
    along = np.gradient(line, axis=0)
    out = np.c_[-along[:, 1], along[:, 0]] / np.linalg.norm(along, axis=1)[:, None] * thickness / 2
    section = BRepBuilderAPI_MakePolygon()
    for x, z in [*(line + out), *(line - out)[::-1]]:
        section.Add(gp_Pnt(float(x), 0, float(z)))
    section.Close()
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(section.Wire()).Face(), gp_Vec(0, width, 0)).Shape()


def cut(shape, *tools):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut

    for tool in tools:
        shape = BRepAlgoAPI_Cut(shape, tool).Shape()
    return shape


def folded_foil_with_a_hole():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse

    folded = BRepAlgoAPI_Fuse(box((0, 0, 0), (50, 30, 0.1)), box((0, 0, 0), (0.1, 30, 25))).Shape()
    return cut(folded, cylinder((30, 15, -5), (0, 0, 1), 6, 10))


def sheet_mesh(folder, shape):
    """The middle surface of one foil given in mm, as a mesh in mm, with what was read."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Pnt, gp_Trsf

    metres = gp_Trsf()
    metres.SetScale(gp_Pnt(0, 0, 0), 0.001)
    _write_brep(BRepBuilderAPI_Transform(shape, metres, True).Shape(), folder / "foil.brep")
    got = flexible.read_shape("sheet", str(folder / "foil.brep"))
    return trimesh.Trimesh(got["points"] * 1000, got["faces"], process=False), got


def quality(mesh):
    sides = np.linalg.norm(mesh.triangles - np.roll(mesh.triangles, 1, axis=1), axis=2)
    return 4 * math.sqrt(3) * mesh.area_faces / (sides**2).sum(1)


BASE = box((-50, -50, -10), (400, 300, 10))
UNREADABLE = {"slab": ("wire", box((0, 0, 0), (60, 5, 1)), "no face of it has a round section"),
              "stub": ("wire", cylinder((0, 0, 0), (0, 0, 1), 10, 20), "not a long thin wire"),
              "cube": ("sheet", box((0, 0, 0), (20, 20, 20)), "it is not thin"),
              "rod": ("sheet", cylinder((0, 0, 0), (0, 0, 1), 1, 80), "it is not thin")}


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    """Every wire and foil of these tests on one plate, in one package."""
    wires = {
        "lead": {"LEAD": cylinder((0, 0, 0), (0, 0, 1), 1, 80)},
        "cable": {"CABLE": moved(pipe([(0, 0, 0), (0, 0, 60), (90, 0, 60), (90, 40, 60)], 1.5, bend=12), 0, 20)},
        "tube": {"DOWN": moved(cylinder((0, 0, 0), (0, 0, 1), 2, 40), 0, 80), "ELBOW": elbow((0, 80, 50), 10, 2),
                 "ALONG": cylinder((10, 80, 50), (1, 0, 0), 2, 50)},
        "insulated": {"CORE": moved(pipe([(0, 0, 0), (0, 0, 40), (60, 0, 40)], 0.5, bend=8), 0, 100),
                      "INSULATION": moved(pipe([(0, 0, 4), (0, 0, 40), (55, 0, 40)], 1.2, bend=8, inner=0.5), 0, 100)}}
    sheets = {
        "foil": {"FOIL": moved(cut(box((0, 0, 0), (60, 40, 0.016)), cylinder((20, 20, -1), (0, 0, 1), 0.4, 3)), 150, 0)},
        "arch": {"ARCH": bent_foil(15, 0.05, 20, -math.pi, (180, 60, 0))},
        "sleeve": {"SLEEVE": bent_foil(15, 0.05, 20, 2 * math.pi, (180, 100, 15.025))},
        "folded": {"FOLDED": moved(folded_foil_with_a_hole(), 150, 150)}}
    shapes = {"BASE": BASE, **{k: s for rows in (*wires.values(), *sheets.values()) for k, s in rows.items()}}
    rows = [{"name": name, "kind": kind, "parts": [{"name": n} for n in made]}
            for kind, group in (("wire", wires), ("sheet", sheets)) for name, made in group.items()]
    rows[0]["material"] = "bare_copper_wire"
    for k, (name, (kind, shape, _)) in enumerate(UNREADABLE.items()):
        shapes[name.upper()] = moved(shape, 250, 60 * k)
        rows.append({"name": name, "kind": kind, "parts": [{"name": name.upper()}]})
    folder = tmp_path_factory.mktemp("bench")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CADTWIN_FLEXIBLE", "1")
        made, report = package(folder, shapes, rows)
    return {p["name"]: p for p in made["parts"]}, made, report, folder / "pkg"


def test_a_straight_wire_and_the_body_it_stands_on(bench):
    parts, made, _, folder = bench
    wire = parts["lead"]
    assert made["schema"] == "flexible_parts.v1"
    assert wire["radius_m"] == pytest.approx(0.001) and wire["length_m"] == pytest.approx(0.08)
    foot = [p[2] for p in wire["points_m"]].index(0)
    assert np.sort(np.array(wire["points_m"])[:, 2]) == pytest.approx([0, 0.08], abs=1e-9)
    assert wire["ends"][foot] == {"body": "base", "status": "inferred", "from": "geometry"}
    assert wire["ends"][1 - foot]["body"] is None
    assert (wire["material"], wire["leaves"]) == ("bare_copper_wire", ["DEVICE/LEAD"])
    assert trimesh.load(folder / wire["mesh"]).extents == pytest.approx([0.002, 0.002, 0.08], rel=0.02)


def test_flexible_parts_leave_the_shape_collision_and_mass_of_the_bodies(bench):
    _, _, report, folder = bench
    base = report["bodies"]["base"]
    volume = 400 * 300 * 10 + 60 * 5 + math.pi * 100 * 20 + 20**3 + math.pi * 80
    assert base["leaves"] == 1 + len(UNREADABLE) == base["collision_pieces"]
    assert base["mass_kg"] == pytest.approx(volume * 1e-9 * 2700)
    assert trimesh.load(folder / "meshes" / "base_visual.stl").volume == pytest.approx(volume * 1e-9, rel=1e-3)


def test_a_wire_bent_twice_is_one_line_with_close_points_in_its_bends(bench):
    wire = bench[0]["cable"]
    points = np.array(wire["points_m"]) * 1000 - [0, 20, 0]
    assert wire["radius_m"] == pytest.approx(0.0015, rel=1e-6)
    assert wire["length_m"] * 1000 == pytest.approx(60 + 90 + 40 - 4 * 12 + 2 * 12 * math.pi / 2, rel=1e-3)
    points = points if points[0][2] < 1 else points[::-1]
    assert points[0] == pytest.approx([0, 0, 0], abs=1e-6) and points[-1] == pytest.approx([90, 40, 60], abs=1e-6)
    bend = points[(points[:, 0] < 12 - 1e-6) & (points[:, 2] > 48 + 1e-6)]
    assert len(bend) >= 6
    assert np.linalg.norm(bend - [12, 0, 48], axis=1) == pytest.approx(12, abs=0.02)


def test_separate_cylinders_and_a_torus_make_one_line(bench):
    wire = bench[0]["tube"]
    assert wire["length_m"] * 1000 == pytest.approx(30 + 50 + 5 * math.pi + 10, rel=1e-3)
    assert sorted(np.round([wire["points_m"][0][0], wire["points_m"][-1][0]], 6)) == [0, 0.06]


def test_insulation_and_core_are_one_wire_as_long_as_the_core(bench):
    wire = bench[0]["insulated"]
    assert wire["radius_m"] == pytest.approx(0.0012, rel=1e-6) and len(wire["leaves"]) == 2
    assert wire["length_m"] * 1000 == pytest.approx(40 + 60 - 16 + 4 * math.pi, rel=1e-3)


def test_a_mitred_wire_keeps_its_corner():
    a, b = np.array([[0, 0, 0], [0, 0, 11.0]]), np.array([[-1.0, 0, 10], [30, 0, 10]])
    points, radius = flexible.centre_line([(a, 1.0), (b, 1.0)])
    points = points if points[0][2] < 1 else points[::-1]
    assert radius == 1 and points == pytest.approx(np.array([[0, 0, 0], [0, 0, 10], [30, 0, 10]]))


def loaded(bench, name):
    parts, _, _, folder = bench
    mesh = trimesh.load(folder / parts[name]["mesh"], process=False)
    ring = np.array(parts[name]["outline_m"])
    assert len(mesh.faces) <= 2000 and mesh.body_count == 1 and mesh.is_winding_consistent
    assert quality(mesh).min() > 0.66
    return parts[name], mesh, np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1).sum() * 1000


def test_a_flat_foil_is_an_even_mesh_of_its_middle(bench):
    sheet, mesh, around = loaded(bench, "foil")
    assert sheet["thickness_m"] == pytest.approx(1.6e-5) and sheet["area_m2"] == pytest.approx(0.06 * 0.04)
    assert mesh.vertices[:, 2] == pytest.approx(8e-6, abs=1e-9) and mesh.euler_number == 1
    assert mesh.edges_unique_length.max() < 1.8 * np.median(mesh.edges_unique_length)
    assert around == pytest.approx(200, rel=1e-3)
    held, = sheet["held"]
    assert held["body"] == "base" and held["points"] == list(range(len(mesh.vertices)))
    row = next(r for r in bench[2]["flexible"]["parts"] if r["name"] == "foil")
    assert row["held"][0]["points"] == len(mesh.vertices)
    assert "flexible part foil: holes smaller than the triangles of its mesh are closed: 1" in bench[2]["issues"]


@pytest.mark.parametrize("thickness", [0.02, 0.05, 0.1])
def test_the_triangles_grow_with_the_thickness(tmp_path, thickness):
    mesh, _ = sheet_mesh(tmp_path, box((0, 0, 0), (50, 35, thickness)))
    assert np.median(mesh.edges_unique_length) == pytest.approx(1000 * math.sqrt(0.2 * thickness / 1000), rel=0.1)
    assert quality(mesh).min() > 0.66 and mesh.area == pytest.approx(50 * 35)


def test_a_foil_smaller_than_a_triangle_keeps_its_outline(tmp_path):
    mesh, got = sheet_mesh(tmp_path, box((0, 0, 0), (3, 3, 0.1)))
    assert mesh.euler_number == 1 and mesh.area == pytest.approx(9) and got["closed"] == 0


@pytest.mark.parametrize("radius", [1, 3])
def test_a_tight_arch_keeps_six_cells_along_its_bend(tmp_path, radius):
    mesh, _ = sheet_mesh(tmp_path, bent_foil(radius, 0.05, 20, -math.pi))
    side = mesh.vertices[np.abs(mesh.vertices[:, 1]) < 1e-6]
    assert len(side) >= 7 and quality(mesh).min() > 0.66
    assert np.hypot(side[:, 0], side[:, 2]) == pytest.approx(radius, abs=1e-4)


@pytest.mark.parametrize("name", ["pinhole", "slot", "notch", "strips"])
def test_small_details_leave_no_thin_triangle(tmp_path, name):
    foil = box((0, 0, 0), (60, 40, 0.05))
    turn = np.radians(np.arange(0, 91, 5))
    shape = {"pinhole": lambda: cut(foil, cylinder((20, 20, -1), (0, 0, 1), 0.5, 3)),
             "slot": lambda: cut(foil, box((20, 20, -1), (12, 0.8, 3))),
             "notch": lambda: cut(foil, box((20, -1, -1), (0.6, 1.5, 3))),
             "strips": lambda: strips([(-30, 0), *zip(5 * np.sin(turn), 5 - 5 * np.cos(turn), strict=True), (5, 30)], 0.05, 20)}
    mesh, got = sheet_mesh(tmp_path, shape[name]())
    assert quality(mesh).min() > 0.66 and mesh.edges_unique_length.min() > 1.5
    assert mesh.body_count == 1 and mesh.is_winding_consistent and got["closed"] == (name == "pinhole")
    assert mesh.area == pytest.approx({"strips": 20 * (30 + 5 * math.pi / 2 + 25)}.get(name, 2400), rel=0.01)


def test_a_bent_foil_follows_its_curve_and_names_what_it_touches(bench):
    sheet, mesh, _ = loaded(bench, "arch")
    assert sheet["thickness_m"] == pytest.approx(5e-5, rel=1e-6)
    assert np.hypot(mesh.vertices[:, 0] - 0.18, mesh.vertices[:, 2]) == pytest.approx(0.015, abs=1e-7)
    assert mesh.area == pytest.approx(math.pi * 0.015 * 0.02, rel=0.005)
    held, = sheet["held"]
    feet = mesh.vertices[held["points"]]
    assert held["body"] == "base" and feet[:, 2].max() < 0.002 and {-1, 1} == set(np.sign(feet[:, 0] - 0.18))


def test_a_rolled_foil_closes_at_its_seam(bench):
    _, mesh, around = loaded(bench, "sleeve")
    assert mesh.euler_number == 0 and around == pytest.approx(2 * math.pi * 15, rel=0.01)


def test_a_folded_foil_with_a_hole_is_one_mesh(bench):
    _, mesh, around = loaded(bench, "folded")
    assert mesh.euler_number == 0
    assert mesh.area * 1e6 == pytest.approx(50 * 30 + 25 * 30 - math.pi * 36, rel=0.01)
    assert around == pytest.approx(2 * (50 + 25 + 30), rel=0.01)


@pytest.mark.parametrize("name", UNREADABLE)
def test_a_shape_that_cannot_be_read_stays_rigid_and_says_why(bench, name):
    parts, made, report, _ = bench
    kept = next(r for r in made["kept_rigid"] if r["name"] == name)
    assert name not in parts and UNREADABLE[name][2] in kept["reason"]
    assert (kept["kind"], kept["body"], kept["leaves"]) == (UNREADABLE[name][0], "base", [f"DEVICE/{name.upper()}"])
    assert name.upper() in report["bodies"]["base"]["leaf_names"] and kept in report["flexible"]["kept_rigid"]
    assert any(f"{name} stays rigid in body base" in text for text in report["assumptions"])


def test_a_wire_with_a_plug_or_a_branch_is_not_read():
    wire, branch = np.array([[0, 0, 0], [0, 0, 50.0]]), np.array([[0, 0, 25], [40, 0, 25.0]])
    with pytest.raises(flexible.Unreadable, match="2 separate lines"):
        flexible.centre_line([(wire, 1.0), (branch, 1.0)])
    plug = trimesh.util.concatenate([trimesh.creation.box((10, 10, 10)), trimesh.creation.cylinder(1, 50)])
    with pytest.raises(flexible.Unreadable, match="not on the round wire"):
        flexible._wire([(wire, 1.0)], plug)


def test_the_ends_the_contract_gives_are_kept(tmp_path):
    lead = cylinder((0, 0, 0), (0, 0, 1), 1, 80)
    shapes = {"BASE": BASE, "HEAD": box((-10, -10, 80), (80, 20, 10)),
              **{name: moved(lead, 20 * k, 0) for k, name in enumerate(("A", "B", "C"))}}
    given = {"a": {"ends": ["head", "base"], "status": "confirmed"}, "b": {"ends": ["base", None]}, "c": {}}
    made, report = package(
        tmp_path, shapes, [{"name": n, "kind": "wire", "parts": [{"name": n.upper()}], **row} for n, row in given.items()],
        bodies=[("head", ["HEAD"])], joints=[{"name": "lift", "type": "prismatic", "parent": "base", "child": "head",
                                              "axis": [0, 0, 1], "limits": {"lower": 0, "upper": 0.02}, "evidence": SEEN}])
    a, b, c = made["parts"]
    assert a["ends"] == [{"body": "head", "status": "confirmed", "from": "contract"},
                         {"body": "base", "status": "confirmed", "from": "contract"}]
    assert a["points_m"][0][2] == pytest.approx(0.08) and b["points_m"][0][2] == pytest.approx(0, abs=1e-9)
    assert [e["body"] for e in b["ends"]] == ["base", None]
    assert {(e["body"], e["status"], e["from"]) for e in c["ends"]} == {(n, "inferred", "geometry") for n in ("base", "head")}
    assert report["contract"]["flexible"] == 3 and "flexible part a: material unknown" in report["pending"]


@pytest.fixture(scope="module")
def hinged_box(tmp_path_factory):
    return make_inventory(tmp_path_factory.mktemp("hinged"))


GOOD = {"name": "lead", "kind": "wire", "parts": [{"name": "ISO*"}], "material": None, "evidence": SEEN}


@pytest.mark.parametrize("change, message", [
    ({"parts": [{"name": "LID"}]}, "is in body 'lid' too"),
    ({"parts": [{"name": "NOPE"}]}, "no occurrence with this name path"),
    ({"name": "lid"}, "flexible part lid: name must be unique"),
    ({"kind": "rope"}, "kind must be wire or sheet"),
    ({"material": 3}, "material must be a name or null"),
    ({"ends": ["base"]}, "ends must be two body names, null for a free end"),
    ({"ends": ["base", "arm"]}, "flexible part lead: 'arm' is not a body"),
    ({"held_by": ["base"]}, "a wire has ends, not held_by"),
    ({"kind": "sheet", "held_by": [None]}, "held_by must be a list of body names"),
    ({"status": "sure"}, "status must be one of"),
    ({"evidence": []}, "evidence is required"),
])
def test_contract_errors_name_the_flexible_part(hinged_box, change, message):
    doc = {**good_contract(hinged_box), "flexible": [{**GOOD, **change}]}
    plan = resolve_contract(doc, Index(read_json(hinged_box)))
    assert any(message in e for e in plan.errors), plan.errors


def test_a_leaf_is_in_one_flexible_part_and_not_excluded(hinged_box):
    index, doc = Index(read_json(hinged_box)), good_contract(hinged_box)
    errors = resolve_contract({**doc, "flexible": [GOOD, {**GOOD, "name": "other"}]}, index).errors
    assert any("in flexible part 'lead' too" in e for e in errors)
    errors = resolve_contract({**doc, "excluded": [{"select": [{"name": "ISO*"}]}], "flexible": [GOOD]}, index).errors
    assert any("is excluded too" in e for e in errors)


def test_without_the_switch_the_key_is_an_unknown_one(hinged_box, tmp_path, monkeypatch):
    index, doc = Index(read_json(hinged_box)), good_contract(hinged_box)
    with_key = {**doc, "flexible": [{"name": "nonsense"}]}
    monkeypatch.delenv("CADTWIN_FLEXIBLE")
    assert "flexible" not in draft_contract(read_json(hinged_box))
    assert plan_summary(resolve_contract(with_key, index)) == plan_summary(resolve_contract(doc, index))
    assert "flexible" not in server.contract_schema.fn()
    with_key["collision"] = {"default": "box"}
    build.build_package(hinged_box, with_key, tmp_path / "pkg")
    assert not (tmp_path / "pkg" / "flexible.json").exists()
    assert "flexible" not in (tmp_path / "pkg" / "report.json").read_text("utf-8")


def test_the_agent_learns_the_key_only_with_the_switch(hinged_box):
    schema = json.loads(server.contract_schema.fn())
    assert set(schema["fields"]["flexible[]"]) >= {"name", "kind", "parts", "material", "ends", "held_by"}
    assert schema["example"] and draft_contract(read_json(hinged_box))["flexible"] == []


def test_no_default_body_to_fall_back_on(tmp_path):
    with pytest.raises(ContractError, match="set default_body to keep it as a rigid part"):
        package(tmp_path, {"BASE": BASE, "PART": box((0, 0, 0), (20, 20, 20))},
                [{"name": "part", "kind": "sheet", "parts": [{"name": "PART"}]}], bodies=[("base", ["BASE"])], default_body=None)


def test_the_example_device(tmp_path):
    step, doc = HERE / "flexible_device.step", read_json(HERE / "flexible_device.contract.json")
    inventory = inventory_step(step, tmp_path / "inventory")["inventory_path"]
    write_json(tmp_path / "contract.json", doc)
    out = build.run_job({"inventory_path": inventory, "contract_path": str(tmp_path / "contract.json"),
                         "output_dir": str(tmp_path / "out")}, lambda _: None)["contract"]
    package_dir = Path(out["package_dir"])
    made, report = read_json(package_dir / "flexible.json"), read_json(package_dir / "report.json")
    parts = {p["name"]: p for p in made["parts"]}
    assert out["checks_passed"] and set(parts) == {"cable", "al_foil", "cu_arch"} and made["kept_rigid"] == []
    assert {e["body"] for e in parts["cable"]["ends"]} == {"base", "head"}
    assert [h["body"] for h in parts["al_foil"]["held"]] == ["base"]
    ids = {leaf for b in report["bodies"].values() for leaf in b["leaf_names"]}
    assert not ids & {"CABLE_CORE", "CABLE_INSULATION", "AL_FOIL", "CU_ARCH"}
    assert {f["path"] for f in read_json(package_dir / "manifest.json")["files"]} >= {
        "flexible.json", "flexible/cable.stl", "flexible/al_foil.obj", "flexible/cu_arch.obj"}
    shown = {b["name"]: b for b in review_data(Path(out["review_path"]))["bodies"]}
    assert shown["cable"]["flexible"] == "wire" and shown["cable"]["visual"]["n"] > 0
    assert shown["al_foil"]["stability"][0].startswith("flexible sheet, 0.02 mm thick, held by base")


def test_the_package_turns_with_the_up_axis(tmp_path):
    shapes = {"BASE": box((-50, -10, -50), (200, 10, 100)), "LEAD": cylinder((0, 0, 0), (0, 1, 0), 1, 80)}
    made, _ = package(tmp_path, shapes, [{"name": "lead", "kind": "wire", "parts": [{"name": "LEAD"}]}],
                      up_axis={"axis": "+Y", "status": "inferred", "evidence": SEEN})
    wire, = made["parts"]
    assert max(p[2] for p in wire["points_m"]) == pytest.approx(0.08)
    assert {e["body"] for e in wire["ends"]} == {"base", None}


def test_the_example_step_is_the_one_the_fixture_draws(tmp_path):
    drawn = inventory_step(write_flexible_device(tmp_path / "device.step"), tmp_path / "a")["inventory_path"]
    stored = inventory_step(HERE / "flexible_device.step", tmp_path / "b")["inventory_path"]
    a, b = ({o["name"]: o["bbox_world_m"] for o in read_json(p)["occurrences"]} for p in (drawn, stored))
    assert a.keys() == b.keys()
    for name in a:
        assert a[name]["min"] == pytest.approx(b[name]["min"], abs=1e-9)
