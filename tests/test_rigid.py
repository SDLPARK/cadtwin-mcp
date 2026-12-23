import copy
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fixtures import write_hinged_box

from cadtwin.jsonio import read_json, write_json
from cadtwin.rigid import build, collision, contract
from cadtwin.rigid.contract import (
    UP_ROTATIONS,
    ContractError,
    draft_contract,
    record_version,
    resolve_contract,
)
from cadtwin.rigid.inventory import inventory_step
from cadtwin.rigid.select import Index

VOLUME_MM3 = (100 * 80 * 20 - math.pi * 15**2 * 15) + 4 * math.pi * 1.5**2 * 8 + 100 * 80 * 5 \
    + math.pi * 3**2 * 100 + math.pi * 14**2 * 10


def make_inventory(folder, **options):
    folder.mkdir(parents=True, exist_ok=True)
    step = write_hinged_box(folder / "box.step", **options)
    return inventory_step(step, folder / "inventory")["inventory_path"]


@pytest.fixture(scope="module")
def inventory_path(tmp_path_factory):
    return make_inventory(tmp_path_factory.mktemp("box"))


def good_contract(inventory_path):
    example = json.loads((build.Path(contract.__file__).with_name("contract_schema.json")).read_text("utf-8"))
    doc = copy.deepcopy(example["example"])
    doc["step_sha256"] = read_json(inventory_path)["source"]["sha256"]
    doc["joints"][0]["limits"] = {"lower": 0.0, "upper": None}
    return doc


def plan_for(doc, inventory_path):
    inventory = read_json(inventory_path)
    return resolve_contract(doc, Index(inventory), inventory["source"]["sha256"])


def names(plan, inventory_path, body):
    index = Index(read_json(inventory_path))
    return sorted(index.occurrences[leaf]["name"] for leaf in plan.bodies[body].leaves)


def test_example_contract_resolves(inventory_path):
    plan = plan_for(good_contract(inventory_path), inventory_path)
    assert plan.errors == []
    assert names(plan, inventory_path, "base") == ["BASE_PLATE"] + ["ISO 4762 M3x8"] * 4
    assert names(plan, inventory_path, "lid") == ["HINGE_PIN", "LID"]
    assert plan.bodies["sample"].detachable
    assert len(plan.omit) == 4
    assert contract.plan_summary(plan)["pending"] == ["joint lid_hinge: limits", "joint lid_hinge: home"]


def test_draft_asserts_no_motion(inventory_path):
    draft = draft_contract(read_json(inventory_path))
    plan = plan_for(draft, inventory_path)
    assert plan.errors == [] and list(plan.bodies) == ["base"] and plan.joints == []
    assert len(plan.bodies["base"].leaves) == 8 and plan.up_axis is None
    assert draft["up_axis"]["status"] == "pending" and plan.collision_default == "convex_decomposition"
    assert set(draft["draft_notes"]) == {"leaf_occurrences", "structure", "top_level", "units"}


@pytest.mark.parametrize("change,message", [
    (lambda d: d["bodies"][1].pop("evidence"), "evidence is required"),
    (lambda d: d["bodies"][2]["select"].append({"path": "HINGED_BOX/LID_ASSY/LID"}), "is in bodies"),
    (lambda d: d["bodies"][1]["select"].append({"name": "NO_SUCH_PART"}), "no occurrence"),
    (lambda d: d["joints"][0].pop("axis"), "non-zero axis"),
    (lambda d: d["joints"].append({**d["joints"][0], "name": "back", "parent": "lid", "child": "base"}),
     "cycle"),
    (lambda d: d.update(step_sha256="0" * 64), "does not match"),
    (lambda d: d["up_axis"].update(axis="up"), "up_axis: axis must be one of"),
    (lambda d: d["up_axis"].pop("evidence"), "up_axis: evidence is required"),
    (lambda d: d["bodies"][0].update(collision={"method": "voxel_cuboids"}), "positive collision.pitch_m"),
    (lambda d: d["bodies"][0].update(collision={"method": "voxel_cuboids", "pitch_m": 1e-4}), "cells ("),
])
def test_contract_errors_are_explicit(inventory_path, change, message):
    doc = good_contract(inventory_path)
    change(doc)
    assert any(message in error for error in plan_for(doc, inventory_path).errors)


def test_coarse_voxels_pass(inventory_path):
    doc = good_contract(inventory_path)
    doc["bodies"][0]["collision"] = {"method": "voxel_cuboids", "pitch_m": 0.005}
    assert plan_for(doc, inventory_path).errors == []


def test_box_is_the_hull_of_its_corners():
    rng = np.random.default_rng(0)
    for _ in range(300):
        low = rng.uniform(-1, 1, 3)
        high = low + rng.integers(1, 300, 3) * rng.choice([0.0005, 0.00137, 0.004])
        made, hulled = collision.box(low, high), collision.hull(collision.corners(low, high))
        assert np.array_equal(made.vertices, hulled.vertices) and np.array_equal(made.faces, hulled.faces)


def test_a_difference_takes_any_primitive_as_stock_and_as_cutter():
    plate = {"shape": "box", "min_m": [0, 0, 0], "max_m": [0.1, 0.08, 0.01]}
    holes = [{"shape": "cylinder", "center_m": [x, 0.04, 0.005], "axis": [0, 0, 1], "radius_m": 0.004,
              "length_m": 0.01} for x in (0.02, 0.05, 0.08)]
    spec = plate
    for hole in holes:
        spec = {"shape": "difference", "stock": spec, "cutter": hole}
    left = sum(piece.volume for piece in collision.primitives([spec]))
    polygon = 0.5 * 32 * 0.004**2 * math.sin(2 * math.pi / 32) * 0.01
    assert left == pytest.approx(0.1 * 0.08 * 0.01 - 3 * polygon, rel=1e-9)
    ring = {"shape": "tube", "center_m": [0.05, 0.04, 0.005], "axis": [0, 0, 1], "inner_radius_m": 0.01,
            "outer_radius_m": 0.02, "length_m": 0.01, "sectors": 12}
    ring_volume = sum(piece.volume for piece in collision.primitives([ring]))
    cut = collision.primitives([{"shape": "difference", "stock": plate, "cutter": ring}])
    assert sum(piece.volume for piece in cut) == pytest.approx(0.1 * 0.08 * 0.01 - ring_volume, rel=1e-9)
    flat = {"shape": "box", "min_m": [0, 0, 0], "max_m": [0.1, 0.08, 0]}
    with pytest.raises(ValueError, match="degenerate primitive"):
        collision.primitives([{"shape": "difference", "stock": flat, "cutter": holes[0]}])


def test_selectors_by_ordinal_and_centre(inventory_path):
    index = Index(read_json(inventory_path))
    second = index.match("HINGED_BOX/ISO 4762 M3x8#2")
    assert len(second.leaves) == 1
    centre = index.centers[next(iter(second.leaves))]
    assert centre[:2] == pytest.approx([0.092, 0.008])
    assert index.match(f"@center:{json.dumps((centre * 1000).tolist())}", 0.001).leaves == second.leaves
    assert index.match("ISO 4762 M3x8#5").error == "ordinal out of range"
    assert index.match("@center:[50, 40, 300]", 0.001).error.startswith("no leaf")
    assert len(index.match({"name": "ISO*"}).leaves) == 4
    assert len(index.match("LID_ASSY").leaves) == 2


def test_contract_package(inventory_path, tmp_path):
    result = build.build_package(inventory_path, good_contract(inventory_path), tmp_path / "pkg")
    report = read_json(result["report_path"])
    assert result["checks_passed"], report["functional_spaces"]
    assert report["isaac_runtime_tested"] is False
    counts = report["counts"]
    assert (counts["bodies"], counts["articulations"], counts["moving_joints"]) == (3, 2, 1)
    assert counts["total_mass_kg"] == pytest.approx(VOLUME_MM3 * 1e-9 * 2700, rel=1e-6)
    assert counts["max_hull_vertices"] <= 64
    assert any("density 2700" in a for a in report["assumptions"])
    assert not any("limits" in p for p in report["pending"])
    assert ("joint lid_hinge: effort/velocity unknown, written as effort 0 and velocity 1000 (no limit)"
            in report["pending"])
    assert counts["assumed_range_joints"] == 1
    assert counts["values"] == {"confirmed": 0, "inferred": 1, "assumed": 8, "unknown": 1}
    hinge = report["joints"][0]
    assert (hinge["type"], hinge["urdf_type"]) == ("revolute", "revolute")
    assert hinge["limits"] == {"lower": 0.0, "upper": pytest.approx(math.pi)} and hinge["home"] == 0.0
    assert (hinge["values"]["lower"]["status"], hinge["values"]["upper"]["status"]) == ("inferred", "assumed")
    scene = read_json(tmp_path / "pkg" / "scene.json")
    fixed = {a["name"]: a["fixed_base"] for a in scene["articulations"]}
    assert fixed == {"base": True, "sample": False}
    assumed = {a["name"]: a["assumed_range"] for a in scene["articulations"]}
    assert assumed == {"base": ["lid_hinge"], "sample": []}
    robot = ET.parse(tmp_path / "pkg" / "base.urdf").getroot()
    joint = robot.find("joint")
    assert joint.get("type") == "revolute" and joint.find("axis").get("xyz") == "-1 0 0"
    limit = joint.find("limit")
    assert (limit.get("lower"), float(limit.get("upper"))) == ("0", pytest.approx(math.pi))
    assert [float(v) for v in joint.find("origin").get("xyz").split()] == pytest.approx([0, 0.08, 0.025])
    for mesh in robot.iter("mesh"):
        assert (tmp_path / "pkg" / mesh.get("filename")).is_file()
    base = report["bodies"]["base"]
    assert base["collision_method"] == "primitives" and base["collision_pieces"] >= 2
    manifest = read_json(tmp_path / "pkg" / "manifest.json")
    assert {f["path"] for f in manifest["files"]} >= {"base.urdf", "sample.urdf", "report.json",
                                                      "grouping.json"}


def test_known_limits_unknown_velocity(inventory_path, tmp_path):
    doc = good_contract(inventory_path)
    doc["joints"][0]["limits"] = {"lower": 0.0, "upper": 1.9}
    report = read_json(build.build_package(inventory_path, doc, tmp_path / "pkg")["report_path"])
    joint = ET.parse(tmp_path / "pkg" / "base.urdf").getroot().find("joint")
    limit = joint.find("limit")
    assert joint.get("type") == "revolute" and (limit.get("lower"), limit.get("upper")) == ("0", "1.9")
    assert limit.get("velocity") == "1000" and limit.get("effort") == "0"
    assert ("joint lid_hinge: effort/velocity unknown, written as effort 0 and velocity 1000 (no limit)"
            in report["pending"])
    assert any("velocity 1000 is a no-limit value for simulators, not hardware data" in a and "lid_hinge" in a
               for a in report["assumptions"])
    assert "1 moving joint without a known effort (lid_hinge): URDF effort 0, not hardware data" in report[
        "assumptions"]
    assert report["counts"]["assumed_range_joints"] == 0 and report["joints"][0]["urdf_type"] == "revolute"
    assert report["joints"][0]["values"]["upper"] == {
        "value": 1.9, "status": "inferred", "source": "contract", "basis": "the contract, no source named"}
    doc["joints"][0]["limits"].update(effort=2.5, velocity=3.0)
    build.build_package(inventory_path, doc, tmp_path / "given")
    limit = ET.parse(tmp_path / "given" / "base.urdf").getroot().find("joint/limit")
    assert (limit.get("effort"), limit.get("velocity")) == ("2.5", "3")


def test_answered_dynamics_reach_the_package(inventory_path, tmp_path):
    doc = good_contract(inventory_path)
    doc["collision"]["default"] = "convex_hull_per_solid"
    doc["bodies"][1]["mass_kg"] = 0.2
    doc["joints"][0].update(actuated=True,
                            limits={"lower": 0.0, "upper": 1.9, "effort": 2.5, "velocity": 3.0})
    report = read_json(build.build_package(inventory_path, doc, tmp_path / "driven")["report_path"])
    robot = ET.parse(tmp_path / "driven" / "base.urdf").getroot()
    limit = robot.find("joint/limit")
    assert (limit.get("effort"), limit.get("velocity")) == ("2.5", "3")
    assert robot.find("link[@name='lid']/inertial/mass").get("value") == "0.2"
    assert report["bodies"]["lid"]["density_assumed"] is False and report["bodies"]["base"]["density_assumed"]
    assert report["joints"][0]["actuated"] is True
    scene = read_json(tmp_path / "driven" / "scene.json")
    assert {a["name"]: (a["actuated"], a["passive"]) for a in scene["articulations"]} == {
        "base": (["lid_hinge"], []), "sample": ([], [])}
    assert not any("effort" in a or "velocity" in a for a in report["assumptions"])
    assert "contact and joint friction and restitution are simulator defaults (not asked)" in report[
        "assumptions"]
    doc["joints"][0].update(limits={"lower": 0.0, "upper": 1.9}, actuated=False)
    report = read_json(build.build_package(inventory_path, doc, tmp_path / "passive")["report_path"])
    limit = ET.parse(tmp_path / "passive" / "base.urdf").getroot().find("joint/limit")
    assert (limit.get("effort"), limit.get("velocity")) == ("0", "1000")
    assert "joint lid_hinge: velocity unknown, written as velocity 1000 (no limit)" in report["pending"]
    assert not any("effort 0" in a for a in report["assumptions"])
    assert any("velocity 1000" in a for a in report["assumptions"])
    assert read_json(tmp_path / "passive" / "scene.json")["articulations"][0]["passive"] == ["lid_hinge"]


def test_a_passive_joint_takes_a_spring_and_steps_a_press_takes_it_to(inventory_path, tmp_path):
    doc = good_contract(inventory_path)
    doc["joints"][0].update(limits={"lower": 0.0, "upper": 1.9}, actuated=False, spring={"stiffness": 0.3, "damping": 0.01})
    doc["motions"] = {"steps": [{"joint": "lid_hinge", "to": 1.2, "start_s": 0.0, "operation": "O1", "passive": True},
                                {"joint": "lid_hinge", "to": 0.0, "after": 0, "operation": "O2", "passive": True}],
                      "status": "inferred", "evidence": [{"kind": "geometry", "ref": "lid", "text": "the presser opens it"}]}
    plan = plan_for(doc, inventory_path)
    assert plan.errors == [] and plan.joints[0].spring == {"stiffness": 0.3, "damping": 0.01} and all(s["passive"] for s in plan.motions)
    report = read_json(build.build_package(inventory_path, doc, tmp_path / "pressed")["report_path"])
    assert report["joints"][0]["spring"] == {"stiffness": 0.3, "damping": 0.01} and report["joints"][0]["actuated"] is False
    driven = good_contract(inventory_path)
    driven["joints"][0].update(limits={"lower": 0.0, "upper": 1.9}, actuated=True, spring={"stiffness": 0.3, "damping": 0.0})
    driven["motions"] = {"steps": [{"joint": "lid_hinge", "to": 1.2, "start_s": 0.0, "passive": True}], "status": "inferred",
                         "evidence": [{"kind": "geometry", "ref": "lid", "text": "x"}]}
    errors = " ".join(plan_for(driven, inventory_path).errors)
    assert "spring is for a passive joint" in errors
    driven["joints"][0].pop("spring")
    assert any("a passive step needs a passive joint" in e for e in plan_for(driven, inventory_path).errors)
    doc["motions"]["steps"][0]["speed"] = 1.0
    assert any("neither wave nor speed" in e for e in plan_for(doc, inventory_path).errors)

def test_hull_per_solid_seals_the_pocket_and_the_job_says_so(inventory_path, tmp_path):
    doc = good_contract(inventory_path)
    doc["bodies"][0].pop("collision")
    doc["collision"]["default"] = "convex_hull_per_solid"
    contract_path = write_json(tmp_path / "contract.json", doc)
    with pytest.raises(ContractError, match="checks failed"):
        build.run_job({"inventory_path": inventory_path, "contract_path": str(contract_path),
                       "output_dir": str(tmp_path / "out"), "review": False}, lambda _: None)
    report = read_json(tmp_path / "out" / "contract" / "report.json")
    pocket = report["functional_spaces"][0]
    assert pocket["blocked"] == pocket["probes"]


def test_open_shell_mass_is_not_invented(tmp_path):
    inventory_path = make_inventory(tmp_path, open_shell_lid=True)
    doc = good_contract(inventory_path)
    doc["bodies"][1]["select"] = [{"path": "LID_ASSY/LID"}]
    with pytest.raises(ContractError, match="mass unresolved"):
        build.build_package(inventory_path, doc, tmp_path / "a")
    estimated = copy.deepcopy(doc)
    estimated["defaults"] = {"open_shell_mass": "estimate"}
    report = read_json(build.build_package(inventory_path, estimated, tmp_path / "b")["report_path"])
    assert any("open-shell" in a for a in report["assumptions"])
    given = copy.deepcopy(doc)
    given["bodies"][1]["mass_kg"] = 0.25
    report = read_json(build.build_package(inventory_path, given, tmp_path / "c")["report_path"])
    assert report["bodies"]["lid"]["mass_kg"] == 0.25
    assert any("uniform box" in a for a in report["assumptions"])


def test_inch_file_gives_the_same_mass(tmp_path):
    millimetre = make_inventory(tmp_path / "mm")
    inch = make_inventory(tmp_path / "inch", unit="INCH")
    masses = [read_json(build.build_package(path, good_contract(path), tmp_path / name)["report_path"])
              ["counts"]["total_mass_kg"] for name, path in (("a", millimetre), ("b", inch))]
    assert masses[0] == pytest.approx(masses[1], rel=1e-4)


def test_version_history_counts_human_edits_and_questions(inventory_path, tmp_path):
    path = tmp_path / "contract.json"
    write_json(path, draft_contract(read_json(inventory_path)))
    record_version(path, "agent", "draft")
    write_json(path, good_contract(inventory_path))
    record_version(path, "agent", "after interview", ["Does the lid move?", "Is the sample removable?"])
    doc = read_json(path)
    doc["bodies"][1]["status"] = "inferred"
    write_json(path, doc)
    entry = record_version(path, "human", "lid not yet confirmed")
    assert entry["changed_paths"] == ["bodies[lid].status"] and entry["version"] == 3
    assert record_version(path, "human")["new_version"] is False
    summary = contract.history_summary(path)
    assert summary["versions"] == 3 and summary["questions"] == 2
    assert summary["human_versions"] == 1 and summary["human_changed_paths"] == 1
    assert (tmp_path / "contract.history" / "v003.json").is_file()


TIMES = ("seconds", "cpu_seconds", "wall_seconds", "build_seconds", "provenance", "workers")


def untimed(value):
    if isinstance(value, dict):
        return {k: untimed(v) for k, v in value.items() if k not in TIMES}
    return [untimed(v) for v in value] if isinstance(value, list) else value


def test_convex_decomposition_is_the_default_and_opens_the_pocket(inventory_path, tmp_path, monkeypatch):
    doc = good_contract(inventory_path)
    doc["bodies"][0].pop("collision")
    del doc["collision"]["default"]
    doc["bodies"].pop()
    doc["excluded"] = [{"select": [{"name": "SAMPLE"}], "reason": "the item of the seat"}]
    seat = [{"id": "S1", "item": "sample", "shape": "cylinder", "size_mm": [28, 15], "at_mm": [50, 40, 5]}]
    monkeypatch.setenv("CADTWIN_COACD_WORKERS", "4")
    report = read_json(build.build_package(inventory_path, doc, tmp_path / "w4" / "pkg", seats=seat)["report_path"])
    base, pocket = report["bodies"]["base"], report["functional_spaces"][0]
    assert base["collision_method"] == "convex_decomposition" and base["collision_pieces"] > 1
    assert pocket["blocked"] == 0 and report["checks_passed"]
    cut = report["seats"][0]["carved"]
    assert [row["body"] for row in cut] == ["base"] and cut[0]["depth_m"] > 0.001 and cut[0]["volume_m3"] > 0
    assert report["seats"][0]["passed"] and report["seats"][0]["depth_m"] <= 1e-5
    tool = report["convex_decomposition"]
    assert tool["version"] == "1.0.14" and tool["parameters"]["seed"] == 0 and tool["fallbacks"] == 0
    assert tool["parameters"]["threshold"] == 0.05 and report["counts"]["max_hull_vertices"] <= 64
    solids = tool["per_solid"]
    assert tool["workers"] == 4 and tool["timeout_s"] == 1800 and len(solids) == tool["solids"] >= 3
    assert [s["part_id"] for s in solids] == sorted(s["part_id"] for s in solids)
    assert all(s["solid"] == 1 and s["triangles"] > 0 and s["pieces"] >= 1 and s["fallback"] is None
               for s in solids)
    assert tool["seconds"] == pytest.approx(sum(s["seconds"] for s in solids), abs=0.01)
    assert tool["cpu_seconds"] > 0 and tool["wall_seconds"] > 0
    monkeypatch.setenv("CADTWIN_COACD_WORKERS", "1")
    sequential = read_json(build.build_package(inventory_path, doc, tmp_path / "w1" / "pkg", seats=seat)["report_path"])
    assert sequential["convex_decomposition"]["workers"] == 1 and untimed(sequential) == untimed(report)
    names = sorted(p.relative_to(tmp_path / "w4").as_posix() for p in (tmp_path / "w4").rglob("*.*"))
    assert names == sorted(p.relative_to(tmp_path / "w1").as_posix() for p in (tmp_path / "w1").rglob("*.*"))
    for name in names:
        if not name.endswith(("report.json", "manifest.json")):
            assert (tmp_path / "w4" / name).read_bytes() == (tmp_path / "w1" / name).read_bytes(), name


def test_unknown_up_axis_is_assumed_and_reported(inventory_path, tmp_path):
    doc = good_contract(inventory_path)
    doc["up_axis"] = {"axis": "+Y", "status": "pending", "evidence": []}
    report = read_json(build.build_package(inventory_path, doc, tmp_path / "pkg")["report_path"])
    assert report["up_axis"] == {"axis": "+Z", "assumed": True, "rotation": np.eye(4).tolist()}
    assert any(p.startswith("up_axis: unknown") for p in report["pending"])
    assert any(a.startswith("up axis +Z") for a in report["assumptions"])
    assert read_json(tmp_path / "pkg" / "scene.json")["up_axis"]["assumed"] is True


def turned_contract(doc: dict, up: str) -> dict:
    turn = UP_ROTATIONS[up].T
    doc = copy.deepcopy(doc)
    for joint in doc["joints"]:
        joint.update(origin_m=(turn @ joint["origin_m"]).tolist(), axis=(turn @ joint["axis"]).tolist())
    doc["bodies"][0]["collision"]["primitives"] = [build.turned_spec(spec, turn)
                                                   for spec in doc["bodies"][0]["collision"]["primitives"]]
    doc["functional_spaces"] = [build.turned_spec(space, turn) for space in doc["functional_spaces"]]
    doc["collision"]["omit_select"] = [{"center_m": (turn @ s["center_m"]).tolist()}
                                       for s in doc["collision"]["omit_select"]]
    doc["up_axis"] = {"axis": up, "status": "confirmed",
                      "evidence": [{"kind": "interview", "text": "lid on top"}]}
    return doc


def numbers(path: Path) -> np.ndarray:
    if path.suffix == ".stl":
        return np.asarray(trimesh.load_mesh(path, process=False).vertices).ravel()
    return np.array([float(v) for v in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", path.read_text("utf-8"))])


def test_a_y_up_model_gives_the_same_z_up_package(inventory_path, tmp_path):
    turned = make_inventory(tmp_path / "y_up", up="+Y")
    drives = [good_contract(path) for path in (inventory_path, turned)]
    for doc, path in zip(drives, (inventory_path, turned), strict=True):  # a joint names the part that drives it
        doc["joints"][0]["driver"] = next(o["occurrence_id"] for o in read_json(path)["occurrences"] if not o["is_assembly"])
    build.build_package(inventory_path, drives[0], tmp_path / "z")
    build.build_package(turned, turned_contract(drives[1], "+Y"), tmp_path / "y")
    files = sorted(p.relative_to(tmp_path / "z").as_posix() for p in (tmp_path / "z").rglob("*.*"))
    assert files == sorted(p.relative_to(tmp_path / "y").as_posix() for p in (tmp_path / "y").rglob("*.*"))
    for name in files:
        if name.endswith((".urdf", ".obj", ".stl")):
            expected = pytest.approx(numbers(tmp_path / "y" / name), abs=1e-9)
            assert numbers(tmp_path / "z" / name) == expected, name

    def rounded(value):
        return json.loads(json.dumps(value), parse_float=lambda v: round(float(v), 9))

    reports = [read_json(tmp_path / side / "report.json") for side in ("z", "y")]
    driver = reports[0]["joints"][0]["driver"]
    assert driver["part"] and driver["body"] in reports[0]["bodies"] and np.subtract(*driver["box_m"][::-1]).min() > 0
    drives[0]["joints"][0]["driver"] = "nobody"
    assert "joint lid_hinge: driver 'nobody' is not an occurrence_id of the inventory" in plan_for(drives[0], inventory_path).errors
    assert reports[1]["up_axis"]["axis"] == "+Y" and reports[1]["up_axis"]["rotation"][1] == [0, 0, -1, 0]
    for key in ("counts", "functional_spaces", "bodies", "joints", "pending", "assumptions"):
        assert rounded(reports[0][key]) == rounded(reports[1][key]), key
    scenes = [read_json(tmp_path / side / "scene.json") for side in ("z", "y")]
    assert scenes[0]["articulations"] == scenes[1]["articulations"]


def test_selector_names_with_surrounding_spaces_match():
    def occurrence(oid, parent, name, assembly):
        return {"occurrence_id": oid, "parent_id": parent, "name": name, "product_name": name,
                "instance_name": None, "is_assembly": assembly, "bbox_world_m": None}

    index = Index({"occurrences": [occurrence("occ:1", None, "TOP ", True),
                                   occurrence("occ:2", "occ:1", " PART", False),
                                   occurrence("occ:3", "occ:1", "PART", False)]})
    assert index.match("TOP/PART").leaves == {"occ:2", "occ:3"}
    assert index.match("TOP /PART#2").leaves == {"occ:3"}
    assert index.match({"name": "TOP"}).leaves == {"occ:2", "occ:3"}
