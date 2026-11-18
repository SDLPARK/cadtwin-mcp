"""The Isaac Sim bench: job folders written offline, the bench script's pure functions, and collect."""

import ast
import csv
import json
import math
import py_compile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from test_rigid import good_contract, make_inventory

from cadtwin.jsonio import read_json, write_json
from cadtwin_eval import cli
from cadtwin_eval import isaac_job as bench
from cadtwin_eval import isaac_package as isaac_job
from cadtwin_eval.metrics import row_from_report
from cadtwin_eval.variants import build_variants

BENCH_SCRIPT = Path(bench.__file__).with_name("isaac_bench.py")
SCENE_SCRIPT = Path(bench.__file__).with_name("isaac_scene.py")
HELD = "test values, not actuator data"


def bench_function(name, *helpers, script=BENCH_SCRIPT):
    wanted = {name, *helpers}
    nodes = [n for n in ast.parse(Path(script).read_text("utf-8")).body
             if (isinstance(n, ast.FunctionDef) and n.name in wanted)
             or (isinstance(n, ast.Assign) and any(getattr(x, "id", None) in wanted for x in n.targets))]
    namespace = {"np": np, "math": math}
    exec(compile(ast.Module(nodes, []), Path(script).name, "exec"), namespace)
    return namespace[name]


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("isaac")
    inventory_path = make_inventory(root / "box")
    contract = write_json(root / "contract.json", good_contract(inventory_path))
    run = root / "run"
    results = build_variants(inventory_path, contract, run / "own_box", ["contract", "leaf_links"])
    with (run / "metrics.jsonl").open("w", encoding="utf-8") as stream:
        for result in results.values():
            report = read_json(result["report_path"])
            stream.write(json.dumps(row_from_report("own_box", "own", report)) + "\n")
    return run


def fake_result(path, entries):
    return write_json(path, {"schema": "isaac_result.v1", "mode": "bench", "isaac_runtime_tested": True,
                             "isaac": {"app_version": "test"}, "entries": entries})


def test_bench_job_without_visuals(run_dir, tmp_path):
    out = tmp_path / "job"
    assert cli.main(["isaac-jobs", str(run_dir), "--out", str(out), "--no-visuals", "--repeats", "2"]) == 0
    job = read_json(out / "job.json")
    assert job["schema"] == "isaac_job.v1" and job["mode"] == "bench" and job["repeats"] == 2
    assert job["visuals"] is False and job["drive"]["basis"].startswith("test values")
    assert [e["name"] for e in job["entries"]] == ["own_box__contract", "own_box__leaf_links"]
    for entry in job["entries"]:
        assert entry["package_counts"]["bodies"] and entry["tessellation"]["linear_deflection_m"] > 0
        for item in entry["urdfs"]:
            urdf = out / item["urdf"]
            assert not Path(item["urdf"]).is_absolute() and urdf.is_file()
            root = ET.parse(urdf).getroot()
            assert not list(root.iter("visual")) and list(root.iter("collision"))
            for mesh in root.iter("mesh"):
                assert (urdf.parent / mesh.get("filename")).is_file()
            assert item["links"] == len(root.findall("link"))
            assert item["mass_kg"] == round(sum(float(m.get("value")) for m in root.iter("mass")), 6) > 0
            moving = item["moving_joints"] or not item["fixed_base"]
            assert item["expected_dynamic"] == (item["links"] if moving else 0)
    contract_items = {i["name"]: i for i in job["entries"][0]["urdfs"]}
    assert sorted((i["fixed_base"], i["links"], i["moving_joints"]) for i in contract_items.values()) == [
        (False, 1, 0), (True, 2, 0)]
    assert contract_items["base"]["locked_joints"] == [
        {"name": "lid_hinge", "kind": "locked_pending", "parent": "base", "child": "lid"}]
    assert contract_items["sample"]["locked_joints"] == []
    assert [i["drive_hold_targets"] for i in contract_items.values()] == [[], []]
    assert job["static_drive_hold"] is True and job["drive_hold_gains"]["basis"] == HELD
    assert any(a.startswith("static_drive_hold rest run") and "optimistic lower bound" in a
               for a in job["assumptions"])
    assert not list(out.rglob("*_visual.stl"))
    run_sh = (out / "run.sh").read_bytes()
    assert b"\r\n" not in run_sh and b"ISAAC_SIM_ROOT" in run_sh
    assert b"isaac_bench.py" in run_sh
    for script in ("isaac_bench.py", "isaac_scene.py"):
        source = (out / script).read_text("utf-8")
        assert "import cadtwin" not in source and "from cadtwin" not in source
        py_compile.compile(str(out / script), doraise=True, cfile=str(tmp_path / f"{script}c"))
    with pytest.raises(ValueError, match="new or empty"):
        bench.isaac_jobs(run_dir, out, None, None, {})


def test_drive_hold_targets_are_homes_or_the_cad_pose(tmp_path):
    inventory_path = make_inventory(tmp_path / "box")
    doc = good_contract(inventory_path)
    doc["joints"][0]["limits"] = {"lower": 0.0, "upper": 1.9}
    doc["joints"][0]["home"] = 0.3
    contract = write_json(tmp_path / "c.json", doc)
    package = build_variants(inventory_path, contract, tmp_path / "pkg")["contract"]
    packages = [{"model": "box", "variant": "contract", "package_dir": package["package_dir"]}]
    job = bench.bench_job(packages, tmp_path / "job")
    items = {i["name"]: i for i in read_json(Path(job["job_json"]))["entries"][0]["urdfs"]}
    assert items["base"]["drive_hold_targets"] == [
        {"name": "lid_hinge", "type": "revolute", "home": 0.3, "target": 0.3, "target_basis": "home"}]
    root = ET.fromstring("""<robot name="r"><link name="a"/><link name="b"/><link name="c"/><link name="d"/>
      <joint name="slide" type="prismatic"><parent link="a"/><child link="b"/></joint>
      <joint name="roll" type="continuous"><parent link="a"/><child link="c"/></joint>
      <joint name="glued" type="fixed"><parent link="a"/><child link="d"/></joint></robot>""")
    targets = isaac_job.drive_hold_targets(root, {"roll": None})
    assert [(p["name"], p["target"], p["target_basis"]) for p in targets] == [
        ("slide", 0.0, "CAD pose (home unknown)"), ("roll", 0.0, "CAD pose (home unknown)")]
    off = bench.bench_job(packages, tmp_path / "off", {"static_drive_hold": False})
    assert not any("static_drive_hold" in a for a in read_json(Path(off["job_json"]))["assumptions"])


def test_bench_job_filters_and_keeps_visuals(run_dir, tmp_path):
    result = bench.isaac_jobs(run_dir, tmp_path / "job", ["contract"], None, {"visuals": True})
    assert result["entries"] == 1 and result["isaac_runtime_tested"] is False
    assert list((tmp_path / "job").rglob("*_visual.stl"))
    with pytest.raises(ValueError, match="no packages"):
        bench.isaac_jobs(run_dir, tmp_path / "none", None, ["other_model"], {})
    with pytest.raises(ValueError, match="unknown options"):
        bench.isaac_jobs(run_dir, tmp_path / "bad", None, None, {"gpu": True})


def test_bench_job_keeps_its_own_defaults(run_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(isaac_job, "DEFAULTS", {"physics_hz": 60})
    result = bench.isaac_jobs(run_dir, tmp_path / "job", ["contract"], None, {"repeats": 1})
    job = read_json(Path(result["job_json"]))
    assert {k: job[k] for k in bench.DEFAULTS} == {**bench.DEFAULTS, "repeats": 1}
    assert list(job)[:2] == ["schema", "mode"] and job["units"]["length"] == "m"


def test_collect_fills_isaac_columns(run_dir, tmp_path):
    lid, sample = "/World/lid/SAMPLE", "/World/sample/SAMPLE"
    result = fake_result(tmp_path / "isaac_result.json", [
        {"name": "own_box__contract", "model": "own_box", "variant": "contract", "isaac_runtime_tested": True,
         "failure": None, "import_s": 1.5, "step_ms_mean": 0.2, "step_ms_p95": 0.3,
         "max_body_drift_m": 0.0006, "max_drift_body": lid, "drift_basis": "material: corners",
         "drift_over": "largest over the sampled run", "max_com_drift_m": 0.0001, "max_rotation_deg": 0.76,
         "max_origin_drift_m": 0.0219, "max_origin_drift_body": lid, "census": {"rigid_bodies": 3},
         "static_links": 0, "physx_joints": [{"joint": "/World/base:slide", "max_velocity": 0.0},
                                             {"joint": "/World/base:x", "max_velocity": 1000.0}],
         "locked_joints": [{"joint": "lid_hinge", "max_move_m": 0.0003},
                           {"joint": "other", "max_move_m": None}],
         "static_drive_hold": {"max_body_drift_m": 0.0001, "max_drift_body": sample},
         "static_compare": {"max_sag_m": 0.0005, "max_sag_body": lid}},
        {"name": "own_box__leaf_links", "model": "own_box", "variant": "leaf_links",
         "isaac_runtime_tested": False, "failure": "timeout", "import_s": None, "step_ms_mean": None,
         "step_ms_p95": None, "max_body_drift_m": None, "max_drift_body": None, "drift_basis": None,
         "drift_over": None, "census": None, "static_links": None, "physx_joints": None,
         "locked_joints": None, "static_drive_hold": {"skipped": "no moving joint to hold"},
         "static_compare": None}])
    assert cli.main(["collect", str(run_dir), "--isaac", str(result)]) == 0
    rows = {r["variant"]: r for r in csv.DictReader((run_dir / "metrics_isaac.csv").open(encoding="utf-8"))}
    contract, leaf = rows["contract"], rows["leaf_links"]
    assert contract["isaac_import_ok"] == "True" and contract["isaac_step_ms_p95"] == "0.3"
    assert contract["isaac_max_body_drift_m"] == "0.0006"
    assert contract["isaac_drift_basis"] == "material: corners; largest over the sampled run"
    assert contract["isaac_max_origin_drift_m"] == "0.0219" and contract["isaac_max_rotation_deg"] == "0.76"
    assert (contract["isaac_rigid_bodies"], contract["isaac_static_links"]) == ("3", "0")
    assert (contract["isaac_frozen_joints"], contract["isaac_locked_joints"]) == ("1", "2")
    assert contract["isaac_locked_joint_max_move_m"] == "0.0003"
    assert contract["isaac_drive_hold_max_body_drift_m"] == "0.0001"
    assert contract["isaac_drive_hold_max_drift_body"] == sample
    assert (contract["isaac_max_sag_m"], contract["isaac_max_sag_body"]) == ("0.0005", lid)
    assert leaf["isaac_import_ok"] == "False" and leaf["isaac_failure"] == "timeout"
    assert all(leaf[k] == "" for k in (
        "isaac_max_body_drift_m", "isaac_drift_basis", "isaac_static_links", "isaac_frozen_joints",
        "isaac_locked_joints", "isaac_locked_joint_max_move_m", "isaac_drive_hold_max_body_drift_m",
        "isaac_max_sag_m"))
    summary = isaac_job.read_result(result)
    assert summary["entries"] == 2 and summary["tested"] == 1
    assert summary["failures"] == {"own_box__leaf_links": "timeout"}
    write_json(tmp_path / "other.json", {"schema": "something"})
    with pytest.raises(ValueError, match="isaac_result.v1"):
        bench.collect(run_dir, [tmp_path / "other.json"])


def translate(v):
    m = np.eye(4)
    m[3, :3] = v
    return m


def turn(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    m = np.eye(4)
    m[:3, :3] = [[c, s, 0], [-s, c, 0], [0, 0, 1]]
    return m


def box(centre, half):
    return np.array([[centre[0] + x, centre[1] + y, centre[2] + z]
                     for x in (-half, half) for y in (-half, half) for z in (-half, half)])


def test_material_displacement_is_independent_of_the_link_origin():
    motion = bench_function("body_motion", "rotation_deg")
    summary = bench_function("motion_summary", "_value", "_peak", "DRIFT_BASIS", "LARGEST_KEYS")
    centre = np.array([1.65, 0.0, 0.05])
    end = translate(-centre) @ turn(0.761) @ translate(centre)
    result = motion({"/crucible": np.eye(4), "/plate": np.eye(4)},
                    {"/crucible": end, "/plate": translate([0, 0.002, 0])},
                    {"/crucible": box(centre, 0.02), "/plate": None}, {"/crucible": centre, "/plate": None})
    crucible, plate = result["/crucible"], result["/plate"]
    assert crucible["origin_drift_m"] == pytest.approx(0.0219, abs=3e-4)
    assert crucible["drift_m"] == pytest.approx(0.0283 * math.radians(0.761), rel=0.02)
    assert crucible["com_drift_m"] == pytest.approx(0, abs=1e-12)
    assert crucible["rotation_deg"] == pytest.approx(0.761)
    assert plate["drift_m"] == pytest.approx(0.002) and plate["measured_on"] == "centre of mass"
    report = summary(result)
    assert report["max_drift_body"] == "/plate" and report["max_origin_drift_body"] == "/crucible"
    assert report["max_rotation_body"] == "/crucible" and report["drift_basis"].startswith("material")
    broken = motion({"/x": np.eye(4)}, {"/x": np.full((4, 4), np.nan)}, {"/x": box(centre, 0.01)},
                    {"/x": centre})
    assert summary(broken)["max_body_drift_m"] == "non-finite"


def test_dynamic_check_flags_links_imported_static():
    check = bench_function("dynamic_check")
    station = {"name": "station", "expected_dynamic": 0, "rigid_bodies": 0}
    arm = {"name": "arm", "expected_dynamic": 3, "rigid_bodies": 3}
    vial = {"name": "vial", "expected_dynamic": 2, "rigid_bodies": 0}
    assert check([station, arm]) == {"static_links": 0, "failure": None, "warnings": []}
    flagged = check([station, arm, vial])
    assert flagged["static_links"] == 2 and flagged["failure"] is None and "vial" in flagged["warnings"][0]
    assert "no rigid bodies" in check([station, vial])["failure"]
    assert check([{"name": "old", "rigid_bodies": 1}])["static_links"] is None
    warned = check([{**vial, "rigid_bodies": 2, "rigid_bodies_without_mass": 2,
                     "physics_variant": [["none"], "none"]}])
    assert warned["static_links"] == 0 and len(warned["warnings"]) == 2


def test_usd_joint_record_keeps_only_authored_values():
    usd_joints = bench_function("usd_joints", "authored", "JOINT_ATTRIBUTES")

    class Attribute:
        def __init__(self, value=None):
            self.value = value

        def __bool__(self):
            return True

        def HasAuthoredValue(self):
            return self.value is not None

        def Get(self):
            return self.value

    class Prim:
        def __init__(self, name, kind, values, drives):
            self.name, self.kind, self.values, self.drives = name, kind, values, drives

        def IsA(self, _):
            return self.kind != "Xform"

        def GetName(self):
            return self.name

        def GetTypeName(self):
            return self.kind

        def GetAttribute(self, name):
            return Attribute(self.values.get(name))

        def HasAPI(self, _, axis):
            return axis in self.drives

    class Drive:
        def __init__(self, prim, axis):
            values = prim.drives[axis]
            for key in ("Type", "Stiffness", "Damping", "MaxForce"):
                setattr(self, f"Get{key}Attr", lambda key=key: Attribute(values.get(key)))

    usd_joints.__globals__["UsdPhysics"] = type("UsdPhysics", (), {"Joint": None, "DriveAPI": Drive})
    hinge = Prim("lid_hinge", "PhysicsRevoluteJoint", {"physics:upperLimit": 108.9, "urdf:limit:effort": 2.5,
                                                         "newton:velocityLimit": 171.9}, {"angular": {}})
    rows = usd_joints([Prim("lid", "Xform", {}, {}), hinge])
    assert rows == [{"joint": "lid_hinge", "type": "PhysicsRevoluteJoint", "physics:lowerLimit": None,
                     "physics:upperLimit": 108.9, "physxJoint:maxJointVelocity": None,
                     "newton:velocityLimit": 171.9, "urdf:limit:effort": 2.5,
                     "drive:angular": {"type": None, "stiffness": None, "damping": None, "maxForce": None}}]
    assert usd_joints.__globals__["authored"](Attribute(math.inf)) == "inf"


def test_bench_drift_per_body_and_joint():
    rotation = bench_function("rotation_deg")
    joints = bench_function("joint_table", "_value")
    table = bench_function("drift_table", "body_motion", "rotation_deg", "_value", "DRIFT_BASIS",
                           "LARGEST_KEYS")
    times = [0.0, 0.1, 0.2]
    corners = {"/pallet": box([0.1, 0, 0], 0.05), "/crucible": box([0.1, 0, 0.06], 0.01)}
    centres = {"/pallet": np.array([0.1, 0, 0]), "/crucible": np.array([0.1, 0, 0.06])}
    poses = [{"/pallet": np.eye(4), "/crucible": np.eye(4)},
             {"/pallet": translate([0.0002, 0, 0]), "/crucible": translate([0.005, 0, 0])},
             {"/pallet": translate([0.0001, 0, 0]), "/crucible": translate([0.0219, 0, 0])}]
    peaks = {}
    result = table(times, poses, corners, centres, peaks=peaks)
    assert peaks == {"/pallet": pytest.approx(0.0002), "/crucible": pytest.approx(0.0219)}
    crucible, pallet = result["bodies"]
    assert crucible["body"] == "/crucible" and crucible["max_drift_m"] == 0.0219
    assert crucible["max_com_drift_m"] == 0.0219 and crucible["max_origin_drift_m"] == 0.0219
    assert crucible["end_com_translation_m"] == [0.0219, 0.0, 0.0] and crucible["end_rotation_deg"] == 0.0
    assert crucible["first_over_1mm_s"] == 0.1 and pallet["first_over_1mm_s"] is None
    assert result["over_1mm"] == 1 and result["over_10mm"] == 1 and result["bodies_measured"] == 2
    assert result["drift_basis"].startswith("material") and crucible["measured_on"] == "corners"
    kicked = [{"/lid": np.eye(4)}, {"/lid": translate([0, 0, 0.07])}, {"/lid": np.eye(4)}]
    largest = table(times, kicked, {"/lid": box([0, 0, 0], 0.01)}, {"/lid": None})["largest"]
    assert (largest["max_body_drift_m"], largest["max_drift_body"]) == (0.07, "/lid")
    assert result["largest"]["max_body_drift_m"] == 0.0219 and result["largest"]["max_rotation_deg"] == 0.0
    assert rotation(np.eye(3) * 2, np.eye(3)) == pytest.approx(0, abs=1e-6)
    rows = joints(times, {"carriage": [0.0, 0.0004, -0.0001], "hinge": [0.0, 0.0, 0.01]},
                  {"carriage": "translation", "hinge": "rotation"})
    assert rows[0]["joint"] == "hinge" and rows[0]["unit"] == "deg"
    assert rows[0]["max_change"] == pytest.approx(0.573, abs=1e-3)
    assert rows[1] == {"joint": "carriage", "unit": "m", "max_change": 0.0004, "t_s": 0.1,
                       "end_change": 0.0001, "start_value": 0.0, "end_value": -0.0001}
    series, kinds = {"lid": [math.radians(5.0), math.radians(1.0), 0.0]}, {"lid": "rotation"}
    lid = joints(times, series, kinds)[0]
    assert (lid["start_value"], lid["end_value"]) == (5.0, 0.0)
    assert (lid["max_change"], lid["t_s"], lid["end_change"]) == (pytest.approx(5.0), 0.0, 0.0)
    first = joints(times, series, kinds, from_first_sample=True)[0]
    assert (first["max_change"], first["t_s"], first["end_change"]) == (
        pytest.approx(5.0), 0.2, pytest.approx(5.0))


def test_locked_joint_moves_and_joint_warnings():
    link = bench_function("link_path")
    table = bench_function("locked_joint_table", "_value", "_order")
    rows = bench_function("physx_joint_rows", "_value", "DRIVE_KEYS")
    warn = bench_function("joint_warnings")
    paths = ["/World/fixer/Geometry/fixer", "/World/fixer/Geometry/fixer/foot_1",
             "/World/other/Geometry/foot_1"]
    assert link(paths, "fixer", "foot_1") == "/World/fixer/Geometry/fixer/foot_1"
    assert link(paths, "fixer", "foot_2") is None
    body, foot = paths[0], paths[1]
    times = [0.0, 0.5, 1.0]
    poses = [{body: np.eye(4), foot: np.eye(4)},
             {body: translate([0, 0, 0.005]), foot: translate([0.004, 0, 0.005])},
             {body: translate([0, 0, 0.005]), foot: translate([0.0105, 0, 0.005])}]
    locked = [{"name": "foot_1", "kind": "locked_pending", "item": "fixer", "parent_path": body,
               "child_path": foot},
              {"name": "foot_2", "kind": "locked_pending", "item": "fixer", "parent_path": body,
               "child_path": None}]
    result = table(times, poses, {foot: box([0.1, 0, 0], 0.01), body: None}, locked)
    assert result[0] == {"joint": "foot_1", "kind": "locked_pending", "item": "fixer", "max_move_m": 0.0105,
                         "t_s": 1.0, "end_move_m": 0.0105}
    assert result[1]["max_move_m"] is None and "static" in result[1]["reason"]
    physx = rows("/World/fixer", ["foot_1", "lid"], ["translation", "rotation"],
                 {"limits": np.array([[0.0, 0.0], [0.0, 1.5]]), "max_velocity": np.array([0.0, 1000.0])})
    assert physx[0] == {"joint": "/World/fixer:foot_1", "kind": "translation", "lower": 0.0, "upper": 0.0,
                        "max_velocity": 0.0}
    assert rows("/r", ["j"], ["rotation"], {"limits": None, "max_velocity": None})[0]["max_velocity"] is None
    warnings = warn(physx, result)
    assert warnings[0].startswith("joint frozen: 1 joints") and "/World/fixer:foot_1" in warnings[0]
    assert warnings[1] == ("locked joint moved: foot_1 (locked_pending) moved 10.50 mm in its parent's frame "
                           "at rest")
    assert warn([{**physx[0], "max_velocity": 1000.0}], [{**result[0], "max_move_m": 0.0004}]) == []
    driven = rows("/r", ["a"], ["rotation"], {"limits": None, "max_velocity": np.array([1000.0]),
                                              "stiffness": np.array([5.7e6]), "damping": None,
                                              "max_force": np.array([1e6]), "target": np.array([0.0])})
    assert driven == [{"joint": "/r:a", "kind": "rotation", "lower": None, "upper": None,
                       "max_velocity": 1000.0, "stiffness": 5.7e6, "damping": None, "max_force": 1e6,
                       "target": 0.0}]


def test_static_compare_and_drive_hold_warnings():
    compare = bench_function("static_compare", "_value", "_order", "SAG_NOTE")
    warn = bench_function("drive_hold_warnings")
    summary = bench_function("drive_hold_summary", "DRIVE_HOLD_NOTE", "drift_over", "_order")
    free = {"bodies": {"/cover": 0.0519, "/blade": 0.0209, "/frame": 0.00001, "/bad": 0.001},
            "joints": {"/r:lid_hinge": ["deg", 5.0], "/r:blade_lift": ["m", 0.0209]}}
    held = {"bodies": {"/cover": 0.0002, "/blade": 0.0001, "/frame": 0.00002, "/bad": math.inf},
            "joints": {"/r:lid_hinge": ["deg", 0.001], "/r:blade_lift": ["m", 0.00001]}}
    result = compare(free, held, keep=3)
    assert result["bodies"][0] == {"body": "/bad", "static_free_max_drift_m": 0.001,
                                   "static_drive_hold_max_drift_m": "non-finite", "sag_m": "non-finite"}
    assert [(r["body"], r["sag_m"]) for r in result["bodies"][1:]] == [("/cover", 0.0517), ("/blade", 0.0208)]
    assert result["bodies_compared"] == 4 and result["bodies_sag_over_1mm"] == 3
    assert (result["max_sag_m"], result["max_sag_body"]) == ("non-finite", "/bad")
    assert result["joints"] == [
        {"joint": "/r:lid_hinge", "unit": "deg", "static_free_max_change": 5.0,
         "static_drive_hold_max_change": 0.001, "sag": 4.999},
        {"joint": "/r:blade_lift", "unit": "m", "static_free_max_change": 0.0209,
         "static_drive_hold_max_change": 0.00001, "sag": 0.02089}]
    assert result["note"].startswith("sag = static_free - static_drive_hold")
    assert (result["max_static_free_drift_m"], result["max_static_free_drift_body"]) == (0.0519, "/cover")
    assert (result["max_static_drive_hold_drift_m"], result["max_static_drive_hold_drift_body"]) == (
        "non-finite", "/bad")
    assert [r["body"] for r in compare(free, held, keep=1)["bodies"]] == ["/bad", "/cover"]
    free_rows = [{"joint": "/r:a", "stiffness": 0.0}, {"joint": "/r:b", "stiffness": 25.0}, {"joint": "/r:c"}]
    run = {"targets": {"joints": [], "missing": ["base:gone"]}, "unstable": True,
           "physx_joints": [{"joint": "/r:a", "stiffness": 5.7e6}, {"joint": "/r:b", "stiffness": 0.0}]}
    warnings = warn(free_rows, run, 0.5)
    assert warnings[0].startswith("static_free: 1 joints already have a drive") and "/r:b" in warnings[0]
    assert warnings[1] == "static_drive_hold: 1 joints to hold were not found in the stage: base:gone"
    assert warnings[2].startswith("static_drive_hold: 1 joints have no drive stiffness")
    assert warnings[2].endswith("held: /r:b") and warnings[3].startswith("static_drive_hold unstable")
    assert len(warnings) == 4
    assert warn([], {"error": "RuntimeError: x"}, 0.5) == ["static_drive_hold failed: RuntimeError: x"]
    assert warn(free_rows[:1], {"skipped": "no moving joint to hold"}, 0.5) == []
    assert warn(free_rows[2:], None, 0.5) == []
    summary.__globals__["JOB"] = {"static_drive_hold": True, "drive_hold_gains": {"basis": HELD}}
    repeats = [{"repeat": 0}, {"repeat": 1, "timing_excluded": True},
               {"repeat": 2, "condition": "static_drive_hold", "max_body_drift_m": 0.0002,
                "max_drift_body": "/cover", "unstable": False,
                "bodies_drift": {"bodies": [],
                                 "largest": {"max_body_drift_m": 0.0325, "max_drift_body": "/fixer2"}},
                "targets": {"joints": [{"joint": "base:lid_hinge"}], "missing": []}}]
    held_run = summary(repeats, True, 0.5)
    assert (held_run["max_body_drift_m"], held_run["max_drift_body"]) == (0.0325, "/fixer2")
    assert held_run["end_drift"] == {"max_body_drift_m": 0.0002, "max_drift_body": "/cover"}
    assert held_run["unstable"] is False
    assert held_run["drift_over"].endswith("from the CAD pose as imported, before any physics step")
    homed = {**repeats[2], "bodies_drift": {"bodies": [], "largest": {}},
             "startup": {"reference": "first sample after start-up (a held home is not the CAD pose)"}}
    assert summary([homed], True, 0.5)["drift_over"].endswith(
        "from the first sample after start-up (a held home is not the CAD pose)")
    far = {**homed, "bodies_drift": {"bodies": [], "largest": {"max_body_drift_m": 0.02}}}
    assert summary([far], True, 0.01)["unstable"] is True
    assert held_run["targets"]["joints"][0]["joint"] == "base:lid_hinge"
    assert "optimistic lower bound" in held_run["note"] and held_run["gains"]["basis"] == HELD
    assert "bodies_drift" not in repeats[2] and held_run["bodies_drift"]["bodies"] == []
    assert summary(repeats, False, 0.5) == {"skipped": "no moving joint to hold"}
    assert summary([{"condition": "static_drive_hold", "error": "TimeoutError: t"}], True, 0.5) == {
        "error": "TimeoutError: t"}
    summary.__globals__["JOB"] = {"static_drive_hold": False}
    assert summary(repeats, True, 0.5) is None


def test_physics_variant_is_never_none_when_physics_is_offered():
    choose = bench_function("choose_variant", script=SCENE_SCRIPT)
    assert choose(["mujoco", "none", "physics", "physx"]) == "physx"
    assert choose(["none", "physics"]) == "physics"
    assert choose(["none", "newton"]) == "newton" and choose(["none"]) == "none" and choose([]) is None
