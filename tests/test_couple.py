import hashlib
import json
import math
import xml.etree.ElementTree as ET

import pytest
from test_questions import SCREWS, ids
from test_rigid import good_contract, make_inventory, plan_for

from cadtwin.jsonio import read_json, write_json
from cadtwin.rigid import build, couple
from cadtwin.rigid.contract import ContractError
from cadtwin.rigid.questions import apply_interview, generate, write_interview
from cadtwin.rigid.review import render_package

WHY = [{"kind": "geometry", "ref": "screw", "text": "it slides"}]


@pytest.fixture(scope="module")
def inventory_path(tmp_path_factory):
    return make_inventory(tmp_path_factory.mktemp("box"))


def jaws(inventory_path, **second) -> dict:
    doc = good_contract(inventory_path)
    doc["collision"]["default"] = "convex_hull_per_solid"
    for name, center in (("jaw_a", SCREWS[0]), ("jaw_b", SCREWS[1])):
        doc["bodies"].append({"name": name, "select": [{"center_m": center}], "status": "inferred", "evidence": WHY})
    doc["joints"] += [
        {"name": "jaws", "type": "prismatic", "parent": "base", "child": "jaw_a", "axis": [1, 0, 0], "home": 0.0, "actuated": True,
         "limits": {"lower": 0.0, "upper": 0.004, "effort": 20.0, "velocity": 0.05}, "status": "inferred", "evidence": WHY},
        {"name": "jaws (b)", "type": "prismatic", "parent": "base", "child": "jaw_b", "axis": [-1, 0, 0], "limits": {},
         "status": "inferred", "evidence": WHY, **second}]
    return doc


def shaker(inventory_path, **more) -> dict:
    doc = good_contract(inventory_path)
    doc["collision"]["default"] = "convex_hull_per_solid"
    doc["joints"][0] = {"name": "shake", "type": "orbit", "parent": "base", "child": "lid", "axis": [0, 0, 1],
                        "orbit": {"radius_m": 0.002, "frequency_hz": 25.0}, "limits": {"effort": 0.084}, "status": "inferred",
                        "evidence": [{"kind": "document", "ref": "shake", "text": "the table goes round a 2 mm circle"}], **more}
    return doc


def test_a_follower_takes_its_leaders_values_and_the_urdf_says_mimic(inventory_path, tmp_path):
    doc = jaws(inventory_path, mimic={"joint": "jaws"})
    plan = plan_for(doc, inventory_path)
    assert not plan.errors
    follower = plan.joints[-1]
    assert follower.mimic == {"joint": "jaws", "multiplier": 1.0, "offset": 0.0}
    assert (follower.limits, follower.home, follower.actuated) == (
        {"lower": 0.0, "upper": 0.004, "effort": 20.0, "velocity": 0.05}, 0.0, True)
    report = read_json(build.build_package(inventory_path, doc, tmp_path / "pkg")["report_path"])
    joint = next(j for j in ET.parse(tmp_path / "pkg" / "base.urdf").getroot().findall("joint") if j.get("name") == "jaws (b)")
    assert joint.find("mimic").attrib == {"joint": "jaws", "multiplier": "1", "offset": "0"}
    assert joint.find("limit").get("upper") == "0.004"
    assert next(j for j in report["joints"] if j["name"] == "jaws (b)")["mimic"]["joint"] == "jaws"
    scene = read_json(tmp_path / "pkg" / "scene.json")
    assert scene["drives"]["jaws (b)"]["mimic"]["joint"] == "jaws" and "mimic" not in scene["drives"]["jaws"]
    assert scene["articulations"][0]["mimic"] == {"jaws (b)": {"joint": "jaws", "multiplier": 1.0, "offset": 0.0}}
    half = jaws(inventory_path, mimic={"joint": "jaws", "multiplier": -0.5, "offset": 0.001})
    limits = plan_for(half, inventory_path).joints[-1].limits
    assert (limits["lower"], limits["upper"], limits["velocity"]) == pytest.approx((-0.001, 0.001, 0.025))


@pytest.mark.parametrize("mimic, message", [
    ({"joint": "nowhere"}, "its leader 'nowhere' is not a joint"),
    ({"joint": "jaws (b)"}, "it cannot follow itself"),
    ({"joint": "lid_hinge"}, "a slide follows a slide and a rotation a rotation"),
    ({"joint": "jaws", "multiplier": 0}, "mimic must be {joint, multiplier (not 0), offset}"),
])
def test_a_wrong_coupling_is_an_error(inventory_path, mimic, message):
    assert any(message in e for e in plan_for(jaws(inventory_path, mimic=mimic), inventory_path).errors)


def test_a_follower_gets_no_step_and_no_questions_of_its_own(inventory_path, tmp_path):
    doc = jaws(inventory_path, mimic={"joint": "jaws"})
    doc["motions"] = {"steps": [{"joint": "jaws (b)", "to": 0.002, "start_s": 0}], "status": "inferred", "evidence": WHY}
    assert any("'jaws (b)' follows 'jaws' (mimic)" in e for e in plan_for(doc, inventory_path).errors)
    del doc["motions"]
    questions = generate(doc, read_json(inventory_path))
    mine = [q["id"] for q in questions if "jaws (b)" in q["id"]]
    assert mine == ["joints[jaws (b)].status"]
    asked = next(q for q in questions if q["id"] == "joints[jaws (b)].status")
    assert asked["question"].endswith("It always moves together with 'jaws' (x 1).")
    assert next(q for q in questions if q["id"] == "motions")["context"]["joints"] == ["lid_hinge", "jaws"]
    assert plan_for(jaws(inventory_path, mimic=False), inventory_path).joints[-1].mimic is None


def test_an_answer_about_the_leader_decides_the_follower(inventory_path, tmp_path):
    doc = jaws(inventory_path, mimic={"joint": "jaws", "multiplier": 2.0})
    doc["joints"][1]["limits"] = {"lower": None, "upper": None}
    contract = write_json(tmp_path / "contract.json", doc)
    write_interview(inventory_path, contract, tmp_path / "r0")
    kin = read_json(tmp_path / "r0" / "kinematics.json")
    for q in kin["questions"]:
        if q["id"] == "joints[jaws].limits":
            q["answer"] = [0.0, 0.006]
    write_json(tmp_path / "r0" / "kinematics.json", kin)
    apply_interview(inventory_path, contract, tmp_path / "r0")
    rows = {j["name"]: j for j in read_json(contract)["joints"]}
    assert (rows["jaws"]["limits"]["upper"], rows["jaws (b)"]["limits"]["lower"], rows["jaws (b)"]["limits"]["upper"]) == (0.006, 0.0, 0.012)


def test_an_orbit_is_two_slides_with_a_carrier_between(inventory_path, tmp_path):
    doc = shaker(inventory_path)
    result = build.build_package(inventory_path, doc, tmp_path / "pkg")
    report, robot = read_json(result["report_path"]), ET.parse(tmp_path / "pkg" / "base.urdf").getroot()
    u, v = (next(j for j in robot.findall("joint") if j.get("name") == f"shake ({part})") for part in "uv")
    assert (u.get("type"), u.find("parent").get("link"), u.find("child").get("link"), u.find("axis").get("xyz")) == (
        "prismatic", "base", "lid__orbit", "1 0 0")
    assert (v.find("parent").get("link"), v.find("child").get("link"), v.find("axis").get("xyz")) == ("lid__orbit", "lid", "0 1 0")
    limit = u.find("limit")
    assert (float(limit.get("lower")), float(limit.get("upper")), float(limit.get("effort"))) == pytest.approx((-0.0021, 0.0021, 42.0))
    assert float(limit.get("velocity")) == pytest.approx(1.05 * 2 * math.pi * 25 * 0.002)
    carrier = robot.find("link[@name='lid__orbit']")
    assert carrier is not None and carrier.find("visual") is None and float(carrier.find("inertial/mass").get("value")) > 0
    assert report["orbits"] == [{"name": "shake", "body": "lid", "joints": ["shake (u)", "shake (v)"], "normal": [0.0, 0.0, 1.0],
                                 "radius_m": 0.002, "frequency_hz": 25.0}]
    rows = {j["name"]: j for j in report["joints"]}
    assert rows["shake (u)"]["orbit"] == {"of": "shake", "part": "u", "radius_m": 0.002, "frequency_hz": 25.0, "phase_deg": 90}
    assert (rows["shake (v)"]["orbit"]["phase_deg"], rows["shake (v)"]["home"], rows["shake (v)"]["urdf_type"]) == (0, 0.0, "prismatic")
    assert report["counts"]["moving_joints"] == 2 and report["checks_passed"]
    assert {report["dynamics"]["joints"]["shake (u)"][k]["basis"] for k in ("effort", "velocity", "acceleration")} == {"calculated"}
    scene = read_json(tmp_path / "pkg" / "scene.json")
    assert scene["orbits"] == report["orbits"] and scene["articulations"][0]["carriers"] == ["lid__orbit"]
    assert scene["drives"]["shake (u)"]["orbit"]["part"] == "u" and scene["articulations"][0]["actuated"] == ["shake (u)", "shake (v)"]
    page = render_package(tmp_path / "pkg")
    text = (tmp_path / "pkg" / "review" / "review_data.js").read_text("utf-8")
    data = json.loads(text[text.index("{"):text.rindex("}") + 1])
    assert page and [b["name"] for b in data["bodies"] if b.get("carrier")] == ["lid__orbit"]
    assert [(j["name"], j["parent"], j["child"]) for j in data["joints"] if j.get("orbit")] == [
        ("shake (u)", "base", "lid__orbit"), ("shake (v)", "lid__orbit", "lid")]


def test_an_orbit_is_asked_as_an_orbit_and_takes_no_step(inventory_path):
    doc = shaker(inventory_path)
    questions = generate(doc, read_json(inventory_path))
    assert [q for q in ids(questions) if "shake" in q] == ["joints[shake].status"]
    assert "goes round a circle of radius 2 mm on 'base', 25 times a second, without turning" in next(
        q for q in questions if q["id"] == "joints[shake].status")["question"]
    assert "joints" not in ids(questions)
    doc["motions"] = {"steps": [{"joint": "shake", "to": 0.001, "start_s": 0}], "status": "inferred", "evidence": WHY}
    assert any("an orbit is played from its radius and frequency" in e for e in plan_for(doc, inventory_path).errors)
    assert any("an orbit needs orbit: {radius_m, frequency_hz}" in e
               for e in plan_for(shaker(inventory_path, orbit={"radius_m": 0.002}), inventory_path).errors)


RECORD = {"motions": [
    {"name": "jaws", "type": "prismatic", "axis": [1, 0, 0], "range": [0.0, 0.004],
     "drive": {"effort": 20.0, "effort_unit": "N", "velocity": 0.05, "velocity_unit": "m/s", "basis": "source",
               "evidence": [{"id": "E1", "title": "gripper data sheet", "url": "https://maker.example/gripper"}]}},
    {"name": "jaws (b)", "type": "prismatic", "with": "jaws", "axis": [1, 0, 0], "range": [0.0, 0.002]},
    {"name": "shake", "type": "orbit", "axis": [0, 0, 1], "radius_m": 0.002, "frequency_hz": 25.0,
     "drive": {"effort": 0.084, "effort_unit": "N*m", "velocity": 157.08, "velocity_unit": "rad/s", "basis": "estimate"}}]}


def recorded(inventory_path) -> dict:
    doc = jaws(inventory_path)
    doc["joints"][1]["limits"] = {"lower": 0.0, "upper": 0.004}
    doc["joints"][2].update(name="second jaw", limits={"lower": -0.002, "upper": 0.0},
                            evidence=[{"kind": "document", "ref": "jaws (b)", "text": "the other jaw"}])
    doc["joints"][0] = {"name": "shake", "type": "fixed", "parent": "base", "child": "lid", "status": "inferred",
                        "evidence": [{"kind": "document", "ref": "shake", "text": "orbit"}]}
    return doc


def test_the_record_couples_fills_drives_and_makes_the_orbit(inventory_path, tmp_path):
    doc = recorded(inventory_path)
    assert couple.missing(doc, RECORD) == ["coupling: joint second jaw must follow jaws (mimic)",
                                           "orbit: shake is an orbit in the CAD record and has no joint of type orbit"]
    notes = couple.apply(doc, RECORD)
    rows = {j["name"]: j for j in doc["joints"]}
    assert rows["second jaw"]["mimic"] == {"joint": "jaws", "multiplier": -0.5, "offset": 0.0}
    assert (rows["shake"]["type"], rows["shake"]["orbit"], rows["shake"]["axis"]) == ("orbit", {"radius_m": 0.002, "frequency_hz": 25.0}, [0, 0, 1])
    assert (rows["jaws"]["limits"]["effort"], rows["jaws"]["limits"]["velocity"]) == (20.0, 0.05)
    assert rows["jaws"]["evidence"][-1] == {"kind": "document", "ref": "jaws", "basis": "source", "url": "https://maker.example/gripper",
                                           "text": "the drive of 'jaws' in the CAD record: effort 20 N, velocity 0.05 m/s"}
    assert rows["shake"]["limits"] == {"effort": 0.084, "velocity": 157.08} and len(notes) == 4
    assert couple.missing(doc, RECORD) == [] and couple.apply(doc, RECORD) == [] and not plan_for(doc, inventory_path).errors
    apart = recorded(inventory_path)
    apart["joints"][2]["mimic"] = False
    couple.apply(apart, RECORD)
    assert apart["joints"][2]["mimic"] is False and not any("coupling" in c for c in couple.missing(apart, RECORD))
    gone = recorded(inventory_path)
    del gone["joints"][2]
    assert "coupling: jaws (b) moves with jaws in the CAD record, and jaws (b) has no joint of its own" in couple.missing(gone, RECORD)


CRANK = {"motions": [
    {"name": "lid_hinge", "type": "revolute", "axis": [0, 1, 0], "range": [0.0, 1.0]},
    {"name": "jaws", "type": "prismatic", "axis": [1, 0, 0], "range": [0.0, 0.004]},
    {"name": "jaws (b)", "type": "prismatic", "with": "lid_hinge", "axis": [-1, 0, 0], "range": [0.0, 0.004]}]}


def cranked(inventory_path) -> dict:
    doc = jaws(inventory_path)
    doc["joints"][0].update(limits={"lower": 0.0, "upper": 1.0, "effort": 2.0, "velocity": 3.0}, home=0.0, actuated=True)
    doc["joints"][2]["limits"] = {"lower": 0.0, "upper": 0.004}
    doc["motions"] = {"steps": [{"joint": "lid_hinge", "to": 1.0, "operation": "O1", "start_s": 0.0, "speed": 1.5},
                                {"joint": "jaws", "to": 0.004, "operation": "O2", "after": 0},
                                {"joint": "lid_hinge", "to": 0.0, "operation": "O3", "after": 1}], "status": "inferred", "evidence": WHY}
    return doc


def test_a_slide_that_moves_with_a_rotation_stands_on_its_own(inventory_path):
    doc = cranked(inventory_path)
    doc["joints"][0]["axis"] = CRANK["motions"][0]["axis"] = doc["joints"][0].get("axis") or [0, 1, 0]
    assert couple.missing(doc, CRANK) == ["sequence: joint jaws (b) moves with lid_hinge in the CAD record and cannot follow it in the model "
                                          "(a slide and a rotation): give it a step of its own that starts with each step of lid_hinge"]
    notes = couple.apply(doc, CRANK)
    row = doc["joints"][2]
    assert "mimic" not in row and row["actuated"] is True and len(notes) == 1 and "is not of its kind" in notes[0]
    assert row["limits"] == {"lower": 0.0, "upper": 0.004, "velocity": pytest.approx(0.012), "effort": pytest.approx(500.0)}
    assert "does not follow" in row["evidence"][-1]["text"] and "(0.004 m for 1 rad)" in row["evidence"][-1]["text"] and row["evidence"][-1]["ref"] == "jaws (b)"
    assert doc["motions"]["steps"] == [
        {"joint": "lid_hinge", "to": 1.0, "operation": "O1", "start_s": 0.0, "speed": 1.5},
        {"joint": "jaws (b)", "to": 0.004, "operation": "O1", "start_s": 0, "speed": pytest.approx(0.006)},
        {"joint": "jaws", "to": 0.004, "operation": "O2", "after": 0},
        {"joint": "lid_hinge", "to": 0.0, "operation": "O3", "after": 2},
        {"joint": "jaws (b)", "to": 0.0, "operation": "O3", "after": 2}]
    assert couple.missing(doc, CRANK) == [] and couple.apply(doc, CRANK) == [] and not plan_for(doc, inventory_path).errors
    written = cranked(inventory_path)
    written["joints"][2]["mimic"] = {"joint": "lid_hinge", "multiplier": 0.004, "offset": 0.0}
    assert any("a slide follows a slide" in e for e in plan_for(written, inventory_path).errors)
    couple.apply(written, CRANK)
    assert "mimic" not in written["joints"][2] and not plan_for(written, inventory_path).errors and len(written["motions"]["steps"]) == 5
    said = cranked(inventory_path)
    said["joints"][2]["mimic"] = False
    assert couple.apply(said, CRANK) == [] and len(said["motions"]["steps"]) == 3 and couple.missing(said, CRANK) == []
    own = cranked(inventory_path)
    own["motions"]["steps"].insert(1, {"joint": "jaws (b)", "to": 0.003, "operation": "O1", "after": 0})
    own["motions"]["steps"][2]["after"], own["motions"]["steps"][3]["after"] = 1, 2
    couple.apply(own, CRANK)
    assert [(s["joint"], s["to"], s["after"]) for s in own["motions"]["steps"] if s["joint"] == "jaws (b)"] == [("jaws (b)", 0.003, 0), ("jaws (b)", 0.0, 2)]


def test_the_tools_write_the_coupling_and_the_build_checks_it(inventory_path, tmp_path):
    contract = write_json(tmp_path / "contract.json", recorded(inventory_path))
    write_json(tmp_path / "documents.json", RECORD)
    write_interview(inventory_path, contract, tmp_path / "r0")
    doc = read_json(contract)
    assert doc["joints"][2]["mimic"]["joint"] == "jaws" and doc["joints"][0]["type"] == "orbit"
    assert read_json(tmp_path / "r0" / "kinematics.json")["contract_sha256"] == hashlib.sha256(contract.read_bytes()).hexdigest()
    assert "the tool, from the CAD record" in (tmp_path / "contract.log.jsonl").read_text("utf-8")
    gone = recorded(inventory_path)
    del gone["joints"][2]
    write_json(contract, gone)
    with pytest.raises(ContractError, match="coupling: jaws \\(b\\) moves with jaws"):
        build.run_job({"inventory_path": str(inventory_path), "contract_path": str(contract), "output_dir": str(tmp_path / "out"),
                       "review": False}, lambda _: None)
    assert read_json(tmp_path / "out" / "contract" / "report.json")["checks_failed"] == [
        "coupling: jaws (b) moves with jaws in the CAD record, and jaws (b) has no joint of its own",
        "orbit: shake is an orbit in the CAD record and has no joint of type orbit"]


def test_masses_and_drive_values_say_where_they_come_from(inventory_path, tmp_path):
    doc = jaws(inventory_path, mimic={"joint": "jaws"})
    doc["joints"][0]["limits"] = {"lower": 0.0, "upper": 1.9, "effort": 2.5, "velocity": 3.0}
    doc["joints"][0]["actuated"] = True
    record = {**RECORD, "parts": [
        {"part": "LID", "mass_kg": 0.5, "bought": True, "url": "https://maker.example/lid"},
        {"part": "HINGE_PIN", "material": "stainless steel A2"}, {"part": "SAMPLE", "material": "borosilicate glass"},
        {"part": "ISO 4762 M3x8", "mass_kg": 0.001, "bought": False}]}
    report = read_json(build.build_package(inventory_path, doc, tmp_path / "pkg", documents=record)["report_path"])
    dyn = report["dynamics"]
    pin = math.pi * 3**2 * 100 * 1e-9 * 7900
    assert dyn["bodies"]["lid"]["mass_kg"] == pytest.approx(0.5 + pin, rel=1e-4) and dyn["bodies"]["lid"]["basis"] == "source"
    assert "the mass the CAD record gives from the part's page" in dyn["bodies"]["lid"]["from"]
    assert dyn["bodies"]["sample"]["basis"] == "calculated" and "2230 kg/m^3" in dyn["bodies"]["sample"]["from"]
    assert dyn["bodies"]["jaw_a"] == {"mass_kg": pytest.approx(0.001), "basis": "estimate", "source": "document",
                                      "from": "0.001 kg: the mass the CAD record gives"}
    assert dyn["bodies"]["base"]["basis"] == "assumed" and report["bodies"]["base"]["density_assumed"]
    assert not report["bodies"]["lid"]["density_assumed"]
    assert any("density 2700" in a and "(in base)" in a for a in report["assumptions"])
    robot = ET.parse(tmp_path / "pkg" / "base.urdf").getroot()
    assert float(robot.find("link[@name='lid']/inertial/mass").get("value")) == pytest.approx(0.5 + pin, rel=1e-4)
    hinge, slide, second = (dyn["joints"][n] for n in ("lid_hinge", "jaws", "jaws (b)"))
    assert hinge["effort"] == {"value": 2.5, "used": 2.5, "basis": "estimate", "source": "contract",
                               "from": "the contract, no source named"}
    assert report["joints"][0]["values"]["effort"] == {
        "value": 2.5, "status": "inferred", "source": "contract", "basis": "the contract, no source named"}
    assert hinge["acceleration"]["basis"] == "calculated" and "moved inertia about the axis" in hinge["acceleration"]["from"]
    assert (slide["effort"]["basis"], slide["effort"]["from"]) == ("source", "the drive of 'jaws' in the CAD record")
    assert slide["acceleration"]["used"] == pytest.approx(20.0 / 0.001) and "moved mass 0.001 kg" in slide["acceleration"]["from"]
    assert second["acceleration"]["used"] == pytest.approx(20.0 / 0.001)
    scene = read_json(tmp_path / "pkg" / "scene.json")
    assert scene["drives"]["jaws"]["acceleration"] == pytest.approx(20000.0)
    assert dyn["counts"] == {"source": 5, "estimate": 4, "calculated": 4, "assumed": 1}
    doc["joints"][1]["limits"] = {"lower": 0.0, "upper": 0.004}
    doc["joints"][2]["limits"] = {}
    doc["bodies"][1].update(mass_kg=0.2, evidence=[*doc["bodies"][1]["evidence"],
                                                   {"kind": "interview", "ref": "bodies[lid].mass_kg", "text": "weighed"}])
    dyn = read_json(build.build_package(inventory_path, doc, tmp_path / "bare")["report_path"])["dynamics"]
    assert dyn["bodies"]["lid"] == {"mass_kg": pytest.approx(0.2), "basis": "source", "source": "interview",
                                    "from": "the mass the contract gives the body: the person's answer"}
    assert dyn["joints"]["jaws"]["effort"] == {
        "value": None, "used": 0.0, "basis": "assumed", "source": "assumption",
        "from": "nothing gives the force of the drive: URDF effort 0, which a simulator takes as no limit"}
    assert (dyn["joints"]["jaws"]["velocity"]["used"], dyn["joints"]["jaws"]["acceleration"]["used"]) == (1000.0, None)
    assert dyn["joints"]["jaws (b)"]["effort"]["from"].startswith("follows jaws: ")


def test_what_travels_with_an_item_is_a_body_of_its_own_without_collision(inventory_path, tmp_path):
    doc = good_contract(inventory_path)
    rides = {"goes_with": {"S01.2": ["ISO 4762 M3x8"]}}
    notes = couple.apply(doc, rides)
    plan = plan_for(doc, inventory_path)
    assert notes == ["with_S01_2: 1 parts that travel with the item of seat S01.2"] and not plan.errors
    assert len(plan.bodies["with_S01_2"].leaves) == 4 and set(plan.bodies["with_S01_2"].leaves) == plan.omit
    assert [(j.name, j.type) for j in plan.joints if j.child == "with_S01_2"] == [("with_S01_2", "fixed")] and couple.apply(doc, rides) == []


def test_densities_by_material():
    assert [couple.density_of(m) for m in ("stainless steel A2", "aluminium 6061", "POM-C", "PA66", "NBR 70", "PETG", "PUR cable",
                                           "steel", "polypropylene", "unobtainium", None)] == [
        7900.0, 2700.0, 1410.0, 1140.0, 1200.0, 1270.0, 1200.0, 7850.0, 905.0, None, None]
