import math
import xml.etree.ElementTree as ET

import pytest
from test_couple import jaws
from test_rigid import good_contract, make_inventory

from cadtwin.jsonio import read_json
from cadtwin.provenance import assumed_values, count_values
from cadtwin.rigid import build

SAID = {"kind": "interview", "text": "said"}
FREE = "the collision pieces: about +axis the child turns clear of every other body through half a turn"
CAD_POSE = {"value": 0.0, "status": "assumed", "source": "assumption",
            "basis": "the CAD pose: nothing gives the rest position"}
WIDENED = "; widened to the rest position and the motion steps"


@pytest.fixture(scope="module")
def inventory_path(tmp_path_factory):
    return make_inventory(tmp_path_factory.mktemp("box"))


def hulls(doc: dict) -> dict:
    doc["collision"]["default"] = "convex_hull_per_solid"
    return doc


def built(inventory_path, doc: dict, out) -> dict:
    return read_json(build.build_package(inventory_path, doc, out / "pkg")["report_path"])


def joint_limit(folder, name: str):
    robot = ET.parse(folder / "pkg" / "base.urdf").getroot()
    return next(j for j in robot.findall("joint") if j.get("name") == name).find("limit")


@pytest.fixture(scope="module")
def hinge_report(inventory_path, tmp_path_factory) -> dict:
    return built(inventory_path, hulls(good_contract(inventory_path)), tmp_path_factory.mktemp("hinge"))


def test_an_open_limit_becomes_the_free_arc_marked_as_assumed(inventory_path, tmp_path):
    report = built(inventory_path, hulls(good_contract(inventory_path)), tmp_path)
    hinge = report["joints"][0]
    assert (hinge["type"], hinge["urdf_type"]) == ("revolute", "revolute")
    assert hinge["limits"] == {"lower": 0.0, "upper": pytest.approx(math.pi)} and hinge["home"] == 0.0
    lower, upper = hinge["values"]["lower"], hinge["values"]["upper"]
    assert lower == {"value": 0.0, "status": "inferred", "source": "contract",
                     "basis": "the contract, no source named"}
    assert (upper["value"], upper["status"], upper["source"], upper["basis"]) == (
        pytest.approx(math.pi), "assumed", "assumption", FREE)
    assert hinge["values"]["home"] == CAD_POSE
    assert (hinge["values"]["actuated"]["status"], hinge["values"]["actuated"]["source"]) == ("unknown", None)
    assert [hinge["values"][k]["status"] for k in ("effort", "velocity", "acceleration")] == ["assumed"] * 3
    assert not any("limits" in p for p in report["pending"])
    assert f"joint lid_hinge: limits upper 3.14159 rad assumed: {FREE}" in report["assumptions"]
    assert report["counts"]["assumed_range_joints"] == 1
    scene = read_json(tmp_path / "pkg" / "scene.json")
    assert {a["name"]: a["assumed_range"] for a in scene["articulations"]} == {"base": ["lid_hinge"], "sample": []}
    joint = ET.parse(tmp_path / "pkg" / "base.urdf").getroot().find("joint")
    assert joint.get("type") == "revolute" and joint.find("axis") is not None
    limit = joint.find("limit")
    assert (limit.get("lower"), float(limit.get("upper"))) == ("0", pytest.approx(math.pi))


def test_both_limits_open_the_base_stops_the_lid_one_way(inventory_path, tmp_path):
    doc = hulls(good_contract(inventory_path))
    doc["joints"][0]["limits"] = {}
    report = built(inventory_path, doc, tmp_path)
    hinge = report["joints"][0]
    assert hinge["limits"] == {"lower": 0.0, "upper": pytest.approx(math.pi)}
    lower = hinge["values"]["lower"]
    assert lower["status"] == "assumed"
    assert lower["basis"].startswith("the collision pieces: about -axis the child meets 'base' within 5 deg")
    assert (report["counts"]["values"]["assumed"], report["counts"]["values"]["inferred"]) == (9, 0)


def test_a_slide_gets_the_clearance_along_its_axis(inventory_path, tmp_path):
    doc = hulls(good_contract(inventory_path))
    doc["bodies"][2]["detachable"] = False
    doc["joints"].append({"name": "sample_slide", "type": "prismatic", "parent": "base", "child": "sample",
                          "axis": [0, 0, 1], "limits": {}, "status": "inferred",
                          "evidence": [{"kind": "geometry", "ref": "SAMPLE", "text": "slides"}]})
    report = built(inventory_path, doc, tmp_path)
    slide = next(j for j in report["joints"] if j["name"] == "sample_slide")
    assert slide["limits"]["lower"] == pytest.approx(0.0, abs=1e-5)
    assert slide["limits"]["upper"] == pytest.approx(0.005, abs=2e-4)
    assert "meets 'base' after 0.0 mm" in slide["values"]["lower"]["basis"]
    assert "meets 'lid' after 5.0 mm" in slide["values"]["upper"]["basis"]
    assert report["counts"]["assumed_range_joints"] == 2
    assert float(joint_limit(tmp_path, "sample_slide").get("upper")) == pytest.approx(0.005, abs=2e-4)


def test_a_range_is_widened_to_the_motion_steps(inventory_path, tmp_path):
    doc = hulls(good_contract(inventory_path))
    doc["joints"][0].update(actuated=True, limits={"lower": 0.0, "upper": None, "effort": 2.0, "velocity": 1.0})
    doc["motions"] = {"steps": [{"joint": "lid_hinge", "to": 4.0, "start_s": 0}], "status": "inferred",
                      "evidence": [SAID]}
    upper = built(inventory_path, doc, tmp_path)["joints"][0]["values"]["upper"]
    assert upper["value"] == 4.0 and upper["basis"].endswith(WIDENED)


def test_a_follower_takes_the_assumed_range_of_its_leader(inventory_path, tmp_path):
    doc = jaws(inventory_path, mimic={"joint": "jaws", "multiplier": -0.5, "offset": 0.001})
    doc["joints"][1]["limits"] = {"effort": 20.0, "velocity": 0.05}
    report = built(inventory_path, doc, tmp_path)
    rows = {j["name"]: j for j in report["joints"]}
    lead, follow = rows["jaws"]["limits"], rows["jaws (b)"]
    assert lead["lower"] < 0 < lead["upper"]
    expected = sorted((-0.5 * lead["lower"] + 0.001, -0.5 * lead["upper"] + 0.001))
    assert [follow["limits"]["lower"], follow["limits"]["upper"]] == pytest.approx(expected)
    assert follow["values"]["upper"]["status"] == "assumed"
    assert follow["values"]["upper"]["basis"].startswith("follows jaws: ")
    assert report["counts"]["assumed_range_joints"] == 3


def test_the_marks_are_counted_per_joint_and_body(hinge_report):
    counts = count_values(hinge_report)
    assert counts["total"] == {"confirmed": 0, "inferred": 1, "assumed": 8, "unknown": 1}
    assert counts["total"] == hinge_report["counts"]["values"]
    assert counts["joints"] == {"lid_hinge": {"confirmed": 0, "inferred": 1, "assumed": 5, "unknown": 1}}
    one = {"confirmed": 0, "inferred": 0, "assumed": 1, "unknown": 0}
    assert counts["bodies"] == {"base": one, "lid": one, "sample": one}
    rows = assumed_values(hinge_report)
    assert [(r["kind"], r["owner"], r["key"]) for r in rows] == [
        ("joint", "lid_hinge", "upper"), ("joint", "lid_hinge", "home"), ("joint", "lid_hinge", "effort"),
        ("joint", "lid_hinge", "velocity"), ("joint", "lid_hinge", "acceleration"),
        ("body", "base", "mass_kg"), ("body", "lid", "mass_kg"), ("body", "sample", "mass_kg")]
    assert all(set(r) == {"owner", "kind", "key", "value", "basis"} and r["basis"] for r in rows)


def test_answered_values_count_as_confirmed(inventory_path, tmp_path):
    doc = hulls(good_contract(inventory_path))
    doc["joints"][0].update(limits={"lower": 0.0, "upper": 1.9}, home=0.1, actuated=False, evidence=[
        *doc["joints"][0]["evidence"], {**SAID, "ref": "joints[lid_hinge].limits"},
        {**SAID, "ref": "joints[lid_hinge].home"}, {**SAID, "ref": "joints[lid_hinge].actuated"}])
    doc["bodies"][1].update(mass_kg=0.2, evidence=[*doc["bodies"][1]["evidence"],
                                                   {**SAID, "ref": "bodies[lid].mass_kg"}])
    report = built(inventory_path, doc, tmp_path)
    values = report["joints"][0]["values"]
    assert {k: (v["status"], v["source"]) for k, v in values.items()} == {
        "lower": ("confirmed", "interview"), "upper": ("confirmed", "interview"),
        "home": ("confirmed", "interview"), "actuated": ("confirmed", "interview"),
        "effort": ("inferred", "calculation"), "velocity": ("assumed", "assumption"),
        "acceleration": ("assumed", "assumption")}
    assert values["home"]["value"] == 0.1 and report["joints"][0]["home"] == 0.1
    assert report["bodies"]["lid"]["values"]["mass_kg"] == {
        "value": 0.2, "status": "confirmed", "source": "interview",
        "basis": "the mass the contract gives the body: the person's answer"}
    assert report["counts"]["values"] == {"confirmed": 5, "inferred": 1, "assumed": 4, "unknown": 0}
    assert report["counts"]["assumed_range_joints"] == 0
    assert not any(a.startswith("joint lid_hinge: limits") for a in report["assumptions"])
