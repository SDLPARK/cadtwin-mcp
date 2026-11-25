import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import trimesh
from test_rigid import good_contract, make_inventory

from cadtwin.jsonio import read_json
from cadtwin.rigid import build
from cadtwin.rigid.questions import generate
from cadtwin.rigid.removal import collision_files, removal_plans
from cadtwin.rigid.review import _joint, render_package


@pytest.fixture(scope="module")
def inventory_path(tmp_path_factory):
    return make_inventory(tmp_path_factory.mktemp("box"))


def review_data(page: Path) -> dict:
    text = page.with_name("review_data.js").read_text("utf-8")
    assert text.startswith("window.CADTWIN_REVIEW = ")
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def test_review_page_lists_bodies_joints_and_status(inventory_path, tmp_path):
    result = build.build_package(inventory_path, good_contract(inventory_path), tmp_path / "pkg")
    page = Path(render_package(Path(result["package_dir"])))
    folder = page.parent
    for name in ("review_data.js", "viewer.js", "three.min.js", "OrbitControls.js", "LICENSE-three.txt"):
        assert (folder / name).is_file()
    html_text = page.read_text("utf-8")
    assert '<html lang="en">' in html_text and "<title>Review: pkg</title>" in html_text
    assert "http" not in html_text.lower() and "Kinematic preview, not a simulation." in html_text
    data = review_data(page)
    bodies = {b["name"]: b for b in data["bodies"]}
    assert set(bodies) == {"base", "lid", "sample"} and bodies["sample"]["detachable"]
    assert all(b["visual"]["n"] > 0 for b in bodies.values())
    assert bodies["lid"]["evidence"][0] == "assembly HINGED_BOX/LID_ASSY: lid and pin form one sub-assembly"
    hinge = next(j for j in data["joints"] if j["name"] == "lid_hinge")
    assert hinge["limits"] == [0.0, pytest.approx(math.pi)] and hinge["assumed_range"]
    assert hinge["upper"] == pytest.approx(math.pi)
    assert "turns clear of every other body" in hinge["range_basis"]
    assert hinge["origin"] == pytest.approx([0, 0.08, 0.025])
    assert data["spaces"][0]["name"] == "pocket" and data["spaces"][0]["points"]
    questions = read_json(Path(result["report_path"]))["questions"]
    assert questions == generate(good_contract(inventory_path), read_json(inventory_path))
    assert data["questions"] == [{"id": q["id"], "text": q["question"], "current": q["current"]}
                                 for q in questions]
    assert [q["id"] for q in questions] == [
        "joints[lid_hinge].limits", "joints[lid_hinge].home", "bodies[lid].mass_kg", "bodies[sample].mass_kg",
        "joints[lid_hinge].actuated", "joints[lid_hinge].effort_velocity", "joints[lid_hinge].acceleration",
        "motions", "defaults.density_kg_m3"]
    assert hinge["actuated"] is None
    assert data["counts"] == {"bodies": 3, "joints": 1, "spaces": 1} and data["package"] == "pkg"
    assert not {"lang", "texts", "asked", "pending"} & set(data)


def test_review_page_names_the_model_above_its_variant_folder(inventory_path, tmp_path):
    build.build_package(inventory_path, good_contract(inventory_path), tmp_path / "box" / "contract")
    page = Path(render_package(tmp_path / "box" / "contract"))
    assert "<title>Review: box</title>" in page.read_text("utf-8") and review_data(page)["package"] == "box"


def test_review_page_plans_the_removal_of_the_sample(inventory_path, tmp_path):
    doc = good_contract(inventory_path)
    data = review_data(Path(render_package(Path(build.build_package(inventory_path, doc, tmp_path / "a")
                                                      ["package_dir"]))))
    plan = data["removal"]["plans"][0]
    assert (plan["body"], plan["support"], plan["direction"]) == ("sample", "base", [0, 0, 1])
    assert plan["joint_state"] == {"lid_hinge": pytest.approx(math.pi)}
    assert {b["name"]: b["support"] for b in data["bodies"]} == {"base": None, "lid": None, "sample": "base"}
    doc["joints"][0]["limits"]["upper"] = 1.5
    data = review_data(Path(render_package(Path(build.build_package(inventory_path, doc, tmp_path / "b")
                                                      ["package_dir"]))))
    plan = data["removal"]["plans"][0]
    assert plan["joint_state"] == {"lid_hinge": 1.5} and plan["direction"] == [0, 0, 1]
    assert 0.01 < plan["distance"] < 0.05 and data["removal"]["tolerance_m"] == 0.0005


def box(low, high):
    mesh = trimesh.creation.box(extents=(np.subtract(high, low)) / 1000)
    mesh.apply_translation(np.add(low, high) / 2000)
    return mesh


def write_pieces(folder: Path, shapes: dict) -> None:
    (folder / "meshes").mkdir(parents=True)
    for name, parts in shapes.items():
        for k, part in enumerate(parts):
            part.export(folder / "meshes" / f"{name}_c{k:03d}.obj")


def _drawer_package(folder: Path) -> tuple[dict, list]:
    shapes = {"cabinet": [box((0, 0, 0), (300, 300, 10)), box((0, 0, 190), (300, 300, 200)),
                          box((0, 290, 10), (300, 300, 190)), box((0, 0, 10), (10, 300, 190)),
                          box((290, 0, 10), (300, 300, 190)), box((320, 0, 0), (420, 100, 10)),
                          box((320, 0, 90), (420, 100, 100)), box((320, 0, 10), (330, 100, 90)),
                          box((410, 0, 10), (420, 100, 90)), box((330, 0, 10), (410, 10, 90)),
                          box((330, 90, 10), (410, 100, 90))],
              "drawer": [box((20, 0, 10), (280, 280, 15)), box((20, 0, 15), (25, 280, 100)),
                         box((275, 0, 15), (280, 280, 100)), box((25, 0, 15), (275, 5, 100)),
                         box((25, 275, 15), (275, 280, 100))],
              "vial_in": [box((100, 100, 15), (120, 120, 80))],
              "vial_top": [box((100, 100, 200), (120, 120, 260))],
              "vial_safe": [box((360, 40, 10), (380, 60, 60))],
              "tray": [box((150, 100, 200), (250, 200, 205))], "cup": [box((190, 140, 205), (210, 160, 245))]}
    write_pieces(folder, shapes)
    bodies = {name: {"frame_origin_world_m": [0, 0, 0], "detachable": name not in ("cabinet", "drawer")}
              for name in shapes}
    joint = {"name": "j_drawer", "type": "prismatic", "parent": "cabinet", "child": "drawer",
             "axis": [0, -1, 0], "origin_m": [0, 0, 0], "limits": {"lower": 0.0, "upper": 0.25}}
    return bodies, [_joint(joint, bodies)]


def test_removal_plans_try_the_zero_pose_then_each_joint(tmp_path):
    bodies, joints = _drawer_package(tmp_path)
    plans = {p["body"]: p for p in removal_plans(tmp_path, bodies, joints)}
    assert plans["vial_top"] == {"body": "vial_top", "support": "cabinet", "joint_state": {},
                                 "direction": [0, 0, 1], "distance": pytest.approx(0.0686, abs=1e-3)}
    assert plans["vial_in"]["support"] == "drawer" and plans["vial_in"]["joint_state"] == {"j_drawer": 0.25}
    assert plans["vial_in"]["direction"] == [0, 0, 1]
    assert plans["vial_safe"] == {"body": "vial_safe", "support": "cabinet", "path": None}
    assert plans["cup"]["support"] == "tray" and plans["tray"]["direction"] == [0, 0, 1]
    assert plans["tray"]["distance"] > 0.045
    late = removal_plans(tmp_path, bodies, joints, total_seconds=0)
    assert all(p["timed_out"] and p["path"] is None for p in late)


def test_collision_pieces_past_999_are_listed_in_order(tmp_path):
    for name in ("arm_c1000.obj", "arm_c002.obj", "arm_c999.obj", "arm_c_c001.obj", "arm_visual.stl",
                 "arm_c01.obj"):
        (tmp_path / name).write_text("")
    assert {k: [p.name for p in v] for k, v in collision_files(tmp_path).items()} == {
        "arm": ["arm_c002.obj", "arm_c999.obj", "arm_c1000.obj"], "arm_c": ["arm_c_c001.obj"]}


def test_a_cup_walled_in_under_a_roof_is_lifted_then_slid_out(tmp_path):
    walls = [((100, 100, 10), (200, 105, 40)), ((100, 195, 10), (200, 200, 40)),
             ((100, 105, 10), (105, 195, 40)), ((195, 105, 10), (200, 195, 40))]
    posts = [((x, y, 10), (x + 10, y + 10, 120)) for x in (0, 290) for y in (0, 290)]
    base = [box((0, 0, 0), (300, 300, 10)), box((0, 0, 120), (300, 300, 130))]
    base += [box(*corners) for corners in walls + posts]
    write_pieces(tmp_path, {"base": base, "cup": [box((140, 140, 10), (160, 160, 50))]})
    bodies = {"base": {"frame_origin_world_m": [0, 0, 0]}, "cup": {"frame_origin_world_m": [0, 0, 0],
                                                                    "detachable": True}}
    plan = removal_plans(tmp_path, bodies, [])[0]
    assert plan["joint_state"] == {} and plan["direction"] == [0, 0, 1] and 0.0295 < plan["distance"] < 0.035
    assert plan["then"]["direction"] == [1, 0, 0] and plan["then"]["distance"] > 0.02


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_review_viewer_kinematics():
    assets = Path(render_package.__code__.co_filename).with_name("review_assets")
    run = subprocess.run(["node", str(Path(__file__).with_name("review_kinematics.js")), str(assets)],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and "kinematics ok" in run.stdout, run.stderr


def test_review_page_drops_answered_questions(inventory_path, tmp_path):
    from test_questions import fill, open_contract

    from cadtwin.jsonio import write_json
    from cadtwin.rigid.questions import apply_interview, write_interview

    contract = write_json(tmp_path / "contract.json", open_contract(inventory_path))
    write_interview(inventory_path, contract, tmp_path / "interview")
    fill(tmp_path / "interview", {"up_axis": ("+Z", "lid on top")})
    apply_interview(inventory_path, contract, tmp_path / "interview")
    result = build.build_package(inventory_path, read_json(contract), tmp_path / "pkg",
                                 contract_path=contract)
    data = review_data(Path(render_package(Path(result["package_dir"]))))
    assert data["version"] == 2 and data["questions"][0]["id"] == "bodies[lid].status"
    assert "up_axis" not in {q["id"] for q in data["questions"]} and len(data["questions"]) == 14
