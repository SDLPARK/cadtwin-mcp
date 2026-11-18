"""Splits are drawn, asked and cut only after the user's yes."""

import copy
import math
from pathlib import Path

import pytest
from test_questions import fill, open_contract
from test_rigid import make_inventory

from cadtwin.jsonio import read_json, sha256_file, write_json
from cadtwin.rigid import build
from cadtwin.rigid.contract import draft_contract, plan_summary, record_version, resolve_contract
from cadtwin.rigid.inventory import inventory_step
from cadtwin.rigid.questions import apply_interview, write_interview
from cadtwin.rigid.select import Index
from cadtwin.rigid.split import cut_inventory, part_step, read_step_m, write_step_mm

PLATE_M3 = 0.1 * 0.08 * 0.02 - math.pi * 0.015**2 * 0.015
DRAWER_M3 = 0.03 * 0.08 * 0.02
SAID = {
    "kind": "interview",
    "ref": "bodies[lid].status",
    "text": "the right end of the base plate is a drawer that slides out",
}


@pytest.fixture(scope="module")
def inventory_path(tmp_path_factory):
    return make_inventory(tmp_path_factory.mktemp("box"))


def with_split(inventory_path, **change) -> dict:
    doc = open_contract(inventory_path)
    doc["splits"] = [
        {
            "name": "drawer",
            "select": [{"path": "HINGED_BOX/BASE_PLATE"}],
            "region": [{"point_m": [0.07, 0, 0], "normal": [1, 0, 0]}],
            "purpose": "the drawer slides out along +X",
            "status": "inferred",
            "evidence": [SAID],
            **change,
        }
    ]
    return doc


def ask_and_answer(inventory_path, contract, folder, answer, text="", follow_up=""):
    write_interview(inventory_path, contract, folder, follow_up)
    fill(folder, {"splits[drawer].status": (answer, text)})
    return apply_interview(inventory_path, contract, folder)


def test_split_rows_are_checked(inventory_path, tmp_path):
    def errors(**change):
        return resolve_contract(with_split(inventory_path, **change), Index(read_json(inventory_path))).errors

    assert errors() == []
    assert errors(select=[{"name": "ISO 4762 M3x8"}]) == ["split drawer: select must match one leaf, not 4"]
    assert errors(region=[]) == [
        "split drawer: region must be a non-empty list of half-spaces {point_m, normal}"
    ]
    assert errors(region=[{"point_m": [0, 0, 0], "normal": [0, 0, 0]}]) == [
        "split drawer: region[0] needs point_m and a non-zero normal, three finite numbers each"
    ]
    assert errors(evidence=[{"kind": "geometry", "ref": "plate", "text": "a seam"}]) == [
        "split drawer: a split needs interview evidence: the user's words that call for it"
    ]
    contract = write_json(
        tmp_path / "contract.json",
        with_split(inventory_path, region=[{"point_m": [0.5, 0, 0], "normal": [1, 0, 0]}]),
    )
    record_version(contract, "agent", "split")
    with pytest.raises(ValueError, match="the region of split 'drawer' does not reach the part"):
        write_interview(inventory_path, contract, tmp_path / "round0")
    assert not (tmp_path / "round0" / "kinematics.json").exists()


def test_a_split_is_drawn_asked_and_cut_after_yes(inventory_path, tmp_path):
    contract = write_json(tmp_path / "contract.json", with_split(inventory_path))
    record_version(contract, "agent", "split proposed")
    source = read_json(inventory_path)
    plan = resolve_contract(read_json(contract), Index(source))
    assert plan.errors == [] and [(s.name, s.cut) for s in plan.splits] == [("drawer", False)]
    assert "split drawer: not cut (no yes from the user)" in plan_summary(plan)["pending"]
    with pytest.raises(ValueError, match="no split has the user's yes yet"):
        cut_inventory(inventory_path, contract, tmp_path / "early")

    folder = tmp_path / "round0"
    write_interview(inventory_path, contract, folder)
    question = next(q for q in read_json(folder / "kinematics.json")["questions"] if q["rule"] == "split")
    context = question["context"]
    assert (question["id"], question["kind"], question["options"]) == (
        "splits[drawer].status",
        "confirm",
        ["yes", "no"],
    )
    assert (
        context["leaf"] == "HINGED_BOX/BASE_PLATE" and context["purpose"] == "the drawer slides out along +X"
    )
    assert [p["name"] for p in context["pieces"]] == ["drawer", "rest"]
    assert context["pieces"][0]["volume_m3"] == pytest.approx(DRAWER_M3, rel=1e-6)
    assert context["pieces"][0]["bbox_size_m"] == pytest.approx([0.03, 0.08, 0.02])
    assert context["volume_kept"] == pytest.approx(1, abs=1e-6)
    page = Path(context["preview"])
    assert page == (folder / "split_drawer.html").resolve() and "THREE.OrbitControls" in page.read_text(
        "utf-8"
    )

    fill(folder, {"splits[drawer].status": ("yes", "yes, cut it there")})
    assert apply_interview(inventory_path, contract, folder)["applied"] == 1
    doc = read_json(contract)
    assert doc["splits"][0]["status"] == "confirmed"
    assert doc["splits"][0]["evidence"][-1] == {
        "kind": "interview",
        "ref": "splits[drawer].status",
        "text": "yes, cut it there",
    }
    assert (
        "split drawer is confirmed but this inventory is not cut; rigid_split writes the cut inventory"
        in resolve_contract(doc, Index(source)).issues
    )

    cut = cut_inventory(inventory_path, contract, tmp_path / "cut")
    assert cut["cut"] == ["drawer"] and cut["waiting"] == []
    pieces = cut["leaves"][0]["pieces"]
    assert [p["path"] for p in pieces] == ["HINGED_BOX/BASE_PLATE/drawer", "HINGED_BOX/BASE_PLATE/rest"]
    assert [p["valid"] for p in pieces] == [True, True]
    assert sum(p["volume_m3"] for p in pieces) == pytest.approx(PLATE_M3, rel=1e-6)
    assert Path(cut["leaves"][0]["step"]).is_file()
    new = read_json(cut["inventory_path"])
    assert new["source"] == source["source"] and read_json(inventory_path) == source
    assert new["split_from"]["sha256"] == sha256_file(inventory_path)
    assert new["summary"]["leaf_occurrences"] == source["summary"]["leaf_occurrences"] + 1
    assert new["splits"][0]["approved"]["question_id"] == "splits[drawer].status"

    doc["bodies"].append(
        {
            "name": "drawer",
            "select": [{"path": "HINGED_BOX/BASE_PLATE/drawer"}],
            "status": "inferred",
            "evidence": [SAID],
        }
    )
    doc["joints"].append(
        {
            "name": "drawer_slide",
            "type": "prismatic",
            "parent": "base",
            "child": "drawer",
            "axis": [1, 0, 0],
            "limits": {"lower": 0.0, "upper": 0.03},
            "home": 0.0,
            "status": "inferred",
            "evidence": [SAID],
        }
    )
    index = Index(new)
    plan = resolve_contract(doc, index, new["source"]["sha256"])
    assert plan.errors == [] and [(s.name, s.cut) for s in plan.splits] == [("drawer", True)]
    assert sorted(index.occurrences[leaf]["name"] for leaf in plan.bodies["base"].leaves) == [
        "ISO 4762 M3x8"
    ] * 4 + ["rest"]
    moved = copy.deepcopy(doc)
    moved["splits"][0]["region"][0]["point_m"] = [0.06, 0, 0]
    assert resolve_contract(moved, index).errors == [
        "split drawer: changed after this inventory was cut; cut the source inventory again"
    ]

    doc["collision"]["default"] = "convex_hull"
    built = build.build_package(Path(cut["inventory_path"]), doc, tmp_path / "package")
    report = read_json(built["report_path"])
    assert [s["name"] for s in report["splits"]] == ["drawer"]
    assert report["bodies"]["drawer"]["leaf_names"] == ["drawer"]
    assert report["bodies"]["drawer"]["mass_kg"] == pytest.approx(DRAWER_M3 * 2700, rel=1e-6)
    pieces_step = read_json(
        inventory_step(Path(cut["leaves"][0]["step"]), tmp_path / "step")["inventory_path"]
    )
    boxes = {o["name"]: o["bbox_world_m"] for o in pieces_step["occurrences"] if not o["is_assembly"]}
    assert boxes["drawer"]["min"] == pytest.approx([0.07, 0, 0], abs=1e-6)
    with pytest.raises(ValueError, match="already cut"):
        cut_inventory(cut["inventory_path"], contract, tmp_path / "again")


def test_no_cut_without_the_users_yes_to_the_split_as_asked(inventory_path, tmp_path):
    contract = write_json(tmp_path / "contract.json", with_split(inventory_path, status="confirmed"))
    record_version(contract, "agent", "confirmed by the agent itself")
    with pytest.raises(ValueError, match="the user never answered yes"):
        cut_inventory(inventory_path, contract, tmp_path / "cut1")

    write_json(contract, with_split(inventory_path))
    record_version(contract, "agent", "asked properly")
    ask_and_answer(inventory_path, contract, tmp_path / "round0", "no", "keep the plate whole")
    assert read_json(contract)["splits"][0]["status"] == "pending"
    with pytest.raises(ValueError, match=r"no split has the user's yes yet \(asked: drawer\)"):
        cut_inventory(inventory_path, contract, tmp_path / "cut2")

    write_json(contract, with_split(inventory_path))
    record_version(contract, "agent", "asked again")
    ask_and_answer(inventory_path, contract, tmp_path / "round0b", "yes")
    doc = read_json(contract)
    doc["splits"][0]["region"][0]["point_m"] = [0.08, 0, 0]
    write_json(contract, doc)
    record_version(contract, "agent", "moved after the yes")
    with pytest.raises(ValueError, match="changed after the user answered yes"):
        cut_inventory(inventory_path, contract, tmp_path / "cut3")


def test_a_split_proposed_after_round_0_is_asked_in_the_follow_up(inventory_path, tmp_path):
    contract = write_json(tmp_path / "contract.json", open_contract(inventory_path))
    record_version(contract, "agent", "draft")
    first = tmp_path / "round0"
    write_interview(inventory_path, contract, first)
    fill(first, {"bodies[lid].status": ("no", SAID["text"])})
    apply_interview(inventory_path, contract, first)
    doc = read_json(contract)
    doc["splits"] = with_split(inventory_path)["splits"]
    write_json(contract, doc)
    record_version(contract, "agent", "split from bodies[lid].status")

    second = tmp_path / "round1"
    result = ask_and_answer(inventory_path, contract, second, "yes", "yes", first / "applied.json")
    asked = [q for q in read_json(second / "kinematics.json")["questions"] if q["rule"] == "split"]
    assert [(q["id"], q["reason"], q["follow_up_of"]) for q in asked] == [
        ("splits[drawer].status", "new", "bodies[lid].status")
    ]
    assert result["round"] == 1 and result["applied"] == 1
    assert cut_inventory(inventory_path, contract, tmp_path / "cut")["cut"] == ["drawer"]


def _piece(step, path, move_mm=0.0):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec

    piece = BRepAlgoAPI_Common(read_step_m(step), BRepPrimAPI_MakeBox(gp_Pnt(0.07, -1, -1), 1, 2, 2).Shape()).Shape()
    move = gp_Trsf()
    move.SetTranslation(gp_Vec(move_mm / 1000, 0, 0))
    return write_step_mm(BRepBuilderAPI_Transform(piece, move, True).Shape(), path)


def test_a_piece_cut_in_a_cad_program_is_checked_and_cut_after_yes(inventory_path, tmp_path):
    exported = part_step(inventory_path, "HINGED_BOX/BASE_PLATE", tmp_path / "plate.step")
    assert exported["unit"] == "mm" and len(exported["solids"]) == 1
    assert any(c["radius_mm"] == pytest.approx(15) for c in exported["cylinders"])
    wrong = _piece(tmp_path / "plate.step", tmp_path / "moved.step", move_mm=5)
    contract = write_json(tmp_path / "contract.json", with_split(
        inventory_path, method="pieces", region=None, step_path=str(wrong), step_sha256=sha256_file(wrong)))
    record_version(contract, "agent", "moved piece")
    with pytest.raises(ValueError, match="lies in what is left of the part"):
        write_interview(inventory_path, contract, tmp_path / "bad")

    good = _piece(tmp_path / "plate.step", tmp_path / "drawer.step")
    assert resolve_contract(with_split(inventory_path, method="pieces", region=None, step_path=str(good)),
                            Index(read_json(inventory_path))).errors == [
        f"split drawer: step_sha256 must be the file's SHA-256 ({sha256_file(good)})"]
    write_json(contract, with_split(inventory_path, method="pieces", region=None, step_path=str(good),
                                    step_sha256=sha256_file(good), cad_tool="python"))
    record_version(contract, "agent", "piece cut with code")
    ask_and_answer(inventory_path, contract, tmp_path / "round0", "yes", "yes")
    pieces = cut_inventory(inventory_path, contract, tmp_path / "cut")["leaves"][0]["pieces"]
    assert [p["name"] for p in pieces] == ["drawer", "rest"]
    assert pieces[0]["volume_m3"] == pytest.approx(DRAWER_M3, rel=1e-6)
    assert sum(p["volume_m3"] for p in pieces) == pytest.approx(PLATE_M3, rel=1e-6)
    _piece(tmp_path / "plate.step", good, move_mm=0.001)
    with pytest.raises(ValueError, match="step_sha256 must be the file's SHA-256"):
        cut_inventory(inventory_path, contract, tmp_path / "cut2")
    doc = read_json(contract)
    doc["splits"][0]["step_sha256"] = sha256_file(good)
    write_json(contract, doc)
    record_version(contract, "agent", "new piece file")
    with pytest.raises(ValueError, match="changed after the user answered yes"):
        cut_inventory(inventory_path, contract, tmp_path / "cut3")


def test_a_leaf_of_two_solids_splits_without_cutting(tmp_path):
    from OCP.BRep import BRep_Builder
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    from OCP.TopoDS import TopoDS_Compound
    from fixtures import _translation, _write, _writer_parts

    doc, tool, name = _writer_parts()
    servo, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(servo)
    builder.Add(servo, BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 30, 20, 30).Shape())
    builder.Add(servo, BRepPrimAPI_MakeBox(gp_Pnt(5, 5, 32), 20, 10, 3).Shape())
    root = name(tool.NewShape(), "ROBOT")
    tool.AddComponent(root, name(tool.AddShape(servo, False), "SERVO"), _translation(0, 0, 0))
    tool.UpdateAssemblies()
    inventory = inventory_step(_write(doc, tmp_path / "servo.step", "MM"), tmp_path / "inv")["inventory_path"]
    assert [s["volume_mm3"] for s in part_step(inventory, "ROBOT/SERVO", tmp_path / "servo_part.step")["solids"]] \
        == pytest.approx([18000, 600])
    row = {"name": "horn", "select": [{"path": "ROBOT/SERVO"}], "method": "solids", "solids": [2],
           "status": "inferred", "evidence": [SAID]}
    contract = write_json(tmp_path / "contract.json", {**draft_contract(read_json(inventory)), "splits": [row]})
    record_version(contract, "agent", "horn")
    write_interview(inventory, contract, tmp_path / "round0")
    fill(tmp_path / "round0", {"splits[horn].status": ("yes", "the horn turns")})
    apply_interview(inventory, contract, tmp_path / "round0")
    pieces = cut_inventory(inventory, contract, tmp_path / "cut")["leaves"][0]["pieces"]
    assert [(p["name"], round(p["volume_m3"] * 1e9)) for p in pieces] == [("horn", 600), ("rest", 18000)]
