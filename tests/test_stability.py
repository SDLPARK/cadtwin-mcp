"""Bodies that would not stay as drawn: open-surface parts, bodies touching nothing, free objects not held up."""

import json

import numpy as np
import pytest
from fixtures import _translation, _write, _writer_parts
from test_questions import fill, statuses

from cadtwin.jsonio import read_json, write_json
from cadtwin.rigid.contract import draft_contract
from cadtwin.rigid.inventory import inventory_step
from cadtwin.rigid.questions import SUPPORT, apply_interview, generate, stability_findings, write_interview
from cadtwin.rigid.review import _changes, _interview

# name: (size mm, place mm); "lid" is one open face
PIECES = {"table": ((200, 200, 10), (0, 0, 0)), "block": ((20, 20, 20), (20, 20, 10)),
          "hover": ((20, 20, 20), (60, 20, 50)), "post": ((10, 10, 100), (100, 0, 10)),
          "shelf": ((60, 40, 4), (110, 0, 60)), "ledge": ((10, 40, 5), (160, 0, 75)),
          "shelf2": ((60, 40, 4), (110, 0, 80)), "orphan": ((10, 10, 10), (20, 150, 200))}


def write_scene(path, moved_block=False, with_orphan=True):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    doc, tool, name = _writer_parts()
    root = name(tool.NewShape(), "rig")
    for key, (size, place) in PIECES.items():
        if key == "orphan" and not with_orphan:
            continue
        if key == "block" and moved_block:
            place = (40, 20, 10)
        label = name(tool.AddShape(BRepPrimAPI_MakeBox(*map(float, size)).Shape(), False), key)
        tool.AddComponent(root, label, _translation(*place))
    face = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 0.0, 30.0, 0.0, 30.0).Face()
    tool.AddComponent(root, name(tool.AddShape(face, False), "lid"), _translation(150, 150, 10))
    tool.UpdateAssemblies()
    return _write(doc, path, "MM")


def leaf(inventory, product):
    return next(o["occurrence_id"] for o in inventory["occurrences"]
                if not o["is_assembly"] and o["product_name"] == product)


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    folder = tmp_path_factory.mktemp("stability")
    step = write_scene(folder / "rig.step")
    inventory_path = inventory_step(step, folder / "inventory")["inventory_path"]
    inventory = read_json(inventory_path)
    doc = draft_contract(inventory)
    doc["up_axis"] = {"axis": "+Z", "status": "inferred", "evidence": [{"kind": "geometry", "text": "table at the bottom"}]}
    for key in ("block", "hover", "shelf", "shelf2", "orphan"):
        doc["bodies"].append({"name": key, "select": [leaf(inventory, key)], "status": "inferred",
                              "detachable": key != "orphan",
                              "evidence": [{"kind": "part_name", "text": key}]})
    contract = folder / "contract.json"
    write_json(contract, doc)
    return folder, inventory_path, inventory, contract


def test_findings_name_each_kind(scene):
    folder, inventory_path, inventory, contract = scene
    found = stability_findings(inventory_path, inventory, read_json(contract))
    assert found["broken"] == {"base": [leaf(inventory, "lid")]}
    assert found["floating"] == ["orphan"]
    assert found["unsupported"] == {"hover": "it touches nothing", "shelf": "nothing under it",
                                    "shelf2": "only one side rests on something"}
    assert "block" not in found["unsupported"] and "support" in found["checked"]


def test_no_support_check_without_an_up_axis(scene):
    folder, inventory_path, inventory, contract = scene
    doc = read_json(contract)
    doc["up_axis"] = {"axis": None, "status": "pending", "evidence": []}
    found = stability_findings(inventory_path, inventory, doc)
    assert found["unsupported"] == {} and "support" not in found["checked"] and found["floating"] == ["orphan"]


def test_questions_are_short_and_their_answers_apply(scene, tmp_path):
    folder, inventory_path, inventory, contract_src = scene
    contract = tmp_path / "contract.json"
    write_json(contract, read_json(contract_src))
    write_interview(inventory_path, contract, tmp_path / "round1")
    asked = {q["id"]: q for p in ("kinematics", "dynamics")
             for q in read_json(tmp_path / "round1" / f"{p}.json")["questions"]}
    rules = {qid: q["rule"] for qid, q in asked.items()}
    assert rules["bodies[base].broken"] == "broken" and rules["bodies[orphan].floating"] == "floating"
    assert {"bodies[hover].support", "bodies[shelf].support", "bodies[shelf2].support"} <= set(rules)
    assert "bodies[block].support" not in rules
    assert all(len(asked[q]["question"].split()) <= 25 for q in rules if rules[q] in ("broken", "floating", "support"))
    assert (tmp_path / "round1" / "stability.json").is_file()
    fill(tmp_path / "round1", {"bodies[base].broken": ("yes", ""),
                               "bodies[shelf].support": (SUPPORT[0], "it is screwed to the post"),
                               "bodies[hover].support": ("held as drawn", ""),
                               "bodies[orphan].floating": ("right as drawn", "")})
    result = apply_interview(inventory_path, contract, tmp_path / "round1")
    applied = statuses(read_json(result["applied_path"]))
    assert all(applied[q] == "applied" for q in ("bodies[base].broken", "bodies[shelf].support",
                                                  "bodies[hover].support", "bodies[orphan].floating"))
    doc = read_json(contract)
    assert doc["excluded"][-1]["select"] == [leaf(inventory, "lid")]
    assert next(b for b in doc["bodies"] if b["name"] == "shelf")["detachable"] is False
    again = write_interview(inventory_path, contract, tmp_path / "round1_1")
    asked_again = {q["id"] for p in ("kinematics", "dynamics")
                   for q in read_json(tmp_path / "round1_1" / f"{p}.json")["questions"]}
    assert not {"bodies[base].broken", "bodies[shelf].support", "bodies[hover].support",
                "bodies[orphan].floating"} & asked_again
    assert "bodies[shelf2].support" in asked_again and again["contract_errors"] == []


def test_without_findings_generate_is_unchanged(scene):
    folder, inventory_path, inventory, contract = scene
    plain = [q["id"] for q in generate(read_json(contract), inventory)]
    assert not any(q.endswith((".broken", ".floating", ".support")) for q in plain)


def test_review_lists_the_interview_and_the_cad_changes(scene, tmp_path):
    folder, inventory_path, inventory, contract = scene
    write_interview(inventory_path, contract, tmp_path / "round1")
    items = _interview(tmp_path / "round1", [], {"base", "block", "hover", "shelf", "shelf2", "orphan"})
    assert [i["n"] for i in items] == list(range(1, len(items) + 1))
    assert next(i for i in items if i["id"] == "bodies[shelf].support")["bodies"] == ["shelf"]
    before = write_scene(tmp_path / "before.step", moved_block=True, with_orphan=False)
    old = inventory_step(before, tmp_path / "old_inventory")["inventory_path"]
    revisions = tmp_path / "cad_revisions.json"
    revisions.write_text(json.dumps([{"name": "block moved", "change": "changed", "parts": ["rig/block"],
                                      "note": "the block sits 20 mm further left", "estimate": "place"}]),
                         encoding="utf-8")
    changes = _changes({"revisions_path": str(revisions), "compare_inventory_path": old,
                        "inventory_path": inventory_path}, np.eye(3))
    names = [c["name"] for c in changes["items"]]
    assert names[0] == "block moved" and changes["items"][0]["boxes"]
    assert "not described by the agent" in names and "gone from the CAD" in names
    extra = next(c for c in changes["items"] if c["name"] == "not described by the agent")
    assert extra["parts"] == ["orphan"] and changes["added"] == 2 and changes["removed"] == 1
