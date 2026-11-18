"""The two-part interview, its answers, conflicts and the follow-up round."""

import copy
import json

import pytest
from test_rigid import good_contract, make_inventory

from cadtwin.jsonio import read_json, write_json
from cadtwin.rigid import build
from cadtwin.rigid.contract import draft_contract, history_paths, history_summary, record_version
from cadtwin.rigid.questions import apply_interview, generate, write_interview


@pytest.fixture(scope="module")
def inventory_path(tmp_path_factory):
    return make_inventory(tmp_path_factory.mktemp("box"))


def open_contract(inventory_path) -> dict:
    doc = good_contract(inventory_path)
    del doc["up_axis"]
    for row in doc["bodies"] + doc["joints"]:
        row["status"] = "inferred"
    return doc


SCREWS = [[0.008, 0.008, 0.016], [0.092, 0.008, 0.016], [0.008, 0.072, 0.016], [0.092, 0.072, 0.016]]


def screw_contract(inventory_path, jointed=False) -> dict:
    doc = open_contract(inventory_path)
    for k, center in enumerate(SCREWS, 1):
        doc["bodies"].append({"name": f"screw_{k}", "select": [{"center_m": center}], "status": "inferred",
                              "evidence": [{"kind": "part_name", "ref": "ISO 4762 M3x8", "text": "a screw"}],
                              **({} if jointed else {"detachable": True})})
        if jointed:
            doc["joints"].append({"name": f"screw_{k}_turn", "type": "revolute", "parent": "base",
                                  "child": f"screw_{k}", "origin_m": center, "axis": [0, 0, 1],
                                  "limits": {"lower": None, "upper": None}, "home": None,
                                  "status": "inferred",
                                  "evidence": [{"kind": "geometry", "ref": "screw", "text": "its axis"}]})
    return doc


def ids(questions, part=None) -> list:
    return [q["id"] for q in questions if part is None or q["part"] == part]


def fill(folder, answers: dict, extra: dict | None = None) -> None:
    for part in ("kinematics", "dynamics"):
        data = read_json(folder / f"{part}.json")
        for row in data["questions"]:
            if row["id"] in answers:
                row["answer"], row["text"], *unit = answers[row["id"]]
                if unit:
                    row["unit"] = unit[0]
        data["questions"] += (extra or {}).get(part, [])
        write_json(folder / f"{part}.json", data)


def statuses(applied: dict) -> dict:
    return {a["question_id"]: a["status"] for a in applied["answers"]}


def test_rules_on_the_draft(inventory_path):
    questions = generate(draft_contract(read_json(inventory_path)), read_json(inventory_path))
    assert [(q["id"], q["part"], q["kind"]) for q in questions] == [
        ("up_axis", "kinematics", "choice"), ("joints", "kinematics", "text"),
        ("functional_spaces", "kinematics", "text"), ("defaults.density_kg_m3", "dynamics", "number")]
    up = questions[0]
    assert up["options"] == ["+Z", "-Z", "+Y", "-Y", "+X", "-X"]
    assert up["current"] == {"value": None, "status": "pending"}
    assert up["context"]["model"] == {"leaves": 8, "bbox_size_m": [0.1, 0.083, 0.028], "leaf_names": [
        "BASE_PLATE", "HINGE_PIN", "ISO 4762 M3x8", "LID", "SAMPLE"]}
    assert all(q["why"] and q["question"] and q["asked_by"] == "mcp" for q in questions)
    assert questions[3]["unit"] == "kg/m^3" and questions[3]["path"] == "/defaults/density_kg_m3"


def test_bounding_box_is_null_when_a_leaf_has_no_finite_bounds(inventory_path):
    inventory = read_json(inventory_path)
    leaf = next(o for o in inventory["occurrences"] if not o["is_assembly"])
    leaf["bbox_world_m"] = {"min": [-1e100] * 3, "max": [1e100] * 3}
    up = generate(draft_contract(inventory), inventory)[0]
    assert up["id"] == "up_axis" and up["context"]["model"]["bbox_size_m"] is None


def test_rules_on_an_unconfirmed_contract(inventory_path):
    questions = generate(open_contract(inventory_path), read_json(inventory_path))
    assert ids(questions, "kinematics") == [
        "up_axis", "bodies[lid].status", "bodies[sample].status", "bodies[sample].detachable", "default_body",
        "joints[lid_hinge].status", "joints[lid_hinge].limits", "joints[lid_hinge].home"]
    assert ids(questions, "dynamics") == [
        "bodies[lid].mass_kg", "bodies[sample].mass_kg", "joints[lid_hinge].actuated",
        "joints[lid_hinge].effort_velocity", "joints[lid_hinge].acceleration", "motions",
        "defaults.density_kg_m3"]
    by = {q["id"]: q for q in questions}
    assert by["up_axis"]["current"]["status"] == "missing"
    ramp = by["joints[lid_hinge].acceleration"]
    assert (ramp["kind"], ramp["unit"], ramp["path"], ramp["target"]) == (
        "number", "rad/s^2", "/joints/0/limits", "lid_hinge")
    motions = by["motions"]
    assert (motions["kind"], motions["path"], motions["fields"]) == (
        "steps", "/motions", ["joint", "to", "start_s", "after", "wait_s", "speed", "operation", "wave"])
    assert motions["context"] == {"joints": ["lid_hinge"], "count": 1} and motions["part"] == "dynamics"
    lid = by["bodies[lid].status"]
    assert (lid["path"], lid["kind"], lid["options"]) == ("/bodies/1/status", "confirm", ["yes", "no"])
    assert lid["context"]["leaf_names"] == ["HINGE_PIN", "LID"] and lid["context"]["leaves"] == 2
    assert by["default_body"]["context"]["leaves"] == 5 and by["default_body"]["path"] == "/bodies/0/status"
    limits = by["joints[lid_hinge].limits"]
    assert (limits["kind"], limits["fields"], limits["unit"]) == ("numbers", ["lower", "upper"], "rad")
    assert limits["current"] == {"value": [0, None], "status": "pending"}
    turns = "Positive turns right-handed about axis [-1, 0, 0] (thumb along the axis)."
    assert limits["question"].endswith(turns) and by["joints[lid_hinge].home"]["question"].endswith(turns)
    mass = by["bodies[lid].mass_kg"]
    assert (mass["path"], mass["kind"], mass["unit"], mass["target"]) == ("/bodies/1/mass_kg", "number", "kg",
                                                                          "lid")
    actuated = by["joints[lid_hinge].actuated"]
    assert (actuated["kind"], actuated["options"], actuated["path"]) == ("choice", ["actuated", "passive"],
                                                                         "/joints/0/actuated")
    drive = by["joints[lid_hinge].effort_velocity"]
    assert (drive["fields"], drive["unit"], drive["current"]["value"]) == (["effort", "velocity"],
                                                                           "N*m, rad/s", [None, None])


def test_dynamics_rules_follow_the_joint_tree(inventory_path):
    inventory = read_json(inventory_path)
    welded = good_contract(inventory_path)
    welded["joints"][0]["type"] = "fixed"
    assert ids(generate(welded, inventory), "dynamics") == ["bodies[sample].mass_kg",
                                                            "defaults.density_kg_m3"]
    held = good_contract(inventory_path)
    held["bodies"][2]["detachable"] = False
    held["joints"][0].update(type="prismatic", actuated=True, limits={"lower": 0, "upper": 0.01})
    assert ids(generate(held, inventory), "dynamics") == [
        "bodies[lid].mass_kg", "joints[lid_hinge].effort_velocity", "joints[lid_hinge].acceleration",
        "motions", "defaults.density_kg_m3"]
    units = {q["id"]: q.get("unit") for q in generate(held, inventory)}
    assert (units["joints[lid_hinge].effort_velocity"], units["joints[lid_hinge].acceleration"]) == ("N, m/s",
                                                                                                     "m/s^2")
    home = next(q for q in generate(held, inventory) if q["id"] == "joints[lid_hinge].home")
    assert home["question"].endswith("Positive slides along axis [-1, 0, 0].")
    known = good_contract(inventory_path)
    known["bodies"][1]["mass_kg"], known["bodies"][2]["mass_kg"] = 0.2, 0.05
    known["joints"][0]["actuated"] = False
    assert ids(generate(known, inventory), "dynamics") == ["defaults.density_kg_m3"]
    known["joints"][0]["actuated"] = "yes"
    assert "joint lid_hinge: actuated must be true, false or null" in build.resolve_contract(
        known, build.Index(inventory)).errors


AGENT = {"id": "agent.lid_gap", "asked_by": "agent", "kind": "confirm",
         "question": "Must the space above the pocket stay open when the lid is shut?",
         "patch": [{"op": "add", "path": "/functional_spaces/-", "value": {
             "name": "above_pocket", "body": "lid", "kind": "void", "basis": "user",
             "points_m": [[0.05, 0.04, 0.03]]}}],
         "answer": "yes", "text": "keep it open", "answered_by": "user"}


def test_both_files_are_written_checked_and_applied(inventory_path, tmp_path):
    contract = write_json(tmp_path / "contract.json", open_contract(inventory_path))
    record_version(contract, "agent", "draft")
    folder = tmp_path / "interview"
    written = write_interview(inventory_path, contract, folder)
    assert (written["round"], written["kinematics"], written["dynamics"]) == (0, 8, 7)
    assert written["by_rule"]["body"] == 2 and written["contract_errors"] == []
    kinematics = read_json(folder / "kinematics.json")
    assert (kinematics["schema"], kinematics["part"], kinematics["round"]) == ("rigid_interview.v1",
                                                                              "kinematics", 0)
    assert kinematics["note"] and "follow_up_path" not in kinematics
    first = kinematics["questions"][0]
    assert (first["answer"], first["text"], first["answered_by"]) == ("", "", "user")
    duplicate = {**copy.deepcopy(kinematics["questions"][1]), "answer": "no", "text": "changed my mind"}
    fill(folder, {"up_axis": ("+Z", "the base plate stands on the table"),
                  "bodies[lid].status": ("yes", "lid and pin move together"),
                  "bodies[sample].status": ("maybe", "not sure"),
                  "bodies[sample].detachable": ("no", "the sample stays in the pocket"),
                  "default_body": ("unknown", "I cannot tell"),
                  "joints[lid_hinge].status": ("yes", ""),
                  "joints[lid_hinge].limits": ([0, 1.9], "it opens to about 110 degrees", "rad"),
                  "joints[lid_hinge].home": (3.0, "fully open"),
                  "bodies[lid].mass_kg": (0.2, "the lid weighs 200 g"),
                  "bodies[sample].mass_kg": (150, "150 g", "g"),
                  "joints[lid_hinge].actuated": ("actuated", "a small servo opens it"),
                  "joints[lid_hinge].effort_velocity": ([2.5, 3.0], "2.5 N m stall torque, 3 rad/s")},
         {"kinematics": [AGENT, duplicate, {"id": "no.such.question", "answer": "yes", "text": "yes"}]})
    result = apply_interview(inventory_path, contract, folder)
    assert {k: result[k] for k in ("applied", "unknown", "skipped", "rejected", "conflict", "follow_up")} == {
        "applied": 9, "unknown": 1, "skipped": 3, "rejected": 5, "conflict": 0, "follow_up": 5}
    assert result["new_version"] and result["contract_errors"] == [] and result["round"] == 0
    doc = read_json(contract)
    assert doc["up_axis"] == {"axis": "+Z", "status": "confirmed", "evidence": [
        {"kind": "interview", "ref": "up_axis", "text": "the base plate stands on the table"}]}
    base, lid, sample = doc["bodies"]
    assert lid["status"] == "confirmed" and lid["mass_kg"] == 0.2
    assert lid["evidence"][-1] == {"kind": "interview", "ref": "bodies[lid].mass_kg",
                                   "text": "the lid weighs 200 g"}
    assert sample["detachable"] is False and sample["status"] == "inferred" and "mass_kg" not in sample
    hinge = doc["joints"][0]
    assert hinge["limits"] == {"lower": 0.0, "upper": 1.9, "effort": 2.5, "velocity": 3.0}
    assert hinge["actuated"] is True and hinge["home"] is None and hinge["status"] == "confirmed"
    assert {"kind": "interview", "ref": "joints[lid_hinge].status", "text": "yes"} in hinge["evidence"]
    assert doc["functional_spaces"][-1]["name"] == "above_pocket" and "defaults" not in doc
    assert [(r["question_id"], r["answer"]) for r in doc["interview"]] == [("default_body", "unknown"),
                                                                           ("agent.lid_gap", "yes")]

    applied = read_json(folder / "applied.json")
    assert (applied["schema"], applied["round"]) == ("rigid_applied.v2", 0)
    reasons = [(a["question_id"], a["reason"]) for a in applied["answers"] if a["status"] == "rejected"]
    assert reasons == [("bodies[sample].status", "answer must be one of ['yes', 'no']"),
                       ("joints[lid_hinge].home", "home must lie within the limits [0.0, 1.9]"),
                       ("bodies[lid].status", "this question was already answered above"),
                       ("no.such.question", "no open question 'no.such.question' in kinematics.json"),
                       ("bodies[sample].mass_kg", "unit must be 'kg'")]
    assert statuses(applied)["defaults.density_kg_m3"] == "skipped"
    assert [f["question_id"] for f in applied["follow_up"]] == [q for q, _ in reasons]
    assert applied["follow_up"][0] == {"question_id": "bodies[sample].status", "part": "kinematics",
                                       "reason": "rejected", "detail": "answer must be one of ['yes', 'no']"}
    lid_change = next(a for a in applied["answers"] if a["question_id"] == "bodies[lid].status")["changes"]
    assert {"path": "/bodies/1/status", "before": "inferred", "after": "confirmed"} in lid_change

    log = [json.loads(line) for line in history_paths(contract)[1].read_text("utf-8").splitlines() if line]
    entry = log[-1]
    assert entry["actor"] == "human" and entry["new_version"] and len(entry["questions"]) == 15
    assert next(q for q in entry["questions"] if q["id"] == "joints[lid_hinge].status")["text"] == ""
    assert entry["questions"][0] == {"id": "up_axis", "part": "kinematics",
                                     "question": "Which axis of the CAD model points up (against gravity)?",
                                     "answer": "+Z", "text": "the base plate stands on the table",
                                     "answered_by": "user", "status": "applied"}
    assert history_summary(contract)["human_versions"] == 1
    remaining = ids(generate(doc, read_json(inventory_path)))
    assert "default_body" not in remaining and "joints[lid_hinge].effort_velocity" not in remaining
    assert remaining == ["bodies[sample].status", "joints[lid_hinge].home", "joints[lid_hinge].acceleration",
                         "motions", "defaults.density_kg_m3"]


def test_conflicting_answers_are_not_applied(inventory_path, tmp_path):
    contract = write_json(tmp_path / "contract.json", open_contract(inventory_path))
    write_interview(inventory_path, contract, tmp_path / "a")
    fill(tmp_path / "a", {"bodies[lid].status": ("no", "the pin belongs to the base"),
                          "joints[lid_hinge].limits": ([0, 1.9], "about 110 degrees"),
                          "bodies[lid].mass_kg": (0.2, "200 g"),
                          "joints[lid_hinge].actuated": ("passive", "opened by hand"),
                          "bodies[sample].mass_kg": (0.05, "50 g")},
         {"dynamics": [{"id": "agent.lid_density", "asked_by": "agent", "part": "dynamics", "kind": "number",
                        "unit": "kg/m^3", "question": "What is the lid made of?",
                        "patch": [{"op": "set", "path": "/bodies/1/density_kg_m3"}], "answer": 1200,
                        "text": "PMMA"}]})
    result = apply_interview(inventory_path, contract, tmp_path / "a")
    applied = read_json(tmp_path / "a" / "applied.json")
    assert statuses(applied) == {
        "bodies[lid].status": "applied", "bodies[sample].status": "skipped",
        "bodies[sample].detachable": "skipped", "default_body": "skipped",
        "joints[lid_hinge].status": "skipped",
        "joints[lid_hinge].limits": "conflict", "joints[lid_hinge].home": "skipped", "up_axis": "skipped",
        "bodies[lid].mass_kg": "conflict", "bodies[sample].mass_kg": "applied",
        "joints[lid_hinge].actuated": "conflict", "joints[lid_hinge].effort_velocity": "skipped",
        "joints[lid_hinge].acceleration": "skipped", "motions": "skipped",
        "defaults.density_kg_m3": "skipped", "agent.lid_density": "conflict"}
    assert (result["conflict"], result["follow_up"]) == (4, 4)
    detail = {f["question_id"]: f["detail"] for f in applied["follow_up"]}
    assert detail["joints[lid_hinge].limits"] == "body 'lid' was answered 'no' (bodies[lid].status)"
    assert applied["follow_up"][-1]["question"]["patch"] == [{"op": "set", "path": "/bodies/1/density_kg_m3"}]
    doc = read_json(contract)
    assert doc["bodies"][1]["status"] == "pending" and "mass_kg" not in doc["bodies"][1]
    assert doc["joints"][0]["limits"] == {"lower": 0.0, "upper": None} and "actuated" not in doc["joints"][0]

    contract = write_json(tmp_path / "second.json", open_contract(inventory_path))
    write_interview(inventory_path, contract, tmp_path / "b")
    fill(tmp_path / "b", {"default_body": ("no", "the sample holder moves as well"),
                          "joints[lid_hinge].limits": ([0, 1.9], ""), "bodies[lid].mass_kg": (0.2, ""),
                          "joints[lid_hinge].actuated": ("passive", ""),
                          "joints[lid_hinge].effort_velocity": ([2.0, 1.0], ""),
                          "bodies[sample].mass_kg": (-1, "light")})
    apply_interview(inventory_path, contract, tmp_path / "b")
    second = read_json(tmp_path / "b" / "applied.json")
    assert {q: s for q, s in statuses(second).items() if s != "skipped"} == {
        "default_body": "applied", "joints[lid_hinge].limits": "applied", "bodies[lid].mass_kg": "applied",
        "bodies[sample].mass_kg": "rejected", "joints[lid_hinge].actuated": "conflict",
        "joints[lid_hinge].effort_velocity": "conflict"}
    assert read_json(contract)["bodies"][1]["evidence"][-1]["text"] == "0.2"
    follow = second["follow_up"]
    assert [(f["question_id"], f["reason"]) for f in follow] == [
        ("bodies[sample].mass_kg", "rejected"), ("joints[lid_hinge].actuated", "conflict"),
        ("joints[lid_hinge].effort_velocity", "conflict")]
    assert follow[0]["detail"] == "mass must be positive"
    assert follow[1]["detail"] == "joint 'lid_hinge' was answered passive and also given effort/velocity"
    assert "actuated" not in read_json(contract)["joints"][0]
    assert read_json(contract)["joints"][0]["limits"] == {"lower": 0.0, "upper": 1.9}


def test_unknown_is_final_and_skipped_questions_come_back(inventory_path, tmp_path):
    contract = write_json(tmp_path / "contract.json", open_contract(inventory_path))
    write_interview(inventory_path, contract, tmp_path / "a")
    before = read_json(contract)
    fill(tmp_path / "a", {"up_axis": ("unknown", "no idea"),
                          "bodies[lid].mass_kg": ("unknown", "not weighed"),
                          "joints[lid_hinge].actuated": ("unknown", "ask the designer")})
    result = apply_interview(inventory_path, contract, tmp_path / "a")
    assert (result["applied"], result["unknown"], result["skipped"], result["follow_up"]) == (0, 3, 12, 0)
    doc = read_json(contract)
    assert result["new_version"] and {k: v for k, v in doc.items() if k != "interview"} == before
    assert [r["question_id"] for r in doc["interview"]] == ["up_axis", "bodies[lid].mass_kg",
                                                            "joints[lid_hinge].actuated"]
    again = write_interview(inventory_path, contract, tmp_path / "b")
    assert (again["kinematics"], again["dynamics"], result["open_questions"]) == (7, 5, 12)
    remaining = ids(read_json(tmp_path / "b" / "dynamics.json")["questions"])
    assert remaining == ["bodies[sample].mass_kg", "joints[lid_hinge].effort_velocity",
                         "joints[lid_hinge].acceleration", "motions", "defaults.density_kg_m3"]
    write_json(contract, {**doc, "bodies": doc["bodies"][:2]})
    with pytest.raises(ValueError, match="changed after the questions were written"):
        apply_interview(inventory_path, contract, tmp_path / "b")
    write_json(contract, doc)
    other = read_json(tmp_path / "b" / "dynamics.json")
    write_json(tmp_path / "b" / "dynamics.json", {**other, "round": 1})
    with pytest.raises(ValueError, match="same rigid_questions call"):
        apply_interview(inventory_path, contract, tmp_path / "b")


def test_one_follow_up_round_at_most(inventory_path, tmp_path):
    doc = open_contract(inventory_path)
    doc["functional_spaces"] = []
    contract = write_json(tmp_path / "contract.json", doc)
    write_interview(inventory_path, contract, tmp_path / "r0")
    lid_mass = {"id": "agent.lid_mass", "asked_by": "agent", "part": "dynamics", "kind": "number",
                "unit": "kg", "question": "What does the lid weigh?",
                "patch": [{"op": "set", "path": "/bodies/1/mass_kg"}], "answer": 0.3, "text": "300 g"}
    fill(tmp_path / "r0", {"bodies[lid].status": ("no", "the pin is separate"),
                           "joints[lid_hinge].limits": ([0, 1.9], "110 degrees"),
                           "up_axis": ("unknown", "not sure"),
                           "functional_spaces": ("", "the pocket must stay free for the sample"),
                           "bodies[sample].mass_kg": (-1, "light")}, {"dynamics": [lid_mass]})
    first = apply_interview(inventory_path, contract, tmp_path / "r0")
    assert (first["applied"], first["unknown"], first["follow_up"]) == (2, 1, 3)
    assert read_json(tmp_path / "r0" / "applied.json")["names"] == {"bodies": ["base", "lid", "sample"],
                                                                   "joints": ["lid_hinge"]}
    words = "the pocket must stay free for the sample"
    assert read_json(contract)["interview"][1] == {
        "question_id": "functional_spaces", "answer": words, "text": words,
        "question": generate(doc, read_json(inventory_path))[8]["question"]}
    with pytest.raises(ValueError, match="new interview_dir"):
        write_interview(inventory_path, contract, tmp_path / "r0", tmp_path / "r0" / "applied.json")
    edited = read_json(contract)
    edited["bodies"][1].update(name="lid_panel", select=[{"path": "HINGED_BOX/LID_ASSY/LID"}])
    edited["bodies"].append({"name": "pin", "select": [{"name": "HINGE_PIN"}], "status": "inferred",
                             "evidence": [{"kind": "geometry", "ref": "HINGE_PIN", "text": "own part"}]})
    edited["joints"][0]["child"] = "lid_panel"
    write_json(contract, edited)
    record_version(contract, "agent", "regrouped the lid")

    written = write_interview(inventory_path, contract, tmp_path / "r1", tmp_path / "r0" / "applied.json")
    assert (written["round"], written["kinematics"], written["dynamics"]) == (1, 3, 3)
    kinematics = read_json(tmp_path / "r1" / "kinematics.json")
    assert kinematics["follow_up_path"] == str((tmp_path / "r0" / "applied.json").resolve())
    assert [(q["id"], q["reason"], q["follow_up_of"]) for q in kinematics["questions"]] == [
        ("bodies[lid_panel].status", "new", "bodies[lid].status"), ("bodies[pin].status", "new", None),
        ("joints[lid_hinge].limits", "conflict", "joints[lid_hinge].limits")]
    dynamics = read_json(tmp_path / "r1" / "dynamics.json")["questions"]
    assert [(q["id"], q["reason"]) for q in dynamics] == [("bodies[lid_panel].mass_kg", "new"),
                                                          ("bodies[sample].mass_kg", "rejected"),
                                                          ("agent.lid_mass", "conflict")]
    pocket = {"id": "agent.pocket", "asked_by": "agent", "follow_up_of": "functional_spaces",
              "reason": "unclear", "kind": "confirm",
              "question": "Is the pocket the 28 mm round recess under the sample?",
              "patch": [{"op": "add", "path": "/functional_spaces/-", "value": {
                  "name": "pocket", "body": "base", "kind": "void", "basis": "user",
                  "points_m": [[0.05, 0.04, 0.015]]}}], "answer": "yes", "text": "yes, that one"}
    pin = {"id": "agent.pin_fixed", "asked_by": "agent", "follow_up_of": "bodies[lid].status",
           "reason": "unclear", "kind": "confirm", "question": "Is the hinge pin a fixed part of its own?",
           "patch": [{"op": "set", "path": "/bodies/3/status", "value": "confirmed"}], "answer": "yes"}
    stray = {"id": "agent.lid_colour", "asked_by": "agent", "kind": "text", "question": "Which colour?",
             "patch": [{"op": "set", "path": "/visual/colour"}], "answer": "red", "text": "red"}
    sample_status = {**generate(read_json(contract), read_json(inventory_path))[1], "answer": "yes",
                     "text": "yes"}
    assert sample_status["id"] == "bodies[sample].status"
    fill(tmp_path / "r1", {"bodies[lid_panel].status": ("yes", ""),
                           "joints[lid_hinge].limits": ([0, 1.9], "about 110 degrees"),
                           "bodies[sample].mass_kg": (0.05, "50 g"), "agent.lid_mass": (0.3, "300 g")},
         {"kinematics": [pocket, pin, stray, sample_status]})
    second = apply_interview(inventory_path, contract, tmp_path / "r1")
    applied = read_json(tmp_path / "r1" / "applied.json")
    assert applied["round"] == 1 and statuses(applied) == {
        "bodies[lid_panel].status": "applied", "bodies[pin].status": "skipped",
        "joints[lid_hinge].limits": "applied", "agent.pocket": "applied", "agent.pin_fixed": "applied",
        "agent.lid_colour": "rejected", "bodies[sample].status": "rejected",
        "bodies[lid_panel].mass_kg": "skipped", "bodies[sample].mass_kg": "applied",
        "agent.lid_mass": "applied"}
    assert second["follow_up"] == 2 and applied["answers"][5]["reason"].startswith(
        "in the follow-up round an agent question needs follow_up_of")
    assert applied["answers"][6]["reason"] == "not a follow-up question of the previous round"
    doc = read_json(contract)
    assert [(b["name"], b["status"], b.get("mass_kg")) for b in doc["bodies"]] == [
        ("base", "inferred", None), ("lid_panel", "confirmed", 0.3), ("sample", "inferred", 0.05),
        ("pin", "confirmed", None)]
    assert doc["functional_spaces"][0]["name"] == "pocket"
    with pytest.raises(ValueError, match="at most one follow-up round"):
        write_interview(inventory_path, contract, tmp_path / "r2", tmp_path / "r1" / "applied.json")


def test_without_dynamics_answers_the_package_is_unchanged(inventory_path, tmp_path):
    doc = good_contract(inventory_path)
    doc["collision"]["default"] = "convex_hull_per_solid"
    contract = write_json(tmp_path / "contract.json", doc)
    build.build_package(inventory_path, doc, tmp_path / "before")
    write_interview(inventory_path, contract, tmp_path / "interview")
    dynamics = read_json(tmp_path / "interview" / "dynamics.json")["questions"]
    fill(tmp_path / "interview", {q["id"]: ("unknown", "not known") for q in dynamics})
    assert apply_interview(inventory_path, contract, tmp_path / "interview")["unknown"] == len(dynamics) == 7
    build.build_package(inventory_path, read_json(contract), tmp_path / "after")
    files = sorted(p.relative_to(tmp_path / "before").as_posix() for p in (tmp_path / "before").rglob("*")
                   if p.is_file() and p.name not in ("report.json", "manifest.json"))
    assert "scene.json" in files and "base.urdf" in files and any(f.startswith("meshes/") for f in files)
    for name in files:
        assert (tmp_path / "before" / name).read_bytes() == (tmp_path / "after" / name).read_bytes(), name
    assert all("actuated" not in a for a in read_json(tmp_path / "after" / "scene.json")["articulations"])


def test_identical_bodies_are_asked_once(inventory_path):
    inventory = read_json(inventory_path)
    questions = generate(screw_contract(inventory_path), inventory)
    assert ids(questions, "kinematics") == [
        "up_axis", "bodies[lid].status", "bodies[sample].status", "bodies[sample].detachable",
        "bodies[screw_1+3].status", "bodies[screw_1+3].detachable", "default_body",
        "joints[lid_hinge].status", "joints[lid_hinge].limits", "joints[lid_hinge].home"]
    assert ids(questions, "dynamics") == [
        "bodies[lid].mass_kg", "bodies[sample].mass_kg", "bodies[screw_1+3].mass_kg",
        "joints[lid_hinge].actuated", "joints[lid_hinge].effort_velocity", "joints[lid_hinge].acceleration",
        "motions", "defaults.density_kg_m3"]
    by = {q["id"]: q for q in questions}
    screws = ["screw_1", "screw_2", "screw_3", "screw_4"]
    status = by["bodies[screw_1+3].status"]
    assert status["targets"] == screws and "target" not in status and status["rule"] == "body"
    assert status["path"] == ["/bodies/3/status", "/bodies/4/status", "/bodies/5/status", "/bodies/6/status"]
    assert status["question"] == ("Do the parts of each of these 4 bodies (screw_1, screw_2, ...; part "
                                  "'ISO 4762 M3x8') move together as one rigid body?")
    assert status["context"] == {"count": 4, "names": screws, "part_names": ["ISO 4762 M3x8"], "leaves": 1,
                                 "bbox_size_m": [0.003, 0.003, 0.008]}
    assert status["why"].endswith("One answer applies to each of the 4.")
    assert by["bodies[screw_1+3].mass_kg"]["question"] == (
        "What is the mass of each of these 4 bodies (screw_1, screw_2, ...; part 'ISO 4762 M3x8')?")
    single = {q["id"]: q for q in generate(open_contract(inventory_path), inventory)}
    assert by["bodies[lid].status"] == single["bodies[lid].status"]
    assert generate(screw_contract(inventory_path), inventory) == questions
    doc = screw_contract(inventory_path)
    doc["bodies"][6]["mass_kg"] = 0.0006
    assert [q["id"] for q in generate(doc, inventory) if "screw" in q["id"]] == [
        "bodies[screw_1+2].status", "bodies[screw_1+2].detachable", "bodies[screw_4].status",
        "bodies[screw_4].detachable", "bodies[screw_1+2].mass_kg"]


def test_group_answers_apply_to_every_member(inventory_path, tmp_path):
    contract = write_json(tmp_path / "contract.json", screw_contract(inventory_path))
    write_interview(inventory_path, contract, tmp_path / "a")
    fill(tmp_path / "a", {"bodies[screw_1+3].status": ("yes", "each screw is one part"),
                          "bodies[screw_1+3].detachable": ("no", "they stay screwed in"),
                          "bodies[screw_1+3].mass_kg": (0.0006, "0.6 g each")})
    result = apply_interview(inventory_path, contract, tmp_path / "a")
    assert (result["applied"], result["follow_up"]) == (3, 0)
    doc = read_json(contract)
    for screw in doc["bodies"][3:]:
        assert (screw["status"], screw["detachable"], screw["mass_kg"]) == ("confirmed", False, 0.0006)
        assert screw["evidence"][1:] == [
            {"kind": "interview", "ref": "bodies[screw_1+3].status", "text": "each screw is one part"},
            {"kind": "interview", "ref": "bodies[screw_1+3].detachable", "text": "they stay screwed in"},
            {"kind": "interview", "ref": "bodies[screw_1+3].mass_kg", "text": "0.6 g each"}]
    changes = next(a for a in read_json(tmp_path / "a" / "applied.json")["answers"]
                   if a["question_id"] == "bodies[screw_1+3].status")["changes"]
    assert [c["path"] for c in changes if c["path"].endswith("status")] == [
        "/bodies/3/status", "/bodies/4/status", "/bodies/5/status", "/bodies/6/status"]
    assert not any("screw" in q for q in ids(generate(doc, read_json(inventory_path))))

    contract = write_json(tmp_path / "second.json", screw_contract(inventory_path))
    write_interview(inventory_path, contract, tmp_path / "b")
    fill(tmp_path / "b", {"bodies[screw_1+3].mass_kg": ("unknown", "never weighed")})
    apply_interview(inventory_path, contract, tmp_path / "b")
    doc = read_json(contract)
    assert doc["interview"][-1]["targets"] == ["screw_1", "screw_2", "screw_3", "screw_4"]
    doc["bodies"][6]["density_kg_m3"] = 7900
    remaining = ids(generate(doc, read_json(inventory_path)))
    assert not any("screw" in q and q.endswith("mass_kg") for q in remaining)


def test_a_group_no_refuses_every_member_and_follow_ups_go_by_member(inventory_path, tmp_path):
    contract = write_json(tmp_path / "contract.json", screw_contract(inventory_path))
    write_interview(inventory_path, contract, tmp_path / "r0")
    density = {"id": "agent.screw_density", "asked_by": "agent", "part": "dynamics", "kind": "number",
               "unit": "kg/m^3", "question": "What is the third screw made of?",
               "patch": [{"op": "set", "path": "/bodies/5/density_kg_m3"}], "answer": 7900, "text": "steel"}
    fill(tmp_path / "r0", {"bodies[screw_1+3].status": ("no", "the screws belong to the base"),
                           "bodies[screw_1+3].detachable": ("yes", ""),
                           "bodies[screw_1+3].mass_kg": (0.0006, "")}, {"dynamics": [density]})
    result = apply_interview(inventory_path, contract, tmp_path / "r0")
    applied = read_json(tmp_path / "r0" / "applied.json")
    assert {q: s for q, s in statuses(applied).items() if s != "skipped"} == {
        "bodies[screw_1+3].status": "applied", "bodies[screw_1+3].detachable": "conflict",
        "bodies[screw_1+3].mass_kg": "conflict", "agent.screw_density": "conflict"}
    assert result["follow_up"] == 3
    follow = {f["question_id"]: f for f in applied["follow_up"]}
    no = "was answered 'no' (bodies[screw_1+3].status)"
    assert follow["bodies[screw_1+3].detachable"]["detail"] == f"body 'screw_1' {no}"
    assert follow["agent.screw_density"]["detail"] == f"body 'screw_3' {no}"
    assert follow["bodies[screw_1+3].mass_kg"]["targets"] == ["screw_1", "screw_2", "screw_3", "screw_4"]
    doc = read_json(contract)
    assert [(b["status"], b["detachable"]) for b in doc["bodies"][3:]] == [("pending", True)] * 4
    assert not any("mass_kg" in b for b in doc["bodies"][3:])

    for row in doc["bodies"][5:]:
        row.update(name=row["name"].replace("screw", "bolt"), status="inferred", evidence=[
            {"kind": "interview", "ref": "bodies[screw_1+3].status", "text": "regrouped"}])
    write_json(contract, doc)
    written = write_interview(inventory_path, contract, tmp_path / "r1", tmp_path / "r0" / "applied.json")
    assert (written["kinematics"], written["dynamics"]) == (3, 3)
    asked = [(q["id"], q["reason"], q["follow_up_of"]) for part in ("kinematics", "dynamics")
             for q in read_json(tmp_path / "r1" / f"{part}.json")["questions"]]
    assert asked == [
        ("bodies[screw_1+1].detachable", "conflict", "bodies[screw_1+3].detachable"),
        ("bodies[bolt_3+1].status", "new", "bodies[screw_1+3].status"),
        ("bodies[bolt_3+1].detachable", "new", "bodies[screw_1+3].status"),
        ("bodies[screw_1+1].mass_kg", "conflict", "bodies[screw_1+3].mass_kg"),
        ("bodies[bolt_3+1].mass_kg", "new", "bodies[screw_1+3].status"),
        ("agent.screw_density", "conflict", "agent.screw_density")]
    stale = next(q for q in generate(doc, read_json(inventory_path)) if q["id"] == "bodies[screw_1+1].status")
    fill(tmp_path / "r1", {"bodies[screw_1+1].detachable": ("no", "screwed in"),
                           "bodies[bolt_3+1].status": ("yes", ""), "bodies[screw_1+1].mass_kg": (0.0006, "")},
         {"kinematics": [{**stale, "answer": "yes", "text": ""}]})
    apply_interview(inventory_path, contract, tmp_path / "r1")
    second = statuses(read_json(tmp_path / "r1" / "applied.json"))
    assert {q: s for q, s in second.items() if s != "skipped"} == {
        "bodies[screw_1+1].detachable": "applied", "bodies[bolt_3+1].status": "applied",
        "bodies[screw_1+1].status": "rejected", "bodies[screw_1+1].mass_kg": "applied"}
    rows = read_json(contract)["bodies"][3:]
    assert [(b["name"], b["status"], b["detachable"], b.get("mass_kg")) for b in rows] == [
        ("screw_1", "pending", False, 0.0006), ("screw_2", "pending", False, 0.0006),
        ("bolt_3", "confirmed", True, None), ("bolt_4", "confirmed", True, None)]


def test_identical_joints_are_asked_once_and_passive_sets_effort_zero(inventory_path, tmp_path):
    inventory = read_json(inventory_path)
    doc = screw_contract(inventory_path, jointed=True)
    questions = generate(doc, inventory)
    assert ids(questions, "kinematics")[4:] == [
        "bodies[screw_1+3].status", "default_body", "joints[lid_hinge].status", "joints[lid_hinge].limits",
        "joints[lid_hinge].home", "joints[screw_1_turn+3].status", "joints[screw_1_turn+3].limits",
        "joints[screw_1_turn+3].home"]
    assert ids(questions, "dynamics") == [
        "bodies[lid].mass_kg", "bodies[sample].mass_kg", "bodies[screw_1+3].mass_kg",
        "joints[lid_hinge].actuated", "joints[lid_hinge].effort_velocity", "joints[lid_hinge].acceleration",
        "joints[screw_1_turn+3].actuated", "joints[screw_1_turn+3].effort_velocity",
        "joints[screw_1_turn+3].acceleration", "motions", "defaults.density_kg_m3"]
    assert next(q for q in questions if q["id"] == "joints[screw_1_turn+3].acceleration")["question"] == (
        "If each of these 4 joints (screw_1_turn, screw_2_turn, ...) is actuated: what is its maximum "
        "acceleration (how fast it reaches full speed)?")
    by = {q["id"]: q for q in questions}
    turns = ["screw_1_turn", "screw_2_turn", "screw_3_turn", "screw_4_turn"]
    limits = by["joints[screw_1_turn+3].limits"]
    assert limits["targets"] == turns and limits["path"] == [f"/joints/{i}/limits" for i in range(1, 5)]
    assert limits["question"] == (
        "What are the lower and upper limits of each of these 4 joints (screw_1_turn, screw_2_turn, ...), "
        "measured from the CAD pose? Positive turns right-handed about axis [0, 0, 1] (thumb along the "
        "axis).")
    assert limits["context"] == {"count": 4, "names": turns, "type": "revolute", "parent": "base",
                                 "axis": [0, 0, 1], "children": ["screw_1", "screw_2", "screw_3", "screw_4"],
                                 "origins_m": SCREWS}
    assert by["joints[screw_1_turn+3].status"]["question"] == (
        "Is each of these 4 joints (screw_1_turn, screw_2_turn, ...) right: its child (screw_1, screw_2, "
        "...) turns on 'base' (revolute) along/about axis [0, 0, 1] through its own origin (origins_m in "
        "the context)?")
    single = {q["id"]: q for q in generate(open_contract(inventory_path), inventory)}
    assert by["joints[lid_hinge].limits"] == single["joints[lid_hinge].limits"]
    flipped = copy.deepcopy(doc)
    flipped["joints"][4]["axis"] = [0, 0, -1]
    assert [q for q in ids(generate(flipped, inventory)) if q.endswith("].status") and "turn" in q] == [
        "joints[screw_1_turn+2].status", "joints[screw_4_turn].status"]

    contract = write_json(tmp_path / "contract.json", doc)
    write_interview(inventory_path, contract, tmp_path / "a")
    fill(tmp_path / "a", {"joints[screw_1_turn+3].limits": ([0, 6.28], "one turn"),
                          "joints[screw_1_turn+3].actuated": ("passive", "turned by hand"),
                          "joints[screw_1_turn+3].effort_velocity": ([0.1, 1.0], ""),
                          "joints[lid_hinge].actuated": ("passive", "opened by hand")})
    apply_interview(inventory_path, contract, tmp_path / "a")
    applied = read_json(tmp_path / "a" / "applied.json")
    assert {q: s for q, s in statuses(applied).items() if s != "skipped"} == {
        "joints[screw_1_turn+3].limits": "applied", "joints[lid_hinge].actuated": "applied",
        "joints[screw_1_turn+3].actuated": "conflict", "joints[screw_1_turn+3].effort_velocity": "conflict"}
    assert applied["follow_up"][0]["detail"] == \
        "joint 'screw_1_turn' was answered passive and also given effort/velocity"
    result = read_json(contract)
    hinge = result["joints"][0]
    assert hinge["actuated"] is False and hinge["limits"] == {"lower": 0, "upper": None, "effort": 0.0}
    assert hinge["evidence"][-1] == {"kind": "interview", "ref": "joints[lid_hinge].actuated",
                                     "text": "opened by hand"}
    change = next(a for a in applied["answers"] if a["question_id"] == "joints[lid_hinge].actuated")
    assert {"path": "/joints/0/limits/effort", "before": None, "after": 0.0} in change["changes"]
    for joint in result["joints"][1:]:
        assert joint["limits"] == {"lower": 0.0, "upper": 6.28} and "actuated" not in joint

    write_interview(inventory_path, contract, tmp_path / "b")
    fill(tmp_path / "b", {"joints[screw_1_turn+3].actuated": ("passive", "turned by hand")})
    assert apply_interview(inventory_path, contract, tmp_path / "b")["applied"] == 1
    result = read_json(contract)
    for joint in result["joints"][1:]:
        assert joint["actuated"] is False and joint["limits"] == {"lower": 0.0, "upper": 6.28, "effort": 0.0}
        assert joint["evidence"][-1] == {"kind": "interview", "ref": "joints[screw_1_turn+3].actuated",
                                         "text": "turned by hand"}
    assert not any(q.endswith("effort_velocity") for q in ids(generate(result, inventory)))


def by_measurement(folder, qids) -> None:
    data = read_json(folder / "dynamics.json")
    for row in data["questions"]:
        if row["id"] in qids:
            row["answered_by"] = "measurement"
    write_json(folder / "dynamics.json", data)


STEPS = [{"joint": "lid_hinge", "to": 1.5, "start_s": 0.0, "speed": 2.5},
         {"joint": "lid_hinge", "to": 0, "after": 0, "wait_s": 2.0}]


def test_measured_speed_acceleration_and_motions_reach_the_package(inventory_path, tmp_path):
    doc = good_contract(inventory_path)
    doc["collision"]["default"] = "convex_hull_per_solid"
    doc["joints"][0]["limits"] = {"lower": 0, "upper": 1.9}
    contract = write_json(tmp_path / "contract.json", doc)
    write_interview(inventory_path, contract, tmp_path / "a")
    fill(tmp_path / "a", {"joints[lid_hinge].actuated": ("actuated", "a servo"),
                          "joints[lid_hinge].effort_velocity": ([None, 3.0], "video, frames 10-40"),
                          "joints[lid_hinge].acceleration": (60.0, "video, ramp under 2 frames: lower bound"),
                          "motions": (STEPS, "video, frames 10-130")})
    by_measurement(tmp_path / "a", {"joints[lid_hinge].effort_velocity", "joints[lid_hinge].acceleration"})
    result = apply_interview(inventory_path, contract, tmp_path / "a")
    assert (result["applied"], result["rejected"], result["conflict"]) == (4, 0, 0)
    doc = read_json(contract)
    hinge = doc["joints"][0]
    assert hinge["limits"] == {"lower": 0, "upper": 1.9, "velocity": 3.0, "acceleration": 60.0}
    assert hinge["evidence"][-2:] == [
        {"kind": "measurement", "ref": "joints[lid_hinge].effort_velocity", "text": "video, frames 10-40"},
        {"kind": "measurement", "ref": "joints[lid_hinge].acceleration",
         "text": "video, ramp under 2 frames: lower bound"}]
    assert doc["motions"] == {"steps": [{"joint": "lid_hinge", "to": 1.5, "start_s": 0.0, "speed": 2.5},
                                        {"joint": "lid_hinge", "to": 0.0, "after": 0, "wait_s": 2.0}],
                              "status": "confirmed",
                              "evidence": [{"kind": "interview", "ref": "motions",
                                            "text": "video, frames 10-130"}]}
    remaining = ids(generate(doc, read_json(inventory_path)), "dynamics")
    assert "joints[lid_hinge].effort_velocity" in remaining and "motions" not in remaining
    assert "joints[lid_hinge].acceleration" not in remaining
    build.build_package(inventory_path, doc, tmp_path / "pkg")
    scene = read_json(tmp_path / "pkg" / "scene.json")
    assert scene["drives"] == {"lid_hinge": {"actuated": True, "effort": None, "velocity": 3.0,
                                             "acceleration": 60.0}}
    assert scene["motions"] == doc["motions"]["steps"]
    urdf = (tmp_path / "pkg" / "base.urdf").read_text("utf-8")
    assert 'effort="0" velocity="3" lower="0" upper="1.9"' in urdf


def test_bad_steps_and_partial_numbers_are_rejected(inventory_path, tmp_path):
    doc = good_contract(inventory_path)
    doc["joints"][0]["limits"] = {"lower": 0, "upper": 1.9}
    hinge = {"joint": "lid_hinge", "to": 1}
    cases = [([{"joint": "nope", "to": 1, "start_s": 0}], "step 0: joint must be one of the moving joints"),
             ([{**hinge, "to": 2.5, "start_s": 0}], "step 0: to 2.5 lies outside the limits [0, 1.9]"),
             ([{**hinge, "start_s": 0, "after": 0}], "step 0: give either start_s or after"),
             ([{**hinge, "after": 0}], "step 0: after must be the index of an earlier step"),
             ([{**hinge, "start_s": -1}], "step 0: start_s must be a finite number >= 0"),
             ([{**hinge, "start_s": 0, "speed": 0}],
              "step 0: speed must be > 0 and within the velocity limit None"),
             ([], "answer must be a non-empty list of steps {joint, to, start_s or after, wait_s}")]
    for k, (steps, reason) in enumerate(cases):
        contract = write_json(tmp_path / f"c{k}.json", doc)
        write_interview(inventory_path, contract, tmp_path / f"i{k}")
        fill(tmp_path / f"i{k}", {"motions": (steps, "x"),
                                  "joints[lid_hinge].effort_velocity": ([None, None], ""),
                                  "joints[lid_hinge].acceleration": (0, "")})
        apply_interview(inventory_path, contract, tmp_path / f"i{k}")
        answers = read_json(tmp_path / f"i{k}" / "applied.json")["answers"]
        reasons = {a["question_id"]: a.get("reason") for a in answers if a["status"] == "rejected"}
        assert reasons["motions"] == reason
        assert reasons["joints[lid_hinge].effort_velocity"] == 'give at least one number, or answer "unknown"'
        assert reasons["joints[lid_hinge].acceleration"] == "acceleration must be positive"
        assert "motions" not in read_json(contract)


def test_reopen_asks_unknown_again_for_new_evidence(inventory_path, tmp_path):
    contract = write_json(tmp_path / "contract.json", good_contract(inventory_path))
    write_interview(inventory_path, contract, tmp_path / "a")
    fill(tmp_path / "a", {"joints[lid_hinge].effort_velocity": ("unknown", "no datasheet")})
    apply_interview(inventory_path, contract, tmp_path / "a")
    inventory = read_json(inventory_path)
    assert "joints[lid_hinge].effort_velocity" not in ids(generate(read_json(contract), inventory))
    with pytest.raises(ValueError, match="cannot be combined with follow_up_path"):
        write_interview(inventory_path, contract, tmp_path / "x", tmp_path / "a" / "applied.json",
                        "effort_velocity")
    written = write_interview(inventory_path, contract, tmp_path / "b", reopen="effort_velocity, mass_kg")
    head = read_json(tmp_path / "b" / "dynamics.json")
    assert head["reopen"] == ["effort_velocity", "mass_kg"] and written["by_rule"]["effort_velocity"] == 1
    fill(tmp_path / "b", {"joints[lid_hinge].effort_velocity": ([None, 2.0], "video, frames 5-35")})
    by_measurement(tmp_path / "b", {"joints[lid_hinge].effort_velocity"})
    assert apply_interview(inventory_path, contract, tmp_path / "b")["applied"] == 1
    hinge = read_json(contract)["joints"][0]
    assert hinge["limits"]["velocity"] == 2.0 and hinge["limits"].get("effort") is None
    assert hinge["evidence"][-1]["kind"] == "measurement"


def test_a_value_that_is_there_is_asked_again_to_be_changed(inventory_path, tmp_path):
    from cadtwin.rigid import couple

    doc = good_contract(inventory_path)
    doc["joints"][0].update(limits={"lower": 0.0, "upper": 1.5, "effort": 2.0, "velocity": 3.0}, home=0.0, status="confirmed")
    contract = write_json(tmp_path / "contract.json", doc)
    inventory = read_json(inventory_path)
    assert "joints[lid_hinge].limits" not in ids(generate(read_json(contract), inventory))
    asked = generate(read_json(contract), inventory, reopen=["=limits"])
    again = next(q for q in asked if q["id"] == "joints[lid_hinge].limits")
    assert again["set"] is True and again["current"]["value"] == [0.0, 1.5]
    write_interview(inventory_path, contract, tmp_path / "s", reopen="=limits")
    assert read_json(tmp_path / "s" / "kinematics.json")["reopen"] == ["=limits"]
    fill(tmp_path / "s", {"joints[lid_hinge].limits": ([0.0, 1.2], "it opens less")})
    data = read_json(tmp_path / "s" / "kinematics.json")
    for row in data["questions"]:
        if row["id"] == "joints[lid_hinge].limits":
            row["answered_by"] = "unattended"  # sent by someone who is not the person
    write_json(tmp_path / "s" / "kinematics.json", data)
    assert apply_interview(inventory_path, contract, tmp_path / "s")["applied"] == 1
    hinge = read_json(contract)["joints"][0]
    assert (hinge["limits"]["upper"], hinge["limits"]["effort"]) == (1.2, 2.0)
    assert hinge["evidence"][-1] == {"kind": "design", "ref": "joints[lid_hinge].limits", "text": "filled in without the person",
                                     "basis": "assumed"}
    assert couple.row_basis(hinge["evidence"], (".limits",)) == ("assumed", "a value filled in without the person")
    # the person's own word afterwards is the last one
    write_interview(inventory_path, contract, tmp_path / "t", reopen="=limits")
    fill(tmp_path / "t", {"joints[lid_hinge].limits": ([0.0, 1.3], "measured")})
    assert apply_interview(inventory_path, contract, tmp_path / "t")["applied"] == 1
    hinge = read_json(contract)["joints"][0]
    assert hinge["limits"]["upper"] == 1.3 and couple.row_basis(hinge["evidence"], (".limits",)) == ("source", "the person's answer")


def test_contract_checks_motions(inventory_path):
    inventory = read_json(inventory_path)
    doc = good_contract(inventory_path)
    doc["joints"][0]["limits"] = {"lower": 0, "upper": 1.9}
    doc["motions"] = {"steps": STEPS, "status": "confirmed"}
    assert "motions: evidence is required (list of {kind, ref, text})" in build.resolve_contract(
        doc, build.Index(inventory)).errors
    doc["motions"]["evidence"] = [{"kind": "measurement", "ref": "video", "text": "frames 10-130"}]
    plan = build.resolve_contract(doc, build.Index(inventory))
    assert plan.errors == []
    assert plan.motions[1] == {"joint": "lid_hinge", "to": 0.0, "after": 0, "wait_s": 2.0}
    doc["joints"][0]["limits"]["velocity"] = 2.0
    assert "motions: step 0: speed must be > 0 and within the velocity limit 2.0" in build.resolve_contract(
        doc, build.Index(inventory)).errors
    doc["joints"][0]["type"] = "fixed"
    assert "motions: step 0: joint must be one of the moving joints" in build.resolve_contract(
        doc, build.Index(inventory)).errors


def test_review_asks_what_the_contract_proposes_and_keeps_what_was_not_looked_at(inventory_path, tmp_path, monkeypatch):
    from cadtwin.rigid import questions as Q
    monkeypatch.setattr(Q, "REVIEW", True)
    doc = open_contract(inventory_path)
    doc["up_axis"] = {"axis": "+Z", "status": "inferred", "evidence": [{"kind": "design", "text": "drawn with +Z up"}]}
    doc["joints"][0].update(limits={"lower": 0.0, "upper": 1.5}, home=0.0, actuated=True)
    by = {q["id"]: q for q in generate(doc, read_json(inventory_path))}
    assert by["joints[lid_hinge].limits"]["current"] == {"value": [0.0, 1.5], "status": "inferred"}
    assert by["joints[lid_hinge].home"]["current"] == {"value": 0.0, "status": "inferred"}
    assert by["joints[lid_hinge].actuated"]["current"] == {"value": "actuated", "status": "inferred"}
    contract = write_json(tmp_path / "contract.json", doc)
    record_version(contract, "agent", "draft")
    folder = tmp_path / "interview"
    write_interview(inventory_path, contract, folder)
    seen = {"joints[lid_hinge].status": "yes", "joints[lid_hinge].limits": [0.0, 1.2]}
    kept = {"up_axis": "+Z", "bodies[lid].status": "yes", "joints[lid_hinge].home": 0.0, "joints[lid_hinge].actuated": "actuated"}
    for part in ("kinematics", "dynamics"):
        data = read_json(folder / f"{part}.json")
        for row in data["questions"]:
            if row["id"] in seen:
                row.update(answer=seen[row["id"]], answered_by="user" if row["id"].endswith("limits") else "proposal", seen=True)
            elif row["id"] in kept:
                row.update(answer=kept[row["id"]], answered_by="proposal")
        write_json(folder / f"{part}.json", data)
    apply_interview(inventory_path, contract, folder)
    status = {r["question_id"]: r["status"] for r in read_json(folder / "applied.json")["answers"]}
    assert [status[k] for k in ("up_axis", "bodies[lid].status", "joints[lid_hinge].status", "joints[lid_hinge].limits",
                                "joints[lid_hinge].home", "joints[lid_hinge].actuated")] == ["kept", "kept", "applied", "applied", "applied", "applied"]
    after = read_json(contract)
    lid = next(b for b in after["bodies"] if b["name"] == "lid")
    hinge = after["joints"][0]
    assert after["up_axis"]["status"] == "inferred" and lid["status"] == "inferred" and hinge["status"] == "confirmed"
    assert hinge["limits"]["upper"] == 1.2 and hinge["evidence"][-1]["kind"] == "design"
    again = ids(generate(after, read_json(inventory_path)))
    assert "up_axis" not in again and "bodies[lid].status" not in again and "joints[lid_hinge].limits" not in again


def test_motion_step_keeps_the_operation_and_a_swing():
    import pytest

    from cadtwin.rigid.contract import motion_step
    lim = {"lid": {"lower": 0.0, "upper": 1.0, "velocity": 2.0}}
    s = motion_step({"joint": "lid", "to": 0.5, "start_s": 0, "operation": " O03 ", "wave": {"amplitude": 0.1, "frequency_hz": 5, "seconds": 3}}, 0, lim)
    assert s["operation"] == "O03" and s["wave"] == {"amplitude": 0.1, "frequency_hz": 5.0, "seconds": 3.0}
    for bad in ({"wave": {"amplitude": 0.6, "frequency_hz": 5, "seconds": 3}}, {"wave": {"amplitude": 0.1}}, {"wave": 3}, {"operation": ""}):
        with pytest.raises(ValueError):
            motion_step({"joint": "lid", "to": 0.5, "start_s": 0, **bad}, 0, lim)


def test_a_value_a_person_gave_is_not_replaced_without_the_person(inventory_path, tmp_path):
    contract = write_json(tmp_path / "contract.json", open_contract(inventory_path))

    def again(folder, value, by):
        write_interview(inventory_path, contract, tmp_path / folder, "", "=limits,=mass")
        for part in ("kinematics", "dynamics"):
            data = read_json(tmp_path / folder / f"{part}.json")
            for row in data["questions"]:
                if row["id"] in value:
                    row.update(answer=value[row["id"]], text="said", answered_by=by)
            write_json(tmp_path / folder / f"{part}.json", data)
        apply_interview(inventory_path, contract, tmp_path / folder)
        got = read_json(tmp_path / folder / "applied.json")
        return {a["question_id"]: (a["status"], a.get("reason")) for a in got["answers"] if a["question_id"] in value}

    limits, mass = "joints[lid_hinge].limits", "bodies[sample].mass_kg"
    assert again("a", {limits: [0, 1.9]}, "user")[limits][0] == "applied"
    assert again("b", {mass: 0.05}, "unattended")[mass][0] == "applied"  # nobody was there: a value taken for now
    for folder, by in (("c", "document"), ("d", "unattended")):
        status, reason = again(folder, {limits: [0, 1.2]}, by)[limits]
        assert status == "conflict" and "a person gave this value" in reason
        assert read_json(contract)["joints"][0]["limits"]["upper"] == 1.9
    assert again("e", {mass: 0.08}, "document")[mass][0] == "applied"  # a value no person gave is replaced by the record
    assert again("f", {limits: [0, 1.5]}, "user")[limits][0] == "applied"  # the person changes their own value
    assert read_json(contract)["joints"][0]["limits"]["upper"] == 1.5
    assert again("g", {mass: 0.07}, "measurement")[mass][0] == "applied"
    assert again("h", {mass: 0.09}, "document")[mass][0] == "conflict"  # a measured value is the person's as well
    assert next(b for b in read_json(contract)["bodies"] if b["name"] == "sample")["mass_kg"] == 0.07
