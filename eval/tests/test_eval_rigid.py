import copy
import csv
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from fixtures import write_hinged_box
from scipy.spatial.transform import Rotation
from test_rigid import good_contract, make_inventory, plan_for, turned_contract

from cadtwin.jsonio import read_json, write_json
from cadtwin.rigid import build
from cadtwin.rigid.contract import record_version
from cadtwin.rigid.inventory import inventory_step
from cadtwin.rigid.select import Index
from cadtwin_eval import cli
from cadtwin_eval.grouping import resolve_grouping
from cadtwin_eval.score import score
from cadtwin_eval.variants import VARIANTS, build_variants, make

TRUTH = {"schema": "rigid_grouping.v1", "length_unit": "mm",
         "bodies": [{"name": "b", "parts": ["HINGED_BOX/BASE_PLATE", "ISO 4762 M3x8"]},
                    {"name": "l", "parts": ["LID_ASSY"]},
                    {"name": "s", "parts": ["SAMPLE"], "detachable": True}],
         "joints": [{"type": "revolute", "parent": "b", "child": "l", "axis": [1, 0, 0],
                     "origin": [0, 80, 25]}]}


@pytest.fixture(scope="module")
def inventory_path(tmp_path_factory):
    return make_inventory(tmp_path_factory.mktemp("box"))


def test_perfect_result_scores_one(inventory_path):
    result = score(TRUTH, good_contract(inventory_path), read_json(inventory_path))
    assert result["leaf_accuracy"] == 1 and result["pair_f1"] == 1
    assert result["joints_found"] == 1 and result["axis_error_deg_max"] == pytest.approx(0, abs=1e-6)
    assert result["origin_to_axis_m_max"] == pytest.approx(0, abs=1e-9)
    assert result["detachable_found"] == 1 and result["identifiers"]["unmatched"] == 0


def test_split_and_merge_errors_move_recall_and_precision(inventory_path):
    split = copy.deepcopy(TRUTH)
    split["bodies"][1]["parts"] = ["LID_ASSY/LID"]
    split["bodies"].append({"name": "pin", "parts": ["HINGE_PIN"]})
    result = score(TRUTH, split, read_json(inventory_path))
    assert result["pair_precision"] == 1 and result["pair_recall"] < 1 and result["leaf_accuracy"] == 7 / 8
    merged = copy.deepcopy(TRUTH)
    merged["bodies"][0]["parts"].append("SAMPLE")
    merged["bodies"].pop(2)
    result = score(TRUTH, merged, read_json(inventory_path))
    assert result["pair_precision"] < 1 and result["pair_recall"] == 1
    assert result["detachable_found"] == 0


def test_joint_axis_error_and_identifier_failures(inventory_path):
    tilted = copy.deepcopy(TRUTH)
    angle = math.radians(10)
    tilted["joints"][0]["axis"] = [math.cos(angle), math.sin(angle), 0]
    tilted["bodies"][0]["parts"] += ["NOT_A_PART", "ISO 4762 M3x8#9", "@center:[500, 500, 500]"]
    result = score(TRUTH, tilted, read_json(inventory_path))
    assert result["axis_error_deg_max"] == pytest.approx(10, abs=1e-6)
    assert result["identifiers"]["unmatched"] == 3
    assert result["identifiers"]["unmatched_by_reason"] == {"no occurrence with this name path": 1,
                                                           "ordinal out of range": 1,
                                                           "no leaf centre within tolerance": 1}
    assert result["leaf_accuracy"] == 1


def test_ordinal_and_centre_identifiers_select_the_same_screw(inventory_path):
    by_ordinal = copy.deepcopy(TRUTH)
    by_ordinal["bodies"][0]["parts"] = ["HINGED_BOX/BASE_PLATE", "ISO 4762 M3x8#1", "ISO 4762 M3x8#2",
                                        "ISO 4762 M3x8#3", "@center:[92, 72, 16]"]
    result = score(TRUTH, by_ordinal, read_json(inventory_path))
    assert result["leaf_accuracy"] == 1 and result["identifiers"]["methods"]["center"] == 1


def test_truth_spaces_on_packages(inventory_path, tmp_path):
    truth = good_contract(inventory_path)
    results = build_variants(inventory_path, None, tmp_path / "pkg", ("contract",), doc=truth)
    good = score(truth, truth, read_json(inventory_path), Path(results["contract"]["package_dir"]))
    assert good["truth_spaces_passed"] == 1


def manifest(tmp_path, inventory_path):
    models = tmp_path / "models"
    models.mkdir()
    write_hinged_box(models / "box.step")
    write_hinged_box(models / "box_inch.step", unit="INCH")
    (models / "broken.step").write_text("not a step file", "utf-8")
    contract = good_contract(inventory_step(models / "box.step", tmp_path / "pre")["inventory_path"])
    contract_path = write_json(models / "box.contract.json", contract)
    record_version(contract_path, "agent", "draft", ["Does the lid move?"])
    write_json(models / "box.truth.json", TRUTH)
    return write_json(tmp_path / "manifest.json", {
        "schema": "batch_manifest.v1", "defaults": {"variants": ["contract", "leaf_links", "single_hull"]},
        "models": [{"id": "own_box", "kind": "own", "step": "models/box.step",
                    "contract": "models/box.contract.json", "truth": "models/box.truth.json"},
                   {"id": "pub_inch", "kind": "public", "step": "models/box_inch.step"},
                   {"id": "broken", "kind": "public", "step": "models/broken.step"}]})


def test_batch_run(inventory_path, tmp_path):
    path = manifest(tmp_path, inventory_path)
    assert cli.main(["run", str(path), "--out", str(tmp_path / "run")]) == 0
    rows = list(csv.DictReader((tmp_path / "run" / "metrics.csv").open(encoding="utf-8")))
    by = {(r["model"], r["variant"]): r for r in rows}
    assert by[("own_box", "contract")]["status"] == "ok"
    assert by[("own_box", "single_hull")]["status"] == "checks_failed"
    assert float(by[("own_box", "contract")]["score_leaf_accuracy"]) == 1.0
    assert by[("own_box", "contract")]["questions"] == "1"
    assert by[("pub_inch", "leaf_links")]["bodies"] == "8"
    assert by[("pub_inch", "contract")]["status"] == "no_contract"
    assert by[("broken", "-")]["status"] == "failed"
    assert by[("own_box", "contract")]["code_commit"]
    assert (tmp_path / "run" / "review_index.html").is_file()
    assert (tmp_path / "run" / "own_box" / "contract" / "review" / "review.html").is_file()


def test_score_cli_writes_json(inventory_path, tmp_path):
    truth = write_json(tmp_path / "truth.json", TRUTH)
    result = write_json(tmp_path / "result.json", good_contract(inventory_path))
    assert cli.main(["score", str(truth), str(result), "--inventory", inventory_path,
                     "--json", str(tmp_path / "score.json")]) == 0
    assert json.loads((tmp_path / "score.json").read_text("utf-8"))["pair_f1"] == 1


def test_comparison_variants_seal_the_pocket(inventory_path, tmp_path):
    results = build_variants(inventory_path, None, tmp_path / "out", VARIANTS,
                             doc=good_contract(inventory_path))
    assert results["contract"]["checks_passed"]
    for variant in ("leaf_links", "single_hull"):
        assert results[variant]["checks_failed"] == ["pocket"]
    assert results["leaf_links"]["counts"]["bodies"] == 8
    assert results["leaf_links"]["counts"]["moving_joints"] == 1
    assert results["single_hull"]["counts"]["collision_pieces"] == 3
    masses = {v: r["counts"]["total_mass_kg"] for v, r in results.items()}
    assert masses["leaf_links"] == pytest.approx(masses["contract"]) == pytest.approx(masses["single_hull"])


def test_baselines_keep_every_other_plan_field(inventory_path):
    plan = plan_for(good_contract(inventory_path), inventory_path)
    plan.collision_default, plan.up_axis = "convex_decomposition", "+Y"
    for variant, method in (("leaf_links", "convex_hull_per_leaf"), ("single_hull", "convex_hull")):
        result = make(plan, variant)
        assert result.up_axis == "+Y"
        assert (result.spaces, result.visual, result.source) == (plan.spaces, plan.visual, plan.source)
        assert result.collision_default == method
        assert {b.collision["method"] for b in result.bodies.values()} == {method}
        assert result.omit == set() and len(plan.omit) == 4
    assert make(plan, "contract") is plan


def _origin(element) -> np.ndarray:
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, 3] = [float(v) for v in element.get("xyz", "0 0 0").split()]
        rpy = [float(v) for v in element.get("rpy", "0 0 0").split()]
        matrix[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    return matrix


def hinge_axis(package: Path) -> np.ndarray:
    for articulation in read_json(package / "scene.json")["articulations"]:
        urdf = ET.parse(package / articulation["urdf"])
        joints = {j.find("child").get("link"): j for j in urdf.iter("joint")}
        joint = hinge = next((j for j in joints.values() if j.get("name") == "lid_hinge"), None)
        if hinge is None:
            continue
        matrix = _origin(hinge.find("origin"))
        while (joint := joints.get(joint.find("parent").get("link"))) is not None:
            matrix = _origin(joint.find("origin")) @ matrix
        axis = [float(v) for v in hinge.find("axis").get("xyz").split()]
        return (np.asarray(articulation["pose_m"], float) @ matrix)[:3, :3] @ axis
    raise AssertionError("no lid_hinge")


def test_baselines_share_the_contract_up_axis(inventory_path, tmp_path):
    doc = good_contract(inventory_path)
    doc["joints"][0]["limits"] = {"lower": 0.0, "upper": 1.9}
    doc["up_axis"] = {"axis": "+X", "status": "confirmed",
                      "evidence": [{"kind": "interview", "ref": "Q3", "text": "the box stands on its side"}]}
    results = build_variants(inventory_path, None, tmp_path / "pkg", VARIANTS, doc=doc)
    axes = {variant: hinge_axis(Path(result["package_dir"])) for variant, result in results.items()}
    assert abs(axes["contract"][2]) == pytest.approx(1)
    for variant in VARIANTS:
        assert axes[variant] == pytest.approx(axes["contract"])


def test_a_y_up_model_gets_the_truth_results_of_its_z_up_twin(inventory_path, tmp_path):
    turned = make_inventory(tmp_path / "y_up", up="+Y")
    twins = {"z": (inventory_path, good_contract(inventory_path)),
             "y": (turned, turned_contract(good_contract(turned), "+Y"))}
    found = {}
    for side, (inventory, doc) in twins.items():
        doc["bodies"][0]["collision"] = {"method": "convex_hull_per_solid"}
        package = Path(build.build_package(inventory, doc, tmp_path / side)["package_dir"])
        inventory = read_json(inventory)
        found[side] = json.loads(json.dumps({"score": score(doc, doc, inventory, package)["truth_spaces"]}),
                                 parse_float=lambda v: round(float(v), 9))
    assert found["z"]["score"][0]["blocked"] > 0
    assert found["y"] == found["z"]


def test_a_leaf_of_curves_only_gets_no_link(tmp_path):
    inventory_path = make_inventory(tmp_path, sketch=True)
    sketch = next(p for p in read_json(inventory_path)["parts"] if p["name"] == "SKETCH")
    assert sketch["counts"]["faces"] == 0 and sketch["counts"]["edges"] == 2
    results = build_variants(inventory_path, None, tmp_path / "pkg", ["leaf_links"])
    report = read_json(results["leaf_links"]["report_path"])
    assert report["counts"]["leaves_without_faces"] == 1
    assert report["counts"]["bodies"] == report["counts"]["leaf_occurrences"] - 1
    assert any("no faces" in issue and "no link" in issue for issue in report["issues"])


def test_written_grouping_reads_back_to_the_same_partition(inventory_path, tmp_path):
    result = build.build_package(inventory_path, good_contract(inventory_path), tmp_path / "pkg")
    grouping = read_json(tmp_path / "pkg" / "grouping.json")
    index = Index(read_json(inventory_path))
    back = resolve_grouping(grouping, index)
    original = plan_for(good_contract(inventory_path), inventory_path)
    assert back.unmatched == [] and back.leaf_body() == original.leaf_body()
    assert np.allclose(back.joints[0].origin, [0, 0.08, 0.025])
    assert result["counts"]["leaf_occurrences"] == 8
