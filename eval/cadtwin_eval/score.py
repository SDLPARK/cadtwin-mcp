"""Score a rigid grouping against a design truth (rigid_contract.v2 or rigid_grouping.v1)."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import linear_sum_assignment

from cadtwin.jsonio import read_json
from cadtwin.rigid import spaces
from cadtwin.rigid.build import turned_spec
from cadtwin.rigid.contract import Plan, history_paths
from cadtwin.rigid.select import Index

from .grouping import resolve

ROTATIONAL = ("revolute", "continuous")


def _pairs(n: int) -> int:
    return n * (n - 1) // 2


def _line_distance(point, line_point, line_axis) -> float:
    offset = np.asarray(point) - np.asarray(line_point)
    return float(np.linalg.norm(offset - np.dot(offset, line_axis) * line_axis))


def compare_partitions(truth: Plan, result: Plan, leaves: list[str]) -> tuple[dict, dict[str, str]]:
    truth_of = truth.leaf_body()
    result_of = result.leaf_body()
    scored = [leaf for leaf in leaves if leaf in truth_of]
    labels = [result_of.get(leaf, f"~{leaf}") for leaf in scored]
    truth_names = sorted({truth_of[leaf] for leaf in scored})
    result_names = sorted(set(labels))
    table = np.zeros((len(truth_names), len(result_names)), int)
    t_index = {name: i for i, name in enumerate(truth_names)}
    r_index = {name: j for j, name in enumerate(result_names)}
    for leaf, label in zip(scored, labels, strict=True):
        table[t_index[truth_of[leaf]], r_index[label]] += 1
    rows, cols = linear_sum_assignment(-table) if table.size else ([], [])
    matched = int(table[rows, cols].sum()) if table.size else 0
    same_both = sum(_pairs(int(n)) for n in table.ravel())
    same_truth = sum(_pairs(int(n)) for n in table.sum(1))
    same_result = sum(_pairs(int(n)) for n in table.sum(0))
    precision = same_both / same_result if same_result else 1.0
    recall = same_both / same_truth if same_truth else 1.0
    mapping = {truth_names[i]: result_names[j] for i, j in zip(rows, cols, strict=True) if table[i, j] > 0}
    proper = [name for name in result_names if not name.startswith("~")]
    detachable_truth = [name for name in truth_names if truth.bodies[name].detachable]
    detachable_hit = sum(1 for name in detachable_truth
                         if name in mapping and not mapping[name].startswith("~")
                         and result.bodies[mapping[name]].detachable)
    detachable_extra = sum(1 for name in proper if result.bodies[name].detachable
                           and name not in {mapping.get(t) for t in detachable_truth})
    return {
        "scored_leaves": len(scored), "truth_bodies": len(truth_names), "result_bodies": len(proper),
        "body_count_difference": len(proper) - len(truth_names),
        "unassigned_leaves": sum(1 for label in labels if label.startswith("~")),
        "leaf_accuracy": matched / len(scored) if scored else None,
        "pair_precision": precision, "pair_recall": recall,
        "pair_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "detachable_truth": len(detachable_truth), "detachable_found": detachable_hit,
        "detachable_extra": detachable_extra,
    }, mapping


def compare_joints(truth: Plan, result: Plan, mapping: dict[str, str]) -> dict:
    rows, used = [], set()
    for joint in truth.joints:
        parent, child = mapping.get(joint.parent), mapping.get(joint.child)
        found, reversed_ = None, False
        for k, candidate in enumerate(result.joints):
            if k in used:
                continue
            if (candidate.parent, candidate.child) == (parent, child):
                found = k
                break
            if (candidate.parent, candidate.child) == (child, parent):
                found, reversed_ = k, True
        if found is None:
            rows.append({"joint": joint.name, "found": False})
            continue
        used.add(found)
        other = result.joints[found]
        row = {"joint": joint.name, "found": True, "matched": other.name, "reversed": reversed_,
               "type_equal": other.type == joint.type,
               "type_family_equal": (other.type in ROTATIONAL) == (joint.type in ROTATIONAL)
               and (other.type == "prismatic") == (joint.type == "prismatic")}
        if joint.axis is not None and other.axis is not None:
            cosine = min(1.0, abs(float(np.dot(joint.axis, other.axis))))
            row["axis_error_deg"] = math.degrees(math.acos(cosine))
            if joint.type in ROTATIONAL and joint.origin is not None and other.origin is not None:
                row["origin_to_axis_m"] = max(_line_distance(joint.origin, other.origin, other.axis),
                                              _line_distance(other.origin, joint.origin, joint.axis))
        row["limits_pending"] = other.limits.get("status") == "pending"
        rows.append(row)
    found = [r for r in rows if r["found"]]
    axis = [r["axis_error_deg"] for r in found if "axis_error_deg" in r]
    origin = [r["origin_to_axis_m"] for r in found if "origin_to_axis_m" in r]
    return {
        "truth_joints": len(truth.joints), "result_joints": len(result.joints),
        "joints_found": len(found), "joints_missing": len(rows) - len(found),
        "joints_extra": len(result.joints) - len(used),
        "joints_reversed": sum(1 for r in found if r["reversed"]),
        "joint_type_equal": sum(1 for r in found if r["type_equal"]),
        "joint_type_family_equal": sum(1 for r in found if r["type_family_equal"]),
        "axis_error_deg_max": max(axis) if axis else None,
        "axis_error_deg_mean": float(np.mean(axis)) if axis else None,
        "origin_to_axis_m_max": max(origin) if origin else None,
        "joint_rows": rows,
    }


def package_space_checks(truth: Plan, result: Plan, package_dir: Path) -> list[dict]:
    report = read_json(Path(package_dir) / "report.json")
    rotation = np.asarray(report["up_axis"]["rotation"], float)[:3, :3]
    pieces = []
    for name, body in report["bodies"].items():
        leaves = set(result.bodies[name].leaves) if name in result.bodies else set()
        origin = np.asarray(body["frame_origin_world_m"])
        for i in range(body["collision_pieces"]):
            mesh = trimesh.load_mesh(Path(package_dir) / "meshes" / f"{name}_c{i:03d}.obj", process=False)
            mesh.apply_translation(origin)
            pieces.append((leaves, mesh))
    return [spaces.check(turned_spec(space, rotation), pieces) for space in truth.spaces]


def score_history(truth_doc: dict, contract_path: Path, inventory: dict) -> list[dict]:
    history, log = history_paths(Path(contract_path))
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if log.is_file() else []
    rows = []
    for snapshot in sorted(history.glob("v*.json")):
        version = int(snapshot.stem[1:])
        made = next((e for e in entries if e["version"] == version and e["new_version"]), {})
        result = score(truth_doc, read_json(snapshot), inventory)
        rows.append({"version": version, "actor": made.get("actor"), "time": made.get("time"),
                     "questions_so_far": sum(len(e["questions"]) for e in entries if e["version"] <= version),
                     **{key: result[key] for key in (
                         "leaf_accuracy", "pair_f1", "pair_precision", "pair_recall", "body_count_difference",
                         "joints_found", "joints_missing", "joints_extra", "joint_type_equal",
                         "axis_error_deg_max", "origin_to_axis_m_max", "detachable_found")},
                     "unmatched_identifiers": result["identifiers"]["unmatched"]})
    return rows


def score(truth_doc: dict, result_doc: dict, inventory: dict, package_dir: Path | None = None) -> dict:
    index = Index(inventory)
    truth = resolve(truth_doc, index)
    result = resolve(result_doc, index)
    usable = [leaf for leaf in index.leaves if leaf not in truth.unusable and leaf not in truth.excluded]
    partition, mapping = compare_partitions(truth, result, usable)
    errors = Counter(u["error"].split(" (")[0] for u in result.unmatched)
    out = {
        "truth_source": truth.source, "result_source": result.source,
        "identifiers": {"methods": dict(result.match_methods), "unmatched": len(result.unmatched),
                        "unmatched_by_reason": dict(errors), "overlapping_leaves": len(result.overlapping)},
        "truth_problems": len(truth.unmatched) + len([e for e in truth.errors if "evidence" not in e]),
        **partition, **compare_joints(truth, result, mapping), "body_mapping": mapping,
    }
    if package_dir and truth.spaces:
        checks = package_space_checks(truth, result, package_dir)
        out["truth_spaces"] = checks
        out["truth_spaces_passed"] = sum(1 for c in checks if c["passed"])
    return out
