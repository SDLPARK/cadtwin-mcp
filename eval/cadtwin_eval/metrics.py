from __future__ import annotations

import csv
from pathlib import Path

COUNTS = ("leaf_occurrences", "part_definitions", "bodies", "articulations", "moving_joints", "fixed_joints",
          "assumed_range_joints", "excluded_leaves", "leaves_without_faces", "visual_triangles",
          "collision_pieces", "collision_triangles", "hulls_capped", "max_hull_vertices",
          "hulls_over_64_triangles", "total_mass_kg", "open_shell_leaves", "parts_meshed_face_by_face",
          "faces_skipped")
EVIDENCE = ("part_name", "assembly", "document", "geometry", "interview", "design")
SCORES = ("leaf_accuracy", "pair_f1", "pair_precision", "pair_recall", "body_count_difference",
          "unassigned_leaves", "unmatched_identifiers", "joints_found", "joints_missing", "joints_extra",
          "joint_type_equal", "axis_error_deg_max", "origin_to_axis_m_max", "detachable_found")
COLUMNS = [
    "model", "kind", "variant", "status", "error", *COUNTS,
    "spaces", "spaces_passed", "void_probes", "void_blocked", "support_probes", "support_unsupported",
    "max_support_distance_m", "pending", "assumptions", "package_bytes", "build_seconds",
    "contract_versions", "questions", "human_versions", "human_changed_paths", "contract_confirmed",
    *(f"evidence_{kind}" for kind in EVIDENCE), *(f"score_{key}" for key in SCORES),
    "linear_deflection_m", "relative_deflection", "angular_deflection_rad",
    "isaac_import_ok", "isaac_import_s", "isaac_step_ms_mean", "isaac_step_ms_p95", "isaac_failure",
    "isaac_max_body_drift_m", "isaac_max_drift_body", "isaac_drift_basis", "isaac_max_com_drift_m",
    "isaac_max_rotation_deg", "isaac_max_origin_drift_m", "isaac_max_origin_drift_body",
    "isaac_rigid_bodies", "isaac_static_links", "isaac_frozen_joints", "isaac_locked_joints",
    "isaac_locked_joint_max_move_m", "isaac_drive_hold_max_body_drift_m", "isaac_drive_hold_max_drift_body",
    "isaac_max_sag_m", "isaac_max_sag_body",
    "step_sha256", "inventory_sha256", "code_commit", "code_dirty",
]


def row_from_report(model: str, kind: str, report: dict, package_bytes: int | None = None) -> dict:
    spaces = report["functional_spaces"]
    voids = [s for s in spaces if s["kind"] == "void"]
    supports = [s for s in spaces if s["kind"] == "support"]
    contract = report.get("contract") or {}
    history = contract.get("history") or {}
    evidence = contract.get("evidence_counts") or {}
    code = report["provenance"]["code"]
    counts = {**report["counts"]}
    counts.setdefault("assumed_range_joints", counts.get("locked_pending_joints"))
    return {
        "model": model, "kind": kind, "variant": report["variant"],
        "status": "ok" if report["checks_passed"] else "checks_failed",
        "error": "; ".join(report["checks_failed"]) or None,
        **{key: counts.get(key) for key in COUNTS},
        "spaces": len(spaces), "spaces_passed": sum(1 for s in spaces if s["passed"]),
        "void_probes": sum(s["probes"] for s in voids), "void_blocked": sum(s["blocked"] for s in voids),
        "support_probes": sum(s["probes"] for s in supports),
        "support_unsupported": sum(s["unsupported"] for s in supports),
        "max_support_distance_m": max((s["max_distance_m"] or 0 for s in supports), default=None),
        "pending": len(report["pending"]), "assumptions": len(report["assumptions"]),
        "package_bytes": package_bytes, "build_seconds": report["build_seconds"],
        "contract_versions": history.get("versions"), "questions": history.get("questions"),
        "human_versions": history.get("human_versions"),
        "human_changed_paths": history.get("human_changed_paths"),
        "contract_confirmed": contract.get("confirmed"),
        **{f"evidence_{kind_}": evidence.get(kind_, 0) for kind_ in EVIDENCE},
        **(report.get("tessellation") or {}),
        "step_sha256": None,
        "inventory_sha256": report["provenance"]["inputs"].get("inventory", {}).get("sha256"),
        "code_commit": code.get("git_commit"), "code_dirty": code.get("git_dirty"),
    }


def add_score(row: dict, result: dict) -> dict:
    result = {**result, "unmatched_identifiers": result["identifiers"]["unmatched"]}
    row.update({f"score_{key}": result[key] for key in SCORES})
    return row


def failure_row(model: str, kind: str, variant: str, error: str, status: str = "failed") -> dict:
    return {"model": model, "kind": kind, "variant": variant, "status": status, "error": error}


def write_csv(path: Path, rows: list[dict]) -> Path:
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in COLUMNS})
    return Path(path)
