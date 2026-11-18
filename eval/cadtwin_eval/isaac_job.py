"""Isaac Sim bench job folders and the collection of their results."""

from __future__ import annotations

import json
from pathlib import Path

from cadtwin.jsonio import read_json
from .isaac_package import copy_package, finish, new_job, usd_name

from .metrics import write_csv

TEST_VALUES = "test values, not actuator data"
DEFAULTS = {"physics_hz": 120, "settle_seconds": 2.0, "repeats": 3, "warmup": True, "entry_timeout_s": 1800,
            "unstable_m": 0.5, "importer": {}, "visuals": True,
            "drive": {"stiffness": 1.0e5, "damping": 1.0e4, "max_force": 1.0e6, "basis": TEST_VALUES},
            "static_drive_hold": True,
            "drive_hold_gains": {"angular_stiffness": 1.0e5, "angular_damping": 1.0e4,
                                 "linear_stiffness": 1.0e7, "linear_damping": 1.0e5, "max_force": 1.0e6,
                                 "units": "USD drive: angular per degree, linear per metre",
                                 "basis": TEST_VALUES}}
DRIVE_HOLD_ASSUMPTION = (
    "static_drive_hold rest run: every moving joint is held by a position drive at its home (the CAD pose "
    "when the home is unknown); the drive_hold_gains are test values, not actuator data, and its drift is an "
    "optimistic lower bound because joints that are free in reality are held too")


def bench_job(packages: list[dict], out_dir: Path, options: dict | None = None) -> dict:
    out = Path(out_dir)
    job = new_job(out, "bench", options, DEFAULTS)
    job["name"] = out.name
    if job["static_drive_hold"]:
        job["assumptions"].append(DRIVE_HOLD_ASSUMPTION)
    for package in packages:
        name = usd_name(f"{package['model']}__{package['variant']}")
        if any(e["name"] == name for e in job["entries"]):
            raise ValueError(f"duplicate entry {name}")
        report = read_json(Path(package["package_dir"]) / "report.json")
        job["entries"].append({
            "name": name, "model": package["model"], "variant": package["variant"],
            "urdfs": copy_package(Path(package["package_dir"]), out / "packages" / name, job["visuals"]),
            "package_counts": {k: report["counts"].get(k) for k in (
                "bodies", "moving_joints", "collision_pieces", "visual_triangles")},
            "tessellation": report.get("tessellation")})
    return finish(job, out, Path(__file__).with_name("isaac_bench.py"))


def isaac_jobs(run_dir: Path, out: Path, variants: list[str] | None, models: list[str] | None,
               options: dict) -> dict:
    packages = []
    for scene in sorted(Path(run_dir).glob("*/*/scene.json")):
        variant, model = scene.parent.name, scene.parent.parent.name
        if (not variants or variant in variants) and (not models or model in models):
            packages.append({"model": model, "variant": variant, "package_dir": scene.parent})
    if not packages:
        raise ValueError(f"no packages found in {run_dir}")
    return bench_job(packages, out, options)


def _largest(values: list):
    return max(values, key=lambda v: float("inf") if v == "non-finite" else v) if values else None


def _columns(entry: dict) -> dict:
    locked, held = entry.get("locked_joints"), entry.get("static_drive_hold") or {}
    physx, compare = entry.get("physx_joints"), entry.get("static_compare") or {}
    basis = "; ".join(filter(None, (entry.get("drift_basis"), entry.get("drift_over")))) or None
    return {
        "isaac_import_ok": entry["isaac_runtime_tested"], "isaac_import_s": entry.get("import_s"),
        "isaac_step_ms_mean": entry.get("step_ms_mean"), "isaac_step_ms_p95": entry.get("step_ms_p95"),
        "isaac_failure": entry.get("failure"),
        "isaac_rigid_bodies": (entry.get("census") or {}).get("rigid_bodies"),
        **{f"isaac_{key}": entry.get(key) for key in (
            "max_body_drift_m", "max_drift_body", "max_com_drift_m", "max_rotation_deg", "max_origin_drift_m",
            "max_origin_drift_body", "static_links")},
        "isaac_drift_basis": basis,
        "isaac_frozen_joints": None if physx is None else sum(
            1 for r in physx if r.get("max_velocity") not in (None, "non-finite") and r["max_velocity"] <= 0),
        "isaac_locked_joints": None if locked is None else len(locked),
        "isaac_locked_joint_max_move_m": _largest([r["max_move_m"] for r in locked or []
                                                   if r.get("max_move_m") is not None]),
        "isaac_drive_hold_max_body_drift_m": held.get("max_body_drift_m"),
        "isaac_drive_hold_max_drift_body": held.get("max_drift_body"),
        "isaac_max_sag_m": compare.get("max_sag_m"), "isaac_max_sag_body": compare.get("max_sag_body")}


def collect(run_dir: Path, results: list[Path]) -> Path:
    lines = (Path(run_dir) / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    found = {}
    for path in results:
        result = read_json(path)
        if result.get("schema") != "isaac_result.v1":
            raise ValueError(f"not an isaac_result.v1 file: {path}")
        found.update({(e.get("model"), e.get("variant")): e for e in result["entries"]})
    for row in rows:
        if (row["model"], row["variant"]) in found:
            row.update(_columns(found[(row["model"], row["variant"])]))
    return write_csv(Path(run_dir) / "metrics_isaac.csv", rows)
