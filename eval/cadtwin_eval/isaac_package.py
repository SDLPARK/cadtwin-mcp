from __future__ import annotations

import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from cadtwin.jsonio import empty_dir, read_json, write_json

SCHEMA = "isaac_job.v1"
DEFAULTS = {"physics_hz": 120, "settle_seconds": 2.0, "importer": {}, "visuals": True,
            "drive": {"stiffness": 1.0e5, "damping": 1.0e4, "max_force": 1.0e6,
                      "basis": "test values, not actuator data"}}
RUN_SH = """#!/bin/bash
# Run this job with Isaac Sim (headless). Set ISAAC_SIM_ROOT to the Isaac Sim folder that holds python.sh.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/results}"
mkdir -p "$OUT"
"${ISAAC_SIM_ROOT:?set ISAAC_SIM_ROOT to the Isaac Sim folder}/python.sh" "$HERE/SCRIPT" --job "$HERE/job.json" --out "$OUT"
"""  # noqa: E501


def usd_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", text)


def urdf_counts(root: ET.Element, fixed_base: bool) -> dict:
    links = len(root.findall("link"))
    moving = sum(1 for joint in root.findall("joint") if joint.get("type") != "fixed")
    mass = sum(float(m.get("value")) for m in root.findall("link/inertial/mass"))
    return {"links": links, "moving_joints": moving,
            "expected_dynamic": links if (moving or not fixed_base) else 0, "mass_kg": round(mass, 6)}


def locked_joints(root: ET.Element, articulation: dict) -> list[dict]:
    kinds = {name: kind for kind in ("locked_pending", "assumed_range")
             for name in articulation.get(kind) or []}
    return [{"name": joint.get("name"), "kind": kinds[joint.get("name")],
             "parent": joint.find("parent").get("link"), "child": joint.find("child").get("link")}
            for joint in root.findall("joint") if joint.get("name") in kinds]


def drive_hold_targets(root: ET.Element, homes: dict) -> list[dict]:
    targets = []
    for joint in root.findall("joint"):
        if joint.get("type") in ("revolute", "continuous", "prismatic"):
            home = homes.get(joint.get("name"))
            targets.append({"name": joint.get("name"), "type": joint.get("type"), "home": home,
                            "target": 0.0 if home is None else float(home),
                            "target_basis": "CAD pose (home unknown)" if home is None else "home"})
    return targets


def copy_package(package_dir: Path, target: Path, visuals: bool) -> list[dict]:
    package_dir = Path(package_dir)
    scene = read_json(package_dir / "scene.json")
    report = package_dir / "report.json"
    homes = {j["name"]: j.get("home") for j in read_json(report).get("joints", [])} \
        if report.is_file() else {}
    (target / "meshes").mkdir(parents=True, exist_ok=True)
    for mesh in (package_dir / "meshes").iterdir():
        if visuals or not mesh.name.endswith("_visual.stl"):
            shutil.copy2(mesh, target / "meshes" / mesh.name)
    items = []
    for articulation in scene["articulations"]:
        tree = ET.parse(package_dir / articulation["urdf"])
        if not visuals:
            for link in tree.getroot().iter("link"):
                for element in link.findall("visual"):
                    link.remove(element)
        tree.write(target / articulation["urdf"], encoding="utf-8", xml_declaration=True)
        root = tree.getroot()
        items.append({"name": usd_name(articulation["name"]),
                      "urdf": (target / articulation["urdf"]).as_posix(),
                      "fixed_base": articulation["fixed_base"], "pose_m": articulation["pose_m"],
                      **urdf_counts(root, articulation["fixed_base"]),
                      "locked_joints": locked_joints(root, articulation),
                      "drive_hold_targets": drive_hold_targets(root, homes)})
    return items


def finish(job: dict, out: Path, script: Path) -> dict:
    for entry in job["entries"]:
        for item in entry["urdfs"]:
            item["urdf"] = Path(item["urdf"]).relative_to(out).as_posix()
    write_json(out / "job.json", job)
    shutil.copy2(Path(__file__).with_name("isaac_scene.py"), out / "isaac_scene.py")
    shutil.copy2(script, out / Path(script).name)
    (out / "run.sh").write_text(RUN_SH.replace("SCRIPT", Path(script).name), encoding="utf-8", newline="\n")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {"job_dir": str(out), "job_json": str(out / "job.json"), "entries": len(job["entries"]),
            "bytes": size, "run": "ISAAC_SIM_ROOT=<isaac folder> bash run.sh [results folder]",
            "isaac_runtime_tested": False}


def new_job(out: Path, mode: str, options: dict | None, defaults: dict | None = None) -> dict:
    defaults = DEFAULTS if defaults is None else defaults
    empty_dir(out, "output folder")
    unknown = set(options or {}) - set(defaults)
    if unknown:
        raise ValueError(f"unknown options {sorted(unknown)}; allowed: {sorted(defaults)}")
    return {"schema": SCHEMA, "mode": mode, **defaults, **(options or {}),
            "units": {"trajectory": "rad", "usd_angular_drive_target": "deg", "length": "m"}, "entries": [],
            "assumptions": []}


def read_result(path: Path) -> dict:
    result = read_json(path)
    if result.get("schema") != "isaac_result.v1":
        raise ValueError("not an isaac_result.v1 file")
    entries = result.get("entries", [])
    return {"isaac_runtime_tested": bool(result.get("isaac_runtime_tested")), "isaac": result.get("isaac"),
            "entries": len(entries), "tested": sum(1 for e in entries if e.get("isaac_runtime_tested")),
            "failures": {e["name"]: e["failure"] for e in entries if e.get("failure")},
            "fatal": result.get("fatal"),
            "warnings": {e["name"]: e["warnings"] for e in entries if e.get("warnings")}}
