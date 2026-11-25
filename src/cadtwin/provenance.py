from __future__ import annotations

import datetime
import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path

from . import __version__
from .jsonio import sha256_file

PACKAGES = ("fastmcp", "numpy", "scipy", "cadquery-ocp", "trimesh", "rtree", "coacd", "matplotlib")
VALUE_STATUSES = ("confirmed", "inferred", "assumed", "unknown")


def _tally(values: dict) -> dict:
    counts = dict.fromkeys(VALUE_STATUSES, 0)
    for value in (values or {}).values():
        counts[value["status"]] = counts.get(value["status"], 0) + 1
    return counts


def count_values(report: dict) -> dict:
    joints = {j["name"]: _tally(j.get("values")) for j in report.get("joints") or []}
    bodies = {name: _tally(b.get("values")) for name, b in (report.get("bodies") or {}).items()}
    total = dict.fromkeys(VALUE_STATUSES, 0)
    for counts in [*joints.values(), *bodies.values()]:
        for status, n in counts.items():
            total[status] = total.get(status, 0) + n
    return {"total": total, "joints": joints, "bodies": bodies}


def assumed_values(report: dict) -> list[dict]:
    owners = [("joint", j["name"], j) for j in report.get("joints") or []]
    owners += [("body", name, b) for name, b in (report.get("bodies") or {}).items()]
    return [{"owner": name, "kind": kind, "key": key, "value": v["value"], "basis": v["basis"]}
            for kind, name, row in owners for key, v in (row.get("values") or {}).items() if v["status"] == "assumed"]


def _git(*args: str) -> str | None:
    root = Path(__file__).resolve().parents[2]
    if not any((p / ".git").exists() for p in (root, root.parent)):
        return None
    try:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def code_version() -> dict:
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"cadtwin": __version__, "git_commit": _git("rev-parse", "HEAD"),
            "git_commit_date": _git("log", "-1", "--format=%cI"),
            "git_dirty": None if status is None else bool(status)}


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def provenance(inputs: dict[str, str | Path] | None = None) -> dict:
    files = {key: {"path": str(path), "sha256": sha256_file(path) if Path(path).is_file() else None}
             for key, path in (inputs or {}).items()}
    created = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    return {"code": code_version(), "created_at": created, "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": {name: _version(name) for name in PACKAGES}, "inputs": files}
