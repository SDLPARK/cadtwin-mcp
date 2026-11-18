"""Record which code and inputs produced a result, so published numbers can be traced to a code version."""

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


def _git(*args: str) -> str | None:
    root = Path(__file__).resolve().parents[2]  # the project folder; the repository is this folder or the one above it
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
