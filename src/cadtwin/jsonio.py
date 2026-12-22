from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any


def patient(act: Any) -> Any:
    """Windows refuses a file for the moment another process replaces or reads it."""
    deadline = time.monotonic() + 1.0
    while True:
        try:
            return act()
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)


def read_json(path: str | Path) -> Any:
    return json.loads(patient(lambda: Path(path).read_text(encoding="utf-8")))


def write_json(path: str | Path, value: Any, indent: int | None = 1) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=indent, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        patient(lambda: os.replace(temporary, path))
        return path
    finally:
        temporary.unlink(missing_ok=True)


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def empty_dir(path: str | Path, label: str = "output_dir") -> Path:
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"{label} must be new or empty: {path}")
    return path
