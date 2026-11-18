"""Opt-in inventory jobs on large STEP files listed in CADTWIN_LARGE_STEP_FILES."""

import os
import time
from pathlib import Path

import pytest

from cadtwin import jobs
from cadtwin.jsonio import read_json

FILES = [Path(p) for p in os.environ.get("CADTWIN_LARGE_STEP_FILES", "").split(os.pathsep) if p.strip()]


@pytest.mark.skipif(not FILES, reason="set CADTWIN_LARGE_STEP_FILES to run")
@pytest.mark.parametrize("step", FILES, ids=[p.name for p in FILES])
def test_large_step_inventory(step, tmp_path, monkeypatch):
    monkeypatch.setenv("CADTWIN_STATE_DIR", str(tmp_path / "state"))
    job = jobs.submit("step_inventory", {"step_path": str(step), "output_dir": str(tmp_path / "inventory")})
    deadline = time.monotonic() + 3 * 3600
    while (status := jobs.status(job["job_id"]))["status"] not in jobs.TERMINAL:
        assert time.monotonic() < deadline, status
        time.sleep(5)
    assert status["status"] == "succeeded", status["error"]
    inventory = read_json(status["result"]["inventory_path"])
    summary = inventory["summary"]
    assert summary["leaf_occurrences"] > 0
    assert inventory["source"]["units"]["length_scales_m"], "every representation has a decoded unit"
    assert status["peak_rss_bytes"] < jobs.memory_cap_bytes()
    print(step.name, summary,
          f"peak RSS {status['peak_rss_bytes'] / 1e9:.2f} GB in {status['elapsed_sec']} s")
