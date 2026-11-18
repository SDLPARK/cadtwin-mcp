"""Job runner with real detached worker processes."""

import os
import time
from pathlib import Path

import pytest

from cadtwin import jobs

TESTS = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("CADTWIN_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(TESTS), os.environ.get("PYTHONPATH", "")]))


def wait(job_id, timeout=60.0, until=jobs.TERMINAL):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = jobs.status(job_id)
        if result["status"] in until:
            return result
        time.sleep(0.2)
    raise AssertionError(f"job did not reach {until}: {jobs.status(job_id)}")


def test_success_returns_result_and_reports_timing():
    submitted = jobs.submit("test", {"x": 21}, task="job_tasks:ok")
    assert submitted["status"] == "queued"
    result = wait(submitted["job_id"])
    assert result["status"] == "succeeded", result
    assert result["result"] == {"value": 42}
    assert result["elapsed_sec"] >= 0
    assert Path(result["log_path"]).is_file()


def test_task_exception_becomes_failed_status_with_code():
    result = wait(jobs.submit("test", {}, task="job_tasks:fail")["job_id"])
    assert result["status"] == "failed"
    assert result["error"]["code"] == "ValueError"
    assert "bad input" in result["error"]["message"]


def test_worker_that_dies_without_status_is_reported_failed():
    result = wait(jobs.submit("test", {}, task="job_tasks:crash")["job_id"])
    assert result["status"] == "failed"
    assert result["error"]["code"] == "WORKER_EXITED"


def test_memory_cap_stops_the_worker(monkeypatch):
    monkeypatch.setenv("CADTWIN_MAX_RSS_GB", "0.15")
    result = wait(jobs.submit("test", {"megabytes": 400}, task="job_tasks:hog")["job_id"])
    assert result["status"] == "failed"
    assert result["error"]["code"] == "MEMORY_LIMIT"
    assert result["peak_rss_bytes"] > 0.15 * 1024**3


def test_heavy_jobs_run_one_at_a_time():
    first = jobs.submit("test", {"seconds": 3.0}, task="job_tasks:slow")["job_id"]
    wait(first, until={"running"})
    second = jobs.submit("test", {"seconds": 0.1}, task="job_tasks:slow")["job_id"]
    time.sleep(1.5)
    waiting = jobs.status(second)
    assert waiting["status"] == "queued" and waiting["stage"] == "waiting_for_worker_slot"
    assert wait(first)["status"] == "succeeded"
    assert wait(second)["status"] == "succeeded"


def test_unknown_and_malformed_ids():
    assert jobs.status("0" * 32)["error"]["code"] == "NOT_FOUND"
    with pytest.raises(ValueError):
        jobs.status("../etc")
    with pytest.raises(ValueError):
        jobs.submit("no_such_kind", {})
