"""Background jobs: one detached worker at a time, under a memory cap."""

from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import psutil

from .jsonio import read_json, write_json

TASKS = {
    "step_inventory": "cadtwin.rigid.inventory:run_job",
    "rigid_build": "cadtwin.rigid.build:run_job",
    "rigid_split": "cadtwin.rigid.split:run_job",
    "part_step": "cadtwin.rigid.split:run_job",
}
TERMINAL = {"succeeded", "failed"}
JOB_ID = re.compile(r"[0-9a-f]{32}")


def state_dir() -> Path:
    if os.environ.get("CADTWIN_STATE_DIR"):
        return Path(os.environ["CADTWIN_STATE_DIR"])
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "state")
    return Path(base) / "cadtwin" / "jobs"


def memory_cap_bytes() -> int:
    return int(float(os.environ.get("CADTWIN_MAX_RSS_GB", "24")) * 1024**3)


def _spawn(args: list[str], log: Path) -> subprocess.Popen:
    options: dict[str, Any] = {"stdin": subprocess.DEVNULL, "close_fds": True}
    with log.open("ab") as stream:
        options.update(stdout=stream, stderr=stream)
        if os.name != "nt":
            return subprocess.Popen(args, start_new_session=True, **options)
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            return subprocess.Popen(args, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB,
                                    **options)
        except OSError:
            return subprocess.Popen(args, creationflags=flags, **options)


def submit(kind: str, params: dict, task: str | None = None) -> dict:
    task = task or TASKS.get(kind)
    if task is None:
        raise ValueError(f"unknown job kind: {kind}")
    job_id = uuid.uuid4().hex
    folder = state_dir() / job_id
    folder.mkdir(parents=True)
    now = time.time()
    write_json(folder / "request.json", {"job_id": job_id, "kind": kind, "task": task, "params": params,
                                         "created_at": now})
    write_json(folder / "status.json", {"job_id": job_id, "kind": kind, "status": "queued", "stage": "queued",
                                        "created_at": now, "pid": None, "error": None, "result": None})
    process = _spawn([sys.executable, "-m", "cadtwin.jobs", str(folder)], folder / "worker.log")
    try:
        created = psutil.Process(process.pid).create_time()
    except psutil.Error:
        created = None
    write_json(folder / "launch.json", {"pid": process.pid, "create_time": created})
    return {"job_id": job_id, "status": "queued", "log_path": str(folder / "worker.log")}


def _same_process(pid: int | None, create_time: float | None) -> bool:
    if not pid:
        return False
    try:
        process = psutil.Process(pid)
        alive = process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        return alive and (create_time is None or abs(process.create_time() - create_time) < 0.01)
    except psutil.Error:
        return False


def _alive(folder: Path, data: dict) -> bool:
    if data.get("pid"):
        return _same_process(data["pid"], data.get("pid_create_time"))
    try:
        launch = read_json(folder / "launch.json")
    except (OSError, ValueError):
        return time.time() - data.get("created_at", 0) < 30
    return _same_process(launch.get("pid"), launch.get("create_time"))


def status(job_id: str) -> dict:
    if not JOB_ID.fullmatch(job_id or ""):
        raise ValueError("job_id must be 32 lowercase hex characters")
    folder = state_dir() / job_id
    if not (folder / "status.json").is_file():
        return {"job_id": job_id, "status": "failed", "stage": "not_found",
                "error": {"code": "NOT_FOUND", "message": "unknown job_id"}}
    data = read_json(folder / "status.json")
    if data["status"] not in TERMINAL and not _alive(folder, data):
        data = read_json(folder / "status.json")
        if data["status"] not in TERMINAL:
            data.update(status="failed", stage="worker_exited", finished_at=time.time(),
                        error={"code": "WORKER_EXITED",
                               "message": "worker stopped without a final status; see log"})
            write_json(folder / "status.json", data)
    end = data.get("finished_at") or time.time()
    data["elapsed_sec"] = round(end - data["started_at"], 3) if data.get("started_at") else None
    data["log_path"] = str(folder / "worker.log")
    return data


class _Status:
    def __init__(self, folder: Path):
        self.path = folder / "status.json"
        self.data = read_json(self.path)
        self.lock = threading.Lock()

    def update(self, **values: Any) -> None:
        with self.lock:
            if self.data["status"] in TERMINAL and values.get("status") not in (None, self.data["status"]):
                return
            self.data.update(values)
            write_json(self.path, self.data)


class _Slot:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("a+b")

    def try_acquire(self) -> bool:
        try:
            if os.name == "nt":
                import msvcrt

                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False


def _watch_memory(status: _Status, cap: int) -> None:
    process = psutil.Process()
    peak = 0
    while True:
        children = process.children(recursive=True)
        rss = process.memory_info().rss
        for child in children:
            try:
                rss += child.memory_info().rss
            except psutil.Error:
                pass
        peak = max(peak, rss)
        if rss > cap:
            status.update(status="failed", stage="memory_limit", finished_at=time.time(),
                          rss_bytes=rss, peak_rss_bytes=peak,
                          error={"code": "MEMORY_LIMIT",
                                 "message": f"worker RSS {rss} bytes passed the cap {cap}"})
            for child in children:
                try:
                    child.kill()
                except psutil.Error:
                    pass
            os._exit(3)
        status.update(rss_bytes=rss, peak_rss_bytes=peak)
        time.sleep(1.0)


def _work(folder: Path) -> int:
    request = read_json(folder / "request.json")
    status = _Status(folder)
    me = psutil.Process()
    status.update(pid=me.pid, pid_create_time=me.create_time(), stage="waiting_for_worker_slot")
    slot = _Slot(state_dir() / "worker.lock")
    while not slot.try_acquire():
        time.sleep(0.5)
    status.update(status="running", stage="starting", started_at=time.time())
    threading.Thread(target=_watch_memory, args=(status, memory_cap_bytes()), daemon=True).start()
    try:
        module, name = request["task"].split(":")
        function = getattr(importlib.import_module(module), name)
        result = function(request["params"], lambda stage: status.update(stage=stage))
        status.update(status="succeeded", stage="done", result=result, finished_at=time.time())
        return 0
    except Exception as exc:  # noqa: BLE001 - every failure becomes a reported status
        traceback.print_exc()
        status.update(status="failed", stage="failed", finished_at=time.time(),
                      error={"code": getattr(exc, "code", type(exc).__name__), "message": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(_work(Path(sys.argv[1])))
