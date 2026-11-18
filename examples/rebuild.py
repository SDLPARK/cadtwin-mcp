"""Rebuild one recorded interview result from its STEP file and final contract, then compare."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

from cadtwin.rigid.build import run_job as build_job
from cadtwin.rigid.inventory import run_job as inventory_job

HERE = Path(__file__).resolve().parent
MODELS = ("opus", "sonnet", "gpt")


def hashes(path: Path) -> set[str]:
    data = path.read_bytes()
    crlf = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return {hashlib.sha256(data).hexdigest(), hashlib.sha256(crlf).hexdigest()}


def compare(recorded: Path, rebuilt: Path) -> dict:
    files = [f for f in json.loads(recorded.read_text(encoding="utf-8"))["files"] if f["path"] != "report.json"]
    same = [f["path"] for f in files if (rebuilt / f["path"]).is_file() and f["sha256"] in hashes(rebuilt / f["path"])]
    return {"files": len(files), "identical": len(same), "different": sorted({f["path"] for f in files} - set(same))}


def rebuild(module: str, model: str, score: bool) -> dict:
    folder = next(HERE.glob(f"{module}_*"))
    record = folder / model
    if not (record / "contract.json").is_file():
        raise SystemExit(f"no recorded interview {module} {model}")
    out = HERE / "_build" / f"{folder.name}_{model}"
    t0 = time.time()
    inventory_dir = out / "inventory"
    if not (inventory_dir / "inventory.json").is_file():
        inventory_job({"step_path": str(next(folder.glob("*.step"))), "output_dir": str(inventory_dir)}, lambda m: None)
    inventory = inventory_dir / "inventory.json"
    shutil.rmtree(out / "build", ignore_errors=True)
    try:
        build_job({"inventory_path": str(inventory), "contract_path": str(record / "contract.json"),
                   "output_dir": str(out / "build"), "review": True}, lambda m: None)
    except Exception as exc:
        print(f"  build reported: {str(exc)[:200]}")
    package = out / "build" / "contract"
    result = {"module": module, "model": model, "package": str(package), "seconds": round(time.time() - t0, 1),
              **compare(record / "package" / "manifest.json", package)}
    if score:
        from cadtwin_eval.score import score as score_grouping

        s = score_grouping(json.loads((folder / "truth" / "grouping.json").read_text(encoding="utf-8")),
                           json.loads((package / "grouping.json").read_text(encoding="utf-8")),
                           json.loads(inventory.read_text(encoding="utf-8")))
        result["score"] = {k: s.get(k) for k in ("pair_f1", "leaf_accuracy", "truth_bodies", "result_bodies",
                                                 "joints_found", "truth_joints", "detachable_found", "detachable_truth")}
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("module", help="M01, M02, M03, or all")
    ap.add_argument("model", nargs="?", choices=MODELS, help="omit to rebuild all three")
    ap.add_argument("--score", action="store_true", help="score the rebuilt grouping against the design truth")
    a = ap.parse_args()
    modules = [p.name.split("_")[0] for p in sorted(HERE.glob("M0?_*"))] if a.module == "all" else [a.module.upper()]
    for module in modules:
        for model in [a.model] if a.model else MODELS:
            r = rebuild(module, model, a.score)
            print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
