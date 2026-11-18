"""cadtwin-eval (also python -m cadtwin_eval): batch runs, scores, checks, Isaac bench jobs, public
bundles."""

from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

from cadtwin.jsonio import empty_dir, read_json, sha256_file, write_json
from cadtwin.provenance import provenance

MANIFEST_SCHEMA = "batch_manifest.v1"


def _new_folder(out: Path) -> Path:
    out = empty_dir(out, "--out")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _log(path: Path, **entry) -> None:
    entry["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _models(manifest_path: Path) -> list[dict]:
    manifest = read_json(manifest_path)
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"manifest schema must be {MANIFEST_SCHEMA}")
    base = manifest_path.parent
    defaults = manifest.get("defaults") or {}
    models, seen = [], set()
    for row in manifest["models"]:
        if row["id"] in seen:
            raise ValueError(f"duplicate model id {row['id']}")
        seen.add(row["id"])
        resolved = {**row}
        for key in ("step", "contract", "truth"):
            if row.get(key):
                path = Path(row[key])
                resolved[key] = path if path.is_absolute() else (base / path).resolve()
        resolved["variants"] = row.get("variants") or defaults.get("variants") or ["contract"]
        resolved["visual"] = defaults.get("visual")
        models.append(resolved)
    return models


def _inventory(step: Path, cache: Path) -> Path:
    from cadtwin.rigid.inventory import inventory_step

    digest = sha256_file(step)
    for target in sorted(cache.glob(f"{digest[:16]}*/inventory.json")):
        if read_json(target)["source"]["sha256"] == digest:
            return target
    folder, attempt = cache / digest[:16], 1
    while folder.exists():
        attempt += 1
        folder = cache / f"{digest[:16]}_{attempt}"
    return Path(inventory_step(step, folder)["inventory_path"])


def run(manifest_path: Path, out: Path, cache: Path | None, variants: list[str] | None,
        review: bool) -> list[dict]:
    from cadtwin.rigid.review import render_package

    from .metrics import add_score, failure_row, row_from_report, write_csv
    from .review_index import render_index
    from .score import score
    from .variants import build_variants

    out = _new_folder(out)
    cache = Path(cache) if cache else out / "inventories"
    log = out / "batch_log.jsonl"
    write_json(out / "provenance.json", provenance({"manifest": manifest_path}))
    rows = []
    for model in _models(Path(manifest_path)):
        name, kind = model["id"], model.get("kind")
        started = time.monotonic()
        _log(log, model=name, event="start")
        try:
            inventory_path = _inventory(model["step"], cache)
            contract = model.get("contract")
            contract = contract if contract and Path(contract).is_file() else None
            results = build_variants(inventory_path, contract, out / name, variants or model["variants"],
                                     visual=model["visual"])
            for variant, result in results.items():
                package = Path(result["package_dir"])
                row = row_from_report(name, kind, read_json(result["report_path"]),
                                      read_json(package / "manifest.json")["bytes"])
                row["step_sha256"] = read_json(inventory_path)["source"]["sha256"]
                if variant == "contract" and review:
                    row["review_path"] = render_package(package)
                if model.get("truth") and variant == "contract":
                    scored = score(read_json(model["truth"]), read_json(contract), read_json(inventory_path),
                                   package)
                    write_json(package / "score.json", scored)
                    add_score(row, scored)
                rows.append(row)
            if not contract:
                rows.append(failure_row(name, kind, "contract", "no contract yet", status="no_contract"))
            _log(log, model=name, event="done", seconds=round(time.monotonic() - started, 1))
        except Exception as exc:  # noqa: BLE001 - one model's failure must not stop the batch
            rows.append(failure_row(name, kind, "-", f"{type(exc).__name__}: {exc}"))
            _log(log, model=name, event="failed", error=str(exc), traceback=traceback.format_exc()[-2000:])
        with (out / "metrics.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_csv(out / "metrics.csv", rows)
    if review:
        shown = [r for r in rows if r.get("variant") in ("contract", "-") or r.get("status") == "failed"]
        render_index(shown, out / "review_index.html")
    return rows


def public_bundle(run_dir: Path, manifest_path: Path | None, out: Path) -> Path:
    from cadtwin.rigid.contract import history_paths

    run_dir, out = Path(run_dir), _new_folder(out)
    included = []

    def take(source: Path, target: Path):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        included.append(target)

    for name in ("metrics.csv", "metrics.jsonl", "provenance.json"):
        if (run_dir / name).is_file():
            take(run_dir / name, out / name)
    sources = []
    for model in _models(manifest_path) if manifest_path else []:
        contract, target = model.get("contract"), out / "contracts" / model["id"]
        if contract and Path(contract).is_file():
            take(Path(contract), target / "contract.json")
            history, log = history_paths(Path(contract))
            if log.is_file():
                take(log, target / "contract.log.jsonl")
            for version in sorted(history.glob("v*.json")) if history.is_dir() else []:
                take(version, target / "history" / version.name)
        score_file = run_dir / model["id"] / "contract" / "score.json"
        if score_file.is_file():
            take(score_file, out / "scores" / f"{model['id']}.json")
        sources.append({"id": model["id"], "kind": model.get("kind"), **(model.get("source") or {}),
                        "step_sha256": sha256_file(model["step"]) if Path(model["step"]).is_file() else None})
    write_json(out / "sources.json", sources)
    included.append(out / "sources.json")
    write_json(out / "bundle_manifest.json", {
        "schema": "public_bundle.v1",
        "note": "No CAD-derived geometry is included; fetch each STEP from its source and check step_sha256.",
        "files": [{"path": p.relative_to(out).as_posix(), "sha256": sha256_file(p)} for p in included]})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cadtwin-eval", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--inventory-cache", type=Path)
    p.add_argument("--variants")
    p.add_argument("--no-review", action="store_true")
    p.add_argument("--public-bundle", type=Path)
    p = sub.add_parser("score")
    p.add_argument("truth", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--package", type=Path)
    p.add_argument("--history", action="store_true",
                   help="score every recorded version of the RESULT contract")
    p.add_argument("--json", type=Path)
    p = sub.add_parser("spaces")
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--urdf", type=Path, nargs="+", required=True)
    p.add_argument("--grouping", type=Path)
    p.add_argument("--json", type=Path)
    p = sub.add_parser("review-video", help="record the review page's Play all as an mp4 (Chrome, ffmpeg)")
    p.add_argument("package", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--simplify", action="append", default=[], metavar="PATTERN",
                   help="name pattern (case-insensitive, * and ?) of a vendor part drawn as a box")
    p.add_argument("--credits", type=Path, help="UTF-8 text file, one closing-card line per non-empty line")
    p.add_argument("--title", help="the model's name in the video (default: the package's model folder)")
    p.add_argument("--parts", type=Path,
                   help='JSON list of {"pattern", "action": "simplify"|"keep", "reason"}; '
                        "simplify ones are drawn as boxes, all are kept in the JSON")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--size", default="1920x1080")
    p.add_argument("--detachables", choices=("extract", "mark"), default="extract",
                   help="extract: detachables leave along their removal plans; mark: they stay, highlighted")
    p = sub.add_parser("public-bundle")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("isaac-jobs")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variants")
    p.add_argument("--models")
    p.add_argument("--no-visuals", action="store_true", help="drop visual meshes: physics-only import timing")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--settle-seconds", type=float, default=2.0)
    p.add_argument("--no-drive-hold", action="store_true",
                   help="skip the static_drive_hold rest run (every moving joint held by a position drive)")
    p = sub.add_parser("collect")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--isaac", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)

    if args.command == "run":
        rows = run(args.manifest, args.out, args.inventory_cache,
                   args.variants.split(",") if args.variants else None, not args.no_review)
        if args.public_bundle:
            public_bundle(args.out, args.manifest, args.public_bundle)
        failed = [r for r in rows if r["status"] == "failed"]
        print(json.dumps({"rows": len(rows), "failed": len(failed),
                          "metrics": str(args.out / "metrics.csv")}))
        return 0
    if args.command == "score":
        from .score import score, score_history

        truth, inventory = read_json(args.truth), read_json(args.inventory)
        if args.history:
            result = {"versions": score_history(truth, args.result, inventory)}
        else:
            result = score(truth, read_json(args.result), inventory, args.package)
    elif args.command == "spaces":
        from .urdf_check import check_urdf_spaces

        result = check_urdf_spaces(args.urdf, read_json(args.truth), read_json(args.inventory),
                                   read_json(args.grouping) if args.grouping else None)
    elif args.command == "isaac-jobs":
        from .isaac_job import isaac_jobs

        result = isaac_jobs(args.run_dir, args.out, args.variants.split(",") if args.variants else None,
                            args.models.split(",") if args.models else None,
                            {"visuals": not args.no_visuals, "repeats": args.repeats,
                             "settle_seconds": args.settle_seconds,
                             "static_drive_hold": not args.no_drive_hold})
    elif args.command == "collect":
        from .isaac_job import collect

        result = {"metrics": str(collect(args.run_dir, args.isaac))}
    elif args.command == "review-video":
        from .review_video import record

        width, height = (int(v) for v in args.size.lower().split("x"))
        lines = args.credits.read_text(encoding="utf-8").splitlines() if args.credits else None
        credits = [line.strip() for line in lines if line.strip()] if lines is not None else None
        result = record(args.package, args.out, simplify=args.simplify, credits=credits, title=args.title,
                        parts=read_json(args.parts) if args.parts else None, fps=args.fps, width=width,
                        height=height, detachables=args.detachables)
        result.pop("provenance", None)
    else:
        result = {"bundle": str(public_bundle(args.run_dir, args.manifest, args.out))}
    if getattr(args, "json", None):
        write_json(args.json, result)
    print(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    return 0
