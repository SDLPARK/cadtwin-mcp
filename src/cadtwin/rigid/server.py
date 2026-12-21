from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from .. import jobs
from ..jsonio import read_json, write_json
from . import contract as _contract  # noqa: F401
from . import flexible
from . import questions as _questions  # noqa: F401

INSTRUCTIONS = """
cadtwin-rigid reduces a CAD assembly (STEP) to the fewest rigid bodies a simulation needs, as written
in a rigid-body contract (rigid_contract.v2; read rigid://contract before editing one). The STEP file
is never modified.
Order: step_inventory -> job_status -> rigid_contract (writes the draft) -> rigid_questions (writes
kinematics.json and dynamics.json into interview_dir) -> the user fills both files, or you ask each
question in English and write the value into answer ("unknown" when the user does not know) and the
user's own words into text (optional but recommended) -> rigid_apply -> rigid_build -> job_status ->
show the user review/review.html. Follow up at most once, and only for the follow_up items of
applied.json, text or "no" answers you cannot turn into contract edits for sure, and the bodies and
joints you built from the answers: rigid_questions(follow_up_path=<applied.json>) into a new
interview_dir, then rigid_apply. With no follow_up, no unclear answer and nothing new, build right away.
The interview is always in English, including questions you add.
Never guess limits, home positions, masses, actuation or the up axis: leave them null or pending; the
package fills in what it needs and marks each such value as an assumption (report.json values). You may add
your own questions to the files (asked_by "agent", with a patch) or
edit the contract yourself and record it with rigid_contract. A package is static
(isaac_runtime_tested=false) until a simulator run says otherwise.
When an answer of the user means that part of one CAD solid moves on its own (no body or joint can hold
it), propose a split in the contract (splits: the leaf, how to cut, the user's words as interview evidence)
and ask it: rigid_questions asks every split not yet confirmed and draws its pieces next to the questions.
How to cut (method): "solids" when the leaf already holds the piece as solids of its own (part_step lists
them); "pieces" when the cut follows faces the leaf already has (a shaft in its bore): write the leaf with
part_step, cut the piece from that file with code (the OpenCASCADE kernel of this environment; 2_cad/cadkit.py
of the repository has read_step, cut, common and a Module that saves a STEP), save it as STEP in the same frame
and give its step_path and step_sha256 (what is left becomes "rest"); "planes" (half-spaces cut here) when flat
cuts are enough. No CAD program is used. Never cut without the user's yes: rigid_split cuts only splits answered yes in rigid_apply, into
a new inventory; then select the pieces in bodies and joints and use that inventory.
""".strip()

mcp = FastMCP("cadtwin-rigid", instructions=f"{INSTRUCTIONS}\n{flexible.NOTE}" if flexible.enabled() else INSTRUCTIONS)


def _fail(exc: Exception) -> dict[str, Any]:
    error = {"code": getattr(exc, "code", type(exc).__name__), "message": str(exc)}
    if hasattr(exc, "errors"):
        error["errors"] = exc.errors
    return {"status": "failed", "error": error}


def _absolute(value: str, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"{label} must be an absolute path")
    return path


@mcp.tool()
def step_inventory(step_path: str, output_dir: str) -> dict[str, Any]:
    """Queue a STEP inventory (parts, occurrences, world matrices, metres); returns a job_id at once.

    output_dir must be new or empty. Poll job_status; the result holds inventory_path and a summary.
    """
    try:
        step = _absolute(step_path, "step_path")
        if step.suffix.lower() not in (".step", ".stp") or not step.is_file():
            raise ValueError("step_path must be an existing .step or .stp file")
        return jobs.submit("step_inventory", {"step_path": str(step),
                                              "output_dir": str(_absolute(output_dir, "output_dir"))})
    except (OSError, ValueError) as exc:
        return _fail(exc)


@mcp.tool()
def rigid_contract(inventory_path: str, contract_path: str, actor: str = "agent",
                   note: str = "") -> dict[str, Any]:
    """Draft (when contract_path does not exist), check and version a rigid_contract.v2.

    The draft puts every leaf in one fixed body "base", leaves the up axis pending and uses convex
    decomposition for collisions. Each call records a version when the file changed (actor "agent" or
    "human", note). Returns errors, issues, pending values and the bodies.
    """
    try:
        from .contract import draft_contract, history_summary, plan_summary, record_version, resolve_contract
        from .select import Index

        inventory_file = _absolute(inventory_path, "inventory_path")
        contract = _absolute(contract_path, "contract_path")
        inventory = read_json(inventory_file)
        drafted = not contract.exists()
        if drafted:
            write_json(contract, draft_contract(inventory))
        entry = record_version(contract, actor, note or ("draft" if drafted else ""))
        plan = resolve_contract(read_json(contract), Index(inventory), inventory["source"]["sha256"])
        return {"status": "ok" if not plan.errors else "invalid", "drafted": drafted,
                "contract_path": str(contract), "version": entry["version"],
                "changed_paths": entry["changed_paths"], "errors": plan.errors, "issues": plan.issues,
                "summary": plan_summary(plan),
                "bodies": {b.name: {"leaves": len(b.leaves), "status": b.status, "default": b.default,
                                    "detachable": b.detachable} for b in plan.bodies.values()},
                **({"flexible": {p.name: {"kind": p.kind, "leaves": len(p.leaves), "material": p.material,
                                          "status": p.status} for p in plan.flexible}} if plan.flexible else {}),
                "unmatched_selectors": plan.unmatched[:20], "history": history_summary(contract)}
    except (OSError, ValueError, KeyError) as exc:
        return _fail(exc)


@mcp.tool()
def rigid_questions(inventory_path: str, contract_path: str, interview_dir: str,
                    follow_up_path: str = "", reopen: str = "") -> dict[str, Any]:
    """Write kinematics.json and dynamics.json (rigid_interview.v1) into interview_dir (a new folder).

    One question per unknown or unconfirmed contract field, each with empty answer slots (answer, text =
    the user's own words, optional, answered_by). Kinematics: up axis, bodies, detachables, joints,
    limits, homes, open questions. Dynamics: mass of each body that moves, actuated or passive,
    effort/velocity and acceleration per moving joint, the motion sequence (steps) of the actuated joints,
    default density. Identical bodies (same part definitions and fields) or identical joints share one
    question with targets; its answer applies to each. The contract is recorded first (actor "agent").
    With follow_up_path (the applied.json of round 0) only its follow-up questions still open and the
    questions on bodies and joints added since round 0 are written (round 1, the last).
    reopen (comma-separated question ids or fields, e.g. "effort_velocity"; "=limits" asks every question of that rule
    again although its value is there, one per joint or body, for a value a person changes): questions answered "unknown"
    before are asked again, for new evidence such as a measurement (round 0 only).
    """
    try:
        from .questions import write_interview

        follow_up = str(_absolute(follow_up_path, "follow_up_path")) if follow_up_path else ""
        return {"status": "ok", **write_interview(_absolute(inventory_path, "inventory_path"),
                                                  _absolute(contract_path, "contract_path"),
                                                  _absolute(interview_dir, "interview_dir"), follow_up,
                                                  reopen)}
    except (OSError, ValueError, KeyError) as exc:
        return _fail(exc)


@mcp.tool()
def rigid_apply(inventory_path: str, contract_path: str, interview_dir: str) -> dict[str, Any]:
    """Check the answers in kinematics.json and dynamics.json and apply the valid ones, kinematics first.

    An applied answer sets the value (confirmed, interview evidence: the user's words, else the answer;
    answered_by "measurement" or "document" records that evidence kind instead); "unknown" is kept in the
    contract and not asked again unless reopened; empty answer and text skip a question. An
    answer that does not fit its question is rejected; one about a body or joint answered "no" (not the
    default body), or a joint answered passive and given effort/velocity, is a conflict and not applied.
    A passive answer also sets the joint's unknown effort to 0.
    Records one version (actor "human") and writes applied.json with each outcome, the follow_up list
    (rejected and conflict) and the body and joint names after the apply.
    """
    try:
        from .questions import apply_interview

        return {"status": "ok", **apply_interview(_absolute(inventory_path, "inventory_path"),
                                                  _absolute(contract_path, "contract_path"),
                                                  _absolute(interview_dir, "interview_dir"))}
    except (OSError, ValueError, KeyError) as exc:
        return _fail(exc)


@mcp.tool()
def rigid_build(inventory_path: str, contract_path: str, output_dir: str,
                review: bool = True, interview_dir: str = "", revisions_path: str = "",
                compare_inventory_path: str = "", seats_path: str = "") -> dict[str, Any]:
    """Queue a package build; returns a job_id at once.

    Writes <output_dir>/contract (URDFs, meshes, scene.json, grouping.json, report.json,
    manifest.json; Z-up) and, with review, review/review.html. The job fails when a functional space
    is blocked or the collision budget is exceeded; the package and its report are still written.
    Optional, for the review page: interview_dir (its questions, numbered as asked), revisions_path
    (JSON list of CAD changes {name, change, parts, note, estimate}) and compare_inventory_path.
    Optional seats_path: a JSON list of the items that stand in the device and are not drawn, in millimetres
    in the frame of the package (the STEP frame turned so that its up axis is +Z; the item upright along
    +Z) ({id, item, shape: cylinder | box, size_mm: [diameter, height] | [width, depth, height], at_mm:
    the centre of the bottom face, riders: what stands on the item}). A collision piece that reaches more
    than 0.01 mm into such an item, the joints as drawn or where the travel of a joint first brings the
    drawn shape of a body to the item, is cut back to 0.1 mm from it (a piece that only touches it stays);
    report.json lists per seat what was cut (seats), and the job fails when a piece still reaches in.
    """
    try:
        extra = {key: str(_absolute(value, key)) for key, value in (
            ("interview_dir", interview_dir), ("revisions_path", revisions_path),
            ("compare_inventory_path", compare_inventory_path), ("seats_path", seats_path)) if value}
        return jobs.submit("rigid_build", {
            "inventory_path": str(_absolute(inventory_path, "inventory_path")),
            "contract_path": str(_absolute(contract_path, "contract_path")),
            "output_dir": str(_absolute(output_dir, "output_dir")), "review": review, **extra})
    except (OSError, ValueError) as exc:
        return _fail(exc)


@mcp.tool()
def rigid_split(inventory_path: str, contract_path: str, output_dir: str) -> dict[str, Any]:
    """Queue the cut of every split the user answered yes; returns a job_id at once.

    inventory_path is the source inventory (not a cut one). A split is cut only when the contract log has the
    user's yes to splits[<name>].status (rigid_apply) and the split has not changed since. Writes a new
    inventory in output_dir (new or empty): each cut leaf holds its pieces (one per split, named after it, and
    "rest"), with BREPs and a STEP of the pieces; the STEP file and the source inventory stay as they are.
    The result lists the pieces with the paths that select them.
    """
    try:
        return jobs.submit("rigid_split", {
            "inventory_path": str(_absolute(inventory_path, "inventory_path")),
            "contract_path": str(_absolute(contract_path, "contract_path")),
            "output_dir": str(_absolute(output_dir, "output_dir"))})
    except (OSError, ValueError) as exc:
        return _fail(exc)


@mcp.tool()
def part_step(inventory_path: str, leaf: str, output_path: str) -> dict[str, Any]:
    """Queue writing one leaf (occurrence id or path) as a millimetre STEP file in its own part frame, to cut
    a piece from it with code; returns a job_id at once. The result lists its volume, bounds, solids (1-based,
    for method "solids") and cylindrical faces (radius, axis, extent: where a shaft or bore can be cut)."""
    try:
        output = _absolute(output_path, "output_path")
        return jobs.submit("part_step", {"kind": "part_step", "leaf": leaf, "output_path": str(output),
                                         "inventory_path": str(_absolute(inventory_path, "inventory_path"))})
    except (OSError, ValueError) as exc:
        return _fail(exc)


@mcp.tool()
def job_status(job_id: str) -> dict[str, Any]:
    """Status of a job (queued | running | succeeded | failed): stage, timing, memory, result or error."""
    try:
        return jobs.status(job_id)
    except (OSError, ValueError) as exc:
        return _fail(exc)


@mcp.resource("rigid://contract")
def contract_schema() -> str:
    """The rigid_contract.v2 format, its rules and a small example."""
    text = Path(__file__).with_name("contract_schema.json").read_text(encoding="utf-8")
    if not flexible.enabled():
        return text
    schema = json.loads(text)
    schema["fields"]["flexible[]"] = flexible.FIELDS
    schema["rules"].append(flexible.RULE)
    return json.dumps(schema, ensure_ascii=False, indent=1)


def main() -> None:
    import faulthandler
    import os

    if os.environ.get("CADTWIN_HANG_DUMP_S"):
        faulthandler.dump_traceback_later(float(os.environ["CADTWIN_HANG_DUMP_S"]), file=sys.stderr)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    mcp.run(show_banner=False)


if __name__ == "__main__":
    main()
