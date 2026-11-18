"""The interview (rigid_interview.v1): questions from a contract and their answers."""

from __future__ import annotations

import copy
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

from ..jsonio import canonical, read_json, sha256_file, write_json
from .contract import (
    DEFAULT_DENSITY,
    EVIDENCE_KINDS,
    UP_ROTATIONS,
    motion_step,
    record_version,
    resolve_contract,
)
from .couple import apply_file
from .select import Index, identifier_for
from .split import previews

INTERVIEW_SCHEMA = "rigid_interview.v1"
APPLIED_SCHEMA = "rigid_applied.v2"
PARTS = ("kinematics", "dynamics")
DYNAMICS_RULES = ("mass", "actuated", "effort_velocity", "acceleration", "motions", "density")
DRIVE_RULES = ("actuated", "effort_velocity", "acceleration")
BODY_RULES = ("body", "detachable", "default_body", "mass")
JOINT_RULES = ("joint", "limits", "home", "actuated", "effort_velocity", "acceleration")
REFUSING = ("body", "joint")
STABILITY_RULES = ("broken", "floating", "support")
FLOATING = ["fixed to a part next to it", "held by a part missing from the CAD", "right as drawn"]
SUPPORT = ["fixed, not free", "held by a part missing from the CAD", "held as drawn"]
STATUSES = ("applied", "unknown", "skipped", "rejected", "conflict", "kept")
# review: a value the contract already proposes for a joint that is not confirmed is asked too, with that value as
# `current`, so that the person sees it and can change it (the flow fills it in as the proposed answer)
REVIEW = os.environ.get("CADTWIN_REVIEW") == "1"
CONFIRMING = ("body", "joint", "default_body", "split", "up_axis", "motions")  # an answer to these confirms a row
UNKNOWN = "unknown"
KINDS = ("choice", "number", "numbers", "confirm", "text", "steps")
YES_NO = ["yes", "no"]
ACTUATION = ["actuated", "passive"]
MOVING = ("revolute", "continuous", "prismatic")
SLOTS = {"answer": "", "text": "", "answered_by": "user"}
NOTE = ("For each question write the value in `answer`; `text` is your own words, optional but recommended "
        "(kept as evidence). choice: one of `options`; confirm: \"yes\" or \"no\"; number: one number in "
        "`unit`; numbers: a list in the order of `fields` (effort_velocity: null for a value you do not "
        "know); text: free text (`text` alone is enough); steps: a list of {joint, to, start_s or after, "
        "wait_s, speed}. \"unknown\" leaves the value unknown and it is not asked again. Leave `answer` and `text` "
        "empty to skip. answered_by: user, or measurement / document when the value comes from one (say "
        "which in `text`). Return kinematics.json and dynamics.json together.")
UNBOUNDED_M = 1e99
MEMBER = re.compile(r"^(bodies|joints|splits)\[(.*)\]\.(\w+)$")
SHOWN = 12
GROUPED = {
    "body": "Do the parts of each of these {n} bodies ({names}) move together as one rigid body?",
    "detachable": "Is each of these {n} bodies ({names}) taken out or lifted off in use (a free object)?",
    "mass": "What is the mass of each of these {n} bodies ({names})?",
    "joint": "Is each of these {n} joints ({names}) right: its child ({children}) {move} on '{parent}' "
             "({type}) along/about axis {axis} through its own origin (origins_m in the context)?",
    "limits": "What are the lower and upper limits of each of these {n} joints ({names}), measured from the "
              "CAD pose? {sign}",
    "home": "Where does each of these {n} joints ({names}) rest at the start (0 = as drawn in the CAD)? "
            "{sign}",
    "actuated": "Is each of these {n} joints ({names}) driven by an actuator (motor, cylinder, controller), "
                "or does it move only when something pushes it (hand, gravity, contact)?",
    "effort_velocity": "If each of these {n} joints ({names}) is actuated: what are its maximum force "
                       "(torque) and maximum speed?",
    "acceleration": "If each of these {n} joints ({names}) is actuated: what is its maximum acceleration "
                    "(how fast it reaches full speed)?",
    "floating": "Each of these {n} bodies ({names}) touches no other part in the CAD. How is each held in the "
                "device?",
    "support": "Nothing holds up each of these {n} free objects ({names}) in the CAD ({reason}). What holds each "
               "in the device?",
}


def _bounded(box) -> bool:
    return bool(box) and max(abs(v) for v in box["min"] + box["max"]) < UNBOUNDED_M


def _parts(index: Index, leaves) -> dict:
    boxes = [index.occurrences[leaf]["bbox_world_m"] for leaf in leaves]
    size = None
    if boxes and all(_bounded(b) for b in boxes):
        size = (np.max([b["max"] for b in boxes], 0) - np.min([b["min"] for b in boxes], 0)).round(6).tolist()
    names = sorted({index.occurrences[leaf]["name"] or "?" for leaf in leaves})[:12]
    return {"leaves": len(leaves), "leaf_names": names, "bbox_size_m": size}


def _joint_name(row: dict) -> str:
    return row.get("name") or f"{row.get('parent')}_{row.get('child')}"


def _sign(row: dict) -> str:
    axis = row.get("axis")
    if isinstance(axis, list) and all(isinstance(v, (int, float)) for v in axis):
        axis = "[" + ", ".join(f"{v:g}" for v in axis) + "]"
    if row.get("type") == "prismatic":
        return f"Positive slides along axis {axis}."
    return f"Positive turns right-handed about axis {axis} (thumb along the axis)."


def _mass_bodies(plan) -> list[str]:
    parent = {j.child: j for j in plan.joints}
    found = []
    for name in plan.bodies:
        node, moving, seen = name, False, {name}
        while node in parent and parent[node].parent not in seen:
            moving |= parent[node].type in MOVING
            node = parent[node].parent
            seen.add(node)
        if moving or plan.bodies[node].detachable:
            found.append(name)
    return found


def _targets(question: dict) -> list:
    return question.get("targets") or [question.get("target")]


def _table(question: dict) -> str | None:
    rule = question.get("rule")
    return "bodies" if rule in BODY_RULES or rule in STABILITY_RULES else "joints" if rule in JOINT_RULES else \
        "splits" if rule == "split" else None


def _quoted(names: list) -> str:
    shown = ", ".join(f"'{n}'" for n in names[:3])
    return shown + (f" and {len(names) - 3} more" if len(names) > 3 else "")


def _listing(names: list) -> str:
    return ", ".join(map(str, names[:2])) + (", ..." if len(names) > 2 else "")


def _keys(doc: dict, plan, index: Index) -> dict:
    keys = {"bodies": {}, "joints": {}, "splits": {}}
    rows, joints = doc.get("bodies") or [], doc.get("joints") or []
    once = Counter(row.get("name") for row in rows)
    for row in rows:
        body = plan.bodies.get(row.get("name"))
        if once[row.get("name")] == 1 and body and body.leaves and not body.default:
            parts = sorted(index.occurrences[leaf]["part_id"] or leaf for leaf in body.leaves)
            keys["bodies"][body.name] = canonical([parts, row.get("status", "inferred"),
                                                   bool(row.get("detachable")), row.get("density_kg_m3"),
                                                   row.get("mass_kg")])
    resolved, once = {j.name: j for j in plan.joints}, Counter(_joint_name(row) for row in joints)
    for row in joints:
        joint, child = resolved.get(_joint_name(row)), keys["bodies"].get(row.get("child"))
        if once[_joint_name(row)] == 1 and joint and child:
            axis = None if joint.axis is None else (np.round(joint.axis, 6) + 0.0).tolist()
            limits = row.get("limits") or {}
            keys["joints"][joint.name] = canonical([
                joint.type, joint.parent, axis, child, [limits.get(k) for k in ("lower", "upper", "effort",
                                                                                "velocity", "acceleration")],
                row.get("home"), row.get("actuated"), row.get("status", "inferred"), row.get("mimic"),
                row.get("orbit")])
    return keys


def _cover(earlier: dict | None) -> dict:
    cover = {}
    for follow in (earlier or {}).get("follow_up") or []:
        qid = follow["question_id"]
        cover[qid], match = qid, MEMBER.match(str(qid))
        if match and not follow.get("question"):
            cover.update({(match[1], name, match[3]): qid for name in follow.get("targets") or [match[2]]})
    return cover


def _followed(question: dict, cover: dict) -> str | None:
    match = MEMBER.match(question["id"])
    return cover.get(question["id"]) or (cover.get((match[1], _targets(question)[0], match[3])) if match
                                         else None)


def _group(bucket: list, doc: dict, plan, index: Index) -> dict:
    first, n, names = bucket[0], len(bucket), [q["target"] for q in bucket]
    table, field = MEMBER.match(first["id"]).group(1, 3)
    context, listing = {"count": n, "names": names[:SHOWN]}, _listing(names)
    if table == "bodies":
        occurrences = [index.occurrences[leaf] for leaf in plan.bodies[names[0]].leaves]
        parts = sorted({o.get("product_name") or o["name"] or "?" for o in occurrences})
        listing += f"; part{'s' * (len(parts) > 1)} " + ", ".join(f"'{p}'" for p in parts[:3]) \
            + (", ..." if len(parts) > 3 else "")
        context.update(part_names=parts[:SHOWN], **{k: first["context"].get(k) for k in ("leaves", "bbox_size_m")},
                       **({"reason": first["context"]["reason"]} if "reason" in first["context"] else {}))
        fill = context
    else:
        rows = [_find(doc.get("joints"), name) for name in names]
        row, children = rows[0], [r.get("child") for r in rows]
        context.update({k: row.get(k) for k in ("type", "parent", "axis")}, children=children[:SHOWN],
                       origins_m=[r.get("origin_m") for r in rows][:SHOWN])
        fill = {**context, "children": _listing(children), "sign": _sign(row),
                "move": "slides" if row.get("type") == "prismatic" else "turns"}
    changed = {"id": f"{table}[{names[0]}+{n - 1}].{field}", "path": [q["path"] for q in bucket],
               "question": GROUPED[first["rule"]].format(**{**fill, "n": n, "names": listing}),
               "context": context, "why": f"{first['why']} One answer applies to each of the {n}.",
               "target": names}
    return {"targets" if k == "target" else k: v for k, v in {**first, **changed}.items()}


def _grouped(questions: list, doc: dict, plan, index: Index, earlier: dict | None) -> list:
    keys, cover, buckets, kept = _keys(doc, plan, index), _cover(earlier), {}, []
    names = (earlier or {}).get("names") or {}
    for q in questions:
        table, match = _table(q), MEMBER.match(q["id"])
        key = keys[table].get(q["target"]) if table and match and q["rule"] in GROUPED and not q.get("set") else None
        if key is not None and q["rule"] in STABILITY_RULES:
            key = (key, q["context"].get("reason"))
        if key is not None and earlier is not None:
            key = (key, q["target"] in names.get(table, []), cover.get((table, q["target"], match[3])))
        kept.append(buckets.setdefault(id(q) if key is None else (q["rule"], key), []))
        kept[-1].append(q)
    return [q if len(b) == 1 else _group(b, doc, plan, index) for q, b in zip(questions, kept, strict=True)
            if b[0] is q]


FIELD_RULE = {"mass_kg": "mass", "density_kg_m3": "density"}


def _reopened(row: dict, again) -> bool:
    """An answer "unknown" whose question or rule is asked again; with "=<rule>" every answer of that rule is, because
    a person changes a value that is already there."""
    qid = str(row.get("question_id"))
    match = MEMBER.match(qid)
    field = match[3] if match else qid.rsplit(".", 1)[-1]
    rule = FIELD_RULE.get(field, field)
    return f"={rule}" in again or (row.get("answer") == UNKNOWN and bool({qid, field, rule} & set(again)))


def generate(doc: dict, inventory: dict, earlier: dict | None = None, found: dict | None = None,
             reopen=()) -> list[dict]:
    index = Index(inventory)
    plan = resolve_contract(doc, index)
    force = {r[1:] for r in reopen or () if str(r).startswith("=")}  # rules a person changes although their value is there
    interview = [row for row in doc.get("interview") or [] if not _reopened(row, set(reopen or ()))]
    answered = {row.get("question_id") for row in interview} | {
        f"{m[1]}[{name}].{m[3]}" for row in interview if (m := MEMBER.match(str(row.get("question_id"))))
        for name in row.get("targets") or []}
    questions = []

    def ask(qid, rule, path, kind, text, why, current=None, status=None, context=None, target=None, **extra):
        if qid not in answered:
            questions.append({"id": qid, "rule": rule,
                              "part": "dynamics" if rule in DYNAMICS_RULES else "kinematics", "path": path,
                              "kind": kind, "question": text, **extra, **({"set": True} if rule in force else {}),
                              "current": {"value": current, "status": status}, "context": context or {},
                              "why": why, "target": target, "asked_by": "mcp"})

    def leaves(name: str) -> dict:
        return _parts(index, plan.bodies[name].leaves) if name in plan.bodies else {}

    up = doc.get("up_axis") if isinstance(doc.get("up_axis"), dict) else None
    up_status = None if up is None else up.get("status", "inferred")
    if up_status != "confirmed":
        ask("up_axis", "up_axis", "/up_axis", "choice",
            "Which axis of the CAD model points up (against gravity)?",
            "The package is turned so that this axis becomes +Z, the simulator's up; without an answer +Z "
            "is assumed.", (up or {}).get("axis"), up_status or "missing",
            {"model": _parts(index, index.leaves)}, options=list(UP_ROTATIONS))
    default = doc.get("default_body")
    rows = doc.get("bodies") or []
    found = found or {}
    for name, bad in (found.get("broken") or {}).items():
        if name in plan.bodies:
            names = sorted({index.occurrences[leaf].get("product_name") or index.occurrences[leaf]["name"] or "?"
                            for leaf in bad})
            many = len(bad) > 1
            ask(f"bodies[{name}].broken", "broken", "/excluded/-", "confirm",
                f"{_quoted(names)} in '{name}' {'are' if many else 'is'} only open surfaces in the CAD (no volume). "
                f"Leave {'them' if many else 'it'} out of the model?",
                "A part without a closed solid has no mass and no reliable collision shape. Yes leaves it out; no "
                "keeps it as a shape without mass.", None, None, {"parts": names[:SHOWN], "leaves": len(bad)},
                name, options=YES_NO, exclude=sorted(bad))
    for name in found.get("floating") or []:
        if name in plan.bodies:
            ask(f"bodies[{name}].floating", "floating", "/interview/-", "choice",
                f"'{name}' touches no other part in the CAD. How is it held in the device?",
                "A body that touches nothing floats in the CAD; the answer tells the agent whether to attach it or "
                "to add what holds it.", None, None, leaves(name), name, options=FLOATING)
    for name, reason in (found.get("unsupported") or {}).items():
        if name in plan.bodies:
            i = next((k for k, row in enumerate(rows) if row.get("name") == name), None)
            ask(f"bodies[{name}].support", "support", "/bodies/-" if i is None else f"/bodies/{i}/detachable",
                "choice", f"Nothing holds up the free object '{name}' in the CAD ({reason}). What holds it in the "
                "device?",
                "As drawn it would fall in the simulation. 'Fixed, not free' makes it part of the device; a part "
                "missing from the CAD needs a CAD revision.", True, plan.bodies[name].status,
                {**leaves(name), "reason": reason}, name, options=SUPPORT)
    for i, row in enumerate(rows):
        name, status = row.get("name"), row.get("status", "inferred")
        if name == default or status == "confirmed":
            continue
        ask(f"bodies[{name}].status", "body", f"/bodies/{i}/status", "confirm",
            f"Do these parts move together as one rigid body '{name}'?",
            "Yes confirms the body; no marks it pending, and the agent must regroup its parts.",
            status, status, leaves(name), name, options=YES_NO)
        if row.get("detachable"):
            ask(f"bodies[{name}].detachable", "detachable", f"/bodies/{i}/detachable", "confirm",
                f"Is '{name}' taken out or lifted off in use (a free object)?",
                "A detachable body is a free object in the simulation; otherwise it stays attached.",
                True, status, leaves(name), name, options=YES_NO)
    default_row = next((row for row in rows if row.get("name") == default), None)
    default_status = (default_row or {}).get("status", "inferred")
    if default and any(not b.default for b in plan.bodies.values()) and default_status != "confirmed":
        ask("default_body", "default_body",
            f"/bodies/{rows.index(default_row)}/status" if default_row else "/bodies/-", "confirm",
            f"Do all remaining parts stay fixed together as '{default}' (none of them moves on its own)?",
            "Yes confirms the fixed default body; no marks it pending, and the agent must split out what "
            "moves.",
            default_status, default_status, leaves(default), default, options=YES_NO)
    joints = doc.get("joints") or []
    for i, row in enumerate(joints):
        name, kind, status = _joint_name(row), row.get("type"), row.get("status", "inferred")
        context = {key: row.get(key) for key in ("type", "parent", "child", "axis", "origin_m")}
        unit = "m" if kind == "prismatic" else "rad"
        lead = row["mimic"] if isinstance(row.get("mimic"), dict) else None  # a follower: its leader's answers decide
        if status != "confirmed":
            move, ring = "slides" if kind == "prismatic" else "turns", row.get("orbit") or {}
            how = (f"goes round a circle of radius {(ring.get('radius_m') or 0) * 1000:g} mm on '{row.get('parent')}', "
                   f"{ring.get('frequency_hz') or 0:g} times a second, without turning (orbit; the normal of the "
                   f"circle is axis {row.get('axis')})") if kind == "orbit" else \
                (f"{move} on '{row.get('parent')}' ({kind}) along/about axis {row.get('axis')} through "
                 f"{row.get('origin_m')} m")
            ask(f"joints[{name}].status", "joint", f"/joints/{i}/status", "confirm",
                f"Is joint '{name}' right: '{row.get('child')}' {how}?"
                + (f" It always moves together with '{lead.get('joint')}' (x {lead.get('multiplier', 1):g})." if lead else ""),
                "Yes confirms the joint; no marks it pending, and the agent must correct it.",
                status, status, context, name, options=YES_NO)
        if lead:
            continue
        limits = row.get("limits") or {}
        again = REVIEW and status != "confirmed"
        missing = None in (limits.get("lower"), limits.get("upper"))
        if kind in ("revolute", "prismatic") and (missing or again or "limits" in force):
            ask(f"joints[{name}].limits", "limits", f"/joints/{i}/limits", "numbers",
                f"What are the lower and upper limits of joint '{name}', measured from the CAD pose? "
                + _sign(row),
                "Until both are known the joint is written as a fixed (locked) joint; with them it moves in "
                "that range.", [limits.get("lower"), limits.get("upper")], "pending" if missing else status, context, name,
                fields=["lower", "upper"], unit=unit)
        if kind in MOVING and (row.get("home") is None or again or "home" in force):
            ask(f"joints[{name}].home", "home", f"/joints/{i}/home", "number",
                f"Where does joint '{name}' rest at the start (0 = as drawn in the CAD)? " + _sign(row),
                "The simulation starts the joint there; unknown means the CAD pose.", row.get("home"),
                "pending" if row.get("home") is None else status, context, name, unit=unit)
    cut = {split.name: split for split in plan.splits}
    for i, row in enumerate(doc.get("splits") or []):
        name, status, split = row.get("name"), row.get("status", "inferred"), cut.get(row.get("name"))
        if status == "confirmed" or split is None or split.cut:
            continue
        part = index.occurrences[split.leaf]
        ask(f"splits[{name}].status", "split", f"/splits/{i}/status", "confirm",
            f"The CAD has '{part.get('product_name') or part['name']}' as one solid. May it be cut so that "
            f"'{name}' becomes a piece of its own, as drawn in the preview?",
            "Nothing inside one solid can move on its own. Yes cuts it into the pieces drawn, in a new "
            "inventory (the CAD file is not changed); no leaves it whole.", status, status,
            {"leaf": identifier_for(index, split.leaf), **_parts(index, [split.leaf]),
             "purpose": row.get("purpose"), "method": row.get("method", "planes"),
             **{k: row[k] for k in ("region", "solids", "cad_tool") if row.get(k) is not None}},
            name, options=YES_NO)
    if not any(row.get("type") in (*MOVING, "orbit") for row in joints):
        ask("joints", "open", "/joints", "text",
            "Does any part of this model move, open, slide or come out? Which parts, and how?",
            "Moving parts become bodies and joints; the answer is recorded for the agent to turn into "
            "contract edits.", context={"model": _parts(index, index.leaves)})
    if not doc.get("functional_spaces"):
        ask("functional_spaces", "open", "/functional_spaces", "text",
            "Must any hole, slot, pocket or receptacle stay empty, or any surface keep holding something? "
            "Where?",
            "Each becomes a functional space checked against the collision shapes, so a shape that fills an "
            "opening is caught.")

    for name in _mass_bodies(plan):
        i = next((k for k, row in enumerate(rows) if row.get("name") == name), None)
        mass, state = plan.bodies[name].mass_kg, "inferred" if i is None else rows[i].get("status", "inferred")
        if not mass or (REVIEW and state != "confirmed") or "mass" in force:  # in a review a mass the documents gave is shown too
            ask(f"bodies[{name}].mass_kg", "mass", "/bodies/-" if i is None else f"/bodies/{i}/mass_kg",
                "number", f"What is the total mass of body '{name}'?",
                "Otherwise its mass and inertia are CAD volume x density, an assumption; with the mass the "
                "inertia is scaled to it.", mass or None, state if mass else "pending", leaves(name), name, unit="kg")
    for i, row in enumerate(joints):
        name, kind = _joint_name(row), row.get("type")
        if kind not in MOVING or isinstance(row.get("mimic"), dict):
            continue
        context = {key: row.get(key) for key in ("type", "parent", "child", "axis", "origin_m")}
        if row.get("actuated") is None or (REVIEW and row.get("status", "inferred") != "confirmed"):
            ask(f"joints[{name}].actuated", "actuated", f"/joints/{i}/actuated", "choice",
                f"Is joint '{name}' driven by an actuator (motor, cylinder, controller), or does it move "
                "only when something pushes it (hand, gravity, contact)?",
                "A passive joint is written without actuator force (effort 0); an actuated one gets its "
                "force and speed limits.", None if row.get("actuated") is None else ACTUATION[0 if row["actuated"] else 1],
                "pending" if row.get("actuated") is None else row.get("status", "inferred"), context, name, options=ACTUATION)
        limits = row.get("limits") or {}
        state, open_ = row.get("status", "inferred"), REVIEW and row.get("status", "inferred") != "confirmed"
        drive = None in (limits.get("effort"), limits.get("velocity"))
        if row.get("actuated") is not False and (drive or open_ or "effort_velocity" in force):  # in a review a value the documents gave is shown too
            ask(f"joints[{name}].effort_velocity", "effort_velocity", f"/joints/{i}/limits", "numbers",
                f"If joint '{name}' is actuated: what are its maximum force (torque) and maximum speed?",
                "They become the URDF effort and velocity limits; unknown means effort 0 and velocity 1000 "
                "(no limit), not hardware data.", [limits.get("effort"), limits.get("velocity")], "pending" if drive else state,
                context, name, fields=["effort", "velocity"],
                unit="N, m/s" if kind == "prismatic" else "N*m, rad/s")
        if row.get("actuated") is not False and (limits.get("acceleration") is None or open_ or "acceleration" in force):
            ask(f"joints[{name}].acceleration", "acceleration", f"/joints/{i}/limits", "number",
                f"If joint '{name}' is actuated: what is its maximum acceleration (how fast it reaches full "
                "speed)?",
                "It sets how the drive speeds up and slows down when the motion sequence is played; unknown "
                "means no limit (full speed at once), not hardware data. A measured lower bound is an answer "
                "too: say so in text.", limits.get("acceleration"), "pending" if limits.get("acceleration") is None else state, context, name,
                unit="m/s^2" if kind == "prismatic" else "rad/s^2")
    driven = [_joint_name(row) for row in joints if row.get("type") in MOVING and row.get("actuated") is not False
              and not isinstance(row.get("mimic"), dict)]
    cycle = doc.get("motions") if isinstance(doc.get("motions"), dict) else None
    if driven and (cycle is None or (REVIEW and cycle.get("status") != "confirmed") or "motions" in force):
        ask("motions", "motions", "/motions", "steps",
            "In what order do the actuated joints move when the device runs (one cycle, or a run you "
            "watched)? List the steps: joint, target position (to, in the joint's unit from the CAD pose), "
            "when each starts (start_s from the start, or after an earlier step's index plus wait_s) and, if "
            "known, the speed of that move, the operation of the workflow it belongs to, and a wave when the "
            "joint swings about that position.",
            "The steps become the motion sequence of the package; a simulator plays each at its speed (else "
            "the velocity limit) and the acceleration limit. Unknown leaves no sequence.",
            None if cycle is None else cycle.get("steps"), "missing" if cycle is None else cycle.get("status", "inferred"),
            {"joints": driven[:SHOWN], "count": len(driven)},
            fields=["joint", "to", "start_s", "after", "wait_s", "speed", "operation", "wave"])
    unweighted = [b.name for b in plan.bodies.values() if b.density is None and not b.mass_kg]
    if (doc.get("defaults") or {}).get("density_kg_m3") is None and unweighted:
        ask("defaults.density_kg_m3", "density", "/defaults/density_kg_m3", "number",
            "What is the density of the material of bodies without their own density or mass?",
            f"Masses and inertias are volume x density; without an answer {DEFAULT_DENSITY:g} kg/m^3 "
            "(aluminium) is assumed.", None, "pending", {"bodies": unweighted[:12]}, unit="kg/m^3")
    return [q for q in _grouped(questions, doc, plan, index, earlier) if q["id"] not in answered]


def stability_findings(inventory_path: Path, inventory: dict, doc: dict, cache=None) -> dict:
    from .build import geometry_cache
    from .stability import findings

    own = cache is None
    cache = cache or geometry_cache(Path(inventory_path), doc.get("visual"))
    try:
        return findings(inventory, resolve_contract(doc, Index(inventory)), cache)
    finally:
        if own:
            cache.close()


def _names(doc: dict) -> dict:
    bodies = [row.get("name") for row in doc.get("bodies") or []]
    default = doc.get("default_body")
    return {"bodies": bodies + ([default] if default and default not in bodies else []),
            "joints": [_joint_name(row) for row in doc.get("joints") or []],
            **({"splits": [row.get("name") for row in doc["splits"]]} if doc.get("splits") else {})}


def _new(question: dict, names: dict) -> bool:
    table = _table(question)
    return (table in names or table == "splits") and all(target not in names.get(table, [])
                                                         for target in _targets(question))


def _definition(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in (*SLOTS, "follow_up_of", "reason", "detail")}


def _reopen_list(reopen) -> list[str]:
    items = reopen.split(",") if isinstance(reopen, str) else list(reopen or [])
    return sorted({str(item).strip() for item in items if str(item).strip()})


def write_interview(inventory_path: Path, contract_path: Path, interview_dir: Path,
                    follow_up_path: str | Path = "", reopen="") -> dict:
    inventory, contract_path, folder = read_json(inventory_path), Path(contract_path), Path(interview_dir)
    if any((folder / f"{part}.json").exists() for part in PARTS):
        raise ValueError("interview_dir already holds an interview; use a new interview_dir for each round")
    again = _reopen_list(reopen)
    if again and follow_up_path:
        raise ValueError("reopen asks again in a round 0; it cannot be combined with follow_up_path")
    follow = None
    if follow_up_path:
        previous = read_json(follow_up_path)
        if previous.get("schema") != APPLIED_SCHEMA:
            raise ValueError(f"follow_up_path must be an applied.json ({APPLIED_SCHEMA})")
        if previous.get("round") != 0:
            raise ValueError("at most one follow-up round; values still open stay pending")
        follow = {f["question_id"]: f for f in previous.get("follow_up") or []}
    record_version(contract_path, "agent", "rigid_questions")
    apply_file(contract_path)  # what the CAD record next to the contract decides: followers, orbits, drives
    doc = read_json(contract_path)
    found = stability_findings(Path(inventory_path), inventory, doc)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "stability.json", {"contract_sha256": sha256_file(contract_path), "findings": found})
    questions = generate(doc, inventory, None if follow is None else previous, found, again)
    if follow is not None:
        names, cover = previous.get("names") or {}, _cover(previous)
        applied = {r["question_id"] for r in previous.get("answers") or [] if r["status"] == "applied"}

        def origin(q):
            rows = doc.get(_table(q))
            cited = (e.get("ref") for t in _targets(q) for e in (_find(rows, t) or {}).get("evidence") or [])
            return next((ref for ref in cited if ref in applied), None)

        kept = []
        for q in questions:
            if of := _followed(q, cover):
                kept.append({**q, "follow_up_of": of, "reason": follow[of]["reason"],
                             "detail": follow[of].get("detail")})
            elif _new(q, names):
                kept.append({**q, "follow_up_of": origin(q), "reason": "new", "detail": "new since round 0"})
        questions = kept
        questions += [{**f["question"], "follow_up_of": f["question_id"], "reason": f["reason"],
                       "detail": f.get("detail")} for f in follow.values() if f.get("question")]
    asked = [q["target"] for q in questions if q.get("rule") == "split"]
    if asked:
        folder.mkdir(parents=True, exist_ok=True)
        drawn = previews(Path(inventory_path), doc, resolve_contract(doc, Index(inventory)), folder, asked)
        for q in questions:
            if q.get("rule") == "split":
                q["context"] = {**q["context"], **drawn[q["target"]]}
    head = {"round": 0 if follow is None else 1, "contract_path": str(contract_path),
            "contract_sha256": sha256_file(contract_path),
            **({"follow_up_path": str(Path(follow_up_path).resolve())} if follow is not None else {}),
            **({"reopen": again} if again else {}), "note": NOTE}
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for part in PARTS:
        listed = [{**q, **SLOTS} for q in questions if q.get("part", "kinematics") == part]
        files[part] = str(write_json(folder / f"{part}.json", {"schema": INTERVIEW_SCHEMA, "part": part,
                                                               **head, "questions": listed}))
    errors = resolve_contract(doc, Index(inventory), inventory["source"]["sha256"]).errors
    return {"interview_dir": str(folder), "round": head["round"], "files": files,
            **{part: sum(1 for q in questions if q.get("part", "kinematics") == part) for part in PARTS},
            "by_rule": dict(Counter(q.get("rule", "agent") for q in questions)), "contract_errors": errors}


def _unseen(row: dict) -> str | None:
    """Why an answer is no person's word: the proposal left without a look, or filled in with no person there."""
    if row.get("answered_by") == "unattended":
        return "filled in without the person"
    return "the proposal, left as it was without a look" if row.get("answered_by") == "proposal" and not row.get("seen") else None


def _blank(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _said(row: dict) -> str:
    return row["text"].strip() if isinstance(row.get("text"), str) else ""


def _number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("answer must be a finite number")
    return float(value)


def _checked(question: dict, row: dict, doc: dict):
    answer, kind, rule = row.get("answer"), question.get("kind"), question.get("rule")
    if row.get("unit") is not None and row["unit"] != question.get("unit"):
        raise ValueError(f"unit must be {question.get('unit')!r}")
    if kind in ("choice", "confirm"):
        options = YES_NO if kind == "confirm" else question.get("options") or []
        if answer not in options:
            raise ValueError(f"answer must be one of {options}")
        return answer
    if kind == "number":
        value = _number(answer)
        if rule in ("density", "mass", "acceleration") and value <= 0:
            raise ValueError(f"{rule} must be positive")
        for target in _targets(question) if rule == "home" else []:
            limits = (_find(doc.get("joints"), target) or {}).get("limits") or {}
            low, high = limits.get("lower"), limits.get("upper")
            if None not in (low, high) and not low <= value <= high:
                raise ValueError(f"home must lie within the limits [{low}, {high}]")
        return value
    if kind == "numbers":
        fields = question.get("fields") or []
        if not isinstance(answer, list) or len(answer) != len(fields):
            raise ValueError(f"answer must be a list of {len(fields)} numbers: {fields}")
        partial = rule == "effort_velocity"
        values = [None if partial and v is None else _number(v) for v in answer]
        if all(v is None for v in values):
            raise ValueError("give at least one number, or answer \"unknown\"")
        if rule == "limits" and not values[0] < values[1]:
            raise ValueError("lower must be less than upper")
        if rule == "effort_velocity" and min(v for v in values if v is not None) <= 0:
            raise ValueError("effort and velocity must be positive")
        return values
    if kind == "text":
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("answer must be non-empty text")
        return answer
    if kind == "steps":
        if not isinstance(answer, list) or not answer:
            raise ValueError("answer must be a non-empty list of steps {joint, to, start_s or after, wait_s}")
        followers = {_joint_name(row): row["mimic"].get("joint") for row in doc.get("joints") or []
                     if isinstance(row.get("mimic"), dict)}
        moving = {_joint_name(row): row.get("limits") or {} for row in doc.get("joints") or []
                  if row.get("type") in MOVING and _joint_name(row) not in followers}
        orbits = [_joint_name(row) for row in doc.get("joints") or [] if row.get("type") == "orbit"]
        return [motion_step(step, k, moving, followers, orbits) for k, step in enumerate(answer)]
    raise ValueError(f"question kind must be one of {KINDS}")


def _find(rows, name: str) -> dict | None:
    return next((row for row in rows or [] if _joint_name(row) == name), None)


def _tokens(pointer: str) -> list[str]:
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError(f"path must be a JSON pointer below the root: {pointer!r}")
    return [t.replace("~1", "/").replace("~0", "~") for t in pointer[1:].split("/")]


def _patch(doc: dict, ops, answer) -> None:
    if not isinstance(ops, list) or not ops:
        raise ValueError("an agent question needs a patch: a list of {op, path, value}")
    for op in ops:
        *parents, key = _tokens(op.get("path"))
        target = doc
        for token in parents:
            target = target[int(token)] if isinstance(target, list) else target[token]
        value, kind = copy.deepcopy(op.get("value", answer)), op.get("op")
        if isinstance(target, list):
            index = len(target) if key == "-" else int(key)
            if kind in ("add", "set") and 0 <= index == len(target):
                target.append(value)
            elif kind == "add" and 0 <= index < len(target):
                target.insert(index, value)
            elif kind == "set" and 0 <= index < len(target):
                target[index] = value
            elif kind == "remove" and 0 <= index < len(target):
                del target[index]
            else:
                raise ValueError(f"cannot apply {op}")
        elif isinstance(target, dict) and kind in ("set", "add"):
            target[key] = value
        elif isinstance(target, dict) and kind == "remove" and key in target:
            del target[key]
        else:
            raise ValueError(f"cannot apply {op}")


def _apply(doc: dict, question: dict, value, evidence: dict) -> None:
    rule = question.get("rule")
    if question.get("asked_by") == "agent" or rule == "open":
        many = question.get("patches") if question.get("asked_by") == "agent" else None
        if isinstance(many, dict):  # one patch per answer; an empty one: this answer leaves the contract as it is
            if str(value) not in many:
                raise ValueError(f"`patches` has no entry for the answer {value!r} (it names {sorted(many)})")
            if many[str(value)]:
                _patch(doc, many[str(value)], value)
        elif question.get("asked_by") == "agent" and (question["kind"] != "confirm" or value == "yes") and question.get("patch") != []:
            _patch(doc, question.get("patch"), value)
        doc.setdefault("interview", []).append({"question_id": question["id"],
                                                "question": question.get("question"), "answer": value,
                                                "text": evidence["text"]})
        return
    if rule == "up_axis":
        up = doc.get("up_axis") if isinstance(doc.get("up_axis"), dict) else {}
        doc["up_axis"] = {**up, "axis": value, "status": "confirmed",
                          "evidence": [*(up.get("evidence") or []), evidence]}
        return
    if rule == "density":
        defaults = doc.setdefault("defaults", {})
        defaults.update(density_kg_m3=value, evidence=[*(defaults.get("evidence") or []), evidence])
        return
    if rule == "motions":
        doc["motions"] = {"steps": value, "status": "inferred" if evidence.get("kind") == "design" else "confirmed", "evidence": [evidence]}
        return
    if rule in STABILITY_RULES:
        if rule == "broken" and value == "yes":
            doc.setdefault("excluded", []).append({"select": list(question["exclude"]), "evidence": [evidence]})
        for target in _targets(question) if rule == "support" and value == SUPPORT[0] else []:
            row = _find(doc.get("bodies"), target)
            if row is None:
                raise ValueError(f"{target!r} is no longer in the contract")
            row["detachable"] = False
            row["evidence"] = [*(row.get("evidence") or []), evidence]
        doc.setdefault("interview", []).append({"question_id": question["id"], "question": question.get("question"),
                                                "answer": value, "text": evidence["text"],
                                                **({"targets": question["targets"]} if "targets" in question else {})})
        return
    rows = doc.setdefault(_table(question), [])
    for target in _targets(question):
        row = _find(rows, target)
        if row is None and rule in BODY_RULES and target == doc.get("default_body"):
            row = {"name": target, "select": []}
            rows.append(row)
        if row is None:
            raise ValueError(f"{target!r} is no longer in the contract")
        if rule in ("body", "joint", "default_body", "split"):
            row["status"] = "confirmed" if value == "yes" else "pending"
        elif rule == "detachable":
            row["detachable"] = value == "yes"
        elif rule == "limits":
            row["limits"] = {**(row.get("limits") or {}), "lower": value[0], "upper": value[1]}
        elif rule == "home":
            row["home"] = value
        elif rule == "mass":
            row["mass_kg"] = value
        elif rule == "actuated":
            row["actuated"] = value == "actuated"
            if value == "passive" and (row.get("limits") or {}).get("effort") is None:
                row["limits"] = {**(row.get("limits") or {}), "effort": 0.0}
        elif rule == "effort_velocity":
            known = {k: v for k, v in zip(("effort", "velocity"), value, strict=True) if v is not None}
            row["limits"] = {**(row.get("limits") or {}), **known}
        elif rule == "acceleration":
            row["limits"] = {**(row.get("limits") or {}), "acceleration": value}
        row["evidence"] = [*(row.get("evidence") or []), evidence]
        if rule in JOINT_RULES[1:]:
            _lead(rows, row, rule)


def _lead(rows: list, leader: dict, rule: str) -> None:
    """An answer about a joint also decides the same value of the joints that follow it (mimic)."""
    limits = leader.get("limits") or {}
    for row in rows:
        m = row.get("mimic") if isinstance(row.get("mimic"), dict) else None
        if not m or m.get("joint") != _joint_name(leader):
            continue
        k, o, own = m.get("multiplier", 1.0), m.get("offset", 0.0), dict(row.get("limits") or {})
        if rule == "limits":
            own["lower"], own["upper"] = sorted((k * limits["lower"] + o, k * limits["upper"] + o))
        elif rule == "home":
            row["home"] = k * leader["home"] + o
        elif rule == "actuated":
            row["actuated"] = leader.get("actuated")
        for key, scale in (("effort", 1.0), ("velocity", abs(k)), ("acceleration", abs(k))):
            if rule in ("effort_velocity", "acceleration", "actuated") and limits.get(key) is not None:
                own[key] = limits[key] * scale
        row["limits"] = own


def _changes(old, new, pointer: str = "") -> list[dict]:
    if isinstance(old, dict) and isinstance(new, dict):
        return [c for key in sorted(set(old) | set(new), key=str) for c in _changes(
            old.get(key), new.get(key), f"{pointer}/{str(key).replace('~', '~0').replace('/', '~1')}")]
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [c for i, (a, b) in enumerate(zip(old, new, strict=True))
                for c in _changes(a, b, f"{pointer}/{i}")]
    return [] if old == new else [{"path": pointer, "before": old, "after": new}]


def _resolve(part: str, row: dict, known: dict, round_: int, earlier: dict) -> dict:
    qid = row.get("id")
    follow = {f["question_id"]: f for f in earlier.get("follow_up") or []}
    if row.get("asked_by") != "agent":
        question = known.get(qid)
        if question is None or question["part"] != part:
            raise ValueError(f"no open question {qid!r} in {part}.json")
        if round_ == 1 and not _followed(question, _cover(earlier)) \
                and not _new(question, earlier.get("names") or {}):
            raise ValueError("not a follow-up question of the previous round")
        return question
    if not qid or qid in known:
        raise ValueError("an agent question needs its own id")
    if row.get("part", part) != part:
        raise ValueError(f"an agent question of part {row['part']!r} belongs in {row['part']}.json")
    if round_ == 1:
        of = row.get("follow_up_of")
        before = next((r for r in earlier.get("answers") or [] if r["question_id"] == of), {})
        said = (before.get("kind"), before.get("answer")) == ("confirm", "no") or before.get("kind") == "text"
        unclear = row.get("reason") == "unclear" and before.get("status") == "applied" and said
        again = row.get("reason") in ("rejected", "conflict") and (follow.get(of) or {}).get("question")
        if not (unclear or again):
            raise ValueError("in the follow-up round an agent question needs follow_up_of: an applied text "
                             "or \"no\" answer of the previous round (reason 'unclear') or its own rejected "
                             "or conflicting question")
    return {**_definition(row), "part": part}


def _about(question: dict, doc: dict) -> set:
    joints = {_joint_name(row): row for row in doc.get("joints") or []}
    if question.get("asked_by") == "mcp":
        table = _table(question)
        found = {(table, target) for target in _targets(question)} if table else set()
    else:
        found = set()
        many = question.get("patches") if isinstance(question.get("patches"), dict) else {}
        for op in [*(question.get("patch") or []), *(o for ops in many.values() for o in ops or [])]:
            tokens = str(op.get("path", "")).split("/")[1:3] if isinstance(op, dict) else []
            rows = doc.get(tokens[0]) if tokens and tokens[0] in ("bodies", "joints") else None
            if rows and len(tokens) == 2 and tokens[1].isdigit() and int(tokens[1]) < len(rows):
                found.add((tokens[0], _joint_name(rows[int(tokens[1])])))
    for table, name in list(found):
        if table == "joints" and name in joints:
            found |= {("bodies", joints[name].get("parent")), ("bodies", joints[name].get("child"))}
    return found


NO_PERSON = ("unattended", "document")  # an answer filled in with no person there, or taken over from a record


def _held(question: dict, doc: dict) -> bool:
    """A person gave, confirmed or measured the value this question is about, and that is the last word on it."""
    for row in [*(doc.get("joints") or []), *(doc.get("bodies") or []), *(doc.get(k) for k in ("motions", "up_axis", "defaults"))]:
        said = [e for e in (row.get("evidence") or [] if isinstance(row, dict) else []) if isinstance(e, dict) and e.get("ref") == question["id"]]
        if said and said[-1].get("kind") in ("interview", "measurement") and said[-1].get("basis") != "assumed":
            return True
    return False


def _conflict(question: dict, doc: dict, refused: dict, both: set) -> str | None:
    clash = [t for t in _targets(question) if t in both] \
        if question.get("asked_by") == "mcp" and question["rule"] in DRIVE_RULES else []
    if clash:
        return f"joint {clash[0]!r} was answered passive and also given effort/velocity"
    for table, name in sorted(_about(question, doc), key=str):
        by = refused.get((table, name))
        if by is not None and by != question["id"]:
            return f"{'body' if table == 'bodies' else 'joint'} {name!r} was answered 'no' ({by})"
    return None


def apply_interview(inventory_path: Path, contract_path: Path, interview_dir: Path) -> dict:
    folder, contract_path = Path(interview_dir), Path(contract_path)
    files = {part: read_json(folder / f"{part}.json") for part in PARTS}
    if any(d.get("schema") != INTERVIEW_SCHEMA or d.get("part") != part for part, d in files.items()):
        raise ValueError(f"kinematics.json and dynamics.json must be {INTERVIEW_SCHEMA} files of their part")
    heads = {(d.get("round"), d.get("contract_sha256"), d.get("follow_up_path"), tuple(d.get("reopen") or ()))
             for d in files.values()}
    if len(heads) != 1:
        raise ValueError("kinematics.json and dynamics.json must come from the same rigid_questions call")
    round_, asked_sha, follow_up_path, again = heads.pop()
    if round_ not in (0, 1):
        raise ValueError("round must be 0 or 1")
    if asked_sha != sha256_file(contract_path):
        raise ValueError("the contract changed after the questions were written; run rigid_questions again")
    earlier = read_json(follow_up_path) if round_ == 1 else {}
    inventory = read_json(inventory_path)
    doc, index, sha = read_json(contract_path), Index(inventory), inventory["source"]["sha256"]
    start = copy.deepcopy(doc)
    stored = read_json(folder / "stability.json") if (folder / "stability.json").is_file() else {}
    found = stored.get("findings") if stored.get("contract_sha256") == asked_sha else None
    known = {q["id"]: q for q in generate(doc, inventory, earlier or None, found, again)}
    rows = []
    for part in PARTS:
        for row in files[part].get("questions") or []:
            row = row if isinstance(row, dict) else {}
            try:
                rows.append((part, row, _resolve(part, row, known, round_, earlier), None))
            except ValueError as exc:
                rows.append((part, row, None, str(exc)))
    refused, passive, numbered, first = {}, set(), set(), set()
    for _, row, question, _ in rows:
        if question is None or (_blank(row.get("answer")) and not _said(row)) or question["id"] in first:
            continue
        first.add(question["id"])
        if question.get("asked_by") != "mcp":
            continue
        answer, rule, targets = row.get("answer"), question["rule"], set(_targets(question))
        if rule in REFUSING and answer == "no":
            refused.update({("joints" if rule == "joint" else "bodies", t): question["id"] for t in targets})
        passive |= targets if rule == "actuated" and answer == "passive" else set()
        numbered |= targets if rule in DRIVE_RULES[1:] and not _blank(answer) and answer != UNKNOWN \
            else set()
    before_errors = set(resolve_contract(doc, index, sha).errors)
    results, log, follow_up, seen = [], [], [], set()
    for part, row, question, error in rows:
        qid, answer, words = row.get("id"), row.get("answer"), _said(row)
        kind, mcp = (question or row).get("kind"), (question or {}).get("asked_by") == "mcp"
        group = {"targets": question["targets"]} if mcp and "targets" in question else {}
        if kind == "text" and _blank(answer) and words:
            answer = words
        told = words or str(answer)
        result = {"question_id": qid, "part": part, "kind": kind, "answer": answer, "text": words,
                  "answered_by": row.get("answered_by")}
        try:
            if _blank(answer) and not words:
                result["status"] = "skipped"
            elif error:
                raise ValueError(error)
            elif qid in seen:
                raise ValueError("this question was already answered above")
            elif _blank(answer):
                raise ValueError("answer is empty: give a value or \"unknown\" (both empty skips)")
            elif clash := _conflict(question, start, refused, passive & numbered):
                result.update(status="conflict", reason=clash)
            elif answer == UNKNOWN:
                doc.setdefault("interview", []).append({"question_id": qid, "answer": UNKNOWN,
                                                        "question": question.get("question"),
                                                        "text": told, **group})
                result["status"] = "unknown"
            elif row.get("answered_by") in NO_PERSON and _held(question, doc):
                result.update(status="conflict", reason="a person gave this value: a value that comes without the person does not replace "
                                                        "it; the person changes it, or leaves it")
            elif _unseen(row) and question.get("rule") in CONFIRMING and not question.get("set"):
                # the value was left as proposed and never looked at, or filled in with no person there: the row stays
                # as the contract proposes it
                doc.setdefault("interview", []).append({"question_id": qid, "answer": answer, "kept": True,
                                                        "question": question.get("question"), "text": _unseen(row), **group})
                result["status"] = "kept"
            else:
                trial = copy.deepcopy(doc)
                by = row.get("answered_by")
                kept = _unseen(row)
                _apply(trial, question, _checked(question, {**row, "answer": answer}, doc),
                       {"kind": "design" if kept else by if by in EVIDENCE_KINDS else "interview", "ref": qid,
                        "text": kept or (f"the proposal, looked at and left: {told}" if by == "proposal" else told),
                        **({"basis": "assumed"} if by == "unattended" else {})})  # a value no person and no document gave
                new_errors = sorted(set(resolve_contract(trial, index, sha).errors) - before_errors)
                if new_errors:
                    raise ValueError("the contract would become invalid: " + "; ".join(new_errors[:5]))
                result.update(status="applied", changes=_changes(doc, trial))
                doc = trial
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            result.update(status="rejected", reason=str(exc))
        if result["status"] != "skipped":
            seen.add(qid)
            log.append({"id": qid, "part": part, "question": (question or {}).get("question"),
                        "answer": answer, "text": words, "answered_by": row.get("answered_by"),
                        "status": result["status"]})
        if result["status"] in ("rejected", "conflict"):
            own = (question or {}).get("asked_by") == "agent"
            follow_up.append({"question_id": qid, "part": part, "reason": result["status"],
                              "detail": result["reason"], **group, **({"question": question} if own else {})})
        results.append(result)
    counts = Counter(r["status"] for r in results)
    if counts["applied"] or counts["unknown"] or counts["kept"]:
        write_json(contract_path, doc)
    note = f"rigid_apply round {round_}: {counts['applied']} of {len(log)} answers applied"
    entry = record_version(contract_path, "human", note, log)
    errors = resolve_contract(doc, index, sha).errors
    applied_path = write_json(folder / "applied.json", {
        "schema": APPLIED_SCHEMA, "round": round_, "contract_path": str(contract_path),
        "version": entry["version"], "new_version": entry["new_version"], "answers": results,
        "follow_up": follow_up, "names": _names(doc), "contract_errors": errors})
    return {"applied_path": str(applied_path), "round": round_, "version": entry["version"],
            "new_version": entry["new_version"], **{status: counts[status] for status in STATUSES},
            "follow_up": len(follow_up), "contract_errors": errors,
            "open_questions": len(generate(doc, inventory))}
