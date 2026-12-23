from __future__ import annotations

import datetime
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..jsonio import canonical, read_json, write_json
from . import collision, flexible, spaces
from .geometry import VISUAL_DEFAULTS
from .select import CENTER_TOLERANCE_M, Index, identifier_for
from .split import definition, method_errors

CONTRACT_SCHEMA = "rigid_contract.v2"
GROUPING_SCHEMA = "rigid_grouping.v1"
JOINT_TYPES = ("revolute", "continuous", "prismatic", "fixed", "orbit")
MOVING = ("revolute", "continuous", "prismatic")
STATUSES = ("confirmed", "inferred", "pending")
EVIDENCE_KINDS = ("part_name", "assembly", "document", "geometry", "interview", "design", "measurement")
NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
DEFAULT_DENSITY = 2700.0
VOXEL_CELLS = 3_000_000
UP_ROTATIONS = {
    "+Z": np.eye(3), "-Z": np.diag([1.0, -1.0, -1.0]),
    "+Y": np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]),
    "-Y": np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]),
    "+X": np.array([[0, 0, -1.0], [0, 1, 0], [1, 0, 0]]),
    "-X": np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]]),
}


class ContractError(ValueError):
    code = "CONTRACT_INVALID"

    def __init__(self, errors: list[str]):
        self.errors = errors
        more = f" (+{len(errors) - 12} more)" if len(errors) > 12 else ""
        super().__init__("; ".join(errors[:12]) + more)


@dataclass
class Body:
    name: str
    leaves: list[str]
    status: str = "inferred"
    evidence: list = field(default_factory=list)
    detachable: bool = False
    density: float | None = None
    mass_kg: float | None = None
    collision: dict | None = None
    default: bool = False


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray | None
    axis: np.ndarray | None
    limits: dict = field(default_factory=dict)
    home: float | None = None
    status: str = "inferred"
    evidence: list = field(default_factory=list)
    actuated: bool | None = None
    mimic: dict | None = None
    orbit: dict | None = None
    spring: dict | None = None
    driver: str | None = None


@dataclass
class Split:
    name: str
    leaf: str | None
    status: str
    evidence: list
    definition: str
    cut: bool


@dataclass
class Flexible:
    name: str
    kind: str
    leaves: list[str]
    material: str | None
    attached: list | None
    status: str
    evidence: list
    shape: dict | None = None


@dataclass
class Plan:
    source: str
    bodies: dict[str, Body] = field(default_factory=dict)
    joints: list[Joint] = field(default_factory=list)
    spaces: list[dict] = field(default_factory=list)
    motions: list[dict] = field(default_factory=list)
    splits: list[Split] = field(default_factory=list)
    flexible: list[Flexible] = field(default_factory=list)
    kept_rigid: list[dict] = field(default_factory=list)
    excluded: set = field(default_factory=set)
    unusable: set = field(default_factory=set)
    unassigned: set = field(default_factory=set)
    overlapping: set = field(default_factory=set)
    omit: set = field(default_factory=set)
    omit_below_extent_m: float | None = None
    collision_default: str = "convex_decomposition"
    max_hull_vertices: int | None = 64
    density_default: float | None = None
    up_axis: str | None = None
    visual: dict = field(default_factory=dict)
    budget: dict = field(default_factory=dict)
    unmatched: list = field(default_factory=list)
    match_methods: Counter = field(default_factory=Counter)
    errors: list = field(default_factory=list)
    issues: list = field(default_factory=list)

    def leaf_body(self) -> dict[str, str]:
        return {leaf: body.name for body in self.bodies.values() for leaf in body.leaves}


def _vector(value, name: str, errors: list, unit: float = 1.0) -> np.ndarray | None:
    if value is None:
        return None
    try:
        array = np.asarray(value, float) * unit
        assert array.shape == (3,) and np.isfinite(array).all()
        return array
    except (TypeError, ValueError, AssertionError):
        errors.append(f"{name} must be three finite numbers")
        return None


def _unusable_leaves(index: Index) -> set:
    return {leaf for leaf in index.leaves
            if index.occurrences[leaf]["world_matrix"] is None or index.occurrences[leaf]["error"]}


def _select(plan: Plan, index: Index, selectors, owner: str, *, strict: bool, unit: float = 1.0,
            tolerance: float = CENTER_TOLERANCE_M) -> set:
    found = set()
    for selector in selectors or []:
        match = index.match(selector, unit, tolerance)
        plan.match_methods[match.method] += 1
        if match.error:
            plan.unmatched.append({"owner": owner, "identifier": selector, "method": match.method,
                                   "error": match.error})
            if strict:
                text = json.dumps(selector, ensure_ascii=False)
                plan.errors.append(f"{owner}: selector {text} - {match.error}")
        found |= match.leaves
    return found


def _evidence_errors(evidence) -> list[str]:
    if not isinstance(evidence, list) or not evidence:
        return ["evidence is required (list of {kind, ref, text})"]
    if any(not isinstance(e, dict) or e.get("kind") not in EVIDENCE_KINDS or not e.get("text")
           for e in evidence):
        return [f"evidence items need kind in {EVIDENCE_KINDS} and text"]
    return []


def joint_name(row: dict) -> str:
    return row.get("name") or f"{row.get('parent')}_{row.get('child')}"


def _joints(plan: Plan, rows: list, unit: float, require_evidence: bool) -> None:
    names, parents = set(), {}
    for row in rows or []:
        name = joint_name(row)
        errors: list[str] = []
        kind = row.get("type")
        if kind not in JOINT_TYPES:
            errors.append(f"type must be one of {JOINT_TYPES}")
        if name in names:
            errors.append("duplicate joint name")
        names.add(name)
        for side in ("parent", "child"):
            if row.get(side) not in plan.bodies:
                errors.append(f"{side} {row.get(side)!r} is not a body")
        if row.get("child") in parents:
            errors.append(f"child {row.get('child')!r} already has parent {parents[row.get('child')]!r}")
        parents[row.get("child")] = row.get("parent")
        origin = _vector(row.get("origin_m", row.get("origin")), "origin", errors, unit)
        axis = _vector(row.get("axis"), "axis", errors)
        if kind in MOVING or kind == "orbit":
            if axis is None or not np.linalg.norm(axis) > 1e-12:
                errors.append("an orbit needs the normal of its circle as axis" if kind == "orbit" else
                              "moving joint needs a non-zero axis")
            else:
                axis = axis / np.linalg.norm(axis)
            if kind in ("revolute", "continuous") and origin is None:
                errors.append("rotating joint needs an origin on its axis")
        orbit, mimic, spring = _orbit(row, kind, errors), _mimic(row, kind, errors), _spring(row, kind, errors)
        if row.get("frame", "world") != "world":
            errors.append("only frame 'world' is supported")
        limits = dict(row.get("limits") or {})
        if kind in ("revolute", "prismatic") and None in (limits.get("lower"), limits.get("upper")):
            limits["status"] = "pending"
        status = row.get("status", "inferred")
        if status not in STATUSES:
            errors.append(f"status must be one of {STATUSES}")
        if not (row.get("actuated") is None or isinstance(row.get("actuated"), bool)):
            errors.append("actuated must be true, false or null")
        evidence = row.get("evidence") or []
        if require_evidence:
            errors += _evidence_errors(evidence)
        plan.errors += [f"joint {name}: {e}" for e in errors]
        if not errors:
            plan.joints.append(Joint(name, kind, row["parent"], row["child"], origin, axis, limits,
                                     row.get("home"), status, evidence, row.get("actuated"), mimic, orbit, spring, row.get("driver")))
    _followers(plan, names)
    for joint in plan.joints:
        seen, node = {joint.child}, joint.parent
        while node in parents:
            if node in seen:
                plan.errors.append(f"joint graph has a cycle through {node!r}")
                return
            seen.add(node)
            node = parents[node]


def _orbit(row: dict, kind, errors: list) -> dict | None:
    if kind != "orbit":
        return None
    given = row.get("orbit") if isinstance(row.get("orbit"), dict) else {}
    try:
        radius, hz = (_finite(given.get(k), f"orbit.{k}", 0.0) for k in ("radius_m", "frequency_hz"))
        assert radius > 0 and hz > 0
        return {"radius_m": radius, "frequency_hz": hz}
    except (ValueError, AssertionError):
        errors.append("an orbit needs orbit: {radius_m, frequency_hz}, both above 0")
        return None


def _spring(row: dict, kind, errors: list) -> dict | None:
    given = row.get("spring")
    if given is None:
        return None
    if row.get("actuated") is not False or kind not in ("revolute", "prismatic"):
        errors.append("spring is for a passive joint (actuated false) that turns or slides")
        return None
    try:
        out = {k: _finite((given if isinstance(given, dict) else {}).get(k), f"spring.{k}", 0.0) for k in ("stiffness", "damping")}
        assert out["stiffness"] > 0 and out["damping"] >= 0
        return out
    except (ValueError, AssertionError):
        errors.append("spring needs stiffness above 0 and damping 0 or above")
        return None


def _mimic(row: dict, kind, errors: list) -> dict | None:
    given = row.get("mimic")
    if given is None or given is False:
        return None
    try:
        assert isinstance(given, dict) and isinstance(given.get("joint"), str) and given["joint"]
        out = {"joint": given["joint"], "multiplier": _finite(given.get("multiplier", 1.0), "mimic.multiplier"),
               "offset": _finite(given.get("offset", 0.0), "mimic.offset")}
        assert out["multiplier"] != 0
    except (ValueError, AssertionError):
        errors.append("mimic must be {joint, multiplier (not 0), offset}")
        return None
    if kind not in MOVING:
        errors.append("only a moving joint can follow another (mimic)")
        return None
    return out


def _followers(plan: Plan, named: set) -> None:
    by = {j.name: j for j in plan.joints}
    for joint in plan.joints:
        if not joint.mimic:
            continue
        lead, m, o = by.get(joint.mimic["joint"]), joint.mimic["multiplier"], joint.mimic["offset"]
        problem = ("it cannot follow itself" if joint.mimic["joint"] == joint.name else
                   f"its leader {joint.mimic['joint']!r} is not a joint" if joint.mimic["joint"] not in named else
                   None if lead is None else
                   f"its leader {lead.name!r} does not move" if lead.type not in MOVING else
                   f"its leader {lead.name!r} follows {lead.mimic['joint']!r}: name that joint" if lead.mimic else
                   "a slide follows a slide and a rotation a rotation"
                   if (lead.type == "prismatic") != (joint.type == "prismatic") else None)
        if problem:
            plan.errors.append(f"joint {joint.name}: mimic: {problem}")
        if problem or lead is None:
            continue
        mine, theirs = joint.limits, lead.limits
        if None in (mine.get("lower"), mine.get("upper")) and None not in (theirs.get("lower"), theirs.get("upper")):
            mine["lower"], mine["upper"] = sorted((m * theirs["lower"] + o, m * theirs["upper"] + o))
        for key, scale in (("effort", 1.0), ("velocity", abs(m)), ("acceleration", abs(m))):
            if mine.get(key) is None and theirs.get(key) is not None:
                mine[key] = theirs[key] * scale
        if None not in (mine.get("lower"), mine.get("upper")):
            mine.pop("status", None)
        if joint.home is None and lead.home is not None:
            joint.home = m * lead.home + o
        if joint.actuated is None:
            joint.actuated = lead.actuated


def _finite(value, what: str, low: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) \
            or (low is not None and value < low):
        raise ValueError(f"{what} must be a finite number" + ("" if low is None else f" >= {low:g}"))
    return float(value)


def motion_step(step, k: int, moving: dict, followers: dict | None = None, orbits=()) -> dict:
    lead = (followers or {}).get(step.get("joint")) if isinstance(step, dict) else None
    if lead:
        raise ValueError(f"step {k}: joint {step['joint']!r} follows {lead!r} (mimic) and moves with it: name {lead!r}")
    if not isinstance(step, dict) or step.get("joint") not in moving:
        raise ValueError(f"step {k}: joint must be one of the moving joints" + (
            " (an orbit is played from its radius and frequency, not as a step)"
            if isinstance(step, dict) and step.get("joint") in orbits else ""))
    to, limits = _finite(step.get("to"), f"step {k}: to"), moving[step["joint"]] or {}
    low, high = limits.get("lower"), limits.get("upper")
    if None not in (low, high) and not low - 1e-9 <= to <= high + 1e-9:
        raise ValueError(f"step {k}: to {to:g} lies outside the limits [{low:g}, {high:g}]")
    if (step.get("start_s") is None) == (step.get("after") is None):
        raise ValueError(f"step {k}: give either start_s or after")
    entry = {"joint": step["joint"], "to": to}
    if step.get("start_s") is not None:
        entry["start_s"] = _finite(step["start_s"], f"step {k}: start_s", 0.0)
    else:
        after = step["after"]
        if isinstance(after, bool) or not isinstance(after, int) or not 0 <= after < k:
            raise ValueError(f"step {k}: after must be the index of an earlier step")
        entry["after"] = after
    if step.get("wait_s") is not None:
        entry["wait_s"] = _finite(step["wait_s"], f"step {k}: wait_s", 0.0)
    if step.get("speed") is not None:
        entry["speed"] = speed = _finite(step["speed"], f"step {k}: speed", 0.0)
        top = limits.get("velocity")
        if speed <= 0 or (top is not None and speed > top + 1e-12):
            raise ValueError(f"step {k}: speed must be > 0 and within the velocity limit {top}")
    if step.get("passive") is not None:
        if not isinstance(step["passive"], bool):
            raise ValueError(f"step {k}: passive must be true or false")
        if step["passive"]:
            if step.get("wave") is not None or step.get("speed") is not None:
                raise ValueError(f"step {k}: a passive step has neither wave nor speed: it goes as it is pressed")
            entry["passive"] = True
    if step.get("operation") is not None:
        if not isinstance(step["operation"], str) or not step["operation"].strip():
            raise ValueError(f"step {k}: operation must be the id of an operation")
        entry["operation"] = step["operation"].strip()
    wave = step.get("wave")
    if wave is not None:
        if not isinstance(wave, dict):
            raise ValueError(f"step {k}: wave must be an object {{amplitude, frequency_hz, seconds}}")
        amp, hz, sec = (_finite(wave.get(x), f"step {k}: wave.{x}", 0.0) for x in ("amplitude", "frequency_hz", "seconds"))
        if min(amp, hz, sec) <= 0:
            raise ValueError(f"step {k}: wave needs amplitude, frequency_hz and seconds above 0")
        if None not in (low, high) and not (low - 1e-9 <= to - amp and to + amp <= high + 1e-9):
            raise ValueError(f"step {k}: the wave of {amp:g} about {to:g} leaves the limits [{low:g}, {high:g}]")
        entry["wave"] = {"amplitude": amp, "frequency_hz": hz, "seconds": sec}
    return entry


def _motions(plan: Plan, value) -> None:
    if value is None:
        return
    steps = value.get("steps") if isinstance(value, dict) else None
    if not isinstance(steps, list) or not steps:
        plan.errors.append("motions must be an object {steps, status, evidence}")
        return
    errors = _evidence_errors(value.get("evidence"))
    moving = {j.name: j.limits for j in plan.joints if j.type in MOVING and not j.mimic}
    followers = {j.name: j.mimic["joint"] for j in plan.joints if j.mimic}
    try:
        orbits = [j.name for j in plan.joints if j.type == "orbit"]
        motions = [motion_step(step, k, moving, followers, orbits) for k, step in enumerate(steps)]
        driven = {j.name for j in plan.joints if j.actuated is not False}
        errors += [f"step {k}: a passive step needs a passive joint (actuated false): {s['joint']!r} is driven"
                   for k, s in enumerate(motions) if s.get("passive") and s["joint"] in driven]
    except ValueError as exc:
        errors.append(str(exc))
    plan.errors += [f"motions: {e}" for e in errors]
    if not errors:
        plan.motions = motions


def _up_axis(plan: Plan, up) -> None:
    if up is None:
        return
    if not isinstance(up, dict):
        plan.errors.append("up_axis must be an object {axis, status, evidence}")
        return
    status, axis = up.get("status", "inferred"), up.get("axis")
    errors = [] if status in STATUSES else [f"status must be one of {STATUSES}"]
    if axis not in UP_ROTATIONS and (axis is not None or status != "pending"):
        errors.append(f"axis must be one of {tuple(UP_ROTATIONS)}")
    if status != "pending":
        errors += _evidence_errors(up.get("evidence"))
    plan.errors += [f"up_axis: {e}" for e in errors]
    if not errors and status != "pending":
        plan.up_axis = axis


def _spaces(plan: Plan, rows: list) -> None:
    names = set()
    for row in rows or []:
        name = row.get("name")
        problems = []
        if not name or name in names:
            problems.append("needs a unique name")
        names.add(name)
        if row.get("kind") not in ("void", "support"):
            problems.append("kind must be void or support")
        if row.get("body") not in plan.bodies:
            problems.append(f"body {row.get('body')!r} is not a body")
        try:
            spaces.probe_points(row)
        except (KeyError, ValueError, TypeError) as exc:
            problems.append(f"probes: {exc}")
        if not row.get("basis") and not row.get("evidence"):
            plan.issues.append(f"functional space {name}: no basis or evidence given")
        plan.errors += [f"functional space {name}: {p}" for p in problems]
        if not problems:
            plan.spaces.append({**row, "leaves": set(plan.bodies[row["body"]].leaves)})


def _splits(plan: Plan, index: Index, rows: list) -> None:
    names = set()
    for row in rows or []:
        name, status = row.get("name"), row.get("status", "inferred")
        errors = [] if isinstance(name, str) and NAME.match(name) and name not in names else [
            f"name must be unique and match {NAME.pattern}"]
        names.add(name)
        errors += method_errors(row)
        if status not in STATUSES:
            errors.append(f"status must be one of {STATUSES}")
        evidence = row.get("evidence")
        errors += _evidence_errors(evidence) or ([] if any(e["kind"] == "interview" for e in evidence) else [
            "a split needs interview evidence: the user's words that call for it"])
        done, leaf = index.splits.get(name), None
        if done is not None:
            if done.get("definition") != definition(row):
                errors.append("changed after this inventory was cut; cut the source inventory again")
        else:
            found = _select(plan, index, row.get("select"), f"split {name}", strict=True)
            if len(found) > 1:
                errors.append(f"select must match one leaf, not {len(found)}")
            elif found and next(iter(found)) in plan.unusable:
                errors.append("its leaf has no usable geometry")
            leaf = next(iter(found)) if len(found) == 1 else None
        plan.errors += [f"split {name}: {e}" for e in errors]
        if not errors and (leaf or done):
            plan.splits.append(Split(name, leaf, status, evidence, definition(row), done is not None))
            if status == "confirmed" and done is None:
                plan.issues.append(f"split {name} is confirmed but this inventory is not cut; "
                                   "rigid_split writes the cut inventory")


def _flexible(plan: Plan, index: Index, rows: list, taken: dict) -> set:
    found = set()
    for row in rows or []:
        name, kind, status = row.get("name"), row.get("kind"), row.get("status", "inferred")
        errors = [] if isinstance(name, str) and NAME.match(name) and name not in plan.bodies \
            and name not in {p.name for p in plan.flexible} else [f"name must be unique and match {NAME.pattern}"]
        if kind not in ("wire", "sheet"):
            errors.append("kind must be wire or sheet")
        if not (row.get("material") is None or (isinstance(row["material"], str) and row["material"].strip())):
            errors.append("material must be a name or null")
        key, other = ("held_by", "ends") if kind == "sheet" else ("ends", "held_by")
        attached = row.get(key)
        if row.get(other) is not None:
            errors.append(f"a {kind} has {key}, not {other}")
        if attached is not None and not (isinstance(attached, list) and all(
                isinstance(b, str) or (b is None and key == "ends") for b in attached)
                and (key == "held_by" or len(attached) == 2)):
            errors.append("ends must be two body names, null for a free end" if key == "ends" else
                          "held_by must be a list of body names")
            attached = None
        if status not in STATUSES:
            errors.append(f"status must be one of {STATUSES}")
        errors += _evidence_errors(row.get("evidence"))
        leaves = _select(plan, index, row.get("parts"), f"flexible part {name}", strict=True)
        for leaf in sorted(leaves):
            if leaf in taken:
                plan.overlapping.add(leaf)
                errors.append(f"leaf {leaf} is {taken[leaf]} too")
            taken[leaf] = f"in flexible part {name!r}"
        found |= leaves
        if not leaves - plan.unusable:
            errors.append("selects no usable leaf")
        plan.errors += [f"flexible part {name}: {e}" for e in errors]
        if not errors:
            plan.flexible.append(Flexible(name, kind, sorted(leaves - plan.unusable), row.get("material"), attached, status,
                                          row["evidence"]))
    return found


def _voxel_errors(index: Index, leaves, pitch) -> list[str]:
    if not isinstance(pitch, (int, float)) or pitch <= 0:
        return ["voxel_cuboids needs a positive collision.pitch_m"]
    boxes = [b for b in (index.occurrences[leaf]["bbox_world_m"] for leaf in leaves) if b]
    if not boxes:
        return []
    extent = np.max([b["max"] for b in boxes], 0) - np.min([b["min"] for b in boxes], 0)
    cells = float(np.prod(np.floor(extent / pitch) + 1))
    return [] if cells <= VOXEL_CELLS else [
        f"voxel_cuboids at pitch_m {pitch:g} needs about {cells:.2g} cells (at most {VOXEL_CELLS:,}); "
        "use a larger pitch_m or another collision method"]


def resolve_contract(doc: dict, index: Index, step_sha256: str | None = None) -> Plan:
    plan = Plan("contract")
    if doc.get("schema") != CONTRACT_SCHEMA:
        plan.errors.append(f"schema must be {CONTRACT_SCHEMA}")
        return plan
    if step_sha256 and doc.get("step_sha256") != step_sha256:
        plan.errors.append("step_sha256 does not match the STEP file of this inventory")
    _up_axis(plan, doc.get("up_axis"))
    plan.unusable = _unusable_leaves(index)
    plan.density_default = (doc.get("defaults") or {}).get("density_kg_m3")
    taken: dict[str, str] = {}
    default_name = doc.get("default_body")
    for row in doc.get("bodies") or []:
        name = row.get("name", "")
        if not NAME.match(name) or name in plan.bodies:
            plan.errors.append(f"body name {name!r} must be unique and match {NAME.pattern}")
            continue
        leaves = _select(plan, index, row.get("select"), f"body {name}", strict=True)
        for leaf in sorted(leaves):
            if leaf in taken:
                plan.overlapping.add(leaf)
                plan.errors.append(f"leaf {leaf} is in bodies {taken[leaf]!r} and {name!r}")
            taken[leaf] = name
        status = row.get("status", "inferred")
        if status not in STATUSES:
            plan.errors.append(f"body {name}: status must be one of {STATUSES}")
        if name != default_name:
            plan.errors += [f"body {name}: {e}" for e in _evidence_errors(row.get("evidence"))]
        plan.bodies[name] = Body(name, sorted(leaves), status, row.get("evidence") or [],
                                 bool(row.get("detachable")), row.get("density_kg_m3"), row.get("mass_kg"),
                                 row.get("collision"), name == default_name)
    for row in doc.get("excluded") or []:
        leaves = _select(plan, index, row.get("select"), "excluded", strict=True)
        if leaves & set(taken):
            plan.issues.append(f"{len(leaves & set(taken))} excluded leaves are left out of the bodies that "
                               "select them")
            for body in plan.bodies.values():
                body.leaves = sorted(set(body.leaves) - leaves)
            taken = {leaf: name for leaf, name in taken.items() if leaf not in leaves}
        plan.excluded |= leaves
    rest = set(index.leaves) - set(taken) - plan.excluded
    if flexible.enabled():
        owners = {leaf: f"in body {name!r}" for leaf, name in taken.items()} | dict.fromkeys(plan.excluded, "excluded")
        rest -= _flexible(plan, index, doc.get("flexible"), owners)
    if default_name:
        if default_name not in plan.bodies:
            if not NAME.match(default_name):
                plan.errors.append(f"default_body {default_name!r} must match {NAME.pattern}")
            plan.bodies[default_name] = Body(default_name, [], "inferred", [], default=True)
        body = plan.bodies[default_name]
        body.default = True
        body.leaves = sorted(set(body.leaves) | rest)
    elif rest:
        plan.unassigned = rest
        plan.errors.append(f"{len(rest)} leaves belong to no body; set default_body or exclude them")
    for body in list(plan.bodies.values()):
        unusable = set(body.leaves) & plan.unusable
        if unusable:
            plan.issues.append(f"body {body.name}: {len(unusable)} leaves without usable geometry are "
                               "skipped")
            body.leaves = sorted(set(body.leaves) - unusable)
        if not body.leaves and body.default:
            plan.issues.append(f"default body {body.name} has no leaves and is dropped")
            del plan.bodies[body.name]
        elif not body.leaves:
            plan.errors.append(f"body {body.name} selects no usable leaf")
    plan.errors += [f"flexible part {part.name}: {body!r} is not a body" for part in plan.flexible
                    for body in part.attached or [] if body is not None and body not in plan.bodies]
    _joints(plan, doc.get("joints"), 1.0, require_evidence=True)
    plan.errors += [f"joint {j.name}: driver {j.driver!r} is not an occurrence_id of the inventory" for j in plan.joints
                    if j.driver is not None and j.driver not in index.occurrences]
    _motions(plan, doc.get("motions"))
    _spaces(plan, doc.get("functional_spaces"))
    _splits(plan, index, doc.get("splits"))
    rules = doc.get("collision") or {}
    plan.collision_default = rules.get("default", "convex_decomposition")
    methods = [plan.collision_default] + [b.collision.get("method")
                                          for b in plan.bodies.values() if b.collision]
    plan.errors += [f"collision method {m!r} must be one of {collision.METHODS}"
                    for m in methods if m not in collision.METHODS]
    for body in plan.bodies.values():
        rule = body.collision or {}
        if rule.get("method", plan.collision_default) == "voxel_cuboids":
            plan.errors += [f"body {body.name}: {e}"
                            for e in _voxel_errors(index, body.leaves, rule.get("pitch_m"))]
    plan.omit = _select(plan, index, rules.get("omit_select"), "collision.omit_select", strict=True)
    plan.omit_below_extent_m = rules.get("omit_below_extent_m")
    plan.max_hull_vertices = rules.get("max_hull_vertices", 64)
    plan.visual = doc.get("visual") or {}
    plan.budget = doc.get("budget") or {}
    return plan


def to_grouping(plan: Plan, index: Index, step_file: str | None = None) -> dict:
    return {
        "schema": GROUPING_SCHEMA, "step_file": step_file, "length_unit": "m",
        "bodies": [{"name": b.name, "parts": [identifier_for(index, leaf) for leaf in b.leaves],
                    **({"detachable": True} if b.detachable else {})} for b in plan.bodies.values()],
        "excluded": [identifier_for(index, leaf) for leaf in sorted(plan.excluded)],
        "joints": [{"name": j.name, "type": j.type, "parent": j.parent, "child": j.child,
                    "axis": None if j.axis is None else j.axis.tolist(),
                    "origin": None if j.origin is None else j.origin.tolist(),
                    **({"mimic": j.mimic} if j.mimic else {}), **({"orbit": j.orbit} if j.orbit else {})}
                   for j in plan.joints],
    }


def draft_contract(inventory: dict) -> dict:
    index = Index(inventory)
    roots = {o["occurrence_id"] for o in inventory["occurrences"] if o["parent_id"] is None}
    top = [o for o in inventory["occurrences"] if o["parent_id"] in roots]
    return {
        "schema": CONTRACT_SCHEMA, "step_sha256": inventory["source"]["sha256"],
        "up_axis": {"axis": None, "status": "pending", "evidence": []}, "default_body": "base",
        "bodies": [], "excluded": [], "joints": [], "functional_spaces": [],
        "collision": {"default": "convex_decomposition", "omit_select": [], "omit_below_extent_m": None,
                      "max_hull_vertices": 64},
        "defaults": {"density_kg_m3": None}, "visual": dict(VISUAL_DEFAULTS),
        "budget": {"max_collision_elements": None}, **({"flexible": []} if flexible.enabled() else {}),
        "draft_notes": {
            "leaf_occurrences": len(index.leaves), "structure": inventory["summary"]["structure"],
            "top_level": [{"id": o["occurrence_id"], "name": o["name"],
                           "leaves": len(index.leaves_below(o["occurrence_id"]))} for o in top[:50]],
            "units": inventory["source"]["units"].get("length")},
    }


def _diff(old, new, path: str = "") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        return [p for key in sorted(set(old) | set(new), key=str)
                for p in _diff(old.get(key), new.get(key), f"{path}.{key}" if path else str(key))]
    if isinstance(old, list) and isinstance(new, list) \
            and all(isinstance(x, dict) and "name" in x for x in old + new):
        before, after = {x["name"]: x for x in old}, {x["name"]: x for x in new}
        return [p for key in sorted(set(before) | set(after))
                for p in _diff(before.get(key), after.get(key), f"{path}[{key}]")]
    return [] if canonical(old) == canonical(new) else [path]


def history_paths(contract_path: Path) -> tuple[Path, Path]:
    contract_path = Path(contract_path)
    return (contract_path.with_name(contract_path.stem + ".history"),
            contract_path.with_name(contract_path.stem + ".log.jsonl"))


def record_version(contract_path: Path, actor: str, note: str = "", questions: list | None = None) -> dict:
    if actor not in ("agent", "human"):
        raise ValueError("actor must be 'agent' or 'human'")
    history, log = history_paths(contract_path)
    history.mkdir(exist_ok=True)
    current = read_json(contract_path)
    versions = sorted(history.glob("v*.json"))
    last = read_json(versions[-1]) if versions else None
    changed = ["<created>"] if last is None else _diff(last, current)
    new_version = last is None or bool(changed)
    number = len(versions) + new_version
    if new_version:
        write_json(history / f"v{number:03d}.json", current)
    entry = {"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "version": number,
             "new_version": new_version, "actor": actor, "note": note, "changed_paths": changed,
             "questions": list(questions or [])}
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def history_summary(contract_path: Path) -> dict:
    _, log = history_paths(contract_path)
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if log.is_file() else []
    versions = [r for r in rows if r["new_version"]]
    human = [r for r in versions if r["actor"] == "human" and r["changed_paths"] != ["<created>"]]
    return {"versions": len(versions), "log_entries": len(rows),
            "questions": sum(len(r["questions"]) for r in rows),
            "agent_versions": sum(1 for r in versions if r["actor"] == "agent"),
            "human_versions": len(human),
            "human_changed_paths": sum(len(r["changed_paths"]) for r in human),
            "last_actor": rows[-1]["actor"] if rows else None,
            "question_list": [q for r in rows for q in r["questions"]]}


def plan_summary(plan: Plan) -> dict:
    statuses = Counter(b.status for b in plan.bodies.values() if not b.default)
    statuses.update(j.status for j in plan.joints)
    statuses.update(p.status for p in plan.flexible)
    evidence = Counter(e.get("kind") for b in plan.bodies.values() for e in b.evidence)
    evidence.update(e.get("kind") for j in plan.joints for e in j.evidence)
    pending = ["up_axis"] if plan.up_axis is None else []
    pending += [f"joint {j.name}: limits" for j in plan.joints if j.limits.get("status") == "pending"]
    pending += [f"joint {j.name}: home" for j in plan.joints if j.type in MOVING and j.home is None]
    pending += [f"split {s.name}: not cut (no yes from the user)" for s in plan.splits
                if not s.cut and s.status != "confirmed"]
    pending += [f"flexible part {p.name}: material" for p in plan.flexible if p.material is None]
    return {"bodies": len(plan.bodies), "joints": len(plan.joints), "spaces": len(plan.spaces),
            **({"splits": len(plan.splits), "cut": sum(s.cut for s in plan.splits)} if plan.splits else {}),
            **({"flexible": len(plan.flexible)} if plan.flexible else {}),
            "leaves_in_bodies": sum(len(b.leaves) for b in plan.bodies.values()),
            "default_body_leaves": sum(len(b.leaves) for b in plan.bodies.values() if b.default),
            "excluded": len(plan.excluded), "unassigned": len(plan.unassigned),
            "unusable": len(plan.unusable), "unmatched_identifiers": len(plan.unmatched),
            "status_counts": dict(statuses), "evidence_counts": dict(evidence), "up_axis": plan.up_axis,
            "pending": pending,
            "confirmed": all(b.status == "confirmed" for b in plan.bodies.values() if not b.default)
            and all(j.status == "confirmed" for j in plan.joints)
            and all(p.status == "confirmed" for p in plan.flexible)}
