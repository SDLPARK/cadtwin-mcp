from __future__ import annotations

import math
import time

import numpy as np

from .contract import Plan
from .removal import SAMPLES, TOLERANCE, _carried, _check, _matrix, _Piece, _supports

SECONDS, TOTAL_SECONDS = 5.0, 60.0
STEP_RAD = math.radians(5)
STEPS = 36
WIDENED = "; widened to the rest position and the motion steps"


def _pieces(shapes: dict[str, list]) -> list[_Piece]:
    found = [(i, np.asarray(p.vertices, float), np.asarray(p.faces, int)) for i, name in enumerate(shapes)
             for p in shapes[name] if len(p.faces) >= 4 and np.all(np.ptp(p.vertices, 0) > 0)]
    spacing = max(sum(4 * float(np.ptp(v, 0).sum()) for _, v, _ in found) / SAMPLES, 0.001)
    return [_Piece(pid, body, v, f, spacing) for pid, (body, v, f) in enumerate(found)]


def _reach(bounds, axis: np.ndarray) -> float:
    if bounds is None:
        return 0.0
    low, high = np.asarray(bounds, float)
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                        for z in (low[2], high[2])])
    return float(np.ptp(corners @ axis))


def default(kind: str, reach: float) -> dict:
    if kind == "prismatic":
        words = f"the default: the child's own extent along the axis ({reach * 1000:.1f} mm) each way"
        return {"lower": (-reach, words), "upper": (reach, words)}
    words = "the default: no stop is known, one turn each way"
    return {"lower": (-math.pi, words), "upper": (math.pi, words)}


def _slide(joint: dict, moving: list, static: list, names: list) -> dict:
    axis = np.asarray(joint["axis"], float)
    mine = np.concatenate([p.vertices @ axis for p in moving])
    theirs = np.concatenate([p.vertices @ axis for p in static])
    size = np.max([p.high for p in moving], 0) - np.min([p.low for p in moving], 0)
    room = 0.002 + 0.1 * float(np.linalg.norm(size))
    out = {}
    for end, sign, reach in (("upper", 1, theirs.max() - mine.min()),
                             ("lower", -1, mine.max() - theirs.min())):
        length = max(float(reach), 0.0) + room
        hits = _check(moving, static, sign * axis, length)[2]
        if hits:
            body, t = min(hits.items(), key=lambda kv: (kv[1], kv[0]))
            travel = max(0.0, t - TOLERANCE)
            words = f"meets '{names[body]}' after {travel * 1000:.1f} mm"
        else:
            travel, words = length, f"slides clear of every other body after {length * 1000:.1f} mm"
        out[end] = (sign * travel, f"the collision pieces: along {'+-'[sign < 0]}axis the child {words}")
    return out


def _turn(joint: dict, moving: list, static: list, names: list, deadline: float) -> dict | None:
    pairs, touching, _ = _check(moving, static, np.zeros(3), 0.0)
    out = {}
    for end, sign in (("upper", 1), ("lower", -1)):
        free, met = 0.0, None
        for k in range(1, STEPS + 1):
            if time.perf_counter() > deadline:
                return None
            moved = [p.moved(_matrix(joint, sign * k * STEP_RAD)) for p in moving]
            now, bodies, _ = _check(moved, static, np.zeros(3), 0.0)
            if not now <= pairs:
                met = names[min(bodies - touching, default=min(bodies, default=0))]
                break
            free = sign * k * STEP_RAD
        words = f"meets '{met}' within {math.degrees(STEP_RAD):g} deg past {abs(math.degrees(free)):.0f} deg" if met \
            else "turns clear of every other body through half a turn"
        out[end] = (free, f"the collision pieces: about {'+-'[sign < 0]}axis the child {words}")
    return out


def _targets(plan: Plan, joint) -> list[float]:
    found = [joint.home] if joint.home is not None else []
    for step in plan.motions or []:
        if step.get("joint") == joint.name:
            amp = (step.get("wave") or {}).get("amplitude", 0.0)
            found += [step["to"] - amp, step["to"] + amp]
    return found


def _noted(ends: dict, note: str) -> dict:
    return {end: (v, w + note) for end, (v, w) in ends.items()}


def ranges(plan: Plan, shapes: dict[str, list], bounds: dict) -> dict[str, dict]:
    open_ = [j for j in plan.joints if j.type in ("revolute", "prismatic")
             and None in (j.limits.get("lower"), j.limits.get("upper"))]
    if not open_:
        return {}
    stop = time.perf_counter() + TOTAL_SECONDS
    names = list(shapes)
    index = {name: i for i, name in enumerate(names)}
    pieces = _pieces(shapes)
    rows = [{"name": j.name, "type": j.type, "axis": None if j.axis is None else j.axis.tolist(),
             "origin": None if j.origin is None else j.origin.tolist(), "parent_index": index[j.parent],
             "child_index": index[j.child]} for j in plan.joints]
    by_child, children = {r["child_index"]: r for r in rows}, {}
    for row in rows:
        children.setdefault(row["parent_index"], []).append(row["child_index"])
    detachables = [index[b.name] for b in plan.bodies.values() if b.detachable]
    supports = _supports(pieces, detachables, children, by_child, stop) or {}
    resting: dict[int, list] = {}
    for body, support in supports.items():
        resting.setdefault(support, []).append(body)
    model = [b for b in bounds.values() if b is not None]
    model_bounds = (np.min([b[0] for b in model], 0), np.max([b[1] for b in model], 0)) if model else None
    found = {}
    for joint in open_:
        if joint.mimic:
            continue
        row = next(r for r in rows if r["name"] == joint.name)
        carried = _carried({row["child_index"]}, children, resting)
        moving = [p for p in pieces if p.body in carried]
        static = [p for p in pieces if p.body not in carried]
        reach = _reach(bounds.get(joint.child), joint.axis) or _reach(model_bounds, joint.axis)
        fallback = default(joint.type, reach)
        if not moving or not static:
            swept = _noted(fallback, " (no collision pieces to sweep)")
        elif time.perf_counter() > stop:
            swept = _noted(fallback, " (the sweep of the pieces ran out of time)")
        elif joint.type == "prismatic":
            swept = _slide(row, moving, static, names)
        else:
            swept = _turn(row, moving, static, names, min(time.perf_counter() + SECONDS, stop)) \
                or _noted(fallback, " (the sweep of the pieces ran out of time)")
        found[joint.name] = _fitted(joint, swept, _targets(plan, joint), fallback)
    for joint in open_:
        lead = next((j for j in plan.joints if joint.mimic and j.name == joint.mimic["joint"]), None)
        if lead is None or lead.name not in found:
            continue
        m, o = joint.mimic["multiplier"], joint.mimic["offset"]
        limits = {**lead.limits, **{end: v for end, (v, _) in found[lead.name].items()}}
        low, high = sorted((m * limits["lower"] + o, m * limits["upper"] + o))
        basis = f"follows {lead.name}: " + "; ".join(w for _, w in found[lead.name].values())
        found[joint.name] = {end: (v, basis) for end, v in (("lower", low), ("upper", high))
                             if joint.limits.get(end) is None}
    return found


def _fitted(joint, swept: dict, targets: list[float], fallback: dict) -> dict:
    out = {end: swept[end] for end in ("lower", "upper") if joint.limits.get(end) is None}
    if "lower" in out and targets and min(targets) < out["lower"][0]:
        out["lower"] = (min(targets), out["lower"][1] + WIDENED)
    if "upper" in out and targets and max(targets) > out["upper"][0]:
        out["upper"] = (max(targets), out["upper"][1] + WIDENED)
    low = out["lower"][0] if "lower" in out else joint.limits["lower"]
    high = out["upper"][0] if "upper" in out else joint.limits["upper"]
    if low < high:
        return out
    if len(out) == 2:
        return _noted(fallback, " (the pieces leave no room either way)")
    span = fallback["upper"][0] - fallback["lower"][0]
    if "upper" in out:
        out["upper"] = (low + span, f"{out['upper'][1]}; raised above the given lower limit by {fallback['upper'][1]}")
    else:
        out["lower"] = (high - span, f"{out['lower'][1]}; lowered below the given upper limit by {fallback['lower'][1]}")
    return out
