"""Hand-written groupings (rigid_grouping.v1) read into a contract Plan."""

from __future__ import annotations

from cadtwin.rigid.contract import (
    GROUPING_SCHEMA,
    Body,
    Plan,
    _joints,
    _select,
    _unusable_leaves,
    resolve_contract,
)
from cadtwin.rigid.select import CENTER_TOLERANCE_M, Index

UNIT_TO_M = {"m": 1.0, "mm": 0.001}


def resolve_grouping(doc: dict, index: Index) -> Plan:
    plan = Plan("grouping")
    if doc.get("schema") != GROUPING_SCHEMA:
        plan.errors.append(f"schema must be {GROUPING_SCHEMA}")
        return plan
    unit = UNIT_TO_M.get(doc.get("length_unit", "m"))
    if unit is None:
        plan.errors.append("length_unit must be 'm' or 'mm'")
        return plan
    tolerance = float(doc.get("center_tolerance", CENTER_TOLERANCE_M / unit)) * unit
    plan.unusable = _unusable_leaves(index)
    taken: dict[str, str] = {}
    for row in doc.get("bodies") or []:
        name = str(row.get("name", ""))
        if not name or name in plan.bodies:
            plan.errors.append(f"body name {name!r} must be unique and non-empty")
            continue
        leaves = _select(plan, index, row.get("parts"), f"body {name}", strict=False, unit=unit,
                         tolerance=tolerance)
        for leaf in leaves & set(taken):
            plan.overlapping.add(leaf)
        for leaf in leaves:
            taken.setdefault(leaf, name)
        plan.bodies[name] = Body(name, sorted(leaves), detachable=bool(row.get("detachable")))
    plan.excluded = _select(plan, index, doc.get("excluded"), "excluded", strict=False, unit=unit,
                            tolerance=tolerance)
    plan.unassigned = set(index.leaves) - set(taken) - plan.excluded
    _joints(plan, doc.get("joints"), unit, require_evidence=False)
    return plan


def resolve(doc: dict, index: Index, step_sha256: str | None = None) -> Plan:
    if doc.get("schema") == GROUPING_SCHEMA:
        return resolve_grouping(doc, index)
    return resolve_contract(doc, index, step_sha256)
