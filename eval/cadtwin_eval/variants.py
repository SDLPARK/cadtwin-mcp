"""Baselines from the contract's plan: leaf_links and single_hull."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from typing import Callable

from cadtwin.jsonio import read_json
from cadtwin.rigid.build import build_package, build_plan, faceless_leaves, geometry_cache, resolved
from cadtwin.rigid.contract import Joint, Plan
from cadtwin.rigid.select import Index

VARIANTS = ("contract", "leaf_links", "single_hull")


def make(plan: Plan, variant: str, faceless: set | frozenset = frozenset()) -> Plan:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if variant == "contract":
        return plan
    method = "convex_hull" if variant == "single_hull" else "convex_hull_per_leaf"
    result = copy.deepcopy(plan)
    result.omit, result.omit_below_extent_m, result.collision_default = set(), None, method
    if variant == "single_hull":
        for body in result.bodies.values():
            body.collision = {"method": method}
        return result
    bodies, joints, first = {}, [], {}
    width = len(str(sum(len(b.leaves) for b in plan.bodies.values())))
    for body in result.bodies.values():
        leaves = [leaf for leaf in body.leaves if leaf not in faceless] or body.leaves
        for leaf in leaves:
            name = f"l{len(bodies) + 1:0{width}d}"
            bodies[name] = replace(body, name=name, leaves=[leaf], evidence=[], mass_kg=None, default=False,
                                   detachable=body.detachable and leaf == leaves[0],
                                   collision={"method": method})
            if leaf == leaves[0]:
                first[body.name] = name
            else:
                joints.append(Joint(f"{name}_fixed", "fixed", first[body.name], name, None, None))
    for joint in result.joints:
        joint.parent, joint.child = first[joint.parent], first[joint.child]
    result.bodies, result.joints = bodies, joints + result.joints
    return result


def build_variants(inventory_path: Path, contract_path: Path | None, output_root: Path,
                   variants=("contract",), progress: Callable[[str], None] = lambda _: None,
                   doc: dict | None = None, visual: dict | None = None) -> dict:
    inventory_path, output_root = Path(inventory_path), Path(output_root)
    if doc is None:
        doc = read_json(contract_path) if contract_path else None
    if doc is None:
        doc = {"schema": "rigid_contract.v2", "step_sha256": read_json(inventory_path)["source"]["sha256"],
               "default_body": "base", "bodies": []}
        variants = [v for v in variants if v == "leaf_links"] or ["leaf_links"]
    if visual:
        doc = {**doc, "visual": {**(doc.get("visual") or {}), **visual}}
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"unknown variants: {sorted(unknown)}")
    cache = geometry_cache(inventory_path, doc.get("visual"))
    results, base = {}, None
    try:
        for variant in variants:
            progress(f"variant {variant}")
            if variant == "contract":
                results[variant] = build_package(inventory_path, doc, output_root / variant, cache=cache,
                                                 contract_path=contract_path, progress=progress)
                continue
            if base is None:
                inventory = read_json(inventory_path)
                index = Index(inventory)
                base, faceless = resolved(doc, inventory, index), faceless_leaves(inventory, index)
            results[variant] = build_plan(
                inventory_path, make(base, variant, faceless), output_root / variant, source_plan=base,
                variant=variant, estimate_shells=True,
                faceless_note="; no link is built for them" if variant == "leaf_links" else "", cache=cache,
                contract_path=contract_path, progress=progress)
    finally:
        cache.close()
    return results
