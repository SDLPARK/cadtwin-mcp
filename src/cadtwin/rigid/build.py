"""Build a static rigid-body package (URDF, meshes, scene, report) in a Z-up frame."""

from __future__ import annotations

import colorsys
import copy
import dataclasses
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
import trimesh

from ..jsonio import empty_dir, read_json, sha256_file, write_json
from ..provenance import provenance
from . import collision, couple, spaces
from . import seats as seating
from .contract import (
    DEFAULT_DENSITY,
    UP_ROTATIONS,
    ContractError,
    Plan,
    history_summary,
    plan_summary,
    resolve_contract,
    to_grouping,
)
from .geometry import VISUAL_DEFAULTS, GeometryCache, coacd_settings
from .questions import generate
from .select import Index
from .stability import findings
from .urdf import NO_LIMIT_VELOCITY, box_inertia, combine_inertials, locked_pending, valid_inertia, write_urdf

SHELL_FILL = 0.3
FRAME = "package frame: the STEP world frame turned so that up_axis is +Z, metres"
DRIVE_KEYS = ("effort", "velocity", "acceleration")
ORBIT_ROOM = 1.05  # the two slides of an orbit reach this much further than its radius, speed and acceleration
CARRIER = "__orbit"  # <child>__orbit: the link between the two slides of an orbit; not a part of the device


def orbit_axes(normal) -> tuple[np.ndarray, np.ndarray]:
    """The two slide directions of an orbit: u, the first of x, y, z not along the normal, laid into the plane of the
    circle, and v = normal x u."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    e = next(v for v in np.eye(3) if abs(float(v @ n)) < 0.9)
    u = e - (e @ n) * n
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def orbit_joints(joint, mid: str) -> list[dict]:
    """An orbit as two slides in series, parent -> mid along u and mid -> child along v: played as
    u = r sin(2 pi f t + 90 deg), v = r sin(2 pi f t), the child goes round the circle without turning. The contract's
    effort and velocity of an orbit are those of the drive behind it (N*m, rad/s); a slide gets force = torque / r."""
    r, hz = joint.orbit["radius_m"], joint.orbit["frequency_hz"]
    w, torque = 2 * math.pi * hz, joint.limits.get("effort")
    limits = {"lower": -ORBIT_ROOM * r, "upper": ORBIT_ROOM * r, "effort": None if torque is None else torque / r,
              "velocity": ORBIT_ROOM * w * r, "acceleration": ORBIT_ROOM * w * w * r}
    return [{"name": f"{joint.name} ({part})", "type": "prismatic", "parent": parent, "child": child, "axis": axis,
             "limits": dict(limits), "home": 0.0, "actuated": True if joint.actuated is None else joint.actuated,
             "orbit": {"of": joint.name, "part": part, "radius_m": r, "frequency_hz": hz, "phase_deg": phase}}
            for part, parent, child, axis, phase in zip("uv", (joint.parent, mid), (mid, joint.child),
                                                        orbit_axes(joint.axis), (90, 0), strict=True)]


def _palette(count: int) -> list[tuple]:
    return [(*colorsys.hsv_to_rgb((i * 0.618034) % 1, 0.55, 0.9), 1.0) for i in range(count)]


def _articulations(plan: Plan) -> list[dict]:
    parent = {j.child: j.parent for j in plan.joints}
    roots = [name for name in plan.bodies if name not in parent]
    members: dict[str, list[str]] = {root: [] for root in roots}
    for name in plan.bodies:
        node = name
        while node in parent:
            node = parent[node]
        members[node].append(name)
    return [{"root": root, "bodies": members[root], "fixed_base": not plan.bodies[root].detachable}
            for root in roots]


def _body_origin(plan: Plan, name: str, leaf_centres: dict) -> np.ndarray:
    joint = next((j for j in plan.joints if j.child == name), None)
    if joint is None:
        return np.zeros(3)
    if joint.origin is not None:
        return joint.origin
    return np.mean([leaf_centres[leaf] for leaf in plan.bodies[name].leaves], axis=0)


def _transformed(mesh: trimesh.Trimesh, matrix: np.ndarray) -> trimesh.Trimesh:
    moved = mesh.copy()
    moved.apply_transform(matrix)
    return moved


def turned_spec(spec: dict, rotation: np.ndarray) -> dict:
    turned = dict(spec)
    for key, value in spec.items():
        if key in ("points_m", "center_m", "axis", "normal"):
            turned[key] = (np.asarray(value, float) @ rotation.T).tolist()
        elif isinstance(value, dict):
            turned[key] = turned_spec(value, rotation)
    if "min_m" in spec:
        corners = np.array(collision.corners(spec["min_m"], spec["max_m"])) @ rotation.T
        turned.update(min_m=corners.min(0).tolist(), max_m=corners.max(0).tolist())
    return turned


def _turned(plan: Plan, rotation: np.ndarray) -> Plan:
    turned = copy.copy(plan)
    turned.joints = [dataclasses.replace(j, origin=None if j.origin is None else rotation @ j.origin,
                                         axis=None if j.axis is None else rotation @ j.axis)
                     for j in plan.joints]
    turned.spaces = [turned_spec(space, rotation) for space in plan.spaces]
    turned.bodies = {}
    for name, body in plan.bodies.items():
        specs = (body.collision or {}).get("primitives")
        turned.bodies[name] = dataclasses.replace(body, collision={
            **body.collision, "primitives": [turned_spec(s, rotation) for s in specs]}) if specs else body
    return turned


def resolved(doc: dict, inventory: dict, index: Index) -> Plan:
    plan = resolve_contract(doc, index, inventory["source"]["sha256"])
    if plan.errors:
        raise ContractError(plan.errors)
    return plan


def faceless_leaves(inventory: dict, index: Index) -> set:
    parts = {p["part_id"]: p for p in inventory["parts"]}
    return {leaf for leaf in index.leaves if not (part := parts[index.occurrences[leaf]["part_id"]]).get(
        "brep_path") or (part.get("counts") or {}).get("faces") == 0}


def build_package(inventory_path: Path, doc: dict, output_dir: Path, *, cache: GeometryCache | None = None,
                  contract_path: Path | None = None, progress: Callable[[str], None] = lambda _: None,
                  documents: dict | None = None, view: bool = False, seats: list | None = None,
                  seats_path: Path | str | None = None) -> dict:
    """`documents`: the CAD record (couple.py); the masses of its parts and the drives of its motions are used, and a
    motion of it the contract's joints do not carry fails a check (not for a `view`: a page of the CAD before any
    joint is declared). `seats`: the items that stand in the device and are not drawn (seats.py, from `seats_path`);
    the collision pieces are cut back from them, and a piece that still reaches into one fails a check."""
    empty_dir(output_dir)
    inventory = read_json(inventory_path)
    plan = resolved(doc, inventory, Index(inventory))
    cache = cache or geometry_cache(inventory_path, plan.visual)
    found = findings(inventory, plan, cache)
    return build_plan(inventory_path, plan, output_dir,
                      inventory=inventory,
                      estimate_shells=(doc.get("defaults") or {}).get("open_shell_mass") == "estimate",
                      history=history_summary(contract_path) if contract_path else None, cache=cache,
                      contract_path=contract_path, progress=progress, questions=generate(doc, inventory, found=found),
                      stability=found, documents=documents, seats=seats, seats_path=seats_path,
                      extra_failed=couple.missing(doc, documents) if documents and not view else None)


def _leaf_pieces(method: str, geom, matrix: np.ndarray, cache: GeometryCache, part: dict
                 ) -> tuple[list, list]:
    if method == "convex_decomposition":
        found = cache.decomposition(part)
        return [collision.hull(collision.transform(v, matrix)) for solid in found.solids for v in solid], \
            found.issues
    if method == "convex_hull_per_solid":
        return [collision.hull(collision.transform(solid.vertices, matrix)) for solid in geom.solids], []
    if method == "convex_hull_per_leaf":
        return [collision.hull(collision.transform(geom.mesh.vertices, matrix))], []
    if method == "box":
        return [collision.oriented_box(geom.mesh, matrix)], []
    return [], []


def _listed(names: list) -> str:
    return ", ".join(names[:8]) + (", ..." if len(names) > 8 else "")


def _joints_without(names: list, what: str) -> str:
    return f"{len(names)} moving joint{'s' if len(names) > 1 else ''} without a known {what} ({_listed(names)})"


def _dynamics(plan: Plan, written: list, locked: set, links: dict, masses: dict, documents: dict | None) -> dict:
    """How far every mass and drive value of the package can be trusted: `source` (a document or the person),
    `estimate` (the documents' or the contract's own number), `calculated` (worked out here, the formula in `from`)
    or `assumed` (nothing was given). Per joint value: what the contract gives and what the model uses."""
    named = couple.motions(documents or {})
    rows = couple.joints_of([{"name": j.name, "evidence": j.evidence} for j in plan.joints], named)
    motion_of = {row["name"]: motion for motion, row in rows.items()}

    def carried(body: str) -> list:
        found = [body]
        for name in found:
            found += [j.child for j in plan.joints if j.parent == name]
        return found

    def given(entry: dict, key: str, value: float) -> tuple:
        said = couple.row_basis([e for e in entry["evidence"] if isinstance(e, dict) and e.get("kind") != "document"],
                                (".acceleration" if key == "acceleration" else ".effort_velocity",))
        if said:
            return said
        motion = motion_of.get(entry["name"])
        drive = (named.get(motion) or {}).get("drive") or {}
        if key != "acceleration" and isinstance(drive.get(key), (int, float)) and math.isclose(drive[key], value, rel_tol=1e-6):
            return (drive["basis"] if drive.get("basis") in ("source", "estimate") else "estimate",
                    f"the drive of '{motion}' in the CAD record")
        return couple.row_basis(entry["evidence"], ()) or ("estimate", "the contract, no source named")

    def moved(entry: dict) -> tuple:
        bodies, axis = carried(entry["child"].removesuffix(CARRIER)), np.asarray(entry["axis"], float)
        if entry["type"] == "prismatic":
            return sum(links[b]["mass"] for b in bodies), "N", "moved mass", "kg"
        origin, total = np.zeros(3) if entry.get("origin") is None else np.asarray(entry["origin"], float), 0.0
        for b in bodies:
            arm = links[b]["origin_world"] + links[b]["com"] - origin
            arm = arm - (arm @ axis) * axis
            total += float(axis @ links[b]["inertia"] @ axis + links[b]["mass"] * (arm @ arm))
        return total, "N*m", "moved inertia about the axis", "kg*m^2"

    out = {}
    for entry in written:
        if entry["type"] == "fixed" or entry["name"] in locked:
            continue
        limits, orbit, name = entry["limits"], entry.get("orbit"), entry["name"]
        row = {}
        for key in DRIVE_KEYS:
            value = limits.get(key)
            if orbit and (value is not None or key != "effort"):
                how = {"effort": "the torque of the drive / the radius", "velocity": f"2 pi f r, with {ORBIT_ROOM - 1:.0%} room",
                       "acceleration": f"(2 pi f)^2 r, with {ORBIT_ROOM - 1:.0%} room"}[key]
                row[key] = {"value": value, "used": value, "basis": "calculated",
                            "from": f"{how} (orbit of {orbit['radius_m'] * 1000:g} mm at {orbit['frequency_hz']:g} Hz)"}
            elif value is not None:
                basis, how = given(entry, key, value)
                row[key] = {"value": value, "used": value, "basis": basis, "from": how}
            elif key == "effort":
                passive = entry["actuated"] is False
                row[key] = {"value": None, "used": 0.0, "basis": "calculated" if passive else "assumed",
                            "from": "a passive joint has no actuator force" if passive else
                            "nothing gives the force of the drive: URDF effort 0, which a simulator takes as no limit"}
            elif key == "velocity":
                row[key] = {"value": None, "used": NO_LIMIT_VELOCITY, "basis": "assumed",
                            "from": f"nothing gives the speed: URDF velocity {NO_LIMIT_VELOCITY:g}, a no-limit value"}
            else:
                effort = limits.get("effort")
                load, unit, what, per = moved(entry) if effort else (0.0, "", "", "")
                row[key] = {"value": None, "used": effort / load, "basis": "calculated",
                            "from": f"effort {effort:g} {unit} / {what} {load:.3g} {per}, gravity and friction left out"} \
                    if effort and load > 0 and entry["actuated"] is not False else \
                    {"value": None, "used": None, "basis": "assumed",
                     "from": "no force to work it out from: no limit, a played motion reaches full speed at once"}
        out[name] = row
    for entry in written:  # a follower moves as its leader does
        lead, mine = out.get((entry.get("mimic") or {}).get("joint")), out.get(entry["name"])
        for key in DRIVE_KEYS if lead and mine else ():
            scale = 1.0 if key == "effort" else abs(entry["mimic"]["multiplier"])
            theirs, own = lead[key]["used"], entry["limits"].get(key)
            if mine[key]["basis"] in ("assumed", "calculated") or (theirs is not None and math.isclose(own, theirs * scale, rel_tol=1e-6)):
                mine[key] = {**lead[key], "value": own, "used": None if theirs is None else theirs * scale,
                             "from": f"follows {entry['mimic']['joint']}: {lead[key]['from']}"}
    counts = dict.fromkeys(couple.ORDER[::-1], 0)
    for b in [m["basis"] for m in masses.values()] + [v["basis"] for row in out.values() for v in row.values()]:
        counts[b] = counts.get(b, 0) + 1
    return {"bodies": masses, "joints": out, "counts": counts}


def build_plan(inventory_path: Path, plan: Plan, output_dir: Path, *, inventory: dict | None = None,
               source_plan: Plan | None = None, variant: str = "contract", estimate_shells: bool = False,
               history: dict | None = None, faceless_note: str = "", cache: GeometryCache | None = None,
               contract_path: Path | None = None, progress: Callable[[str], None] = lambda _: None,
               questions: list | None = None, stability: dict | None = None, documents: dict | None = None,
               extra_failed: list | None = None, seats: list | None = None,
               seats_path: Path | str | None = None) -> dict:
    started = time.monotonic()
    facts = couple.part_facts(documents or {})
    inventory_path, output_dir = Path(inventory_path), empty_dir(output_dir)
    inventory = inventory if inventory is not None else read_json(inventory_path)
    index = Index(inventory)
    base_plan, grouping_plan = source_plan or plan, plan
    parts = {p["part_id"]: p for p in inventory["parts"]}
    faceless = faceless_leaves(inventory, index)
    cache = cache or geometry_cache(inventory_path, plan.visual)

    def part_of(leaf: str) -> dict:
        return parts[index.occurrences[leaf]["part_id"]]

    up = np.eye(4)
    up[:3, :3] = UP_ROTATIONS[plan.up_axis or "+Z"]
    up_record = {"axis": plan.up_axis or "+Z", "assumed": plan.up_axis is None, "rotation": up.tolist()}
    turn = plan.up_axis not in (None, "+Z")
    if turn:
        plan = _turned(plan, up[:3, :3])
    world = {leaf: np.asarray(index.occurrences[leaf]["world_matrix"], float) for b in plan.bodies.values()
             for leaf in b.leaves}
    centres = {leaf: index.centers.get(leaf, world[leaf][:3, 3]) for leaf in world}
    if turn:
        world = {leaf: up @ matrix for leaf, matrix in world.items()}
        centres = {leaf: up[:3, :3] @ centre for leaf, centre in centres.items()}
    (output_dir / "meshes").mkdir(parents=True)
    pending, assumptions, issues = [], [], list(plan.issues)
    if plan.up_axis is None:
        pending.append("up_axis: unknown; the package assumes the STEP +Z axis points up")
        assumptions.append("up axis +Z: the contract gives no confirmed or inferred up_axis")
    density_used = plan.density_default or DEFAULT_DENSITY
    density_note = len(assumptions)  # where the note on the default density goes, when a part needed it
    assumptions.append("contact and joint friction and restitution are simulator defaults (not asked)")
    pieces_all: list[tuple[set, trimesh.Trimesh]] = []
    bodies_out, links, masses, defaulted = {}, {}, {}, []
    seated, carved = seating.resolve(seats, up[:3, :3]), {}
    capped = over_faces = degenerate = max_hull_vertices = 0
    colors = _palette(len(plan.bodies))

    def method_of(body) -> str:
        return (body.collision or {}).get("method", plan.collision_default)

    def collided(leaf: str, geom) -> bool:
        small = plan.omit_below_extent_m is not None and geom.extent_m < plan.omit_below_extent_m
        return not (leaf in plan.omit or small or geom.mesh is None)

    if any(method_of(body) == "convex_decomposition" for body in plan.bodies.values()):
        progress("meshing parts for convex decomposition")
    decomposed = {part_of(leaf)["part_id"]: part_of(leaf) for body in plan.bodies.values()
                  if method_of(body) == "convex_decomposition" for leaf in body.leaves
                  if collided(leaf, cache.part(part_of(leaf)))}
    cache.decompose(list(decomposed.values()), progress)

    for number, body in enumerate(plan.bodies.values()):
        progress(f"body {number + 1}/{len(plan.bodies)}: {body.name}")
        origin = _body_origin(plan, body.name, centres)
        to_body = np.eye(4)
        to_body[:3, 3] = -origin
        density = body.density or density_used
        rows, visuals, shell_leaves, pieces, shares, hows = [], [], [], [], {}, {}
        method = method_of(body)

        def weigh(mass: float, basis: str, how: str, shares=shares, hows=hows) -> None:
            shares[basis] = shares.get(basis, 0.0) + mass
            hows[how] = hows.get(how, 0.0) + mass

        for leaf in body.leaves:
            part, matrix = part_of(leaf), world[leaf]
            geom = cache.part(part)
            occurrence = index.occurrences[leaf]
            fact = next((facts[k] for k in (occurrence.get(n) for n in ("name", "product_name", "instance_name"))
                         if k in facts), None)
            if geom.mesh is not None:
                visuals.append(_transformed(geom.mesh, to_body @ matrix))
            issues += [f"{leaf}: {text}" for text in geom.issues if "no BREP solid" not in text]
            rho, known, basis, how = couple.leaf_density(fact, geom.volume_m3, body.density, plan.density_default,
                                                         DEFAULT_DENSITY)
            if geom.volume_m3 is not None:
                rotation = matrix[:3, :3]
                rows.append((geom.volume_m3 * rho, rotation @ geom.com_m + matrix[:3, 3],
                             rotation @ (geom.inertia_per_density * rho) @ rotation.T))
                weigh(geom.volume_m3 * rho, basis, how)
            elif geom.mesh is not None and known:  # an open surface with a mass of its own: a uniform box
                placed = _transformed(geom.mesh, matrix)
                rows.append((known, placed.bounds.mean(axis=0), box_inertia(known, placed.extents)))
                weigh(known, basis, how)
            elif geom.mesh is not None:
                shell_leaves.append(leaf)
            if not collided(leaf, geom):
                continue
            found, problems = _leaf_pieces(method, geom, matrix, cache, part)
            pieces += [({leaf}, piece) for piece in found]
            issues += [f"{leaf}: {text}" for text in problems]
        visual = trimesh.util.concatenate(visuals) if visuals else None
        if method == "convex_hull":
            kept = [leaf for leaf in body.leaves
                    if leaf not in plan.omit and cache.part(part_of(leaf)).mesh is not None]
            if kept:
                points = np.vstack([collision.transform(cache.part(part_of(leaf)).mesh.vertices, world[leaf])
                                    for leaf in kept])
                pieces.append((set(body.leaves), collision.hull(points)))
        elif method == "voxel_cuboids":
            placed = visual.copy()
            placed.apply_translation(origin)
            pieces += [(set(body.leaves), piece)
                       for piece in collision.voxel_cuboids(placed, body.collision["pitch_m"])]
        elif method == "primitives":
            pieces += [(set(body.leaves), p) for p in collision.primitives(body.collision["primitives"])]
        drawn = None
        if seated and visual is not None:  # the drawn shape of the body where the pieces are: what room it leaves the items
            drawn = visual.copy()
            drawn.apply_translation(origin)
        pieces, cut = seating.carve(pieces, seated, drawn)
        for key, row in cut.items():
            carved.setdefault(key, []).append({"body": body.name, **row})
        degenerate += sum(1 for _, piece in pieces if piece is None)
        kept_pieces = []
        for leaves, piece in pieces:
            if piece is not None:
                piece, was_capped = collision.cap_vertices(piece, plan.max_hull_vertices)
                capped += was_capped
                over_faces += len(piece.faces) > 64
                max_hull_vertices = max(max_hull_vertices, len(piece.vertices))
                kept_pieces.append((leaves, piece))
        pieces_all += kept_pieces

        estimate_note = None
        if shell_leaves and estimate_shells:
            for leaf in shell_leaves:
                placed = _transformed(cache.part(part_of(leaf)).mesh, world[leaf])
                size = placed.extents
                mass = float(np.prod(np.maximum(size, 1e-4)) * density * SHELL_FILL)
                rows.append((mass, placed.bounds.mean(axis=0), box_inertia(mass, size)))
                weigh(mass, "assumed", f"open surfaces: bounding box x density x {SHELL_FILL}")
            estimate_note = (f"{len(shell_leaves)} open-shell leaves: mass = bounding box x density x "
                             f"{SHELL_FILL}")
            assumptions.append(f"body {body.name}: {estimate_note}")
        elif shell_leaves:
            issues.append(f"body {body.name}: {len(shell_leaves)} leaves have no closed volume; their mass "
                          "is not counted (set defaults.open_shell_mass='estimate' or give the body mass_kg)")
        combined = combine_inertials(rows)
        if body.mass_kg and combined is None:
            size = visual.extents if visual is not None else np.full(3, 0.01)
            centre = np.zeros(3) if visual is None else visual.bounds.mean(0) + origin
            combined = (body.mass_kg, centre, box_inertia(body.mass_kg, size))
            assumptions.append(f"body {body.name}: inertia of a uniform box with the given mass")
        elif body.mass_kg:
            combined = (body.mass_kg, combined[1], combined[2] * (body.mass_kg / combined[0]))
        if combined is None or not valid_inertia(combined[2]):
            raise ContractError([f"body {body.name}: mass unresolved (no closed volume); give mass_kg or set "
                                 "defaults.open_shell_mass='estimate'"])
        mass, com_world, inertia = combined
        defaulted += [body.name] if shares.get("assumed") and not body.mass_kg else []
        if body.mass_kg:
            basis, how = couple.row_basis(body.evidence, (".mass_kg",)) or ("estimate", "the contract, no source named")
            masses[body.name] = {"mass_kg": mass, "basis": basis, "from": f"the mass the contract gives the body: {how}"}
        else:
            said = sorted(hows.items(), key=lambda kv: -kv[1])
            masses[body.name] = {"mass_kg": mass, "basis": couple.weakest(shares),
                                 "from": "; ".join(f"{kg:.3g} kg: {how}" for how, kg in said[:3])
                                 + (f"; and {len(said) - 3} more" if len(said) > 3 else "")}
        visual_name = None
        if visual is not None:
            visual_name = f"meshes/{body.name}_visual.stl"
            visual.export(output_dir / visual_name)
        collision_names = []
        for i, (_, piece) in enumerate(kept_pieces):
            collision_names.append(f"meshes/{body.name}_c{i:03d}.obj")
            _transformed(piece, to_body).export(output_dir / collision_names[-1], digits=12)
        links[body.name] = {"name": body.name, "mass": mass, "com": com_world - origin, "inertia": inertia,
                            "visual": visual_name, "collisions": collision_names, "rgba": colors[number],
                            "origin_world": origin}
        bodies_out[body.name] = {
            "leaves": len(body.leaves), "default": body.default, "detachable": body.detachable,
            "leaf_names": sorted({index.occurrences[leaf]["name"] or "?" for leaf in body.leaves})[:12],
            "status": body.status, "evidence": body.evidence, "frame_origin_world_m": origin.tolist(),
            "mass_kg": mass, "com_world_m": com_world.tolist(), "inertia_kg_m2": inertia.tolist(),
            "density_kg_m3": density,
            "density_assumed": bool(shares.get("assumed")) and not body.mass_kg,
            "visual_triangles": 0 if visual is None else len(visual.faces), "collision_method": method,
            "collision_pieces": len(kept_pieces),
            "collision_triangles": int(sum(len(p.faces) for _, p in kept_pieces)),
            "open_shell_leaves": len(shell_leaves), "mass_note": estimate_note, "rgba": list(colors[number])}

    progress("functional_space_checks")
    space_results = spaces.check_all(plan.spaces, pieces_all)
    seat_results = seating.check(seated, pieces_all, plan.leaf_body(), carved)
    if carved:
        cut = [row for rows in carved.values() for row in rows]
        assumptions.append(
            f"seats {_listed(sorted(carved))}: {sum(row['pieces'] for row in cut)} collision pieces reached up to "
            f"{max(row['depth_m'] for row in cut) * 1000:.2f} mm into the place of an item that stands there (convex "
            f"pieces bridge the drawn shape); they are cut back to {seating.MARGIN_M * 1000:g} mm from the item, so the "
            "collision shape there is not the convex decomposition (seats in report.json)")
    if defaulted:
        assumptions.insert(density_note, f"density {DEFAULT_DENSITY} kg/m^3 (aluminium) for parts without a mass, a "
                           f"material or a density of their own (in {_listed(sorted(set(defaulted)))})")
    articulations = _articulations(plan)
    scene = {"schema": "scene.v1", "frame": FRAME, "up_axis": up_record, "articulations": []}
    locked, no_velocity, no_effort = set(), [], []
    drives_known = any(j.actuated is not None or j.type == "orbit" for j in plan.joints)
    written, orbits = [], []  # the joints as the URDFs have them (an orbit is two slides), and the orbits
    for art in articulations:
        joints, carriers = [], []
        for joint in (j for j in plan.joints if j.child in art["bodies"]):
            xyz = links[joint.child]["origin_world"] - links[joint.parent]["origin_world"]
            shared = {"status": joint.status, "evidence": joint.evidence, "origin": joint.origin}
            if joint.type == "orbit":
                mid, light = joint.child + CARRIER, max(0.001, 0.01 * links[joint.child]["mass"])
                links[mid] = {"name": mid, "mass": light, "com": np.zeros(3), "visual": None, "collisions": [],
                              "inertia": box_inertia(light, np.full(3, 0.01)), "origin_world": links[joint.child]["origin_world"]}
                carriers.append(mid)
                u, v = orbit_joints(joint, mid)
                joints += [{**u, **shared, "xyz": xyz, "origin": None}, {**v, **shared, "xyz": np.zeros(3), "origin": None}]
                orbits.append({"name": joint.name, "body": joint.child, "joints": [u["name"], v["name"]],
                               "normal": joint.axis.tolist(), **joint.orbit})
                assumptions.append(f"orbit {joint.name}: two slides in series carry '{joint.child}' round its circle; the "
                                   f"link between them, '{mid}' ({light:.3g} kg), is not a part of the device")
                continue
            joints.append({"name": joint.name, "type": joint.type, "parent": joint.parent, "child": joint.child,
                           "xyz": xyz, "axis": joint.axis, "limits": joint.limits, "home": joint.home, "actuated": joint.actuated, **shared,
                           **({"mimic": joint.mimic} if joint.mimic else {})})
        for entry in joints:
            name, limits = entry["name"], entry["limits"]
            if locked_pending(entry):
                locked.add(name)
                pending.append(f"joint {name}: limits unknown, written as a fixed joint")
            unknown = [k for k in ("effort", "velocity") if entry["type"] != "fixed" and limits.get(k) is None
                       and not (k == "effort" and entry["actuated"] is False)]
            if unknown and name in locked:
                pending.append(f"joint {name}: {'/'.join(unknown)} unknown (not written: fixed joint)")
            elif unknown:
                words = {"effort": "effort 0", "velocity": f"velocity {NO_LIMIT_VELOCITY:g} (no limit)"}
                pending.append(f"joint {name}: {'/'.join(unknown)} unknown, written as "
                               + " and ".join(words[k] for k in unknown))
                no_velocity += [name] if "velocity" in unknown else []
                no_effort += [name] if "effort" in unknown else []
        for entry in joints:
            if entry.get("mimic") and entry["mimic"]["joint"] in locked and entry["name"] not in locked:
                pending.append(f"joint {entry['name']}: its leader {entry['mimic']['joint']} is locked (limits unknown), "
                               "so it is written without the coupling")
                del entry["mimic"]
        written += joints
        urdf_name = f"{art['root']}.urdf"
        write_urdf(output_dir / urdf_name, art["root"], [links[name] for name in [*art["bodies"], *carriers]], joints)
        followers = {j["name"]: j["mimic"] for j in joints if j.get("mimic")}
        scene["articulations"].append({
            "name": art["root"], "urdf": urdf_name, "fixed_base": art["fixed_base"],
            "pose_m": np.eye(4).tolist(), "bodies": art["bodies"], "joints": [j["name"] for j in joints],
            "locked_pending": [j["name"] for j in joints if j["name"] in locked],
            **({"carriers": carriers} if carriers else {}), **({"mimic": followers} if followers else {}),
            **({key: [j["name"] for j in joints if j["type"] != "fixed" and j["actuated"] is value]
                for key, value in (("actuated", True), ("passive", False))} if drives_known else {})})
    if no_velocity:
        assumptions.append(f"{_joints_without(no_velocity, 'velocity')}: URDF velocity "
                           f"{NO_LIMIT_VELOCITY:g} is a no-limit value for simulators, not hardware data "
                           "(0 would stop the joint in Isaac Sim)")
    if no_effort:
        assumptions.append(f"{_joints_without(no_effort, 'effort')}: URDF effort 0, not hardware data")
    dynamics = _dynamics(plan, written, locked, links, masses, documents)
    driven = [j for j in written if j["type"] != "fixed" and j["name"] not in locked and j["actuated"] is not False]
    scene["drives"] = {j["name"]: {"actuated": j["actuated"], **{k: j["limits"].get(k) for k in DRIVE_KEYS[:2]},
                                   "acceleration": dynamics["joints"][j["name"]]["acceleration"]["used"],
                                   **{k: j[k] for k in ("mimic", "orbit") if j.get(k)}} for j in driven}
    if orbits:
        scene["orbits"] = orbits
    worked = [j["name"] for j in driven if j["limits"].get("acceleration") is None
              and scene["drives"][j["name"]]["acceleration"] is not None]
    no_acceleration = [j["name"] for j in driven if scene["drives"][j["name"]]["acceleration"] is None]
    if worked and plan.motions:
        assumptions.append(f"{_joints_without(worked, 'acceleration')}: the limit is worked out as effort / moved "
                           "mass (or inertia about the axis), the most the drive could give (not hardware data)")
    if no_acceleration and plan.motions:
        assumptions.append(f"{_joints_without(no_acceleration, 'acceleration')}: no acceleration limit, a "
                           "played motion reaches full speed at once (not hardware data)")
    if plan.motions:
        scene["motions"] = plan.motions
    write_json(output_dir / "scene.json", scene)
    write_json(output_dir / "grouping.json",
               to_grouping(grouping_plan, index, Path(inventory["source"]["path"]).name))

    faceless_planned = {leaf for body in base_plan.bodies.values() for leaf in body.leaves} & faceless
    if faceless_planned:
        issues.append(f"{len(faceless_planned)} leaves have no faces (curves or points only) and add nothing"
                      + faceless_note)
    used_parts = {index.occurrences[leaf]["part_id"] for body in plan.bodies.values() for leaf in body.leaves}
    fallbacks = {part_id: info for part_id, info in cache.fallbacks.items() if part_id in used_parts}
    total_pieces = sum(b["collision_pieces"] for b in bodies_out.values())
    budget = plan.budget.get("max_collision_elements")
    checks_failed = [r["name"] for r in space_results if not r["passed"]] + list(extra_failed or [])
    checks_failed += [f"seat {r['id']}: {r['body']} reaches {r['depth_m'] * 1000:.2f} mm into the place of the item"
                      .replace("'", "") for r in seat_results if not r["passed"]]
    if budget and total_pieces > budget:
        checks_failed.append(f"collision budget {total_pieces} > {budget}")

    def total(key: str):
        return sum(b[key] for b in bodies_out.values())

    counts = {
        "leaf_occurrences": len(index.leaves),
        "part_definitions": len({index.occurrences[leaf]["part_id"] for leaf in index.leaves}),
        "leaves_used": total("leaves"), "excluded_leaves": len(plan.excluded),
        "leaves_without_faces": len(faceless_planned), "bodies": len(plan.bodies),
        "articulations": len(articulations),
        "moving_joints": sum(1 for j in written if j["type"] != "fixed"),
        "fixed_joints": sum(1 for j in written if j["type"] == "fixed"),
        "locked_pending_joints": len(locked),
        "visual_triangles": total("visual_triangles"), "collision_pieces": total_pieces,
        "collision_triangles": total("collision_triangles"), "hulls_capped": capped,
        "max_hull_vertices": max_hull_vertices, "hulls_over_64_triangles": over_faces,
        "degenerate_pieces_dropped": degenerate, "total_mass_kg": total("mass_kg"),
        "open_shell_leaves": total("open_shell_leaves"), "parts_meshed_face_by_face": len(fallbacks),
        "faces_skipped": sum(f["faces_skipped"] for f in fallbacks.values()),
    }
    decomposition = None
    if decomposed:
        runs = [cache.decomposition(decomposed[part_id]) for part_id in sorted(decomposed)]
        solids = [record for run in runs for record in run.records]
        wall = sum(cache.batch_seconds[batch] for batch in {run.batch for run in runs})
        decomposition = {**coacd_settings(), "timeout_s": cache.decompose_timeout, "workers": cache.workers,
                         "part_definitions": len(runs), "solids": len(solids),
                         "fallbacks": sum(r["fallback"] is not None for r in solids),
                         "seconds": round(sum(r["seconds"] for r in solids), 3),
                         "cpu_seconds": round(sum(r["cpu_seconds"] or 0 for r in solids), 3),
                         "wall_seconds": round(wall, 3), "cached": sum(r["cached"] for r in solids),
                         "cache_dir": str(cache.cache_dir) if cache.cache_dir else None, "per_solid": solids}
    inputs = {"inventory": inventory_path, **({"contract": contract_path} if contract_path else {}),
              **({"seats": seats_path} if seats_path else {})}
    report = {
        "schema": "rigid_report.v1", "variant": variant, "package": output_dir.name,
        "isaac_runtime_tested": False, "checks_passed": not checks_failed, "checks_failed": checks_failed,
        "counts": counts, "up_axis": up_record, "bodies": bodies_out,
        "joints": [{"name": j["name"], "type": j["type"], "parent": j["parent"], "child": j["child"],
                    "axis": None if j["axis"] is None else np.asarray(j["axis"], float).tolist(),
                    "origin_m": None if j["origin"] is None else j["origin"].tolist(), "limits": j["limits"],
                    "home": j["home"], "actuated": j["actuated"], "status": j["status"], "evidence": j["evidence"],
                    "locked_pending": j["name"] in locked, "urdf_type": "fixed" if j["name"] in locked else j["type"],
                    **{k: j[k] for k in ("mimic", "orbit") if j.get(k)}}
                   for j in written],
        **({"orbits": orbits} if orbits else {}), "dynamics": dynamics,
        "functional_spaces": space_results, "seats": seat_results, "pending": pending, "assumptions": assumptions,
        "issues": issues[:200], "issue_count": len(issues), "questions": questions,
        "stability": stability,
        **({"splits": inventory["splits"], "split_from": inventory.get("split_from")}
           if inventory.get("splits") else {}),
        "contract": {**plan_summary(base_plan), "history": history},
        "tessellation": cache.settings(), "convex_decomposition": decomposition,
        "build_seconds": round(time.monotonic() - started, 3), "provenance": provenance(inputs),
    }
    write_json(output_dir / "report.json", report)
    written = [p for p in sorted(output_dir.rglob("*")) if p.is_file()]
    with ThreadPoolExecutor() as pool:
        digests = list(pool.map(sha256_file, written))
    files = [{"path": p.relative_to(output_dir).as_posix(), "bytes": p.stat().st_size, "sha256": digest}
             for p, digest in zip(written, digests, strict=True)]
    write_json(output_dir / "manifest.json", {"schema": "manifest.v1", "files": files,
                                              "bytes": sum(f["bytes"] for f in files)})
    return {"variant": variant, "package_dir": str(output_dir),
            "report_path": str(output_dir / "report.json"), "checks_passed": not checks_failed,
            "checks_failed": checks_failed, "counts": counts, "pending": len(pending),
            "isaac_runtime_tested": False}


def geometry_cache(inventory_path: Path, visual: dict | None) -> GeometryCache:
    settings = {key: (visual or {}).get(key, default) for key, default in VISUAL_DEFAULTS.items()}
    return GeometryCache(Path(inventory_path).parent / "shapes", **settings)


def run_job(params: dict, progress: Callable[[str], None]) -> dict:
    contract_path = Path(params["contract_path"])
    doc = read_json(contract_path)
    seats = seating.read(params.get("seats_path"))
    cache = geometry_cache(Path(params["inventory_path"]), doc.get("visual"))
    try:
        result = build_package(Path(params["inventory_path"]), doc, Path(params["output_dir"]) / "contract",
                               cache=cache, contract_path=contract_path, progress=progress,
                               documents=couple.read(contract_path, params.get("documents_path")), view=bool(params.get("view")),
                               seats=seats, seats_path=params.get("seats_path"))
    finally:
        cache.close()
    if params.get("review", True):
        from .review import render_package

        progress("review_page")
        extras = {k: params[k] for k in ("interview_dir", "revisions_path", "compare_inventory_path") if params.get(k)}
        result["review_path"] = render_package(Path(result["package_dir"]), extras={
            **extras, "inventory_path": params["inventory_path"]} if extras else None)
    if not result["checks_passed"]:
        raise ContractError([f"package written to {result['package_dir']} but checks failed: "
                             f"{result['checks_failed']}; see report.json and the review page"])
    return {"contract": result}
