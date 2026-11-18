"""Bodies that would not stay as drawn: open-surface parts, bodies touching nothing, free bodies not held up."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError

from .contract import UP_ROTATIONS, Plan
from .select import Index

TOUCH_M = 0.0005
CONTACT_M = 0.001
FACING_UP = 0.5
SAMPLES = 20000


def _boxes(index: Index, leaves) -> tuple[np.ndarray, np.ndarray]:
    found = [index.occurrences[leaf]["bbox_world_m"] for leaf in leaves]
    found = [b for b in found if b and max(abs(v) for v in b["min"] + b["max"]) < 1e99]
    if not found:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.array([b["min"] for b in found], float), np.array([b["max"] for b in found], float)


def _touching(low, high, others_low, others_high, gap: float) -> bool:
    if not len(low) or not len(others_low):
        return False
    hit = np.all(low[:, None, :] <= others_high[None, :, :] + gap, 2) & \
        np.all(high[:, None, :] >= others_low[None, :, :] - gap, 2)
    return bool(hit.any())


def _placed(cache, part: dict, matrix) -> tuple[trimesh.Trimesh | None, float, np.ndarray | None]:
    geom = cache.part(part)
    if geom.mesh is None:
        return None, 0.0, None
    world = np.asarray(matrix, float)
    mesh = geom.mesh.copy()
    mesh.apply_transform(world)
    com = None if geom.com_m is None else world[:3, :3] @ geom.com_m + world[:3, 3]
    return mesh, float(geom.volume_m3 or 0.0), com


def _samples(meshes: list[trimesh.Trimesh], spacing: float) -> np.ndarray:
    points = []
    for mesh in meshes:
        steps = np.clip(np.ceil(np.sqrt(mesh.area_faces) / spacing).astype(int), 1, 40)
        for k in np.unique(steps):
            grid = np.array([(i, j, k - i - j) for i in range(k + 1) for j in range(k + 1 - i)], float) / k
            points.append(np.einsum("pk,nkd->npd", grid, mesh.triangles[steps == k]).reshape(-1, 3))
    points = np.vstack(points) if points else np.zeros((0, 3))
    if len(points) > SAMPLES:
        points = points[np.linspace(0, len(points) - 1, SAMPLES).astype(int)]
    return points


def _held(points: np.ndarray, com: np.ndarray, up: np.ndarray, margin: float) -> bool:
    side = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    side /= np.linalg.norm(side)
    other = np.cross(up, side)
    flat, centre = points @ np.c_[side, other], np.array([com @ side, com @ other])
    try:
        hull = ConvexHull(flat)
        return bool(np.all(hull.equations[:, :2] @ centre + hull.equations[:, 2] <= margin))
    except (QhullError, ValueError):
        mean = flat.mean(0)
        axis = np.linalg.svd(flat - mean, full_matrices=False)[2][0]
        along = (flat - mean) @ axis
        t = np.clip((centre - mean) @ axis, along.min(), along.max())
        return float(np.linalg.norm(mean + t * axis - centre)) <= margin


def _unsupported(index: Index, parts: dict, plan: Plan, body, cache, up: np.ndarray) -> str | None:
    own = [leaf for leaf in body.leaves if index.occurrences[leaf]["bbox_world_m"]]
    low, high = _boxes(index, own)
    if not len(low):
        return None
    lo, hi = low.min(0) - CONTACT_M, high.max(0) + CONTACT_M
    others = []
    for leaf in plan.leaf_body():
        box = index.occurrences[leaf]["bbox_world_m"]
        if leaf in body.leaves or not box:
            continue
        if np.all(np.asarray(box["min"]) <= hi) and np.all(np.asarray(box["max"]) >= lo):
            others.append(leaf)
    if not others:
        return "it touches nothing"
    meshes, volumes, centres = [], [], []
    for leaf in own:
        mesh, volume, com = _placed(cache, parts[index.occurrences[leaf]["part_id"]],
                                    index.occurrences[leaf]["world_matrix"])
        if mesh is not None:
            meshes.append(mesh)
            volumes.append(volume)
            centres.append(com if com is not None else mesh.bounds.mean(0))
    near = [m for m in (_placed(cache, parts[index.occurrences[leaf]["part_id"]],
                                index.occurrences[leaf]["world_matrix"])[0] for leaf in others) if m is not None]
    if not meshes or not near:
        return None
    weights = np.asarray(volumes) if sum(volumes) > 0 else np.ones(len(centres))
    com = np.average(np.asarray(centres), axis=0, weights=weights)
    extent = float(np.linalg.norm(high.max(0) - low.min(0)))
    points = _samples(meshes, min(max(extent / 40, CONTACT_M), 0.01))
    support = trimesh.util.concatenate(near)
    closest, distance, triangle = trimesh.proximity.closest_point(support, points)
    facing = np.abs(support.face_normals[triangle] @ up) >= FACING_UP
    below = (closest - points) @ up <= CONTACT_M
    contacts = points[(distance <= CONTACT_M) & facing & below]
    if not len(contacts):
        return "nothing under it"
    if not _held(contacts, com, up, max(CONTACT_M, 0.02 * extent)):
        return "only one side rests on something"
    return None


def findings(inventory: dict, plan: Plan, cache=None) -> dict:
    """The support check needs the up axis and a cache; `checked` lists what was checked."""
    index = Index(inventory)
    parts = {p["part_id"]: p for p in inventory["parts"]}
    broken = {}
    for body in plan.bodies.values():
        found = [leaf for leaf in body.leaves
                 if ((parts.get(index.occurrences[leaf]["part_id"]) or {}).get("counts") or {}).get("solids") == 0]
        if found:
            broken[body.name] = found
    children = {j.child for j in plan.joints}
    free = [b for b in plan.bodies.values() if b.detachable and b.name not in children]
    floating = []
    if len(plan.bodies) > 1:
        for body in plan.bodies.values():
            if body.default or body.name in {b.name for b in free}:
                continue
            low, high = _boxes(index, body.leaves)
            rest = [leaf for name, other in plan.bodies.items() if name != body.name for leaf in other.leaves]
            if len(low) and not _touching(low, high, *_boxes(index, rest), TOUCH_M):
                floating.append(body.name)
    unsupported, checked = {}, ["broken", "floating"]
    if plan.up_axis and cache is not None and free:
        up = UP_ROTATIONS[plan.up_axis].T @ np.array([0.0, 0.0, 1.0])
        for body in free:
            reason = _unsupported(index, parts, plan, body, cache, up)
            if reason:
                unsupported[body.name] = reason
        checked.append("support")
    return {"broken": broken, "floating": floating, "unsupported": unsupported, "checked": checked,
            "up_axis": plan.up_axis}
