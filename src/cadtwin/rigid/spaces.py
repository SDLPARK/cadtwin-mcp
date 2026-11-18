"""Functional-space checks of a package."""

from __future__ import annotations

import math

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

from .collision import axis_frame

INSIDE = 1e-7  # as collision.inside
SLACK = 1e-9


class Pieces:
    """Collision pieces with their bounds and hull planes, kept for all the checks of one package."""

    def __init__(self, pieces: list[tuple[set, trimesh.Trimesh]]):
        self.leaves = [leaves for leaves, _ in pieces]
        self.meshes = [mesh for _, mesh in pieces]
        bounds = np.array([mesh.bounds for mesh in self.meshes], float).reshape(-1, 2, 3)
        self.low, self.high = bounds[:, 0], bounds[:, 1]
        self._planes: dict[int, np.ndarray] = {}

    def of(self, leaves: set) -> np.ndarray:
        return np.array([i for i, own in enumerate(self.leaves) if own & leaves], int)

    def inside(self, i: int, points: np.ndarray) -> np.ndarray:
        if i not in self._planes:
            self._planes[i] = ConvexHull(self.meshes[i].vertices).equations
        planes = self._planes[i]
        return np.all(points @ planes[:, :3].T + planes[:, 3] <= INSIDE, axis=1)

    def box_distance(self, index: np.ndarray, points: np.ndarray) -> np.ndarray:
        """(pieces, points): no point of a piece is nearer than its bounding box."""
        gap = np.maximum(np.maximum(self.low[index, None] - points, points - self.high[index, None]), 0.0)
        return np.linalg.norm(gap, axis=2)


def probe_points(spec: dict) -> np.ndarray:
    if "points_m" in spec:
        points = np.asarray(spec["points_m"], float).reshape(-1, 3)
    else:
        shape = spec["shape"]
        kind = shape["shape"]
        if kind == "box":
            low, high = np.asarray(shape["min_m"], float), np.asarray(shape["max_m"], float)
            centre, half = (low + high) / 2, (high - low) / 2 * 0.9
            axis = np.linspace(-1, 1, 5)
            points = np.array([centre + half * (x, y, z) for x in axis for y in axis for z in axis])
        elif kind == "cylinder":
            frame = axis_frame(shape["center_m"], shape["axis"])
            radius, length = shape["radius_m"] * 0.9, shape["length_m"] * 0.9
            heights = np.linspace(-length / 2, length / 2, 5)
            local = [[0.0, 0.0, z] for z in heights]
            for r in (radius * 0.5, radius):
                for t in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                    local += [[r * math.cos(t), r * math.sin(t), z] for z in heights]
            points = np.asarray(local) @ frame[:3, :3].T + frame[:3, 3]
        elif kind == "disk":
            frame = axis_frame(shape["center_m"], shape["normal"])
            local = [[0.0, 0.0, 0.0]]
            for r in np.linspace(shape["radius_m"] / 3, shape["radius_m"], 3):
                local += [[r * math.cos(t), r * math.sin(t), 0.0]
                          for t in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
            points = np.asarray(local) @ frame[:3, :3].T + frame[:3, 3]
        else:
            raise ValueError(f"unknown probe shape: {kind}")
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("probe points must be finite and non-empty")
    return points


def check(space: dict, pieces: Pieces | list[tuple[set, trimesh.Trimesh]]) -> dict:
    """A support space measures a piece only for the probes its bounding box is not farther from than the
    distance already found, nearest boxes first; the result is that of measuring every piece."""
    pieces = pieces if isinstance(pieces, Pieces) else Pieces(pieces)
    points = probe_points(space)
    relevant = pieces.of(space["leaves"])
    result = {"name": space["name"], "kind": space["kind"], "body": space.get("body"),
              "probes": int(len(points)), "pieces_checked": len(relevant), "basis": space.get("basis"),
              "points_m": np.round(points, 6).tolist()}
    if space["kind"] == "void":
        blocked = np.zeros(len(points), bool)
        for i in relevant:
            blocked |= pieces.inside(i, points)
        result.update(blocked=int(blocked.sum()), blocked_indices=np.flatnonzero(blocked).tolist(),
                      passed=not blocked.any())
    else:
        tolerance = space.get("tolerance_m", 0.001)
        distance = np.full(len(points), np.inf)
        for i in relevant:
            distance[pieces.inside(i, points)] = 0.0
        nearest = np.concatenate([pieces.box_distance(relevant[k:k + 2048], points).min(axis=1)
                                  for k in range(0, len(relevant), 2048)]) if len(relevant) else np.array([])
        for k in np.argsort(nearest, kind="stable"):
            if nearest[k] > distance.max() + SLACK:
                break
            mask = pieces.box_distance(relevant[k:k + 1], points)[0] <= distance + SLACK
            if mask.any():
                _, d, _ = trimesh.proximity.closest_point(pieces.meshes[relevant[k]], points[mask])
                distance[mask] = np.minimum(distance[mask], d)
        unsupported = distance > tolerance
        result.update(unsupported=int(unsupported.sum()), tolerance_m=tolerance,
                      unsupported_indices=np.flatnonzero(unsupported).tolist(),
                      max_distance_m=float(distance.max()) if np.isfinite(distance).all() else None,
                      passed=not unsupported.any())
    return result


def check_all(spaces: list[dict], pieces: list[tuple[set, trimesh.Trimesh]]) -> list[dict]:
    prepared = Pieces(pieces)
    return [check(space, prepared) for space in spaces]
