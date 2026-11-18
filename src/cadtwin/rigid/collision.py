"""Convex collision pieces: hulls, boxes, voxel cuboids and declared primitives."""

from __future__ import annotations

import math

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError

METHODS = ("convex_decomposition", "convex_hull_per_solid", "convex_hull_per_leaf", "convex_hull", "box",
           "voxel_cuboids", "primitives", "none")


def transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def corners(low, high) -> list:
    return [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]


def hull(points) -> trimesh.Trimesh | None:
    points = np.unique(np.round(np.asarray(points, float), 9), axis=0)
    if len(points) < 4 or np.linalg.matrix_rank(points - points.mean(0), tol=1e-9) < 3:
        return None
    try:
        qhull = ConvexHull(points)
    except QhullError:
        return None
    faces = qhull.simplices.copy()
    ends = points[faces]
    normals = np.cross(ends[:, 1] - ends[:, 0], ends[:, 2] - ends[:, 0])
    inward = np.einsum("ij,ij->i", normals, qhull.equations[:, :3]) < 0
    faces[inward] = faces[inward, ::-1]
    mesh = trimesh.Trimesh(points, faces, process=False)
    mesh.remove_unreferenced_vertices()
    return mesh if mesh.volume > 0 else None


BOX_FACES = ((0, 2, 6), (6, 4, 0), (0, 4, 5), (5, 1, 0), (4, 6, 5), (5, 6, 7),
             (3, 2, 0), (0, 1, 3), (3, 6, 2), (7, 6, 3), (1, 5, 3), (3, 5, 7))


def box(low, high) -> trimesh.Trimesh:
    """The mesh hull(corners(low, high)) gives for low < high, without the hull computation."""
    return trimesh.Trimesh(np.round(np.array(corners(low, high), float), 9), BOX_FACES, process=False)


def _fibonacci_directions(count: int) -> np.ndarray:
    index = np.arange(count) + 0.5
    polar = np.arccos(1 - 2 * index / count)
    azimuth = math.pi * (1 + 5**0.5) * index
    return np.column_stack([np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)])


def cap_vertices(mesh: trimesh.Trimesh, cap: int | None) -> tuple[trimesh.Trimesh, bool]:
    if not cap or len(mesh.vertices) <= cap:
        return mesh, False
    for count in range(cap, 3, -1):
        support = np.unique(np.argmax(mesh.vertices @ _fibonacci_directions(count).T, axis=0))
        reduced = hull(mesh.vertices[support])
        if reduced is not None and len(reduced.vertices) <= cap:
            return reduced, True
    return mesh, False


def oriented_box(local_mesh: trimesh.Trimesh, world: np.ndarray) -> trimesh.Trimesh:
    low, high = local_mesh.bounds
    pad = np.where(high - low < 5e-5, 2.5e-5, 0.0)
    return hull(transform(np.array(corners(low - pad, high + pad)), world))


def voxel_cuboids(mesh: trimesh.Trimesh, pitch: float) -> list[trimesh.Trimesh]:
    grid = mesh.voxelized(pitch).fill()
    occupied = grid.matrix.copy()
    cells, pieces, at = occupied.reshape(-1), [], 0
    while cells.size:
        at += int(cells[at:].argmax())
        if not cells[at]:
            break
        x, y, z = np.unravel_index(at, occupied.shape)
        z1 = z + 1
        while z1 < occupied.shape[2] and occupied[x, y, z1]:
            z1 += 1
        y1 = y + 1
        while y1 < occupied.shape[1] and occupied[x, y1, z:z1].all():
            y1 += 1
        x1 = x + 1
        while x1 < occupied.shape[0] and occupied[x1, y:y1, z:z1].all():
            x1 += 1
        occupied[x:x1, y:y1, z:z1] = False
        low = grid.indices_to_points(np.array([[x, y, z]]))[0] - pitch / 2
        high = grid.indices_to_points(np.array([[x1 - 1, y1 - 1, z1 - 1]]))[0] + pitch / 2
        pieces.append(box(low, high))
    return pieces


def _diagonal(points) -> float:
    return float(np.linalg.norm(np.ptp(np.asarray(points, float).reshape(-1, 3), axis=0)))


def _convex(points, size: float) -> trimesh.Trimesh | None:
    points = np.asarray(points, float)
    if not size > 0:
        return None
    _, first = np.unique(np.round(points / (size * 1e-8)), axis=0, return_index=True)
    points = points[np.sort(first)]
    if len(points) < 4 or np.linalg.matrix_rank(points - points.mean(0), tol=size * 1e-7) < 3:
        return None
    return trimesh.convex.convex_hull(points)


def _clip(mesh, normal, offset, size):
    if mesh is None:
        return None
    tolerance = size * 1e-11
    distance = mesh.vertices @ np.asarray(normal) - offset
    if np.all(distance <= tolerance):
        return mesh
    if np.all(distance >= -tolerance):
        return None
    a, b = mesh.edges_unique.T
    crossing = ((distance[a] < -tolerance) & (distance[b] > tolerance)) | \
        ((distance[a] > tolerance) & (distance[b] < -tolerance))
    a, b = a[crossing], b[crossing]
    t = (distance[a] / (distance[a] - distance[b]))[:, None]
    cuts = mesh.vertices[a] + t * (mesh.vertices[b] - mesh.vertices[a])
    return _convex(np.vstack((mesh.vertices[distance <= tolerance], cuts)), size)


def _difference(stock, cutter):
    size = _diagonal(np.vstack((stock.bounds, cutter.bounds)))
    if np.any(np.maximum(stock.bounds[0], cutter.bounds[0])
              >= np.minimum(stock.bounds[1], cutter.bounds[1]) - size * 1e-8):
        return [stock]
    equations = ConvexHull(cutter.vertices).equations
    _, first = np.unique(np.round(equations / [1, 1, 1, size] * 1e9), axis=0, return_index=True)
    pieces = []
    for equation in equations[first]:
        outside = _clip(stock, -equation[:3], equation[3], size)
        if outside is not None and outside.volume > size**3 * 1e-13:
            pieces.append(outside)
        stock = _clip(stock, equation[:3], -equation[3], size)
        if stock is None:
            break
    return _merge(pieces, size)


def _merge(pieces, size):
    pieces = list(pieces)
    while (found := _mergeable(pieces, size)) is not None:
        i, j, joined = found
        pieces[i] = joined
        pieces.pop(j)
    return pieces


def _mergeable(pieces, size):
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            if np.any(np.maximum(pieces[i].bounds[0], pieces[j].bounds[0])
                      > np.minimum(pieces[i].bounds[1], pieces[j].bounds[1]) + size * 1e-9):
                continue
            joined = _convex(np.vstack((pieces[i].vertices, pieces[j].vertices)), size)
            total = pieces[i].volume + pieces[j].volume
            if joined is not None and abs(joined.volume - total) <= max(size**3 * 1e-11, total * 1e-8):
                return i, j, joined
    return None


def axis_frame(center, axis) -> np.ndarray:
    z = np.asarray(axis, float)
    z = z / np.linalg.norm(z)
    helper = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    matrix[:3, 3] = center
    return matrix


def _ring(radius, z, sections, start=0.0, stop=2 * math.pi):
    return [[radius * math.cos(t), radius * math.sin(t), z] for t in np.linspace(start, stop, sections + 1)]


def _hull_of(points) -> trimesh.Trimesh | None:
    return _convex(points, _diagonal(points))


def _solids(spec: dict) -> list[trimesh.Trimesh]:
    shape = spec["shape"]
    if shape == "box":
        return [_hull_of(corners(spec["min_m"], spec["max_m"]))]
    if shape == "convex":
        return [_hull_of(spec["points_m"])]
    if shape in ("cylinder", "tube"):
        length = spec["length_m"]
        if shape == "cylinder":
            sections = spec.get("sections", 32)
            local = [_hull_of(_ring(spec["radius_m"], -length / 2, sections)
                              + _ring(spec["radius_m"], length / 2, sections))]
        else:
            edges = np.linspace(0, 2 * math.pi, spec.get("sectors", 12) + 1)
            local = [_hull_of([p for z in (-length / 2, length / 2)
                               for p in _ring(spec["inner_radius_m"], z, 1, a, b)
                               + _ring(spec["outer_radius_m"], z, 2, a, b)])
                     for a, b in zip(edges[:-1], edges[1:], strict=True)]
        frame = axis_frame(spec["center_m"], spec["axis"])
        return [piece.copy().apply_transform(frame) for piece in local if piece is not None]
    if shape == "difference":
        pieces, cutters = _solids(spec["stock"]), _solids(spec["cutter"])
        if any(piece is None for piece in pieces + cutters):
            return [None]
        for cutter in cutters:
            pieces = [left for piece in pieces for left in _difference(piece, cutter)]
        return pieces
    raise ValueError(f"unknown primitive shape: {shape}")


def primitives(specs: list[dict]) -> list[trimesh.Trimesh]:
    pieces = []
    for spec in specs:
        for piece in _solids(spec):
            if piece is None:
                raise ValueError(f"degenerate primitive: {spec.get('shape')}")
            if (normalized := hull(piece.vertices)) is not None:
                pieces.append(normalized)
    return pieces


def inside(mesh: trimesh.Trimesh, points: np.ndarray, tolerance: float = 1e-7) -> np.ndarray:
    equations = ConvexHull(mesh.vertices).equations
    return np.all(points @ equations[:, :3].T + equations[:, 3] <= tolerance, axis=1)
