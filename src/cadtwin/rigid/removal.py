"""Straight-line removal plans of detachable bodies, for the review page."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError

TOLERANCE = 0.0005
GAP = 0.003
SECONDS, TOTAL_SECONDS = 3.0, 30.0
SAMPLES = 60_000
DIRECTIONS = ((2, 1), (0, 1), (0, -1), (1, 1), (1, -1), (2, -1))
LIFTS = 20
EPS = 1e-12


class _Piece:
    def __init__(self, pid, body, vertices, faces, spacing, source=None, pose=None):
        self.pid, self.body, self.vertices, self.faces, self.spacing = pid, body, vertices, faces, spacing
        self.low, self.high = vertices.min(0), vertices.max(0)
        self.source, self.pose, self._planes, self._samples = source, pose, None, None

    def planes(self) -> tuple[np.ndarray, np.ndarray, float]:
        if self._planes is None and self.source is not None:
            normals, offsets, margin = self.source.planes()
            normals = normals @ self.pose[:3, :3].T
            self._planes = normals, offsets - normals @ self.pose[:3, 3], margin
        elif self._planes is None:
            corners = self.vertices[self.faces]
            normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            area = np.linalg.norm(normals, axis=1)
            good = area > 1e-14
            normals = normals[good] / area[good, None]
            planes = np.unique(np.round(np.c_[normals, -np.einsum("ij,ij->i", normals, corners[good, 0])], 9),
                               axis=0)
            planes[planes[:, :3] @ self.vertices.mean(0) + planes[:, 3] > 0] *= -1
            projection = self.vertices @ planes[:, :3].T
            width = float((projection.max(0) - projection.min(0)).min())
            margin = min(TOLERANCE, width / 4) if width > 1e-9 else TOLERANCE
            self._planes = planes[:, :3], planes[:, 3], margin
        return self._planes

    def samples(self) -> np.ndarray:
        if self._samples is None and self.source is not None:
            self._samples = self.source.samples() @ self.pose[:3, :3].T + self.pose[:3, 3]
        elif self._samples is None:
            self._samples = _edge_points(self.vertices, self.faces, self.spacing)
        return self._samples

    def ids(self) -> np.ndarray:
        return (self.pid << 20) + np.arange(len(self.samples()))

    def moved(self, pose: np.ndarray) -> _Piece:
        vertices = self.vertices @ pose[:3, :3].T + pose[:3, 3]
        return _Piece(self.pid, self.body, vertices, self.faces, self.spacing, self, pose)


def _edge_points(points: np.ndarray, faces: np.ndarray, spacing: float) -> np.ndarray:
    edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]]), 1), axis=0)
    start, end = points[edges[:, 0]], points[edges[:, 1]]
    count = np.clip(np.ceil(np.linalg.norm(end - start, axis=1) / spacing).astype(int) - 1, 0, 200)
    edge = np.repeat(np.arange(len(edges)), count)
    rank = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + 1
    fraction = rank / np.repeat(count + 1, count)
    return np.vstack([points, start[edge] + (end[edge] - start[edge]) * fraction[:, None]])


def _read(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if path.suffix != ".obj":
        hull = ConvexHull(np.asarray(trimesh.load_mesh(path, process=False).vertices, float))
        return hull.points, hull.simplices
    lines = path.read_text(encoding="utf-8").splitlines()
    vertices = np.array(" ".join(line[2:] for line in lines if line.startswith("v ")).split(), float)
    faces = [[int(t.split("/")[0]) for t in line.split()[1:4]] for line in lines if line.startswith("f ")]
    return vertices.reshape(-1, 3), np.array(faces, int).reshape(-1, 3) - 1


def collision_files(meshes: Path) -> dict[str, list[Path]]:
    files: dict[str, list] = {}
    for path in Path(meshes).glob("*_c*.obj"):
        if match := re.fullmatch(r"(.+)_c(\d{3,})\.obj", path.name):
            files.setdefault(match[1], []).append((int(match[2]), path))
    return {name: [path for _, path in sorted(found)] for name, found in files.items()}


def _pieces(package: Path, names: list[str], bodies: dict, detachables: set[int], stop: float):
    files = collision_files(package / "meshes")
    meshes, edges = [], 0.0
    for index, name in enumerate(names):
        origin = np.asarray(bodies[name]["frame_origin_world_m"], float)
        paths = files.get(name, [])
        if not paths and index in detachables:
            paths = [package / "meshes" / f"{name}_visual.stl"]
        for path in paths:
            if time.perf_counter() > stop:
                return None
            try:
                vertices, faces = _read(path)
            except (OSError, ValueError, IndexError, QhullError):
                continue
            if len(faces) >= 4 and np.all(np.ptp(vertices, 0) > 0):
                meshes.append((index, vertices + origin, faces))
                edges += 4 * float(np.ptp(vertices, 0).sum())
    spacing = max(edges / SAMPLES, 0.001)
    return [_Piece(pid, body, vertices, faces, spacing) for pid, (body, vertices, faces) in enumerate(meshes)]


def _enter(points: np.ndarray, reach: tuple, piece: _Piece, direction: np.ndarray, length: float):
    near = np.flatnonzero(np.all(reach[0] <= piece.high, 1) & np.all(reach[1] >= piece.low, 1))
    if not len(near):
        return near, near, np.zeros(0)
    normals, offsets, margin = piece.planes()
    s = points[near] @ normals.T + offsets + margin
    a = normals @ direction
    inside = np.all(s <= 0, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        bound = -s / a
    enter = np.where(a < -EPS, bound, 0.0).max(1)
    leave = np.where(a > EPS, bound, length).min(1)
    hit = np.all((np.abs(a) > EPS) | (s <= 0), 1) & (enter < leave - 1e-9) & ~inside
    return near[inside], near[hit], enter[hit]


def _check(moving: list[_Piece], static: list[_Piece], direction: np.ndarray, length: float, every=True):
    low = np.min([p.low for p in moving], 0) + np.minimum(direction * length, 0)
    high = np.max([p.high for p in moving], 0) + np.maximum(direction * length, 0)
    lows, highs = np.array([p.low for p in static]), np.array([p.high for p in static])
    near = [static[i] for i in np.flatnonzero(np.all(lows <= high, 1) & np.all(highs >= low, 1))]
    near.sort(key=lambda p: float(min(p.low @ direction, p.high @ direction)))
    pairs, touching, hits = set(), set(), {}
    if not near:
        return pairs, touching, hits
    points = np.vstack([p.samples() for p in moving])
    ids = np.concatenate([p.ids() for p in moving])
    reach = np.minimum(points, points + direction * length), np.maximum(points, points + direction * length)
    for piece in near:
        inside, hit, t = _enter(points, reach, piece, direction, length)
        if len(inside):
            pairs.update((piece.pid, i) for i in ids[inside].tolist())
            touching.add(piece.body)
        if len(hit):
            hits[piece.body] = min(hits.get(piece.body, np.inf), float(t.min()))
            if not every:
                return pairs, touching, hits
    points = np.vstack([p.samples() for p in near])
    keep = np.all(points >= low, 1) & np.all(points <= high, 1)
    points = points[keep]
    ids = np.concatenate([p.ids() for p in near])[keep]
    owner = np.concatenate([np.full(len(p.samples()), p.body) for p in near])[keep]
    reach = np.minimum(points, points - direction * length), np.maximum(points, points - direction * length)
    for piece in moving:
        inside, hit, t = _enter(points, reach, piece, -direction, length)
        pairs.update((piece.pid, i) for i in ids[inside].tolist())
        touching.update(owner[inside].tolist())
        for body in set(owner[hit].tolist()):
            hits[body] = min(hits.get(body, np.inf), float(t[owner[hit] == body].min()))
        if hits and not every:
            break
    return pairs, touching, hits


def _matrix(joint: dict, q: float) -> np.ndarray:
    m = np.eye(4)
    if not q or joint["type"] == "fixed":
        return m
    axis = np.asarray(joint["axis"], float)
    if joint["type"] == "prismatic":
        m[:3, 3] = axis * q
        return m
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    m[:3, :3] = np.eye(3) + np.sin(q) * skew + (1 - np.cos(q)) * skew @ skew
    origin = np.asarray(joint["origin"], float)
    m[:3, 3] = origin - m[:3, :3] @ origin
    return m


def _poses(count: int, by_child: dict, values: dict, supports: dict) -> list[np.ndarray]:
    poses: dict[int, np.ndarray] = {}

    def visit(body: int, depth: int = 0) -> np.ndarray:
        if body not in poses:
            if depth > 256:
                raise ValueError("joint or support loop")
            joint = by_child.get(body)
            if joint is not None:
                parent = visit(joint["parent_index"], depth + 1)
                poses[body] = parent @ _matrix(joint, values.get(joint["name"], 0.0))
            else:
                poses[body] = visit(supports[body], depth + 1) if body in supports else np.eye(4)
        return poses[body]

    return [visit(body) for body in range(count)]


def _carried(start: set, children: dict, resting: dict) -> set:
    out, todo = set(start), list(start)
    while todo:
        body = todo.pop()
        for other in children.get(body, []) + resting.get(body, []):
            if other not in out:
                out.add(other)
                todo.append(other)
    return out


def _ancestors(body: int, by_child: dict, supports: dict) -> set:
    out: list[int] = []
    while True:
        joint = by_child.get(body)
        body = joint["parent_index"] if joint is not None else supports.get(body)
        if body is None or body in out:
            return set(out)
        out.append(body)


def _unit(axis: int, sign: int) -> np.ndarray:
    direction = np.zeros(3)
    direction[axis] = sign
    return direction


def _bounds(pieces: list[_Piece]) -> tuple[np.ndarray, np.ndarray]:
    return np.min([p.low for p in pieces], 0), np.max([p.high for p in pieces], 0)


def _holds(outer: tuple, low: np.ndarray, high: np.ndarray) -> bool:
    return bool(np.all(outer[0][:2] <= low[:2] + GAP) and np.all(outer[1][:2] >= high[:2] - GAP))


def _supports(pieces: list[_Piece], detachables: list[int], children: dict, by_child: dict, stop: float):
    supports: dict[int, int] = {}
    for body in detachables:
        own = _carried({body}, children, {})
        moving = [p for p in pieces if p.body == body]
        static = [p for p in pieces if p.body not in own]
        if time.perf_counter() > stop:
            return None
        if body in by_child or not moving or not static:
            continue
        low, high = _bounds(moving)
        _, touching, below = _check(moving, static, _unit(2, -1), GAP)
        below.update(dict.fromkeys(touching, 0.0))
        sides: dict[int, int] = {}
        for axis, sign in DIRECTIONS[1:5]:
            for other in _check(moving, static, _unit(axis, sign), GAP)[2]:
                sides[other] = sides.get(other, 0) + 1
        around = [b for b, n in sides.items()
                  if n >= 3 and _holds(_bounds([p for p in static if p.body == b]), low, high)]
        around.sort(key=lambda b: (-sides[b], below.get(b, np.inf)))
        for candidate in around + sorted(below, key=lambda b: (below[b], b)):
            if body not in _ancestors(candidate, by_child, supports) | {candidate}:
                supports[body] = candidate
                break
    return supports


def _travel(low, high, static_low, static_high, axis: int, sign: int) -> float:
    other = [i for i in range(3) if i != axis]
    column = np.all((static_low[:, other] < high[other] - TOLERANCE)
                    & (static_high[:, other] > low[other] + TOLERANCE), 1)
    ahead = static_high[column, axis] - low[axis] if sign > 0 else high[axis] - static_low[column, axis]
    margin = 0.002 + 0.1 * float(np.linalg.norm(high - low))
    return float(max(high[axis] - low[axis], ahead.max(initial=0.0))) + margin


def _lift_then_slide(moving: list[_Piece], static: list[_Piece], blockers: set, deadline: float):
    low, high = _bounds(moving)
    top = float(high[2] - low[2]) + 0.002 + 0.1 * float(np.linalg.norm(high - low))
    hits = _check(moving, static, _unit(2, 1), top)[2]
    blockers.update(hits)
    free = min(hits.values(), default=np.inf)
    static_low, static_high = np.array([p.low for p in static]), np.array([p.high for p in static])
    for step in range(1, LIFTS + 1):
        lift = top * step / LIFTS
        if lift >= free or time.perf_counter() > deadline:
            return None
        pose = np.eye(4)
        pose[2, 3] = lift
        raised = [p.moved(pose) for p in moving]
        for axis, sign in DIRECTIONS[1:5]:
            length = _travel(*_bounds(raised), static_low, static_high, axis, sign)
            found = _check(raised, static, _unit(axis, sign), length, every=False)[2]
            if not found:
                return lift, axis, sign, length
            blockers.update(found)
    return None


def _search(body: int, pieces: list[_Piece], joints: list[dict], count: int, links: tuple, deadline: float):
    by_child, children, supports, resting = links
    moving_set = _carried({body}, children, resting)
    if not any(p.body in moving_set for p in pieces):
        return {"path": None}
    carriers = _ancestors(body, by_child, supports)
    states, baseline, blockers = [{}], set(), set()
    for state in states:
        poses = _poses(count, by_child, state, supports)
        shifted = {b for b in range(count) if not np.allclose(poses[b], np.eye(4))}
        placed = [p.moved(poses[p.body]) if p.body in shifted else p for p in pieces]
        moving = [p for p in placed if p.body in moving_set]
        static = [p for p in placed if p.body not in moving_set]
        if not static:
            return {"joint_state": state, "direction": [0, 0, 1], "distance": 0.0}
        overlaps = _check(moving, static, np.zeros(3), 0.0)[0]
        if not state:
            baseline = overlaps
        elif not overlaps <= baseline:
            continue
        low, high = _bounds(moving)
        static_low, static_high = np.array([p.low for p in static]), np.array([p.high for p in static])
        for axis, sign in DIRECTIONS:
            if time.perf_counter() > deadline:
                return {"path": None, "timed_out": True}
            length = _travel(low, high, static_low, static_high, axis, sign)
            hits = _check(moving, static, _unit(axis, sign), length, every=False)[2]
            if not hits:
                direction = [0, 0, 0]
                direction[axis] = sign
                return {"joint_state": state, "direction": direction, "distance": round(length, 6)}
            blockers.update(hits)
        if found := _lift_then_slide(moving, static, blockers, deadline):
            lift, axis, sign, length = found
            direction = [0, 0, 0]
            direction[axis] = sign
            return {"joint_state": state, "direction": [0, 0, 1], "distance": round(lift, 6),
                    "then": {"direction": direction, "distance": round(length, 6)}}
        if time.perf_counter() > deadline:
            return {"path": None, "timed_out": True}
        if not state:
            relevant = blockers | carriers | moving_set
            for joint in joints:
                moves = _carried({joint["child_index"]}, children, resting)
                if joint["type"] in ("revolute", "prismatic") and joint["limits"] and moves & relevant:
                    states += [{joint["name"]: value} for value in joint["limits"][::-1] if abs(value) > EPS]
    return {"path": None}


def removal_plans(package: Path, bodies: dict, joints: list[dict], seconds: float = SECONDS,
                  total_seconds: float = TOTAL_SECONDS) -> list[dict]:
    names = list(bodies)
    index = {name: i for i, name in enumerate(names)}
    detachables = [i for i, name in enumerate(names) if bodies[name].get("detachable")]
    if not detachables:
        return []
    joints = [dict(j, parent_index=index[j["parent"]], child_index=index[j["child"]]) for j in joints
              if j["parent"] in index and j["child"] in index]
    by_child = {j["child_index"]: j for j in joints}
    children: dict[int, list] = {}
    for joint in joints:
        children.setdefault(joint["parent_index"], []).append(joint["child_index"])
    stop, plans = time.perf_counter() + total_seconds, []
    pieces = _pieces(Path(package), names, bodies, set(detachables), stop)
    supports = None if pieces is None else _supports(pieces, detachables, children, by_child, stop)
    if supports is None:
        return [{"body": names[b], "support": None, "path": None, "timed_out": True} for b in detachables]
    resting: dict[int, list] = {}
    for body, support in supports.items():
        resting.setdefault(support, []).append(body)
    for body in detachables:
        deadline = min(time.perf_counter() + seconds, stop)
        found = _search(body, pieces, joints, len(names), (by_child, children, supports, resting), deadline)
        plans.append({"body": names[body], "support": names[supports[body]] if body in supports else None,
                      **found})
    return plans
