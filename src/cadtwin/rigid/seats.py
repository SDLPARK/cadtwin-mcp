from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError

from ..jsonio import read_json
from . import collision
from .removal import _matrix

SPACING_M = 2.5e-4
POINTS = 200_000
TURN_RAD = math.radians(2)
TURNS = 4000
EDGE_M = 1e-9
NEAR_M = 1e-3
MARGIN_M = 1e-4
TOLERANCE_M = 1e-5
CORNER_M = 5e-4
FIT = 0.8
SIDES = (8, 64)
PROBE_SIDES = 720
SHAPES = {"cylinder": 2, "box": 3}


@dataclass
class Solid:
    item: str | None
    centre: np.ndarray
    normals: np.ndarray
    offsets: np.ndarray
    low: np.ndarray
    high: np.ndarray
    ends: np.ndarray
    fans: np.ndarray
    spec: tuple = ()
    half: np.ndarray | None = None
    height: float = 0.0
    margin: float = MARGIN_M
    wide: np.ndarray | None = None


def read(seats_path: Path | str | None) -> list:
    rows = read_json(seats_path) if seats_path else []
    if not isinstance(rows, list):
        raise ValueError(f"{Path(seats_path).name} must be a list of seats")
    return rows


def _numbers(value, count: int) -> bool:
    return isinstance(value, list) and len(value) == count and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value)


def _sides(radius: float, margin: float = MARGIN_M, corner: float = CORNER_M) -> int:
    return int(min(max(math.ceil(math.pi / math.acos((radius + margin) / (radius + corner))), SIDES[0]), SIDES[1]))


def _solid(row: dict, at_mm, rotation: np.ndarray, where: str, room: float | None = None) -> Solid:
    margin, corner = (MARGIN_M, CORNER_M) if room is None else (max(MARGIN_M, FIT * room), max(CORNER_M, room))
    count = SHAPES.get(row.get("shape"))
    if count is None:
        raise ValueError(f"{where}: shape must be one of {tuple(SHAPES)}")
    if not _numbers(row.get("size_mm"), count) or min(row["size_mm"]) <= 0:
        raise ValueError(f"{where}: size_mm must be {count} numbers above 0")
    if not _numbers(at_mm, 3):
        raise ValueError(f"{where}: at_mm must be three numbers")
    if row.get("round"):  # a box that is round about its lying axis: a cylinder that starts at the middle of one of its ends
        k = "xy".index(row["round"])
        length, across = row["size_mm"][k], row["size_mm"][2]
        turn = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]] if k == 0 else [[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
        start = np.asarray(at_mm, float) + [-length / 2 if k == 0 else 0, -length / 2 if k == 1 else 0, across / 2]
        row = {**{n: v for n, v in row.items() if n != "round"}, "shape": "cylinder", "size_mm": [across, length]}
        at_mm, rotation, count = (turn.T @ start).tolist(), rotation @ turn, 2
    size, at = np.asarray(row["size_mm"], float) / 1000, np.asarray(at_mm, float) / 1000
    height = size[-1]

    def planes(flat, far) -> np.ndarray:
        normals = np.column_stack([flat, np.zeros(len(flat))])
        return np.column_stack([normals @ rotation.T, far + normals @ at])

    if count == 2:
        half, sides = np.full(2, size[0] / 2), _sides(size[0] / 2, margin, corner)
        turn = np.arange(PROBE_SIDES) * 2 * math.pi / PROBE_SIDES
        around = np.column_stack([np.cos(turn), np.sin(turn)])
        faces, wide = (planes(around, (half[0] + more) * math.cos(math.pi / PROBE_SIDES)) for more in (0.0, margin))
        turn = (np.arange(sides) + 0.5) * 2 * math.pi / sides
        ring = (half[0] + margin) / math.cos(math.pi / sides) * np.column_stack([np.cos(turn), np.sin(turn)])
    else:
        half = size[:2] / 2
        faces, wide = (planes([[1, 0], [-1, 0], [0, 1], [0, -1]], np.repeat(half + more, 2)) for more in (0.0, margin))
        ring = (half + margin) * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    ahead = np.roll(ring, -1, axis=0)
    out, first, last = ((v[:, ::-1] * sign) / np.linalg.norm(v, axis=1)[:, None]
                        for v, sign in ((ahead - ring, [1, -1]), (ring, [1, -1]), (ahead, [-1, 1])))
    fans = np.stack([planes(out, np.einsum("ij,ij->i", out, ring)), planes(first, 0.0), planes(last, 0.0)], axis=1)
    ends = np.array([[*-rotation[:, 2], -at[2]], [*rotation[:, 2], at[2] + height + MARGIN_M]])
    faces, wide = (np.vstack([side, ends - [[0, 0, 0, low], [0, 0, 0, MARGIN_M]]]) for side, low in ((faces, 0), (wide, MARGIN_M)))  # as in `room`
    box = np.array(collision.corners(at - [*half, 0.0], at + [*half, height])) @ rotation.T
    return Solid(row.get("item"), rotation @ at, faces[:, :3], faces[:, 3], box.min(0), box.max(0), ends, fans,
                 (row, at_mm, rotation, where), half, float(height), margin, None if room is None else wide)


def room(drawn: trimesh.Trimesh | None, solid: Solid) -> float | None:
    if drawn is None or solid.half is None or not len(drawn.faces):
        return None
    far, rotation = float(solid.half.max()), solid.spec[2]
    tri = drawn.triangles
    keep = np.all(tri.max(axis=1) >= solid.low - far, axis=1) & np.all(tri.min(axis=1) <= solid.high + far, axis=1)
    if not keep.any():
        return None
    points = ((tri[keep] - solid.centre) @ rotation).reshape(-1, 3)
    faces = np.arange(len(points)).reshape(-1, 3)
    for normal, origin in (((0, 0, 1), (0, 0, MARGIN_M)), ((0, 0, -1), (0, 0, solid.height))):
        points, faces, _ = trimesh.intersections.slice_faces_plane(points, faces, normal, origin)
        if not len(faces):
            return None
    a = points[faces][:, :, :2]
    b = np.roll(a, -1, axis=1)
    cross = a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0]
    if np.any((np.all(cross > 0, axis=1) | np.all(cross < 0, axis=1)) & (np.abs(cross).min(axis=1) > 1e-15)):
        return None
    a, b = a.reshape(-1, 2), b.reshape(-1, 2)
    step = b - a
    if len(solid.spec[0]["size_mm"]) == 2:
        along = np.clip(-(a * step).sum(axis=1) / np.maximum((step * step).sum(axis=1), 1e-30), 0.0, 1.0)
        out = np.linalg.norm(a + along[:, None] * step, axis=1) - solid.half[0]
    else:
        skew = solid.half[0] - solid.half[1]
        lines = (((1, 0), 0.0), ((0, 1), 0.0), ((1, -1), skew), ((1, -1), -skew), ((1, 1), skew), ((1, 1), -skew))
        with np.errstate(divide="ignore", invalid="ignore"):
            at = [np.zeros(len(a)), np.ones(len(a))] + [np.nan_to_num(np.clip((c - a @ np.array(v, float)) / (step @ np.array(v, float)), 0.0, 1.0))
                                                         for v, c in lines]
        out = np.min([(np.abs(a + t[:, None] * step) - solid.half).max(axis=1) for t in at], axis=0)
    least = float(out.min())
    return least if MARGIN_M < least <= far else None


def resolve(rows: list, rotation: np.ndarray) -> list[dict]:
    found, ids = [], set()
    for row in rows or []:
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key or key in ids:
            raise ValueError("seats: every seat needs an id of its own")
        ids.add(key)
        solids = [_solid(row, row.get("at_mm"), rotation, f"seat {key}")]
        for rider in row.get("riders") or []:
            at = rider.get("at_mm") if isinstance(rider, dict) else None
            if not _numbers(at, 3):
                raise ValueError(f"seat {key}: a rider needs at_mm, three numbers")
            solids.append(_solid(rider, [a + b for a, b in zip(row["at_mm"], at, strict=True)], rotation,
                                 f"seat {key}, rider {rider.get('item')}"))
        found.append({"id": key, "item": row.get("item"), "solids": solids})
    return found


def _near(mesh: trimesh.Trimesh, solid: Solid, within: float = TOLERANCE_M) -> bool:
    low, high = mesh.bounds
    return bool(np.all(high >= solid.low - within) and np.all(low <= solid.high + within))


def reach(mesh: trimesh.Trimesh, solid: Solid, wide: bool = False) -> float:
    planes = ConvexHull(mesh.vertices).equations
    normals, offsets = (solid.wide[:, :3], solid.wide[:, 3]) if wide else (solid.normals, solid.offsets)
    a = np.vstack([np.column_stack([planes[:, :3], np.zeros(len(planes))]),
                   np.column_stack([normals, np.ones(len(normals))])])
    b = np.concatenate([-(planes[:, :3] @ solid.centre + planes[:, 3]),
                        offsets - normals @ solid.centre]) * 1000
    found = linprog([0, 0, 0, -1], A_ub=a, b_ub=b, bounds=(None, None), method="highs-ds")
    if found.status != 0:
        raise ValueError(f"seats: how far a collision piece reaches into an item could not be worked out ({found.message})")
    return float(found.x[3]) / 1000


def _cut(stock: trimesh.Trimesh, solid: Solid) -> list:
    planes = np.vstack([solid.ends, solid.fans[:, 0]])
    if np.any((stock.vertices @ planes[:, :3].T - planes[:, 3]).min(axis=0) >= -TOLERANCE_M):  # it lies beside the item
        return [stock]
    size = collision._diagonal(np.vstack((stock.bounds, solid.low, solid.high)))
    pieces = []
    for plane in solid.ends:
        pieces.append(collision._clip(stock, -plane[:3], -plane[3], size))
        stock = collision._clip(stock, plane[:3], plane[3], size)
    for side, first, last in solid.fans:
        part = collision._clip(collision._clip(stock, first[:3], first[3], size), last[:3], last[3], size)
        pieces.append(collision._clip(part, -side[:3], -side[3], size))
    pieces = [piece for piece in pieces if piece is not None and piece.volume > size**3 * 1e-13]
    return [piece for piece in map(_whole, collision._merge(pieces, size)) if piece is not None]


def _whole(mesh: trimesh.Trimesh) -> trimesh.Trimesh | None:
    piece = collision.hull(mesh.vertices)
    if piece is None:
        return None
    along = piece.vertices @ ConvexHull(piece.vertices).equations[:, :3].T
    return piece if np.ptp(along, axis=0).min() >= MARGIN_M else None


def carve(pieces: list[tuple[set, trimesh.Trimesh | None]], seats: list[dict], drawn: trimesh.Trimesh | None = None,
          drop: bool = False) -> tuple[list, dict]:
    out, cut, wide = [], {}, {}

    def grown(solid: Solid) -> Solid:
        if id(solid) not in wide:
            beside = room(drawn, solid)
            wide[id(solid)] = solid if beside is None else _solid(*solid.spec, beside)
        return wide[id(solid)]

    for leaves, mesh in pieces:
        parts, hits, failed = [mesh], {}, False
        for seat in seats if mesh is not None else ():
            for solid in seat["solids"]:
                if not _near(mesh, solid, TOLERANCE_M if drawn is None else float(solid.half.max())):
                    continue
                depth, solid = reach(mesh, solid) if _near(mesh, solid) else 0.0, grown(solid)
                if depth <= TOLERANCE_M and (solid.wide is None or reach(mesh, solid, True) <= TOLERANCE_M):
                    continue
                before = sum(part.volume for part in parts)
                try:
                    parts = [left for part in parts for left in _cut(part, solid)]
                except (QhullError, ValueError):
                    parts, failed = [], True
                hit = hits.setdefault(seat["id"], [0.0, 0.0, 0.0])
                hit[:] = max(hit[0], depth), hit[1] + before - sum(part.volume for part in parts), max(hit[2], solid.margin)
        if not hits or not parts and (failed or not drop):
            out.append((leaves, mesh))
            continue
        out += [(leaves, part) for part in parts]
        for key, (depth, volume, margin) in hits.items():
            row = cut.setdefault(key, {"pieces": 0, "pieces_left": 0, "volume_m3": 0.0, "depth_m": 0.0, "margin_m": 0.0})
            row.update(pieces=row["pieces"] + 1, pieces_left=row["pieces_left"] + len(parts),
                       volume_m3=round(row["volume_m3"] + volume, 15), depth_m=round(max(row["depth_m"], depth), 9),
                       margin_m=round(max(row["margin_m"], margin), 9))
    return out, cut


def _inside(points: np.ndarray, solid: Solid) -> np.ndarray:
    local = (points - solid.centre) @ solid.spec[2]
    side = solid.half[0] - np.linalg.norm(local[:, :2], axis=1) if len(solid.spec[0]["size_mm"]) == 2 else \
        (solid.half - np.abs(local[:, :2])).min(axis=1)
    return np.minimum(side, np.minimum(local[:, 2], solid.height - local[:, 2]))


def _enters(points: np.ndarray, moves: np.ndarray, solid: Solid) -> np.ndarray:
    p, d = (points - solid.centre) @ solid.spec[2], np.atleast_2d(moves) @ solid.spec[2]
    low, high = np.zeros(len(p)), np.ones(len(p))

    def between(value, rate, least, most):
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (least - value) / rate, (most - value) / rate
        still = np.broadcast_to(rate == 0, value.shape)
        first = np.where(still, np.where((value >= least) & (value <= most), -np.inf, np.inf), np.minimum(a, b))
        return np.maximum(low, first), np.minimum(high, np.where(still, np.inf, np.maximum(a, b)))

    low, high = between(p[:, 2], d[:, 2], -EDGE_M, solid.height + EDGE_M)
    if len(solid.spec[0]["size_mm"]) == 2:
        a, b = (d[:, :2] ** 2).sum(axis=1), (p[:, :2] * d[:, :2]).sum(axis=1)
        c = (p[:, :2] ** 2).sum(axis=1) - (solid.half[0] + EDGE_M) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            root = np.sqrt(b * b - a * c)
            first, last = (-b - root) / a, (-b + root) / a
        still = np.broadcast_to(a == 0, c.shape)
        first = np.where(still, np.where(c <= 0, -np.inf, np.inf), np.where(np.isnan(root), np.inf, first))
        low, high = np.maximum(low, first), np.minimum(high, np.where(still | np.isnan(root), np.inf, last))
    else:
        for k in (0, 1):
            low, high = between(p[:, k], d[:, k], -solid.half[k] - EDGE_M, solid.half[k] + EDGE_M)
    return np.where(low <= high, low, np.inf)


def _points(drawn: trimesh.Trimesh, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, float]:
    tri = drawn.triangles
    keep = np.all(tri.max(axis=1) >= low, axis=1) & np.all(tri.min(axis=1) <= high, axis=1)
    points, faces = tri[keep].reshape(-1, 3), np.arange(3 * int(keep.sum())).reshape(-1, 3)
    for k in range(3):
        for sign, origin in ((1.0, low), (-1.0, high)):
            if len(faces):
                points, faces, _ = trimesh.intersections.slice_faces_plane(points, faces, sign * np.eye(3)[k], origin)
    if not len(faces):
        return np.empty((0, 3)), SPACING_M
    tri = points[faces]
    edge = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1)
    spacing = SPACING_M
    for _ in range(8):
        steps = np.maximum(np.ceil(edge / spacing), 1).astype(int)
        count = int(((steps + 1) * (steps + 2) // 2).sum())
        if count <= POINTS:
            break
        spacing *= 1.05 * math.sqrt(count / POINTS)
    found = []
    for n in np.unique(steps):
        i, j = (v.ravel() for v in np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij"))
        share = np.column_stack([i, j, n - i - j])[i + j <= n] / n
        found.append(np.einsum("kc,tcd->tkd", share, tri[steps == n]).reshape(-1, 3))
    return np.vstack(found), spacing


def meets(drawn: trimesh.Trimesh | None, solid: Solid, joint: dict, ends: tuple) -> list[float]:
    if drawn is None or not len(drawn.faces) or solid.half is None:
        return []
    turning, corners = joint["type"] != "prismatic", np.array(collision.corners(solid.low, solid.high))
    values = {float(ends[0]), 0.0, float(ends[1])} | (set(np.arange(ends[0], ends[1], TURN_RAD).tolist()) if turning else set())
    seen = np.vstack([trimesh.transform_points(corners, np.linalg.inv(_matrix(joint, q))) for q in sorted(values)])
    points, spacing = _points(drawn, seen.min(axis=0) - SPACING_M, seen.max(axis=0) + SPACING_M)
    if not len(points) or _inside(points, solid).max() >= -TOLERANCE_M:
        return []
    found, axis = [], np.asarray(joint["axis"], float)
    if turning:
        origin = np.asarray(joint["origin"], float)

        def polar(p):
            return np.linalg.norm(np.cross(p - origin, axis), axis=1), (p - origin) @ axis

        (r, h), (rc, hc) = polar(points), polar(corners)
        middle = (solid.low + solid.high) / 2
        r0 = max(np.linalg.norm(np.cross(middle - origin, axis)) - np.linalg.norm(solid.high - solid.low) / 2, 0.0)
        points = points[(r >= r0 - spacing) & (r <= rc.max() + spacing) & (h >= hc.min() - spacing) & (h <= hc.max() + spacing)]
        if not len(points):
            return []
    far = np.linalg.norm(np.cross(points - np.asarray(joint["origin"], float), axis), axis=1).max() if turning else 0.0
    for end in ends:
        count = min(max(1, math.ceil(abs(end) / min(TURN_RAD, spacing / max(far, 1e-9)))), TURNS) if turning else 1
        was = points
        for k in range(1, count + 1 if end else 0):
            now = trimesh.transform_points(points, _matrix(joint, end * k / count))
            near = np.all((np.minimum(was, now) <= solid.high + EDGE_M) & (np.maximum(was, now) >= solid.low - EDGE_M), axis=1)
            share = float(_enters(was[near], (now - was)[near], solid).min()) if near.any() else math.inf
            if share <= 1:
                found.append(end * (k - 1 + share) / count)
                break
            was = now
    return found


def _moved(solid: Solid, matrix: np.ndarray) -> Solid:
    turn, shift = matrix[:3, :3], matrix[:3, 3]

    def planes(rows: np.ndarray) -> np.ndarray:
        normals = rows[..., :3] @ turn.T
        return np.concatenate([normals, rows[..., 3:] + (normals @ shift)[..., None]], axis=-1)

    row, at_mm, rotation, where = solid.spec
    at = np.asarray(at_mm, float) / 1000
    box = trimesh.transform_points(np.array(collision.corners(at - [*solid.half, 0.0], at + [*solid.half, solid.height])) @ rotation.T, matrix)
    faces = planes(np.column_stack([solid.normals, solid.offsets]))
    return dataclasses.replace(solid, centre=turn @ solid.centre + shift, normals=faces[:, :3], offsets=faces[:, 3], low=box.min(axis=0),
                               high=box.max(axis=0), ends=planes(solid.ends), fans=planes(solid.fans),
                               spec=(row, at_mm, turn @ rotation, where), wide=None if solid.wide is None else planes(solid.wide))


def holds(drawn: trimesh.Trimesh | None, solid: Solid) -> bool:
    if drawn is None or not len(drawn.faces):
        return False
    points, _ = _points(drawn, solid.low - NEAR_M, solid.high + NEAR_M)
    return bool(len(points)) and float(_inside(points, solid).max()) >= -NEAR_M


def _together(a: Solid, b: Solid) -> bool:
    """Whether two items would be in each other, so they are never at their places at the same time."""
    if np.any(np.minimum(a.high, b.high) - np.maximum(a.low, b.low) <= TOLERANCE_M):
        return False
    if len(a.spec[0]["size_mm"]) == len(b.spec[0]["size_mm"]) == 2 and np.allclose(a.spec[2][:, 2], b.spec[2][:, 2]):
        off = b.centre - a.centre
        return bool(np.linalg.norm(off - (off @ a.spec[2][:, 2]) * a.spec[2][:, 2]) < a.half[0] + b.half[0] - TOLERANCE_M)
    return True


def _under(drawn: trimesh.Trimesh, solid: Solid) -> bool:
    """Whether the drawn shape touches the item from below."""
    points, _ = _points(drawn, solid.low - NEAR_M, solid.high + NEAR_M)
    local = (points - solid.centre) @ solid.spec[2]
    side = solid.half[0] - np.linalg.norm(local[:, :2], axis=1) if len(solid.spec[0]["size_mm"]) == 2 else \
        (solid.half - np.abs(local[:, :2])).min(axis=1)
    return bool(np.any((side >= -TOLERANCE_M) & (np.abs(local[:, 2]) <= MARGIN_M)))


def away(drawn: dict, joints: list[dict], seats: list[dict]) -> dict[str, set]:
    """The bodies that are not where they are drawn when a seat is taken: such a body carries an item at another seat, the two items would be in each
    other, and one of its joints takes it out of the way."""
    out: dict[str, set] = {}
    for seat in seats:
        solid = seat["solids"][0]
        rivals = [other["solids"][0] for other in seats if other is not seat and _together(solid, other["solids"][0])]
        for body in {b for joint in joints for b in joint["bodies"]} if rivals else ():
            shape = drawn.get(body)
            if shape is None or _under(shape, solid) or not any(_under(shape, rival) for rival in rivals):
                continue
            for back in (np.linalg.inv(_matrix(joint, end)) for joint in joints if body in joint["bodies"] for end in joint["ends"] if end):
                gone = _moved(solid, back)
                points, _ = _points(shape, gone.low, gone.high)
                if not len(points) or _inside(points, gone).max() < 0:
                    out.setdefault(seat["id"], set()).add(body)
                    break
    return out


def travel(drawn: dict, joints: list[dict], seats: list[dict]) -> dict[str, list]:
    found: dict[str, list] = {}
    held = {seat["id"]: {body for body, shape in drawn.items() if holds(shape, seat["solids"][0])} for seat in seats}
    for joint in joints:
        shapes = [drawn[body] for body in joint["bodies"] if drawn.get(body) is not None]
        shape = trimesh.util.concatenate(shapes) if shapes else None
        for seat in seats:
            if not held[seat["id"]] - set(joint["bodies"]):
                continue
            values = [v for solid in seat["solids"] for v in meets(shape, solid, joint, joint["ends"])]
            for value in {max((v for v in values if v < 0), default=None), min((v for v in values if v > 0), default=None)} - {None}:
                back = np.linalg.inv(_matrix(joint, value))
                row = {"id": seat["id"], "joint": joint["name"], "at": value, "solids": [_moved(s, back) for s in seat["solids"]]}
                for body in joint["bodies"]:
                    found.setdefault(body, []).append(row)
    return found


def check(seats: list[dict], pieces: list[tuple[set, trimesh.Trimesh]], body_of: dict, carved: dict,
          met: dict | None = None, gone: dict | None = None) -> list[dict]:
    rows = []
    for seat in seats:
        depth: dict[str, float] = {}
        left = (gone or {}).get(seat["id"], set())
        for leaves, mesh in pieces:
            for solid in seat["solids"]:
                if (body := body_of[next(iter(leaves))]) not in left and _near(mesh, solid):
                    depth[body] = max(depth.get(body, -math.inf), reach(mesh, solid))
        worst = max(depth, key=depth.get) if depth else None
        reached: dict[tuple, float] = {}
        for body, found in (met or {}).items():
            for row in found:
                near = [reach(mesh, solid) for leaves, mesh in pieces for solid in row["solids"]
                        if row["id"] == seat["id"] and body_of[next(iter(leaves))] == body and _near(mesh, solid)]
                if near:
                    key = (row["joint"], round(row["at"], 9) + 0.0, body)
                    reached[key] = max(reached.get(key, -math.inf), *near)
        rows.append({"id": seat["id"], "item": seat["item"], "riders": [s.item for s in seat["solids"][1:]],
                     "at_m": (seat["solids"][0].centre.round(9) + 0.0).tolist(),
                     "margin_m": MARGIN_M, "tolerance_m": TOLERANCE_M, "carved": carved.get(seat["id"], []),
                     "touching": sorted(b for b, d in depth.items() if abs(d) <= TOLERANCE_M),
                     "body": worst, "depth_m": None if worst is None else round(depth[worst], 9) + 0.0,
                     "passed": (worst is None or depth[worst] <= TOLERANCE_M) and all(d <= TOLERANCE_M for d in reached.values()),
                     **({"away": sorted(left)} if left else {}),
                     **({"met": [{"joint": joint, "at": at, "body": body, "depth_m": round(d, 9) + 0.0}
                                 for (joint, at, body), d in sorted(reached.items())]} if reached else {})})
    return rows
