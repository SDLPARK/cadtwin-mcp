"""Seats of a package: the places where an item that is not part of the CAD stands.

The file the build is given (`seats_path`) lists them in millimetres in the STEP frame: [{id, item, shape: "cylinder"
| "box", size_mm: [diameter, height] | [width, depth, height], at_mm: the centre of the bottom face, the item upright
along +Z, riders: [{item, shape, size_mm, at_mm counted from there}]: what stands on the item at some moment}]; other
keys are not read.

A simulator stands an item on the collision pieces, not on the drawn shape, so the build keeps the place of every
item free, the joints as drawn. A piece that reaches more than TOLERANCE_M into an item is cut back to MARGIN_M from
its sides and top, from the plane the item stands on upward: what it has under that plane and over the top of the
item stays whole, what it has around the item is left in one fragment per side of the item, and a fragment thinner
than MARGIN_M is dropped. A piece that only touches the item (what carries, holds or clamps it) stays as it is, and
so does a piece of which nothing would be left (a drawn part in the place of the item, not a bridge of the convex
pieces). What still reaches in afterwards fails the package. Where the drawn shape of the body leaves the item more
room beside it than MARGIN_M (a pocket wider than its item), the cut goes out to that room, so that the place is as
wide for the simulator as it is drawn: its corners at the drawn room, its sides at FIT of it, and a piece of that
body that stands in this room is cut too, although it does not reach the item. The room above an
item, through which it is put in, is not looked at here: that is a functional space of the contract.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError

from ..jsonio import read_json
from . import collision

MARGIN_M = 1e-4  # a piece that reached into an item is cut back this far from its sides and top; thinner fragments go
TOLERANCE_M = 1e-5  # a piece may reach this far into an item; further, it is cut, and fails when it cannot be
CORNER_M = 5e-4  # the polygon a round item is cut with stays this near the item: its sides at MARGIN_M, its corners here
FIT = 0.8  # with a drawn room beside the item: the sides of the cut at this share of the room, its corners at the room
SIDES = (8, 64)  # of that polygon, whatever the radius; a cut leaves about one fragment per side
PROBE_SIDES = 720  # of the polygon a round item is measured with: inside the circle by 1e-5 of its radius
SHAPES = {"cylinder": 2, "box": 3}  # the numbers of size_mm


@dataclass
class Solid:
    """An item on its seat in the package frame: `normals @ x <= offsets` inside it. Of the grown item a piece is
    cut with, as planes (normal, offset): `ends`, under it and over it, and per side `fans`, the side and the two
    planes through the axis and the ends of the side."""
    item: str | None
    centre: np.ndarray
    normals: np.ndarray
    offsets: np.ndarray
    low: np.ndarray
    high: np.ndarray
    ends: np.ndarray
    fans: np.ndarray
    spec: tuple = ()  # (row, at_mm, rotation, where): what it was made from
    half: np.ndarray | None = None
    height: float = 0.0
    margin: float = MARGIN_M
    wide: np.ndarray | None = None  # with a drawn room: the faces of the item made wider by `margin`, as (normal, offset)


def read(seats_path: Path | str | None) -> list:
    """The seats of the file named; none without one."""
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
    """`room`: what the drawn shape leaves beside the item; the cut then goes out to it."""
    margin, corner = (MARGIN_M, CORNER_M) if room is None else (max(MARGIN_M, FIT * room), max(CORNER_M, room))
    count = SHAPES.get(row.get("shape"))
    if count is None:
        raise ValueError(f"{where}: shape must be one of {tuple(SHAPES)}")
    if not _numbers(row.get("size_mm"), count) or min(row["size_mm"]) <= 0:
        raise ValueError(f"{where}: size_mm must be {count} numbers above 0")
    if not _numbers(at_mm, 3):
        raise ValueError(f"{where}: at_mm must be three numbers")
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
    faces, wide = (np.vstack([side, ends - [[0, 0, 0, 0], [0, 0, 0, MARGIN_M]]]) for side in (faces, wide))
    box = np.array(collision.corners(at - [*half, 0.0], at + [*half, height])) @ rotation.T
    return Solid(row.get("item"), rotation @ at, faces[:, :3], faces[:, 3], box.min(0), box.max(0), ends, fans,
                 (row, at_mm, rotation, where), half, float(height), margin, None if room is None else wide)


def room(drawn: trimesh.Trimesh | None, solid: Solid) -> float | None:
    """The room the drawn shape of a body leaves beside an item (m): how much wider the item could be on every side,
    from MARGIN_M above its bottom to its top, before it met that shape. None when the shape is not within half the
    width of the item beside it, leaves it no more than MARGIN_M, or passes through its place."""
    if drawn is None or solid.half is None or not len(drawn.faces):
        return None
    far, rotation = float(solid.half.max()), solid.spec[2]
    tri = drawn.triangles
    keep = np.all(tri.max(axis=1) >= solid.low - far, axis=1) & np.all(tri.min(axis=1) <= solid.high + far, axis=1)
    if not keep.any():
        return None
    points = ((tri[keep] - solid.centre) @ rotation).reshape(-1, 3)  # in the frame of the item: its axis along z, its bottom at 0
    faces = np.arange(len(points)).reshape(-1, 3)
    for normal, origin in (((0, 0, 1), (0, 0, MARGIN_M)), ((0, 0, -1), (0, 0, solid.height))):
        points, faces, _ = trimesh.intersections.slice_faces_plane(points, faces, normal, origin)
        if not len(faces):
            return None
    a = points[faces][:, :, :2]
    b = np.roll(a, -1, axis=1)
    cross = a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0]
    if np.any((np.all(cross > 0, axis=1) | np.all(cross < 0, axis=1)) & (np.abs(cross).min(axis=1) > 1e-15)):
        return None  # a face lies over the axis of the item, inside its height
    a, b = a.reshape(-1, 2), b.reshape(-1, 2)
    step = b - a
    if len(solid.spec[0]["size_mm"]) == 2:  # round: the point of every edge nearest the axis
        along = np.clip(-(a * step).sum(axis=1) / np.maximum((step * step).sum(axis=1), 1e-30), 0.0, 1.0)
        out = np.linalg.norm(a + along[:, None] * step, axis=1) - solid.half[0]
    else:  # a box grows by the same amount on its four sides: least where an edge ends or changes the side it is nearest to
        skew = solid.half[0] - solid.half[1]
        lines = (((1, 0), 0.0), ((0, 1), 0.0), ((1, -1), skew), ((1, -1), -skew), ((1, 1), skew), ((1, 1), -skew))
        with np.errstate(divide="ignore", invalid="ignore"):
            at = [np.zeros(len(a)), np.ones(len(a))] + [np.nan_to_num(np.clip((c - a @ np.array(v, float)) / (step @ np.array(v, float)), 0.0, 1.0))
                                                         for v, c in lines]
        out = np.min([(np.abs(a + t[:, None] * step) - solid.half).max(axis=1) for t in at], axis=0)
    least = float(out.min())
    return least if MARGIN_M < least <= far else None


def resolve(rows: list, rotation: np.ndarray) -> list[dict]:
    """[{id, item, solids}]: every seat with its item and what stands on it, turned into the package frame."""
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
    """How far a convex piece reaches into an item (m): the most a point of the piece lies inside every face of
    the item; below zero when they are apart. Worked out in millimetres about the item. `wide`: into the item made
    wider by the room the drawn shape leaves it."""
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
    """A convex piece without the grown item, as convex pieces."""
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
    """A fragment in the form of a collision piece; None when it is thinner than the margin across one of its faces."""
    piece = collision.hull(mesh.vertices)
    if piece is None:
        return None
    along = piece.vertices @ ConvexHull(piece.vertices).equations[:, :3].T
    return piece if np.ptp(along, axis=0).min() >= MARGIN_M else None


def carve(pieces: list[tuple[set, trimesh.Trimesh | None]], seats: list[dict], drawn: trimesh.Trimesh | None = None) -> tuple[list, dict]:
    """The collision pieces of one body, each piece that reaches into an item cut back from it, and what was cut:
    {seat id: {pieces, pieces_left, volume_m3, depth_m: the furthest a piece reached in, margin_m: how far from the
    sides of the item the cut went}}. `drawn`: the drawn shape of the body, in the frame of the pieces; where it
    leaves an item more room than MARGIN_M, the cut goes out to that room."""
    out, cut, wide = [], {}, {}

    def grown(solid: Solid) -> Solid:
        if id(solid) not in wide:
            beside = room(drawn, solid)
            wide[id(solid)] = solid if beside is None else _solid(*solid.spec, beside)
        return wide[id(solid)]

    for leaves, mesh in pieces:
        parts, hits = [mesh], {}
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
                    parts = []
                hit = hits.setdefault(seat["id"], [0.0, 0.0, 0.0])
                hit[:] = max(hit[0], depth), hit[1] + before - sum(part.volume for part in parts), max(hit[2], solid.margin)
        if not hits or not parts:  # nothing reaches in, or nothing would be left: the piece stays
            out.append((leaves, mesh))
            continue
        out += [(leaves, part) for part in parts]
        for key, (depth, volume, margin) in hits.items():
            row = cut.setdefault(key, {"pieces": 0, "pieces_left": 0, "volume_m3": 0.0, "depth_m": 0.0, "margin_m": 0.0})
            row.update(pieces=row["pieces"] + 1, pieces_left=row["pieces_left"] + len(parts),
                       volume_m3=round(row["volume_m3"] + volume, 15), depth_m=round(max(row["depth_m"], depth), 9),
                       margin_m=round(max(row["margin_m"], margin), 9))
    return out, cut


def check(seats: list[dict], pieces: list[tuple[set, trimesh.Trimesh]], body_of: dict, carved: dict) -> list[dict]:
    """One row per seat: how far the collision pieces of the package still reach into its item (and into what
    stands on it), the body that reaches furthest, the bodies that touch it, and what the build cut there."""
    rows = []
    for seat in seats:
        depth: dict[str, float] = {}
        for leaves, mesh in pieces:
            for solid in seat["solids"]:
                if _near(mesh, solid):
                    body = body_of[next(iter(leaves))]
                    depth[body] = max(depth.get(body, -math.inf), reach(mesh, solid))
        worst = max(depth, key=depth.get) if depth else None
        rows.append({"id": seat["id"], "item": seat["item"], "riders": [s.item for s in seat["solids"][1:]],
                     "at_m": (seat["solids"][0].centre.round(9) + 0.0).tolist(),
                     "margin_m": MARGIN_M, "tolerance_m": TOLERANCE_M, "carved": carved.get(seat["id"], []),
                     "touching": sorted(b for b, d in depth.items() if abs(d) <= TOLERANCE_M),
                     "body": worst, "depth_m": None if worst is None else round(depth[worst], 9) + 0.0,
                     "passed": worst is None or depth[worst] <= TOLERANCE_M})
    return rows
