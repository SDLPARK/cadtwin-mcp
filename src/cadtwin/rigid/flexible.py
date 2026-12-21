"""Wires and foils: the centre line or middle surface of a part that bends in use (CADTWIN_FLEXIBLE=1)."""

from __future__ import annotations

import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree

from ..jsonio import write_json
from .select import identifier_for

SCHEMA = "flexible_parts.v1"
FRAME = "package frame (+Z up), metres, every joint at 0 (the CAD pose)"
TOUCH_M = 0.0005
SAME = 0.02
RING = 9
SLENDER = 3.0
THIN = 10.0
TRIANGLES = 1600
MOST_TRIANGLES = 2000
SIDE2_PER_THICKNESS = 0.2
BEND_CELLS = 6
BEND = 0.1
SHORT = 0.6
EVEN = 0.66
GOOD = 0.8

FIELDS = {
    "name": "Letters, digits, underscore; starts with a letter; not the name of a body.",
    "kind": "wire (a round wire, cable, tube or hose) | sheet (a foil or film of even thickness)",
    "parts": "Selectors as in bodies[].select. A leaf is in a body or in a flexible part, not in both; the build leaves these "
             "leaves out of the shape, collision and mass of every body. The insulation and the core of one wire are one part.",
    "material": "The name of a material, or null when nothing tells it. Never a guess.",
    "ends": "wire only, optional: the two bodies its ends are fixed to, [\"base\", \"head\"]; null for a free end. Left out: the "
            "build takes the body each end touches (inferred).",
    "held_by": "sheet only, optional: the bodies that hold it, [\"base\"]; [] for a loose sheet. Left out: the build takes the "
               "bodies its faces touch (inferred).",
    "status, evidence": "As for bodies; evidence is required.",
}
RULE = ("The build reads the centre line and radius of a wire, or the middle surface and thickness of a sheet, off the CAD and "
        "writes them to flexible.json. A part whose shape gives neither stays rigid in the default body, and report.json "
        "(flexible.kept_rigid) says why.")
NOTE = ("Parts that bend in use (wires, cables, tubes, hoses, foils, films) go into the contract as flexible parts "
        "(flexible[], see rigid://contract), not into a body.")


class Unreadable(ValueError):
    pass


def enabled() -> bool:
    return os.environ.get("CADTWIN_FLEXIBLE") == "1"


def read_shape(kind: str, path: str) -> dict:
    try:
        return {"wire": wire_segments, "sheet": middle_surface}[kind](path)
    except Unreadable as exc:
        return {"problem": str(exc)}


def _xyz(p) -> tuple:
    return p.X(), p.Y(), p.Z()


def _numbered(shape):
    """The number of a face, edge or vertex within a shape, the same from every face it belongs to."""
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape

    numbers = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, numbers)
    return numbers.FindIndex


def _length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _circle(points: np.ndarray) -> tuple | None:
    middle = points.mean(0)
    _, size, axes = np.linalg.svd(points - middle, full_matrices=False)
    if size[1] <= SAME * size[0] or size[2] > SAME * size[1]:
        return None
    flat = (points - middle) @ axes[:2].T
    a, b, c = np.linalg.lstsq(np.c_[2 * flat, np.ones(len(flat))], (flat**2).sum(1), rcond=None)[0]
    radius = math.sqrt(max(c + a * a + b * b, 0.0))
    if np.abs(np.linalg.norm(flat - (a, b), axis=1) - radius).max() > SAME * radius:
        return None
    return middle + a * axes[0] + b * axes[1], radius, axes[2]


def _face_centres(face) -> tuple[np.ndarray, float] | None:
    """The line the centre of the round section of a face runs along, and the radius of that section."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Torus

    surface = BRepAdaptor_Surface(face)
    kind, (u0, u1, v0, v1) = surface.GetType(), BRepTools.UVBounds_s(face)
    if kind == GeomAbs_Plane:
        return None
    best = None
    for along, (low, high), across in ((0, (u0, u1), (v0, v1)), (1, (v0, v1), (u0, u1))):
        def ring(t, along=along, across=across):
            return _circle(np.array([_xyz(surface.Value(t, s) if along == 0 else surface.Value(s, t))
                                     for s in np.linspace(*across, RING)]))

        step, speeds, radii = 1e-3 * (high - low), [], []
        for t in np.linspace(low, high, 7)[1:-1]:
            here, there = ring(t), ring(t + step)
            if here is None or there is None:
                break
            move = there[0] - here[0]
            speeds.append(np.linalg.norm(move))
            radii.append(here[1])
            if speeds[-1] <= 1e-6 * here[1] or abs(move @ here[2]) < 0.9 * speeds[-1]:
                break
        else:
            radius = float(np.mean(radii))
            if np.ptp(radii) <= SAME * radius and (best is None or radius < best[1]):
                best = ring, radius, low, high, 1000 * float(np.mean(speeds))
    if best is None:
        return None
    ring, radius, low, high, length = best
    count = 2 if kind == GeomAbs_Cylinder else 1 + math.ceil(math.degrees(high - low)) if kind == GeomAbs_Torus else \
        int(np.clip(10 * length / radius, 50, 3000))
    rings = [ring(t) for t in np.linspace(low, high, count)]
    if any(r is None or abs(r[1] - radius) > SAME * radius for r in rings):
        return None
    return _thinned(np.array([r[0] for r in rings]), 0.005 * radius), radius


def _thinned(points: np.ndarray, tolerance: float) -> np.ndarray:
    keep, todo = {0, len(points) - 1}, [(0, len(points) - 1)]
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        away = _distances(points[i + 1:j], points[[i, j]])[0]
        k = i + 1 + int(np.argmax(away))
        if away.max() > tolerance:
            keep.add(k)
            todo += [(i, k), (k, j)]
    return points[sorted(keep)]


def wire_segments(path: str) -> dict:
    from OCP.TopoDS import TopoDS

    from .geometry import shape_faces

    found = [s for face in shape_faces(path) if (s := _face_centres(TopoDS.Face_s(face))) is not None]
    return {"segments": found}


def _distances(points: np.ndarray, line: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance of each point to a polyline, and whether its foot lies on the line rather than past one of its ends."""
    a, d = line[:-1], np.diff(line, axis=0)
    t = np.einsum("pid,id->pi", points[:, None] - a, d) / np.maximum((d * d).sum(1), 1e-30)
    away = np.linalg.norm(points[:, None] - (a + np.clip(t, 0, 1)[..., None] * d), axis=2)
    near = away.argmin(1)
    rows = np.arange(len(points))
    foot = t[rows, near]
    past = ((near == 0) & (foot < -1e-6)) | ((near == len(d) - 1) & (foot > 1 + 1e-6))
    return away[rows, near], ~past


def _outside(points: np.ndarray, radius: float, others: list) -> list[np.ndarray]:
    """The stretches of a centre line that do not run inside a wire at least as thick."""
    for line, thick in others:
        for end in (line[0], line[-1]):
            d = np.diff(points, axis=0)
            t = np.einsum("id,id->i", end - points[:-1], d) / np.maximum((d * d).sum(1), 1e-30)
            foot = points[:-1] + t[:, None] * d
            hit = np.flatnonzero((t > 1e-6) & (t < 1 - 1e-6) &
                                 (np.linalg.norm(foot - end, axis=1) + radius <= (1 + 2 * SAME) * thick))
            points = np.insert(points, hit + 1, foot[hit], axis=0)
    inside = np.zeros(len(points) - 1, bool)
    for line, thick in others:
        away, on = _distances((points[1:] + points[:-1]) / 2, line)
        inside |= on & (away + radius <= (1 + 2 * SAME) * thick)
    out, start = [], None
    for k, hidden in enumerate([*inside, True]):
        if not hidden and start is None:
            start = k
        elif hidden and start is not None:
            out.append(points[start:k + 1])
            start = None
    return [p for p in out if _length(p) > 1e-3 * radius]


def _joined(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a then b; where two straight stretches meet at a mitre their axes run past the corner, which is put back."""
    if np.linalg.norm(a[-1] - b[0]) < 1e-9:
        return np.vstack([a, b[1:]])
    d, e, w = a[-1] - a[-2], b[1] - b[0], a[-1] - b[0]
    d, e = d / np.linalg.norm(d), e / np.linalg.norm(e)
    k = d @ e
    if 1 - k * k > 1e-3:
        s, t = (k * (e @ w) - d @ w) / (1 - k * k), (e @ w - k * (d @ w)) / (1 - k * k)
        if s < np.linalg.norm(w) and -t < np.linalg.norm(w) and s > -np.linalg.norm(a[-1] - a[-2]) \
                and t < np.linalg.norm(b[1] - b[0]):
            return np.vstack([a[:-1], (a[-1] + s * d + b[0] + t * e) / 2, b[1:]])
    return np.vstack([a, b])


def centre_line(segments: list) -> tuple[np.ndarray, float]:
    kept: list[tuple[np.ndarray, float]] = []
    for points, radius in sorted(segments, key=lambda s: -s[1]):
        kept += [(piece, radius) for piece in _outside(points, radius, kept)]
    if not kept:
        raise Unreadable("no face of it has a round section that runs along a line")
    lengths = [_length(p) for p, _ in kept]
    radius = max((r for _, r in kept), key=lambda r: sum(n for n, (_, q) in zip(lengths, kept, strict=True)
                                                        if abs(q - r) <= 0.05 * r))
    while len(kept) > 1:
        gap, i, j, x, y = min((float(np.linalg.norm(kept[i][0][x] - kept[j][0][y])), i, j, x, y)
                              for i in range(len(kept)) for j in range(i) for x in (0, -1) for y in (0, -1))
        thick = max(kept[i][1], kept[j][1])
        if gap > 1.5 * thick:
            raise Unreadable(f"its round stretches make {len(kept)} separate lines, not one ({gap * 1000:.2g} mm apart)")
        a, b = kept[i][0], kept[j][0]
        line = _joined(a if x == -1 else a[::-1], b if y == 0 else b[::-1])
        kept = [k for n, k in enumerate(kept) if n not in (i, j)] + [(line, thick)]
    points = kept[0][0]
    if _length(points) < SLENDER * 2 * radius:
        raise Unreadable(f"it is {_length(points) * 1000:.3g} mm long and {2 * radius * 1000:.3g} mm thick, not a long thin wire")
    if np.linalg.norm(points[0] - points[-1]) <= 0.1 * radius:
        raise Unreadable("it is a closed loop and has no ends")
    return points, radius


def _wire(segments: list, mesh: trimesh.Trimesh) -> dict:
    points, radius = centre_line(segments)
    thickest = max(r for _, r in segments)
    centres, areas = mesh.triangles_center, mesh.area_faces
    away = np.concatenate([_distances(centres[k:k + 5000], points)[0] for k in range(0, len(centres), 5000)])
    off = float(areas[away > 1.1 * thickest].sum() / areas.sum())
    if off > 0.05:
        raise Unreadable(f"{off:.0%} of its surface is not on the round wire (a plug or a bracket in the same part)")
    return {"points": points, "radius": radius, "mesh": mesh}


def _side_faces(solid, number) -> tuple[list, float]:
    """The faces of the larger of the two sides of a thin solid, and its thickness."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    from OCP.GProp import GProp_GProps
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopoDS import TopoDS

    from .inventory import _subshapes

    def measure(shape, method) -> float:
        props = GProp_GProps()
        method(shape, props)
        return abs(props.Mass())

    faces = [TopoDS.Face_s(f) for f in _subshapes(solid, TopAbs_FACE)]
    areas = [measure(f, BRepGProp.SurfaceProperties_s) for f in faces]
    guess = 2 * measure(solid, BRepGProp.VolumeProperties_s) / sum(areas)
    if not guess > 0:
        raise Unreadable("it has no closed volume")
    caster = IntCurvesFace_ShapeIntersector()
    caster.Load(solid, 1e-9)
    sides, gaps = [], []
    for k, face in enumerate(faces):
        surface, through = BRepAdaptor_Surface(face), []
        for u, v in _inner_points(face):
            point, normal = _normal(surface, face, u, v)
            if normal is None:
                continue
            caster.PerformNearest(gp_Lin(gp_Pnt(*point), gp_Dir(*(-normal))), 0.01 * guess, 1e6)
            if caster.IsDone() and caster.NbPnt():
                through.append(caster.WParameter(1))
        if through and np.median(through) <= 2 * guess:
            sides.append(k)
            gaps += through
    if not sides:
        raise Unreadable("it is not thin: no two of its faces lie close together")
    thickness = float(np.median(gaps))
    low, high = np.percentile(gaps, (10, 90))
    if low < 0.8 * thickness or high > 1.2 * thickness:
        raise Unreadable(f"its thickness is not even ({low * 1000:.3g} to {high * 1000:.3g} mm)")
    edges = [{number(e) for e in _subshapes(faces[k], TopAbs_EDGE)} for k in sides]
    pairs = [(i, j) for i in range(len(sides)) for j in range(i) if edges[i] & edges[j]]
    rows, columns = zip(*pairs, strict=True) if pairs else ((), ())
    count, group = connected_components(coo_matrix((np.ones(len(pairs)), (rows, columns)), shape=(len(sides),) * 2), False)
    if count != 2:
        raise Unreadable(f"its wide faces make {count} sides, not 2")
    area = [sum(areas[k] for k, g in zip(sides, group, strict=True) if g == side) for side in (0, 1)]
    larger = int(area[1] > area[0] * (1 + 1e-6))
    if math.sqrt(area[larger]) < THIN * thickness:
        raise Unreadable(f"it is {thickness * 1000:.3g} mm thick, too thick for its size to be a sheet")
    return [faces[k] for k, g in zip(sides, group, strict=True) if g == larger], thickness


def _inner_points(face) -> list:
    from OCP.BRepTools import BRepTools

    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    for n in (5, 25):
        at = (np.arange(n) + 0.5) / n
        inside = _classifier(face)
        found = [(u, v) for u in u0 + at * (u1 - u0) for v in v0 + at * (v1 - v0) if inside(u, v)]
        if found:
            return found[::max(1, len(found) // 25)]
    return []


def _classifier(face):
    from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
    from OCP.gp import gp_Pnt2d
    from OCP.TopAbs import TopAbs_IN

    tool = BRepTopAdaptor_FClass2d(face, 1e-9)
    return lambda u, v: tool.Perform(gp_Pnt2d(float(u), float(v))) == TopAbs_IN


def _normal(surface, face, u: float, v: float) -> tuple[np.ndarray, np.ndarray | None]:
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_REVERSED

    point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    surface.D1(float(u), float(v), point, du, dv)
    normal = np.cross(_xyz(du), _xyz(dv))
    size = np.linalg.norm(normal)
    if size < 1e-15:
        return np.array(_xyz(point)), None
    return np.array(_xyz(point)), normal / (-size if face.Orientation() == TopAbs_REVERSED else size)


def _bends(face) -> list[float]:
    """The lengths of the stretches of a face that bend one way; none for a flat one."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools

    surface, (u0, u1, v0, v1) = BRepAdaptor_Surface(face), BRepTools.UVBounds_s(face)
    grid = np.array([[_xyz(surface.Value(u, v)) for v in np.linspace(v0, v1, 65)] for u in np.linspace(u0, u1, 65)])
    found = []
    for lines in (grid[:, ::8], grid.transpose(1, 0, 2)[:, ::8]):
        steps = np.diff(lines, axis=0)
        size = np.linalg.norm(steps, axis=2)
        heading = steps / np.maximum(size, 1e-30)[..., None]
        normal = np.cross(heading[1:], np.gradient(lines, axis=1)[1:-1])
        normal /= np.maximum(np.linalg.norm(normal, axis=2), 1e-30)[..., None]
        turn, size = (np.diff(heading, axis=0) * normal).sum(2).mean(1), size.mean(1)
        for part in np.split(np.arange(len(turn)), np.flatnonzero(np.diff(np.sign(turn))) + 1):
            if abs(turn[part].sum()) > BEND:
                found.append(float(size[part[0]:part[-1] + 2].sum()))
    return found


def _side_mesh(faces: list, number, target: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Triangles over a side, with the normals of the nodes and which of them lie on a crease. Nodes on the edges are shared
    by the faces that meet there."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_REVERSED
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopoDS import TopoDS

    nodes, points, normals, times, triangles, edges = {}, [], [], [], [], {}

    def node(key, point) -> int:
        if key not in nodes:
            nodes[key] = len(points)
            points.append(point)
            normals.append(np.zeros(3))
            times.append(0)
        return nodes[key]

    def edge_nodes(shape) -> tuple[np.ndarray, list[int]]:
        edge = number(shape)
        if edge not in edges:
            ahead = TopoDS.Edge_s(shape.Oriented(TopAbs_FORWARD))
            first, last = (node(("vertex", number(v)), np.array(_xyz(BRep_Tool.Pnt_s(v))))
                           for v in (TopExp.FirstVertex_s(ahead), TopExp.LastVertex_s(ahead)))
            low, high = BRep_Tool.Range_s(ahead)
            if BRep_Tool.Degenerated_s(ahead):
                edges[edge] = np.linspace(low, high, 9), [first] * 9
                return edges[edge]
            curve, dense = BRepAdaptor_Curve(ahead), np.linspace(low, high, 101)
            line = np.array([_xyz(curve.Value(t)) for t in dense])
            steps = np.diff(line, axis=0)
            size = np.linalg.norm(steps, axis=1)
            heading = steps / np.maximum(size, 1e-30)[:, None]
            turn = np.arccos(np.clip((heading[1:] * heading[:-1]).sum(1), -1, 1)).sum()
            count = max(3 if first == last else 1, round(size.sum() / target), math.ceil(turn / (math.pi / 4) - 0.1))
            along = np.interp(np.linspace(0, size.sum(), count + 1), np.r_[0, np.cumsum(size)], dense)
            middle = [node((edge, k), np.array(_xyz(curve.Value(t)))) for k, t in enumerate(along[1:-1])]
            edges[edge] = along, [first, *middle, last]
        return edges[edge]

    for face in faces:
        surface, inside = BRepAdaptor_Surface(face), _classifier(face)
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        us, vs = np.linspace(u0, u1, 65), np.linspace(v0, v1, 65)
        by_u = np.array([[_xyz(surface.Value(u, v)) for v in vs[::8]] for u in us])
        by_v = np.array([[_xyz(surface.Value(u, v)) for u in us[::8]] for v in vs])
        s_of, t_of = (np.r_[0, np.cumsum(np.linalg.norm(np.diff(grid, axis=0), axis=2).mean(1))] for grid in (by_u, by_v))
        uv, ids = [], []
        explorer = TopExp_Explorer(face, TopAbs_EDGE)
        while explorer.More():
            edge = TopoDS.Edge_s(explorer.Current())
            along, own = edge_nodes(edge)
            flat = BRepAdaptor_Curve2d(edge, face)
            uv += [(p.X(), p.Y()) for p in map(flat.Value, along)]
            ids += own
            explorer.Next()
        uv = np.array(uv)
        st = np.c_[np.interp(uv[:, 0], us, s_of), np.interp(uv[:, 1], vs, t_of)]
        _, once = np.unique(np.round(st / (1e-4 * target)), axis=0, return_index=True)
        uv, st, ids = uv[once], st[once], [ids[k] for k in once]
        rows = np.arange(target / 2, t_of[-1], target * math.sqrt(3) / 2)
        lattice = np.array([(s, t) for k, t in enumerate(rows)
                            for s in np.arange(target * (0.5 if k % 2 else 1.0), s_of[-1], target)]).reshape(-1, 2)
        if len(lattice):
            lattice = lattice[cKDTree(st).query(lattice)[0] > 0.6 * target]
        inner = np.c_[np.interp(lattice[:, 0], s_of, us), np.interp(lattice[:, 1], t_of, vs)]
        keep = np.array([inside(*p) for p in inner], bool)
        lattice, inner = lattice[keep], inner[keep]
        ids += [node(("face", number(face), k), np.array(_xyz(surface.Value(*p)))) for k, p in enumerate(inner)]
        uv, st = np.vstack([uv, inner]), np.vstack([st, lattice])
        for k, p in zip(ids, uv, strict=True):
            normal = _normal(surface, face, *p)[1]
            if normal is not None:
                normals[k] += normal
                times[k] += 1
        found = Delaunay(st).simplices
        a, b, c = (st[found[:, k]] for k in range(3))
        area = np.cross(np.c_[b - a, np.zeros(len(a))], np.c_[c - a, np.zeros(len(a))])[:, 2] / 2
        found = np.where((area < 0)[:, None], found[:, ::-1], found)[np.abs(area) > 1e-3 * target**2]
        middle = st[found].mean(1)
        keep = [inside(np.interp(s, s_of, us), np.interp(t, t_of, vs)) for s, t in middle]
        found = np.array(ids)[found[np.array(keep, bool)]]
        triangles.append(found[:, ::-1] if face.Orientation() == TopAbs_REVERSED else found)
    faces_out = np.vstack(triangles)
    faces_out = faces_out[(faces_out[:, 0] != faces_out[:, 1]) & (faces_out[:, 1] != faces_out[:, 2])
                          & (faces_out[:, 0] != faces_out[:, 2])]
    used, faces_out = np.unique(faces_out, return_inverse=True)
    normals = np.array(normals)[used]
    size = np.linalg.norm(normals, axis=1)
    return (np.array(points)[used], faces_out.reshape(-1, 3), normals / size[:, None],
            size < 0.97 * np.array(times)[used])


def _quality(corners: np.ndarray) -> np.ndarray:
    """1 for an equilateral triangle, 0 for a flat one."""
    a, b, c = corners[..., 0, :], corners[..., 1, :], corners[..., 2, :]
    twice = np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    return 2 * math.sqrt(3) * twice / np.maximum(((b - a)**2 + (c - b)**2 + (a - c)**2).sum(-1), 1e-30)


class _Evened:
    """A side mesh without short edges and slivers: details smaller than its triangles go, the rest is smoothed."""

    def __init__(self, points, faces, normals, crease, target):
        self.points, self.normals, self.crease = list(points), list(normals), list(crease)
        self.target, self.moved, self.faces, self.count, self.closed = target, set(), {}, 0, 0
        self.around = defaultdict(set)
        for face in faces.tolist():
            self.add(face)
        self.close_holes()
        self.collapse()
        for _ in range(20):
            if not self.flip(self.poor()) + self.relax(self.poor()):
                break

    def add(self, face) -> None:
        self.count += 1
        self.faces[self.count] = tuple(face)
        for v in face:
            self.around[v].add(self.count)

    def drop(self, key) -> None:
        for v in self.faces.pop(key):
            self.around[v].discard(key)

    def ring(self, v) -> set:
        return {w for key in self.around[v] for w in self.faces[key]} - {v}

    def rim(self, v) -> list:
        """The neighbours of a node along the outline; none inside the sheet."""
        return [w for w in self.ring(v) if len(self.around[v] & self.around[w]) == 1]

    def poor(self) -> list:
        return [key for key, q in zip(self.faces, _quality(self.corners(self.faces.values())), strict=True) if q < GOOD]

    def corners(self, faces) -> np.ndarray:
        return np.array([[self.points[v] for v in face] for face in faces]).reshape(-1, 3, 3)

    def close_holes(self) -> None:
        loops = [(loop, np.array([self.points[v] for v in loop])) for loop in _loops(np.array(list(self.faces.values())))]
        loops.sort(key=lambda row: _length(np.vstack([row[1], row[1][:1]])))
        for loop, ring in loops[:-1]:
            normal = np.mean([self.normals[v] for v in loop], axis=0)
            if _length(np.vstack([ring, ring[:1]])) < 3 * self.target and np.linalg.norm(normal) > 0.7:
                self.closed += 1
                centre = len(self.points)
                self.points.append(ring.mean(0))
                self.normals.append(normal / np.linalg.norm(normal))
                self.crease.append(False)
                self.moved.add(centre)
                for a, b in zip(loop, [*loop[1:], loop[0]], strict=True):
                    self.add((b, a, centre))

    def rank(self, v) -> float:
        """How much of the shape hangs on a node: the inside, a crease, the outline, its corners."""
        rim = self.rim(v)
        if not rim:
            return float(self.crease[v])
        if len(rim) != 2:
            return math.inf
        a, b = self.points[v] - self.points[rim[0]], self.points[rim[1]] - self.points[v]
        return 3 - float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)) + 5 * self.crease[v]

    def collapse(self) -> None:
        done = True
        while done:
            edges = {tuple(sorted((f[k], f[k - 1]))) for f in self.faces.values() for k in range(3)}
            sizes = sorted((float(np.linalg.norm(self.points[a] - self.points[b])), a, b) for a, b in edges)
            done = any([self.merge(a, b) for size, a, b in sizes if size < SHORT * self.target])

    def merge(self, a, b) -> bool:
        shared = self.around[a] & self.around[b]
        if not shared or len(self.ring(a) & self.ring(b)) != len(shared):
            return False
        for keep, gone in sorted(((a, b), (b, a)), key=lambda pair: -self.rank(pair[0])):
            if (self.rim(gone) and len(shared) != 1) or (self.crease[gone] and not self.crease[keep]):
                continue
            old = [self.faces[key] for key in self.around[gone] - shared]
            new = [tuple(keep if v == gone else v for v in face) for face in old]
            if self.same_way(old, new):
                for key in list(self.around[gone]):
                    self.drop(key)
                for face in new:
                    self.add(face)
                return True
        return False

    def same_way(self, old, new) -> bool:
        a, b = (np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]) for c in (self.corners(old), self.corners(new)))
        return bool(np.all((a * b).sum(1) > 0.5 * np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))

    def flip(self, poor) -> int:
        count = self.count
        for key in poor:
            for k in range(3):
                if key not in self.faces:
                    break
                a, b, c = (self.faces[key][(k + n) % 3] for n in range(3))
                other = (self.around[a] & self.around[b]) - {key}
                if not other or (self.crease[a] and self.crease[b]):
                    continue
                d, = set(self.faces[min(other)]) - {a, b}
                old, new = [(a, b, c), (b, a, d)], [(a, d, c), (d, b, c)]
                if not self.around[c] & self.around[d] and self.same_way(old, new) \
                        and _quality(self.corners(new)).min() > _quality(self.corners(old)).min() + 1e-6:
                    for gone in (key, min(other)):
                        self.drop(gone)
                    for face in new:
                        self.add(face)
        return self.count - count

    def relax(self, poor) -> int:
        moves = 0
        for v in {v for key in poor for w in self.faces[key] for v in (w, *self.ring(w))}:
            if self.crease[v] or self.rim(v):
                continue
            faces = [self.faces[key] for key in self.around[v]]
            here, before = self.points[v], _quality(self.corners(faces)).min()
            step = np.mean([self.points[w] for w in self.ring(v)], axis=0) - here
            step -= step @ self.normals[v] * self.normals[v]
            for part in (1, 0.5, 0.25):
                self.points[v] = here + part * step
                if _quality(self.corners(faces)).min() > before + 1e-3:
                    self.moved.add(v)
                    moves += 1
                    break
            else:
                self.points[v] = here
        return moves

    def result(self, sides: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The nodes, those that moved put back on the CAD faces, the triangles and the normals of the nodes."""
        from OCP.BRep import BRep_Builder
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape, BRepExtrema_IsInFace
        from OCP.gp import gp_Pnt
        from OCP.TopoDS import TopoDS, TopoDS_Compound

        side, make = TopoDS_Compound(), BRep_Builder()
        make.MakeCompound(side)
        for face in sides:
            make.Add(side, face)
        for v in self.moved:
            if self.around[v]:
                near = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*self.points[v])).Vertex(), side)
                self.points[v] = np.array(_xyz(near.PointOnShape2(1)))
                if near.SupportTypeShape2(1) == BRepExtrema_IsInFace:
                    face = TopoDS.Face_s(near.SupportOnShape2(1))
                    normal = _normal(BRepAdaptor_Surface(face), face, *near.ParOnFaceS2(1))[1]
                    self.normals[v] = self.normals[v] if normal is None else normal
        used, faces = np.unique(np.array(list(self.faces.values())), return_inverse=True)
        return np.array(self.points)[used], faces.reshape(-1, 3), np.array(self.normals)[used]


def middle_surface(path: str) -> dict:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_SOLID

    from .geometry import _read_brep
    from .inventory import _subshapes

    solids = _subshapes(_read_brep(Path(path)), TopAbs_SOLID)
    if len(solids) != 1:
        raise Unreadable(f"it holds {len(solids)} solids; a sheet is one" if solids else
                         "it is an open surface, which has no thickness")
    merged = ShapeUpgrade_UnifySameDomain(solids[0], True, True, False)
    merged.Build()
    number = _numbered(merged.Shape())
    faces, thickness = _side_faces(merged.Shape(), number)
    props = GProp_GProps()
    for face in faces:
        BRepGProp.SurfaceProperties_s(face, props)
    finest = math.sqrt(props.Mass() / (math.sqrt(3) / 4 * TRIANGLES))
    bends = [bend / BEND_CELLS for face in faces for bend in _bends(face) if bend > finest]
    target = max(finest, min([math.sqrt(SIDE2_PER_THICKNESS * thickness), *bends]))
    best, lowest = None, 0.0
    while True:
        mesh = _Evened(*_side_mesh(faces, number, target), target)
        points, triangles, normals = mesh.result(faces)
        if len(triangles) > MOST_TRIANGLES:
            finest = target = 1.15 * target
            continue
        corners = points[triangles]
        even = float(_quality(corners).min())
        a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
        height = float((np.linalg.norm(np.cross(b - a, c - a), axis=1)
                        / np.linalg.norm([b - a, c - b, a - c], axis=2).max(0)).min())
        if even >= EVEN or best is None or height > lowest:
            best, lowest = {"points": points - normals * thickness / 2, "faces": triangles, "thickness": thickness,
                            "closed": mesh.closed, "even": even}, height
        if even >= EVEN or target == finest:
            return best
        target = max(finest, 0.85 * target)


def _loops(faces: np.ndarray) -> list[list[int]]:
    """The closed edges of a mesh, each as its nodes in order."""
    sides = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, first, times = np.unique(np.sort(sides, axis=1), axis=0, return_index=True, return_counts=True)
    after = dict(sides[first[times == 1]].tolist())
    loops = []
    while after:
        start, here = after.popitem()
        loop = [start]
        while here != start and here in after:
            loop.append(here)
            here = after.pop(here)
        loops.append(loop)
    return loops


def outline(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The longest closed edge of a sheet, in order."""
    return max((points[loop] for loop in _loops(faces)), key=lambda p: _length(np.vstack([p, p[:1]])), default=points[:0])


def read_parts(plan, index, parts: dict, cache, default_body: str | None) -> None:
    """Fill in the shape of every flexible part; one that cannot be read goes back into a rigid body with the reason."""
    from .contract import Body, ContractError

    readable = []
    for part in plan.flexible:
        try:
            part.shape = _read(part, index, parts, cache)
            readable.append(part)
            continue
        except Unreadable as exc:
            reason = str(exc)
        name = default_body or next((b for b in part.attached or [] if b), None)
        if name is None:
            raise ContractError([f"flexible part {part.name}: {reason}; set default_body to keep it as a rigid part"])
        body = plan.bodies.setdefault(name, Body(name, [], default=name == default_body))
        body.leaves = sorted(set(body.leaves) | set(part.leaves))
        plan.kept_rigid.append({"name": part.name, "kind": part.kind, "body": name, "reason": reason,
                                "leaves": [identifier_for(index, leaf) for leaf in part.leaves]})
        plan.issues.append(f"flexible part {part.name} stays rigid in body {name}: {reason}")
    plan.flexible = readable


def _read(part, index, parts: dict, cache) -> dict:
    meshes, segments, sheets = [], [], []
    for leaf in part.leaves:
        row = parts[index.occurrences[leaf]["part_id"]]
        matrix = np.asarray(index.occurrences[leaf]["world_matrix"], float)
        got, mesh = cache.flexible(row, part.kind), cache.part(row).mesh
        if got.get("problem"):
            raise Unreadable(got["problem"])
        if mesh is None:
            raise Unreadable("it has no faces")
        meshes.append(mesh.copy().apply_transform(matrix))
        segments += [(trimesh.transform_points(p, matrix), r) for p, r in got.get("segments", ())]
        sheets.append((got, matrix))
    if part.kind == "wire":
        return _wire(segments, trimesh.util.concatenate(meshes))
    if len(sheets) > 1:
        raise Unreadable(f"it holds {len(sheets)} CAD parts; a sheet is one")
    got, matrix = sheets[0]
    notes = [f"holes smaller than the triangles of its mesh are closed: {got['closed']}"] if got["closed"] else []
    if got["even"] < EVEN:
        notes.append(f"its mesh has a thin triangle (quality {got['even']:.2f}, 1 is equilateral)")
    return {"thickness": got["thickness"], "notes": notes, "mesh": trimesh.Trimesh(
        trimesh.transform_points(got["points"], matrix), got["faces"], process=False)}


def _gap(point: np.ndarray, mesh: trimesh.Trimesh) -> float:
    """Distance of a point to a body; 0 inside it."""
    corners = mesh.triangles - point
    size = np.linalg.norm(corners, axis=2)
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    turn = 2 * np.arctan2(np.einsum("ij,ij->i", a, np.cross(b, c)),
                          size.prod(1) + (a * b).sum(1) * size[:, 2] + (b * c).sum(1) * size[:, 0] + (c * a).sum(1) * size[:, 1])
    if abs(turn.sum()) > 2 * math.pi:
        return 0.0
    near = trimesh.triangles.closest_point(mesh.triangles, np.broadcast_to(point, (len(mesh.faces), 3)))
    return float(np.linalg.norm(near - point, axis=1).min())


def _ends(part, points: np.ndarray, radius: float, shapes: dict) -> tuple[np.ndarray, list, list]:
    reach, tips, notes = radius + TOUCH_M, (points[0], points[-1]), []
    if part.attached is not None:
        gaps = [[0.0 if shapes.get(body) is None else _gap(tip, shapes[body]) for body in part.attached] for tip in tips]
        if gaps[0][1] + gaps[1][0] < gaps[0][0] + gaps[1][1]:
            points, gaps = points[::-1], gaps[::-1]
        ends = [{"body": body, "status": part.status, "from": "contract"} for body in part.attached]
        for k, body in enumerate(part.attached):
            if body is not None and gaps[k][k] > reach:
                notes.append(f"flexible part {part.name}: its end is {gaps[k][k] * 1000:.3g} mm from {body}, which the contract "
                             "names")
        return points, ends, notes
    ends = []
    for tip in tips:
        near = {name: _gap(tip, mesh) for name, mesh in shapes.items() if mesh is not None
                and np.all(tip >= mesh.bounds[0] - reach) and np.all(tip <= mesh.bounds[1] + reach)}
        body = min(near, key=near.get, default=None)
        ends.append({"body": body if body is not None and near[body] <= reach else None, "status": "inferred",
                     "from": "geometry"})
    return points, ends, notes


def _held(part, sheet: trimesh.Trimesh, thickness: float, shapes: dict) -> tuple[list, list]:
    reach, held, notes = thickness / 2 + TOUCH_M, [], []
    weights = np.array([(i, j, 3 - i - j) for i in range(4) for j in range(4 - i)], float) / 3
    samples = np.einsum("wk,tkd->twd", weights, sheet.triangles).reshape(-1, 3)
    nearest = sheet.faces[:, weights.argmax(1)].ravel()
    given = part.attached is not None
    for name in part.attached if given else shapes:
        points = np.zeros(0, int)
        if (mesh := shapes[name]) is not None:
            low, high = mesh.triangles.min(1), mesh.triangles.max(1)
            close = np.all((low <= sheet.bounds[1] + reach) & (high >= sheet.bounds[0] - reach), axis=1)
            if close.any():
                there = trimesh.Trimesh(mesh.vertices, mesh.faces[close], process=False)
                among = np.all((samples >= there.triangles.min((0, 1)) - reach) & (samples <= there.triangles.max((0, 1)) + reach), 1)
                if among.any():
                    away = trimesh.proximity.closest_point(there, samples[among])[1]
                    points = np.unique(nearest[among][away <= reach])
        if len(points):
            held.append({"body": name, "points": points.tolist(), "status": part.status if given else "inferred",
                         "from": "contract" if given else "geometry"})
        elif given:
            notes.append(f"flexible part {part.name}: it does not touch {name}, which the contract names")
    return held, notes


def write(plan, index, output_dir: Path, up: np.ndarray, shape_of) -> dict:
    """Write flexible.json and flexible/; returns the rows and notes for the report."""
    rows, notes, shapes = [], [], {name: shape_of(name) for name in plan.bodies} if plan.flexible else {}
    for part in plan.flexible:
        (output_dir / "flexible").mkdir(exist_ok=True)
        mesh = part.shape["mesh"].copy().apply_transform(up)
        row = {"name": part.name, "kind": part.kind, "material": part.material}
        if part.kind == "wire":
            points, ends, found = _ends(part, trimesh.transform_points(part.shape["points"], up), part.shape["radius"], shapes)
            row.update(radius_m=round(part.shape["radius"], 9), points_m=(points.round(9) + 0.0).tolist(),
                       length_m=round(_length(points), 9), ends=ends, mesh=f"flexible/{part.name}.stl")
            mesh.export(output_dir / row["mesh"])
        else:
            held, found = _held(part, mesh, part.shape["thickness"], shapes)
            found += [f"flexible part {part.name}: {note}" for note in part.shape["notes"]]
            row.update(thickness_m=round(part.shape["thickness"], 9), area_m2=float(mesh.area),
                       outline_m=(outline(mesh.vertices, mesh.faces).round(9) + 0.0).tolist(), held=held,
                       mesh=f"flexible/{part.name}.obj")
            mesh.export(output_dir / row["mesh"], digits=9, include_normals=False)
        rows.append({**row, "leaves": [identifier_for(index, leaf) for leaf in part.leaves], "status": part.status,
                     "evidence": part.evidence})
        notes += found
    write_json(output_dir / "flexible.json", {"schema": SCHEMA, "frame": FRAME, "parts": rows, "kept_rigid": plan.kept_rigid})
    shown = [{k: v for k, v in row.items() if k not in ("points_m", "outline_m", "held")}
             | ({"held": [{**h, "points": len(h["points"])} for h in row["held"]]} if "held" in row else {}) for row in rows]
    return {"parts": shown, "kept_rigid": plan.kept_rigid, "notes": notes}


def describe(row: dict) -> str:
    if row["kind"] == "wire":
        size = f"{2000 * row['radius_m']:.3g} mm across, {1000 * row['length_m']:.4g} mm long"
        where = "from " + " to ".join(e["body"] or "a free end" for e in row["ends"])
    else:
        size = f"{1000 * row['thickness_m']:.3g} mm thick"
        where = "held by " + ", ".join(h["body"] for h in row["held"]) if row["held"] else "held by nothing"
    return f"flexible {row['kind']}, {size}, {where}, material {row['material'] or 'unknown'}"
