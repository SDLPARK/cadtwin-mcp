"""Functional-space checks give what testing every piece against every probe gives."""

import numpy as np
import trimesh

from cadtwin.rigid import spaces
from cadtwin.rigid.collision import inside


def every_piece(space, pieces):
    points = spaces.probe_points(space)
    relevant = [mesh for leaves, mesh in pieces if leaves & space["leaves"]]
    if space["kind"] == "void":
        blocked = np.zeros(len(points), bool)
        for mesh in relevant:
            blocked |= inside(mesh, points)
        return {"blocked_indices": np.flatnonzero(blocked).tolist(), "passed": not blocked.any()}
    distance = np.full(len(points), np.inf)
    for mesh in relevant:
        _, d, _ = trimesh.proximity.closest_point(mesh, points)
        d[inside(mesh, points)] = 0.0
        distance = np.minimum(distance, d)
    unsupported = distance > space.get("tolerance_m", 0.001)
    return {"unsupported_indices": np.flatnonzero(unsupported).tolist(), "passed": not unsupported.any(),
            "max_distance_m": float(distance.max()) if np.isfinite(distance).all() else None}


def scene(seed):
    rng = np.random.default_rng(seed)
    pieces = []
    for i in range(60):
        mesh = trimesh.creation.box(extents=rng.uniform(0.005, 0.04, 3)) if i % 3 else \
            trimesh.creation.icosphere(subdivisions=1, radius=rng.uniform(0.004, 0.02))
        mesh.apply_transform(trimesh.transformations.random_rotation_matrix(rng.random(3)))
        mesh.apply_translation(rng.uniform(-0.1, 0.1, 3))
        pieces.append(({f"leaf{i % 4}"}, mesh.convex_hull))
    found = []
    for i in range(40):
        centre, kind = rng.uniform(-0.12, 0.12, 3), ("void", "support")[i % 2]
        at = centre.tolist()
        shape = [{"shape": "box", "min_m": (centre - 0.01).tolist(), "max_m": (centre + 0.01).tolist()},
                 {"shape": "cylinder", "center_m": at, "axis": [0, 0, 1], "radius_m": 0.01, "length_m": 0.02},
                 {"shape": "disk", "center_m": at, "normal": [0, 1, 0], "radius_m": 0.015}][i % 3]
        found.append({"name": f"s{i}", "kind": kind, "leaves": {f"leaf{i % 4}", f"leaf{(i + 1) % 4}"},
                      "shape": shape, "tolerance_m": 0.004})
    return found, pieces


def test_check_matches_testing_every_piece():
    passed = {("void", True): 0, ("void", False): 0, ("support", True): 0, ("support", False): 0}
    for seed in range(4):
        found, pieces = scene(seed)
        results = spaces.check_all(found, pieces)
        for space, result in zip(found, results, strict=True):
            expected = every_piece(space, pieces)
            assert {k: result[k] for k in expected} == expected, space["name"]
            assert result == spaces.check(space, pieces)
            passed[space["kind"], result["passed"]] += 1
    assert passed["void", False] and passed["support", False] and passed["void", True], passed


def test_points_and_no_pieces():
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.02))
    on_top = {"name": "seat", "kind": "support", "leaves": {"a"}, "points_m": [[0, 0, 0.01], [0.2, 0, 0.01]]}
    result = spaces.check(on_top, [({"a"}, box)])
    assert result["unsupported_indices"] == [1] and abs(result["max_distance_m"] - 0.15) < 1e-9
    assert spaces.check({**on_top, "points_m": [[0, 0, 0.0105]]}, [({"a"}, box)])["passed"]
    alone = spaces.check(on_top, [({"b"}, box)])
    assert alone["pieces_checked"] == 0 and alone["unsupported"] == 2 and alone["max_distance_m"] is None
    assert spaces.check({**on_top, "kind": "void"}, [({"b"}, box)])["passed"]
    assert spaces.check_all([], []) == []
