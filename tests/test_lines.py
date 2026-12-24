import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulator"))
import isaac_motion as M  # noqa: E402


def pose(x=0.0, y=0.0, z=0.0, turn=0.0):
    P = np.eye(4)
    P[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    P[:3, 3] = x, y, z
    return P


def test_a_line_bends_between_what_stays_and_what_moves():
    path = np.array([[0.0, 0, 0], [0, 0, 1.0], [1.0, 0, 1.0]])
    at = M.length_at(path, path)
    assert np.allclose(at, [0, 1, 2])
    got = M.bent(path, at, [(0.0, np.eye(4)), (2.0, pose(x=0.4))])
    assert np.allclose(got, [[0, 0, 0], [0.2, 0, 1], [1.4, 0, 1]])


def test_the_ends_of_a_line_stay_on_a_part_that_turns():
    path, end = np.array([[0.0, 0, 0], [0.5, 0, 0], [1.0, 0, 0]]), pose(turn=1.2) @ pose(x=0.1, z=0.3)
    for w in (0.0, 0.25, 1.0):
        half = M.share(end, w)
        assert np.allclose(half[:3, :3] @ half[:3, :3].T, np.eye(3)) and np.isclose(half[2, 3], 0.3 * w)
    assert np.allclose(M.share(end, 1.0), end) and np.allclose(M.share(end, 0.5) @ M.share(end, 0.5), end)
    got = M.bent(path, M.length_at(path, path), [(0.0, np.eye(4)), (1.0, end)])
    assert np.allclose(got[0], path[0]) and np.allclose(got[-1], (end @ [1.0, 0, 0, 1])[:3])


def test_only_the_solid_that_fills_the_box_of_a_line_goes_with_it():
    def block(lo, hi):
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    sides = np.array([[0, 1, 3], [0, 3, 2], [4, 7, 5], [4, 6, 7], [0, 5, 1], [0, 4, 5], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    # the line, the next line that touches its end, a clip inside its box, and a plate under it
    V = np.vstack([block((0, 0, 0), (1, 0.01, 0.01)), block((1, 0, 0), (2, 0.01, 0.01)), block((0.5, 0.002, 0.002), (0.51, 0.005, 0.008)), block((-1, -1, -1), (3, 2, 0))])
    F, taken = np.vstack([sides + 8 * i for i in range(4)]), np.zeros(len(V), bool)
    line = {"path_m": [[0, 0, 0], [1, 0, 0]], "with": [[None, [[0, 0, 0], [1, 0.01, 0.01]]]]}
    (rows, at), = M.line_points(V, F, line, taken)
    assert set(range(8)) <= set(rows) and set(rows) <= {*range(8), *range(8, 12)} and np.allclose(at, V[rows, 0]) and taken.sum() == len(rows)
    assert M.line_points(V, F, line, taken) == []


def test_a_line_and_its_jacket_are_never_torn():
    ring = np.array([[np.cos(a), np.sin(a)] for a in np.arange(8) * np.pi / 4])
    tube = lambda r: np.array([[x, r * c, r * s] for x in (0.0, 1.0) for c, s in ring])  # noqa: E731
    wall = np.array([f for i in range(8) for j in [(i + 1) % 8] for f in ([i, j, i + 8], [j, j + 8, i + 8])])
    V = np.vstack([tube(0.0015), tube(0.0015), tube(0.0022)])  # the core, and the inner and the outer wall of its jacket
    cap = np.array([f for e in (16, 24) for i in range(8) for j in [(i + 1) % 8] for f in ([e + i, e + j, e + 16 + i], [e + j, e + 16 + j, e + 16 + i])])
    F, box = np.vstack([wall, wall + 16, wall + 32, cap]), lambda r: [[0, -r, -r], [1, r, r]]
    got = M.line_points(V, F, {"path_m": [[0, 0, 0], [1, 0, 0]], "with": [[None, box(0.0015)], [None, box(0.0022)]]}, np.zeros(len(V), bool))
    assert sorted(np.concatenate([r for r, _ in got])) == list(range(48)) and all(np.allclose(at, V[r, 0]) for r, at in got)
