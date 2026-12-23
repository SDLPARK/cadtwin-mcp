import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulator"))
import isaac_motion as M  # noqa: E402


def at(x):
    P = np.eye(4)
    P[0, 3] = x
    return P


def test_the_fastest_moving_body_is_named():
    poses = {"item:A": [at(0.0), at(0.0)], "arm:M08/link3": [at(0.0), at(0.001)], "item:B": [at(0.0), at(0.0001)]}
    got = M.restless(poses, 30.0)
    assert got[0] == "arm:M08/link3" and abs(got[1] - 0.03) < 1e-9
    assert not M.at_rest(poses, 30.0)


def test_every_body_at_rest():
    poses = {"item:A": [at(0.0), at(0.00001)], "item:B": [at(0.0)]}
    assert M.restless(poses, 30.0) is None and M.at_rest(poses, 30.0)


def test_a_job_cut_to_windows_ends_with_them_although_the_arm_frames_go_on():
    arm = {"t": [0.0, 100.0, 26966.0]}
    assert M.run_end({"seconds": 1310.0, "windows": [[0.0, 1310.0]]}, [arm]) == 1310.0
    assert M.run_end({"seconds": 50.0}, [arm]) == 26966.0


def test_an_arm_link_that_flies_off_is_seen_while_the_run_goes():
    nan = np.full((4, 4), np.nan)
    moved = {"arm:link4": (at(0.0), at(0.02)), "arm:link3": (at(0.0), at(0.001)), "arm:link5": (None, at(5.0)), "arm:link6": (at(0.0), nan)}
    got = {nm: v for nm, v, _ in M.fast_links(moved, 960 / 2, set())}
    assert set(got) == {"arm:link4", "arm:link6"}
    assert abs(got["arm:link4"] - 9.6) < 1e-9 and got["arm:link6"] is None
    assert M.fast_links(moved, 960 / 2, {"arm:link4", "arm:link6"}) == []


def test_a_move_is_judged_before_the_next_one_of_its_joint_begins():
    tp = np.arange(0, 3.0, 0.05)
    rec = {"rel": {"u/x": [at(v) for v in np.interp(tp, [0.0, 1.001, 2.0], [0.0, 0.3, 0.6])]}, "moving": [{"urdf": "u", "name": "x", "limit": "model"}],
           "joints": {"u/x": {"type": "prismatic", "axis": [1, 0, 0]}}}
    move = {"urdf": "u", "joint": "x"}
    entry = {"moves": [{**move, "start_s": 0.0, "seconds": 1.001, "from": 0.0, "to": 0.3},  # the plan rounds the start of the next one down
                       {**move, "start_s": 1.0, "seconds": 0.999, "from": 0.3, "to": 0.6}]}
    assert [r["ok"] for r in M.drive_rows(entry, rec, tp, M.joint_table(entry, rec))["moves"]] == [True, True]


def test_a_slip_counts_from_where_the_hand_leaves_its_place():
    t = np.arange(0, 4.0, 0.05)
    link = [at(x) for x in np.interp(t, [2.0, 3.0], [0.0, 0.3])]
    entry = {"item": "i", "link": "hand", "t0": 1.0, "t1": 3.2, "pose": at(0.3).tolist()}

    def held(slides_from):
        off = np.interp(t, [slides_from, slides_from + 0.2], [0.002, 0.0])
        return M.hold_metrics(t, np.array(link), np.array([at(L[0, 3] + d) for L, d in zip(link, off, strict=True)]), entry, 4.0)
    closing, carried = held(1.2), held(2.3)
    assert (closing["slip_mm"], closing["centred_mm"], closing["result"]) == (0.0, 2.0, "carried")
    assert (carried["slip_mm"], carried["centred_mm"], carried["result"]) == (2.0, 0.0, "slipped")


def test_the_wall_of_a_cup_stays_on_its_circle_and_leaves_its_bore_free():
    for (wall, chord, high), (x, y, z), turn in M.cup_wall([0.046, 0.075], {"wall_mm": 2.5, "floor_mm": 4}):
        r = np.hypot(x, y)
        assert abs(np.hypot(r + wall / 2, chord / 2) - 0.023) < 1e-9 and r - wall / 2 > 0.0203
        assert abs(z - high / 2 - 0.004) < 1e-9 and abs(z + high / 2 - 0.075) < 1e-9
        assert abs(np.cos(np.radians(turn)) * r - x) < 1e-9


def test_the_turns_of_a_spin_faster_than_half_a_turn_per_sample_are_counted():
    tp = np.arange(0, 12.0, 1 / 15)
    move = {"urdf": "u", "joint": "x", "start_s": 0.0, "seconds": 11.0, "from": 0.0, "to": 450.0}

    def judged(way, ramp=2.0):
        speed = way * np.interp(tp, [0.0, ramp, 11.0 - ramp, 11.0], [0.0, 50.0, 50.0, 0.0])
        a = np.concatenate([[0.0], np.cumsum(speed[1:] / 15)])
        R = np.tile(np.eye(4), (len(a), 1, 1))
        R[:, 0, 0] = R[:, 1, 1] = np.cos(a)
        R[:, 1, 0], R[:, 0, 1] = np.sin(a), -np.sin(a)
        rec = {"rel": {"u/x": R.tolist()}, "moving": [{"urdf": "u", "name": "x", "limit": "model"}], "joints": {"u/x": {"type": "continuous", "axis": [0, 0, 1]}}}
        entry = {"moves": [{**move, "to": abs(float(a[-1]))}] if way else [move]}
        return M.drive_rows(entry, rec, tp, M.joint_table(entry, rec))["moves"][0]
    assert judged(1)["ok"] is True
    assert judged(-1)["why"].startswith("it went the wrong way")
    assert judged(0)["why"].startswith("it did not move")
    assert judged(1, 0.01)["why"].startswith("not judged")


def test_two_bodies_that_cannot_move_are_listed_and_not_judged():
    def j(kind, parent, child):
        return {"type": kind, "parent": parent, "child": child}
    assert M.still_links({"a": j("fixed", "base", "plate"), "b": j("continuous", "plate", "fan"), "c": j("fixed", "fan", "cap")}) == {"base", "plate"}
    pair = {"min_sep": -0.0186, "min_sep_t": 0.0, "first": 0.0, "last": 0.0, "max_force_n": 0.0, "steps": 1, "rest": True, "rest_min_sep": -0.0186}
    pairs = [{**pair, "a": "M02/base", "b": "arm:link_base"}, {**pair, "a": "M02/base", "b": "arm:link3"}]
    got = M.collision_rows({}, {"contacts": {"pairs": pairs, "still": ["M02/base", "arm:link_base"]}})
    assert got["fixed"] == [{"a": "M02/base", "b": "arm:link_base", "penetration_mm": 18.6}]
    assert [(r["a"], r["b"]) for r in got["rows"]] == [("M02/base", "arm:link3")]


def test_a_thin_sheet_has_broken_edges_and_a_thick_box_does_not():
    V, faces = M.sheet_hull([0.001, 0.025, 0.075])
    assert M.sheet_hull([0.05, 0.04, 0.01]) is None and len(V) == 24 and sorted(len(f) for f in faces) == [3] * 8 + [4] * 18
    assert np.allclose(np.ptp(V, axis=0), [0.001, 0.025, 0.075])
    mesh = trimesh.Trimesh(V, [[f[0], f[k], f[k + 1]] for f in faces for k in range(1, len(f) - 1)])
    assert mesh.is_watertight and mesh.is_winding_consistent and 0.98 * 1.875e-6 < mesh.volume < 1.875e-6
