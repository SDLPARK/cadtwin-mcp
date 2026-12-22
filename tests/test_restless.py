import sys
from pathlib import Path

import numpy as np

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
