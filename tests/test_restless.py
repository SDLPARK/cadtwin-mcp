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
