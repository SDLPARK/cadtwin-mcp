import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulator"))
import isaac_motion as M  # noqa: E402


def pose(x, y, z, yaw=0.0):
    P = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    P[:2, :2] = [[c, -s], [s, c]]
    P[:3, 3] = (x, y, z)
    return P


def arm(at):
    kin = {"base": "b", "flange": "f", "joints": [
        {"name": "j1", "type": "revolute", "parent": "b", "child": "l1", "xyz": [0, 0, 0.1], "axis": [0, 0, 1]},
        {"name": "j2", "type": "fixed", "parent": "l1", "child": "f", "xyz": [0.3, 0, 0]}]}
    return {"chain": M.arm_chain(kin), "base": "b", "pose": at, "names": ["j1"], "t": np.array([0.0, 1.0]),
            "q": np.array([[0.0], [math.pi / 2]]), "drive": "j1"}


def test_an_arm_without_a_mount_stays_where_it_was_placed():
    A = arm(pose(1.0, 0.0, 0.8))
    assert M.mounted_base(A, pose(5.0, 5.0, 0.0)) is None
    assert np.allclose(M.arm_at(A, 1.0)["tcp"][:3, 3], [1.0, 0.3, 0.9])


def test_an_arm_on_a_base_follows_the_link_it_rides_on():
    link0, at = pose(2.0, 0.0, 0.3), pose(2.1, 0.0, 0.8)
    A = {**arm(at), "mount_off": np.linalg.inv(link0) @ at}
    assert np.allclose(M.arm_at(A, 0.0, base=M.mounted_base(A, link0))["tcp"], M.arm_at(A, 0.0)["tcp"])
    moved = pose(0.0, 3.0, 0.3, math.pi / 2)
    tcp = M.arm_at(A, 0.0, base=M.mounted_base(A, moved))["tcp"]
    assert np.allclose(tcp[:3, 3], [0.0, 3.4, 0.9])
    assert np.allclose(tcp[:3, 0], [0.0, 1.0, 0.0])
