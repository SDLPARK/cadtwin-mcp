import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulator"))
import isaac_motion as M  # noqa: E402

ARM = [{"name": "j1", "type": "revolute", "parent": "b", "child": "l1", "xyz": [0, 0, 0.1], "axis": [0, 0, 1]},
       {"name": "j2", "type": "fixed", "parent": "l1", "child": "f", "xyz": [0.3, 0, 0]}]


def arm(tool, joints):
    kin = {"base": "b", "flange": "f", "joints": ARM, "tool": tool}
    frames = [[0.0, *[0.0] * len(joints)], [1.0, *[0.0] * len(joints)]]
    return {"kinematics": kin, "joints": joints, "frames": frames, "pose_m": np.eye(4).tolist()}


def test_fingertips_on_sliding_fingers_carry_the_pads():
    tool = {"mount": {"parent": "f", "child": "g"}, "drive": "dl", "open": 0.0, "closed": 0.04,
            "tcp": {"parent": "g", "xyz": [0, 0, 0.1]}, "opening_mm": {"at_open": 80.0, "at_closed": 0.0},
            "joints": [{"name": "dl", "type": "prismatic", "parent": "g", "child": "left", "xyz": [0, 0.04, 0.05], "axis": [0, -1, 0]},
                       {"name": "dr", "type": "prismatic", "parent": "g", "child": "right", "xyz": [0, -0.04, 0.05], "axis": [0, 1, 0],
                        "mimic": {"joint": "dl"}},
                       {"name": "tl", "type": "fixed", "parent": "left", "child": "left_tip", "xyz": [0, 0, 0.04]},
                       {"name": "tr", "type": "fixed", "parent": "right", "child": "right_tip", "xyz": [0, 0, 0.04]}]}
    A = M.arm_model(arm(tool, ["j1", "dl"]))
    assert sorted(A["pads"]) == ["left_tip", "right_tip"]
    assert abs(M.pad_gap(A, M.arm_fk(A["chain"], A["base"], {"dl": 0.0})) - 0.08) < 1e-9


def test_a_vacuum_cup_without_a_drive_is_an_arm_without_pads():
    tool = {"mount": {"parent": "f", "child": "cup"}, "tcp": {"parent": "cup", "xyz": [0, 0, 0.1]},
            "suction": {"parent": "cup", "xyz": [0, 0, 0.1]}, "joints": []}
    A = M.arm_model(arm(tool, ["j1"]))
    assert A["drive"] is None and A["pads"] == {} and M.drive_at(A, 0.5) == 0.0
    assert np.allclose(M.arm_at(A, 0.5)["tcp"][:3, 3], [0.3, 0.0, 0.2])
