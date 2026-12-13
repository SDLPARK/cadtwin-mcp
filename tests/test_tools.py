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


def two_finger_tool():
    return {"mount": {"parent": "f", "child": "g"}, "drive": "dl", "open": 0.0, "closed": 0.04,
            "tcp": {"parent": "g", "xyz": [0, 0, 0.1]}, "opening_mm": {"at_open": 80.0, "at_closed": 0.0},
            "joints": [{"name": "dl", "type": "prismatic", "parent": "g", "child": "left", "xyz": [0, 0.04, 0.05], "axis": [0, -1, 0]},
                       {"name": "dr", "type": "prismatic", "parent": "g", "child": "right", "xyz": [0, -0.04, 0.05], "axis": [0, 1, 0],
                        "mimic": {"joint": "dl"}}]}


def test_two_arms_hand_an_item_on_and_each_is_checked():
    # arm A (base at 0,0) swings the item from 0.3 m at 0 deg to 90 deg; arm B (base at 0,0.6) takes it from there
    def one(name, at, turns):
        a = arm(two_finger_tool(), ["j1", "dl"])
        a["kinematics"]["joints"] = [{**ARM[0]}, {"name": "j2", "type": "fixed", "parent": "l1", "child": "f", "xyz": [0.3, 0, 0], "rpy": [np.pi, 0, 0]}]
        P = np.eye(4); P[:3, 3] = at
        a.update(name=name, module=name, pose_m=P.tolist(), frames=[[t, q, g] for t, q, g in turns])
        return a
    A = one("A", (0, 0, 0), [(0.0, 0.0, 0.0), (1.0, 0.0, 0.035), (3.0, np.pi / 2, 0.035), (3.5, np.pi / 2, 0.0), (6.0, 0.0, 0.0)])
    B = one("B", (0, 0.6, 0), [(0.0, 0.0, 0.0), (4.0, -np.pi / 2, 0.0), (5.0, -np.pi / 2, 0.035), (7.0, 0.0, 0.035), (7.5, 0.0, 0.0)])
    tcp = M.arm_at(M.arm_model(A), 0.0)["tcp"]
    item = np.eye(4); item[:3, 3] = tcp[:3, 3] - [0, 0, 0.04]
    entry = {"name": "system", "arms": [A, B], "items": [{"id": "I", "shape": "box", "size_m": [0.03, 0.01, 0.06], "pose_m": item.tolist()}],
             "holds": [{"item": "I", "arm": "A", "link": "g", "t0": 1.0, "t1": 3.0, "pose": item.tolist()},
                       {"item": "I", "arm": "B", "link": "g", "t0": 5.0, "t1": 7.0, "pose": item.tolist()}]}
    out = M.selftest(entry)
    assert set(out["arms"]) == {"A", "B"}
    assert [g["item"] for v in out["arms"].values() for g in v["grips"]] == ["I", "I"]
    assert not [p for p in out["problems"] if "off the item's axis" in p or "pads meet only" in p], out["problems"]
