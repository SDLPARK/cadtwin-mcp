import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulator"))
import isaac_motion as M  # noqa: E402

VIAL = {"id": "V", "shape": "cylinder", "size_m": [0.028, 0.036]}
CAP = {"id": "C", "shape": "cylinder", "size_m": [0.028, 0.012]}


def at(x, y, z):
    P = np.eye(4)
    P[:3, 3] = (x, y, z)
    return P


def row():
    return {"item": "C", "t0": 5.0, "t1": None, "at": at(0.0, 0.0, 0.036).tolist(), "to": {"item": "V", "locked": True}}


def test_item_far_from_a_carrier_without_a_planned_place_is_not_taken():
    far = M.attach_gap({"item": "V", "locked": True}, row(), at(0.9, 0.3, 0.0), at(0.0, 0.0, 0.0), M.touch_reach(CAP, VIAL))
    assert far is not None and far[0] > 900 and "too far to touch" in far[1]


def test_item_on_its_carrier_is_taken():
    assert M.attach_gap({"item": "V", "locked": True}, row(), at(0.001, 0.0, 0.036), at(0.0, 0.0, 0.0), M.touch_reach(CAP, VIAL)) is None


def test_without_sizes_nothing_changes():
    assert M.touch_reach(CAP, {"id": "X"}) is None
    assert M.attach_gap({"item": "V"}, row(), at(0.9, 0.3, 0.0), at(0.0, 0.0, 0.0), None) is None


def test_the_plan_of_an_item_on_another_follows_what_carries_the_other():
    there = {**row(), "at": at(0.11, 0.0, 0.036).tolist(), "rel": at(0.0, 0.0, 0.036).tolist()}
    assert M.attach_gap({"item": "V"}, there, at(0.11, 0.0, 0.037), at(0.11, 0.0, 0.0), None) is None
    assert M.attach_gap({"item": "V"}, there, at(0.11, 0.0, 0.037), at(0.0, 0.0, 0.0), None)[0] == 110.0
