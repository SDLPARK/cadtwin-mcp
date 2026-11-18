"""Motion videos of cadtwin packages in Isaac Sim 6.1 (headless; one job file, one video per entry). No cadtwin import.

    python.sh isaac_motion.py --job job.json --out <dir> --ffmpeg <ffmpeg> [--no-video]
    python isaac_motion.py --job job.json --selftest    (no Isaac Sim: checks the arm entries and prints a summary)
    python isaac_motion.py --rejudge <entry>_timeline.json job.json    (no Isaac Sim: the rows of a stored run, judged again)

The exit code is 1 when an entry did not run to its end or a row of its report failed (`failed_entries`, `failed_rows`).

Per entry, on a fresh stage (CPU PhysX, 120 Hz): the package's URDFs as the bench imports them, a floor, lights, one camera.
Every moving joint gets a position drive (the bench's drive_hold_gains, test values, not actuator data) holding its home.
Test: 1 s rest; then each moving joint in turn (in groups of up to 6 when there are more than 8) goes to its upper limit,
holds, goes to its lower limit, holds and returns home (3.6 s); a continuous joint turns once. Loose (detachable) bodies
are left to gravity. Recorded at 30 Hz, replayed through the camera (Replicator rgb), H.264.

An entry may be a whole system: several packages with a `pose_m` each, `boxes` ({name, size_m, pose_m}: a module without
a package, drawn as a static box), `assets` ({name, usd, pose_m}: a robot as Isaac Sim provides it, `usd` relative to
Isaac/Robots under the assets root or --assets-root; it is shown in place with its physics off) and `moves` ({urdf, joint,
from, to, start_s, seconds}: the joints follow these instead of the test above, as flow/system.py writes them from the
workflow).

A joint of a URDF that follows another (`<mimic>`) gets no drive of its own: it is coupled to its leader in PhysX (by the
importer, else by this script), and the report says how far it went for every move of its leader. A drive target of the
job may carry `effort` (the model's limit): the drive then pushes no harder than that (`limit` "model"), else with the
test gains (`limit` "test"). An entry may further have `waves` ({urdf, joint, amplitude, frequency_hz, phase_deg, ramp_s,
start_s, seconds}: the joint swings about where it stands, value + amplitude * env * sin(2 pi f tau + phase); `planned_s`
when the job was cut and the plan's wave is longer), `items` (loose bodies), `attach` ({item, to: {urdf, link} | {item},
t0, t1, at}: the item goes with that body from t0 to t1, its collision off, and is left to gravity after; `at` is where
the plan has the item at t0), `sets` ({item, t, pose}: an item set over without a motion) and `expect` ({row, item, t,
pose}: where an item must be once it was set down). The report then has `drives` and `carries`, every row with `ok` and,
where it failed, `why` in plain words (the tolerances are the constants below GRASP):
  moves       the signed travel of the joint over the move, turn after turn, against to - from (`travel`, `error`,
              `reached`); a move or wave the run did not play is a row too (`ran` false, with the reason)
  waves       over the whole wave: half its spread and its cycles against the same of the command (`achieved`,
              `achieved_hz`, `cycles`); two slides at right angles a quarter period apart are judged as one circle too
              (`orbit`: radius, out_of_round, turns with their sign); `not_run_s` is what a cut job left of the plan
  mimic       the signed travel of a follower against multiplier times that of its leader
  infeasible  a move or wave that asks a joint for more than its velocity limit at its peak
  attach      whether the item was where the plan has it at t0 (`against` plan), else only that it rested and stood as
              at its start (`against` start, and `note` says the plan gave no place)
  expect      where the item stands SET_WAIT_S after the row and whether it rests there; `held` when it is fixed to a
              body then (its place is that body's: kinematic)
`apart` of an entry ([{urdf, link, item}]) names contacts that are not simulated: a body that works on an item standing
on another one, where the simple shape of that other item cannot say whether they meet. The result repeats them.
`level` is per row: dynamic when its joint is driven within its model's effort limit, else kinematic.

An entry with `arm` ({name, usd, pose_m, joints, frames, kinematics}: the pose of the arm's base, rows [t, joint values,
gripper drive] that are linear in between, and the `kinematics` of its robot.json; `usd` lies under the folder `assets`
next to the job file, else under the assets root), `items` ({id, shape, size_m, mass_kg, pose_m}: a cylinder [diameter,
height] or a box [w, d, h], pose = the centre of its bottom face) and `holds` ({item, link, t0, t1, pose}) is a transfer
(CPU PhysX at 960 Hz, 1 s of rest first). The items are loose bodies on the collision shapes of the packages. The arm is
not simulated: its links are drawn where the frames put them. Each finger carries a pad on a slide along the closing
direction, driven to the finger with a force limit. During a hold the gripper closes until the pads are held back (it
stalls on the item, as a gripper with a force limit does), friction carries the item, and from t1 the gripper follows the
frames again and the item is left to gravity. The report has per hold `gripped` (the item goes with the link),
`slip_mm` and `turn_deg` (how far its pose changes in the frame of the link), `set_down_error_mm`, `tilt_deg` and
`at_rest` (where it stands SET_WAIT_S after it is let go, or just before something takes it again, against where the plan
sets it down), `result` (carried, not gripped, slipped, not set down in its place), `ok` and `why`; the last pose of every
item, and the link and joint names found in the arm's USD. GRASP (or `grasp` in the arm) holds the pad and solver values:
test values, not device data.

<entry>_timeline.json holds what was recorded and what `judge` needs to make these rows again without Isaac Sim.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--job", default="")
ap.add_argument("--out", default="")
ap.add_argument("--ffmpeg", default="")
ap.add_argument("--hz", type=int, default=120)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--no-video", "--no-render", action="store_true", help="physics and the report only, no frames")
ap.add_argument("--assets-root", default="", help="where Isaac/Robots lies (default: the assets root Isaac Sim is set up with)")
ap.add_argument("--selftest", action="store_true", help="check the arm entries of the job without Isaac Sim")
ap.add_argument("--rejudge", nargs=2, metavar=("TIMELINE", "JOB"), help="judge a stored <entry>_timeline.json again, without Isaac Sim")
MAIN = __name__ == "__main__"  # imported (the tests): the functions only, no job and no run
args, _ = ap.parse_known_args(None if MAIN else [])
if args.rejudge:
    args.job = args.rejudge[1]
if MAIN and not (args.job and (args.out or args.selftest or args.rejudge)):
    ap.error("--job and --out are required (or --job with --selftest, or --rejudge TIMELINE JOB)")
JOB_PATH = Path(args.job).resolve()
ROOT = JOB_PATH.parent
JOB = json.loads(JOB_PATH.read_text(encoding="utf-8")) if args.job else {}
OUT = Path(args.out).resolve()
if args.out and not (args.selftest or args.rejudge):
    OUT.mkdir(parents=True, exist_ok=True)
T0 = time.monotonic()
# the runner as it is run (this file, line ends aside): a result says which runner moved and judged it
RUNNER = hashlib.sha256(Path(__file__).read_bytes().replace(bytes([13, 10]), bytes([10]))).hexdigest()[:12]
# `of`: the versions the job was made from
REPORT = {"schema": "motion_isaac.v1", "job": JOB.get("name"), "of": JOB.get("of"), "runner": RUNNER, "status": "starting", "entries": {}}
KEEP = ("row", "operation", "module", "turn_of")  # what a move or a wave of the job says about itself goes into its row as it is
REST, SEG, END_REST, GROUP = 1.0, 3.6, 0.5, 6
GAINS = JOB["drive_hold_gains"] if args.job else None
G = 9.81
# the physical grasp of an arm entry: solver, friction and pad drive as in the earlier arm work (arm_261104), test values
GRASP = {"hz": 960, "solver": "TGS", "position_iterations": 16, "velocity_iterations": 2, "pad_position_iterations": 32,
         "contact_offset_m": 0.001, "rest_offset_m": 0.0, "static_friction": 0.5, "dynamic_friction": 0.4,
         "max_depenetration_m_s": 0.05, "min_mass_kg": 0.002, "pad_mass_kg": 0.02, "pad_size_m": [0.004, 0.02, 0.03],
         "stiffness_n_m": 20000.0, "damping_n_s_m": 40.0, "max_force_n": 5.0, "travel_m": 0.008, "stall_m": 0.0008,
         "finger_speed_m_s": 0.1}
# What a row may be off by. Each value lies between what the good rows of the run of 2026-11-16 (check_261116d: 56 moves,
# 2 holds, 11 attach, 6 expect, one orbit) show and what its known failures show; test values, not device data.
MOVE_SETTLE_S = 0.3   # a move is read this long after its end, or when the joint's next move starts
MOVE_TOL_M = 0.0005   # 52 of its 54 slides ended within 0.01 mm of the travel asked; a door asked for 1.57 times its speed limit was 3.8 mm short
MOVE_TOL_RAD = 0.035  # its turning joint stood 0.8 and 0.9 deg from a whole turn then (its drive settles in 0.1 s); it had lost a turn, 6.28 rad
MOVE_TOL_PART = 0.05  # and never more than this part of the travel asked: a joint that stands still always fails
UNWRAP_RAD = 2.5      # a joint that turns further between two samples cannot be followed turn by turn (0.49 rad there)
SPEED_OVER = 1.01     # a peak speed is over the limit from here: the plan rounds its times to 1 ms (four slides there were at 1.005)
WAVE_PROBE, WAVE_MIN = 16, 8  # values of a wave's joint a period: recorded, and needed to count cycles, turns and their direction
WAVE_AMP_TOL = 0.10   # amplitude and radius: its orbit ran 3.5 to 4.8 % under the 2 mm asked
WAVE_ROUND_TOL = 0.10  # the radius of a circle may leave its mean by this part of the radius asked: 1.9 % there, 60 % for a line
WAVE_COUNT_TOL = 0.01  # cycles and turns, and never less than one: 25.00 Hz for 25 there
HOLD_SLIP_MM, HOLD_TURN_DEG = 2.0, 2.0  # a held item in the link's frame: 0.98 mm and 0.002 deg while carried there, 8.3 mm when it stopped short
PLACE_MM, PLACE_DEG = 2.0, 2.0  # an item at its place: its items settled 0.2 mm and 0.02 deg off, the one set down wrong stood 10.0 mm high
SET_WAIT_S = 0.5      # a set-down is read this long after it
REPLAY_MM = 5.0       # the selftest's replay, where nothing falls: an item keeps the clearance it is let go with (1 mm a hold there)
REST_S, REST_MM, REST_DEG = 0.2, 0.2, 0.5  # at rest: so little over so long (a standing item 0.00 mm, one just let go 0.19 mm)


def save(**kv):
    REPORT.update(kv)
    REPORT["wall_s"] = round(time.monotonic() - T0, 1)
    (OUT / "motion_report.json").write_text(json.dumps(REPORT, indent=1, default=str), encoding="utf-8")
    print("MOT " + json.dumps({k: v for k, v in kv.items() if k in ("status", "entry", "phase")})[:300], flush=True)


def smooth(s):
    s = min(max(s, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * s)


def key(name):
    """A joint or link name as it can be compared between the URDF and the stage the importer makes. The importer writes
    a name that is no identifier as tn__<its letters, digits and underscores>_<a code for what it left out>."""
    s = str(name)
    if s.startswith("tn__") and "_" in s[4:]:
        s = s[4:].rsplit("_", 1)[0]
    return "".join(c for c in s.lower() if c.isalnum())


def find_joints(names, lims):
    """URDF joint name -> the index of its joint in the stage. `names`: per joint of the stage (prim name, name of body 0,
    name of body 1). By name; where no name or more than one fits, by the two bodies the joint connects."""
    out = {}
    for n, lim in lims.items():
        ends = (key(lim.get("parent")), key(lim.get("child")))
        named = [i for i, x in enumerate(names) if key(x[0]) == key(n)]
        if len(named) != 1:
            named = [i for i in (named or range(len(names))) if (key(names[i][1]), key(names[i][2])) == ends]
        if len(named) == 1:
            out[n] = named[0]
    return out


def wave_rate(w, tau, h):
    """The speed of a wave tau seconds into it (central difference over 2 h)."""
    return (wave_at(w, tau + h) - wave_at(w, tau - h)) / (2 * h)


def urdf_limits(urdf):
    out = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        lim, mim, ax = j.find("limit"), j.find("mimic"), j.find("axis")
        out[j.get("name")] = {"type": j.get("type"), "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
                              "axis": [float(v) for v in (ax.get("xyz") if ax is not None else "1 0 0").split()],
                              "lower": float(lim.get("lower", 0)) if lim is not None else None,
                              "upper": float(lim.get("upper", 0)) if lim is not None else None,
                              "velocity": float(lim.get("velocity")) if lim is not None and lim.get("velocity") else None,
                              "mimic": None if mim is None else {"joint": mim.get("joint"), "multiplier": float(mim.get("multiplier", 1)),
                                                                 "offset": float(mim.get("offset", 0))}}
    return out


def wave_at(w, tau):
    """How far a wave has swung the joint tau seconds into it (0 outside it)."""
    if not 0.0 <= tau <= w["seconds"]:
        return 0.0
    ramp = w.get("ramp_s") or 0.0
    env = min(1.0, tau / ramp, (w["seconds"] - tau) / ramp) if ramp > 0 else 1.0
    return w["amplitude"] * env * math.sin(2 * math.pi * w["frequency_hz"] * tau + math.radians(w.get("phase_deg") or 0.0))


def fixed_row(attach, item, t):
    """The `attach` row an item goes by at plan time t, or None."""
    return next((x for x in attach if x["item"] == item and x["t0"] <= t and (x["t1"] is None or t < x["t1"])), None)


def fixed_to(attach, item, t):
    """What an item goes with at plan time t: {urdf, link}, {item} or None."""
    return (fixed_row(attach, item, t) or {}).get("to")


def upto(t, x):
    """The last sample at or before time x."""
    return max(int(np.searchsorted(t, x + 1e-6)) - 1, 0)


def since(t, x):
    """The first sample at or after time x."""
    return min(int(np.searchsorted(t, x - 1e-6)), len(t) - 1)


def angle(R):
    """The angle of a rotation matrix in degrees (from its skew part too: exact near zero)."""
    v = [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
    return math.degrees(math.atan2(float(np.linalg.norm(v)) / 2, float(np.trace(R) - 1) / 2))


def joint_path(R, axis, turning):
    """The value of a joint at each of its relative poses R (n x 4 x 4, child in parent), counted from the first: metres
    along its axis, or radians about it turn after turn. `axis` is the URDF's, in the child's frame."""
    R, a = np.asarray(R, float), np.asarray(axis, float) / np.linalg.norm(axis)
    if not turning:
        return (R[:, :3, 3] - R[0, :3, 3]) @ (R[0, :3, :3] @ a)
    D = np.einsum("ji,njk->nik", R[0, :3, :3], R[:, :3, :3])
    s = np.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], axis=1) @ a / 2
    return np.unwrap(np.arctan2(s, (np.trace(D, axis1=1, axis2=2) - 1) / 2))


def arrived(got, step, want, turning):
    """Whether a joint went as far as it was asked and the way it was asked: (ok, why not). `got`: its signed travel,
    `step`: the most it went between two samples."""
    unit, tol = ("rad", MOVE_TOL_RAD) if turning else ("m", MOVE_TOL_M)
    tol = max(min(tol, MOVE_TOL_PART * abs(want)), 1e-5)
    if turning and step > UNWRAP_RAD:
        return False, f"it turned {step:.2f} rad between two samples: its turns cannot be counted"
    if abs(got - want) <= tol:
        return True, None
    said = f"{got:+.5g} {unit} for {want:+.5g}" + (f" ({got / 2 / math.pi:+.2f} turns for {want / 2 / math.pi:+.2f})" if turning and abs(want) > math.pi else "")
    return False, ("it did not move: " if abs(got) <= tol else "it went the wrong way: " if got * want < 0 else "it went ") + said


def too_fast(entry, limit):
    """The moves and waves that ask a joint for more than its velocity limit (`limit`: "<urdf>/<joint>" -> the limit).
    A move follows `smooth`: at its middle it is pi/2 times as fast as on average; a wave peaks at 2 pi f amplitude."""
    out = []
    for kind in ("moves", "waves"):
        for v in entry.get(kind) or []:
            lim = limit.get(f"{v['urdf']}/{v['joint']}")
            if not lim or v["seconds"] <= 0:
                continue
            peak = math.pi / 2 * abs(v["to"] - v["from"]) / v["seconds"] if kind == "moves" else 2 * math.pi * v["frequency_hz"] * v["amplitude"]
            if peak > SPEED_OVER * lim:
                out.append({"urdf": v["urdf"], "joint": v["joint"], "kind": kind[:-1], **({"from": v["from"], "to": v["to"]} if kind == "moves" else {}),
                            **{x: v[x] for x in KEEP[:3] if v.get(x) is not None},
                            "start_s": v["start_s"], "seconds": v["seconds"], "peak_speed": round(peak, 5), "velocity_limit": lim, "ok": False,
                            "why": f"it is asked for {peak:.4g} at its peak, the velocity limit of the joint is {lim:.4g}: no drive follows that"})
    return out


def swing(tau, x, w):
    """A wave as it went, from the joint's values x at tau seconds into it: half its spread at full swing, and its cycles
    (a cycle counts when it passes a quarter of the amplitude on both sides of its middle)."""
    ramp = w.get("ramp_s") or 0.0
    full = (tau >= ramp) & (tau <= w["seconds"] - ramp)
    full = full if full.any() else ~full
    x = x - x[full].mean()
    s = np.sign(x[np.abs(x) >= 0.25 * w["amplitude"]])
    return float(x[full].max() - x[full].min()) / 2, float(np.sum(s[1:] != s[:-1])) / 2


def circle(tau, x, y, w):
    """Two waves at right angles as one path: its mean radius at full swing, the most the radius leaves that mean, and
    its turns from x towards y (counted where it is a tenth of the amplitude out, never over a jump of a quarter turn)."""
    ramp = w.get("ramp_s") or 0.0
    full = (tau >= ramp) & (tau <= w["seconds"] - ramp)
    full = full if full.any() else ~full
    x, y = x - x[full].mean(), y - y[full].mean()
    r = np.hypot(x, y)
    d = (np.diff(np.arctan2(y, x)) + np.pi) % (2 * np.pi) - np.pi
    on = (np.minimum(r[1:], r[:-1]) >= 0.1 * w["amplitude"]) & (np.abs(d) < np.pi / 2)
    return float(r[full].mean()), float(np.abs(r[full] - r[full].mean()).max()), float(d[on].sum()) / 2 / math.pi


def orbits(waves, J, rel):
    """Pairs (i, j) of waves that draw a circle together: two slides of one model, one carried by the other, at right
    angles, with the same amplitude, frequency and time and a quarter period apart."""
    out = []
    for a, wa in enumerate(waves):
        for b in range(a + 1, len(waves)):
            wb, (ka, kb) = waves[b], (f"{w['urdf']}/{w['joint']}" for w in (wa, waves[b]))
            ja, jb = J.get(ka) or {}, J.get(kb) or {}
            if any(wa[k] != wb[k] for k in ("urdf", "amplitude", "frequency_hz", "start_s", "seconds")) or (wa.get("ramp_s") or 0) != (wb.get("ramp_s") or 0) \
                    or round(((wa.get("phase_deg") or 0) - (wb.get("phase_deg") or 0)) % 180) != 90 or not (ja.get("axis") and jb.get("axis")) \
                    or (ja.get("type"), jb.get("type")) != ("prismatic", "prismatic"):
                continue
            inner = (kb, jb, ja) if ja["child"] == jb["parent"] else (ka, ja, jb) if jb["child"] == ja["parent"] else None
            if inner:  # both axes in the frame of the body the two slides share
                k, j, o = inner
                u, v = (np.asarray(x["axis"], float) / np.linalg.norm(x["axis"]) for x in (o, j))
                if abs(u @ (np.asarray(rel[k][0], float)[:3, :3] @ v if rel.get(k) else v)) < 0.02:
                    out.append((a, b))
    return out


def plan_end(entry):
    """The last moment of an entry's plan (after the rest)."""
    ends = [entry.get("seconds") or 0.0] + [v["start_s"] + v["seconds"] for v in (entry.get("moves") or []) + (entry.get("waves") or [])] \
        + [x[k] for x in entry.get("attach") or [] for k in ("t0", "t1") if x.get(k) is not None] \
        + [x["t"] + SET_WAIT_S for x in (entry.get("sets") or []) + (entry.get("expect") or [])]
    return max(ends)


def off(P, goal, kind=None):
    """How far a 4x4 pose is from where it should be: mm, the tilt of its upright in degrees, and its turn about the
    upright (None for a cylinder or an item of no known shape; a box may stand half a turn round, a square one a quarter)."""
    P, goal = np.asarray(P, float), np.asarray(goal, float)
    R, turn = goal[:3, :3].T @ P[:3, :3], None
    if kind and kind.get("shape") != "cylinder":
        s = kind.get("size_m") or [0.0, 1.0]
        whole = 90.0 if abs(s[0] - s[1]) < 1e-9 else 180.0
        turn = abs((math.degrees(math.atan2(R[1, 0], R[0, 0])) + whole / 2) % whole - whole / 2)
    return float(np.linalg.norm(P[:3, 3] - goal[:3, 3])) * 1000, math.degrees(math.atan2(math.hypot(R[0, 2], R[1, 2]), R[2, 2])), turn


def placed(t, M, at, goal, kind=None, rest=True, mm=PLACE_MM):
    """An item at plan time `at` against the 4x4 `goal`, from its poses M at times t: `error_mm`, `tilt_deg`, `yaw_deg`
    (see `off`) against `mm` and PLACE_DEG, and with `rest` whether it has come to rest (`at_rest`: over the REST_S
    before it stays within REST_MM and REST_DEG of where it is then). `ok`, and `why` when not."""
    i = upto(t, at)
    j = min(since(t, t[i] - REST_S), i)
    (err, tilt, turn), now = off(M[i], goal, kind), M[j:i + 1]
    moved = float(np.linalg.norm(now[:, :3, 3] - M[i, :3, 3], axis=1).max()) * 1000
    turned = max(angle(M[i, :3, :3].T @ X[:3, :3]) for X in now)
    still = moved <= REST_MM and turned <= REST_DEG
    bad = [said for said, no in ((f"{err:.1f} mm from its place", err > mm), (f"tilted {tilt:.1f} deg", tilt > PLACE_DEG),
                                 (f"turned {turn or 0:.1f} deg about its upright", turn is not None and turn > PLACE_DEG),
                                 (f"still moving ({moved:.2f} mm and {turned:.1f} deg in its last {REST_S} s)", rest and not still)) if no]
    return {"error_mm": round(err, 2), "tilt_deg": round(tilt, 2), **({} if turn is None else {"yaw_deg": round(turn, 2)}),
            **({"at_rest": still} if rest else {}), "ok": not bad, **({"why": "; ".join(bad)} if bad else {})}


def set_down(t, poses, x, later, attach=(), kind=None):
    """One `expect` from the item's 4x4 poses at plan times t: where it stands SET_WAIT_S after the row (or just before
    something takes it again at `later`) against where the plan puts it, and whether it rests there (see `placed`). An
    item that is fixed to a body at that moment is `held`: its place is that body's, and no rest is asked of it."""
    row = {"row": x.get("row"), "item": x["item"], "t": x["t"]}
    if poses is None:
        return {**row, "error_mm": None, "tilt_deg": None, "ok": False, "why": "the run has no such item"}
    at = min(x["t"] + SET_WAIT_S, later - 0.05 if later is not None else t[-1])
    held = fixed_to(attach, x["item"], at) is not None
    return {**row, **placed(t, np.asarray(poses, float), at, x["pose"], kind, rest=not held), **({"held": True} if held else {})}


def schedule(moving):
    groups = [[m] for m in moving] if len(moving) <= 8 else [moving[i:i + GROUP] for i in range(0, len(moving), GROUP)]
    return [(REST + k * SEG, g) for k, g in enumerate(groups)], REST + len(groups) * SEG + END_REST


def target(j, t, start):
    s, h = t - start, j["home"]
    if j["type"] == "continuous":
        return h + 2 * math.pi * smooth(s / (SEG - 0.4))
    up, dn = h + 0.98 * (j["upper"] - h), h + 0.98 * (j["lower"] - h)
    if s < 1.0:
        return h + (up - h) * smooth(s / 1.0)
    if s < 1.3:
        return up
    if s < 2.5:
        return up + (dn - up) * smooth((s - 1.3) / 1.2)
    if s < 2.8:
        return dn
    return dn + (h - dn) * smooth((s - 2.8) / 0.8)


def prim_name(s):
    return "".join(c if c.isalnum() else "_" for c in s)


def origin(xyz, rpy):
    """A position and roll, pitch, yaw (URDF) as a 4x4."""
    (sr, sp, sy), (cr, cp, cy) = np.sin(rpy), np.cos(rpy)
    m = np.eye(4)
    m[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    m[:3, 3] = xyz
    return m


def quat(R):
    """Rotation matrix -> quaternion (w, x, y, z), from its largest component (safe at half turns)."""
    d = [R[0, 0] + R[1, 1] + R[2, 2], R[0, 0] - R[1, 1] - R[2, 2], R[1, 1] - R[0, 0] - R[2, 2], R[2, 2] - R[0, 0] - R[1, 1]]
    q = np.array([[1 + d[0], R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
                  [R[2, 1] - R[1, 2], 1 + d[1], R[0, 1] + R[1, 0], R[0, 2] + R[2, 0]],
                  [R[0, 2] - R[2, 0], R[0, 1] + R[1, 0], 1 + d[2], R[1, 2] + R[2, 1]],
                  [R[1, 0] - R[0, 1], R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], 1 + d[3]]][int(np.argmax(d))])
    return q / np.linalg.norm(q)


def arm_chain(kin):
    """Every joint of the arm and its tool, parent before child; the tool's mount and the TCP are fixed joints (child `tcp`)."""
    tool = kin.get("tool") or {}
    js = [*kin["joints"], *([{"name": "tool_mount", "type": "fixed", **tool["mount"]}] if tool.get("mount") else []),
          *(tool.get("joints") or []),
          {"name": "tcp_fixed", "type": "fixed", "child": "tcp", **(tool.get("tcp") or {"parent": kin["flange"]})}]
    out, known = [], {kin["base"]}
    while len(out) < len(js):
        step = [j for j in js if j["parent"] in known and j["child"] not in known]
        if not step:
            raise ValueError("kinematics: no path from the base to " + ", ".join(j["child"] for j in js if j["child"] not in known))
        for j in step:
            a = np.array(j.get("axis") or [0, 0, 1], float)
            out.append({**j, "origin": origin(j.get("xyz") or [0, 0, 0], j.get("rpy") or [0, 0, 0]), "axis": a / np.linalg.norm(a)})
            known.add(j["child"])
    return out


def arm_fk(chain, base, value):
    """Joint values {name: value} -> {link: 4x4 in the arm's base frame}; a follower takes the value of its mimic joint."""
    P = {base: np.eye(4)}
    for j in chain:
        m = j.get("mimic")
        q = value.get(m["joint"], 0.0) * m.get("multiplier", 1) + m.get("offset", 0) if m else value.get(j["name"], 0.0)
        M, a = np.eye(4), j["axis"]
        if j["type"] == "prismatic":
            M[:3, 3] = a * q
        elif j["type"] != "fixed":
            K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            M[:3, :3] += math.sin(q) * K + (1 - math.cos(q)) * K @ K
        P[j["child"]] = P[j["parent"]] @ j["origin"] @ M
    return P


def arm_model(arm):
    """An arm of the job as the functions here need it: its joints, its frames as arrays and its two finger pads.

    A finger is a tool link that shifts without turning as the drive closes. Its pad is a 4x4 in the link frame: x = the
    closing direction, z = the tool axis, origin = the middle of the pad face. The faces end at the TCP and stand
    `opening_mm.at_closed` apart on the tool axis when the drive is closed. Their length and width are those the tool
    states (`pads_mm` of the tool: the same the plan of the arm holds an item with), else those of GRASP."""
    kin = arm["kinematics"]
    tool, F, chain = kin.get("tool") or {}, np.asarray(arm["frames"], float), arm_chain(kin)
    pads = tool.get("pads_mm") or {}
    sized = {"pad_size_m": [GRASP["pad_size_m"][0], pads["across"] / 1000, pads["above_grasp"] / 1000]} if pads.get("across") and pads.get("above_grasp") else {}
    unknown = [n for n in arm["joints"] if n not in {j["name"] for j in chain}]
    if F.ndim != 2 or F.shape[1] != 1 + len(arm["joints"]) or unknown or tool.get("drive") not in arm["joints"] \
            or tool.get("open", 0.0) == tool.get("closed", 0.0):
        raise ValueError("an arm needs frames [t, one value per joint], joints the kinematics has (it lacks "
                         f"{unknown}), the gripper drive among them, and the drive's open and closed values")
    A = {"chain": chain, "base": kin["base"], "pose": np.asarray(arm["pose_m"], float), "names": list(arm["joints"]),
         "t": F[:, 0], "q": F[:, 1:], "drive": tool["drive"], "open": tool.get("open", 0.0), "closed": tool.get("closed", 0.0),
         "grasp": {**GRASP, **sized, **(arm.get("grasp") or {})}, "pads": {}}
    Po, Pc = (arm_fk(A["chain"], A["base"], {A["drive"]: A[k]}) for k in ("open", "closed"))
    z, half = Pc["tcp"][:3, 2], (tool.get("opening_mm") or {}).get("at_closed", 0.0) / 2000
    for f in Po:
        d = Pc[f][:3, 3] - Po[f][:3, 3]
        d -= (d @ z) * z
        if np.linalg.norm(d) > 1e-3 and np.allclose(Po[f][:3, :3], Pc[f][:3, :3], atol=1e-6):
            W, a = np.eye(4), d / np.linalg.norm(d)
            W[:3, :3] = np.column_stack([a, np.cross(z, a), z])
            W[:3, 3] = Pc["tcp"][:3, 3] - z * A["grasp"]["pad_size_m"][2] / 2 - a * half
            A["pads"][f], A["stroke"] = np.linalg.inv(Pc[f]) @ W, float(np.linalg.norm(d))
    if len(A["pads"]) != 2:
        raise ValueError(f"expected two fingers that shift without turning as the drive closes, found {list(A['pads'])}")
    return A


def drive_at(A, t):
    return float(np.interp(t, A["t"], A["q"][:, A["names"].index(A["drive"])]))


def arm_at(A, t, grip=None):
    """Link poses in the world at plan time t (the frames are linear in between); `grip` replaces the frames' drive value."""
    v = {n: float(np.interp(t, A["t"], A["q"][:, k])) for k, n in enumerate(A["names"])}
    if grip is not None:
        v[A["drive"]] = grip
    return {ln: A["pose"] @ M for ln, M in arm_fk(A["chain"], A["base"], v).items()}


def pad_gap(A, P):
    """Distance between the two pad faces for the link poses P."""
    (f0, T0), (f1, T1) = A["pads"].items()
    W = P[f0] @ T0
    return float(((P[f1] @ T1)[:3, 3] - W[:3, 3]) @ W[:3, 0])


def grip_step(A, g, want, lag, dg):
    """The drive value one step on: toward `want` by at most dg, but no further closed while the pads are held back."""
    step = float(np.clip(want - g, -dg, dg))
    return g if step * (A["closed"] - A["open"]) > 0 and lag >= A["grasp"]["stall_m"] else g + step


def hold_metrics(t, link, item, hold, t_end, kind=None, mm=PLACE_MM):
    """One hold from 4x4 poses at plan times t. The item must go with the link (`gripped`: at least half as far), keep
    its pose in the frame of the link (`slip_mm`, `turn_deg`: the most it shifts and turns there, against HOLD_SLIP_MM
    and HOLD_TURN_DEG) and end where the plan sets it down (`set_down_error_mm`, `tilt_deg`, `at_rest` as in `placed`,
    SET_WAIT_S after it is let go or just before something takes it again at t_end)."""
    i0 = since(t, hold["t0"])
    i1 = max(upto(t, hold["t1"]), i0)
    T = np.linalg.inv(link[i0:i1 + 1]) @ item[i0:i1 + 1]
    slip = float(np.linalg.norm(T[:, :3, 3] - T[0, :3, 3], axis=1).max()) * 1000
    turn = max(angle(T[0, :3, :3].T @ X[:3, :3]) for X in T)
    far = [float(np.linalg.norm(M[i0:i1 + 1, :3, 3] - M[i0, :3, 3], axis=1).max()) * 1000 for M in (link, item)]
    gripped, firm = far[1] > 0.5 * max(far[0], 4.0), slip <= HOLD_SLIP_MM and turn <= HOLD_TURN_DEG
    down = placed(t, item, min(hold["t1"] + SET_WAIT_S, t_end - 0.05), hold["pose"], kind, mm=mm)
    why = [] if gripped else [f"the item went {far[1]:.1f} mm while the link went {far[0]:.1f} mm"]
    why += [f"it shifted {slip:.1f} mm and turned {turn:.1f} deg in the grip"] if gripped and not firm else []
    why += ["set down " + down["why"]] if gripped and not down["ok"] else []
    return {"item": hold["item"], "link": hold["link"], "t0": hold["t0"], "t1": hold["t1"], "gripped": bool(gripped),
            "rise_mm": round(float(item[i0:i1 + 1, 2, 3].max() - item[i0, 2, 3]) * 1000, 2), "slip_mm": round(slip, 2), "turn_deg": round(turn, 2),
            "set_down_error_mm": down["error_mm"], "tilt_deg": down["tilt_deg"], "at_rest": down["at_rest"], "set_down_ok": down["ok"],
            "result": "not gripped" if not gripped else "slipped" if not firm else "carried" if down["ok"] else "not set down in its place",
            "ok": not why, **({"why": "; ".join(why)} if why else {})}


def transfer_report(entry, t, poses, mm=PLACE_MM):
    """The items and holds of an arm entry from poses {name: 4x4 per time} at plan times t (t = 0: the rest is over)."""
    hs = sorted(entry.get("holds") or [], key=lambda h: h["t0"])
    items, holds, i0, kinds = {}, [], int(np.argmin(np.abs(t))), {i["id"]: i for i in entry.get("items") or []}
    for it in entry.get("items") or []:
        M = np.asarray(poses[f"item:{it['id']}"], float)
        items[it["id"]] = {"final_pose_m": M[-1].round(5).tolist(),
                           "settle_mm": round(float(np.linalg.norm(M[i0, :3, 3] - np.asarray(it["pose_m"], float)[:3, 3])) * 1000, 2)}
    for k, h in enumerate(hs):
        if "arm:" + h["link"] not in poses or f"item:{h['item']}" not in poses:
            holds.append({"item": h["item"], "link": h["link"], "result": "no such item or link", "ok": False, "why": "the run has no such item or link"})
            continue
        later = [x["t0"] for x in hs[k + 1:] if x["item"] == h["item"]] + [x["t0"] for x in entry.get("attach") or []
                                                                            if x["item"] == h["item"] and x["t0"] > h["t1"]]
        holds.append(hold_metrics(t, np.asarray(poses["arm:" + h["link"]], float), np.asarray(poses[f"item:{h['item']}"], float),
                                  h, min(later) if later else t[-1] + 0.05, kinds.get(h["item"]), mm))
    return {"items": items, "holds": holds}


def attach_rows(entry, t, poses, log=None):
    """The `attach` rows of the plan, judged at their t0 (the item is fixed and carried from wherever it is then). With
    `at` (where the plan has the item then) it must be there within PLACE_MM and PLACE_DEG; without it the row can only
    ask that the item stands as at its start and, unless something carried it until then, rests, and `note` says so.
    `log`: what the runner noted at the step it fixed each item (its pose then); else the last sample before t0 is read."""
    plan, items, rows = sorted(entry.get("attach") or [], key=lambda x: x["t0"]), {i["id"]: i for i in entry.get("items") or []}, []
    for x in plan if log is None else log:
        row, M, it = {"item": x["item"], "to": x["to"], "t0": x["t0"], "t1": x.get("t1")}, poses.get(f"item:{x['item']}"), items.get(x["item"])
        if x.get("result") == "no such body" or M is None or it is None:
            rows.append({**row, "result": "no such body", "ok": False, "why": "the run has no such item or body"})
            continue
        M = np.asarray(M, float)
        P = np.asarray(x["pose"], float) if x.get("pose") else M[upto(t, x["t0"])]
        if x.get("at"):
            err, tilt, turn = off(P, x["at"], it)
            bad = [said for said, no in ((f"{err:.1f} mm from where the plan has it", err > PLACE_MM), (f"tilted {tilt:.1f} deg", tilt > PLACE_DEG),
                                         (f"turned {turn or 0:.1f} deg about its upright", turn is not None and turn > PLACE_DEG)) if no]
            row.update(against="plan", off_mm=round(err, 2), tilt_deg=round(tilt, 2), result="attached" if not bad else "not where the plan has it")
        else:
            tilt = off(P, it["pose_m"])[1]
            led = any(y["item"] == x["item"] and y.get("t1") is not None and y["t0"] < x["t0"] - 1e-6 and abs(y["t1"] - x["t0"]) < 0.01
                      for y in [*plan, *(entry.get("holds") or [])])
            rests = led or placed(t, M, x["t0"], M[upto(t, x["t0"])])["at_rest"]
            bad = [said for said, no in ((f"tilted {tilt:.1f} deg from how it stood at its start", tilt > PLACE_DEG), ("still moving", not rests)) if no]
            row.update(against="start", tilt_deg=round(tilt, 2), result="attached" if not bad else "not as it stood at its start",
                       note="the plan does not say where the item is at t0: only that it stands as at its start and rests")
        rows.append({**row, "ok": not bad, **({"why": "; ".join(bad)} if bad else {})})
    return rows


def expect_rows(entry, t, poses):
    """The `expect` rows of the plan (see `set_down`); an item the run does not have is a failed row."""
    attach, items, rows = entry.get("attach") or [], {i["id"]: i for i in entry.get("items") or []}, []
    for x in entry.get("expect") or []:
        nxt = [y["t0"] for y in attach if y["item"] == x["item"] and y["t0"] > x["t"]] + \
            [h["t0"] for h in entry.get("holds") or [] if h["item"] == x["item"] and h["t0"] > x["t"]]
        rows.append(set_down(t, poses.get(f"item:{x['item']}"), x, min(nxt) if nxt else None, attach, items.get(x["item"])))
    return rows


def joint_table(entry, rec):
    """Every joint of the entry's URDFs as "<urdf>/<joint>" -> {type, parent, child, axis, velocity, mimic, ..}: from the
    recording, else from the URDF files beside the job (the timeline of an earlier runner); what a URDF does not say is
    taken from the job's drive targets."""
    out = {k: dict(v) for k, v in (rec.get("joints") or {}).items()}
    for u in entry.get("urdfs") or []:
        if not rec.get("joints") and (ROOT / u["urdf"]).is_file():
            out.update({f"{u['name']}/{n}": v for n, v in urdf_limits(ROOT / u["urdf"]).items()})
        for h in u.get("drive_hold_targets") or []:
            j = out.setdefault(f"{u['name']}/{h['name']}", {"type": h.get("type")})
            j["mimic"], j["velocity"] = j.get("mimic") or h.get("mimic"), j.get("velocity") or h.get("velocity")
    return out


def drive_rows(entry, rec, tp, J):
    """The `drives` of the report from the relative poses of every watched joint (`rel`, at plan times tp): a row per
    move, wave and follower of the plan, the commands no drive can follow (`infeasible`), and the level of each row."""
    by = {f"{m['urdf']}/{m['name']}": m for m in rec.get("moving") or []}
    rel, lost, path, level = rec.get("rel") or {}, rec.get("not_found"), {}, {"model": "dynamic", "test": "kinematic"}
    led = rec["followers"] if "followers" in rec else [
        {"urdf": k.split("/", 1)[0], "joint": k.split("/", 1)[1], "leader": j["mimic"]["joint"], "multiplier": float(j["mimic"].get("multiplier", 1)), "by": None}
        for k, j in J.items() if j.get("mimic") and k in rel]
    D = {"moves": [], "waves": [], "mimic": [], "infeasible": [], "not_found": list(lost or [])}

    def turning(k):
        return (J.get(k) or {}).get("type") != "prismatic"

    def idle(k, v):
        """Why a move or wave of the plan was not played (None: it was)."""
        if k in by:
            return None if v["seconds"] > 0 else "it is given 0 s"
        j = J.get(k)
        return "the job has no such joint" if j is None else f"it follows {j['mimic']['joint']} and has no drive of its own" if j.get("mimic") else \
            "the stage has no joint of this name" if k in (lost or []) else "its model gives it no range to move in" if lost is not None else \
            "it has no drive in this run (no range in its model, or no such joint in the stage)"

    def line(k):
        if k not in path:
            j = J.get(k) or {}
            path[k] = joint_path(rel[k], j["axis"], turning(k)) if rel.get(k) and j.get("axis") else None
        return path[k]

    def went(k, t0, t1, want):
        """A joint between two plan times: (its signed travel, ok, why not)."""
        if line(k) is None:
            return (None, None, "the axis of this joint is not known (no URDF beside the job)") if rel.get(k) else \
                (None, False, "nothing was recorded of this joint: the stage does not have both of its bodies")
        i0, i1 = upto(tp, t0), upto(tp, t1)  # the last sample by each moment: the joint still rests at the first
        got = float(path[k][i1] - path[k][i0])
        return (got, *arrived(got, float(np.abs(np.diff(path[k][i0:i1 + 1])).max()) if i1 > i0 else 0.0, want, turning(k)))

    def follow(k, t0, t1, want, start, lead, src=None, test_s=None):
        """The followers of joint k while it is sent `want`: each against what k itself went in that time, which is what
        a coupling answers for. A leader that was not recorded (an earlier runner) is taken to have gone `want`, unless
        the joint test (`test_s`: the seconds it gives the travel) asked it for more than its velocity limit: then the
        row cannot tell. Neither can it when the leader stood still."""
        mine = [f for f in led if f"{f['urdf']}/{f['leader']}" == k]
        if not mine:
            return
        lim = (J.get(k) or {}).get("velocity")
        went_ = went(k, t0, t1, want)[0] if rel.get(k) else None
        over = went_ is None and test_s and lim and lead.get("limit") == "model" and math.pi / 2 * abs(want) / test_s > SPEED_OVER * lim
        for f in mine:
            exp = f["multiplier"] * (want if went_ is None else went_)
            g, ok, why = went(f"{f['urdf']}/{f['joint']}", t0, t1, exp)
            if over:
                ok, why = None, (f"the joint test asks its leader for {math.pi / 2 * abs(want) / test_s:.4g} at its peak, the velocity limit of the leader "
                                 f"is {lim:.4g}, and the leader was not recorded: the follower cannot be judged against the travel asked")
            elif went_ is not None and abs(went_) <= MOVE_TOL_PART * abs(want):
                ok, why = None, "its leader did not move: the coupling was not tested"
            D["mimic"].append({"urdf": f["urdf"], "joint": f["joint"], "leader": f["leader"], "by": f["by"], "start_s": start, "level": level[lead["limit"]],
                               "expected": round(exp, 5), "moved": None if g is None else round(g, 5),
                               **({} if went_ is None else {"leader_moved": round(went_, 5)}), "ok": ok, **({"why": why} if why else {}),
                               **{x: src[x] for x in KEEP[:3] if src and src.get(x) is not None}})

    used, mv, ws, got = [], entry.get("moves") or [], entry.get("waves") or [], {}
    for v in mv:
        k = f"{v['urdf']}/{v['joint']}"
        row, no = {"urdf": v["urdf"], "joint": v["joint"], "from": v["from"], "to": v["to"], "start_s": v["start_s"], "seconds": v["seconds"],
                   **{x: v[x] for x in KEEP if v.get(x) is not None}}, idle(k, v)
        if v.get("turn_of") is not None:  # the job runs a part of a longer turn: the rest was not run and is not judged
            row["not_run"] = round(v["turn_of"] - v["to"], 6)
        if no:
            D["moves"].append({**row, "ran": False, "error": None, "reached": False, "ok": False, "why": "not run: " + no})
            continue
        t1 = min([v["start_s"] + v["seconds"] + MOVE_SETTLE_S, *(x["start_s"] for x in mv if x is not v and f"{x['urdf']}/{x['joint']}" == k
                                                                   and x["start_s"] >= v["start_s"] + v["seconds"] - 1e-9)])
        g, ok, why = went(k, v["start_s"], t1, v["to"] - v["from"])
        used.append(by[k]["limit"])
        D["moves"].append({**row, "limit": by[k]["limit"], "level": level[by[k]["limit"]], "travel": None if g is None else round(g, 5),
                           "error": None if g is None else round(abs(g - (v["to"] - v["from"])), 5), "reached": bool(ok), "ok": ok, **({"why": why} if why else {})})
        follow(k, v["start_s"], t1, v["to"] - v["from"], v["start_s"], by[k], v)
    played = bool(used or entry.get("attach") or entry.get("sets") or entry.get("expect") or any(not idle(f"{w['urdf']}/{w['joint']}", w) for w in ws))
    for start, group in [] if played or entry.get("arm") else schedule(rec.get("moving") or [])[0]:
        for m in group:  # the joint test: each follower while its leader goes to its upper limit
            if m["type"] != "continuous":
                follow(f"{m['urdf']}/{m['name']}", start - REST, start - REST + 1.15, 0.98 * (m["upper"] - m["home"]), round(start - REST, 2), m, test_s=1.0)
    for n, w in enumerate(ws):
        k, f = f"{w['urdf']}/{w['joint']}", w["frequency_hz"]
        row, no = {"urdf": w["urdf"], "joint": w["joint"], "amplitude": w["amplitude"], "frequency_hz": f, "phase_deg": w.get("phase_deg") or 0,
                   "seconds": w["seconds"], "start_s": w["start_s"], **{x: w[x] for x in KEEP[:3] if w.get(x) is not None}}, idle(k, w)
        D["waves"].append(row)
        if no:
            row.update(ran=False, achieved=None, achieved_hz=None, ok=False, why="not run: " + no)
            continue
        used.append(by[k]["limit"])
        row.update(limit=by[k]["limit"], level=level[by[k]["limit"]], achieved=None, achieved_hz=None)
        if w.get("planned_s", w["seconds"]) > w["seconds"]:  # a job cut from a longer plan: the rest was not run and is not judged
            row.update(planned_s=w["planned_s"], not_run_s=round(w["planned_s"] - w["seconds"], 3))
        s, x = (rec.get("swings") or {}).get(str(n)), []
        if s:  # the wave as the runner probed it; else as the samples of the recording have it
            x = np.unwrap(s["x"]) if turning(k) else np.asarray(s["x"], float)
            tau = s["t0"] + s["dt"] * np.arange(len(x)) - w["start_s"]
        elif line(k) is not None:
            i0, i1 = since(tp, w["start_s"]), upto(tp, w["start_s"] + w["seconds"])
            tau, x = tp[i0:i1 + 1] - w["start_s"], path[k][i0:i1 + 1] - path[k][i0]
        if len(x) < 3:
            blind = not s and line(k) is None and bool(rel.get(k))
            row.update(ok=None if blind else False, why="the axis of this joint is not known (no URDF beside the job)" if blind else
                       "nothing was recorded of this joint")
            continue
        dt = float(np.median(np.diff(tau)))
        got[n] = (tau, x, 1 / dt / f >= WAVE_MIN)
        if not got[n][2]:
            row.update(ok=None, why=f"recorded {1 / dt:.0f} times a second, a wave of {f:g} Hz needs {WAVE_MIN} samples a period: "
                                    "its cycles and its direction cannot be counted")
            continue
        grid = np.arange(0.0, w["seconds"], 1 / WAVE_PROBE / f)
        (half0, n0), (half, cyc), span = swing(grid, np.array([wave_at(w, u) for u in grid]), w), swing(tau, x, w), float(tau[-1] - tau[0])
        bad = [said for said, no in ((f"only {span:.2f} s of its {w['seconds']:g} s were recorded", span < w["seconds"] - 2.5 * dt),
                                     (f"it swings {half:.4g} for {half0:.4g}", abs(half - half0) > WAVE_AMP_TOL * half0),
                                     (f"it made {cyc:g} cycles for {n0:g}", abs(cyc - n0) > max(1.0, WAVE_COUNT_TOL * n0))) if no]
        row.update(achieved=round(half, 6), achieved_hz=round(f * cyc / n0, 3) if n0 else None, cycles=cyc, cycles_expected=n0, judged_s=round(span, 3),
                   ok=not bad, **({"why": "; ".join(bad)} if bad else {}))
    for a, b in orbits(ws, J, rel):
        if a not in got or b not in got:
            continue
        w, (tau, x, fine), y = ws[a], got[a], got[b][1]
        m = min(len(x), len(y))
        rad, dev, turns = circle(tau[:m], x[:m], y[:m], w)
        info, bad = {"radius": round(rad, 6), "out_of_round": round(dev / w["amplitude"], 4), "turns": None, "ok": None}, []
        if fine:
            grid = np.arange(0.0, w["seconds"], 1 / WAVE_PROBE / w["frequency_hz"])
            rad0, _, turns0 = circle(grid, *(np.array([wave_at(ws[i], u) for u in grid]) for i in (a, b)), w)
            back = turns * turns0 < 0 and abs(turns) > 1
            bad = [said for said, no in ((f"its radius is {rad:.4g} for {rad0:.4g}", abs(rad - rad0) > WAVE_AMP_TOL * rad0),
                                         (f"it is no circle: its radius varies by {dev / rad0:.0%}", dev > WAVE_ROUND_TOL * rad0),
                                         (f"it goes round the wrong way: {turns:+.1f} turns for {turns0:+.1f}", back),
                                         (f"it made {turns:+.1f} turns for {turns0:+.1f}", not back and abs(turns - turns0) > max(1.0, WAVE_COUNT_TOL * abs(turns0)))) if no]
            info.update(turns=round(turns, 2), turns_expected=round(turns0, 2), ok=not bad)
        for i, other in ((a, b), (b, a)):
            row = D["waves"][i]
            row["orbit"] = {"with": ws[other]["joint"], **info}
            if bad:
                row.update(ok=False, why="; ".join([*([row["why"]] if row.get("why") else []), f"the path with {ws[other]['joint']}: " + "; ".join(bad)]))
    D["infeasible"] = too_fast(entry, {k: (J.get(k) or {}).get("velocity") for k in by})
    D["limits"] = {k: used.count(k) for k in ("model", "test") if used.count(k)}
    D["level"] = "dynamic" if used and set(used) == {"model"} else "kinematic"
    return D if mv or ws or played or led or lost else None


def notes(entry, rec):
    """What the recording of an earlier runner leaves open when it is judged again."""
    fps = 1 / float(np.median(np.diff(rec["t"])))
    return [said for said, yes in (
        ("joints: axes and velocity limits are read from the URDF files beside the job, not from the run", "joints" not in rec),
        ("joints: those the stage did not have, and whether the importer or the job coupled a follower, are not in the recording", "not_found" not in rec),
        (f"waves: the recording has {fps:.0f} samples a second, not {WAVE_PROBE} a period: only the radius of an orbit can be read where it has fewer than "
         f"{WAVE_MIN} a period", "swings" not in rec and bool(entry.get("waves"))),
        (f"attach: the item's pose is the last of {fps:.0f} samples a second before t0, not its pose at the step it was fixed",
         "attach" not in rec and bool(entry.get("attach")))) if yes]


def judge(entry, rec):
    """What a run of an entry shows, from its recording alone (what the runner writes as <entry>_timeline.json): the
    `drives`, `carries` and `transfer` of the report, every row with `ok` (None: this recording cannot tell) and, where
    it failed, `why`; `notes` when the recording leaves something open."""
    tp, out = np.asarray(rec["t"], float) - rec.get("rest", REST), {}
    D = drive_rows(entry, rec, tp, joint_table(entry, rec))
    if D:
        out["drives"] = D
    if entry.get("attach") or entry.get("expect") or entry.get("sets"):
        out["carries"] = {"attach": attach_rows(entry, tp, rec["poses"], rec.get("attach")), "sets": len(entry.get("sets") or []),
                          "expect": expect_rows(entry, tp, rec["poses"])}
    if entry.get("arm"):
        out["transfer"] = tr = {}
        try:
            tr.update(transfer_report(entry, tp, rec["poses"]))
            A = arm_model(entry["arm"])
            for h in tr["holds"]:  # in the middle of a hold: how far apart the pads stand, the drive value and the frames' value
                if "t0" in h and rec.get("grip"):
                    i = int(np.argmin(np.abs(tp - (h["t0"] + h["t1"]) / 2)))
                    W0, W1 = (np.asarray(rec["poses"][f"pad:{f}"][i]) for f in A["pads"])
                    h.update(pad_gap_mm=round(float((W1[:3, 3] - W0[:3, 3]) @ W0[:3, 0]) * 1000, 2), drive=[rec["grip"][i], round(drive_at(A, tp[i]), 5)])
        except Exception:  # noqa: BLE001 - the recorded poses are kept
            tr["error"] = traceback.format_exc()[-1500:]
    said = notes(entry, rec)
    return {**out, **({"notes": said} if said else {})}


def tally(res):
    """The rows of an entry's report per kind: how many passed, failed or could not be judged, and the failed ones in all."""
    D, K, T = (res.get(k) or {} for k in ("drives", "carries", "transfer"))
    rows = {"move": D.get("moves"), "wave": D.get("waves"), "mimic": D.get("mimic"), "command": D.get("infeasible"),
            "joint": [{"ok": False} for _ in D.get("not_found") or []], "attach": K.get("attach"), "expect": K.get("expect"), "hold": T.get("holds")}
    out = {k: {"passed": sum(r.get("ok") is True for r in v), "failed": sum(r.get("ok") is False for r in v),
               **({"not_judged": n} if (n := sum(r.get("ok") is None for r in v)) else {})} for k, v in rows.items() if v}
    return {"verdicts": out, "failed_rows": sum(v["failed"] for v in out.values()) + bool(T.get("error"))}


def failed_entries(entries):
    """The entries that did not run to their end or have a failed row."""
    return [n for n, e in entries.items() if e.get("status") != "complete" or e.get("failed_rows")]


def selftest(entry):
    """An arm entry without Isaac Sim: its frames, its finger pads, and each hold as if the item were fixed to its link."""
    A = arm_model(entry["arm"])
    t = np.unique(np.r_[np.arange(0.0, A["t"][-1] + 1e-9, 1 / args.fps), [h[k] for h in entry.get("holds") or [] for k in ("t0", "t1")]])
    P = [arm_at(A, x) for x in t]
    items = {i["id"]: i for i in entry.get("items") or []}
    poses = {**{"arm:" + ln: [p[ln] for p in P] for ln in P[0]},
             **{f"item:{k}": [np.asarray(i["pose_m"], float)] * len(t) for k, i in items.items()}}
    ends = [pad_gap(A, arm_fk(A["chain"], A["base"], {A["drive"]: A[k]})) for k in ("open", "closed")]
    speed = float(np.abs(np.diff(A["q"][:, A["names"].index(A["drive"])]) / np.diff(A["t"])).max()) * A["stroke"] / abs(A["closed"] - A["open"])
    out = {"frames": len(A["t"]), "seconds": float(A["t"][-1]), "joints": A["names"], "fingers": list(A["pads"]),
           "pad_gap_mm": {"open": round(ends[0] * 1000, 2), "closed": round(ends[1] * 1000, 2)},
           "finger_speed_mm_s": round(speed * 1000, 1), "grips": [], "problems": []}
    bad, (_, pw, pl) = out["problems"], A["grasp"]["pad_size_m"]
    if np.any(np.diff(A["t"]) <= 0):
        bad.append("the frame times do not increase")
    if speed > A["grasp"]["finger_speed_m_s"]:
        bad.append(f"the frames move a finger at {speed * 1000:.0f} mm/s, the gripper here follows at {A['grasp']['finger_speed_m_s'] * 1000:.0f} mm/s")
    for h in sorted(entry.get("holds") or [], key=lambda h: h["t0"]):
        if h["item"] not in items or "arm:" + h["link"] not in poses:
            continue
        it, link, was = items[h["item"]], poses["arm:" + h["link"]], poses[f"item:{h['item']}"]
        i0, i1 = (int(np.argmin(np.abs(t - h[k]))) for k in ("t0", "t1"))
        poses[f"item:{h['item']}"] = was[:i0] + [link[min(k, i1)] @ np.linalg.inv(link[i0]) @ was[i0] for k in range(i0, len(t))]
        now = arm_at(A, h["t0"])
        W = [now[f] @ T for f, T in A["pads"].items()]
        mid = np.linalg.inv(was[i0]) @ np.r_[(W[0][:3, 3] + W[1][:3, 3]) / 2, 1]
        u, s = np.abs(was[i0][:3, :3].T @ W[0][:3, :3]), it["size_m"]  # the pad's axes (closing, width, length) in the item
        width = s[0] * math.hypot(u[0, 0], u[1, 0]) + s[1] * u[2, 0] if it["shape"] == "cylinder" else float(u[:, 0] @ np.asarray(s))
        half, off = (u[2, 1] * pw + u[2, 2] * pl) / 2, math.hypot(mid[0], mid[1])
        on = min(mid[2] + half, s[-1]) - max(mid[2] - half, 0.0)
        out["grips"].append({"item": h["item"], "pad_gap_mm": round(pad_gap(A, now) * 1000, 2), "item_width_mm": round(width * 1000, 2),
                             "pads_on_item_mm": round(on * 1000, 1), "off_axis_mm": round(off * 1000, 2),
                             "tcp_m": now["tcp"][:3, 3].round(4).tolist()})
        if on < 0.005:
            bad.append(f"{h['item']}: the pads meet only {on * 1000:.1f} mm of the item's height")
        if off > 0.25 * width:
            bad.append(f"{h['item']}: the grip is {off * 1000:.1f} mm off the item's axis")
    rep = transfer_report(entry, t, poses, REPLAY_MM)
    out["holds"] = rep["holds"]
    out["items_end_m"] = {k: [row[3] for row in v["final_pose_m"][:3]] for k, v in rep["items"].items()}
    bad += [f"{h['item']}: {h['result']}" + (f" ({h['why']})" if h.get("why") else "") for h in rep["holds"] if h["result"] != "carried"]
    return out


def plantest(entry):
    """The moves, waves and carries of an entry without Isaac Sim: are they well formed, and what would be played."""
    bad, names = [], {u["name"]: {h["name"]: h for h in u.get("drive_hold_targets") or []} for u in entry.get("urdfs") or []}
    items = {i["id"] for i in entry.get("items") or []}
    for v in (entry.get("moves") or []) + (entry.get("waves") or []):
        h = (names.get(v["urdf"]) or {}).get(v["joint"])
        if h is None:
            bad.append(f"{v['urdf']}/{v['joint']}: no such joint in the job")
        elif h.get("mimic"):
            bad.append(f"{v['urdf']}/{v['joint']} follows {h['mimic']['joint']} and must not be driven")
    for w in entry.get("waves") or []:
        peak = max(abs(wave_at(w, k * w["seconds"] / 2000)) for k in range(2001))
        if w["seconds"] > 2 * (w.get("ramp_s") or 0) + 1 / w["frequency_hz"] and abs(peak - w["amplitude"]) > 0.05 * w["amplitude"]:
            bad.append(f"{w['urdf']}/{w['joint']}: the wave peaks at {peak:g}, not {w['amplitude']:g}")
    for x in entry.get("attach") or []:
        if x["item"] not in items or (x["to"].get("item") and x["to"]["item"] not in items) or (x["to"].get("urdf") and x["to"]["urdf"] not in names):
            bad.append(f"attach {x['item']} to {x['to']}: no such item or URDF")
        if x.get("t1") is not None and x["t1"] < x["t0"]:
            bad.append(f"attach {x['item']}: ends before it starts")
    for x in (entry.get("sets") or []) + (entry.get("expect") or []):
        if x["item"] not in items:
            bad.append(f"{x['item']}: no such item")
    led = {(u["name"], h["mimic"]["joint"]) for u in entry.get("urdfs") or [] for h in u.get("drive_hold_targets") or [] if h.get("mimic")}
    fast = too_fast(entry, {f"{u}/{n}": h.get("velocity") for u, hs in names.items() for n, h in hs.items()})  # a failed row of the run, no fault of the plan's form
    return {"seconds": plan_end(entry), "moves": len(entry.get("moves") or []), "waves": len(entry.get("waves") or []),
            "followers": sum(1 for u in entry.get("urdfs") or [] for h in u.get("drive_hold_targets") or [] if h.get("mimic")),
            "leaders_moved": sum(1 for v in entry.get("moves") or [] if (v["urdf"], v["joint"]) in led),
            "model_limits": sum(1 for u in entry.get("urdfs") or [] for h in u.get("drive_hold_targets") or [] if (h.get("effort") or 0) > 0),
            "attach": len(entry.get("attach") or []), "sets": len(entry.get("sets") or []), "expect": len(entry.get("expect") or []),
            "items": len(items), "problems": bad,
            "over_speed": [f"{x['urdf']}/{x['joint']} at {x['start_s']} s: {x['peak_speed']:g} asked, limit {x['velocity_limit']:g}" for x in fast]}


if args.selftest:
    found = {e["name"]: {**(selftest(e) if e.get("arm") else {"problems": []}), "plan": plantest(e)} for e in JOB["entries"]
             if e.get("arm") or e.get("items") or e.get("waves") or e.get("attach")}
    print(json.dumps(found, indent=1))
    raise SystemExit(1 if any(v["problems"] or v["plan"]["problems"] for v in found.values()) else 0)

if args.rejudge:
    rec = json.loads(Path(args.rejudge[0]).read_text(encoding="utf-8"))
    name = rec.get("entry") or Path(args.rejudge[0]).name.removesuffix("_timeline.json")
    entry = next((e for e in JOB["entries"] if e["name"] == name), None)
    if entry is None:
        raise SystemExit(f"the job has no entry {name}")
    found = judge(entry, rec)
    found = {"entry": name, **tally(found), **found}
    print(json.dumps(found, indent=1))
    raise SystemExit(1 if found["failed_rows"] else 0)


def isaac():
    """The job in Isaac Sim: every entry composed, played, recorded, judged and drawn."""
    global app, FAILED
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": args.width, "height": args.height, "window_width": args.width,
                         "window_height": args.height, "renderer": "RaytracedLighting", "multi_gpu": False, "max_gpu_count": 1,
                         "limit_cpu_threads": 8, "enable_crashreporter": False, "shutdown_watchdog_timeout": 30, "sync_loads": True})
    import carb
    import omni.physx
    import omni.timeline
    import omni.usd
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
    save(status="app_started", startup_s=round(time.monotonic() - T0, 1))

    def gfm(m):
        return Gf.Matrix4d(*np.asarray(m, float).T.reshape(-1).tolist())

    def npm(g):
        return np.array(g, float).T

    def import_urdf(urdf, usd_dir, fixed_base):
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

        usd_dir.mkdir(parents=True, exist_ok=True)
        cfg = URDFImporterConfig(urdf_path=str(urdf), usd_path=str(usd_dir), fix_base=fixed_base, merge_fixed_joints=False,
                                 merge_mesh=False, collision_from_visuals=False, allow_self_collision=False, debug_mode=False)
        ret = Path(str(URDFImporter(cfg).import_urdf()))
        for c in (ret, usd_dir / ret, Path.cwd() / ret):
            if c.is_file():
                return c.resolve()
        return sorted(usd_dir.rglob("*.usd*"), key=lambda p: len(p.parts))[0].resolve()

    def add_items(stage, entry, bodies, gp):
        """The items of an entry as loose bodies; returns the two helpers that make a body and its shape."""
        look = UsdShade.Material.Define(stage, "/World/GripMaterial")
        pm = UsdPhysics.MaterialAPI.Apply(look.GetPrim())
        pm.CreateStaticFrictionAttr(gp["static_friction"])
        pm.CreateDynamicFrictionAttr(gp["dynamic_friction"])
        pm.CreateRestitutionAttr(0.0)

        def body(path, M, kinematic, mass, iterations):
            prim = UsdGeom.Xform.Define(stage, path).GetPrim()
            x = UsdGeom.Xformable(prim)
            x.ClearXformOpOrder()
            x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*M[:3, 3]))
            x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*quat(M[:3, :3])))
            UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(kinematic)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
            if kinematic:
                return None
            prb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            prb.CreateSolverPositionIterationCountAttr(int(iterations))
            prb.CreateSolverVelocityIterationCountAttr(int(gp["velocity_iterations"]))
            prb.CreateMaxDepenetrationVelocityAttr(float(gp["max_depenetration_m_s"]))
            return prb

        def shape(path, kind, size, centre, rgb):
            if kind == "cylinder":
                g = UsdGeom.Cylinder.Define(stage, path)
                g.CreateAxisAttr("Z")
                g.CreateRadiusAttr(size[0] / 2)
                g.CreateHeightAttr(size[1])
                UsdGeom.Xformable(g).AddTranslateOp().Set(Gf.Vec3d(*centre))
            else:
                g = UsdGeom.Cube.Define(stage, path)
                g.CreateSizeAttr(1.0)
                x = UsdGeom.Xformable(g)
                x.AddTranslateOp().Set(Gf.Vec3d(*centre))
                x.AddScaleOp().Set(Gf.Vec3f(*size))
            g.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
            UsdPhysics.CollisionAPI.Apply(g.GetPrim()).CreateCollisionEnabledAttr(True)
            pc = PhysxSchema.PhysxCollisionAPI.Apply(g.GetPrim())
            pc.CreateContactOffsetAttr(gp["contact_offset_m"])
            pc.CreateRestOffsetAttr(gp["rest_offset_m"])
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(look, UsdShade.Tokens.weakerThanDescendants, "physics")

        UsdGeom.Xform.Define(stage, "/World/Items")
        for it in entry.get("items") or []:
            path, s = f"/World/Items/item_{prim_name(it['id'])}", [float(v) for v in it["size_m"]]
            prb = body(path, np.asarray(it["pose_m"], float), False, max(float(it.get("mass_kg") or 0.0), gp["min_mass_kg"]), gp["position_iterations"])
            if entry.get("arm"):
                prb.CreateEnableCCDAttr(True)
            rb = UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(path))
            rb.CreateVelocityAttr(Gf.Vec3f(0, 0, 0))
            rb.CreateAngularVelocityAttr(Gf.Vec3f(0, 0, 0))
            shape(f"{path}/shape", it["shape"], s, (0.0, 0.0, s[-1] / 2), (0.85, 0.55, 0.2))
            bodies[f"item:{it['id']}"] = path
        return body, shape

    def add_arm(stage, entry, bodies, body, shape):
        """An arm entry's finger pads on their carriers, and the arm's USD (inactive until the frames are drawn)."""
        arm = entry["arm"]
        A = arm_model(arm)
        gp, P0 = A["grasp"], arm_at(A, 0.0)
        UsdGeom.Xform.Define(stage, "/World/Grip")
        (th, pw, pl), jaws, pads, groups = gp["pad_size_m"], {}, {}, {}
        for f, T in A["pads"].items():  # a kinematic carrier at the pad's place on the finger, the pad on a slide along x
            jaws[f], pads[f] = (f"/World/Grip/{prim_name(f)}_{k}" for k in ("jaw", "pad"))
            body(jaws[f], P0[f] @ T, True, 0.01, 0)
            body(pads[f], P0[f] @ T, False, gp["pad_mass_kg"], gp["pad_position_iterations"]).CreateDisableGravityAttr(True)
            shape(f"{pads[f]}/shape", "box", (th, pw, pl), (-th / 2, 0.0, 0.0), (0.15, 0.15, 0.17))
            pj = UsdPhysics.PrismaticJoint.Define(stage, f"/World/Grip/{prim_name(f)}_slide")
            pj.CreateBody0Rel().SetTargets([Sdf.Path(jaws[f])])
            pj.CreateBody1Rel().SetTargets([Sdf.Path(pads[f])])
            pj.CreateAxisAttr("X")
            for pos, rot in ((pj.CreateLocalPos0Attr, pj.CreateLocalRot0Attr), (pj.CreateLocalPos1Attr, pj.CreateLocalRot1Attr)):
                pos(Gf.Vec3f(0, 0, 0))
                rot(Gf.Quatf(1, 0, 0, 0))
            pj.CreateLowerLimitAttr(-gp["travel_m"])
            pj.CreateUpperLimitAttr(gp["travel_m"])
            # The fingers of a gripper are geared together: what they hold stands in their middle. Two pads that each push
            # with a force at its limit leave the item anywhere between them (job 760: 0.62 mm off the middle after the
            # carry, one pad 1.49 mm back and the other 0.25). So the pads hold by their springs: the closing force is
            # reached when they are held back by `stall_m`, and the limit of the drive lies beyond their travel.
            stiff = min(gp["stiffness_n_m"], gp["max_force_n"] / gp["stall_m"])
            dr = UsdPhysics.DriveAPI.Apply(pj.GetPrim(), "linear")
            dr.CreateTypeAttr("force")
            dr.CreateStiffnessAttr(stiff)
            dr.CreateDampingAttr(gp["damping_n_s_m"])
            dr.CreateMaxForceAttr(stiff * gp["travel_m"])
            dr.CreateTargetPositionAttr(0.0)
            bodies[f"jaw:{f}"], bodies[f"pad:{f}"] = jaws[f], pads[f]
        for nm, paths in (("modules", [f"/World/{u['name']}" for u in entry["urdfs"]]), *((prim_name(f), [p]) for f, p in pads.items())):
            groups[nm] = UsdPhysics.CollisionGroup.Define(stage, f"/World/Groups/{nm}")
            rel = groups[nm].GetCollidersCollectionAPI().CreateIncludesRel()
            for p in paths:
                rel.AddTarget(Sdf.Path(p))
        first, second = (groups[prim_name(f)] for f in pads)  # the pads touch the items only
        for a, b in ((first, groups["modules"]), (first, second), (second, groups["modules"])):
            a.CreateFilteredGroupsRel().AddTarget(b.GetPath())
        asset, links, path = {"usd": None}, {}, f"/World/{prim_name(arm['name'])}"
        try:
            root = ROOT / "assets" if (ROOT / "assets").is_dir() else args.assets_root
            if not root:
                from isaacsim.storage.native import get_assets_root_path
                root = get_assets_root_path()
            asset["usd"] = f"{root}/{arm['usd']}"
            prim = UsdGeom.Xform.Define(stage, path).GetPrim()
            prim.GetReferences().AddReference(asset["usd"])
            if not prim.GetChildren():
                raise FileNotFoundError(asset["usd"])
            x = UsdGeom.Xformable(prim)
            x.ClearXformOpOrder()
            x.AddTransformOp().Set(gfm(A["pose"]))
            names = arm["kinematics"].get("usd") or {}
            found = {p.GetName(): p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
            joints = sorted({p.GetName() for p in Usd.PrimRange(prim) if p.IsA(UsdPhysics.Joint)})
            xc, off = UsdGeom.XformCache(), {}
            for ln, M in arm_fk(A["chain"], A["base"], {}).items():  # every joint at 0, as the USD is authored
                p = found.get((names.get("links") or {}).get(ln) or ln)
                if p:
                    W, M = npm(xc.GetLocalToWorldTransform(p)), A["pose"] @ M
                    turn = math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(W[:3, :3].T @ M[:3, :3]) - 1) / 2))))
                    links[ln], off[ln] = str(p.GetPath()), [round(float(np.linalg.norm(W[:3, 3] - M[:3, 3])) * 1000, 3), round(turn, 3)]
            asset.update(links_found=sorted(found), joints_found=joints, links_used=links, fk_vs_usd_mm_deg=off,
                         links_not_found=[j["child"] for j in A["chain"] if j["child"] not in links],
                         joints_not_found=[n for n in A["names"] if ((names.get("joints") or {}).get(n) or n) not in joints])
            prim.SetActive(False)
        except Exception:  # noqa: BLE001 - the physics does not need the arm's USD
            asset["error"] = traceback.format_exc()[-1500:]
            if stage.GetPrimAtPath(path).IsValid():
                stage.GetPrimAtPath(path).SetActive(False)
        pts = np.array([M[:3, 3] for t in np.arange(0.0, A["t"][-1] + 0.1, 0.1) for M in arm_at(A, t).values()]
                       + [np.asarray(m, float)[:3, 3] for m in [i["pose_m"] for i in entry.get("items") or []]
                          + [h["pose"] for h in entry.get("holds") or []]])
        return {"A": A, "jaws": jaws, "pads": pads, "links": links, "prim": path if links else None, "asset": asset,
                "lo": pts.min(0) - 0.06, "hi": pts.max(0) + 0.06}

    def compose(entry):
        usd_dir = OUT / "usd" / entry["name"]
        stage_path = usd_dir / "scene.usda"
        stage = Usd.Stage.CreateNew(str(stage_path))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
        world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
        stage.SetDefaultPrim(world)
        for item in entry["urdfs"]:
            usd = import_urdf(ROOT / item["urdf"], usd_dir / item["name"], item["fixed_base"])
            prim = UsdGeom.Xform.Define(stage, f"/World/{item['name']}").GetPrim()
            prim.GetReferences().AddReference(str(usd))
            if "Physics" in prim.GetVariantSets().GetNames():
                vs = prim.GetVariantSets().GetVariantSet("Physics")
                names = list(vs.GetVariantNames())
                vs.SetVariantSelection("physx" if "physx" in names else ("physics" if "physics" in names else names[0]))
            x = UsdGeom.Xformable(prim)
            x.ClearXformOpOrder()
            x.AddTransformOp().Set(gfm(item.get("pose_m") or np.eye(4)))
        for b in entry.get("boxes") or []:
            cube = UsdGeom.Cube.Define(stage, f"/World/{b['name']}")
            cube.CreateSizeAttr(1.0)
            cube.CreateDisplayColorAttr([Gf.Vec3f(0.62, 0.66, 0.72)])
            UsdGeom.Xformable(cube).AddTransformOp().Set(gfm(np.asarray(b["pose_m"], float) @ np.diag([*b["size_m"], 1.0])))
        bodies = {}
        for p in Usd.PrimRange(world):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                bodies.setdefault(p.GetName() if p.GetName() not in bodies else str(p.GetPath())[7:].replace("/", "."), str(p.GetPath()))
        placed, missing = [], []
        for a in entry.get("assets") or []:  # a robot from Isaac Sim's own assets: shown where it stands, its physics off
            try:
                root = args.assets_root
                if not root:
                    from isaacsim.storage.native import get_assets_root_path
                    root = get_assets_root_path()
                u = a["usd"]
                url = u if "://" in u or Path(u).is_absolute() else f"{root}/{u}" if u.startswith("Isaac/") else f"{root}/Isaac/Robots/{u}"
                prim = UsdGeom.Xform.Define(stage, f"/World/{a['name']}").GetPrim()
                prim.GetReferences().AddReference(url)
                if not prim.GetChildren():
                    raise FileNotFoundError(url)
                x = UsdGeom.Xformable(prim)
                x.ClearXformOpOrder()
                x.AddTransformOp().Set(gfm(a.get("pose_m") or np.eye(4)))
                for p in Usd.PrimRange(prim):
                    if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                        p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                    if p.HasAPI(UsdPhysics.RigidBodyAPI):
                        UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
                    if p.IsA(UsdPhysics.Joint):
                        UsdPhysics.Joint(p).CreateJointEnabledAttr(False)
                placed.append({"name": a["name"], "usd": url})
            except Exception as e:  # noqa: BLE001
                missing.append(f"{a.get('name')}: {type(e).__name__}: {e}"[:200])
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(world).ComputeAlignedRange()
        lo, hi = np.array(box.GetMin()), np.array(box.GetMax())
        tools = add_items(stage, entry, bodies, {**GRASP, **((entry.get("arm") or {}).get("grasp") or {})}) if entry.get("items") or entry.get("arm") else None
        grip = add_arm(stage, entry, bodies, *tools) if entry.get("arm") else None
        floor = UsdGeom.Cube.Define(stage, "/World/Floor")
        floor.CreateSizeAttr(1.0)
        floor.CreateDisplayColorAttr([Gf.Vec3f(0.80, 0.80, 0.78)])
        fm = np.diag([max(4.0, 3 * float(max(hi - lo))), max(4.0, 3 * float(max(hi - lo))), 0.02, 1.0])
        fm[:3, 3] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] - 0.0005 - 0.01]
        UsdGeom.Xformable(floor).AddTransformOp().Set(gfm(fm))
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(450.0)
        sun = UsdLux.DistantLight.Define(stage, "/World/Key")
        sun.CreateIntensityAttr(1100.0)
        sun.CreateAngleAttr(1.0)
        sun.AddRotateXYZOp().Set(Gf.Vec3f(-50, 15, 30))
        cam = UsdGeom.Camera.Define(stage, "/World/Camera")
        cam.CreateFocalLengthAttr(30.0)
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
        if grip:  # the camera frames the arm's sweep too
            lo, hi = np.minimum(lo, grip["lo"]), np.maximum(hi, grip["hi"])
        c, e = (lo + hi) / 2, float(max(hi - lo))
        s = e / 0.55  # the model fills about half of the frame
        eye = c + np.array([0.60, -0.84, 0.50]) * s
        tgt = c + np.array([-0.02, -0.16, -0.06]) * s
        UsdGeom.Xformable(cam).AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)).GetInverse())
        moving, maps = [], {"links": {}, "joints": {}, "followers": [], "not_found": []}
        for item in entry["urdfs"]:
            lims = urdf_limits(ROOT / item["urdf"])
            root = stage.GetPrimAtPath(f"/World/{item['name']}")
            jp = [p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint)]

            def body(p, rel):
                t = p.GetRelationship(rel).GetTargets() if p.GetRelationship(rel) else []
                return t[0].name if t else ""

            at = find_joints([(p.GetName(), body(p, "physics:body0"), body(p, "physics:body1")) for p in jp], lims)
            joints = {key(n): jp[i] for n, i in at.items()}
            maps["links"].update({(item["name"], key(p.GetName())): str(p.GetPath()) for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)})
            maps["joints"].update({(item["name"], n): {**v, "urdf": item["name"]} for n, v in lims.items()})
            for hold in item.get("drive_hold_targets") or []:
                prim, lim = joints.get(key(hold["name"])), lims.get(hold["name"]) or {}
                if prim is None:
                    maps["not_found"].append(f"{item['name']}/{hold['name']}")
                    continue
                axis = "linear" if hold["type"] == "prismatic" else "angular"
                home, mim = float(hold["target"]), lim.get("mimic") or hold.get("mimic")
                if mim:  # a follower: coupled to its leader, no drive of its own
                    lead, by = joints.get(key(mim["joint"])), "importer"
                    if not any(str(a).startswith("PhysxMimicJointAPI") for a in prim.GetAppliedSchemas()) and lead is not None:
                        tok = [f"rot{str(x.GetAttribute('physics:axis').Get() or 'X')}" for x in (prim, lead)]
                        api, by = PhysxSchema.PhysxMimicJointAPI.Apply(prim, tok[0]), "job"
                        api.CreateReferenceJointRel().SetTargets([lead.GetPath()])
                        api.CreateReferenceJointAxisAttr(tok[1])
                        api.CreateGearingAttr(-float(mim["multiplier"]))  # PhysX: q + gearing * q_leader + offset = 0
                        api.CreateOffsetAttr(-float(mim["offset"]) if axis == "linear" else -math.degrees(float(mim["offset"])))
                    for a in ("linear", "angular"):
                        if prim.HasAPI(UsdPhysics.DriveAPI, a):
                            UsdPhysics.DriveAPI(prim, a).CreateStiffnessAttr(0.0)
                            UsdPhysics.DriveAPI(prim, a).CreateDampingAttr(0.0)
                    maps["followers"].append({"urdf": item["name"], "joint": hold["name"], "leader": mim["joint"], "multiplier": float(mim["multiplier"]),
                                              "by": by if lead is not None else "no leader found"})
                    continue
                real = isinstance(hold.get("effort"), (int, float)) and hold["effort"] > 0
                typ = lim.get("type") or hold["type"]
                drive = UsdPhysics.DriveAPI.Apply(prim, axis)
                drive.CreateTypeAttr("force")
                # a joint without ends is driven by its speed alone: a position target is read within one turn, so a
                # target of more than a turn sends the joint back (job 760: 0.67 turns for 2)
                drive.CreateStiffnessAttr(0.0 if typ == "continuous" else float(GAINS[f"{axis}_stiffness"]))
                drive.CreateDampingAttr(float(GAINS[f"{axis}_damping"]))
                drive.CreateMaxForceAttr(float(hold["effort"] if real else GAINS["max_force"]))
                drive.CreateTargetPositionAttr(home if axis == "linear" else math.degrees(home))
                if home:
                    PhysxSchema.JointStateAPI.Apply(prim, axis).CreatePositionAttr(home if axis == "linear" else math.degrees(home))
                if typ == "continuous" or (lim.get("lower") is not None and lim["upper"] - lim["lower"] > 1e-6):
                    moving.append({"name": hold["name"], "urdf": item["name"], "path": str(prim.GetPath()), "axis": axis, "type": typ, "home": home,
                                   "lower": lim.get("lower"), "upper": lim.get("upper"), "limit": "model" if real else "test"})
        maps["apart"] = []
        for x in entry.get("apart") or []:  # an item is a simple shape here: a body that works on what stands on it would push it
            link, item = maps["links"].get((x["urdf"], key(x["link"]))), bodies.get(f"item:{x['item']}")
            if link and item:
                UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(item)).CreateFilteredPairsRel().AddTarget(Sdf.Path(link))
                maps["apart"].append({"urdf": x["urdf"], "link": x["link"], "item": x["item"]})
        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(G)
        pxs = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        pxs.CreateEnableGPUDynamicsAttr(False)
        pxs.CreateBroadphaseTypeAttr("MBP")
        pxs.CreateTimeStepsPerSecondAttr(rate(entry, grip))
        if grip:
            pxs.CreateSolverTypeAttr(grip["A"]["grasp"]["solver"])
            pxs.CreateEnableCCDAttr(True)
        stage.GetRootLayer().Save()
        return stage_path, bodies, moving, {"bbox_min": lo.round(4).tolist(), "bbox_max": hi.round(4).tolist(),
                                             "eye": eye.round(4).tolist(), "target": tgt.round(4).tolist(),
                                             **({"assets": placed} if placed else {}), **({"assets_missing": missing} if missing else {})}, grip, maps

    def rate(entry, grip):
        """Physics steps per second: the grasp's with an arm, else enough for the fastest wave (16 steps a period)."""
        fast = max([w["frequency_hz"] for w in entry.get("waves") or []], default=0.0)
        return grip["A"]["grasp"]["hz"] if grip else max(args.hz, args.fps * math.ceil(16 * fast / args.fps))

    def mat(v):
        x, y, z, w = np.asarray(v["rotation"], float) / np.linalg.norm(v["rotation"])
        m = np.eye(4)
        m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        m[:3, 3] = np.asarray(v["position"], float)
        return m

    def run_entry(entry):
        name = entry["name"]
        res = {"name": name, "status": "starting"}
        if entry.get("arm"):  # what is known stays in the report when a later step fails
            REPORT["entries"][name] = res
        stage_path, bodies, moving, view, grip, maps = compose(entry)
        hz = rate(entry, grip)
        ctx = omni.usd.get_context()
        ctx.open_stage(str(stage_path))
        for _ in range(20):
            app.update()
        stage = ctx.get_stage()
        settings = carb.settings.get_settings()
        settings.set("/physics/updateToUsd", True)
        settings.set("/rtx/post/aa/op", 3)
        from isaacsim.core.experimental.utils import app as app_utils
        from isaacsim.core.simulation_manager import SimulationManager
        from omni.kit.loop import _loop as omni_loop

        loop = omni_loop.acquire_loop_interface()
        loop.set_manual_step_size(1.0 / hz)
        loop.set_manual_mode(True)
        SimulationManager.set_device("cpu")
        tl = omni.timeline.get_timeline_interface()
        tl.set_auto_update(True)
        app_utils.play()
        SimulationManager.initialize_physics()
        for _ in range(5):
            app.update()
        px = omni.physx.get_physx_interface()
        sim_if = omni.physx.get_physx_simulation_interface()
        plan, t_end = schedule(moving)
        by = {(m["urdf"], m["name"]): m for m in moving}  # what the plan has beyond these is not played: `drive_rows` says so row by row
        moves = [(REST + v["start_s"], v["seconds"], by[(v["urdf"], v["joint"])], v["from"], v["to"])
                 for v in entry.get("moves") or [] if (v["urdf"], v["joint"]) in by and v["seconds"] > 0]
        waves = [(REST + w["start_s"], w, by[(w["urdf"], w["joint"])]) for w in entry.get("waves") or []
                 if (w["urdf"], w["joint"]) in by and w["seconds"] > 0]
        attach, sets, items = entry.get("attach") or [], sorted(entry.get("sets") or [], key=lambda x: x["t"]), [i["id"] for i in entry.get("items") or []]
        played = bool(moves or waves or attach or sets or entry.get("expect"))
        if played:
            plan, t_end = [], REST + plan_end(entry) + END_REST
        attr = {m["path"]: stage.GetPrimAtPath(m["path"]).GetAttribute(f"drive:{m['axis']}:physics:targetPosition") for m in moving}
        # a joint that swings is sent its speed too: a position target alone lags and loses amplitude at the wave's frequency
        rate_attr = {m["path"]: UsdPhysics.DriveAPI(stage.GetPrimAtPath(m["path"]), m["axis"]).CreateTargetVelocityAttr() for _, _, m in waves}
        spin = {m["path"]: UsdPhysics.DriveAPI(stage.GetPrimAtPath(m["path"]), m["axis"]).CreateTargetVelocityAttr()
                for m in moving if m["type"] == "continuous"}  # joints without ends: sent their speed at every step
        base = {m["path"]: m["home"] for m in moving}  # where a joint is sent, before its waves
        swung = {m["path"] for _, _, m in waves}
        rec = {"t": [], "poses": {n: [] for n in bodies}, "rel": {}}
        watch = {}  # (urdf, joint) -> the paths of its parent and child, for what the report measures
        for u, j in {(m["urdf"], m["name"]) for _, _, m, _, _ in moves} | {(m["urdf"], m["name"]) for _, _, m in waves} \
                | {(f["urdf"], f[k]) for f in maps["followers"] for k in ("joint", "leader")}:
            lim = maps["joints"].get((u, j)) or {}
            pc = [maps["links"].get((u, key(lim.get(k)))) for k in ("parent", "child")]
            if all(pc):
                watch[(u, j)], rec["rel"][f"{u}/{j}"] = pc, []
        nth = {id(w): n for n, w in enumerate(entry.get("waves") or [])}
        probes = [{"n": nth[id(w)], "x": [], "pc": watch.get((m["urdf"], m["name"])), "every": max(1, int(hz // (WAVE_PROBE * w["frequency_hz"]))),
                   "axis": (maps["joints"].get((m["urdf"], m["name"])) or {}).get("axis"), "turning": m["type"] != "prismatic"} for _, w, m in waves]
        ipath = {i: bodies[f"item:{i}"] for i in items if f"item:{i}" in bodies}
        iops = {i: tuple(UsdGeom.Xformable(stage.GetPrimAtPath(pth)).GetOrderedXformOps()[:2]) for i, pth in ipath.items()}
        goes, rel, fixed_log = dict.fromkeys(ipath), {}, []

        def place(i, M, still=False):
            move, turn = iops[i]
            move.Set(Gf.Vec3d(*M[:3, 3]))
            turn.Set(Gf.Quatd(*quat(M[:3, :3])))
            if still:
                rb = UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(ipath[i]))
                rb.CreateVelocityAttr().Set(Gf.Vec3f(0, 0, 0))
                rb.CreateAngularVelocityAttr().Set(Gf.Vec3f(0, 0, 0))

        def loose(i, yes):
            UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(ipath[i])).CreateKinematicEnabledAttr().Set(not yes)
            for c in Usd.PrimRange(stage.GetPrimAtPath(ipath[i])):
                if c.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(yes)

        def carry_items(tp):
            """Every item that goes with something is set where that stands (its collision off); one that is let go is left to gravity."""
            now = {}

            def where(to):
                if to.get("item"):
                    return now.get(to["item"]) if to["item"] in now else mat(px.get_rigidbody_transformation(ipath[to["item"]])) if to["item"] in ipath else None
                pth = maps["links"].get((to["urdf"], key(to["link"])))
                return mat(px.get_rigidbody_transformation(pth)) if pth else None

            order = sorted(ipath, key=lambda i: bool((fixed_to(attach, i, tp) or {}).get("item")))
            for i in order:
                to = fixed_to(attach, i, tp)
                if to != goes[i]:
                    T = where(to) if to else None
                    if to and T is None:
                        fixed_log.append({"item": i, "to": to, "t0": round(tp, 3), "result": "no such body"})
                        to = None
                    if to:  # fixed where it is; `attach_rows` judges that against where the plan has it (`at`)
                        was = mat(px.get_rigidbody_transformation(ipath[i]))
                        rel[i] = np.linalg.inv(T) @ was
                        fixed_log.append({"item": i, "to": to, "t0": round(tp, 3), "t1": None, "result": "attached",
                                          "at": fixed_row(attach, i, tp).get("at"), "pose": was.round(6).tolist()})
                    elif goes[i]:
                        for x in fixed_log:
                            if x["item"] == i and x.get("result") == "attached" and x.get("t1") is None:
                                x["t1"] = round(tp, 3)
                        place(i, mat(px.get_rigidbody_transformation(ipath[i])), still=True)
                    loose(i, not to)
                    goes[i] = to
                if to:
                    T = where(to)
                    if T is not None:
                        now[i] = T @ rel[i]
                        place(i, now[i])
            while sets and sets[0]["t"] <= tp:
                x = sets.pop(0)
                if x["item"] in ipath and not goes.get(x["item"]):
                    M = np.asarray(x["pose"], float).copy()
                    M[2, 3] += 0.0002
                    place(x["item"], M, still=True)

        if grip:  # the fingers' carriers follow the frames after the rest; the drive value g stalls on what the pads meet
            A, holds = grip["A"], entry.get("holds") or []
            plan, t_end = [], max(REST + A["t"][-1], REST + plan_end(entry)) + END_REST
            ops = {f: tuple(UsdGeom.Xformable(stage.GetPrimAtPath(p)).GetOrderedXformOps()[:2]) for f, p in grip["jaws"].items()}
            g, last, dg = drive_at(A, 0.0), {}, A["grasp"]["finger_speed_m_s"] / hz * abs(A["closed"] - A["open"]) / A["stroke"]
            rec.update(grip=[], pad_mm=[])

            def pad_offset(f):
                J, D = (mat(px.get_rigidbody_transformation(grip[k][f])) for k in ("jaws", "pads"))
                return float((D[:3, 3] - J[:3, 3]) @ J[:3, 0])
        every = max(1, hz // args.fps)
        n = int(round(t_end * hz))
        stepped = 0
        for k in range(n + 1):
            t = k / hz
            if grip:
                want = A["closed"] if any(h["t0"] <= t - REST < h["t1"] for h in holds) else drive_at(A, t - REST)
                g = grip_step(A, g, want, -sum(pad_offset(f) for f in ops) / len(ops), dg)
                P = arm_at(A, t - REST, g)
                for f, (move, turn) in ops.items():
                    M = P[f] @ A["pads"][f]
                    q = quat(M[:3, :3])
                    last[f] = q = -q if f in last and q @ last[f] < 0 else q
                    move.Set(Gf.Vec3d(*M[:3, 3]))
                    turn.Set(Gf.Quatd(*q))
            turning, h = dict.fromkeys(spin, 0.0), 0.5 / hz
            for start, group in plan:
                if start <= t < start + SEG:
                    for m in group:
                        q = target(m, t, start)
                        attr[m["path"]].Set(q if m["axis"] == "linear" else math.degrees(q))
                        if m["path"] in turning:
                            turning[m["path"]] += (target(m, t + h, start) - target(m, t - h, start)) / (2 * h)
            for start, sec, m, a, b in moves:
                if start <= t <= start + sec:
                    base[m["path"]] = q = a + (b - a) * smooth((t - start) / sec)
                    if m["path"] in turning:
                        turning[m["path"]] += (b - a) * (smooth((t + h - start) / sec) - smooth((t - h - start) / sec)) / (2 * h)
                    if m["path"] not in swung:
                        attr[m["path"]].Set(q if m["axis"] == "linear" else math.degrees(q))
            for pth, dq in turning.items():
                if pth not in swung:
                    spin[pth].Set(math.degrees(dq))
            for pth in swung:  # a joint with waves: where it is sent, and what its waves add at this moment
                m = next(m for _, _, m in waves if m["path"] == pth)
                q = base[pth] + sum(wave_at(w, t - start) for start, w, mm in waves if mm["path"] == pth)
                dq = turning.get(pth, 0.0) + sum(wave_rate(w, t - start, 0.5 / hz) for start, w, mm in waves if mm["path"] == pth)
                attr[pth].Set(q if m["axis"] == "linear" else math.degrees(q))
                rate_attr[pth].Set(dq if m["axis"] == "linear" else math.degrees(dq))
            if ipath:
                carry_items(max(t - REST, 0.0))
            sim_if.flush_changes()
            for (start, w, _), pr in zip(waves, probes, strict=True):  # every wave over its whole time, WAVE_PROBE values of its joint a period
                if pr["pc"] and pr["axis"] and k % pr["every"] == 0 and start <= t <= start + w["seconds"]:
                    A_, B_ = (mat(px.get_rigidbody_transformation(x)) for x in pr["pc"])
                    M = np.linalg.inv(A_) @ B_
                    pr.setdefault("t0", t)
                    pr["x"].append(float(joint_path([pr.setdefault("M0", M), M], pr["axis"], pr["turning"])[1]))
            if k % every == 0:
                rec["t"].append(round(t, 4))
                for (u, j), pc in watch.items():
                    A_, B_ = (mat(px.get_rigidbody_transformation(x)) for x in pc)
                    rec["rel"][f"{u}/{j}"].append((np.linalg.inv(A_) @ B_).round(6).tolist())
                for nm, path in bodies.items():
                    rec["poses"][nm].append(mat(px.get_rigidbody_transformation(path)).round(5).tolist())
                if grip:
                    rec["grip"].append(round(g, 5))
                    rec["pad_mm"].append([round(pad_offset(f) * 1000, 3) for f in ops])
                    for ln, M in P.items():
                        rec["poses"].setdefault("arm:" + ln, []).append(M.round(5).tolist())
                    if k % (60 * every) == 0:
                        save(entry=name, phase=f"physics {t:.0f}/{t_end:.0f} s")
            if k < n:
                SimulationManager.step(steps=1, update_fabric=SimulationManager.is_fabric_enabled())
                stepped += 1
        tl.stop()
        for _ in range(3):
            app.update()
        plan_out = [[round(s, 2), [m["name"] for m in g]] for s, g in plan] or \
            [[round(s, 2), [f"{m['urdf']}/{m['name']}"]] for s, _, m, _, _ in moves]
        if entry.get("windows"):  # a job cut out of a longer plan: which seconds of the plan it runs, one after the other
            res["windows"] = entry["windows"]
        if entry.get("owners"):  # which module of the design each articulation of the entry belongs to, as the job says it
            res["owners"] = entry["owners"]
        if maps.get("apart"):
            res["apart"] = maps["apart"]
        res.update(status="physics_done", bodies=bodies, moving=moving, view=view, steps=stepped, steps_planned=n, plan=plan_out, hz=hz,
                   physics_wall_s=round(time.monotonic() - T0, 1))
        rec.update(entry=name, rest=REST, hz=hz, moving=moving, followers=maps["followers"], not_found=maps["not_found"], attach=fixed_log,
                   joints={f"{u}/{n}": {k: v for k, v in j.items() if k != "urdf"} for (u, n), j in maps["joints"].items()},
                   swings={str(pr["n"]): {"t0": round(pr["t0"] - REST, 5), "dt": pr["every"] / hz, "x": np.round(pr["x"], 7).tolist()} for pr in probes if pr["x"]})
        # written before it is judged: the recording stays whatever the judging does, and --rejudge reads it
        (OUT / f"{name}_timeline.json").write_text(json.dumps({**rec, "bodies": bodies, "view": view, "plan": plan_out, "seg_s": SEG, "gains": GAINS}),
                                                   encoding="utf-8")
        if grip:
            res["transfer"] = {"rest_s": REST, "hz": hz, "grasp": A["grasp"], "fingers": list(A["pads"]), "asset": grip["asset"],
                               "pad_offset_mm": [float(np.min(rec["pad_mm"])), float(np.max(rec["pad_mm"]))]}
        for part, rows in judge(entry, rec).items():
            res[part] = {**res.get(part, {}), **rows} if isinstance(rows, dict) else rows
        res.update(tally(res))
        if grip:
            save(entry=name, phase="physics done")
        if not args.no_video:
            import omni.replicator.core as rep
            from PIL import Image

            stage.GetPrimAtPath("/World/PhysicsScene").SetActive(False)
            drawn = dict(bodies)
            if grip and grip["prim"]:  # the arm's USD comes in now; its links are placed like the bodies
                stage.GetPrimAtPath(grip["prim"]).SetActive(True)
                for _ in range(20):
                    app.update()
                drawn.update({"arm:" + ln: p for ln, p in grip["links"].items()})
            product = rep.create.render_product("/World/Camera", resolution=(args.width, args.height))
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach(product)
            frames = OUT / f"{name}_frames"
            frames.mkdir(exist_ok=True)
            order = sorted(drawn, key=lambda nm: drawn[nm].count("/"))
            prims = {nm: stage.GetPrimAtPath(drawn[nm]) for nm in order}

            def set_world(prim, m):
                parent = UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())
                x = UsdGeom.Xformable(prim)
                x.ClearXformOpOrder()
                x.AddTransformOp().Set(gfm(m) * parent.GetInverse())

            for fi in range(len(rec["t"])):
                for nm in order:
                    set_world(prims[nm], np.asarray(rec["poses"][nm][fi]))
                rep.orchestrator.step(rt_subframes=4 if fi else 24, delta_time=0, pause_timeline=True)
                Image.fromarray(np.asarray(rgb.get_data())[:, :, :3]).save(frames / f"{fi:05d}.jpg", quality=92)
            rgb.detach()
            product.destroy()
            mp4 = OUT / f"{name}.mp4"
            if args.ffmpeg:
                r = subprocess.run([args.ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i",
                                    str(frames / "%05d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                                    "-preset", "medium", str(mp4)], capture_output=True, text=True)
                res["ffmpeg"] = {"rc": r.returncode, "err": r.stderr[-300:]}
                if mp4.exists():
                    shutil.rmtree(frames, ignore_errors=True)
            res["video"] = mp4.name if mp4.exists() else None
        # a joint of the job that the stage does not have, or a plan that was not played to its end
        res["status"] = "incomplete" if maps["not_found"] or stepped < n else "complete"
        return res

    for entry in JOB["entries"]:
        save(entry=entry["name"], phase="start")
        try:
            REPORT["entries"][entry["name"]] = run_entry(entry)
        except Exception:  # noqa: BLE001 - one entry failing keeps the others
            REPORT["entries"][entry["name"]] = {**REPORT["entries"].get(entry["name"], {}), "status": "failed",
                                                "exception": traceback.format_exc()[-2500:]}
        save(entry=entry["name"], phase="done")
    FAILED = failed_entries(REPORT["entries"])
    save(status="failed" if any(e.get("status") != "complete" for e in REPORT["entries"].values()) else "complete", failed_entries=FAILED,
         failed_rows=sum(e.get("failed_rows") or 0 for e in REPORT["entries"].values()))
    if FAILED:
        print("ENTRIES FAILED: " + ", ".join(FAILED), flush=True)


app, FAILED = None, []
if MAIN:
    try:
        isaac()
    except Exception:  # noqa: BLE001
        FAILED = ["the job"]
        save(status="failed", exception=traceback.format_exc()[-3000:])
        traceback.print_exc()
    finally:
        if app is not None and not FAILED:
            app.close()
        elif app is not None:  # an exit code a scheduler can see: an entry did not run to its end, or a row of its report failed
            sys.stdout.flush()
            os._exit(1)
    if FAILED:
        raise SystemExit(1)
