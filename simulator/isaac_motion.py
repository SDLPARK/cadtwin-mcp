import argparse
import hashlib
import itertools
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
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--no-video", action="store_true", help="physics and the report only, no frames")
ap.add_argument("--assets-root", default="", help="where Isaac/Robots lies (default: the assets root Isaac Sim is set up with)")
ap.add_argument("--selftest", action="store_true", help="check the arm entries of the job without Isaac Sim")
ap.add_argument("--rejudge", nargs=2, metavar=("TIMELINE", "JOB"), help="judge a stored <entry>_timeline.json again, without Isaac Sim")
ap.add_argument("--no-arm-physics", action="store_true", help="realistic physics, but the arm of an arm entry stays a drawing (its finger pads only)")
ap.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto", help="PhysX on the CPU, or on the GPU; auto: the GPU from REAL['gpu_min_bodies'] rigid bodies on")
ap.add_argument("--no-skip-idle", action="store_true", help="step the physics through stretches where nothing moves too (by default they are skipped once all bodies rest; a job with \"skip_idle\": false does the same)")
MAIN = __name__ == "__main__"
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
RUNNER = hashlib.sha256(Path(__file__).read_bytes().replace(bytes([13, 10]), bytes([10]))).hexdigest()[:12]


def video_plan(n, fps, video):
    v = video if isinstance(video, dict) else {}
    every, sub = (v.get(k) if isinstance(v.get(k), int) and not isinstance(v.get(k), bool) and v.get(k) >= 1 else d for k, d in (("every", 1), ("subframes", 4)))
    return list(range(0, max(0, int(n)), every)), fps / every, sub, {"every": every, "subframes": sub}


def contacts_every(contacts) -> int:
    k = (contacts if isinstance(contacts, dict) else {}).get("every")
    return k if isinstance(k, int) and not isinstance(k, bool) and k >= 1 else 1


def read_now(stepped, every, rest_steps):
    return every == 1 or stepped <= rest_steps or (stepped - 1) % every == 0


REPORT = {"schema": "motion_isaac.v1", "job": JOB.get("name"), "of": JOB.get("of"), "runner": RUNNER, "status": "starting", "entries": {},
          "settings": {**{k: v for k, v in vars(args).items() if k not in ("job", "out", "ffmpeg", "assets_root", "rejudge")},
                       **({} if args.no_video else {"video": video_plan(0, args.fps, JOB.get("video"))[3]}),
                       "contacts": {"every": contacts_every(JOB.get("contacts"))}}}
KEEP = ("row", "operation", "module", "turn_of")
REST, SEG, END_REST = 1.0, 3.6, 0.5
GAINS = JOB["drive_hold_gains"] if args.job else None
PASSIVE = {"angular_stiffness": 0.005, "angular_damping": 0.0001, "angular_max_force": 5.0,
           "linear_stiffness": 200.0, "linear_damping": 20.0, "linear_max_force": 50.0}
G = 9.81
GRASP = {"hz": 960, "solver": "TGS", "position_iterations": 16, "velocity_iterations": 2, "pad_position_iterations": 32,
         "contact_offset_m": 0.001, "rest_offset_m": 0.0, "static_friction": 0.5, "dynamic_friction": 0.4,
         "max_depenetration_m_s": 0.05, "min_mass_kg": 0.01, "weights": 10, "pad_mass_kg": 0.02, "pad_size_m": [0.004, 0.02, 0.03],
         "stiffness_n_m": 20000.0, "damping_n_s_m": 40.0, "max_force_n": 5.0, "travel_m": 0.008, "stall_m": 0.0008,
         "finger_speed_m_s": 0.1, "return_m_s": 0.05}  # a gripper that comes back to its plan at 0.1 m/s shook its arm loose
REAL = {"hz_min": 240, "hz_max": 960,
        "step_m": 0.002,
        "contact_offset_m": 0.002, "rest_offset_m": 0.0, "max_depenetration_m_s": 0.5,
        "rest_steps": 3,
        "probe_m": 0.0005,
        "blowup_m_s": 5.0,
        "blowup_bodies": 5,
        "floor_m": 0.5,
        "attach_m": 0.010,
        "gpu_min_bodies": 250}
GPU_BUFFERS = {"gpuFoundLostAggregatePairsCapacity": 1 << 25, "gpuTotalAggregatePairsCapacity": 1 << 20, "gpuFoundLostPairsCapacity": 1 << 26,
               "gpuMaxRigidContactCount": 1 << 21, "gpuMaxRigidPatchCount": 1 << 19, "gpuCollisionStackSize": 1 << 29}
NOISE_M = 0.001
STILL_M = 0.0001
MOVE_SETTLE_S = 0.3
UNWRAP_RAD = 2.5
PHYSX_SPIN = 100.0  # rad/s, the speed at which PhysX stops a body that says nothing of it
SPEED_OVER = 1.01
WAVE_PROBE, WAVE_MIN = 16, 8
SET_WAIT_S = 0.5
REPLAY_MM = 5.0
REST_S = 0.2


def noise_rad(extent_m=None):
    return NOISE_M / (extent_m or 1.0)


def filter_now(have, kept, mod, held, since, pos, reach):
    if not held:
        return [c for c in have if c in kept], {}
    since = {c: since.get(c, pos) for c in have if c not in kept and c not in mod}
    gone = set() if reach is None or pos is None else {c for c, p in since.items() if p is not None and float(np.linalg.norm(np.subtract(pos, p))) > reach}
    return [c for c in have if c not in gone] + [c for c in mod if c not in have], {c: p for c, p in since.items() if c not in gone}


def extent(kind):
    s = (kind or {}).get("size_m") or []
    return float(max(s)) if s else None


def mark(row, found):
    found = [s for s in found if s]
    return {**row, "ok": None if found else True, **({"event": True, "why": "; ".join(found)} if found else {})}


def save(**kv):
    REPORT.update(kv)
    REPORT["wall_s"] = round(time.monotonic() - T0, 1)
    (OUT / "motion_report.json").write_text(json.dumps(REPORT, indent=1, default=str), encoding="utf-8")
    print("MOT " + json.dumps({k: v for k, v in kv.items() if k in ("status", "entry", "phase")})[:300], flush=True)


def smooth(s):
    s = min(max(s, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * s)


def key(name):
    s = str(name)
    if s.startswith("tn__") and "_" in s[4:]:
        s = s[4:].rsplit("_", 1)[0]
    return "".join(c for c in s.lower() if c.isalnum())


def find_joints(names, lims):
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


def still_links(joints):
    """The links of a model that is fixed to the world which no joint moves."""
    kids = {j["child"]: j for j in joints.values()}

    def still(n):
        return n not in kids or kids[n]["type"] == "fixed" and still(kids[n]["parent"])
    return {n for j in joints.values() for n in (j["parent"], j["child"]) if still(n)}


def wave_at(w, tau):
    if not 0.0 <= tau <= w["seconds"]:
        return 0.0
    ramp = w.get("ramp_s") or 0.0
    env = min(1.0, tau / ramp, (w["seconds"] - tau) / ramp) if ramp > 0 else 1.0
    return w["amplitude"] * env * math.sin(2 * math.pi * w["frequency_hz"] * tau + math.radians(w.get("phase_deg") or 0.0))


def fixed_row(attach, item, t):
    return next((x for x in attach if x["item"] == item and x["t0"] <= t and (x["t1"] is None or t < x["t1"])), None)


def fixed_to(attach, item, t):
    return (fixed_row(attach, item, t) or {}).get("to")


def locked_on(to):
    return bool(to and to.get("item") and to.get("locked"))


def hand_bodies(grip):
    return sorted({*grip["pads"].values(), *grip["jaws"].values(), *(grip.get("links") or {}).values()}) if grip else []


def arms_of(entry):
    """The arms of an entry, each with its own frames, tool and holds: `arms`, or the one `arm` of an older job."""
    return [entry["arm"]] if entry.get("arm") else list(entry.get("arms") or [])


def arm_tag(entry, arm):
    """What the labels of an arm's links, pads and jaws carry after `arm:`, `pad:`, `jaw:`: nothing for the only arm, else its module and a slash."""
    return "" if arm is None or len(arms_of(entry)) < 2 else f"{arm.get('module') or arm['name']}/"


def holds_of(entry, arm):
    return [h for h in entry.get("holds") or [] if h.get("arm") in (None, arm.get("name"))]


def hold_label(entry, h):
    return "arm:" + arm_tag(entry, next((a for a in arms_of(entry) if a.get("name") == h.get("arm")), None)) + h["link"]


def cup_wall(size, hollow, n=32):
    """The wall of a cup as n boxes round it, their outer edges on its circle: (size, centre, turn in degrees)."""
    r, wall, floor = size[0] / 2, hollow["wall_mm"] / 1000, hollow["floor_mm"] / 1000
    mid, chord, high = r * math.cos(math.pi / n) - wall / 2, 2 * r * math.sin(math.pi / n), size[-1] - floor
    return [((wall, chord, high), (mid * math.cos(a), mid * math.sin(a), floor + high / 2), math.degrees(a)) for a in (2 * math.pi * j / n for j in range(n))]


def pad_stiffness(gp, mass_kg, beside_m=0.0):
    """Each pad presses with `weights` times the weight of what it takes, `max_force_n` at least, and with more when it takes it beside its middle."""
    return min(gp["stiffness_n_m"], max(gp["max_force_n"], gp["weights"] * 9.81 * (mass_kg or 0.0) * (1 + beside_m / (gp["pad_size_m"][2] / 2))) / gp["stall_m"])


def pad_plan(gp, holds, masses, attach=(), beside=None):
    """When the pads of an arm change their stiffness: halfway between two holds, while they touch nothing. The weight is that of the item and of
    what rides on it."""
    hs = sorted(holds, key=lambda h: h["t0"])
    return [(-1e9 if not k else (hs[k - 1]["t1"] + h["t0"]) / 2,
             pad_stiffness(gp, sum(masses.get(i) or 0.0 for i in riders(attach, h["item"], h["t0"])), beside(h) if beside else 0.0)) for k, h in enumerate(hs)]


def riders(attach, item, t):
    """The item and everything fixed to it, or to what is fixed to it, at a time."""
    out = [item]
    for i in out:
        out += [j for j in dict.fromkeys(x["item"] for x in attach) if j not in out and (fixed_to(attach, j, t) or {}).get("item") == i]
    return out


def beside_grip(A, h):
    """How far level from the fingers the middle of a held item is, at its set-down in the plan (m); 0 for an arm on a base that drives."""
    tcp = None if h.get("pose") is None or A.get("mount_off") is not None else arm_at(A, h["t1"]).get("tcp")
    return 0.0 if tcp is None else float(np.linalg.norm(tcp[:2, 3] - np.asarray(h["pose"], float)[:2, 3]))


CLOSE_S = 0.05


def until_gripped(attach, holds):
    """What lies loose on another item stays with it until the fingers that take it have closed."""
    return [{**x, "t1": x["t1"] + CLOSE_S} if x.get("t1") is not None and x["to"].get("item") and not locked_on(x["to"])
            and any(h["item"] == x["item"] and abs(h["t0"] - x["t1"]) < 0.02 for h in holds) else x for x in attach]


HULL_UNIT = 0.001  # m: PhysX drops the points of a hull that are nearer to it than 0.0007 of the unit of its mesh (planeTolerance)
CREEP = {"speed_m_s": 0.001, "back_m": 2e-5, "arm_m": 0.05}


def fine_hull(prim, UsdGeom, Gf):
    """Writes the points of a collision mesh in millimetres under a scale of 0.001, so its hull is made to 0.0007 mm."""
    mesh = UsdGeom.Mesh(prim)
    for at in (mesh.GetPointsAttr(), mesh.GetExtentAttr()):
        if at.Get():
            at.Set(type(at.Get()).FromNumpy((np.asarray(at.Get(), dtype=float) / HULL_UNIT).astype(np.float32)))
    UsdGeom.Xformable(prim).AddScaleOp(opSuffix="hull").Set(Gf.Vec3f(HULL_UNIT))


def sheet_hull(size):
    """The corners (m) and faces of a sheet thinner than the contact offset, its edges broken by a tenth of its
    thickness as those of a cut sheet are: with sharp
    edges PhysX now and then pushes it out of the wrong side of what an edge touches. None for a thicker box."""
    if min(size) >= REAL["contact_offset_m"]:
        return None
    half, cut = np.asarray(size, float) / 2, min(size) / 10
    V, faces = np.array([np.array(sign) * (half - cut * (1 - np.eye(3)[k])) for sign in itertools.product((-1, 1), repeat=3) for k in range(3)]), []
    for n in np.array([n for n in itertools.product((-1, 0, 1), repeat=3) if any(n)], float):
        on = np.flatnonzero(V @ n > (V @ n).max() - cut / 100)
        u = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
        off = V[on] - V[on].mean(axis=0)
        faces.append(on[np.argsort(np.arctan2(off @ np.cross(n, u) / np.linalg.norm(n), off @ u))].tolist())
    return V, faces


def shifted(a, b):
    """How far a body went from one pose to another (m), a turn taken at `arm_m` from its middle."""
    return float(np.linalg.norm(b[:3, 3] - a[:3, 3]) + CREEP["arm_m"] * np.linalg.norm(b[:3, :3] - a[:3, :3]) / math.sqrt(2))


def stays(ref, was, now, dt, on_still):
    """An item that touches nothing but pieces that stand still, while another joint of their module moves, stays where it came to rest: the solver
    lets it creep there by some 0.1 mm/s, friction would not. Returns the pose it rests at and whether it is set back to it."""
    if ref is None or was is None or not on_still or dt <= 0 or shifted(was, now) / dt > CREEP["speed_m_s"]:
        return now, False
    return ref, shifted(ref, now) > CREEP["back_m"]


HOLD_MARGIN_S = 1.0


def hold_windows(entry, margin=HOLD_MARGIN_S):
    out = {}
    for h in entry.get("holds") or []:
        if h.get("item") is not None and all(isinstance(h.get(k), (int, float)) and not isinstance(h.get(k), bool) for k in ("t0", "t1")):
            out.setdefault(h["item"], []).append((float(h["t0"]) - margin, float(h["t1"]) + margin))
    return out


def in_hand(windows, item, t):
    return any(a <= t <= b for a, b in windows.get(item) or ())


def under_plan(row):
    """Where the plan has the item that carries this one, when this one goes on it."""
    return np.asarray(row["at"], float) @ np.linalg.inv(np.asarray(row["rel"], float)) if row.get("at") and row.get("rel") else None


def touch_reach(*kinds):
    s = [np.asarray((k or {}).get("size_m") or [], float) for k in kinds]
    return float(sum(np.linalg.norm(x) for x in s)) if all(x.size for x in s) else None


def attach_gap(to, row, was, T, reach=None):
    at = (row or {}).get("at")
    if at is None:
        return None
    at = np.asarray(at, float)
    if to.get("arm") or to.get("urdf"):
        d = float(np.linalg.norm(was[:3, 3] - at[:3, 3]))
        said = "where the plan has the cup take it" if to.get("arm") else f"where the plan has {to['urdf']}/{to.get('link')} take it"
    elif to.get("item") and T is not None:
        P = under_plan(row)
        if P is None:
            d = float(np.linalg.norm(was[:3, 3] - T[:3, 3]))
            return (round(d * 1000, 2), f"{to['item']}, too far to touch it") if reach is not None and d > reach + REAL["attach_m"] else None
        d, said = float(np.linalg.norm((was[:2, 3] - T[:2, 3]) - (at[:2, 3] - P[:2, 3]))), f"where the plan has it across {to['item']}"
    else:
        return None
    return (round(d * 1000, 2), said) if d > REAL["attach_m"] else None


def cup_pull(was, at, axis):
    s = float((was[:3, 3] - at[:3, 3]) @ axis)
    if s <= 0:
        return was, 0.0
    out = was.copy()
    out[:3, 3] -= s * axis
    return out, s


def stack_rest(was, T, at, P):
    s = float((at[:3, 3] - P[:3, 3]) @ P[:3, 2] - (was[:3, 3] - T[:3, 3]) @ T[:3, 2])
    if s <= 0:
        return was, 0.0
    out = was.copy()
    out[:3, 3] += s * T[:3, 2]
    return out, s


def upto(t, x):
    return max(int(np.searchsorted(t, x + 1e-6)) - 1, 0)


def since(t, x):
    return min(int(np.searchsorted(t, x - 1e-6)), len(t) - 1)


def angle(R):
    v = [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
    return math.degrees(math.atan2(float(np.linalg.norm(v)) / 2, float(np.trace(R) - 1) / 2))


def joint_path(R, axis, turning):
    R, a = np.asarray(R, float), np.asarray(axis, float) / np.linalg.norm(axis)
    if not turning:
        return (R[:, :3, 3] - R[0, :3, 3]) @ (R[0, :3, :3] @ a)
    D = np.einsum("ji,njk->nik", R[0, :3, :3], R[:, :3, :3])
    s = np.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], axis=1) @ a / 2
    step = np.diff(np.arctan2(s, (np.trace(D, axis1=1, axis2=2) - 1) / 2))
    step = np.unwrap(step) - 2 * math.pi * np.round(step[:1] / 2 / math.pi).sum()  # a fast spin is followed by its speed
    return np.concatenate([[0.0], np.cumsum(step)])


def arrived(got, change, want, turning):
    floor, unit = (noise_rad() * max(1.0, abs(want) / 2 / math.pi), "rad") if turning else (NOISE_M, "m")
    if turning and change > UNWRAP_RAD:
        return None, f"not judged: its step from sample to sample changed by {change:.2f} rad: its turns cannot be counted"
    if abs(got - want) <= floor:
        return True, None
    said = f"{got:+.5g} {unit} for {want:+.5g}" + (f" ({got / 2 / math.pi:+.2f} turns for {want / 2 / math.pi:+.2f})" if turning and abs(want) > math.pi else "")
    return None, ("it did not move: " if abs(got) <= floor else "it went the wrong way: " if got * want < 0 else "it went ") + said


def touched(rec, k, J, t0, t1):
    j = J.get(k) or {}
    if not j.get("child"):
        return []
    body, rest = f"{k.split('/', 1)[0]}/{j['child']}", rec.get("rest", REST)
    pairs = (rec.get("contacts") or {}).get("pairs") or []
    on = [{"body": p["b"] if p["a"] == body else p["a"], "penetration_mm": round(max(-p["min_sep"], 0.0) * 1000, 3), "force_n": round(p["max_force_n"], 2)}
          for p in pairs
          if body in (p["a"], p["b"]) and p["min_sep"] <= NOISE_M and p["first"] <= t1 + rest and p["last"] >= t0 + rest]
    return sorted(on, key=lambda x: -x["force_n"])[:8]


def too_fast(entry, limit):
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
                            "start_s": v["start_s"], "seconds": v["seconds"], "peak_speed": round(peak, 5), "velocity_limit": lim, "ok": None, "event": True,
                            "why": f"it is asked for {peak:.4g} at its peak, the velocity limit of the joint is {lim:.4g}: no drive follows that"})
    return out


def swing(tau, x, w):
    ramp = w.get("ramp_s") or 0.0
    full = (tau >= ramp) & (tau <= w["seconds"] - ramp)
    full = full if full.any() else ~full
    x = x - x[full].mean()
    s = np.sign(x[np.abs(x) >= 0.25 * w["amplitude"]])
    return float(x[full].max() - x[full].min()) / 2, float(np.sum(s[1:] != s[:-1])) / 2


def circle(tau, x, y, w):
    ramp = w.get("ramp_s") or 0.0
    full = (tau >= ramp) & (tau <= w["seconds"] - ramp)
    full = full if full.any() else ~full
    x, y = x - x[full].mean(), y - y[full].mean()
    r = np.hypot(x, y)
    d = (np.diff(np.arctan2(y, x)) + np.pi) % (2 * np.pi) - np.pi
    on = (np.minimum(r[1:], r[:-1]) >= 0.1 * w["amplitude"]) & (np.abs(d) < np.pi / 2)
    return float(r[full].mean()), float(np.abs(r[full] - r[full].mean()).max()), float(d[on].sum()) / 2 / math.pi


def apart_links(lims):
    """The links of a module that do not push on each other, as two that a joint connects do not: a follower and its leader, and what an orbit carries
    and what stands round it (`__orbit`, the link between its two slides, is no part of the device)."""
    lead = [(v["child"], (lims.get((v.get("mimic") or {}).get("joint") or "") or {}).get("child")) for v in lims.values()]
    return [(a, b) for a, b in lead if b and a != b] \
        + [(v["parent"], w["child"]) for v in lims.values() if v["child"].endswith("__orbit") for w in lims.values() if w["parent"] == v["child"]]


def orbits(waves, J, rel):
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
            if inner:
                k, j, o = inner
                u, v = (np.asarray(x["axis"], float) / np.linalg.norm(x["axis"]) for x in (o, j))
                if abs(u @ (np.asarray(rel[k][0], float)[:3, :3] @ v if rel.get(k) else v)) < 0.02:
                    out.append((a, b))
    return out


def plan_end(entry):
    ends = [entry.get("seconds") or 0.0] + [v["start_s"] + v["seconds"] for v in (entry.get("moves") or []) + (entry.get("waves") or [])] \
        + [x[k] for x in entry.get("attach") or [] for k in ("t0", "t1") if x.get(k) is not None] \
        + [x["t"] + SET_WAIT_S for x in (entry.get("sets") or []) + (entry.get("expect") or [])]
    return max(ends)


def run_end(entry, arms):
    a = max([A["t"][-1] for A in arms], default=0.0)
    if entry.get("windows"):
        a = min(a, max(w[1] for w in entry["windows"]))
    return max(a, plan_end(entry))


IDLE = {"min_s": 5.0, "before_s": 0.5, "after_s": 2.0, "rest_m_s": 0.002, "lever_m": 0.1}


def quiet_spans(entry, arms=(), t_end=None, rest=REST, idle=IDLE, plan=()):
    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    busy = [(0.0, rest), *((start, start + SEG) for start, _ in plan)]
    for xs in entry.values():
        for x in xs if isinstance(xs, list) else ():
            if not isinstance(x, dict):
                continue
            if num(x.get("start_s")):
                busy.append((rest + x["start_s"], rest + x["start_s"] + (x["seconds"] if num(x.get("seconds")) else 0.0) + MOVE_SETTLE_S))
            busy += [(rest + x[k], rest + x[k] + SET_WAIT_S) for k in ("t", "t0", "t1") if num(x.get(k))]
    for A in arms:
        t, q = np.asarray(A["t"], float), np.asarray(A["q"], float)
        if len(t) > 1:
            busy += [(rest + t[i], rest + t[i + 1]) for i in np.flatnonzero(np.any(np.abs(np.diff(q, axis=0)) > 1e-7, axis=1))]
    if t_end is not None:
        busy.append((t_end - END_REST, t_end))
    out, end = [], None
    for a, b in sorted(busy):
        a, b = a - idle["before_s"], b + idle["after_s"]
        if end is not None and a - end >= idle["min_s"]:
            out.append((end, a))
        end = b if end is None else max(end, b)
    return [(a, b) for a, b in out if t_end is None or b <= t_end]


def restless(poses, frames_per_s, idle=IDLE):
    """(name, speed) of the fastest body that does not rest between the last two frames, else None."""
    worst = None
    for name, seen in poses.items():
        if len(seen) >= 2:
            a, b = np.asarray(seen[-2], float), np.asarray(seen[-1], float)
            v = (np.linalg.norm(b[:3, 3] - a[:3, 3]) + idle["lever_m"] * np.abs(b[:3, :3] - a[:3, :3]).max()) * frames_per_s
            if not v <= idle["rest_m_s"] and (worst is None or not v <= worst[1]):
                worst = (name, float(v))
    return worst


def at_rest(poses, frames_per_s, idle=IDLE):
    return restless(poses, frames_per_s, idle) is None


def off(P, goal, kind=None):
    P, goal = np.asarray(P, float), np.asarray(goal, float)
    R, turn = goal[:3, :3].T @ P[:3, :3], None
    if kind and kind.get("round"):  # turned about its own axis it lies as before
        k, up = "xy".index(kind["round"]), np.array([0, 0, kind["size_m"][2] / 2])
        far = (P[:3, 3] + P[:3, :3] @ up) - (goal[:3, 3] + goal[:3, :3] @ up)
        return float(np.linalg.norm(far)) * 1000, math.degrees(math.acos(min(abs(float(R[k, k])), 1.0))), None
    if kind and kind.get("shape") != "cylinder":
        s = kind.get("size_m") or [0.0, 1.0]
        whole = 90.0 if abs(s[0] - s[1]) < 1e-9 else 180.0
        turn = abs((math.degrees(math.atan2(R[1, 0], R[0, 0])) + whole / 2) % whole - whole / 2)
    return float(np.linalg.norm(P[:3, 3] - goal[:3, 3])) * 1000, math.degrees(math.atan2(math.hypot(R[0, 2], R[1, 2]), R[2, 2])), turn


def placed(t, M, at, goal, kind=None, rest=True, mm=None):
    i, mm = upto(t, at), NOISE_M * 1000 if mm is None else mm
    j, deg = min(since(t, t[i] - REST_S), i), math.degrees(noise_rad(extent(kind)))
    (err, tilt, turn), now = off(M[i], goal, kind), M[j:i + 1]
    moved = float(np.linalg.norm(now[:, :3, 3] - M[i, :3, 3], axis=1).max()) * 1000
    turned = max(angle(M[i, :3, :3].T @ X[:3, :3]) for X in now)
    still = moved <= NOISE_M * 1000 and turned <= deg
    found = [said for said, yes in ((f"{err:.1f} mm from its place", err > mm), (f"tilted {tilt:.2f} deg", tilt > deg),
                                    (f"turned {turn or 0:.1f} deg about its upright", turn is not None and turn > deg),
                                    (f"still moving ({moved:.2f} mm and {turned:.2f} deg in its last {REST_S} s)", rest and not still)) if yes]
    return mark({"error_mm": round(err, 2), "tilt_deg": round(tilt, 2), **({} if turn is None else {"yaw_deg": round(turn, 2)}),
                 **({"at_rest": still, "moved_mm": round(moved, 2), "turned_deg": round(turned, 3)} if rest else {})}, found)


def set_down(t, poses, x, later, attach=(), kind=None):
    row = {"row": x.get("row"), "item": x["item"], "t": x["t"]}
    if poses is None:
        return {**row, "error_mm": None, "tilt_deg": None, "ok": False, "why": "the run has no such item"}
    at = min(x["t"] + SET_WAIT_S, later - 0.05 if later is not None else t[-1])
    held = fixed_to(attach, x["item"], at) is not None
    return {**row, **placed(t, np.asarray(poses, float), at, x["pose"], kind, rest=not held), **({"held": True} if held else {})}


def schedule(moving):
    """The test of the joints that no other entry of the job moves: one by one, as two that go at once can meet where the device never brings them."""
    groups = [[m] for m in moving if not m.get("played")]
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


def framing(lo, hi, aspect, wide=0.6):
    """Where the camera stands and what it looks at, so that the whole box is in the picture with some room round it. `wide`: half the picture at 1 m."""
    out = np.array([0.60, -0.84, 0.50]) / np.linalg.norm([0.60, -0.84, 0.50])
    side = np.cross([0.0, 0.0, 1.0], out) / np.linalg.norm(out[:2])
    P = np.array([[i, j, k] for i in (-0.5, 0.5) for j in (-0.5, 0.5) for k in (-0.5, 0.5)]) * (hi - lo)
    half = np.maximum(np.abs(P @ side), np.abs(P @ np.cross(out, side)) * aspect)
    c = (lo + hi) / 2
    return c + out * float((half / (0.85 * wide) + P @ out).max()), c


def mesh_pieces(V, F):
    """The faces of a mesh, by the connected pieces they make."""
    E = np.unique(np.round(V, 5), axis=0, return_inverse=True)[1].reshape(-1)[F]
    up, a, b = np.arange(E.max() + 1), E[:, [0, 0]].ravel(), E[:, 1:].ravel()
    while (up[a] != up[b]).any():
        low = np.minimum(up[a], up[b])
        np.minimum.at(up, up[a], low)
        np.minimum.at(up, up[b], low)
        while (up != up[up]).any():
            up = up[up]
    return alike(up[E[:, 0]])


def alike(of):
    """The places of the rows of a list that are the same."""
    of = np.unique(of, axis=0, return_inverse=True)[1].reshape(-1)
    order = np.argsort(of, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(of[order])) + 1)


def hidden(T, P, eye):
    """How many of the points P the triangles T hide from the eye."""
    n, (u, v) = 0, (T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    for p in P:
        d, w = eye - p, p - T[:, 0]
        h, q = np.cross(d, v), np.cross(w, u)
        with np.errstate(divide="ignore", invalid="ignore"):
            k = 1 / np.einsum("ij,ij->i", u, h)
            a, b, s = np.einsum("ij,ij->i", w, h) * k, q @ d * k, np.einsum("ij,ij->i", v, q) * k
        n += bool(((a >= 0) & (b >= 0) & (a + b <= 1) & (s > 1e-6) & (s < 1)).any())
    return n


def covers(V, F, movers, eye, size):
    """The faces that are covers: the wide pieces (a panel, a hood; not a beam or a motor) that hide half of something that moves from the camera.
    Of a piece with panels in it (a housing in one) those panels, else all of it. `movers` are boxes, `size` is that of the whole device."""
    def face(s):
        return float(np.prod(np.sort(s)[1:]))
    wide, out, T = face(size) / 10, np.zeros(len(F), bool), V[F]
    corners = np.array([[i, j, k] for i in (0.25, 0.75) for j in (0.25, 0.75) for k in (0.25, 0.75)])
    points = [lo + corners * (hi - lo) for lo, hi in movers if np.linalg.norm(hi - lo) > np.linalg.norm(size) / 10]

    def covering(rows):
        return face(np.ptp(T[rows].reshape(-1, 3), axis=0)) > wide and any(hidden(T[rows], P, eye) >= 4 for P in points)
    for piece in mesh_pieces(V, F) if face(np.ptp(V, axis=0)) > wide else ():
        if covering(piece):
            n = np.cross(T[piece, 1] - T[piece, 0], T[piece, 2] - T[piece, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
            flat = [piece[k] for k in alike(np.round(np.c_[n * 0.1, np.einsum("ij,ij->i", n, T[piece, 0])], 3))]
            for rows in [r for r in flat if covering(r)] or [piece]:
                out[rows] = True
    return out


def share(M, w):
    """The part w of a motion: that part of its turn about its own axis and of its way along it."""
    q, t, out = np.asarray(quat(M[:3, :3]), float), M[:3, 3], np.eye(4)
    half = math.acos(min(abs(q[0]), 1.0))
    if half < 1e-5:
        out[:3, 3] = w * t
        return out
    n = q[1:] * (-1 if q[0] < 0 else 1) / np.linalg.norm(q[1:])
    along, K = n * (t @ n), np.cross(np.eye(3), n)
    c = (t - along + np.cross(n, t - along) / math.tan(half)) / 2
    out[:3, :3] = np.eye(3) + math.sin(2 * half * w) * K + (1 - math.cos(2 * half * w)) * K @ K
    out[:3, 3] = w * along + c - out[:3, :3] @ c
    return out


def between(holds, s):
    """Where a line goes at length s of it: with the hold before and the hold after, the nearer the more. `holds` are [length, motion]."""
    i = next((i for i, h in enumerate(holds) if h[0] >= s), len(holds) - 1)
    (a, A), (b, B) = holds[max(i - 1, 0)], holds[i]
    return B if b <= a or np.allclose(A, B, atol=1e-9) else A @ share(np.linalg.inv(A) @ B, (s - a) / (b - a))


def measured(path):
    """A line: the length of each of its points on it, and the points."""
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))], path


def along(line, s):
    """The point of a line at length s of it."""
    return np.stack([np.interp(s, line[0], line[1][:, k]) for k in range(3)], axis=-1)


def length_at(line, P):
    """The length of a line at which it passes nearest to each of the points P, and how near."""
    a, d, rows = line[1][:-1], np.diff(line[1], axis=0), np.arange(len(P))
    k = np.clip(np.einsum("pij,ij->pi", P[:, None] - a, d) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
    far = np.linalg.norm(a + k[..., None] * d - P[:, None], axis=2)
    i = far.argmin(axis=1)
    return line[0][i] + k[rows, i] * np.diff(line[0])[i], far[rows, i]


def rounded(line, P):
    """The line with its corners as round as they are drawn: the one of these that keeps nearest to all of the points P."""
    end, some = line[0][-1], P[::math.ceil(len(P) / 80)]
    s = np.linspace(0, end, math.ceil(end / 0.004) + 1)
    tries = [(s, np.mean([along(line, s + np.minimum(reach, np.minimum(s, end - s)) * k / 4) for k in range(-4, 5)], axis=0))
             for reach in (0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08)]
    return min(tries, key=lambda t: length_at(t, some)[1].max())


def eased(X, size, soft):
    """The points of a free stretch in a bow that keeps its lengths and bends as little as it can. The two at each end are held."""
    n, free = len(X) - 1, np.r_[0, 0, np.ones(len(X) - 4), 0, 0]
    for _ in range(300):
        for k in (np.arange(c, n - 1, 3) for c in (2, 3, 4)):
            X[k] += soft * ((4 * (X[k - 1] + X[k + 1]) - X[k - 2] - X[k + 2]) / 6 - X[k])
        for k in (np.arange(c, n + 1, 2) for c in (1, 2)):
            v = X[k] - X[k - 1]
            d = np.maximum(np.sqrt((v * v).sum(1)), 1e-12)
            v *= ((d - size[k - 1]) / d / np.maximum(free[k - 1] + free[k], 1))[:, None]
            X[k - 1] += free[k - 1, None] * v
            X[k] -= free[k, None] * v
    return X


def lies(line, holds):
    """Where each length of a line goes, as a function: with its hold, and between two that move apart its share of the way, eased into a bow of the length
    of the line. One that lies mostly along the way it is pulled (a cable carrier in its trough) rolls and needs no easing."""
    N, e, end, free = 24, 0.008, line[0][-1], {}

    def to(s):
        M = between(holds, s)
        return M[:3, :3] @ along(line, s) + M[:3, 3]

    def way(at, s):
        d = at(min(s + e, end)) - at(max(s - e, 0))
        return d / max(np.linalg.norm(d), 1e-12)
    for i, ((a, A), (b, B)) in enumerate(zip(holds, holds[1:]), 1):
        if b - a <= 1e-6 or np.allclose(A, B, atol=1e-9):
            continue
        S = np.linspace(a, b, N + 1)
        P, q = along(line, S), np.r_[along(line, b), 1]
        step, far = np.diff(P, axis=0), ((B - A) @ q)[:3]
        size = np.linalg.norm(step, axis=1)
        led = np.abs(step @ A[:3, :3].T @ far) > 0.95 * size * np.linalg.norm(far)
        if led.sum() > N / 2:
            continue
        was = np.array([to(s) for s in S])
        X = was.copy()
        X[:2], X[-2:] = P[:2] @ A[:3, :3].T + A[:3, 3], P[-2:] @ B[:3, :3].T + B[:3, 3]
        free[i] = S, eased(X, size, min(1, np.linalg.norm(far) / (0.2 * (b - a))) / 2) - was

    def part(s):
        return free.get(next((i for i, h in enumerate(holds) if h[0] >= s), len(holds) - 1))

    def now(s):
        return to(s) + (along(part(s), s) if part(s) else 0)

    def go(s):
        M = between(holds, s)
        if not part(s):
            return M
        u, v, R, out = M[:3, :3] @ way(lambda x: along(line, x), s), way(now, s), M[:3, :3], np.eye(4)
        K = np.cross(np.eye(3), np.cross(u, v))
        out[:3, :3] = (np.eye(3) + K + K @ K / (1 + max(u @ v, -0.999))) @ R
        out[:3, 3] = now(s) - out[:3, :3] @ along(line, s)
        return out
    return go


def line_points(V, F, line, taken):
    """The points of a mesh that belong to a line, the length of the line each goes with, and the line as round as it is drawn there: of the faces in the box of its solid, the piece that
    fills it (a line that touches the next one is one piece with it in the mesh)."""
    path, out = measured(np.asarray(line["path_m"], float)), []
    for s, (lo, hi) in line["with"]:
        room, near = np.prod(np.maximum(np.subtract(hi, lo), 1e-4)), ((V >= np.subtract(lo, 2e-4)) & (V <= np.add(hi, 2e-4))).all(axis=1)
        rows, corner = np.unique(F[near[F].all(axis=1)], return_inverse=True)
        for piece in mesh_pieces(V[rows], corner.reshape(-1, 3)) if len(rows) else ():
            own = rows[np.unique(corner.reshape(-1, 3)[piece])]
            free = own[~taken[own]]
            if np.prod(np.maximum(np.ptp(V[own], axis=0), 1e-4)) > room / 2 and len(free):
                taken[free] = True
                way = rounded(path, V[free]) if s is None else path
                out.append((free, length_at(way, V[free])[0] if s is None else np.full(len(free), float(s)), way))
    return out


def bent(P, at, holds, line):
    """The points P of a line, each moved with the length of the line it goes with."""
    out, at, go = np.empty_like(P), np.round(at, 3), lies(line, holds)
    for s in np.unique(at):
        M, on = go(s), at == s
        out[on] = P[on] @ M[:3, :3].T + M[:3, 3]
    return out


def prim_name(s):
    return "".join(c if c.isalnum() else "_" for c in s)


def origin(xyz, rpy):
    (sr, sp, sy), (cr, cp, cy) = np.sin(rpy), np.cos(rpy)
    m = np.eye(4)
    m[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    m[:3, 3] = xyz
    return m


def quat(R):
    d = [R[0, 0] + R[1, 1] + R[2, 2], R[0, 0] - R[1, 1] - R[2, 2], R[1, 1] - R[0, 0] - R[2, 2], R[2, 2] - R[0, 0] - R[1, 1]]
    q = np.array([[1 + d[0], R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
                  [R[2, 1] - R[1, 2], 1 + d[1], R[0, 1] + R[1, 0], R[0, 2] + R[2, 0]],
                  [R[0, 2] - R[2, 0], R[0, 1] + R[1, 0], 1 + d[2], R[1, 2] + R[2, 1]],
                  [R[1, 0] - R[0, 1], R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], 1 + d[3]]][int(np.argmax(d))])
    return q / np.linalg.norm(q)


def arm_chain(kin):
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
    kin = arm["kinematics"]
    tool, F, chain = kin.get("tool") or {}, np.asarray(arm["frames"], float), arm_chain(kin)
    pads = tool.get("pads_mm") or {}
    sized = {"pad_size_m": [GRASP["pad_size_m"][0], pads["across"] / 1000, pads["above_grasp"] / 1000]} if pads.get("across") and pads.get("above_grasp") else {}
    unknown = [n for n in arm["joints"] if n not in {j["name"] for j in chain}]
    cup = not tool.get("drive") and bool(tool.get("suction"))
    if F.ndim != 2 or F.shape[1] != 1 + len(arm["joints"]) or unknown \
            or not cup and (tool.get("drive") not in arm["joints"] or tool.get("open", 0.0) == tool.get("closed", 0.0)):
        raise ValueError("an arm needs frames [t, one value per joint], joints the kinematics has (it lacks "
                         f"{unknown}), and the gripper drive among them with its open and closed values, or a vacuum cup and no drive")
    A = {"chain": chain, "base": kin["base"], "pose": np.asarray(arm["pose_m"], float), "names": list(arm["joints"]),
         "t": F[:, 0], "q": F[:, 1:], "drive": tool.get("drive"), "open": tool.get("open", 0.0), "closed": tool.get("closed", 0.0),
         "grasp": {**GRASP, **sized, **(arm.get("grasp") or {})}, "pads": {}, "mount": arm.get("mount")}
    if cup:
        A.update(drive=None, stroke=1.0)
        return A
    Po, Pc = (arm_fk(A["chain"], A["base"], {A["drive"]: A[k]}) for k in ("open", "closed"))
    z, half = Pc["tcp"][:3, 2], (tool.get("opening_mm") or {}).get("at_closed", 0.0) / 2000
    shift, near = {}, {}
    for f in Po:
        d = Pc[f][:3, 3] - Po[f][:3, 3]
        d -= (d @ z) * z
        if np.linalg.norm(d) > 1e-3 and np.allclose(Po[f][:3, :3], Pc[f][:3, :3], atol=1e-6):
            shift[f] = d
        elif np.linalg.norm(d) > 1e-3 and np.trace(Po[f][:3, :3].T @ Pc[f][:3, :3]) > 1 + 2 * math.cos(math.radians(1.0)):
            near[f] = d
    if len(shift) < 2:
        shift = {**shift, **near}
    if len(shift) > 2:
        up = {j["child"]: j["parent"] for j in chain}

        def depth(f):
            return 1 + depth(up[f]) if f in up else 0

        a0 = next(iter(shift.values()))
        sides = [[g for g in shift if (shift[g] @ a0 > 0) == s] for s in (True, False)]
        shift = {f: shift[f] for f in (max(g, key=lambda f: (depth(f), -np.linalg.norm(Pc[f][:3, 3] - Pc["tcp"][:3, 3]))) for g in sides if g)}
    for f, d in shift.items():
        W, a = np.eye(4), d / np.linalg.norm(d)
        W[:3, :3] = np.column_stack([a, np.cross(z, a), z])
        W[:3, 3] = Pc["tcp"][:3, 3] - z * A["grasp"]["pad_size_m"][2] / 2 - a * half
        A["pads"][f], A["stroke"] = np.linalg.inv(Pc[f]) @ W, float(np.linalg.norm(d))
    if len(A["pads"]) != 2:
        raise ValueError(f"expected two fingers that shift without turning as the drive closes, found {list(A['pads'])}")
    return A


def drive_at(A, t):
    if A["drive"] is None:
        return 0.0
    return float(np.interp(t, A["t"], A["q"][:, A["names"].index(A["drive"])]))


def arm_links(A, t, links, some=20000):
    """The poses of the named links at all times t, {link: (times, 4, 4)}: what arm_at gives one time after the other."""
    out = {ln: np.empty((len(t), 4, 4)) for ln in links}
    for k in range(0, len(t), some):
        at = t[k:k + some]
        value, P = {n: np.interp(at, A["t"], A["q"][:, i]) for i, n in enumerate(A["names"])}, {A["base"]: np.broadcast_to(np.eye(4), (len(at), 4, 4))}
        for j in A["chain"]:
            m = j.get("mimic")
            q = value.get(m["joint"], 0.0) * m.get("multiplier", 1) + m.get("offset", 0) if m else value.get(j["name"], 0.0)
            q, a = np.broadcast_to(q, len(at)), j["axis"]
            M = np.tile(np.eye(4), (len(at), 1, 1))
            if j["type"] == "prismatic":
                M[:, :3, 3] = q[:, None] * a
            elif j["type"] != "fixed":
                K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                M[:, :3, :3] += np.sin(q)[:, None, None] * K + ((1 - np.cos(q))[:, None, None] * K) @ K
            P[j["child"]] = P[j["parent"]] @ j["origin"] @ M
        for ln in links:
            out[ln][k:k + some] = A["pose"] @ P[ln]
    return out


def arm_at(A, t, grip=None, base=None):
    v = {n: float(np.interp(t, A["t"], A["q"][:, k])) for k, n in enumerate(A["names"])}
    if grip is not None:
        v[A["drive"]] = grip
    B = A["pose"] if base is None else base
    return {ln: B @ M for ln, M in arm_fk(A["chain"], A["base"], v).items()}


def mounted_base(A, link_now):
    return None if link_now is None or A.get("mount_off") is None else np.asarray(link_now, float) @ A["mount_off"]


def pad_gap(A, P):
    (f0, T0), (f1, T1) = A["pads"].items()
    W = P[f0] @ T0
    return float(((P[f1] @ T1)[:3, 3] - W[:3, 3]) @ W[:3, 0])


def grip_step(A, g, want, lag, dg):
    step = float(np.clip(want - g, -dg, dg))
    return g if step * (A["closed"] - A["open"]) > 0 and lag >= A["grasp"]["stall_m"] else g + step


def hold_metrics(t, link, item, hold, t_end, kind=None, mm=None):
    i0 = since(t, hold["t0"])
    i1 = max(upto(t, hold["t1"]), i0)
    T = np.linalg.inv(link[i0:i1 + 1]) @ item[i0:i1 + 1]
    # until the link leaves its place the jaws are still closing and may centre the item: a slip counts from there on
    still = np.array([shifted(link[i0], M) < STILL_M for M in link[i0:i1 + 1]])
    T, closing = T[int(np.argmin(still)) - 1 if not still.all() else 0:], T[0]
    slip = float(np.linalg.norm(T[:, :3, 3] - T[0, :3, 3], axis=1).max()) * 1000
    turn = max(angle(T[0, :3, :3].T @ X[:3, :3]) for X in T)
    far = [float(np.linalg.norm(M[i0:i1 + 1, :3, 3] - M[i0, :3, 3], axis=1).max()) * 1000 for M in (link, item)]
    gripped, firm = far[1] >= 0.5 * far[0], slip <= NOISE_M * 1000 and turn <= math.degrees(noise_rad(extent(kind)))
    down = placed(t, item, min(hold["t1"] + SET_WAIT_S, t_end - 0.05), hold["pose"], kind, mm=mm)
    found = [] if gripped else [f"the item went {far[1]:.1f} mm while the link went {far[0]:.1f} mm"]
    found += [f"it shifted {slip:.1f} mm and turned {turn:.2f} deg in the grip"] if gripped and not firm else []
    found += ["set down " + down["why"]] if gripped and not down["ok"] else []
    return mark({"item": hold["item"], "link": hold["link"], "t0": hold["t0"], "t1": hold["t1"], "gripped": bool(gripped),
                 "link_moved_mm": round(far[0], 2), "item_moved_mm": round(far[1], 2),
                 "rise_mm": round(float(item[i0:i1 + 1, 2, 3].max() - item[i0, 2, 3]) * 1000, 2), "slip_mm": round(slip, 2), "centred_mm": round(shifted(closing, T[0]) * 1000, 2), "turn_deg": round(turn, 3),
                 "set_down_error_mm": down["error_mm"], "tilt_deg": down["tilt_deg"], "at_rest": down["at_rest"], "set_down_ok": down["ok"],
                 "result": "not gripped" if not gripped else "slipped" if not firm else "carried" if down["ok"] else "not set down in its place"}, found)


def transfer_report(entry, t, poses, mm=None):
    hs = sorted(entry.get("holds") or [], key=lambda h: h["t0"])
    items, holds, i0, kinds = {}, [], int(np.argmin(np.abs(t))), {i["id"]: i for i in entry.get("items") or []}
    for it in entry.get("items") or []:
        M = np.asarray(poses[f"item:{it['id']}"], float)
        items[it["id"]] = {"final_pose_m": M[-1].round(5).tolist(),
                           "settle_mm": round(float(np.linalg.norm(M[i0, :3, 3] - np.asarray(it["pose_m"], float)[:3, 3])) * 1000, 2)}
    for k, h in enumerate(hs):
        by = {"arm": h["arm"]} if h.get("arm") else {}
        if hold_label(entry, h) not in poses or f"item:{h['item']}" not in poses:
            holds.append({"item": h["item"], "link": h["link"], **by, "result": "no such item or link", "ok": False, "why": "the run has no such item or link"})
            continue
        later = [x["t0"] for x in hs[k + 1:] if x["item"] == h["item"]] + [x["t0"] for x in entry.get("attach") or []
                                                                            if x["item"] == h["item"] and x["t0"] > h["t1"]]
        holds.append({**hold_metrics(t, np.asarray(poses[hold_label(entry, h)], float), np.asarray(poses[f"item:{h['item']}"], float),
                                     h, min(later) if later else t[-1] + 0.05, kinds.get(h["item"]), mm), **by})
    return {"items": items, "holds": holds}


def attach_rows(entry, t, poses, log=None):
    plan, items, rows = sorted(entry.get("attach") or [], key=lambda x: x["t0"]), {i["id"]: i for i in entry.get("items") or []}, []
    for x in plan if log is None else log:
        row, M, it = {"item": x["item"], "to": x["to"], "t0": x["t0"], "t1": x.get("t1")}, poses.get(f"item:{x['item']}"), items.get(x["item"])
        if x.get("result") == "no such body" or M is None or it is None:
            rows.append({**row, "result": "no such body", "ok": False, "why": "the run has no such item or body"})
            continue
        M, deg = np.asarray(M, float), math.degrees(noise_rad(extent(it)))
        P = np.asarray(x["pose"], float) if x.get("pose") else M[upto(t, x["t0"])]
        if x.get("at"):
            err, tilt, turn = off(P, x["at"], it)
            found = [said for said, yes in ((f"{err:.1f} mm from where the plan has it", err > NOISE_M * 1000), (f"tilted {tilt:.2f} deg", tilt > deg),
                                            (f"turned {turn or 0:.1f} deg about its upright", turn is not None and turn > deg)) if yes]
            row.update(against="plan", off_mm=round(err, 2), tilt_deg=round(tilt, 2), result="attached" if not found else "not where the plan has it")
        else:
            tilt = off(P, it["pose_m"])[1]
            led = any(y["item"] == x["item"] and y.get("t1") is not None and y["t0"] < x["t0"] - 1e-6 and abs(y["t1"] - x["t0"]) < 0.01
                      for y in [*plan, *(entry.get("holds") or [])])
            rests = led or placed(t, M, x["t0"], M[upto(t, x["t0"])], it)["at_rest"]
            found = [said for said, yes in ((f"tilted {tilt:.2f} deg from how it stood at its start", tilt > deg), ("still moving", not rests)) if yes]
            row.update(against="start", tilt_deg=round(tilt, 2), result="attached" if not found else "not as it stood at its start",
                       note="the plan does not say where the item is at t0: only that it stands as at its start and rests")
        if x.get("result") not in (None, "attached") and x.get("why"):
            found.append(str(x["why"]))
            row["result"] = x["result"]
        rows.append(mark(row, found))
    noted = {}
    for x in log or []:
        noted[x["item"]] = noted.get(x["item"], 0) + 1
    for k, x in enumerate(plan if log is not None else []):
        if sum(y["item"] == x["item"] for y in plan[:k]) >= noted.get(x["item"], 0):
            late = not len(t) or x["t0"] > t[-1] + LOG_S
            rows.append({"item": x["item"], "to": x["to"], "t0": x["t0"], "t1": x.get("t1"), "result": "not reached" if late else "not fixed", "ok": None if late else False,
                         "why": "not judged: the run ended before the plan fixes this item" if late else
                                "the run has no note of fixing this item: it was not carried from here on"})
    return rows


def expect_rows(entry, t, poses):
    attach, items, rows = entry.get("attach") or [], {i["id"]: i for i in entry.get("items") or []}, []
    for x in entry.get("expect") or []:
        nxt = [y["t0"] for y in attach if y["item"] == x["item"] and y["t0"] > x["t"]] + \
            [h["t0"] for h in entry.get("holds") or [] if h["item"] == x["item"] and h["t0"] > x["t"]]
        rows.append(set_down(t, poses.get(f"item:{x['item']}"), x, min(nxt) if nxt else None, attach, items.get(x["item"])))
    return rows


def joint_table(entry, rec):
    out = {k: dict(v) for k, v in (rec.get("joints") or {}).items()}
    for u in entry.get("urdfs") or []:
        for h in u.get("drive_hold_targets") or []:
            j = out.setdefault(f"{u['name']}/{h['name']}", {"type": h.get("type")})
            j["mimic"], j["velocity"], j["effort"] = j.get("mimic") or h.get("mimic"), j.get("velocity") or h.get("velocity"), j.get("effort") or h.get("effort")
    return out


def said(ok, why):
    return {"ok": ok, **({"why": why} if why else {}), **({"event": True} if ok is None and why and not why.startswith("not judged") else {})}


def spring_drive(spring, axis):
    if not isinstance(spring, dict) or not isinstance(spring.get("stiffness"), (int, float)):
        return None
    per = math.pi / 180 if axis == "angular" else 1.0
    return {f"{axis}_stiffness": float(spring["stiffness"]) * per, f"{axis}_damping": float(spring.get("damping") or 0.0) * per,
            f"{axis}_max_force": PASSIVE[f"{axis}_max_force"]}


def pressed_rows(entry, rec, tp, J):
    rel, out = rec.get("rel") or {}, []
    homes = {f"{u['name']}/{h['name']}": float(h.get("home") or 0.0) for u in entry.get("urdfs") or [] for h in u.get("drive_hold_targets") or []}
    for x in entry.get("joint_expect") or []:
        k, row = f"{x['urdf']}/{x['joint']}", {c: x[c] for c in ("urdf", "joint", "to", "t0", "t1", "module", "row", "operation") if x.get(c) is not None}
        j = J.get(k) or {}
        if not rel.get(k) or not j.get("axis"):
            out.append({**row, **said(None, "not judged: " + ("the axis of this joint is not known" if rel.get(k) else "nothing was recorded of this joint"))})
            continue
        turning, home = j.get("type") != "prismatic", homes.get(k, 0.0)
        v = home + joint_path(rel[k], j["axis"], turning)
        want, unit = float(x["to"]) - home, "rad" if turning else "m"
        tol = max(noise_rad() if turning else NOISE_M, 0.1 * abs(want))
        seg = v[upto(tp, x["t0"]):upto(tp, x["t1"]) + 1] - home
        best = float(seg.max() if want >= 0 else seg.min()) if len(seg) else 0.0
        found = ([] if best * (1 if want >= 0 else -1) >= abs(want) - tol else [f"the press took it to {home + best:.4g} {unit} at most, for {x['to']:.4g}"]) \
            + ([] if abs(float(v[-1]) - home) <= tol else [f"it stands at {float(v[-1]):.4g} {unit} at the end, not at its home {home:.4g}"])
        out.append({**row, "reached": round(home + best, 6), "end": round(float(v[-1]), 6), **said(None if found else True, "; ".join(found))})
    return out


def drive_rows(entry, rec, tp, J):
    by = {f"{m['urdf']}/{m['name']}": m for m in rec.get("moving") or []}
    rel, lost, path, level = rec.get("rel") or {}, rec.get("not_found"), {}, {"model": "dynamic", "test": "kinematic"}
    led = rec.get("followers") or []
    D = {"moves": [], "waves": [], "mimic": [], "infeasible": [], "not_found": list(lost or [])}

    def turning(k):
        return (J.get(k) or {}).get("type") != "prismatic"

    def idle(k, v):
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
        if line(k) is None:
            return (None, None, "not judged: the axis of this joint is not known (no URDF beside the job)") if rel.get(k) else \
                (None, False, "nothing was recorded of this joint: the stage does not have both of its bodies")
        i0, i1 = upto(tp, t0), upto(tp, t1)
        got = float(path[k][i1] - path[k][i0])
        return (got, *arrived(got, float(np.abs(np.diff(path[k][max(i0 - 1, 0):i1 + 1], n=2)).max(initial=0.0)), want, turning(k)))

    def follow(k, t0, t1, want, start, lead, src=None, test_s=None):
        mine = [f for f in led if f"{f['urdf']}/{f['leader']}" == k]
        if not mine:
            return
        lim = (J.get(k) or {}).get("velocity")
        went_, _, blind = went(k, t0, t1, want) if rel.get(k) else (None, None, None)
        over = went_ is None and test_s and lim and lead.get("limit") == "model" and math.pi / 2 * abs(want) / test_s > SPEED_OVER * lim
        for f in mine:
            exp = f["multiplier"] * (want if went_ is None else went_)
            g, ok, why = went(f"{f['urdf']}/{f['joint']}", t0, t1, exp)
            if over:
                ok, why = None, (f"not judged: the joint test asks its leader for {math.pi / 2 * abs(want) / test_s:.4g} at its peak, the velocity limit of the "
                                 f"leader is {lim:.4g}, and the leader was not recorded: the follower cannot be judged against the travel asked")
            elif (blind or "").startswith("not judged"):
                ok, why = None, "not judged: the turns of its leader cannot be counted"
            elif went_ is not None and abs(went_) <= (noise_rad() if turning(k) else NOISE_M):
                ok, why = None, "not judged: its leader did not move: the coupling was not tested"
            D["mimic"].append({"urdf": f["urdf"], "joint": f["joint"], "leader": f["leader"], "by": f["by"], "start_s": start, "level": level[lead["limit"]],
                               "expected": round(exp, 5), "moved": None if g is None else round(g, 5),
                               **({} if went_ is None else {"leader_moved": round(went_, 5)}), **said(ok, why),
                               **{x: src[x] for x in KEEP[:3] if src and src.get(x) is not None}})

    used, mv, ws, got = [], entry.get("moves") or [], entry.get("waves") or [], {}
    for v in mv:
        k = f"{v['urdf']}/{v['joint']}"
        row, no = {"urdf": v["urdf"], "joint": v["joint"], "from": v["from"], "to": v["to"], "start_s": v["start_s"], "seconds": v["seconds"],
                   **{x: v[x] for x in KEEP if v.get(x) is not None}}, idle(k, v)
        if v.get("turn_of") is not None:
            row["not_run"] = round(v["turn_of"] - v["to"], 6)
        if no:
            D["moves"].append({**row, "ran": False, "error": None, "reached": False, "ok": False, "why": "not run: " + no})
            continue
        t1 = min([v["start_s"] + v["seconds"] + MOVE_SETTLE_S, *(x["start_s"] for x in mv if f"{x['urdf']}/{x['joint']}" == k and x["start_s"] > v["start_s"])])
        want = v["to"] - v["from"]
        g, ok, why = went(k, v["start_s"], t1, want)
        on = touched(rec, k, J, v["start_s"], t1) if ok is None and why and not why.startswith("not judged") else []
        if on:
            why += "; its body touched " + ", ".join(f"{x['body']} ({x['penetration_mm']:g} mm, {x['force_n']:g} N)" for x in on[:4])
        used.append(by[k]["limit"])
        D["moves"].append({**row, "limit": by[k]["limit"], "level": level[by[k]["limit"]], "travel": None if g is None else round(g, 5),
                           "error": None if g is None else round(abs(g - want), 5), "shortfall": None if g is None else round(want - g, 5), "reached": ok is True,
                           **({"effort_limit": (J.get(k) or {}).get("effort")} if by[k]["limit"] == "model" else {}), **({"touched": on} if on else {}), **said(ok, why)})
        follow(k, v["start_s"], t1, want, v["start_s"], by[k], v)
    played = bool(used or entry.get("attach") or entry.get("sets") or entry.get("expect") or any(not idle(f"{w['urdf']}/{w['joint']}", w) for w in ws))
    for start, group in [] if played or arms_of(entry) else schedule(rec.get("moving") or [])[0]:
        for m in group:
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
        if w.get("planned_s", w["seconds"]) > w["seconds"]:
            row.update(planned_s=w["planned_s"], not_run_s=round(w["planned_s"] - w["seconds"], 3))
        s, x = (rec.get("swings") or {}).get(str(n)), []
        if s:
            x = np.unwrap(s["x"]) if turning(k) else np.asarray(s["x"], float)
            tau = s["t0"] + s["dt"] * np.arange(len(x)) - w["start_s"]
        elif line(k) is not None:
            i0, i1 = since(tp, w["start_s"]), upto(tp, w["start_s"] + w["seconds"])
            tau, x = tp[i0:i1 + 1] - w["start_s"], path[k][i0:i1 + 1] - path[k][i0]
        if len(x) < 3:
            blind = not s and line(k) is None and bool(rel.get(k))
            row.update(said(None if blind else False, "not judged: the axis of this joint is not known (no URDF beside the job)" if blind else
                            "nothing was recorded of this joint"))
            continue
        dt = float(np.median(np.diff(tau)))
        got[n] = (tau, x, 1 / dt / f >= WAVE_MIN)
        if not got[n][2]:
            row.update(said(None, f"not judged: recorded {1 / dt:.0f} times a second, a wave of {f:g} Hz needs {WAVE_MIN} samples a period: "
                                  "its cycles and its direction cannot be counted"))
            continue
        grid = np.arange(0.0, w["seconds"], 1 / WAVE_PROBE / f)
        (half0, n0), (half, cyc), span = swing(grid, np.array([wave_at(w, u) for u in grid]), w), swing(tau, x, w), float(tau[-1] - tau[0])
        found = [s_ for s_, yes in ((f"only {span:.2f} s of its {w['seconds']:g} s were recorded", span < w["seconds"] - 2.5 * dt),
                                    (f"it swings {half:.4g} for {half0:.4g}", abs(half - half0) > (noise_rad() if turning(k) else NOISE_M)),
                                    (f"it made {cyc:g} cycles for {n0:g}", abs(cyc - n0) > 1.0)) if yes]
        row.update(achieved=round(half, 6), achieved_hz=round(f * cyc / n0, 3) if n0 else None, cycles=cyc, cycles_expected=n0, judged_s=round(span, 3),
                   **mark({}, found))
    for a, b in orbits(ws, J, rel):
        if a not in got or b not in got:
            continue
        w, (tau, x, fine), y = ws[a], got[a], got[b][1]
        m = min(len(x), len(y))
        rad, dev, turns = circle(tau[:m], x[:m], y[:m], w)
        info, found = {"radius": round(rad, 6), "out_of_round": round(dev / w["amplitude"], 4), "out_of_round_mm": round(dev * 1000, 3), "turns": None, "ok": None}, []
        if fine:
            grid = np.arange(0.0, w["seconds"], 1 / WAVE_PROBE / w["frequency_hz"])
            rad0, _, turns0 = circle(grid, *(np.array([wave_at(ws[i], u) for u in grid]) for i in (a, b)), w)
            back = turns * turns0 < 0 and abs(turns) > 1
            found = [s_ for s_, yes in ((f"its radius is {rad:.4g} for {rad0:.4g}", abs(rad - rad0) > NOISE_M),
                                        (f"it is no circle: its radius varies by {dev * 1000:.2f} mm ({dev / rad0:.0%})", dev > NOISE_M),
                                        (f"it goes round the wrong way: {turns:+.1f} turns for {turns0:+.1f}", back),
                                        (f"it made {turns:+.1f} turns for {turns0:+.1f}", not back and abs(turns - turns0) > 1.0)) if yes]
            info.update(turns=round(turns, 2), turns_expected=round(turns0, 2), ok=None if found else True)
        for i, other in ((a, b), (b, a)):
            row = D["waves"][i]
            row["orbit"] = {"with": ws[other]["joint"], **info}
            if found:
                row.update(ok=None, event=True, why="; ".join([*([row["why"]] if row.get("why") else []), f"the path with {ws[other]['joint']}: " + "; ".join(found)]))
    D["infeasible"] = too_fast(entry, {k: (J.get(k) or {}).get("velocity") for k in by})
    D["limits"] = {k: used.count(k) for k in ("model", "test") if used.count(k)}
    D["level"] = "dynamic" if used and set(used) == {"model"} else "kinematic"
    return D if mv or ws or played or led or lost else None


def peak_speed(entry, moving, reach, A=None):  # A: the model of an arm, or a list of them
    kind, v = {(m["urdf"], m["name"]): m["type"] for m in moving}, 0.0

    def radius(u, j):
        return 1.0 if kind.get((u, j)) == "prismatic" else reach
    for m in entry.get("moves") or []:
        if m["seconds"] > 0:
            v = max(v, abs(m["to"] - m["from"]) / m["seconds"] * (math.pi / 2) * radius(m["urdf"], m["joint"]))
    for w in entry.get("waves") or []:
        v = max(v, abs(w["amplitude"]) * 2 * math.pi * w["frequency_hz"] * radius(w["urdf"], w["joint"]))
    if not (entry.get("moves") or entry.get("waves")):
        for m in moving:
            span = 2 * math.pi if m["type"] == "continuous" else abs((m.get("upper") or 0) - (m.get("lower") or 0))
            v = max(v, span * (math.pi / 2) * radius(m["urdf"], m["name"]))
    for A in [] if A is None else A if isinstance(A, list) else [A]:
        ts = np.arange(0.0, A["t"][-1], 0.02)
        P = [arm_at(A, t) for t in ts]
        for ln in P[0] if P else ():
            pos = np.array([p[ln][:3, 3] for p in P])
            if len(pos) > 1:
                v = max(v, float(np.linalg.norm(np.diff(pos, axis=0), axis=1).max()) / 0.02)
    return v


def tool_parent(kinematics):
    usd = (kinematics.get("usd") or {}).get("links") or {}
    return next((j["parent"] for j in (kinematics.get("tool") or {}).get("joints") or [] if j.get("child") in usd and usd[j["child"]] is None), None)


def realistic_hz(base, v, fps):
    return int(min(REAL["hz_max"], max(base, REAL["hz_min"], fps * math.ceil(v / REAL["step_m"] / fps))))


def base_rate(entry, grasp_hz, fps):
    if grasp_hz and entry.get("holds"):
        return grasp_hz
    fast = max([w["frequency_hz"] for w in entry.get("waves") or []], default=0.0)
    return fps * math.ceil(16 * fast / fps)


SPAN = ("first", "last", "steps", "min_sep", "min_sep_t", "max_force_n", "rest", "rest_min_sep")
LOG_S = 0.001


def note_contact(pairs, a, b, t, sep, force, at_rest, cuts=(), span=None):
    d = pairs.get((a, b))
    if d is None:
        d = pairs[(a, b)] = {"a": a, "b": b, "first": t, "last": t, "steps": 0, "min_sep": sep, "min_sep_t": t, "max_force_n": 0.0, "rest": False, "rest_min_sep": None}
    spans, at = d.setdefault("spans", {}), sum(c <= t for c in cuts) if span is None else span
    one = spans.get(at)
    if one is None:
        one = spans[at] = {"first": t, "last": t, "steps": 0, "min_sep": sep, "min_sep_t": t, "max_force_n": 0.0, "rest": False, "rest_min_sep": None}
    for s in (d, one):
        s["last"], s["steps"], s["max_force_n"] = t, s["steps"] + 1, max(s["max_force_n"], force)
        if sep < s["min_sep"]:
            s["min_sep"], s["min_sep_t"] = sep, t
        if at_rest:
            s["rest"], s["rest_min_sep"] = True, sep if s["rest_min_sep"] is None else min(s["rest_min_sep"], sep)
    return d


class PairNames:

    def __init__(self, name_of, where, filt, hand, passed):
        self.name_of, self.where, self.filt, self.hand, self.passed, self.seen = name_of, where, filt, hand, passed, {}

    def forget(self):
        self.seen.clear()

    def __call__(self, x0, x1):
        got = self.seen.get((x0, x1))
        if got is None:
            a, b = sorted((self.name_of(x0), self.name_of(x1)))
            leaks = sum(1 for x_, y_ in ((a, b), (b, a)) if x_.startswith("item:") and any(
                (self.where.get(y_) or "").startswith(c_) for c_ in [*(self.filt.get(x_[5:]) or []), *(self.hand if x_[5:] in self.passed else [])]))
            got = self.seen[(x0, x1)] = (a, b, leaks)
        return got


def contact_step(pairs, heads, data, t, hz, at_rest, cuts, names):
    leaks, span, sqrt = 0, sum(c <= t for c in cuts), math.sqrt
    for h in heads:
        n = h.num_contact_data
        if not n:
            continue
        a, b, leak = names(h.actor0, h.actor1)
        leaks += leak
        o = h.contact_data_offset
        pts = data[o:o + n] if isinstance(data, list) else [data[i] for i in range(o, o + n)]
        sep = min([float(d.separation) for d in pts])
        force = sum([sqrt(sum([float(v) * float(v) for v in d.impulse])) for d in pts]) * hz
        note_contact(pairs, a, b, t, sep, force, at_rest, span=span)
    return leaks


def recorded_pairs(pairs):
    out = sorted(pairs.values(), key=lambda d: d["first"])
    for d in out:
        d["spans"] = [v for _, v in sorted((d.get("spans") or {}).items())] or [{k: d[k] for k in SPAN}]
    return out


def uncarried(p, windows):
    def within(t0, t1):
        return any(w0 - LOG_S <= t0 and t1 <= w1 + LOG_S for w0, w1 in windows)
    if p.get("spans") is None:
        return None if within(p["first"], p["last"]) else "untold" if within(p["min_sep_t"], p["min_sep_t"]) else p
    out = [s for s in p["spans"] if not within(s["first"], s["last"])]
    if not out:
        return None
    deep, rest = min(out, key=lambda s: s["min_sep"]), [s["rest_min_sep"] for s in out if s.get("rest") and s.get("rest_min_sep") is not None]
    return {**p, "first": min(s["first"] for s in out), "last": max(s["last"] for s in out), "steps": sum(s["steps"] for s in out), "min_sep": deep["min_sep"],
            "min_sep_t": deep["min_sep_t"], "max_force_n": max(s["max_force_n"] for s in out), "rest": bool(rest), "rest_min_sep": min(rest) if rest else None}


def solid_path(s):
    return f"/World/Space_{prim_name(s['name'])}"


def body_kind(label):
    if label == "floor":
        return "floor"
    head = label.split(":", 1)[0]
    if head in ("item", "pad", "arm", "jaw", "space"):
        return head
    return "link"


def plan_at(entry, t, urdfs=()):
    on = [v for kind in ("moves", "waves") for v in entry.get(kind) or [] if v["start_s"] - 1e-6 <= t <= v["start_s"] + v["seconds"] + 1e-6]
    on.sort(key=lambda v: v["urdf"] not in urdfs)
    return {x: on[0][x] for x in KEEP[:3] if on and on[0].get(x) is not None}


def arm_rows(entry, A, tag, who, rest):
    """The rows of one arm of the run: off the frames of its plan, or drawn and not simulated."""
    rows = []
    off = {ln: v for ln, v in (A.get("links") or {}).items() if v["max_mm"] > NOISE_M * 1000}
    if off:
        worst = max(off, key=lambda ln: off[ln]["max_mm"])
        began = [v["first"] for v in off.values() if v.get("first") is not None]
        stuck = [v["since"] for v in off.values() if v.get("since") is not None]
        first = (max(stuck) if stuck else min(began) if began else min(v["t"] for v in off.values())) - rest
        end = max((v.get("end_mm") or 0.0 for v in off.values() if v.get("since") is not None), default=None)
        tail = (f"{len(stuck)} of them stand off them together from {first:.1f} s to the end of the run, at most {end:.1f} mm at the last sample" if stuck
                else f"the first stood off them at {first:.1f} s and all follow them again at the end" if began
                else "the recording does not say when that began")
        rows.append({"kind": "arm_track", "a": "arm:" + tag + worst, "b": None, "first_s": round(first, 3), "last_s": round(off[worst]["t"] - rest, 3),
                     "max_mm": off[worst]["max_mm"],
                     "links": {ln: {"max_mm": v["max_mm"], "t_s": round(v["t"] - rest, 3),
                                    **({"first_s": round(v["first"] - rest, 3)} if v.get("first") is not None else {}),
                                    **({"since_s": round(v["since"] - rest, 3), "end_mm": v.get("end_mm")} if v.get("since") is not None else {})}
                               for ln, v in off.items()},
                     **({"since_s": round(first, 3), "end_mm": end} if stuck else {}),
                     **plan_at(entry, first), "ok": None, "event": True,
                     "why": f"{who} stood off the frames of its plan: {worst} by {off[worst]['max_mm']:.1f} mm at {off[worst]['t'] - rest:.1f} s, "
                            f"{len(off)} links in all; {tail}: something held it back, or its drives could not follow"})
    if str(A.get("status") or "").startswith("not used"):
        rows.append({"kind": "contact_report", "a": None, "b": None, "first_s": None, "last_s": None, "ok": False, "penetration_mm": None,
                     "why": f"{who} was drawn and not simulated ({A['status']}): what it meets, and whether it follows its plan, is not in this run"})
    return rows


def collision_rows(entry, rec):
    c = rec.get("contacts")
    if not c:
        return None
    rest, group, own = rec.get("rest", REST), item_groups(entry.get("attach")), entry.get("owners") or {}
    carried = {}
    for x in rec.get("attach") or []:
        if x.get("result") == "attached":
            to = x["to"]
            who = ("item", to["item"]) if to.get("item") else ("arm", to["arm"]) if to.get("arm") else (to["urdf"], key(to["link"]))
            carried.setdefault(f"item:{x['item']}", []).append((x["t0"] + rest, x["t1"] + rest if x.get("t1") is not None else 1e9, who))
    for h in entry.get("holds") or []:
        carried.setdefault(f"item:{h['item']}", []).append((h["t0"] + rest, h["t1"] + rest, ("pad", h["link"])))

    def carrier(label, who):
        if who[0] == "item":
            return label == f"item:{who[1]}"
        if who[0] in ("arm", "pad"):
            return label.startswith(who[0] + ":")
        return label.partition("/")[0] == who[0]

    def name(who):
        return who[1] if who[0] in ("item", "arm", "pad") else f"{who[0]}/{who[1]}"
    rows, touches, untold, still, fixed = [], 0, 0, set(c.get("still") or []), []
    for p in c.get("pairs") or []:
        a, b = p["a"], p["b"]
        if a in still and b in still:
            if p["min_sep"] < -NOISE_M:
                fixed.append({"a": a, "b": b, "penetration_mm": round(-p["min_sep"] * 1000, 3)})
            continue
        ka, kb = body_kind(a), body_kind(b)
        mine = [w for lbl in (a, b) for w in carried.get(lbl, []) if carrier(b if lbl == a else a, w[2])]
        if mine:
            p = None if any(w[2][0] in ("item", "arm", "pad") for w in mine) else uncarried(p, [w[:2] for w in mine])
            if p is None or p == "untold":
                untold += p == "untold"
                continue
        if ka == kb == "item" and b[5:] in group.get(a[5:], ()):
            continue
        pen = max(-p["min_sep"], 0.0)
        rest_pen = max(-(p.get("rest_min_sep") or 0.0), 0.0) if p.get("rest") else 0.0
        if rest_pen <= NOISE_M and pen - rest_pen <= NOISE_M:
            touches += 1
            continue
        deep = p["min_sep_t"] - rest
        window = [(lbl, w) for lbl in (a, b) for w in carried.get(lbl, []) if w[0] <= p["min_sep_t"] <= w[1]]
        mods = [own.get(x.partition("/")[0]) for x in (a, b) if "/" in x and ":" not in x]
        plan = plan_at(entry, deep, {a.partition("/")[0], b.partition("/")[0]})
        row = {"kind": "contact", "a": a, "b": b, "kinds": [ka, kb], "first_s": round(p["first"] - rest, 3), "last_s": round(p["last"] - rest, 3),
               "deepest_s": round(deep, 3), "penetration_mm": round(pen * 1000, 3), "rest_penetration_mm": round(rest_pen * 1000, 3), "as_built": rest_pen > NOISE_M,
               "force_n": round(p["max_force_n"], 2), "steps": p.get("steps"),
               "carried": {"item": window[0][0][5:], "by": name(window[0][1][2])} if window else None,
               "module": plan.get("module") or next((m for m in mods if m), None), **{k: v for k, v in plan.items() if k != "module"}}
        why = f"{a} and {b} went {pen * 1000:.2f} mm into each other" \
            + (f", {rest_pen * 1000:.2f} mm before the plan began (the pieces are built into each other)" if row["as_built"] else "") \
            + (f", while {row['carried']['item']} was carried by {row['carried']['by']}" if window else "") \
            + f"; {p['max_force_n']:.1f} N at most, from {row['first_s']:.1f} to {row['last_s']:.1f} s, deepest at {deep:.1f} s" \
            + (f" (row {plan['row']}, {plan.get('operation')})" if plan.get("row") is not None else "")
        rows.append({**row, "ok": None, "event": True, "why": why})
    ran = [("", "the arm", c["arm"])] if c.get("arm") else [(f"{k}/", f"the arm of {k}", v) for k, v in (c.get("arms") or {}).items()]
    for tag, who, A in ran:
        rows += arm_rows(entry, A, tag, who, rest)
    if c.get("error"):
        rows.append({"kind": "contact_report", "a": None, "b": None, "first_s": None, "last_s": None, "ok": False, "penetration_mm": None,
                     "why": "the contacts of the run were not read all the way: " + str(c["error"])})
    if c.get("carrier_leaks"):
        rows.append({"kind": "carrier_filter", "a": None, "b": None, "first_s": None, "last_s": None, "ok": False, "penetration_mm": None,
                     "why": f"an item still made contacts with what carries it in {c['carrier_leaks']} steps: the filter set during the run was not taken"})
    return {"pairs_seen": len(c.get("pairs") or []), "rest_pairs_filtered": c.get("filtered"), "touches": touches, **({"carried_untold": untold} if untold else {}), **({"fixed": fixed} if fixed else {}), "rows": rows, "steps_read": c.get("steps"), "error": c.get("error"),
            "carrier_filter": {"changes": c.get("carrier_changes", 0), "leaks": c.get("carrier_leaks", 0), "kept_apart": c.get("kept_apart"),
                               **({"locked": c["locked"]} if c.get("locked") else {})},
            "noise_mm": NOISE_M * 1000, **({"tunnel": c["tunnel"]} if c.get("tunnel") else {}), **({"arm_physics": ran[0][2].get("status")} if c.get("arm") else {"arm_physics": {t[:-1]: A.get("status") for t, _, A in ran}} if ran else {})}


BAD_URDF = (OSError, ET.ParseError, AttributeError, ValueError, IndexError)


def tilt(D):
    D = np.asarray(D, float)
    return np.degrees(np.arctan2(np.hypot(D[..., 0, 2], D[..., 1, 2]), D[..., 2, 2]))


def urdf_links(path):
    root = ET.parse(path).getroot()
    kids = {j.find("child").get("link") for j in root.findall("joint")}

    def com(x):
        o = x.find("inertial/origin")
        return None if x.find("inertial") is None else [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
    return [(x.get("name"), com(x)) for x in sorted(root.findall("link"), key=lambda x: x.get("name") in kids)]


def body_labels(rec, urdf):
    poses = rec.get("poses") or {}
    return {key(str(p).rsplit("/", 1)[-1]): k for k, p in (rec.get("bodies") or {}).items()
            if str(p).split("/")[1:4] == ["World", urdf, "Geometry"] and k in poses}


def is_loose(u):
    return not u.get("fixed_base") and not u.get("moving_joints")


def joints_back(entry, rec, module, i0):
    own, poses, plan, away, lost = entry.get("owners") or {}, rec.get("poses") or {}, {}, [], []
    drove = {f"{m['urdf']}/{m['name']}" for m in rec.get("moving") or []}
    for v in sorted((v for v in entry.get("moves") or [] if own.get(v["urdf"]) == module and v["seconds"] > 0), key=lambda v: v["start_s"]):
        if f"{v['urdf']}/{v['joint']}" in drove:
            plan.setdefault(f"{v['urdf']}/{v['joint']}", []).append(v)
    away += [f"the plan leaves {k} at {m[-1]['to']:g} (from {m[0]['from']:g})" for k, m in plan.items() if abs(m[-1]["to"] - m[0]["from"]) > 1e-9]
    for u in entry.get("urdfs") or []:
        if own.get(u["name"]) != module or is_loose(u):
            continue
        seen, off = 0, []
        for label in body_labels(rec, u["name"]).values():
            if len(poses[label]) > i0:
                A, B = np.asarray(poses[label][i0], float), np.asarray(poses[label][-1], float)
                mm, deg, seen = float(np.linalg.norm(B[:3, 3] - A[:3, 3])) * 1000, angle(A[:3, :3].T @ B[:3, :3]), seen + 1
                if not (mm <= NOISE_M * 1000 and deg <= math.degrees(noise_rad())):
                    off.append((mm, deg, label))
        if not seen and u.get("moving_joints"):
            lost.append(u["name"])
        if off:
            mm, deg, label = max(off)
            away.append(f"{label} of {u['name']} stands {mm:.1f} mm and {deg:.1f} deg from where it stood")
    if away:
        return False, "; ".join(away)
    return (None, "no poses of the bodies of " + ", ".join(lost) + " in the recording") if lost else (True, None)


def loose_rows(entry, rec, job_dir):
    t, rest, own = np.asarray(rec.get("t") or [], float), rec.get("rest", REST), entry.get("owners") or {}
    i0, rows, skipped, back = upto(t, rest), [], [], {}

    def near(mm, deg):
        return bool(mm <= NOISE_M * 1000 and deg <= math.degrees(noise_rad()))
    for u in entry.get("urdfs") or []:
        if not is_loose(u):
            continue
        name, mod = u["name"], own.get(u["name"])
        try:
            link, com = urdf_links(Path(job_dir) / u["urdf"])[0]
        except BAD_URDF as e:
            skipped.append({"urdf": name, "why": f"its URDF cannot be read ({type(e).__name__})"})
            continue
        labels = body_labels(rec, name)
        label = labels.get(key(link), next(iter(labels.values())) if len(labels) == 1 else None)
        P = np.asarray((rec.get("poses") or {}).get(label) or [], float)[:len(t)]
        if com is None or len(P) <= i0:
            skipped.append({"urdf": name, "why": "its URDF gives no centre of mass" if com is None else "no poses of it in the recording"})
            continue
        M = np.asarray(u.get("pose_m") or np.eye(4), float)
        c = P[:, :3, :3] @ com + P[:, :3, 3]
        settle, lean = float(np.linalg.norm(c[i0] - (M[:3, :3] @ com + M[:3, 3]))) * 1000, float(tilt(P[i0, :3, :3] @ M[:3, :3].T))
        d, tl = np.linalg.norm(c[i0:] - c[i0], axis=1) * 1000, tilt(P[i0:, :3, :3] @ P[i0, :3, :3].T)
        k, drop = int(np.argmax(d)), float((c[i0, 2] - c[i0:, 2]).max()) * 1000
        row = {"kind": "loose_part", "urdf": name, "module": mod, "end_mm": round(float(d[-1]), 2), "max_mm": round(float(d[k]), 2),
               "max_at_s": round(float(t[i0 + k] - rest), 2), "tilt_deg": round(float(tl[-1]), 3), "max_tilt_deg": round(float(tl.max()), 3),
               "drop_mm": round(drop, 2), "settle_mm": round(settle, 2), "settle_tilt_deg": round(lean, 3)}
        found = [] if near(settle, lean) else [f"settled {settle:.1f} mm and {lean:.2f} deg from where the job puts it in the {rest:g} s before the plan began"]
        if len(d) < 2:
            row.update(ok=None, why="not judged: the recording ends with the settling time")
            rows.append(row)
            continue
        if not near(d[-1], tl[-1]):
            found.append(f"ends {d[-1]:.1f} mm from where it rested, tilted {tl[-1]:.2f} deg; {d[k]:.1f} mm away at most ({t[i0 + k] - rest:.1f} s)"
                         + (f", {drop:.1f} mm lower at its lowest" if drop > NOISE_M * 1000 else ""))
            if mod not in back:
                back[mod] = joints_back(entry, rec, mod, i0)
            yes, why = back[mod]
            row["module_back"] = {"back": yes, **({"why": why} if why else {})}
            found.append("no joint of its module stands elsewhere at the end" if yes else f"the joints of its module: {why}")
        rows.append(mark(row, found))
    return {"rows": rows, "parts": len(rows), "events": sum(bool(r.get("event")) for r in rows), "not_judged": sum(r["ok"] is None and not r.get("event") for r in rows),
            "skipped": skipped, "noise_mm": NOISE_M * 1000, "reference": {"frame": i0, "t_s": float(t[i0]) if len(t) else None}}


def item_groups(attach):
    group = {}
    for x in attach or []:
        if x["to"].get("item"):
            g = group.get(x["item"], {x["item"]}) | group.get(x["to"]["item"], {x["to"]["item"]})
            for i in g:
                group[i] = g
    return group


def held_until(attach, item, t):
    at = 0.0
    for x in sorted((x for x in attach or [] if x["item"] == item), key=lambda x: x["t0"]):
        if x["t0"] > at + 1e-9:
            break
        at = float("inf") if x["t1"] is None else max(at, x["t1"])
    return at >= t


def fast_links(moved, per_s, flown):
    """(name, speed, place) of the arm links that moved faster than a blow-up since the last read; a pose that is no number counts too."""
    out = []
    for nm, (was, now) in moved.items():
        if nm in flown or was is None:
            continue
        now = np.asarray(now, float)
        v = float(np.linalg.norm(now[:3, 3] - np.asarray(was, float)[:3, 3])) * per_s
        if not v <= REAL["blowup_m_s"]:
            out.append((nm, round(v, 3) if math.isfinite(v) else None, [round(float(x), 4) for x in now[:3, 3]]))
    return out


def blowup_rows(rec, entry=None):
    t, rest, rows = np.asarray(rec.get("t") or [], float), rec.get("rest", REST), []
    jumps = {}
    for x in [*((entry or {}).get("sets") or []), *((entry or {}).get("attach") or [])]:
        jumps.setdefault(f"item:{x['item']}", []).append(float(x["t"] if "t" in x else x["t0"]))
    for name, P in (rec.get("poses") or {}).items():
        if (name.startswith("item:") and entry is None) or len(P) < 2 or len(t) < 2:
            continue
        P = np.asarray(P, float)[:len(t)]
        if not np.all(np.isfinite(P)):
            k = int(np.argmax(~np.isfinite(P).reshape(len(P), -1).all(axis=1)))
            rows.append({"kind": "blowup", "body": name, "t_s": round(float(t[k] - rest), 3), "speed_m_s": None, "ok": False,
                         "why": f"{name} is no longer a number from {t[k] - rest:.2f} s on: the physics blew up"})
        else:
            tp = t[:len(P)] - rest
            dt = np.maximum(np.diff(tp), 1e-9)
            v = np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1) / dt
            for tj in jumps.get(name) or []:
                v[(tp[:-1] - dt <= tj) & (tj <= tp[1:] + dt)] = 0.0
            fast = np.flatnonzero(v > REAL["blowup_m_s"])
            if len(fast):
                k = int(fast[0])
                rows.append({"kind": "blowup", "body": name, "t_s": round(float(tp[k + 1]), 3), "speed_m_s": round(float(v[k]), 2), "ok": False,
                             "why": f"{name} moved at {v[k]:.1f} m/s at {tp[k + 1]:.2f} s: it flew off"})
        if len(rows) >= 20:
            break
    return rows


def judge(entry, rec):
    tp, out, errors = np.asarray(rec["t"], float) - rec.get("rest", REST), {}, []
    J = joint_table(entry, rec)
    D = drive_rows(entry, rec, tp, J)
    if D:
        out["drives"] = D
    if entry.get("joint_expect"):
        out["pressed"] = {"rows": pressed_rows(entry, rec, tp, J)}
    if entry.get("attach") or entry.get("expect") or entry.get("sets"):
        out["carries"] = {"attach": attach_rows(entry, tp, rec["poses"], rec.get("attach")), "sets": len(entry.get("sets") or []),
                          "expect": expect_rows(entry, tp, rec["poses"])}
    arms = arms_of(entry)
    if arms:
        out["transfer"] = tr = {}
        hand = {"arm:" + ln: v for ln, v in (rec.get("hand") or {}).items() if len(v) == len(tp)}
        for arm in arms:
            try:
                if "holds" not in tr:
                    tr.update(transfer_report(entry, tp, {**rec["poses"], **hand}))
                A, tag, grip = arm_model(arm), arm_tag(entry, arm), rec.get("grip")
                grip = grip.get(arm.get("name")) if isinstance(grip, dict) else grip
                for h in tr["holds"]:
                    if "t0" in h and grip and h.get("arm") in (None, arm.get("name")):
                        i = int(np.argmin(np.abs(tp - (h["t0"] + h["t1"]) / 2)))
                        W0, W1 = (np.asarray(rec["poses"][f"pad:{tag}{f}"][i]) for f in A["pads"])
                        h.update(pad_gap_mm=round(float((W1[:3, 3] - W0[:3, 3]) @ W0[:3, 0]) * 1000, 2), drive=[grip[i], round(drive_at(A, tp[i]), 5)])
            except Exception:  # noqa: BLE001
                tr["error"] = (tr.get("error") or "") + traceback.format_exc()[-1500:]
                errors.append({"part": "the holds of the arm" + (f" {arm.get('name')}" if len(arms) > 1 else ""),
                               "why": "they could not be judged: " + traceback.format_exc().strip().splitlines()[-1][:300]})
    col = collision_rows(entry, rec)
    if col:
        out["collisions"] = col
    try:
        lost = loose_rows(entry, rec, ROOT)
    except Exception as err:  # noqa: BLE001
        lost = {"rows": [], "skipped": []}
        errors.append({"part": "the loose parts of the modules", "why": "they could not be judged: " + repr(err)[:300]})
    if lost["rows"] or lost["skipped"]:
        out["loose"] = lost
    bad = blowup_rows(rec, entry)
    if bad:
        out["blowup"] = bad
    if errors:
        out["errors"] = errors
    return out


def tally(res):
    D, K, T, C, L, P = (res.get(k) or {} for k in ("drives", "carries", "transfer", "collisions", "loose", "pressed"))
    rows = {"contact": C.get("rows"), "loose": L.get("rows"), "move": D.get("moves"), "wave": D.get("waves"), "mimic": D.get("mimic"), "command": D.get("infeasible"),
            "joint": [{"ok": False} for _ in D.get("not_found") or []], "attach": K.get("attach"), "expect": K.get("expect"), "hold": T.get("holds"),
            "blowup": res.get("blowup"), "pressed": P.get("rows")}

    def count(v):
        n, m = sum(r.get("ok") is None and bool(r.get("event")) for r in v), sum(r.get("ok") is None and not r.get("event") for r in v)
        return {"passed": sum(r.get("ok") is True for r in v), "failed": sum(r.get("ok") is False for r in v), **({"events": n} if n else {}), **({"not_judged": m} if m else {})}
    out = {k: count(v) for k, v in rows.items() if v}
    return {"verdicts": out, "failed_rows": sum(v["failed"] for v in out.values()) + (len(res.get("errors") or []) or bool(T.get("error"))),
            "events": sum(v.get("events", 0) for v in out.values())}


def failed_entries(entries):
    return [n for n, e in entries.items() if e.get("status") != "complete" or e.get("failed_rows")]


def selftest(entry):
    """The frames and holds of every arm of the entry replayed without physics, the items carried from arm to arm; with several arms, one result per arm."""
    arms = arms_of(entry)
    many, items = len(arms) > 1, {i["id"]: i for i in entry.get("items") or []}
    run = {a.get("name"): (arm_model(a), arm_tag(entry, a)) for a in arms}
    t = np.unique(np.r_[np.arange(0.0, max(A["t"][-1] for A, _ in run.values()) + 1e-9, 1 / args.fps), [h[k] for h in entry.get("holds") or [] for k in ("t0", "t1")]])
    poses, outs = {f"item:{k}": np.broadcast_to(np.asarray(i["pose_m"], float), (len(t), 4, 4)) for k, i in items.items()}, {}
    for n, (A, tag) in run.items():  # a plan of hours has millions of frames: only the links that hold something are followed
        held = {h["link"] for h in entry.get("holds") or [] if (h.get("arm") if h.get("arm") in run else next(iter(run))) == n}
        poses.update({f"arm:{tag}{ln}": P for ln, P in arm_links(A, t, sorted(held & {A["base"], *(j["child"] for j in A["chain"])})).items()})
        ends = [pad_gap(A, arm_fk(A["chain"], A["base"], {A["drive"]: A[k]})) for k in ("open", "closed")] if A["pads"] else [math.nan] * 2
        speed = float(np.abs(np.diff(A["q"][:, A["names"].index(A["drive"])]) / np.diff(A["t"])).max()) * A["stroke"] / abs(A["closed"] - A["open"]) \
            if A["pads"] else 0.0
        outs[n] = out = {"frames": len(A["t"]), "seconds": float(A["t"][-1]), "joints": A["names"], "fingers": list(A["pads"]),
                         "pad_gap_mm": {"open": round(ends[0] * 1000, 2), "closed": round(ends[1] * 1000, 2)} if A["pads"] else None,
                         "finger_speed_mm_s": round(speed * 1000, 1), "grips": [], "problems": []}
        if np.any(np.diff(A["t"]) <= 0):
            out["problems"].append("the frame times do not increase")
        if speed > A["grasp"]["finger_speed_m_s"]:
            out["problems"].append(f"the frames move a finger at {speed * 1000:.0f} mm/s, the gripper here follows at {A['grasp']['finger_speed_m_s'] * 1000:.0f} mm/s")
        if A["mount"]:
            out["grips_not_checked"] = f"the arm rides on {A['mount'].get('urdf')}/{A['mount'].get('link')}, whose path is known only in the run"
    taken = [(x["item"], x["t0"] if "t0" in x else x["t"]) for x in (entry.get("attach") or []) + (entry.get("sets") or [])] if many else []
    unknown, put = set(), {}
    for h in sorted(entry.get("holds") or [], key=lambda h: h["t0"]):
        n = h.get("arm") if h.get("arm") in run else next(iter(run))
        (A, tag), out, label = run[n], outs[n], f"arm:{run[n][1]}{h['link']}"
        if h["item"] not in items or label not in poses:
            continue
        if A["mount"] or any(k == h["item"] and x < h["t0"] for k, x in taken):
            unknown.add(h["item"])
        if h["item"] in unknown:
            continue
        bad, (_, pw, pl) = out["problems"], A["grasp"]["pad_size_m"]
        it, link, was = items[h["item"]], poses[label], poses[f"item:{h['item']}"]
        i0, i1 = since(t, h["t0"]), int(np.argmin(np.abs(t - h["t1"])))
        start = was[i0].copy()
        if h["item"] in put and np.linalg.norm(start[:3, 3] - put[h["item"]]) * 1000 <= REPLAY_MM:
            start[:3, 3] = put[h["item"]]  # nothing falls here: let go a little above its place, it stands in it when it is taken again
        put.pop(h["item"], None)
        if h.get("pose"):
            put[h["item"]] = np.asarray(h["pose"], float)[:3, 3]
        now_at = was if was.flags.writeable else was.copy()
        now_at[i0:i1 + 1] = link[i0:i1 + 1] @ np.linalg.inv(link[i0]) @ start
        now_at[max(i0, i1 + 1):] = link[i1] @ np.linalg.inv(link[i0]) @ start
        poses[f"item:{h['item']}"] = now_at
        if not A["pads"]:
            continue
        now = arm_at(A, h["t0"])
        W = [now[f] @ T for f, T in A["pads"].items()]
        mid = np.linalg.inv(start) @ np.r_[(W[0][:3, 3] + W[1][:3, 3]) / 2, 1]
        u, s = np.abs(start[:3, :3].T @ W[0][:3, :3]), it["size_m"]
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
    one = outs[next(iter(outs))]
    if not many and run[next(iter(run))][0]["mount"]:
        return one
    rep = transfer_report(entry, t, poses, REPLAY_MM)
    holds = [h for h in rep["holds"] if h["item"] not in unknown]
    ends = {k: [row[3] for row in v["final_pose_m"][:3]] for k, v in rep["items"].items() if k not in unknown}
    late = [f"{h['item']}: {h['result']}" + (f" ({h['why']})" if h.get("why") else "") for h in holds if h["result"] != "carried"]
    if not many:
        one.update(holds=holds, items_end_m=ends)
        one["problems"] += late
        return one
    for n, v in outs.items():
        v["holds"] = [h for h in holds if h.get("arm") == n]
    return {"arms": outs, "holds": holds, "items_end_m": ends, **({"items_not_followed": sorted(unknown)} if unknown else {}),
            "problems": [f"{n}: {x}" for n, v in outs.items() for x in v["problems"]] + late}


def plantest(entry):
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
        if x["item"] not in items or (x["to"].get("item") and x["to"]["item"] not in items) or (x["to"].get("urdf") and x["to"]["urdf"] not in names) or (x["to"].get("arm") and not arms_of(entry))                 or (x["to"].get("of") and x["to"]["of"] not in {a["name"] for a in arms_of(entry)}):
            bad.append(f"attach {x['item']} to {x['to']}: no such item, URDF or arm")
        if x.get("t1") is not None and x["t1"] < x["t0"]:
            bad.append(f"attach {x['item']}: ends before it starts")
    for x in (entry.get("sets") or []) + (entry.get("expect") or []):
        if x["item"] not in items:
            bad.append(f"{x['item']}: no such item")
    for x in entry.get("solids") or []:
        V, F = x.get("vertices") or [], x.get("faces") or []
        edges = {}
        for tri in F:
            for a, b in zip(tri, [*tri[1:], tri[0]], strict=True):
                edges[(min(a, b), max(a, b))] = edges.get((min(a, b), max(a, b)), 0) + 1
        if len(V) < 4 or not F or any(len(t) != 3 or not all(isinstance(i, int) and 0 <= i < len(V) for i in t) for t in F) \
                or any(n != 2 for n in edges.values()):
            bad.append(f"solid {x.get('name')}: not a closed mesh of triangles")
    for h in entry.get("holds") or []:
        if h.get("arm") is not None and h["arm"] not in {a["name"] for a in arms_of(entry)}:
            bad.append(f"hold of {h['item']}: no arm {h['arm']}")
    led = {(u["name"], h["mimic"]["joint"]) for u in entry.get("urdfs") or [] for h in u.get("drive_hold_targets") or [] if h.get("mimic")}
    fast = too_fast(entry, {f"{u}/{n}": h.get("velocity") for u, hs in names.items() for n, h in hs.items()})
    return {"seconds": plan_end(entry), "moves": len(entry.get("moves") or []), "waves": len(entry.get("waves") or []),
            "followers": sum(1 for u in entry.get("urdfs") or [] for h in u.get("drive_hold_targets") or [] if h.get("mimic")),
            "leaders_moved": sum(1 for v in entry.get("moves") or [] if (v["urdf"], v["joint"]) in led),
            "model_limits": sum(1 for u in entry.get("urdfs") or [] for h in u.get("drive_hold_targets") or [] if (h.get("effort") or 0) > 0),
            "attach": len(entry.get("attach") or []), "sets": len(entry.get("sets") or []), "expect": len(entry.get("expect") or []),
            "items": len(items), "solids": len(entry.get("solids") or []), "problems": bad,
            "over_speed": [f"{x['urdf']}/{x['joint']} at {x['start_s']} s: {x['peak_speed']:g} asked, limit {x['velocity_limit']:g}" for x in fast]}


if args.selftest:
    found = {e["name"]: {**(selftest(e) if arms_of(e) else {"problems": []}), "plan": plantest(e)} for e in JOB["entries"]
             if arms_of(e) or e.get("items") or e.get("waves") or e.get("attach") or e.get("solids")}
    print(json.dumps(found, indent=1))
    raise SystemExit(1 if any(v["problems"] or v["plan"]["problems"] for v in found.values()) else 0)

if args.rejudge:
    rec = json.loads(Path(args.rejudge[0]).read_text(encoding="utf-8"))
    name = rec.get("entry") or Path(args.rejudge[0]).name.removesuffix("_timeline.json")
    ran = Path(args.rejudge[0]).with_name("job.json")  # the job as it ran, beside the recording when only a part of it was run
    entry = next((e for e in (json.loads(ran.read_text(encoding="utf-8")) if ran.is_file() else JOB)["entries"] if e["name"] == name), None)
    if entry is None:
        raise SystemExit(f"the job has no entry {name}")
    found = judge(entry, rec)
    found = {"entry": name, "windows": entry.get("windows"), **tally(found), **found}
    print(json.dumps(found, indent=1))
    raise SystemExit(1 if found["failed_rows"] else 0)


def isaac():
    global app, FAILED
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": args.width, "height": args.height, "window_width": args.width,
                         "window_height": args.height, "renderer": "RaytracedLighting", "multi_gpu": False, "max_gpu_count": 1,
                         "limit_cpu_threads": 8, "enable_crashreporter": False, "shutdown_watchdog_timeout": 30, "sync_loads": True})
    import carb
    import omni.physx
    import omni.timeline
    import omni.usd
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
    save(status="app_started", startup_s=round(time.monotonic() - T0, 1))

    def gfm(m):
        return Gf.Matrix4d(*np.asarray(m, float).T.reshape(-1).tolist())

    def npm(g):
        return np.array(g, float).T

    def import_urdf(urdf, usd_dir, fixed_base, self_collision=True):
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

        usd_dir.mkdir(parents=True, exist_ok=True)
        cfg = URDFImporterConfig(urdf_path=str(urdf), usd_path=str(usd_dir), fix_base=fixed_base, merge_fixed_joints=False,
                                 merge_mesh=False, collision_from_visuals=False, allow_self_collision=self_collision, debug_mode=False)
        ret = Path(str(URDFImporter(cfg).import_urdf()))
        for c in (ret, usd_dir / ret, Path.cwd() / ret):
            if c.is_file():
                return c.resolve()
        return sorted(usd_dir.rglob("*.usd*"), key=lambda p: len(p.parts))[0].resolve()

    def add_items(stage, entry, bodies, gp):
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

        def shape(path, kind, size, centre, rgb, turn_deg=0.0, axis="Z"):
            if kind == "cylinder":
                g = UsdGeom.Cylinder.Define(stage, path)
                g.CreateAxisAttr(axis)
                g.CreateRadiusAttr(size[0] / 2)
                g.CreateHeightAttr(size[1])
                UsdGeom.Xformable(g).AddTranslateOp().Set(Gf.Vec3d(*centre))
            elif kind == "box" and sheet_hull(size) is not None:
                V, F = sheet_hull(size)
                g = UsdGeom.Mesh.Define(stage, path)
                g.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in V / HULL_UNIT])
                g.CreateFaceVertexCountsAttr([len(f) for f in F])
                g.CreateFaceVertexIndicesAttr([i for f in F for i in f])
                g.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
                x = UsdGeom.Xformable(g)
                x.AddTranslateOp().Set(Gf.Vec3d(*centre))
                x.AddScaleOp().Set(Gf.Vec3f(HULL_UNIT))
            else:
                g = UsdGeom.Cube.Define(stage, path)
                g.CreateSizeAttr(1.0)
                x = UsdGeom.Xformable(g)
                x.AddTranslateOp().Set(Gf.Vec3d(*centre))
                if turn_deg:
                    x.AddRotateZOp().Set(turn_deg)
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
            if arms_of(entry):
                prb.CreateEnableCCDAttr(True)
            rb = UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(path))
            rb.CreateVelocityAttr(Gf.Vec3f(0, 0, 0))
            rb.CreateAngularVelocityAttr(Gf.Vec3f(0, 0, 0))
            if it.get("hollow") and it["shape"] == "cylinder":
                floor = it["hollow"]["floor_mm"] / 1000
                shape(f"{path}/floor", "cylinder", (s[0], floor), (0.0, 0.0, floor / 2), (0.85, 0.55, 0.2))
                for j, (size, centre, turn) in enumerate(cup_wall(s, it["hollow"])):
                    shape(f"{path}/wall{j}", "wall", size, centre, (0.85, 0.55, 0.2), turn_deg=turn)
            elif it.get("round"):
                shape(f"{path}/shape", "cylinder", (s[2], s["xy".index(it["round"])]), (0.0, 0.0, s[2] / 2), (0.85, 0.55, 0.2), axis=it["round"].upper())
            else:
                shape(f"{path}/shape", it["shape"], s, (0.0, 0.0, s[-1] / 2), (0.85, 0.55, 0.2))
            bodies[f"item:{it['id']}"] = path
        return body, shape

    def arm_physics(stage, prim, path, arm, A, links, names, xc, tag=""):
        jmap = names.get("joints") or {}
        jprim = {p.GetName(): p for p in Usd.PrimRange(prim) if p.IsA(UsdPhysics.Joint)}
        efforts = {j["name"]: j.get("effort") for j in arm["kinematics"].get("joints") or []}
        driven = {}
        for k, n in enumerate(A["names"]):
            if n == A["drive"]:
                continue
            jp = jprim.get(jmap.get(n) or n)
            if jp is None:
                return f"not used: no joint {n} in the USD", None
            driven[n] = (jp, k)
        root = A["base"]
        while root not in links:
            root = next((j["child"] for j in A["chain"] if j["parent"] == root and j["type"] == "fixed"), None)
            if root is None:
                return f"not used: no base link {A['base']} in the USD", None
        def on_body(j, r):
            t_ = j.GetRelationship(r).GetTargets()
            return bool(t_) and stage.GetPrimAtPath(t_[0]).HasAPI(UsdPhysics.RigidBodyAPI)

        ties = [j for j in jprim.values() if j.IsA(UsdPhysics.FixedJoint) and not all(on_body(j, r) for r in ("physics:body0", "physics:body1"))]
        anchored = bool(ties)
        if A.get("mount_path"):
            for j in ties:
                UsdPhysics.Joint(j).CreateJointEnabledAttr(False)
            for q_ in Usd.PrimRange(prim):
                if q_.HasAPI(UsdPhysics.ArticulationRootAPI):
                    q_.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                    q_.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
            base = stage.GetPrimAtPath(links[root])
            R = np.linalg.inv(npm(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(A["mount_path"])))) @ npm(xc.GetLocalToWorldTransform(base))
            fj = UsdPhysics.FixedJoint.Define(stage, f"{path}/mount")
            fj.CreateBody0Rel().SetTargets([Sdf.Path(A["mount_path"])])
            fj.CreateBody1Rel().SetTargets([base.GetPath()])
            fj.CreateLocalPos0Attr(Gf.Vec3f(*R[:3, 3]))
            fj.CreateLocalRot0Attr(Gf.Quatf(*quat(R[:3, :3])))
            fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            fj.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
            own = [q_.GetPath() for q_ in Usd.PrimRange(prim) if q_.HasAPI(UsdPhysics.RigidBodyAPI)]
            UsdPhysics.FilteredPairsAPI.Apply(base).CreateFilteredPairsRel().AddTarget(Sdf.Path(A["mount_path"]))
            for i_, a_ in enumerate(own):
                rel_ = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(a_)).CreateFilteredPairsRel()
                for b_ in own[i_ + 1:]:
                    rel_.AddTarget(b_)
        elif not anchored:
            base = stage.GetPrimAtPath(links[root])
            W = npm(xc.GetLocalToWorldTransform(base))
            fj = UsdPhysics.FixedJoint.Define(stage, f"{path}/world_anchor")
            fj.CreateBody1Rel().SetTargets([base.GetPath()])
            fj.CreateLocalPos0Attr(Gf.Vec3f(*W[:3, 3]))
            fj.CreateLocalRot0Attr(Gf.Quatf(*quat(W[:3, :3])))
            fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            fj.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        paths = {}
        grip_joint = jprim.get(jmap.get(A["drive"]) or A["drive"])
        if grip_joint is not None:
            dg = UsdPhysics.DriveAPI.Apply(grip_joint, "angular")
            dg.CreateTypeAttr("force")
            dg.CreateStiffnessAttr(float(GAINS["angular_stiffness"]))
            dg.CreateDampingAttr(float(GAINS["angular_damping"]))
            dg.CreateMaxForceAttr(float(GAINS["max_force"]))
            dg.CreateTargetPositionAttr(math.degrees(float(A["q"][0, A["names"].index(A["drive"])])))
            dg.CreateTargetVelocityAttr(0.0)
            paths[A["drive"]] = (str(grip_joint.GetPath()), A["names"].index(A["drive"]))
        for n, (jp, k) in driven.items():
            q0 = math.degrees(float(A["q"][0, k]))
            d = UsdPhysics.DriveAPI.Apply(jp, "angular")
            d.CreateTypeAttr("force")
            d.CreateStiffnessAttr(float(GAINS["angular_stiffness"]))
            d.CreateDampingAttr(float(GAINS["angular_damping"]))
            d.CreateMaxForceAttr(float(efforts[n]) if isinstance(efforts.get(n), (int, float)) and efforts[n] > 0 else float(GAINS["max_force"]))
            d.CreateTargetPositionAttr(q0)
            d.CreateTargetVelocityAttr(0.0)
            PhysxSchema.JointStateAPI.Apply(jp, "angular").CreatePositionAttr(q0)
            paths[n] = (str(jp.GetPath()), k)
        armg = UsdPhysics.CollisionGroup.Define(stage, f"/World/Groups/{prim_name('arm_' + arm['name'])}")
        armg.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(Sdf.Path(path))
        for f in A["pads"]:
            UsdPhysics.CollisionGroup(stage.GetPrimAtPath(f"/World/Groups/{prim_name(tag + f)}")).CreateFilteredGroupsRel().AddTarget(armg.GetPath())
        prim.SetActive(True)
        how = f", mounted on {A['mount_path']} in its articulation" if A.get("mount_path") else "" if anchored else ", base anchored to the world by this runner"
        return "on" + how, paths

    def opened(prim):
        """The prim with nothing instanced under it: a walk over a prim does not enter an instance, and importers put the shapes of a link in one."""
        while inst := [q for q in Usd.PrimRange(prim) if q.IsInstance()]:
            for q in inst:
                q.SetInstanceable(False)
        return prim

    def lab_tool(stage, arm, links, collide, fingers=()):
        boxes = arm.get("tool_boxes")
        base = links.get(tool_parent(arm["kinematics"]))
        if not boxes or not base:
            return None
        for i, (lo, hi) in enumerate(boxes):
            lo, hi = np.asarray(lo, float), np.asarray(hi, float)
            c = UsdGeom.Cube.Define(stage, f"{base}/lab_tool_{i}")
            c.CreateSizeAttr(1.0)
            c.CreateDisplayColorAttr([Gf.Vec3f(0.18, 0.30, 0.55)])
            x = UsdGeom.Xformable(c)
            x.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2)))
            x.AddScaleOp().Set(Gf.Vec3f(*(hi - lo)))
            if collide:
                UsdPhysics.CollisionAPI.Apply(c.GetPrim()).CreateCollisionEnabledAttr(True)
                pc = PhysxSchema.PhysxCollisionAPI.Apply(c.GetPrim())
                pc.CreateContactOffsetAttr(REAL["contact_offset_m"])
                pc.CreateRestOffsetAttr(REAL["rest_offset_m"])
        for ln in fingers:
            pth = links.get(ln)
            if pth:
                for q in Usd.PrimRange(opened(stage.GetPrimAtPath(pth))):
                    if q.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(q).CreateCollisionEnabledAttr(False)
                    if q.IsA(UsdGeom.Imageable):
                        UsdGeom.Imageable(q).MakeInvisible()
        return len(boxes)

    def finger_parts(stage, arm, links, collide):
        """The parts the design fixes to the fingers (`kinematics.tool.finger_boxes`: {link: [[low, high] in the link's frame]}) as boxes under the
        finger links, so they move with the fingers and collide with what the fingers meet. Returns how many."""
        n = 0
        for ln, bs in ((arm["kinematics"].get("tool") or {}).get("finger_boxes") or {}).items():
            base = links.get(ln)
            for lo, hi in bs if base else ():
                lo, hi = np.asarray(lo, float), np.asarray(hi, float)
                c = UsdGeom.Cube.Define(stage, f"{base}/tool_part_{n}")
                c.CreateSizeAttr(1.0)
                c.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.30, 0.18)])
                x = UsdGeom.Xformable(c)
                x.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2)))
                x.AddScaleOp().Set(Gf.Vec3f(*(hi - lo)))
                if collide:
                    UsdPhysics.CollisionAPI.Apply(c.GetPrim()).CreateCollisionEnabledAttr(True)
                    pc = PhysxSchema.PhysxCollisionAPI.Apply(c.GetPrim())
                    pc.CreateContactOffsetAttr(REAL["contact_offset_m"])
                    pc.CreateRestOffsetAttr(REAL["rest_offset_m"])
                n += 1
        return n

    def draw_tool(stage, entry, arm, A, links, root):
        tool = arm.get("tool") or {}
        mnt, M0 = tool.get("mount") or {}, arm_fk(A["chain"], A["base"], {})
        if not (tool.get("usd") or tool.get("urdf")):
            return None
        if mnt.get("child") in M0:
            want = M0[mnt["child"]]
        elif mnt.get("parent") in M0:
            want = M0[mnt["parent"]] @ origin(mnt.get("xyz") or [0, 0, 0], mnt.get("rpy") or [0, 0, 0])
        else:
            return f"not drawn: the arm has no link {mnt.get('parent')}"
        on = mnt.get("parent") if mnt.get("parent") in M0 else mnt["child"]
        while on not in links:
            on = next((j["parent"] for j in A["chain"] if j["child"] == on), None)
            if on is None:
                return "not drawn: no link of the arm it hangs on is in the USD"
        src = (f"{root()}/{tool['usd']}" if tool.get("usd") else
               str(import_urdf(ROOT / tool["urdf"], OUT / "usd" / entry["name"] / prim_name(f"{arm['name']}_{tool.get('name') or 'tool'}"), True)))
        tp = UsdGeom.Xform.Define(stage, f"{links[on]}/tool").GetPrim()
        tp.GetReferences().AddReference(src)
        if not tp.GetChildren():
            raise FileNotFoundError(src)
        if "Physics" in tp.GetVariantSets().GetNames() and "none" in tp.GetVariantSets().GetVariantSet("Physics").GetVariantNames():
            tp.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("none")
        for q in list(Usd.PrimRange(opened(tp))):
            if q.IsA(UsdPhysics.Joint):
                q.SetActive(False)
                continue
            for a in q.GetAppliedSchemas():
                if a.startswith(("Physics", "Physx")):
                    q.RemoveAppliedSchema(a)
        xc = UsdGeom.XformCache()
        child = next((q for q in Usd.PrimRange(tp) if q.GetName() == mnt.get("child")), tp)
        C = np.linalg.inv(npm(xc.GetLocalToWorldTransform(tp))) @ npm(xc.GetLocalToWorldTransform(child))
        W = npm(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(links[on])))
        x = UsdGeom.Xformable(tp)
        x.ClearXformOpOrder()
        x.AddTransformOp().Set(gfm(np.linalg.inv(W) @ A["pose"] @ want @ np.linalg.inv(C)))
        return f"drawn from {tool.get('usd') or tool['urdf']} on {on}, without physics"

    def add_arm(stage, entry, arm, bodies, body, shape):
        A, tag = arm_model(arm), arm_tag(entry, arm)
        if A["mount"]:
            top = stage.GetPrimAtPath(f"/World/{A['mount'].get('urdf')}")
            mp = next((q_ for q_ in Usd.PrimRange(top) if q_.HasAPI(UsdPhysics.RigidBodyAPI) and key(q_.GetName()) == key(A["mount"].get("link"))),
                      None) if top.IsValid() else None
            if mp is None:
                raise ValueError(f"the arm is to ride on {A['mount'].get('urdf')}/{A['mount'].get('link')}, which is not in the scene")
            A["mount_path"], A["mount_off"] = str(mp.GetPath()), np.linalg.inv(npm(UsdGeom.XformCache().GetLocalToWorldTransform(mp))) @ A["pose"]
        gp, P0 = A["grasp"], arm_at(A, 0.0)
        UsdGeom.Xform.Define(stage, "/World/Grip")
        (th, pw, pl), jaws, pads, groups, slides = gp["pad_size_m"], {}, {}, {}, {}
        for f, T in A["pads"].items():
            jaws[f], pads[f] = (f"/World/Grip/{prim_name(tag + f)}_{k}" for k in ("jaw", "pad"))
            body(jaws[f], P0[f] @ T, True, 0.01, 0)
            body(pads[f], P0[f] @ T, False, gp["pad_mass_kg"], gp["pad_position_iterations"]).CreateDisableGravityAttr(True)
            shape(f"{pads[f]}/shape", "box", (th, pw, pl), (-th / 2, 0.0, 0.0), (0.15, 0.15, 0.17))
            pj = UsdPhysics.PrismaticJoint.Define(stage, f"/World/Grip/{prim_name(tag + f)}_slide")
            pj.CreateBody0Rel().SetTargets([Sdf.Path(jaws[f])])
            pj.CreateBody1Rel().SetTargets([Sdf.Path(pads[f])])
            pj.CreateAxisAttr("X")
            for pos, rot in ((pj.CreateLocalPos0Attr, pj.CreateLocalRot0Attr), (pj.CreateLocalPos1Attr, pj.CreateLocalRot1Attr)):
                pos(Gf.Vec3f(0, 0, 0))
                rot(Gf.Quatf(1, 0, 0, 0))
            pj.CreateLowerLimitAttr(-gp["travel_m"])
            pj.CreateUpperLimitAttr(gp["travel_m"])
            stiff = pad_stiffness(gp, 0.0)
            dr = UsdPhysics.DriveAPI.Apply(pj.GetPrim(), "linear")
            dr.CreateTypeAttr("force")
            dr.CreateStiffnessAttr(stiff)
            dr.CreateDampingAttr(gp["damping_n_s_m"])
            dr.CreateMaxForceAttr(stiff * gp["travel_m"])
            dr.CreateTargetPositionAttr(0.0)
            slides[f] = str(pj.GetPath())
            bodies[f"jaw:{tag}{f}"], bodies[f"pad:{tag}{f}"] = jaws[f], pads[f]
            if not holds_of(entry, arm):
                UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(f"{pads[f]}/shape")).CreateCollisionEnabledAttr(False)
        known = stage.GetPrimAtPath("/World/Groups/modules").IsValid()
        for nm, paths in (("modules", [] if known else [f"/World/{u['name']}" for u in entry["urdfs"]]), *((prim_name(tag + f), [p]) for f, p in pads.items())):
            groups[nm] = UsdPhysics.CollisionGroup.Define(stage, f"/World/Groups/{nm}")
            rel = groups[nm].GetCollidersCollectionAPI().CreateIncludesRel()
            for p in paths:
                rel.AddTarget(Sdf.Path(p))
        if pads:
            first, second = (groups[prim_name(tag + f)] for f in pads)
            for a, b in ((first, groups["modules"]), (first, second), (second, groups["modules"])):
                a.CreateFilteredGroupsRel().AddTarget(b.GetPath())
        asset, links, path, drive_paths = {"usd": None}, {}, f"/World/{prim_name(arm['name'])}", None

        def root():
            r = ROOT / "assets" if (ROOT / "assets").is_dir() else args.assets_root
            if not r:
                from isaacsim.storage.native import get_assets_root_path
                r = get_assets_root_path()
            return r

        try:
            asset["usd"] = (str(import_urdf(ROOT / arm["urdf"], OUT / "usd" / entry["name"] / prim_name(arm["name"]), True, False))
                            if arm.get("urdf") else f"{root()}/{arm['usd']}")
            prim = UsdGeom.Xform.Define(stage, path).GetPrim()
            prim.GetReferences().AddReference(asset["usd"])
            if not prim.GetChildren():
                raise FileNotFoundError(asset["usd"])
            if arm.get("urdf") and "Physics" in prim.GetVariantSets().GetNames():
                vs = prim.GetVariantSets().GetVariantSet("Physics")
                names_ = list(vs.GetVariantNames())
                vs.SetVariantSelection("physx" if "physx" in names_ else ("physics" if "physics" in names_ else names_[0]))
            x = UsdGeom.Xformable(prim)
            x.ClearXformOpOrder()
            x.AddTransformOp().Set(gfm(A["pose"]))
            names = {} if arm.get("urdf") else arm["kinematics"].get("usd") or {}  # the names of Isaac's own asset; a URDF keeps its own
            found = {p.GetName(): p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
            joints = sorted({p.GetName() for p in Usd.PrimRange(prim) if p.IsA(UsdPhysics.Joint)})
            xc, off = UsdGeom.XformCache(), {}
            for ln, M in arm_fk(A["chain"], A["base"], {}).items():
                p = found.get((names.get("links") or {}).get(ln) or ln)
                if p:
                    W, M = npm(xc.GetLocalToWorldTransform(p)), A["pose"] @ M
                    turn = math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(W[:3, :3].T @ M[:3, :3]) - 1) / 2))))
                    links[ln], off[ln] = str(p.GetPath()), [round(float(np.linalg.norm(W[:3, 3] - M[:3, 3])) * 1000, 3), round(turn, 3)]
            asset.update(links_found=sorted(found), joints_found=joints, links_used=links, fk_vs_usd_mm_deg=off,
                         links_not_found=[j["child"] for j in A["chain"] if j["child"] not in links],
                         joints_not_found=[n for n in A["names"] if ((names.get("joints") or {}).get(n) or n) not in joints])
            on = not args.no_arm_physics
            asset["lab_tool_boxes"] = lab_tool(stage, arm, links, on, list(A["pads"]))
            if n_parts := finger_parts(stage, arm, links, on):
                asset["tool_part_boxes"] = n_parts
            try:
                asset["tool"] = draw_tool(stage, entry, arm, A, links, root)
            except Exception as e:  # noqa: BLE001
                asset["tool"] = f"not drawn: {type(e).__name__}: {e}"[:300]
            if (asset["tool"] or "").startswith("drawn") and asset["lab_tool_boxes"]:
                for i in range(asset["lab_tool_boxes"]):
                    UsdGeom.Imageable(stage.GetPrimAtPath(f"{links[tool_parent(arm['kinematics'])]}/lab_tool_{i}")).MakeInvisible()
            if not on:
                prim.SetActive(False)
                asset["physics"] = "off"
            else:
                asset["physics"], drive_paths = arm_physics(stage, prim, path, arm, A, links, names, xc, tag)
                if drive_paths is None:
                    prim.SetActive(False)
        except Exception:  # noqa: BLE001
            asset["error"] = traceback.format_exc()[-1500:]
            if stage.GetPrimAtPath(path).IsValid():
                stage.GetPrimAtPath(path).SetActive(False)
        pts = np.array([M[:3, 3] for t in np.arange(0.0, A["t"][-1] + 0.1, 0.1) for M in arm_at(A, t).values()]
                       + [np.asarray(m, float)[:3, 3] for m in [i["pose_m"] for i in entry.get("items") or []]
                          + [h["pose"] for h in holds_of(entry, arm)]])
        return {"name": arm.get("name"), "tag": tag, "holds": holds_of(entry, arm),
                "A": A, "jaws": jaws, "pads": pads, "slides": slides, "links": links, "prim": path if links else None, "asset": asset, "drive_paths": drive_paths,
                "lo": pts.min(0) - 0.06, "hi": pts.max(0) + 0.06}

    def grip_of(grips, to):
        """The arm an item is fixed to: `to.of`, or the only one."""
        return next((g for g in grips if g["name"] == to.get("of")), grips[0] if len(grips) == 1 else None)

    def kept_apart(entry, bodies, links, grips):
        att, out = entry.get("attach") or [], {}
        group = item_groups(att)

        def off(i, *paths):
            for path in paths:
                if path and f"item:{i}" in bodies and path != bodies[f"item:{i}"] and path not in out.setdefault(i, []):
                    out[i].append(path)

        def rides(i, j, t):
            to, seen_ = fixed_to(att, i, t), set()
            while to and to.get("item") and to["item"] not in seen_:
                if to["item"] == j:
                    return True
                seen_.add(to["item"])
                to = fixed_to(att, to["item"], t)
            return False
        for i, g in group.items():
            for j in g:
                off(i, bodies.get(f"item:{j}"))
        for g in grips:  # the pads touch what an arm takes; the faces of the fingers behind them do not
            for h in g["holds"]:
                off(h["item"], *(g["links"].get(f) for f in g["pads"]))
        for x in att:
            if x["to"].get("arm"):
                arm = sorted(((grip_of(grips, x["to"]) or {}).get("links") or {}).values())
                for i in {x["item"], *(i for i in group.get(x["item"], ()) if rides(i, x["item"], x["t0"]))}:
                    off(i, *arm)
            elif x["to"].get("urdf") and held_until(att, x["item"], math.inf):  # what is let go of stands on that module
                off(x["item"], *urdf_bodies(links.get((x["to"]["urdf"], key(x["to"]["link"]))), bodies))
        return out

    def open_covers(stage, entry, moving, joints, links, eye):
        """A device with its covers on shows nothing of what moves in it: the covers between that and the camera are not drawn."""
        at = [{}]  # where the joints are, after each move
        for v in sorted(entry.get("moves") or [], key=lambda v: v["start_s"]):
            at.append({**at[-1], (v["urdf"], v["joint"]): v["to"]})
        at += [{(w["urdf"], w["joint"]): 0.0} for w in entry.get("waves") or []]
        at = at if len(at) > 1 else [{(m["urdf"], m["name"]): m[k]} for m in moving if not m.get("played") for k in ("lower", "upper")]
        boxes, places = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]), UsdGeom.XformCache()
        up, still, movers, out, driven = {}, [], [], {}, {k for x in at for k in x}

        def turned(prim):
            return np.array(places.GetLocalToWorldTransform(prim))

        def box(prim):
            r = boxes.ComputeWorldBound(prim).ComputeAlignedRange()
            return np.array(r.GetMin()), np.array(r.GetMax())
        for (u, n), v in joints.items():
            child, mim = links.get((u, key(v["child"]))), v.get("mimic") or {}
            along = np.asarray(v["axis"], float) @ turned(stage.GetPrimAtPath(child))[:3, :3] if child and v["type"] == "prismatic" else np.zeros(3)
            up[(u, key(v["child"]))] = (u, key(v["parent"])), (u, mim.get("joint") or n), along * (mim.get("multiplier") or 1.0)
        for u in sorted({u for u, _ in joints}):
            top = stage.GetPrimAtPath(f"/World/{u}")
            for q in Usd.PrimRange(top):
                if not q.IsA(UsdGeom.Mesh) or q.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                body_, by = q, []
                while body_ != top and not body_.HasAPI(UsdPhysics.RigidBodyAPI):
                    body_ = body_.GetParent()
                link = (u, key(body_.GetName()))
                while link in up:
                    link, lead, along = up[link]
                    by += [(lead, along)] if lead in driven else []
                if by:
                    movers += [tuple(x + d for x in box(q)) for d in {tuple(np.round(sum(x.get(k, 0.0) * a_ for k, a_ in by), 2)) for x in at}]
                else:
                    still.append((q, np.subtract(*box(top)[::-1]), f"{u}/{body_.GetName()}"))
        for q, size, name in still:
            m = UsdGeom.Mesh(q)
            n, F = np.asarray(m.GetFaceVertexCountsAttr().Get()), np.asarray(m.GetFaceVertexIndicesAttr().Get())
            if len(n) and (n == 3).all():
                M, F = turned(q), F.reshape(-1, 3)
                off_ = covers(np.asarray(m.GetPointsAttr().Get(), float) @ M[:3, :3] + M[3, :3], F, movers, eye, size)
                if off_.any():
                    per = {"uniform": ~off_, "faceVarying": np.repeat(~off_, 3)}
                    rows = [(v.GetIndicesAttr() if v.IsIndexed() else v.GetAttr(), per[v.GetInterpolation()])
                            for v in UsdGeom.PrimvarsAPI(q).GetPrimvars() if v.GetInterpolation() in per]
                    for a_, kept_ in [*rows, (m.GetFaceVertexIndicesAttr(), per["faceVarying"]), (m.GetFaceVertexCountsAttr(), ~off_)]:
                        a_.Set(type(a_.Get()).FromNumpy(np.asarray(a_.Get())[kept_]))
                    out[name] = int(off_.sum())
        return out

    def lines_on(stage, entry, links):
        """The drawn points of the lines whose ends move apart, to bend them with what holds them. Only the picture: the physics keeps its bodies."""
        places, meshes, out = UsdGeom.XformCache(), {}, []
        for line in entry.get("lines") or []:
            W = np.asarray(line["pose_m"], float)
            holds = [(s, links.get((u, key(n)))) for s, u, n in line["holds"]]
            holds = [(s, p, np.linalg.inv(npm(places.GetLocalToWorldTransform(stage.GetPrimAtPath(p)))) if p else None) for s, p in holds]
            for u in line["urdfs"]:
                top = stage.GetPrimAtPath(f"/World/{u}")
                if u not in meshes:
                    meshes[u] = []
                    for q in Usd.PrimRange(top):
                        if not q.IsA(UsdGeom.Mesh) or q.HasAPI(UsdPhysics.CollisionAPI):
                            continue
                        m, body_ = UsdGeom.Mesh(q), q
                        n = np.asarray(m.GetFaceVertexCountsAttr().Get())
                        if not len(n) or (n != 3).any():
                            continue
                        while body_ != top and not body_.HasAPI(UsdPhysics.RigidBodyAPI):
                            body_ = body_.GetParent()
                        M, P, F = npm(places.GetLocalToWorldTransform(q)), np.asarray(m.GetPointsAttr().Get(), float), np.asarray(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                        meshes[u].append({"mesh": str(q.GetPath()), "link": str(body_.GetPath()), "points": P, "world": P @ M[:3, :3].T + M[:3, 3], "taken": np.zeros(len(P), bool),
                                          "faces": F,
                                          "rel": np.linalg.inv(npm(places.GetLocalToWorldTransform(body_))) @ M})
                for m in meshes[u]:
                    V = (m["world"] - W[:3, 3]) @ W[:3, :3]
                    out += [{**m, "rows": rows, "at": at, "holds": holds, "line": (way[0], way[1] @ W[:3, :3].T + W[:3, 3])}
                            for rows, at, way in line_points(V, m["faces"], line, m["taken"])]
        return out

    def urdf_bodies(path, bodies):
        root = "/".join(str(path).split("/")[:3]) + "/" if path else None
        return sorted(p for n_, p in bodies.items() if root and p.startswith(root) and not n_.startswith(("item:", "pad:", "jaw:")))

    def fixed_roots(stage, names):
        out = {"moved": 0, "kept": []}

        def side(j, k):
            t = (UsdPhysics.Joint(j).GetBody0Rel() if k == 0 else UsdPhysics.Joint(j).GetBody1Rel()).GetTargets()
            q = stage.GetPrimAtPath(t[0]) if t else None
            return q.GetPath() if q and q.IsValid() and q.HasAPI(UsdPhysics.RigidBodyAPI) else None

        for name in names:
            top = stage.GetPrimAtPath(f"/World/{name}")
            for root in [p for p in Usd.PrimRange(top) if p.HasAPI(UsdPhysics.ArticulationRootAPI) and p.HasAPI(UsdPhysics.RigidBodyAPI)]:
                tie = [j for j in Usd.PrimRange(top) if j.IsA(UsdPhysics.FixedJoint) and sorted(map(str, (side(j, 0), side(j, 1)))) ==
                       sorted(("None", str(root.GetPath())))]
                if len(tie) != 1:
                    out["kept"].append(f"{name}: {len(tie)} fixed joints to the world")
                    continue
                if root.HasAPI(PhysxSchema.PhysxArticulationAPI):
                    PhysxSchema.PhysxArticulationAPI.Apply(tie[0])
                    for a in root.GetAuthoredAttributes():
                        if a.GetName().startswith("physxArticulation:"):
                            tie[0].CreateAttribute(a.GetName(), a.GetTypeName()).Set(a.Get())
                    root.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
                root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                UsdPhysics.ArticulationRootAPI.Apply(tie[0])
                out["moved"] += 1
        return out

    def realism(stage, arm=None, loose=()):
        n = {"bodies": 0, "colliders": 0, "articulations": 0, "opened_instances": 0, "fine_hulls": 0}
        for _ in range(4):
            inst = [q for q in Usd.PrimRange(stage.GetPrimAtPath("/World")) if q.IsInstance()]
            for q in inst:
                q.SetInstanceable(False)
            n["opened_instances"] += len(inst)
            if not inst:
                break
        for p in Usd.PrimRange(stage.GetPrimAtPath("/World")):
            path = p.GetPath().pathString
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                n["bodies"] += 1
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
                if not UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get():
                    prb = PhysxSchema.PhysxRigidBodyAPI.Apply(p)
                    prb.CreateEnableSpeculativeCCDAttr(True)
                    if path.startswith(loose):
                        prb.CreateMaxDepenetrationVelocityAttr(GRASP["max_depenetration_m_s"])
                    elif not prb.GetMaxDepenetrationVelocityAttr().HasAuthoredValue():
                        prb.CreateMaxDepenetrationVelocityAttr(REAL["max_depenetration_m_s"])
            if p.HasAPI(UsdPhysics.CollisionAPI) and path != "/World/Floor" and not path.startswith(("/World/Items", "/World/Grip")):
                n["colliders"] += 1
                pc = PhysxSchema.PhysxCollisionAPI.Apply(p)
                pc.CreateContactOffsetAttr(REAL["contact_offset_m"])
                pc.CreateRestOffsetAttr(REAL["rest_offset_m"])
                if p.IsA(UsdGeom.Mesh) and UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() == UsdPhysics.Tokens.convexHull:
                    fine_hull(p, UsdGeom, Gf)
                    n["fine_hulls"] += 1
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                n["articulations"] += 1
                if not (arm and path.startswith(arm)):
                    PhysxSchema.PhysxArticulationAPI.Apply(p).CreateEnabledSelfCollisionsAttr(True)
        return n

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
            if b.get("collides"):
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
                pc = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
                pc.CreateContactOffsetAttr(REAL["contact_offset_m"])
                pc.CreateRestOffsetAttr(REAL["rest_offset_m"])
        for s_ in entry.get("solids") or []:
            mesh = UsdGeom.Mesh.Define(stage, solid_path(s_))
            mesh.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in s_["vertices"]])
            mesh.CreateFaceVertexCountsAttr([3] * len(s_["faces"]))
            mesh.CreateFaceVertexIndicesAttr([int(i) for tri in s_["faces"] for i in tri])
            mesh.CreateDisplayColorAttr([Gf.Vec3f(0.72, 0.68, 0.60)])
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.none)
        bodies = {}
        for p in Usd.PrimRange(world):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                bodies.setdefault(p.GetName() if p.GetName() not in bodies else str(p.GetPath())[7:].replace("/", "."), str(p.GetPath()))
        placed, missing = [], []
        for a in entry.get("assets") or []:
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
        arms = arms_of(entry)
        tools = add_items(stage, entry, bodies, {**GRASP, **((arms[0] if arms else {}).get("grasp") or {})}) if entry.get("items") or arms else None
        grips = [add_arm(stage, entry, a, bodies, *tools) for a in arms]
        print(f"MOT world box lo {lo.round(4).tolist()} hi {hi.round(4).tolist()} (floor top at z {lo[2] - 0.0005:.4f})", flush=True)
        floor = UsdGeom.Cube.Define(stage, "/World/Floor")
        floor.CreateSizeAttr(1.0)
        floor.CreateDisplayColorAttr([Gf.Vec3f(0.80, 0.80, 0.78)])
        fm = np.diag([max(4.0, 3 * float(max(hi - lo))), max(4.0, 3 * float(max(hi - lo))), REAL["floor_m"], 1.0])
        fm[:3, 3] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] - 0.0005 - REAL["floor_m"] / 2]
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
        for grip in grips:
            lo, hi = np.minimum(lo, grip["lo"]), np.maximum(hi, grip["hi"])
        eye, tgt = framing(lo, hi, args.width / args.height)
        fixed, up = JOB.get("view") or {}, np.array([0.0, 0.0, 1.0])
        if fixed.get("eye") and fixed.get("target"):
            eye, tgt = np.asarray(fixed["eye"], float), np.asarray(fixed["target"], float)
            up = np.asarray(fixed.get("up") or up, float)
            cam.CreateFocalLengthAttr(float(fixed.get("focal_mm") or 30.0))
            ap = fixed.get("aperture_mm") or [36.0]
            cam.CreateHorizontalApertureAttr(float(ap[0]))
            if len(ap) > 1:
                cam.CreateVerticalApertureAttr(float(ap[1]))
        UsdGeom.Xformable(cam).AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(*up)).GetInverse())
        moving, maps = [], {"links": {}, "joints": {}, "followers": [], "not_found": [], "passive": []}
        sent = {(v["urdf"], v["joint"]) for v in [*(entry.get("moves") or []), *(entry.get("waves") or [])]}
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
            mine = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if item.get("fixed_base"):
                still_ = {key(n) for n in still_links(lims)}
                maps.setdefault("still", []).extend(f"{item['name']}/{p.GetName()}" for p in mine if len(mine) == 1 or key(p.GetName()) in still_)
            fast = 2 * max((v["velocity"] or 0.0 for v in lims.values() if v["type"] in ("revolute", "continuous")), default=0.0)
            if fast > PHYSX_SPIN:
                for p in mine:
                    PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateMaxAngularVelocityAttr(math.degrees(fast))
            one = [x for x in (maps["links"].get((item["name"], key(n))) for n in item.get("one_body") or []) if x]
            for i_, pa_ in enumerate(one[:-1]):  # links of one maker's model, fixed to each other: they cannot run into each other
                rel_ = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(pa_)).CreateFilteredPairsRel()
                for pb_ in one[i_ + 1:]:
                    rel_.AddTarget(Sdf.Path(pb_))
            if one:
                maps.setdefault("one_body", {})[item["name"]] = len(one)
            for a_, b_ in apart_links(lims):
                pa_, pb_ = (maps["links"].get((item["name"], key(c_))) for c_ in (a_, b_))
                if pa_ and pb_ and pa_ != pb_:
                    UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(pa_)).CreateFilteredPairsRel().AddTarget(Sdf.Path(pb_))
                    maps.setdefault("mimic_apart", []).append(f"{item['name']}/{a_} | {b_}")
            for hold in item.get("drive_hold_targets") or []:
                prim, lim = joints.get(key(hold["name"])), lims.get(hold["name"]) or {}
                if prim is None:
                    maps["not_found"].append(f"{item['name']}/{hold['name']}")
                    continue
                axis = "linear" if hold["type"] == "prismatic" else "angular"
                home, mim = float(hold["target"]), lim.get("mimic") or hold.get("mimic")
                if mim:
                    lead, by = joints.get(key(mim["joint"])), "importer"
                    endless = lead is not None and (lim.get("type") or hold["type"]) == "continuous"  # PhysX couples joints with limits only
                    if not endless and not any(str(a).startswith("PhysxMimicJointAPI") for a in prim.GetAppliedSchemas()) and lead is not None:
                        tok = [f"rot{str(x.GetAttribute('physics:axis').Get() or 'X')}" for x in (prim, lead)]
                        api, by = PhysxSchema.PhysxMimicJointAPI.Apply(prim, tok[0]), "job"
                        api.CreateReferenceJointRel().SetTargets([lead.GetPath()])
                        api.CreateReferenceJointAxisAttr(tok[1])
                        api.CreateGearingAttr(-float(mim["multiplier"]))
                        api.CreateOffsetAttr(-float(mim["offset"]) if axis == "linear" else -math.degrees(float(mim["offset"])))
                    for a in ("linear", "angular"):
                        if prim.HasAPI(UsdPhysics.DriveAPI, a):
                            UsdPhysics.DriveAPI(prim, a).CreateStiffnessAttr(0.0)
                            UsdPhysics.DriveAPI(prim, a).CreateDampingAttr(0.0)
                    if endless:
                        by, own = "drive", UsdPhysics.DriveAPI.Apply(prim, axis)
                        own.CreateTypeAttr("force")
                        own.CreateDampingAttr(float(GAINS["angular_damping"]))
                        own.CreateMaxForceAttr(float(hold.get("effort") or 0) or float(GAINS["max_force"]))
                    maps["followers"].append({"urdf": item["name"], "joint": hold["name"], "leader": mim["joint"], "multiplier": float(mim["multiplier"]),
                                              "by": by if lead is not None else "no leader found", **({"drive": str(prim.GetPath())} if endless else {})})
                    continue
                real = isinstance(hold.get("effort"), (int, float)) and hold["effort"] > 0
                typ = lim.get("type") or hold["type"]
                free = (hold.get("passive") is True or (isinstance(hold.get("effort"), (int, float)) and not isinstance(hold.get("effort"), bool)
                                                        and hold["effort"] == 0)) and typ != "continuous" and (item["name"], hold["name"]) not in sent
                spring = spring_drive(hold.get("spring"), axis) if free else None
                drive = UsdPhysics.DriveAPI.Apply(prim, axis)
                drive.CreateTypeAttr("force")
                drive.CreateStiffnessAttr(float((spring or PASSIVE)[f"{axis}_stiffness"]) if free else 0.0 if typ == "continuous" else float(GAINS[f"{axis}_stiffness"]))
                drive.CreateDampingAttr(float((spring or PASSIVE)[f"{axis}_damping"] if free else GAINS[f"{axis}_damping"]))
                drive.CreateMaxForceAttr(float(PASSIVE[f"{axis}_max_force"] if free else hold["effort"] if real else GAINS["max_force"]))
                if free:
                    maps["passive"].append(f"{item['name']}/{hold['name']}")
                drive.CreateTargetPositionAttr(home if axis == "linear" else math.degrees(home))
                if home:
                    PhysxSchema.JointStateAPI.Apply(prim, axis).CreatePositionAttr(home if axis == "linear" else math.degrees(home))
                if typ == "continuous" or (lim.get("lower") is not None and lim["upper"] - lim["lower"] > 1e-6):
                    moving.append({"name": hold["name"], "urdf": item["name"], "path": str(prim.GetPath()), "axis": axis, "type": typ, "home": home,
                                   "lower": lim.get("lower"), "upper": lim.get("upper"), "limit": "model" if real else "test",
                                   **({"played": True} if hold["name"] in (entry.get("played") or []) else {})})
        if maps["passive"]:
            print(f"MOT passive {entry.get('name')}: {len(maps['passive'])} joints without an actuator are not held, they yield and return "
                  f"({', '.join(maps['passive'][:4])}{' ..' if len(maps['passive']) > 4 else ''}); drive {PASSIVE}", flush=True)
        maps["apart"] = []
        for x in entry.get("apart") or []:
            link, item = maps["links"].get((x["urdf"], key(x["link"]))), bodies.get(f"item:{x['item']}")
            if link and item:
                maps["apart"].append({"urdf": x["urdf"], "link": x["link"], "item": x["item"], "path": link})
        maps["carried"] = kept_apart(entry, bodies, maps["links"], grips)
        for x in maps["apart"]:  # kept apart for the whole run: what carries the item, set and taken off as it goes, never takes these off
            off_ = maps["carried"].setdefault(x["item"], [])
            off_ += [] if x["path"] in off_ else [x["path"]]
        maps["apart"] = [{k: v for k, v in x.items() if k != "path"} for x in maps["apart"]]
        maps["tool_ghosts"] = []
        for x in entry.get("tool_ghosts") or []:  # parts of the arm's tool drawn on their module: the tool carries them (tool_part)
            link = maps["links"].get((x["urdf"], key(x["link"])))
            for q_ in Usd.PrimRange(opened(stage.GetPrimAtPath(link))) if link else ():
                if q_.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(q_).CreateCollisionEnabledAttr(False)
                if q_.IsA(UsdGeom.Imageable):
                    UsdGeom.Imageable(q_).MakeInvisible()
            if link:
                maps["tool_ghosts"].append(f"{x['urdf']}/{x['link']}")
        for i, off_ in maps["carried"].items():
            rel = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(bodies[f"item:{i}"])).CreateFilteredPairsRel()
            for c_ in off_:
                rel.AddTarget(Sdf.Path(c_))
        maps["locked"] = sorted({x["item"] for x in entry.get("attach") or []
                                 if f"item:{x['item']}" in bodies and locked_on(fixed_to(entry["attach"], x["item"], 0.0))}) if grips else []
        for i in maps["locked"]:
            rel = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(bodies[f"item:{i}"])).CreateFilteredPairsRel()
            for c_ in [b for g in grips for b in hand_bodies(g)]:
                rel.AddTarget(Sdf.Path(c_))
        maps["loose"] = {u["name"] for u in entry.get("urdfs") or [] if is_loose(u)}
        maps["fixed_roots"] = fixed_roots(stage, [u["name"] for u in entry.get("urdfs") or [] if u.get("fixed_base")])
        print(f"MOT fixed roots: {maps['fixed_roots']['moved']} moved to the joint to the world, kept {maps['fixed_roots']['kept']}", flush=True)
        maps["real"] = realism(stage, tuple(g["prim"] for g in grips if g["prim"]), tuple(f"/World/{u}/" for u in maps["loose"]))
        maps["real"]["fixed_roots"] = maps["fixed_roots"]
        shown = {} if fixed.get("eye") else open_covers(stage, entry, moving, maps["joints"], maps["links"], eye)
        print(f"MOT covers not drawn, for what moves behind them: {shown}", flush=True)
        maps["lines"] = lines_on(stage, entry, maps["links"])
        v = peak_speed(entry, moving, 0.25, [g["A"] for g in grips])
        hz = realistic_hz(rate(entry, grips), v, args.fps)
        maps["tunnel"] = {"vmax_m_s": round(v, 4), "hz": hz, "step_mm": round(v / hz * 1000, 3), "contact_offset_mm": REAL["contact_offset_m"] * 1000,
                          "ok": v / hz <= REAL["contact_offset_m"]}
        gpu = args.device == "cuda" or (args.device == "auto" and maps["real"]["bodies"] >= REAL["gpu_min_bodies"])
        maps["hz"], maps["gpu"] = hz, gpu
        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(G)
        pxs = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        pxs.CreateEnableGPUDynamicsAttr(gpu)
        pxs.CreateBroadphaseTypeAttr("GPU" if gpu else "MBP")
        for k_, v_ in GPU_BUFFERS.items() if gpu else ():
            scene.GetPrim().CreateAttribute(f"physxScene:{k_}", Sdf.ValueTypeNames.UInt).Set(v_)
        pxs.CreateTimeStepsPerSecondAttr(hz)
        pxs.CreateSolverTypeAttr(grips[0]["A"]["grasp"]["solver"] if grips else "TGS")
        pxs.CreateEnableCCDAttr(True)
        stage.GetRootLayer().Save()
        return stage_path, bodies, moving, {"bbox_min": lo.round(4).tolist(), "bbox_max": hi.round(4).tolist(),
                                             "eye": eye.round(4).tolist(), "target": tgt.round(4).tolist(),
                                             **({"covers_not_drawn": shown} if shown else {}),
                                             **({"assets": placed} if placed else {}), **({"assets_missing": missing} if missing else {})}, grips, maps

    def rate(entry, grips):
        return base_rate(entry, max([g["A"]["grasp"]["hz"] for g in grips], default=None), args.fps)

    def mat(v):
        x, y, z, w = np.asarray(v["rotation"], float) / np.linalg.norm(v["rotation"])
        m = np.eye(4)
        m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        m[:3, 3] = np.asarray(v["position"], float)
        return m

    def broken_pose(v):
        q, p = np.asarray(v["rotation"], float), np.asarray(v["position"], float)
        if not (np.isfinite(q).all() and np.isfinite(p).all()):
            return "not a number"
        if not 0.5 < float(np.linalg.norm(q)) < 2.0:
            return f"rotation of length {float(np.linalg.norm(q)):.3g}"
        if float(np.abs(p).max()) > 1e4:
            return f"{float(np.abs(p).max()):.3g} m off"
        return None

    def run_entry(entry):
        name = entry["name"]
        res = {"name": name, "status": "starting"}
        if arms_of(entry):
            REPORT["entries"][name] = res
        stage_path, bodies, moving, view, grips, maps = compose(entry)
        many = len(grips) > 1
        hz = maps["hz"]
        ctx = omni.usd.get_context()
        ctx.open_stage(str(stage_path))
        for _ in range(20):
            app.update()
        stage = ctx.get_stage()
        settings = carb.settings.get_settings()
        settings.set("/physics/updateToUsd", True)
        settings.set("/physics/collisionApproximateCylinders", True)  # a true cylinder in a pocket gets contacts as deep as the rim is high
        settings.set("/rtx/post/aa/op", 3)
        from isaacsim.core.experimental.utils import app as app_utils
        from isaacsim.core.simulation_manager import SimulationManager
        from omni.kit.loop import _loop as omni_loop

        loop = omni_loop.acquire_loop_interface()
        loop.set_manual_step_size(1.0 / hz)
        loop.set_manual_mode(True)
        SimulationManager.set_device("cuda" if maps["gpu"] else "cpu")
        if maps["gpu"]:
            settings.set("/physics/suppressReadback", False)
        tl = omni.timeline.get_timeline_interface()
        tl.set_auto_update(True)
        app_utils.play()
        SimulationManager.initialize_physics()
        for _ in range(5):
            app.update()
        px = omni.physx.get_physx_interface()
        sim_if = omni.physx.get_physx_simulation_interface()
        print(f"MOT time {name}: physics ready at {time.monotonic() - T0:.1f} s ({'gpu' if maps['gpu'] else 'cpu'}, "
              f"readback suppressed {settings.get('/physics/suppressReadback')})", flush=True)
        plan, t_end = schedule(moving)
        by = {(m["urdf"], m["name"]): m for m in moving}
        moves = [(REST + v["start_s"], v["seconds"], by[(v["urdf"], v["joint"])], v["from"], v["to"])
                 for v in entry.get("moves") or [] if (v["urdf"], v["joint"]) in by and v["seconds"] > 0]
        waves = [(REST + w["start_s"], w, by[(w["urdf"], w["joint"])]) for w in entry.get("waves") or []
                 if (w["urdf"], w["joint"]) in by and w["seconds"] > 0]
        attach, sets, items = until_gripped(entry.get("attach") or [], entry.get("holds") or []), sorted(entry.get("sets") or [], key=lambda x: x["t"]), [i["id"] for i in entry.get("items") or []]
        played = bool(moves or waves or attach or sets or entry.get("expect"))
        if played:
            plan, t_end = [], REST + plan_end(entry) + END_REST
        attr = {m["path"]: stage.GetPrimAtPath(m["path"]).GetAttribute(f"drive:{m['axis']}:physics:targetPosition") for m in moving}
        rate_attr = {m["path"]: UsdPhysics.DriveAPI(stage.GetPrimAtPath(m["path"]), m["axis"]).CreateTargetVelocityAttr() for _, _, m in waves}
        spin = {m["path"]: UsdPhysics.DriveAPI(stage.GetPrimAtPath(m["path"]), m["axis"]).CreateTargetVelocityAttr()
                for m in moving}
        led, told = {}, {}
        for f in maps["followers"]:
            if f.get("drive") and (f["urdf"], f["leader"]) in by:
                led.setdefault(by[(f["urdf"], f["leader"])]["path"], []).append(
                    (UsdPhysics.DriveAPI(stage.GetPrimAtPath(f["drive"]), "angular").CreateTargetVelocityAttr(), f["multiplier"]))
        base = {m["path"]: m["home"] for m in moving}
        swung = {m["path"] for _, _, m in waves}
        rec = {"t": [], "poses": {n: [] for n in bodies}, "rel": {}}
        watch = {}
        for u, j in {(m["urdf"], m["name"]) for _, _, m, _, _ in moves} | {(m["urdf"], m["name"]) for _, _, m in waves} \
                | {(f["urdf"], f[k]) for f in maps["followers"] for k in ("joint", "leader")} | {(x["urdf"], x["joint"]) for x in entry.get("joint_expect") or []}:
            lim = maps["joints"].get((u, j)) or {}
            pc = [maps["links"].get((u, key(lim.get(k)))) for k in ("parent", "child")]
            if all(pc):
                watch[(u, j)], rec["rel"][f"{u}/{j}"] = pc, []
        nth = {id(w): n for n, w in enumerate(entry.get("waves") or [])}
        probes = [{"n": nth[id(w)], "x": [], "pc": watch.get((m["urdf"], m["name"])), "every": max(1, int(hz // (WAVE_PROBE * w["frequency_hz"]))),
                   "axis": (maps["joints"].get((m["urdf"], m["name"])) or {}).get("axis"), "turning": m["type"] != "prismatic"} for _, w, m in waves]
        ipath = {i: bodies[f"item:{i}"] for i in items if f"item:{i}" in bodies}
        iops = {i: tuple(UsdGeom.Xformable(stage.GetPrimAtPath(pth)).GetOrderedXformOps()[:2]) for i, pth in ipath.items()}
        goes, rel, fixed_log, missed = dict.fromkeys(ipath), {}, [], set()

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

        held_dep = float({**GRASP, **((arms_of(entry) or [{}])[0].get("grasp") or {})}["max_depenetration_m_s"])
        windows, eased = hold_windows(entry), {}
        dep = {i: stage.GetPrimAtPath(p).GetAttribute("physxRigidBody:maxDepenetrationVelocity") for i, p in ipath.items()}
        dep = {i: a for i, a in dep.items() if a and a.IsValid()}
        maps["depenetration"] = {"held_m_s": held_dep, "loose_m_s": REAL["max_depenetration_m_s"], "margin_s": HOLD_MARGIN_S,
                                 "items": len(dep), "windows": sum(len(v) for v in windows.values()), "changes": 0}

        def ease(tp):
            for i, a in dep.items():
                now_held = in_hand(windows, i, tp)
                if eased.get(i) != now_held:
                    a.Set(held_dep if now_held else float(REAL["max_depenetration_m_s"]))
                    eased[i] = now_held
                    maps["depenetration"]["changes"] += 1

        filt = {i: list(v) for i, v in (maps.get("carried") or {}).items()}
        left, kinds = {}, {x["id"]: x for x in entry.get("items") or []}
        hand, passed = [b for g in grips for b in hand_bodies(g)], set(maps.get("locked") or [])

        def hand_off(tp):
            for i in ipath if hand else ():
                want = locked_on(goes[i])
                if want != (i in passed):
                    rel_ = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(ipath[i])).CreateFilteredPairsRel()
                    for c_ in hand:
                        if c_ not in (filt.get(i) or []):
                            (rel_.AddTarget if want else rel_.RemoveTarget)(Sdf.Path(c_))
                    (passed.add if want else passed.discard)(i)
                    pair_names.forget()
                    cont["carrier_changes"] = cont.get("carrier_changes", 0) + 1
                    cont.setdefault("locked", {}).setdefault(i, []).append([round(tp, 3), want])

        def carried(now):
            for i in ipath:
                to, seen_ = goes[i], set()
                while to and to.get("item") and to["item"] not in seen_:
                    seen_.add(to["item"])
                    to = goes.get(to["item"])
                mod = urdf_bodies(maps["links"].get((to["urdf"], key(to["link"]))), bodies) if to and to.get("urdf") else []
                have, kept = filt.setdefault(i, []), maps["carried"].get(i) or []
                pos = None if not goes[i] else now[i][:3, 3] if i in now else mat(px.get_rigidbody_transformation(ipath[i]))[:3, 3]
                new, left[i] = filter_now(have, kept, mod, bool(goes[i]), left.get(i) or {}, pos, extent(kinds.get(i)))
                if new != have:
                    rel = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(ipath[i])).CreateFilteredPairsRel()
                    for c_ in have:
                        if c_ not in new:
                            rel.RemoveTarget(Sdf.Path(c_))
                    for c_ in new:
                        if c_ not in have:
                            rel.AddTarget(Sdf.Path(c_))
                    filt[i] = new
                    pair_names.forget()
                    cont["carrier_changes"] = cont.get("carrier_changes", 0) + 1

        def carry_items(tp):
            now = {}

            def where(to):
                if to.get("arm"):
                    ln, gr = to["arm"], grip_of(grips, to)
                    if gr and gr["go"] and ln in gr["links"]:
                        return mat(px.get_rigidbody_transformation(gr["links"][ln]))
                    return arm_at(gr["A"], tp, gr["g"], base_now(gr))[ln] if gr and ln in arm_at(gr["A"], 0.0) else None
                if to.get("item"):
                    return now.get(to["item"]) if to["item"] in now else mat(px.get_rigidbody_transformation(ipath[to["item"]])) if to["item"] in ipath else None
                pth = maps["links"].get((to["urdf"], key(to["link"])))
                return mat(px.get_rigidbody_transformation(pth)) if pth else None

            order, changed = sorted(ipath, key=lambda i: bool((fixed_to(attach, i, tp) or {}).get("item"))), False
            for i in order:
                to, row_ = fixed_to(attach, i, tp), fixed_row(attach, i, tp)
                if to and (i, row_["t0"]) in missed:
                    to = None
                if to != goes[i]:
                    T = where(to) if to else None
                    if to and T is None:
                        fixed_log.append({"item": i, "to": to, "t0": round(tp, 3), "result": "no such body"})
                        to = None
                    if to:
                        was = mat(px.get_rigidbody_transformation(ipath[i]))
                        far = attach_gap(to, row_, was, T, touch_reach(kinds.get(i), kinds.get(to.get("item"))) if to.get("item") else None)
                        if far:
                            missed.add((i, row_["t0"]))
                            fixed_log.append({"item": i, "to": to, "t0": round(tp, 3), "t1": None, "result": "missed", "at": row_.get("at"), "pose": was.round(6).tolist(),
                                              "off_mm": far[0], "from": far[1], "why": f"not taken: {far[0]} mm from {far[1]}, left where it was"})
                            print(f"MOT missed: {i} at {tp:.3f} s, {far[0]} mm from {far[1]}: left where it is", flush=True)
                            to = None
                    if to:
                        held, drawn, raised = was, 0.0, 0.0
                        if to.get("arm") and grip_of(grips, to) and row_.get("at") is not None:
                            gr = grip_of(grips, to)
                            held, drawn = cup_pull(was, np.asarray(row_["at"], float), arm_at(gr["A"], tp, gr["g"], base_now(gr))["tcp"][:3, 2])
                        elif to.get("item") and row_.get("at") is not None:
                            under = under_plan(row_)
                            if under is not None:
                                held, raised = stack_rest(was, T, np.asarray(row_["at"], float), under)
                        rel[i] = np.linalg.inv(T) @ held
                        fixed_log.append({"item": i, "to": to, "t0": round(tp, 3), "t1": None, "result": "attached", "at": row_.get("at"), "pose": was.round(6).tolist(),
                                          **({"drawn_mm": round(drawn * 1000, 2)} if drawn else {}), **({"raised_mm": round(raised * 1000, 2)} if raised else {})})
                    elif goes[i]:
                        for x in fixed_log:
                            if x["item"] == i and x.get("result") == "attached" and x.get("t1") is None:
                                x["t1"] = round(tp, 3)
                        place(i, mat(px.get_rigidbody_transformation(ipath[i])), still=True)
                    loose(i, not to)
                    goes[i], changed = to, True
                if to:
                    T = where(to)
                    if T is not None:
                        now[i] = T @ rel[i]
                        place(i, now[i])
            if changed or any(left.values()):
                carried(now)
            if changed:
                hand_off(tp)
            while sets and sets[0]["t"] <= tp:
                x = sets.pop(0)
                if x["item"] in ipath and not goes.get(x["item"]):
                    M = np.asarray(x["pose"], float).copy()
                    M[2, 3] += 0.0002
                    place(x["item"], M, still=True)

        def base_now(gr):
            A = gr["A"]
            return mounted_base(A, mat(px.get_rigidbody_transformation(A["mount_path"]))) if A.get("mount_path") else None

        for gr in grips:  # each arm drawn along its own frames, its gripper closing on its own holds
            A = gr["A"]
            gr["ops"] = {f: tuple(UsdGeom.Xformable(stage.GetPrimAtPath(p)).GetOrderedXformOps()[:2]) for f, p in gr["jaws"].items()}
            gr.update(g=drive_at(A, 0.0), g0=drive_at(A, 0.0), last={}, dg=A["grasp"]["return_m_s"] / hz * abs(A["closed"] - A["open"]) / A["stroke"],
                      grip=[], pad_mm=[], go={}, vel={}, track={}, base0={},
                      stiff=pad_plan(A["grasp"], gr["holds"], {i["id"]: i.get("mass_kg") for i in entry.get("items") or []}, attach,
                                     lambda h, A=A: beside_grip(A, h)))
        if grips:
            plan, t_end = [], REST + run_end(entry, [g["A"] for g in grips]) + END_REST
            rec.update(grip={g["name"]: g["grip"] for g in grips} if many else grips[0]["grip"],
                       pad_mm={g["name"]: g["pad_mm"] for g in grips} if many else grips[0]["pad_mm"],
                       hand={g["tag"] + h["link"]: [] for g in grips for h in g["holds"]})

        def pad_offset(gr, f):
            J, D = (mat(px.get_rigidbody_transformation(gr[k][f])) for k in ("jaws", "pads"))
            return float((D[:3, 3] - J[:3, 3]) @ J[:3, 0])
        every = max(1, hz // args.fps)
        n = int(round(t_end * hz))
        stepped = 0
        quiet = np.asarray([] if args.no_skip_idle or JOB.get("skip_idle") is False else quiet_spans(entry, [g["A"] for g in grips], t_end, plan=plan), float).reshape(-1, 2)
        skipped, unrested = [], {}

        def idle_to(k):
            t_ = k / hz
            i = int(np.searchsorted(quiet[:, 0], t_, side="right")) - 1
            k2 = int(quiet[i, 1] * hz) // every * every if i >= 0 and t_ < quiet[i, 1] else 0
            if k2 <= k + every:
                return k + 1
            busy_ = restless(rec["poses"], hz / every)
            if busy_:
                if i not in unrested and len(unrested) < 50:
                    unrested[i] = {"from_s": round(t_ - REST, 4), "to_s": round(quiet[i, 1] - REST, 4), "body": busy_[0], "speed_m_s": round(busy_[1], 5)}
                    print(f"MOT no skip {name}: {t_ - REST:.2f} s to {quiet[i, 1] - REST:.2f} s, nothing is told to move but {busy_[0]} "
                          f"moves at {busy_[1]:.4f} m/s", flush=True)
                return k + 1
            skipped.append([round(t_ - REST, 4), round(k2 / hz - REST, 4)])
            print(f"MOT skip {name}: {t_ - REST:.2f} s to {k2 / hz - REST:.2f} s, nothing moves and every body rests", flush=True)
            return k2
        label = {"/World/Floor": "floor", **{pth: f"{u}/{pth.rsplit('/', 1)[-1]}" for (u, _), pth in maps["links"].items()},
                 **{solid_path(s_): f"space:{s_['name']}" for s_ in entry.get("solids") or []}}
        label.update({pth: nm for nm, pth in bodies.items() if nm.startswith(("item:", "pad:", "jaw:"))})
        for gr in grips:
            label.update({pth: "arm:" + gr["tag"] + ln for ln, pth in gr["links"].items()})
        cont = {"pairs": {}, "steps": 0, "error": None, "labels": sorted(set(label.values())), "tunnel": maps.get("tunnel"),
                "kept_apart": {i: [p_.removeprefix("/World/") for p_ in v] for i, v in (maps.get("carried") or {}).items()}}
        cont["still"] = (maps.get("still") or []) + ["arm:" + gr["tag"] + gr["A"]["base"] for gr in grips if gr["A"].get("mount_off") is None]
        if maps.get("locked"):
            cont["locked"] = {i: [[0.0, True]] for i in maps["locked"]}
        ids, where_ = {}, {}
        cuts = sorted({x[k] + REST for x in [*(entry.get("attach") or []), *(entry.get("holds") or [])] for k in ("t0", "t1") if x.get(k) is not None})

        def name_of(actor):
            if actor not in ids:
                from pxr import PhysicsSchemaTools
                pth = str(PhysicsSchemaTools.intToSdfPath(actor))
                ids[actor] = label.get(pth) or next((v for k, v in label.items() if pth.startswith(k + "/")), pth.removeprefix("/World/"))
                where_.setdefault(ids[actor], pth)
            return ids[actor]

        pair_names, every_c = PairNames(name_of, where_, filt, hand, passed), contacts_every(JOB.get("contacts"))

        def read_contacts(t):
            try:
                heads, data = sim_if.get_contact_report()
                cont["steps"] += 1
                leaks = contact_step(cont["pairs"], heads, data, t, hz, cont["steps"] <= REAL["rest_steps"], cuts, pair_names)
                if leaks:
                    cont["carrier_leaks"] = cont.get("carrier_leaks", 0) + leaks
            except Exception as err:  # noqa: BLE001
                cont["error"] = cont["error"] or repr(err)[:300]

        def probe():
            try:
                from pxr import PhysicsSchemaTools
                seen = {}
                for _ in range(2):
                    SimulationManager.step(steps=1, update_fabric=SimulationManager.is_fabric_enabled())
                    heads, data = sim_if.get_contact_report()
                    print(f"MOT probe step: {len(heads)} contact headers, {len(data)} points (at {time.monotonic() - T0:.1f} s)", flush=True)
                    for h in heads:
                        if h.num_contact_data:
                            sep = min(float(data[i].separation) for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data))
                            if sep < -REAL["probe_m"]:
                                key_ = (h.actor0, h.actor1)
                                seen[key_] = min(seen.get(key_, 0.0), sep)
                print(f"MOT probe: {len(seen)} pairs reach more than {REAL['probe_m'] * 1000:g} mm into each other at the start", flush=True)
                for (x0, x1), sep in sorted(seen.items(), key=lambda kv: kv[1])[:12]:
                    print(f"MOT probe pair: {name_of(x0)} | {name_of(x1)} {sep * 1000:.1f} mm", flush=True)
                tl.stop()
                for _ in range(3):
                    app.update()
                out = []
                for (x0, x1), sep in seen.items():
                    a, b = name_of(x0), name_of(x1)
                    us_ = {a.partition("/")[0], b.partition("/")[0]}
                    if {body_kind(a), body_kind(b)} & {"item", "pad", "jaw"} or us_ & maps["loose"]:
                        continue
                    pa, pb = (str(PhysicsSchemaTools.intToSdfPath(x)) for x in (x0, x1))
                    UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(pa)).CreateFilteredPairsRel().AddTarget(Sdf.Path(pb))
                    out.append((a, b, sep))
                app_utils.play()
                SimulationManager.initialize_physics()
                for _ in range(5):
                    app.update()
                print(f"MOT time {name}: started again after the probe at {time.monotonic() - T0:.1f} s, {len(out)} pairs filtered", flush=True)
                return out
            except Exception as err:  # noqa: BLE001
                cont["error"] = cont["error"] or "probe: " + repr(err)[:300]
                if not tl.is_playing():
                    app_utils.play()
                    SimulationManager.initialize_physics()
                    for _ in range(5):
                        app.update()
                return []

        filtered = probe()
        for a, b, sep in filtered:
            lo_, hi_ = sorted((a, b))
            cont["pairs"][(lo_, hi_)] = {"a": lo_, "b": hi_, "first": 0.0, "last": 0.0, "steps": 1, "min_sep": sep, "min_sep_t": 0.0, "max_force_n": 0.0,
                                         "rest": True, "rest_min_sep": sep}
        cont["filtered"] = len(filtered)
        for gr in grips:
            gr["go"] = {n: (stage.GetPrimAtPath(pth).GetAttribute("drive:angular:physics:targetPosition"), k) for n, (pth, k) in (gr.get("drive_paths") or {}).items()}
            gr["vel"] = {n: stage.GetPrimAtPath(pth).GetAttribute("drive:angular:physics:targetVelocity") for n, (pth, k) in (gr.get("drive_paths") or {}).items()}
            ran_ = {"status": gr["asset"].get("physics") or "not used: " + (str(gr["asset"].get("error") or "").strip().splitlines()
                                                                           or ["the USD of the arm was not taken in"])[-1][:200], "links": gr["track"]}
            if many:
                cont.setdefault("arms", {})[gr["tag"][:-1]] = ran_
            else:
                cont["arm"] = ran_
        blow, stopped = REPORT.setdefault("blowup", []), None
        named, last_raw, lost, rests, crept = {p: nm for nm, p in bodies.items()}, {}, set(), {}, {}
        links_of = {}
        for (u, _), pth in maps["links"].items():
            links_of.setdefault(u, []).append(pth)
        k = 0
        while k <= n:
            t = k / hz
            for gr in grips:
                A, ops = gr["A"], gr["ops"]
                while gr["stiff"] and t - REST >= gr["stiff"][0][0]:
                    k_ = gr["stiff"].pop(0)[1]
                    for pth in gr["slides"].values():
                        dr = UsdPhysics.DriveAPI(stage.GetPrimAtPath(pth), "linear")
                        dr.GetStiffnessAttr().Set(k_)
                        dr.GetMaxForceAttr().Set(k_ * A["grasp"]["travel_m"])
                want = A["closed"] if any(h["t0"] <= t - REST < h["t1"] for h in gr["holds"]) else drive_at(A, t - REST)
                dg = max(gr["dg"], abs(drive_at(A, t - REST) - drive_at(A, t - REST - 1 / hz)))
                gr["g0"], gr["g"] = gr["g"], grip_step(A, gr["g"], want, -sum(pad_offset(gr, f) for f in ops) / len(ops), dg) if ops else gr["g"]
                gr["P"] = P = arm_at(A, t - REST, gr["g"], base_now(gr))
                for f, (move, turn) in ops.items():
                    M = P[f] @ A["pads"][f]
                    q = quat(M[:3, :3])
                    gr["last"][f] = q = -q if f in gr["last"] and q @ gr["last"][f] < 0 else q
                    move.Set(Gf.Vec3d(*M[:3, 3]))
                    turn.Set(Gf.Quatd(*q))
                for n_, (attr_, k_) in gr["go"].items():
                    attr_.Set(math.degrees(gr["g"] if n_ == A["drive"] else float(np.interp(t - REST, A["t"], A["q"][:, k_]))))
                    if n_ == A["drive"]:
                        gr["vel"][n_].Set(math.degrees((gr["g"] - gr["g0"]) * hz))
                    else:
                        h_ = 0.5 / hz
                        gr["vel"][n_].Set(math.degrees(float(np.interp(t - REST + h_, A["t"], A["q"][:, k_]) - np.interp(t - REST - h_, A["t"], A["q"][:, k_])) * hz))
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
                if pth not in swung and dq != told.get(pth, 0.0):
                    told[pth] = dq
                    spin[pth].Set(dq if spin[pth].GetName().startswith("drive:linear") else math.degrees(dq))
                    for a_, k_ in led.get(pth, ()):
                        a_.Set(math.degrees(k_ * dq))
            for pth in swung:
                m = next(m for _, _, m in waves if m["path"] == pth)
                q = base[pth] + sum(wave_at(w, t - start) for start, w, mm in waves if mm["path"] == pth)
                dq = turning.get(pth, 0.0) + sum(wave_rate(w, t - start, 0.5 / hz) for start, w, mm in waves if mm["path"] == pth)
                attr[pth].Set(q if m["axis"] == "linear" else math.degrees(q))
                rate_attr[pth].Set(dq if m["axis"] == "linear" else math.degrees(dq))
            if ipath:
                carry_items(max(t - REST, 0.0))
                ease(max(t - REST, 0.0))
            sim_if.flush_changes()
            for (start, w, _), pr in zip(waves, probes, strict=True):
                if pr["pc"] and pr["axis"] and k % pr["every"] == 0 and start <= t <= start + w["seconds"]:
                    A_, B_ = (mat(px.get_rigidbody_transformation(x)) for x in pr["pc"])
                    M = np.linalg.inv(A_) @ B_
                    pr.setdefault("t0", t)
                    pr["x"].append(float(joint_path([pr.setdefault("M0", M), M], pr["axis"], pr["turning"])[1]))
            if k % every == 0:
                raw = {p: px.get_rigidbody_transformation(p) for p in {*bodies.values(), *(x for pc in watch.values() for x in pc)}}
                bad = sorted((p, why) for p, v in raw.items() if p not in lost and (why := broken_pose(v)))
                for p, why in [b for b in bad if named.get(b[0], "").startswith("item:")]:
                    lost.add(p)
                    nm = named[p]
                    seen_, k_ = np.asarray(rec["poses"].get(nm) or [], float), len(rec["poses"].get(nm) or []) - 1
                    while k_ > 0 and float(np.linalg.norm(seen_[k_, :3, 3] - seen_[k_ - 1, :3, 3])) * hz / every > REAL["blowup_m_s"]:
                        k_ -= 1
                    t0_ = rec["t"][k_ + 1] if 0 <= k_ < len(seen_) - 1 and len(rec["t"]) == len(seen_) else t
                    blow.append({"entry": name, "t": round(t0_ - REST, 4), "lost_t": round(t - REST, 4), "body": nm, "speed_m_s": None, "lost": why,
                                 "at_m": [round(float(x_), 4) for x_ in mat(last_raw[p])[:3, 3]] if p in last_raw else None})
                    print(f"MOT lost {name}: t {t - REST:.3f} s, {nm} {why} (in flight from {t0_ - REST:.3f} s); kept at its last pose", flush=True)
                    (OUT / "motion_report.json").write_text(json.dumps(REPORT, indent=1, default=str), encoding="utf-8")
                bad = [b for b in bad if b[0] not in lost]
                if bad:
                    stopped = {"entry": name, "t": round(t - REST, 4), "why": f"{len(bad)} bodies without a pose",
                               "bodies": [{"path": p, "why": why} for p, why in bad[:12]]}
                    break
                for p in lost:
                    raw[p] = last_raw[p] if p in last_raw else raw[p]
                busy_u = {}

                def stirs(u):
                    if u not in busy_u:
                        busy_u[u] = any(q_ in raw and q_ in last_raw and shifted(mat(last_raw[q_]), mat(raw[q_])) >= 1e-6 for q_ in links_of.get(u, ()))
                    return busy_u[u]
                for i, pth in ipath.items():
                    nm, now_, was_ = f"item:{i}", mat(raw[pth]), last_raw.get(pth)
                    on = [b if a == nm else a for (a, b), pr_ in cont["pairs"].items() if nm in (a, b) and pr_["last"] >= t - (every_c + 1) / hz]
                    still_ = bool(on) and not goes[i] and pth not in lost and not in_hand(windows, i, t - REST) and all(
                        (q_ := where_.get(x)) not in raw or (q_ in last_raw and shifted(mat(last_raw[q_]), mat(raw[q_])) < 1e-6) for x in on) \
                        and any(body_kind(x) == "link" and stirs(x.partition("/")[0]) for x in on)
                    rests[i], back = stays(rests.get(i), was_ and mat(was_), now_, t - rec["t"][-1] if rec["t"] else 0.0, still_)
                    if back:
                        place(i, rests[i], still=True)
                        c_ = crept.setdefault(i, {"times": 0, "mm": 0.0})
                        c_.update(times=c_["times"] + 1, mm=round(c_["mm"] + shifted(rests[i], now_) * 1000, 3))
                last_raw.update((p, v) for p, v in raw.items() if p not in lost)
                rec["t"].append(round(t, 4))
                for (u, j), pc in watch.items():
                    A_, B_ = (mat(raw[x]) for x in pc)
                    rec["rel"][f"{u}/{j}"].append((np.linalg.inv(A_) @ B_).round(6).tolist())
                top, flown = (0.0, ""), {b["body"] for b in blow if b["entry"] == name}
                for nm, path in bodies.items():
                    M_, seen_ = mat(raw[path]), rec["poses"][nm]
                    if seen_ and not nm.startswith("item:"):
                        v_ = float(np.linalg.norm(M_[:3, 3] - np.asarray(seen_[-1])[:3, 3])) * hz / every
                        top = max(top, (v_, nm)) if math.isfinite(v_) else (math.inf, nm)
                        if not v_ <= REAL["blowup_m_s"] and nm not in flown and len(flown) < 50:
                            flown.add(nm)
                            blow.append({"entry": name, "t": round(t - REST, 4), "body": nm, "speed_m_s": round(v_, 3) if math.isfinite(v_) else None,
                                         "at_m": [round(float(x_), 4) for x_ in M_[:3, 3]]})
                            print(f"MOT blowup {name}: t {t - REST:.3f} s, {nm} {v_:.2f} m/s at {blow[-1]['at_m']}", flush=True)
                            (OUT / "motion_report.json").write_text(json.dumps(REPORT, indent=1, default=str), encoding="utf-8")
                    seen_.append(M_.round(5).tolist())
                if len(flown) >= REAL["blowup_bodies"]:
                    stopped = {"entry": name, "t": round(t - REST, 4), "why": f"{len(flown)} bodies flew off", "bodies": sorted(flown)}
                if k % (60 * every) == 0 and top[1]:
                    print(f"MOT fastest {name}: t {t - REST:.2f} s, {top[1]} {top[0]:.3f} m/s", flush=True)
                moved = {}
                for gr in grips:
                    gr["grip"].append(round(gr["g"], 5))
                    gr["pad_mm"].append([round(pad_offset(gr, f) * 1000, 3) for f in gr["ops"]])
                    base0, track = gr["base0"], gr["track"]
                    # the poses read here answer the targets of the step before
                    due = arm_at(gr["A"], t - REST - 1 / hz, gr["g0"], base_now(gr))
                    for ln, M in gr["P"].items():
                        if gr["go"] and ln in gr["links"]:
                            W = mat(px.get_rigidbody_transformation(gr["links"][ln]))
                            if ln not in base0:
                                base0[ln] = due[ln][:3, :3].T @ (W[:3, 3] - due[ln][:3, 3])
                            D = due[ln]
                            e = float(np.linalg.norm((W[:3, 3] - D[:3, 3]) - D[:3, :3] @ base0[ln])) * 1000
                            tr_ = track.setdefault(ln, {"max_mm": -1.0, "t": round(t, 3)})
                            if e > tr_["max_mm"]:
                                tr_.update(max_mm=round(e, 2), t=round(t, 3))
                            if e > NOISE_M * 1000:
                                tr_.setdefault("first", round(t, 3))
                                tr_["since"] = tr_.get("since") if tr_.get("since") is not None else round(t, 3)
                            else:
                                tr_["since"] = None
                            tr_["end_mm"] = round(e, 2)
                            if gr["tag"] + ln in rec["hand"]:
                                rec["hand"][gr["tag"] + ln].append(M.round(5).tolist())
                            seen_ = rec["poses"].get("arm:" + gr["tag"] + ln)
                            moved["arm:" + gr["tag"] + ln] = (seen_[-1] if seen_ else None, W)
                            M = W
                        rec["poses"].setdefault("arm:" + gr["tag"] + ln, []).append(M.round(5).tolist())
                for nm, v_, at_ in fast_links(moved, hz / every, flown):
                    if len(flown) < 50:
                        flown.add(nm)
                        blow.append({"entry": name, "t": round(t - REST, 4), "body": nm, "speed_m_s": v_, "at_m": at_})
                        print(f"MOT blowup {name}: t {t - REST:.3f} s, {nm} {v_} m/s at {at_}", flush=True)
                        (OUT / "motion_report.json").write_text(json.dumps(REPORT, indent=1, default=str), encoding="utf-8")
                if not stopped and len(flown) >= REAL["blowup_bodies"]:
                    stopped = {"entry": name, "t": round(t - REST, 4), "why": f"{len(flown)} bodies flew off", "bodies": sorted(flown)}
                if grips and k % (60 * every) == 0:
                    save(entry=name, phase=f"physics {t:.0f}/{t_end:.0f} s")
                if stopped:
                    break
            if k < n:
                w0 = time.monotonic()
                SimulationManager.step(steps=1, update_fabric=SimulationManager.is_fabric_enabled())
                stepped += 1
                w1 = time.monotonic()
                if read_now(stepped, every_c, REAL["rest_steps"]):
                    read_contacts(t)
                if stepped in (1, 2, 5, 10, 20, 50, 100, 200, 500) or stepped % 1000 == 0:
                    print(f"MOT time {name}: step {stepped}/{n} at {time.monotonic() - T0:.1f} s, this step {(w1 - w0) * 1000:.0f} ms + contacts read {(time.monotonic() - w1) * 1000:.0f} ms",
                          flush=True)
            k = idle_to(k) if len(quiet) and k < n and k % every == 0 else k + 1
        ran_through = k > n
        tl.stop()
        for _ in range(3):
            app.update()
        plan_out = [[round(s, 2), [m["name"] for m in g]] for s, g in plan] or \
            [[round(s, 2), [f"{m['urdf']}/{m['name']}"]] for s, _, m, _, _ in moves]
        if entry.get("windows"):
            res["windows"] = entry["windows"]
        if entry.get("owners"):
            res["owners"] = entry["owners"]
        if maps.get("apart"):
            res["apart"] = maps["apart"]
        if maps.get("tool_ghosts"):
            res["tool_ghosts"] = maps["tool_ghosts"]
        if maps.get("one_body"):
            res["one_body"] = maps["one_body"]
        if maps.get("mimic_apart"):
            res["mimic_apart"] = maps["mimic_apart"]
        res.update(status="physics_done", bodies=bodies, moving=moving, view=view, steps=stepped, steps_planned=n, plan=plan_out, hz=hz,
                   physics_wall_s=round(time.monotonic() - T0, 1), skipped=skipped, skipped_s=round(sum(b - a for a, b in skipped), 3),
                   **({"not_skipped": [{**x, "rested_by_s": next((round(a, 4) for a, b in skipped if x["from_s"] <= a < x["to_s"]), None)}
                                       for x in unrested.values()]} if unrested else {}))
        rec["skipped"] = skipped
        if crept:
            res["creep_taken_back"] = crept
        if stopped:
            res["stopped"] = stopped
            print(f"MOT stopped {name}: t {stopped['t']:.3f} s, {stopped['why']}", flush=True)
        cont["pairs"] = recorded_pairs(cont["pairs"])
        rec["contacts"] = cont
        res.update(device="cuda" if maps["gpu"] else "cpu", physics=maps.get("real"), hz_used=hz,
                   **({"depenetration": maps["depenetration"]} if maps.get("depenetration") else {}))
        rec.update(entry=name, rest=REST, hz=hz, moving=moving, followers=maps["followers"], not_found=maps["not_found"], attach=fixed_log,
                   passive={"joints": maps["passive"], "drive": PASSIVE},
                   joints={f"{u}/{n}": {k: v for k, v in j.items() if k != "urdf"} for (u, n), j in maps["joints"].items()},
                   swings={str(pr["n"]): {"t0": round(pr["t0"] - REST, 5), "dt": pr["every"] / hz, "x": np.round(pr["x"], 7).tolist()} for pr in probes if pr["x"]})
        (OUT / f"{name}_timeline.json").write_text(json.dumps({**rec, "bodies": bodies, "view": view, "plan": plan_out, "seg_s": SEG, "gains": GAINS}),
                                                   encoding="utf-8")
        for gr in grips:
            one = {"grasp": gr["A"]["grasp"], "fingers": list(gr["A"]["pads"]), "asset": gr["asset"],
                   "pad_offset_mm": [float(np.min(gr["pad_mm"])), float(np.max(gr["pad_mm"]))] if gr["ops"] else None}
            res["transfer"] = {**res.get("transfer", {}), "rest_s": REST, "hz": hz, **({"arms": {**res.get("transfer", {}).get("arms", {}), gr["name"]: one}} if many else one)}
        for part, rows in judge(entry, {**rec, "bodies": bodies}).items():
            res[part] = {**res.get(part, {}), **rows} if isinstance(rows, dict) else rows
        res.update(tally(res))
        if grips:
            save(entry=name, phase="physics done")
        if not args.no_video:
            import omni.replicator.core as rep
            from PIL import Image

            stage.GetPrimAtPath("/World/PhysicsScene").SetActive(False)
            drawn = dict(bodies)
            for gr in grips:
                if gr["prim"]:
                    stage.GetPrimAtPath(gr["prim"]).SetActive(True)
                    for _ in range(20):
                        app.update()
                    drawn.update({"arm:" + gr["tag"] + ln: p for ln, p in gr["links"].items()})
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

            named, stood = {p: nm for nm, p in bodies.items()}, {}
            for x in entry.get("goes_with") or []:  # what is fastened to an item goes where the item goes, in the picture
                nm, it = named.get(maps["links"].get((x["urdf"], key(x["link"])))), np.asarray(rec["poses"].get(f"item:{x['item']}") or [], float)
                if nm and len(it):
                    rec["poses"][nm] = list(it @ np.linalg.inv(it[0]) @ np.asarray(rec["poses"][nm][0], float))

            def bend(fi):
                """The lines as they lie between what holds them in this frame."""
                anew = {}
                for i, x in enumerate(maps["lines"]):
                    own, *by = [np.asarray(rec["poses"][named[p]][fi], float) if p else np.eye(4) for p in (x["link"], *(h[1] for h in x["holds"]))]
                    if i not in stood or not np.array_equal(stood[i], [own, *by]):
                        stood[i] = np.array([own, *by])
                        B = np.linalg.inv(own @ x["rel"])
                        P = bent(x["world"][x["rows"]], x["at"], [(h[0], M @ h[2] if h[1] else M) for h, M in zip(x["holds"], by, strict=True)], x["line"])
                        x["points"][x["rows"]] = P @ B[:3, :3].T + B[:3, 3]
                        anew[x["mesh"]] = x["points"]
                for p, P in anew.items():
                    UsdGeom.Mesh(stage.GetPrimAtPath(p)).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
            shown, play, sub, _ = video_plan(len(rec["t"]), args.fps, JOB.get("video"))
            for k, fi in enumerate(shown):
                for nm in order:
                    set_world(prims[nm], np.asarray(rec["poses"][nm][fi]))
                bend(fi)
                rep.orchestrator.step(rt_subframes=sub if k else max(24, sub), delta_time=0, pause_timeline=True)
                Image.fromarray(np.asarray(rgb.get_data())[:, :, :3]).save(frames / f"{k:05d}.jpg", quality=92)
            rgb.detach()
            product.destroy()
            mp4 = OUT / f"{name}.mp4"
            if args.ffmpeg:
                r = subprocess.run([args.ffmpeg, "-y", "-loglevel", "error", "-framerate", f"{play:g}", "-i",
                                    str(frames / "%05d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                                    "-preset", "medium", str(mp4)], capture_output=True, text=True)
                res["ffmpeg"] = {"rc": r.returncode, "err": r.stderr[-300:]}
                if mp4.exists():
                    shutil.rmtree(frames, ignore_errors=True)
            res["video"] = mp4.name if mp4.exists() else None
            res["video_frames"] = {"shown": len(shown), "recorded": len(rec["t"]), "fps": round(play, 6), "lines_bent": len(maps["lines"])}
        res["status"] = "incomplete" if maps["not_found"] or not ran_through else "complete"
        return res

    for entry in JOB["entries"]:
        save(entry=entry["name"], phase="start")
        try:
            REPORT["entries"][entry["name"]] = run_entry(entry)
        except Exception:  # noqa: BLE001
            REPORT["entries"][entry["name"]] = {**REPORT["entries"].get(entry["name"], {}), "status": "failed",
                                                "exception": traceback.format_exc()[-2500:]}
        save(entry=entry["name"], phase="done")
    FAILED = failed_entries(REPORT["entries"])
    save(status="failed" if any(e.get("status") != "complete" for e in REPORT["entries"].values()) else "complete", failed_entries=FAILED,
         failed_rows=sum(e.get("failed_rows") or 0 for e in REPORT["entries"].values()), events=sum(e.get("events") or 0 for e in REPORT["entries"].values()))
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
        elif app is not None:
            sys.stdout.flush()
            os._exit(1)
    if FAILED:
        raise SystemExit(1)
