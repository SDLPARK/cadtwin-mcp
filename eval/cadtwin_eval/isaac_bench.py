"""Isaac Sim rest bench; runs inside Isaac Sim, without cadtwin."""

import contextlib
import math
import time
import traceback

import isaac_scene as scene
import numpy as np
import omni.physx
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

JOB, RESULT = scene.JOB, scene.RESULT
census, compose, memory, open_scene, start_physics, stop_physics = (
    scene.census, scene.compose, scene.memory, scene.open_scene, scene.start_physics, scene.stop_physics)
LIMIT_S = float(JOB["entry_timeout_s"])
UNSTABLE_M = JOB["unstable_m"]
UNSTABLE = f"unstable: a body's collision box moved more than {UNSTABLE_M} m or went non-finite while at rest"
DRIFT_BASIS = "material: largest move of the 8 corners of the body's collision bounding box"
END_OVER = "end of the timed repeats, from the CAD pose as imported (no sampled run)"
LARGEST_KEYS = (("drift_m", "max_body_drift_m", "max_drift_body"),
                ("com_drift_m", "max_com_drift_m", "max_com_drift_body"),
                ("origin_drift_m", "max_origin_drift_m", "max_origin_drift_body"),
                ("rotation_deg", "max_rotation_deg", "max_rotation_body"))
DRIVE_KEYS = ("stiffness", "damping", "max_force", "target")
DRIVE_HOLD_NOTE = (
    "every moving joint held at its target (home, else the CAD pose) by a position drive with the job's "
    "drive_hold_gains, which are test values, not actuator data. For joint sag an optimistic lower bound: "
    "joints that are free in reality (drawers, spring feet, rollers) are held too. A free body pushed by "
    "contact can move more here, because a held joint no longer gives way")
SAG_NOTE = (
    "sag = static_free - static_drive_hold: the part of the move at rest that holding every moving joint "
    "prevented (joints sagging under gravity, and what they carry or push). Negative: the held run moved "
    "more (a free body that takes a push the held joints no longer absorb)")


def _value(x) -> float | str:
    return round(float(x), 6) if np.isfinite(x) else "non-finite"


def _order(value) -> float:
    return -1.0 if value is None else math.inf if value == "non-finite" else float(value)


def _peak(x) -> float:
    return x if np.isfinite(x) else np.inf


def _world(cache, prim) -> np.ndarray:
    m = cache.GetLocalToWorldTransform(prim)
    return np.array([[m[i][j] for j in range(4)] for i in range(4)], float)


def authored(attribute):
    if not attribute or not attribute.HasAuthoredValue():
        return None
    value = attribute.Get()
    return value if not isinstance(value, float) or math.isfinite(value) else str(value)


JOINT_ATTRIBUTES = ("physics:lowerLimit", "physics:upperLimit", "physxJoint:maxJointVelocity",
                    "newton:velocityLimit", "urdf:limit:effort")


def usd_joints(prims) -> list:
    rows = []
    for prim in (p for p in prims if p.IsA(UsdPhysics.Joint)):
        row = {"joint": prim.GetName(), "type": prim.GetTypeName(),
               **{name: authored(prim.GetAttribute(name)) for name in JOINT_ATTRIBUTES}}
        for axis in ("angular", "linear"):
            if prim.HasAPI(UsdPhysics.DriveAPI, axis):
                drive = UsdPhysics.DriveAPI(prim, axis)
                row[f"drive:{axis}"] = {key: authored(attribute) for key, attribute in (
                    ("type", drive.GetTypeAttr()), ("stiffness", drive.GetStiffnessAttr()),
                    ("damping", drive.GetDampingAttr()), ("maxForce", drive.GetMaxForceAttr()))}
        rows.append(row)
    return rows


def articulation_row(stage, item: dict, chosen: dict) -> dict:
    prim = stage.GetPrimAtPath(f"/World/{item['name']}")
    prims = list(Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate))) if prim else []
    bodies = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    masses = [authored(UsdPhysics.MassAPI(body).GetMassAttr()) for body in bodies]
    return {"name": item["name"], "fixed_base": item["fixed_base"], "links": item.get("links"),
            "moving_joints": item.get("moving_joints"), "expected_dynamic": item.get("expected_dynamic"),
            "rigid_bodies": len(bodies), "physics_variant": chosen.get(item["name"]),
            "urdf_mass_kg": item.get("mass_kg"),
            "usd_mass_kg": round(sum((float(m) for m in masses if m), 0.0), 6),
            "rigid_bodies_without_mass": sum(1 for m in masses if not m),
            "usd_link_mass_kg": {body.GetName(): mass for body, mass in zip(bodies, masses, strict=True)},
            "usd_joints": usd_joints(prims)}


def dynamic_check(articulations: list) -> dict:
    if any(a.get("expected_dynamic") is None for a in articulations):
        return {"static_links": None, "failure": None, "warnings": []}
    expected = sum(a["expected_dynamic"] for a in articulations)
    static = sum(max(0, a["expected_dynamic"] - a["rigid_bodies"]) for a in articulations)
    frozen = [a["name"] for a in articulations if a["rigid_bodies"] < a["expected_dynamic"]]
    if expected and not sum(a["rigid_bodies"] for a in articulations):
        return {"static_links": static, "warnings": [],
                "failure": "no rigid bodies: every link was imported static, so nothing was simulated"}
    warnings = [f"{static} links that should move were imported static, in {len(frozen)} articulations: "
                f"{', '.join(frozen[:10])}"] if static else []
    massless = sum(a.get("rigid_bodies_without_mass") or 0 for a in articulations)
    if massless:
        warnings.append(f"{massless} rigid bodies have no authored mass; PhysX derives it from the collision "
                        "shapes")
    unloaded = [a["name"] for a in articulations if (a.get("physics_variant") or [None, None])[1] == "none"]
    if unloaded:
        warnings.append(f"physics variant 'none' selected for {', '.join(unloaded[:10])}")
    return {"static_links": static, "failure": None, "warnings": warnings}


def body_poses(stage) -> dict:
    cache = UsdGeom.XformCache()
    return {str(prim.GetPath()): _world(cache, prim) for prim in Usd.PrimRange(stage.GetPseudoRoot())
            if prim.HasAPI(UsdPhysics.RigidBodyAPI)}


def rotation_deg(start, end) -> float:
    start = np.asarray(start, float) / np.linalg.norm(start, axis=1, keepdims=True)
    end = np.asarray(end, float) / np.linalg.norm(end, axis=1, keepdims=True)
    return float(np.degrees(np.arccos(np.clip((np.trace(start.T @ end) - 1.0) / 2.0, -1.0, 1.0))))


def drift_over(run: dict) -> str:
    reference = (run.get("startup") or {}).get("reference") or "CAD pose as imported, before any physics step"
    return f"largest over the sampled run (about 30 Hz), from the {reference}"


def body_motion(start: dict, end: dict, corners: dict, com: dict) -> dict:
    out = {}
    for name, a in start.items():
        if name not in end:
            continue
        b = end[name]
        centre = com.get(name)
        centre = np.zeros(3) if centre is None else np.asarray(centre, float)
        com_a, com_b = np.append(centre, 1.0) @ a, np.append(centre, 1.0) @ b
        box = corners.get(name)
        if box is not None:
            points = np.c_[np.asarray(box, float), np.ones(len(box))]
            drift = float(np.max(np.linalg.norm((points @ b)[:, :3] - (points @ a)[:, :3], axis=1)))
        else:
            drift = float(np.linalg.norm(com_b[:3] - com_a[:3]))
        finite = np.isfinite(a).all() and np.isfinite(b).all()
        out[name] = {"drift_m": drift if finite else np.nan,
                     "com_drift_m": float(np.linalg.norm(com_b[:3] - com_a[:3])) if finite else np.nan,
                     "origin_drift_m": float(np.linalg.norm(b[3, :3] - a[3, :3])) if finite else np.nan,
                     "rotation_deg": rotation_deg(a[:3, :3], b[:3, :3]) if finite else np.nan,
                     "com_translation_m": (com_b[:3] - com_a[:3]) if finite else None,
                     "measured_on": "corners" if box is not None else "centre of mass"}
    return out


def motion_summary(motion: dict, keep: int = 5) -> dict:
    out = {}
    for key, value_key, body_key in LARGEST_KEYS:
        name = max(motion, key=lambda n, key=key: _peak(motion[n][key])) if motion else None
        out.update({value_key: _value(motion[name][key]) if motion else None, body_key: name})
    order = sorted(motion, key=lambda n: -_peak(motion[n]["drift_m"]))
    top = [[n, _value(motion[n]["drift_m"])] for n in order[:keep]]
    return {**out, "drift_basis": DRIFT_BASIS, "top_drift": top}


def drift_table(times, poses, corners: dict, com: dict, keep: int = 50, peaks: dict | None = None) -> dict:
    names = [n for n in poses[0] if all(n in p for p in poses)]
    if not names:
        return {"bodies": [], "bodies_measured": 0, "over_1mm": 0, "over_10mm": 0, "samples": len(times),
                "drift_basis": DRIFT_BASIS, "largest": None}
    series = [body_motion({n: poses[0][n] for n in names}, p, corners, com) for p in poses]
    keys = ("drift_m", "com_drift_m", "origin_drift_m", "rotation_deg")
    values = {k: np.array([[s[n][k] for n in names] for s in series]) for k in keys}

    def peak(column):
        return np.inf if not np.isfinite(column).all() else float(np.max(column))

    every = {k: np.array([peak(values[k][:, j]) for j in range(len(names))]) for k in keys}
    largest = every["drift_m"]
    if peaks is not None:
        peaks.update(zip(names, largest.tolist(), strict=True))
    summary = {}
    for key, value_key, body_key in LARGEST_KEYS:
        j = int(np.argmax(every[key]))
        summary.update({value_key: _value(every[key][j]), body_key: names[j]})
    rows = []
    for j in np.argsort(-largest)[:keep]:
        name, last = names[j], series[-1][names[j]]
        over = np.flatnonzero(~(values["drift_m"][:, j] <= 1e-3))
        rows.append({"body": name, "max_drift_m": _value(largest[j]),
                     "max_com_drift_m": _value(peak(values["com_drift_m"][:, j])),
                     "max_origin_drift_m": _value(peak(values["origin_drift_m"][:, j])),
                     "max_rotation_deg": _value(peak(values["rotation_deg"][:, j])),
                     "end_com_translation_m": None if last["com_translation_m"] is None
                     else [round(float(v), 6) for v in last["com_translation_m"]],
                     "end_rotation_deg": _value(last["rotation_deg"]),
                     "first_over_1mm_s": round(float(times[over[0]]), 4) if len(over) else None,
                     "measured_on": last["measured_on"]})
    return {"bodies": rows, "bodies_measured": len(names), "over_1mm": int(np.sum(largest > 1e-3)),
            "over_10mm": int(np.sum(largest > 1e-2)), "samples": len(times), "drift_basis": DRIFT_BASIS,
            "largest": summary}


def body_geometry(stage) -> tuple[dict, dict]:
    cache = UsdGeom.XformCache()
    corners, com = {}, {}
    for body in Usd.PrimRange(stage.GetPseudoRoot()):
        if not body.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        path = str(body.GetPath())
        inverse = np.linalg.inv(_world(cache, body))
        points = []
        walker = iter(Usd.PrimRange(body, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)))
        for prim in walker:
            if prim != body and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                walker.PruneChildren()
                continue
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            local = None
            if prim.IsA(UsdGeom.Mesh):
                local = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            elif prim.IsA(UsdGeom.Boundable):
                local = UsdGeom.Boundable(prim).GetExtentAttr().Get()
            if local is None or not len(local):
                continue
            local = np.asarray(local, float).reshape(-1, 3)
            points.append((np.c_[local, np.ones(len(local))] @ _world(cache, prim) @ inverse)[:, :3])
        if points:
            stacked = np.vstack(points)
            low, high = stacked.min(0), stacked.max(0)
            corners[path] = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                                      for z in (low[2], high[2])])
        else:
            corners[path] = None
        centre = None
        if body.HasAPI(UsdPhysics.MassAPI):
            centre = UsdPhysics.MassAPI(body).GetCenterOfMassAttr().Get()
        centre = None if centre is None else np.array(centre, float)
        com[path] = centre if centre is not None and np.isfinite(centre).all() else None
    return corners, com


def joint_table(times, series: dict, kinds: dict, from_first_sample: bool = False) -> list:
    rows = []
    for name, values in series.items():
        rotation = kinds.get(name) == "rotation"
        values = np.asarray(values, float) * (180.0 / np.pi if rotation else 1.0)
        change = np.abs(values - values[0]) if from_first_sample else np.abs(values)
        k = int(np.nanargmax(change)) if np.isfinite(change).any() else 0
        rows.append({"joint": name, "unit": "deg" if rotation else "m",
                     "max_change": round(float(change[k]), 6) if np.isfinite(change[k]) else "non-finite",
                     "t_s": round(float(times[k]), 4),
                     "end_change": round(float(change[-1]), 6) if np.isfinite(change[-1]) else "non-finite",
                     "start_value": _value(values[0]), "end_value": _value(values[-1])})
    return sorted(rows, key=lambda r: -(math.inf if r["max_change"] == "non-finite" else r["max_change"]))


def physx_properties(articulation, count: int) -> dict:
    out = {}
    for key, getter, shape in (("limits", "get_dof_limits", (-1, 2)),
                               ("max_velocity", "get_dof_max_velocities", (-1,)),
                               ("stiffness", "get_dof_stiffnesses", (-1,)),
                               ("damping", "get_dof_dampings", (-1,)),
                               ("max_force", "get_dof_max_forces", (-1,)),
                               ("target", "get_dof_position_targets", (-1,))):
        try:
            value = getattr(articulation, getter)()
            value = value.numpy() if hasattr(value, "numpy") else value
            out[key] = np.asarray(value, float).reshape(shape)[:count]
        except Exception:  # noqa: BLE001 - recorded as unknown, not a failure
            out[key] = None
    return out


def physx_joint_rows(root: str, names: list, kinds: list, properties: dict) -> list:
    limits, velocity = properties.get("limits"), properties.get("max_velocity")
    rows = []
    for i, (name, kind) in enumerate(zip(names, kinds, strict=False)):
        row = {"joint": f"{root}:{name}", "kind": kind, "lower": None, "upper": None, "max_velocity": None}
        if limits is not None and i < len(limits):
            row["lower"], row["upper"] = (_value(v) for v in limits[i])
        if velocity is not None and i < len(velocity):
            row["max_velocity"] = _value(velocity[i])
        for key in DRIVE_KEYS:
            if key in properties:
                values = properties[key]
                row[key] = _value(values[i]) if values is not None and i < len(values) else None
        rows.append(row)
    return rows


def link_path(paths, item: str, link: str) -> str | None:
    found = [p for p in paths if p.startswith(f"/World/{item}/") and p.rsplit("/", 1)[-1] == link]
    return min(found, key=len) if found else None


def locked_joint_table(times, poses, corners: dict, locked: list) -> list:
    rows = []
    for joint in locked:
        row = {"joint": joint["name"], "kind": joint["kind"], "item": joint.get("item")}
        parent, child = joint.get("parent_path"), joint.get("child_path")
        if not parent or not child or not all(parent in p and child in p for p in poses):
            rows.append({**row, "max_move_m": None, "reason": "parent or child is not a rigid body (static)"})
            continue
        box = corners.get(child)
        points = np.array([[0.0, 0.0, 0.0, 1.0]]) if box is None \
            else np.c_[np.asarray(box, float), np.ones(len(box))]

        def in_parent(pose, points=points, child=child, parent=parent):
            return (points @ pose[child] @ np.linalg.inv(pose[parent]))[:, :3]

        start = in_parent(poses[0])
        moves = np.array([np.max(np.linalg.norm(in_parent(p) - start, axis=1)) for p in poses])
        k = int(np.argmax(np.where(np.isfinite(moves), moves, np.inf)))
        rows.append({**row, "max_move_m": _value(moves[k]), "t_s": round(float(times[k]), 4),
                     "end_move_m": _value(moves[-1])})
    return sorted(rows, key=lambda r: -_order(r["max_move_m"]))


def joint_warnings(physx_joints: list, locked: list, limit_m: float = 1e-3) -> list:
    warnings = []
    frozen = [r["joint"] for r in physx_joints
              if r.get("max_velocity") not in (None, "non-finite") and r["max_velocity"] <= 0]
    if frozen:
        warnings.append(f"joint frozen: {len(frozen)} joints have PhysX maximum joint velocity 0 (URDF "
                        f"velocity 0) and cannot move: {', '.join(frozen[:10])}")
    moved = [r for r in locked if r.get("max_move_m") == "non-finite"
             or (r.get("max_move_m") is not None and r["max_move_m"] > limit_m)]
    for r in moved[:10]:
        size = r["max_move_m"] if r["max_move_m"] == "non-finite" else f"{r['max_move_m'] * 1000:.2f} mm"
        warnings.append(f"locked joint moved: {r['joint']} ({r['kind']}) moved {size} in its parent's frame "
                        "at rest")
    return warnings


def static_compare(free: dict, held: dict, keep: int = 50) -> dict:
    def sag(a, b):
        return a - b if np.isfinite(a) and np.isfinite(b) else math.inf

    def by(rows, key):
        return sorted(rows, key=lambda r: -(math.inf if r[key] == "non-finite" else r[key]))

    def listed(rows, name, keys):
        chosen = {r[name] for key in keys for r in by(rows, key)[:keep]}
        return [r for r in by(rows, keys[0]) if r[name] in chosen]

    def top(rows, name, key):
        return (by(rows, key)[0][key], by(rows, key)[0][name]) if rows else (None, None)

    bodies = [{"body": n, "static_free_max_drift_m": _value(free["bodies"][n]),
               "static_drive_hold_max_drift_m": _value(held["bodies"][n]),
               "sag_m": _value(sag(free["bodies"][n], held["bodies"][n]))}
              for n in sorted(free["bodies"].keys() & held["bodies"].keys())]
    joints = [{"joint": n, "unit": free["joints"][n][0],
               "static_free_max_change": _value(free["joints"][n][1]),
               "static_drive_hold_max_change": _value(held["joints"][n][1]),
               "sag": _value(sag(free["joints"][n][1], held["joints"][n][1]))}
              for n in sorted(free["joints"].keys() & held["joints"].keys())]
    out = {"bodies": listed(bodies, "body", ("sag_m", "static_free_max_drift_m",
                                             "static_drive_hold_max_drift_m")),
           "bodies_compared": len(bodies),
           "bodies_sag_over_1mm": sum(1 for r in bodies if _order(r["sag_m"]) > 1e-3),
           "joints": listed(joints, "joint", ("sag", "static_free_max_change",
                                              "static_drive_hold_max_change")),
           "joints_compared": len(joints)}
    for prefix, key in (("max_sag", "sag_m"), ("max_static_free_drift", "static_free_max_drift_m"),
                        ("max_static_drive_hold_drift", "static_drive_hold_max_drift_m")):
        out[f"{prefix}_m"], out[f"{prefix}_body"] = top(bodies, "body", key)
    return {**out, "note": SAG_NOTE}


def drive_hold_warnings(free_joints: list, held: dict | None, unstable_m: float) -> list:
    def positive(r):
        return r.get("stiffness") not in (None, "non-finite") and r["stiffness"] > 0

    warnings = []
    driven = [r["joint"] for r in free_joints if positive(r)]
    if driven:
        warnings.append(f"static_free: {len(driven)} joints already have a drive in PhysX (stiffness > 0), "
                        f"so the run is not free: {', '.join(driven[:10])}")
    if not held or held.get("skipped"):
        return warnings
    if held.get("error"):
        return [*warnings, f"static_drive_hold failed: {held['error']}"]
    missing = (held.get("targets") or {}).get("missing") or []
    if missing:
        warnings.append(f"static_drive_hold: {len(missing)} joints to hold were not found in the stage: "
                        f"{', '.join(missing[:10])}")
    loose = [r["joint"] for r in held.get("physx_joints") or []
             if r.get("stiffness") is not None and not positive(r)]
    if loose:
        warnings.append(f"static_drive_hold: {len(loose)} joints have no drive stiffness in PhysX, so they "
                        f"were not held: {', '.join(loose[:10])}")
    if held.get("unstable"):
        warnings.append(f"static_drive_hold unstable: a body's collision box moved more than {unstable_m} m "
                        "or went non-finite with every moving joint held")
    return warnings


def drive_hold_summary(repeats: list, hold: bool, unstable_m: float) -> dict | None:
    if not JOB["static_drive_hold"]:
        return None
    if not hold:
        return {"skipped": "no moving joint to hold"}
    run = next((r for r in repeats if r.get("condition") == "static_drive_hold"), None)
    if run is None:
        return {"skipped": "not run: the entry stopped before it"}
    if "error" in run:
        return {"error": run["error"]}
    tables = {key: run.pop(key, None)
              for key in ("bodies_drift", "joints_drift", "physx_joints", "locked_joints", "targets")}
    largest = (tables["bodies_drift"] or {}).get("largest") or {}
    unstable = bool(run.get("unstable")) or _order(largest.get("max_body_drift_m")) > unstable_m
    end = {k: run.get(k) for k in ("max_body_drift_m", "max_drift_body")}
    return {**largest, "drift_over": drift_over(run), "drift_basis": run.get("drift_basis"),
            "unstable": unstable, "end_drift": end, "startup": run.get("startup"), **tables,
            "gains": JOB["drive_hold_gains"], "note": DRIVE_HOLD_NOTE}


def articulation_readers(stage) -> tuple[list, list, str | None]:
    roots = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPseudoRoot())
             if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if not roots:
        return [], [], None
    try:
        from isaacsim.core.simulation_manager import SimulationManager

        view = SimulationManager.get_physics_sim_view()
        if view is None:
            raise RuntimeError("no physics simulation view")
    except Exception as exc:  # noqa: BLE001 - joint drift is then reported as unavailable
        return [], [], f"{type(exc).__name__}: {exc}"
    readers, skipped = [], []
    for root in roots:
        try:
            articulation = view.create_articulation_view(root)
            if articulation is None:
                skipped.append(f"{root}: not an articulation in PhysX (a single body without joints)")
                continue
            names = list(articulation.shared_metatype.dof_names)
            if not names:
                skipped.append(f"{root}: no degrees of freedom")
                continue
            kinds = ["rotation" if "rot" in str(t).lower() else "translation"
                     for t in articulation.shared_metatype.dof_types]

            def read(articulation=articulation):
                value = articulation.get_dof_positions()
                value = value.numpy() if hasattr(value, "numpy") else np.asarray(value)
                return np.asarray(value, float).reshape(-1)

            read()
            readers.append((root, names, kinds, read, physx_properties(articulation, len(names))))
        except Exception as exc:  # noqa: BLE001 - one root that cannot be read does not hide the others
            skipped.append(f"{root}: {type(exc).__name__}: {exc}")
    return readers, skipped, None


def hold_by_drive(stage, entry: dict) -> dict:
    gains = JOB["drive_hold_gains"]
    held, missing = [], []
    for item in entry["urdfs"]:
        root = stage.GetPrimAtPath(f"/World/{item['name']}")
        joints = {p.GetName(): p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint)} if root else {}
        for hold in item.get("drive_hold_targets") or []:
            prim = joints.get(hold["name"])
            if prim is None:
                missing.append(f"{item['name']}:{hold['name']}")
                continue
            axis = "linear" if hold["type"] == "prismatic" else "angular"
            target = float(hold["target"])
            target = target if axis == "linear" else math.degrees(target)
            drive = UsdPhysics.DriveAPI.Apply(prim, axis)
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(float(gains[f"{axis}_stiffness"]))
            drive.CreateDampingAttr(float(gains[f"{axis}_damping"]))
            drive.CreateMaxForceAttr(float(gains["max_force"]))
            drive.CreateTargetPositionAttr(target)
            if target:
                PhysxSchema.JointStateAPI.Apply(prim, axis).CreatePositionAttr(target)
            held.append({"joint": f"{item['name']}:{hold['name']}", "drive": axis, "target": round(target, 6),
                         "unit": "m" if axis == "linear" else "deg", "target_basis": hold["target_basis"]})
    return {"joints": held, "missing": missing}


def load(entry: dict, run: dict, started: float):
    path, import_s, chosen = compose(entry, f"r{run['repeat']}")
    run["import_s"] = round(import_s, 3)
    stage = open_scene(path)
    run["open_s"] = round(time.monotonic() - started - import_s, 3)
    run["census"] = census(stage)
    run["articulations"] = [articulation_row(stage, item, chosen) for item in entry["urdfs"]]
    if time.monotonic() - started > LIMIT_S:
        raise TimeoutError(f"import took longer than {LIMIT_S} s")
    return stage


def start():
    seen = {"steps": 0}
    counting = omni.physx.get_physx_interface().subscribe_physics_step_events(
        lambda _: seen.update(steps=seen["steps"] + 1))
    manager = start_physics()
    del counting
    px = omni.physx.get_physx_interface()
    px.update_transformations(True, True, False, False)
    return manager, px, seen["steps"]


class Sampler:
    def __init__(self, stage, reference: dict, start_s: float):
        self.stage, self.start_s = stage, start_s
        self.readers, self.skipped, self.reason = articulation_readers(stage)
        self.stride = max(1, int(round(JOB["physics_hz"] / 30)))
        self.times, self.poses = [0.0, start_s], [reference, body_poses(stage)]
        self.series, self.kinds = {}, {}
        self.read_joints()

    def read_joints(self) -> None:
        for root, names, kinds, read, _ in self.readers:
            for name, kind, value in zip(names, kinds, read(), strict=False):
                self.series.setdefault(f"{root}:{name}", []).append(float(value))
                self.kinds[f"{root}:{name}"] = kind

    def after_step(self, index: int, steps: int, px) -> None:
        if (index + 1) % self.stride == 0 or index == steps - 1:
            px.update_transformations(True, True, False, False)
            self.times.append(self.start_s + (index + 1) / JOB["physics_hz"])
            self.poses.append(body_poses(self.stage))
            self.read_joints()

    def tables(self, entry: dict, run: dict, corners: dict, com: dict, homed: bool) -> dict:
        body_peaks = {}
        run["bodies_drift"] = drift_table(self.times, self.poses, corners, com, peaks=body_peaks)
        rows = joint_table(self.times[1:], self.series, self.kinds, from_first_sample=homed)
        run["joints_drift"] = {"joints": rows[:50], "joints_measured": len(self.series),
                               "skipped_roots": self.skipped[:20], "skipped_count": len(self.skipped)}
        if not self.readers:
            run["joints_drift"]["reason"] = self.reason or "no articulation with joints in PhysX"
        run["physx_joints"] = [r for root, names, kinds, _, properties in self.readers
                               for r in physx_joint_rows(root, names, kinds, properties)]
        paths = list(self.poses[0])
        locked = [{**joint, "item": item["name"],
                   "parent_path": link_path(paths, item["name"], joint["parent"]),
                   "child_path": link_path(paths, item["name"], joint["child"])}
                  for item in entry["urdfs"] for joint in item.get("locked_joints") or []]
        run["locked_joints"] = locked_joint_table(self.times, self.poses, corners, locked)
        joints = {r["joint"]: [r["unit"], _order(r["max_change"])] for r in rows}
        return {"bodies": body_peaks, "joints": joints}


def rest(entry: dict, run: dict, started: float, held: bool = False, sampled: bool = False) -> dict | None:
    stage = load(entry, run, started)
    corners, com = body_geometry(stage)
    authored = body_poses(stage)
    if held:
        run["targets"] = hold_by_drive(stage, entry)
    manager, px, startup_steps = start()
    before = body_poses(stage)
    homed = held and any(j["target"] for j in run["targets"]["joints"])
    reference = before if homed else authored
    first = motion_summary(body_motion(authored, before, corners, com))
    run["startup"] = {"physics_steps": startup_steps, "max_body_drift_m": first["max_body_drift_m"],
                      "max_drift_body": first["max_drift_body"],
                      "reference": "first sample after start-up (a held home is not the CAD pose)"
                      if homed else "CAD pose as imported, before any physics step"}
    steps, walls = int(round(JOB["settle_seconds"] * JOB["physics_hz"])), []
    sampler = Sampler(stage, reference, startup_steps / JOB["physics_hz"]) if sampled else None
    for index in range(steps):
        t = time.monotonic()
        manager.step(steps=1, update_fabric=manager.is_fabric_enabled())
        walls.append(time.monotonic() - t)
        if time.monotonic() - started > LIMIT_S:
            raise TimeoutError(f"entry exceeded {LIMIT_S} s while stepping")
        if sampler:
            sampler.after_step(index, steps, px)
    peaks = sampler.tables(entry, run, corners, com, homed) if sampler else None
    px.update_transformations(True, True, False, False)
    summary = motion_summary(body_motion(reference, body_poses(stage), corners, com))
    walls_ms = np.asarray(walls) * 1000
    run.update(steps=steps, step_ms_mean=round(float(walls_ms.mean()), 4) if steps else None,
               step_ms_p95=round(float(np.percentile(walls_ms, 95)), 4) if steps else None,
               **summary, bodies_measured=len(before),
               bodies_without_collision=sum(1 for c in corners.values() if c is None),
               unstable=_order(summary["max_body_drift_m"]) > UNSTABLE_M, memory_bytes=memory())
    stop_physics()
    return peaks


def failed(run: dict, exc: Exception) -> None:
    run["error"] = f"{type(exc).__name__}: {exc}"
    run["traceback"] = traceback.format_exc()[-1500:]
    with contextlib.suppress(Exception):
        stop_physics()


def timed_repeat(entry: dict, row: dict, number: int, warmup: bool) -> dict:
    run, started = {"repeat": number, "warmup": warmup}, time.monotonic()
    try:
        rest(entry, run, started)
        if run["unstable"]:
            row["failure"] = UNSTABLE
        row["isaac_runtime_tested"] = True
    except Exception as exc:  # noqa: BLE001 - every failure is a result
        failed(run, exc)
        row["failure"] = "timeout" if isinstance(exc, TimeoutError) else run["error"]
    run["wall_s"] = round(time.monotonic() - started, 3)
    return run


def sampled_repeat(entry: dict, row: dict, number: int, held: bool, peaks: dict) -> dict:
    run = {"repeat": number, "warmup": False, "timing_excluded": True,
           "condition": "static_drive_hold" if held else "static_free",
           "purpose": "drift sampling with every moving joint held by a position drive, timing excluded"
           if held else "drift sampling: body and joint motion at rest, timing excluded"}
    started = time.monotonic()
    try:
        peaks["held" if held else "free"] = rest(entry, run, started, held, sampled=True)
        row["isaac_runtime_tested"] = True
    except Exception as exc:  # noqa: BLE001 - a failed static_drive_hold run is reported in its summary
        failed(run, exc)
        if not held:
            row["drift_error"] = run["error"]
    run["wall_s"] = round(time.monotonic() - started, 3)
    return run


def summarize(row: dict, peaks: dict, hold: bool) -> dict:
    repeats = row["repeats"]
    sampled = next((r for r in repeats if r.get("condition") == "static_free" and "error" not in r), {})
    measured = [r for r in repeats if not r["warmup"] and "error" not in r and not r.get("timing_excluded")]
    for key in ("import_s", "step_ms_mean", "step_ms_p95"):
        values = [r[key] for r in measured if r.get(key) is not None]
        row[key] = round(float(np.median(values)), 4) if values else None
    worst = max((r for r in measured if r.get("max_body_drift_m") is not None),
                key=lambda r: _order(r["max_body_drift_m"]), default=None)
    row["end_drift"] = {k: worst[k] for k in ("max_body_drift_m", "max_drift_body")} if worst else None
    largest = (sampled.get("bodies_drift") or {}).get("largest")
    if largest:
        row.update(largest, drift_basis=DRIFT_BASIS, drift_over=drift_over(sampled),
                   top_drift=[[b["body"], b["max_drift_m"]] for b in sampled["bodies_drift"]["bodies"][:5]])
        if not row["failure"] and _order(largest["max_body_drift_m"]) > UNSTABLE_M:
            row["failure"] = UNSTABLE
    else:
        keys = [k for _, *pair in LARGEST_KEYS for k in pair] + ["drift_basis", "top_drift"]
        row.update({k: worst.get(k) if worst else None for k in keys}, drift_over=END_OVER if worst else None)
    for key in ("bodies_drift", "joints_drift", "physx_joints", "locked_joints", "startup"):
        row[key] = sampled.get(key)
    row["census"] = measured[-1]["census"] if measured else None
    row["articulations"] = measured[-1]["articulations"] if measured else None
    check = dynamic_check(row["articulations"]) if measured else {"static_links": None, "failure": None,
                                                                   "warnings": []}
    row["static_links"] = check["static_links"]
    physx = row["physx_joints"] or []
    row["warnings"] = check["warnings"] + joint_warnings(physx, row["locked_joints"] or [])
    row["static_drive_hold"] = drive_hold_summary(repeats, hold, UNSTABLE_M)
    both = {"free", "held"} <= peaks.keys()
    row["static_compare"] = static_compare(peaks["free"], peaks["held"]) if both else None
    row["warnings"] += drive_hold_warnings(physx, row["static_drive_hold"], UNSTABLE_M)
    if check["failure"]:
        row["failure"] = f"{row['failure']}; {check['failure']}" if row["failure"] else check["failure"]
    return row


def bench(entry: dict) -> dict:
    row = {"name": entry["name"], "variant": entry.get("variant"), "model": entry.get("model"),
           "isaac_runtime_tested": False, "failure": None, "repeats": []}
    warmup = bool(JOB["warmup"]) and not RESULT["entries"]
    hold = bool(JOB["static_drive_hold"]) and any(item.get("drive_hold_targets") for item in entry["urdfs"])
    kinds = ["timed"] * (int(JOB["repeats"]) + warmup) + ["static_free"] + ["static_drive_hold"] * hold
    peaks = {}
    for number, kind in enumerate(kinds):
        if kind == "timed":
            run = timed_repeat(entry, row, number, warmup and number == 0)
        else:
            run = sampled_repeat(entry, row, number, kind == "static_drive_hold", peaks)
        row["repeats"].append(run)
        if (row["failure"] or "").startswith(("timeout", "RuntimeError")):
            break
    return summarize(row, peaks, hold)


scene.run(bench, "bench")
