"""Shared start of the Isaac Sim bench script."""

import argparse
import json
import os
import time
import traceback
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--job", required=True)
parser.add_argument("--out", required=True)
args, _ = parser.parse_known_args()
JOB_PATH = Path(args.job).resolve()
ROOT = JOB_PATH.parent
JOB = json.loads(JOB_PATH.read_text(encoding="utf-8"))
OUT = Path(args.out).resolve()
OUT.mkdir(parents=True, exist_ok=True)
STARTED = time.monotonic()
SETTINGS = ("physics_hz", "settle_seconds", "repeats", "importer", "drive", "visuals", "static_drive_hold",
            "drive_hold_gains")
RESULT = {"schema": "isaac_result.v1", "job": JOB.get("name"), "mode": JOB["mode"],
          "isaac_runtime_tested": False, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
          "settings": {k: JOB[k] for k in SETTINGS if k in JOB}, "assumptions": JOB.get("assumptions", []),
          "entries": []}


def save():
    RESULT["wall_seconds"] = round(time.monotonic() - STARTED, 2)
    (OUT / "isaac_result.json").write_text(json.dumps(RESULT, indent=1, default=str), encoding="utf-8")


def memory():
    try:
        status = Path("/proc/self/status").read_text()
        return {k: int(line.split()[1]) * 1024 for line in status.splitlines()
                for k in ("VmRSS", "VmHWM") if line.startswith(k + ":")}
    except OSError:
        return {}


save()
from isaacsim import SimulationApp  # noqa: E402

APP = SimulationApp({"headless": True})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics  # noqa: E402

manager = omni.kit.app.get_app().get_extension_manager()
RESULT["isaac"] = {"app_version": carb.settings.get_settings().get("/app/version"),
                   "physx_extension": manager.get_enabled_extension_id("omni.physx"),
                   "importer_extension": manager.get_enabled_extension_id("isaacsim.asset.importer.urdf"),
                   "physics_device": "cpu"}
save()


def gf_matrix(rows):
    return Gf.Matrix4d(*np.asarray(rows, float).T.reshape(-1).tolist())


def import_urdf(urdf: Path, usd_dir: Path, fixed_base: bool) -> Path:
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    usd_dir.mkdir(parents=True, exist_ok=True)
    options = {"merge_fixed_joints": False, "merge_mesh": False, "collision_from_visuals": False,
               "allow_self_collision": False, "debug_mode": False, **(JOB.get("importer") or {})}
    config = URDFImporterConfig(urdf_path=str(urdf), usd_path=str(usd_dir), fix_base=fixed_base, **options)
    returned = Path(str(URDFImporter(config).import_urdf()))
    for candidate in (returned, usd_dir / returned, Path.cwd() / returned):
        if candidate.is_file():
            return candidate.resolve()
    found = sorted(usd_dir.rglob("*.usd*"), key=lambda p: len(p.parts))
    if not found:
        raise RuntimeError(f"importer returned {returned} and wrote no USD for {urdf}")
    return found[0].resolve()


def choose_variant(names: list) -> str | None:
    for preferred in ("physx", "physics"):
        if preferred in names:
            return preferred
    others = [name for name in names if name != "none"]
    return others[0] if others else (names[0] if names else None)


def compose(entry: dict, tag: str = "") -> tuple[Path, float, dict]:
    usd_dir = OUT / "usd" / entry["name"] / tag
    items = list(entry["urdfs"])
    imported, seconds, chosen = [], 0.0, {}
    for item in items:
        started = time.monotonic()
        usd = import_urdf(ROOT / item["urdf"], usd_dir / item["name"], item["fixed_base"])
        seconds += time.monotonic() - started
        imported.append((item, usd))
    stage = Usd.Stage.CreateNew(str(usd_dir / "scene.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    for item, usd in imported:
        prim = UsdGeom.Xform.Define(stage, f"/World/{item['name']}").GetPrim()
        prim.GetReferences().AddReference(str(usd))
        if "Physics" in prim.GetVariantSets().GetNames():
            variants = prim.GetVariantSets().GetVariantSet("Physics")
            names = variants.GetVariantNames()
            variants.SetVariantSelection(choose_variant(list(names)))
            chosen[item["name"]] = [list(names), variants.GetVariantSelection()]
        else:
            chosen[item["name"]] = [[], None]
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTransformOp().Set(gf_matrix(item.get("pose_m") or np.eye(4)))
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    physx = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physx.CreateEnableGPUDynamicsAttr(False)
    physx.CreateBroadphaseTypeAttr("MBP")
    physx.CreateTimeStepsPerSecondAttr(int(JOB["physics_hz"]))
    stage.GetRootLayer().Save()
    return usd_dir / "scene.usda", seconds, chosen


def census(stage) -> dict:
    counts = {"rigid_bodies": 0, "joints": 0, "articulation_roots": 0, "collision_prims": 0, "mesh_faces": 0}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        counts["rigid_bodies"] += prim.HasAPI(UsdPhysics.RigidBodyAPI)
        counts["joints"] += prim.IsA(UsdPhysics.Joint)
        counts["articulation_roots"] += prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        counts["collision_prims"] += prim.HasAPI(UsdPhysics.CollisionAPI)
        if prim.IsA(UsdGeom.Mesh):
            counts["mesh_faces"] += len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get() or [])
    return counts


def start_physics():
    from isaacsim.core.experimental.utils import app as app_utils
    from isaacsim.core.simulation_manager import SimulationManager
    from omni.kit.loop import _loop as omni_loop

    loop = omni_loop.acquire_loop_interface()
    loop.set_manual_step_size(1.0 / JOB["physics_hz"])
    loop.set_manual_mode(True)
    SimulationManager.set_device("cpu")
    omni.timeline.get_timeline_interface().set_auto_update(True)
    app_utils.play()
    SimulationManager.initialize_physics()
    for _ in range(5):
        APP.update()
    return SimulationManager


def stop_physics():
    omni.timeline.get_timeline_interface().stop()
    for _ in range(3):
        APP.update()


def open_scene(path: Path):
    context = omni.usd.get_context()
    context.open_stage(str(path))
    for _ in range(20):
        APP.update()
    carb.settings.get_settings().set("/physics/updateToUsd", True)
    return context.get_stage()


def run(entry_function, mode: str) -> None:
    try:
        if JOB["mode"] != mode:
            raise ValueError(f"this script runs {mode} jobs, not {JOB['mode']}")
        for entry in JOB["entries"]:
            RESULT["entries"].append(entry_function(entry))
            RESULT["isaac_runtime_tested"] = any(e["isaac_runtime_tested"] for e in RESULT["entries"])
            save()
    except Exception as exc:  # noqa: BLE001
        RESULT["fatal"] = f"{type(exc).__name__}: {exc}"
        RESULT["traceback"] = traceback.format_exc()[-3000:]
    finally:
        save()
        print("CADTWIN_RESULT", OUT / "isaac_result.json", flush=True)
        if os.environ.get("CADTWIN_KEEP_APP") != "1":
            APP.close()
