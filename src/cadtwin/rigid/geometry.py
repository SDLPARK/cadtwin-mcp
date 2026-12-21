from __future__ import annotations

import hashlib
import json
import os
import pickle
import queue
import subprocess
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import trimesh

VISUAL_DEFAULTS = {"linear_deflection_m": 0.0002, "relative_deflection": 0.002,
                   "angular_deflection_rad": 0.35}
COACD_SEED = 0


@dataclass
class PartGeometry:
    mesh: trimesh.Trimesh | None
    solids: list[trimesh.Trimesh]
    volume_m3: float | None
    com_m: np.ndarray | None
    inertia_per_density: np.ndarray | None
    extent_m: float
    issues: list[str] = field(default_factory=list)


@dataclass
class Decomposition:
    solids: list[list[np.ndarray]]
    issues: list[str]
    records: list[dict]
    batch: int



def _read_brep(path: Path):
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape

    shape = TopoDS_Shape()
    if not BRepTools.Read_s(shape, str(path), BRep_Builder()) or shape.IsNull():
        raise ValueError(f"unreadable BREP: {path}")
    BRepTools.Clean_s(shape)
    return shape


def _faces_arrays(shape) -> tuple[np.ndarray, np.ndarray, int]:
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    vertices, faces, missing = [], [], 0
    while explorer.More():
        face = TopoDS.Face_s(explorer.Current())
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if triangulation is None:
            missing += 1
        else:
            offset = len(vertices)
            transform = location.Transformation()
            for index in range(1, triangulation.NbNodes() + 1):
                point = triangulation.Node(index).Transformed(transform)
                vertices.append((point.X(), point.Y(), point.Z()))
            for index in range(1, triangulation.NbTriangles() + 1):
                ids = list(triangulation.Triangle(index).Get())
                if face.Orientation() == TopAbs_REVERSED:
                    ids.reverse()
                faces.append([offset + k - 1 for k in ids])
        explorer.Next()
    return np.asarray(vertices, float).reshape(-1, 3), np.asarray(faces, np.int64).reshape(-1, 3), missing


def _mass_properties(shape) -> tuple[float | None, np.ndarray | None, np.ndarray | None]:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    volume = props.Mass()
    centre = props.CentreOfMass()
    matrix = props.MatrixOfInertia()
    inertia = np.array([[matrix.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)])
    if not (np.isfinite(volume) and volume > 1e-15 and np.isfinite(inertia).all()):
        return None, None, None
    eigen = np.linalg.eigvalsh(inertia)
    if eigen.min() <= 0 or eigen.max() > eigen.sum() - eigen.max() + 1e-12 * abs(eigen.max()):
        return None, None, None
    return float(volume), np.array([centre.X(), centre.Y(), centre.Z()]), inertia


def mesh_part(path: str, deflection: float, angular: float):
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    shape = _read_brep(Path(path))
    yield ("mass", *_mass_properties(shape))
    BRepMesh_IncrementalMesh(shape, deflection, False, angular, True).Perform()
    vertices, triangles, missing = _faces_arrays(shape)
    solids = []
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        solids.append(_faces_arrays(explorer.Current())[:2])
        explorer.Next()
    yield ("mesh", vertices, triangles, missing, solids)


def shape_faces(path: str) -> list:
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    explorer, faces = TopExp_Explorer(_read_brep(Path(path)), TopAbs_FACE), []
    while explorer.More():
        faces.append(explorer.Current())
        explorer.Next()
    return faces


def mesh_face(face, deflection: float, angular: float) -> tuple[np.ndarray, np.ndarray]:
    from OCP.BRepMesh import BRepMesh_IncrementalMesh

    BRepMesh_IncrementalMesh(face, deflection, False, angular, False).Perform()
    return _faces_arrays(face)[:2]


def decompose(vertices: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
    import coacd

    coacd.set_log_level("off")
    return [np.asarray(v, float) for v, _ in coacd.run_coacd(coacd.Mesh(vertices, faces), seed=COACD_SEED)]


def coacd_settings() -> dict:
    import importlib.metadata
    import inspect

    import coacd

    defaults = {name: p.default for name, p in inspect.signature(coacd.run_coacd).parameters.items()
                if p.default is not p.empty}
    return {"tool": "CoACD (Wei et al., SIGGRAPH 2022)", "version": importlib.metadata.version("coacd"),
            "parameters": {**defaults, "seed": COACD_SEED}}



def cache_dir() -> Path | None:
    value = os.environ.get("CADTWIN_COACD_CACHE")
    if value is not None:
        return Path(value) if value.strip() and value.strip().lower() != "off" else None
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "cadtwin" / "coacd"


def _key(salt: str, solid) -> str:
    digest = hashlib.sha256(salt.encode())
    for array, kind in ((solid.vertices, np.float64), (solid.faces, np.int64)):
        array = np.ascontiguousarray(array, kind)
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _load(path: Path) -> list[np.ndarray] | None:
    try:
        with np.load(path) as stored:
            return [stored[name] for name in sorted(stored.files, key=lambda n: int(n[4:]))]
    except (OSError, ValueError, KeyError):
        return None


def _save(path: Path, pieces: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(temporary, *pieces)
    os.replace(temporary, path)


class _Worker:
    def __init__(self, replies: queue.Queue | None = None):
        env = dict(os.environ)
        source = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = source + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.process = subprocess.Popen([sys.executable, "-m", "cadtwin.rigid.mesh_worker"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
                                        creationflags=flags)
        self.replies: queue.Queue = queue.Queue() if replies is None else replies
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        try:
            while True:
                self.replies.put((self, pickle.load(self.process.stdout)))
        except Exception:  # noqa: BLE001
            self.replies.put((self, ("exit", self.process.wait())))

    def ask(self, request: tuple) -> None:
        pickle.dump(request, self.process.stdin)
        self.process.stdin.flush()

    def reply(self, deadline: float) -> tuple | None:
        try:
            return self.replies.get(timeout=max(deadline - time.monotonic(), 0.0))[1]
        except queue.Empty:
            return None

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        for stream in (self.process.stdin, self.process.stdout):
            try:
                stream.close()
            except OSError:
                pass


def _stop(holder: dict) -> None:
    if holder.get("worker"):
        holder["worker"].stop()
        holder["worker"] = None


def _stack(parts: list, kind) -> np.ndarray:
    return np.vstack(parts) if parts else np.zeros((0, 3), kind)


def _trimesh(vertices: np.ndarray, triangles: np.ndarray) -> trimesh.Trimesh | None:
    return trimesh.Trimesh(vertices=vertices, faces=triangles, process=True) if len(triangles) else None


def _seconds(value: float | None, name: str, default: str) -> float:
    return float(os.environ.get(name, default)) if value is None else value


class GeometryCache:
    def __init__(self, shapes_dir: Path, linear_deflection_m: float = VISUAL_DEFAULTS["linear_deflection_m"],
                 relative_deflection: float = VISUAL_DEFAULTS["relative_deflection"],
                 angular_deflection_rad: float = VISUAL_DEFAULTS["angular_deflection_rad"],
                 part_timeout: float | None = None, face_timeout: float | None = None,
                 decompose_timeout: float | None = None, decompose_workers: int | None = None):
        self.shapes_dir = Path(shapes_dir)
        self.linear, self.relative = linear_deflection_m, relative_deflection
        self.angular = angular_deflection_rad
        self.part_timeout = _seconds(part_timeout, "CADTWIN_PART_TIMEOUT_S", "180")
        self.face_timeout = _seconds(face_timeout, "CADTWIN_FACE_TIMEOUT_S", "30")
        self.decompose_timeout = _seconds(decompose_timeout, "CADTWIN_DECOMPOSE_TIMEOUT_S", "1800")
        self.workers = max(1, decompose_workers or int(os.environ.get("CADTWIN_COACD_WORKERS", "4")))
        self.cache_dir = cache_dir()
        self._parts: dict[str, PartGeometry] = {}
        self._pieces: dict[str, Decomposition] = {}
        self.batch_seconds: list[float] = []
        self.fallbacks: dict[str, dict] = {}
        self._holder: dict = {"worker": None}
        weakref.finalize(self, _stop, self._holder)

    def settings(self) -> dict:
        return {"linear_deflection_m": self.linear, "relative_deflection": self.relative,
                "angular_deflection_rad": self.angular}

    def close(self) -> None:
        _stop(self._holder)

    def part(self, part: dict) -> PartGeometry:
        if part["part_id"] not in self._parts:
            self._parts[part["part_id"]] = self._compute(part)
        return self._parts[part["part_id"]]

    def flexible(self, part: dict, kind: str) -> dict:
        try:
            got, stopped = self._request((kind, str(self.shapes_dir / part["brep_path"])), self.part_timeout, kind)
        except ValueError as exc:
            return {"problem": f"its shape cannot be read ({str(exc).splitlines()[0]})"}
        return {"problem": f"reading its shape stopped ({stopped})"} if stopped else got[kind][0]

    def decomposition(self, part: dict) -> Decomposition:
        if part["part_id"] not in self._pieces:
            self.decompose([part])
        return self._pieces[part["part_id"]]

    def decompose(self, parts: list[dict], progress: Callable[[str], None] = lambda _: None) -> None:
        todo = {p["part_id"]: self.part(p).solids for p in parts if p["part_id"] not in self._pieces}
        if not todo:
            return
        tasks = sorted(((key, i) for key, solids in todo.items() for i in range(len(solids))),
                       key=lambda task: -len(todo[task[0]][task[1]].faces))
        total, results, replies = len(tasks), {}, queue.Queue()
        keys, hits = {}, set()
        if self.cache_dir:
            salt = json.dumps(coacd_settings(), sort_keys=True)
            for task in list(tasks):
                keys[task] = _key(salt, todo[task[0]][task[1]])
                stored = _load(self.cache_dir / f"{keys[task]}.npz")
                if stored is not None:
                    results[task] = (stored, None, 0.0, None)
                    hits.add(task)
                    tasks.remove(task)
        busy: dict[_Worker, tuple] = {}
        idle: list[_Worker] = []
        started = time.monotonic()
        try:
            while tasks or busy:
                while tasks and len(busy) < self.workers:
                    key, index = task = tasks.pop(0)
                    while idle and idle[-1].process.poll() is not None:
                        idle.pop().stop()
                    worker = idle.pop() if idle else _Worker(replies)
                    try:
                        worker.ask(("decompose", todo[key][index].vertices, todo[key][index].faces))
                        busy[worker] = (task, time.monotonic())
                    except OSError as exc:
                        worker.stop()
                        results[task] = (None, f"worker unavailable ({exc})", 0.0, None)
                if not busy:
                    continue
                deadline = min(start for _, start in busy.values()) + self.decompose_timeout
                try:
                    worker, message = replies.get(timeout=max(deadline - time.monotonic(), 0.0))
                except queue.Empty:
                    worker = message = None
                now = time.monotonic()
                if worker in busy:
                    task, start = busy.pop(worker)
                    if message[0] == "pieces":
                        results[task] = (message[1], None, *message[2:])
                        idle.append(worker)
                    else:
                        why = message[1] if message[0] == "error" else f"worker exited with code {message[1]}"
                        results[task] = (None, why, now - start, None)
                        worker.stop()
                for worker, (task, start) in list(busy.items()):
                    if now - start >= self.decompose_timeout:
                        worker.stop()
                        del busy[worker]
                        results[task] = (None, f"over {self.decompose_timeout:g} s", now - start, None)
                progress(f"convex decomposition: {len(results)}/{total} solids, {self.workers} workers")
        finally:
            for worker in idle + list(busy):
                worker.stop()
        self.batch_seconds.append(time.monotonic() - started)
        for task, key in keys.items():
            if task not in hits and results[task][0] is not None:
                _save(self.cache_dir / f"{key}.npz", results[task][0])
        for key, solids in todo.items():
            pieces, issues, records = [], [], []
            for index, solid in enumerate(solids):
                got, fallback, seconds, cpu = results[key, index]
                if got is None:
                    issues.append(f"convex decomposition of solid {index + 1} stopped ({fallback}); "
                                  "its convex hull is used")
                pieces.append([solid.vertices] if got is None else got)
                records.append({"part_id": key, "solid": index + 1, "triangles": len(solid.faces),
                                "pieces": len(pieces[-1]), "seconds": round(seconds, 3),
                                "cpu_seconds": None if cpu is None else round(cpu, 3), "fallback": fallback,
                                "cached": (key, index) in hits})
            self._pieces[key] = Decomposition(pieces, issues, records, len(self.batch_seconds) - 1)

    def _worker(self) -> _Worker:
        worker = self._holder["worker"]
        if worker is not None and worker.process.poll() is not None:
            _stop(self._holder)
        if self._holder["worker"] is None:
            self._holder["worker"] = _Worker()
        return self._holder["worker"]

    def _request(self, request: tuple, timeout: float, until: str):
        worker = self._worker()
        try:
            worker.ask(request)
        except OSError as exc:
            _stop(self._holder)
            return {}, f"worker unavailable ({exc})"
        deadline, got = time.monotonic() + timeout, {}
        while True:
            message = worker.reply(deadline)
            if message is None or message[0] == "exit":
                _stop(self._holder)
                return got, "timeout" if message is None else f"worker exited with code {message[1]}"
            if message[0] == "error":
                raise ValueError(message[1])
            got[message[0]] = message[1:]
            if message[0] == until:
                return got, None

    def _compute(self, part: dict) -> PartGeometry:
        from ..jsonio import sha256_file

        if not part.get("brep_path"):
            return PartGeometry(None, [], None, None, None, 0.0,
                                [f"no BREP for this part: {part.get('error') or 'nothing was exported'}"])
        path = self.shapes_dir / part["brep_path"]
        if sha256_file(path) != part["brep_sha256"]:
            raise ValueError(f"BREP hash mismatch: {path}")
        box = part["bbox_local_m"]
        extent = float(np.linalg.norm(np.subtract(box["max"], box["min"])))
        deflection = max(self.linear, self.relative * extent)
        issues = []
        got, stopped = self._request(("part", str(path), deflection, self.angular), self.part_timeout, "mesh")
        if stopped is None:
            vertices, triangles, missing, solid_arrays = got["mesh"]
        else:
            what = f"over {self.part_timeout:g} s" if stopped == "timeout" else stopped
            vertices, triangles, missing, skipped, count = self._mesh_by_face(str(path), deflection)
            solid_arrays = []
            self.fallbacks[part["part_id"]] = {"faces": count, "faces_skipped": skipped, "reason": what}
            issues.append(f"meshing the whole part stopped ({what}); meshed face by face, {skipped} of "
                          f"{count} faces skipped (over {self.face_timeout:g} s each)")
            if "mass" not in got:
                got, stopped = self._request(("mass", str(path)), self.face_timeout, "mass")
                if stopped:
                    issues.append(f"mass properties stopped ({stopped})")
        mesh = _trimesh(vertices, triangles)
        if missing:
            issues.append(f"{missing} faces have no triangulation")
        solids = [m for m in (_trimesh(*arrays) for arrays in solid_arrays)
                  if m is not None and len(m.vertices) >= 4]
        if not solids and mesh is not None:
            solids = [mesh]
            issues.append("no BREP solid: the whole shape is used as one collision piece")
        volume, com, inertia = got.get("mass") or (None, None, None)
        if volume is None:
            issues.append("no valid closed volume: mass cannot be computed from this part")
        return PartGeometry(mesh, solids, volume, com, inertia, extent, issues)

    def _mesh_by_face(self, path: str, deflection: float) -> tuple[np.ndarray, np.ndarray, int, int, int]:
        got, stopped = self._request(("faces", path), self.face_timeout, "faces")
        count = got["faces"][0] if not stopped else 0
        vertices, triangles, missing, skipped, offset = [], [], 0, 0, 0
        for index in range(count):
            got, stopped = self._request(("face", path, index, deflection, self.angular), self.face_timeout,
                                         "face")
            if stopped:
                skipped += 1
                continue
            face_vertices, face_triangles = got["face"]
            if not len(face_triangles):
                missing += 1
                continue
            vertices.append(face_vertices)
            triangles.append(face_triangles + offset)
            offset += len(face_vertices)
        return _stack(vertices, float), _stack(triangles, np.int64), missing, skipped, count
