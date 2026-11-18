"""Truth functional-space probes on the collisions of any URDF."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from cadtwin.jsonio import read_json
from cadtwin.rigid import collision, spaces
from cadtwin.rigid.build import turned_spec
from cadtwin.rigid.select import Index

from .grouping import resolve


def _origin(element) -> np.ndarray:
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, 3] = [float(v) for v in element.get("xyz", "0 0 0").split()]
        rpy = [float(v) for v in element.get("rpy", "0 0 0").split()]
        matrix[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    return matrix


def _geometry(element, urdf: Path) -> trimesh.Trimesh:
    geometry = element.find("geometry")
    if geometry is None or len(geometry) == 0:
        raise ValueError("collision without geometry")
    shape = geometry[0]
    if shape.tag == "box":
        return trimesh.creation.box([float(v) for v in shape.get("size").split()])
    if shape.tag == "cylinder":
        return trimesh.creation.cylinder(float(shape.get("radius")), float(shape.get("length")), sections=32)
    if shape.tag == "sphere":
        return trimesh.creation.icosphere(3, float(shape.get("radius")))
    if shape.tag == "mesh":
        filename = shape.get("filename", "")
        if filename.startswith("package://") or filename.startswith("file://"):
            filename = filename.split("://", 1)[1]
            if "/" in filename and not (urdf.parent / filename).exists():
                filename = filename.split("/", 1)[1]
        path = Path(filename) if Path(filename).is_absolute() else urdf.parent / filename
        if not path.is_file():
            raise ValueError(f"mesh file not found: {shape.get('filename')}")
        mesh = trimesh.load_mesh(path, force="mesh")
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            raise ValueError(f"mesh could not be read: {shape.get('filename')}")
        if shape.get("scale"):
            mesh.apply_scale([float(v) for v in shape.get("scale").split()])
        return mesh
    raise ValueError(f"unsupported collision geometry <{shape.tag}>")


def load_collisions(urdf_path: Path) -> tuple[list[tuple[str, trimesh.Trimesh]], list[str]]:
    urdf_path = Path(urdf_path)
    root = ET.parse(urdf_path).getroot()
    links = {link.get("name"): link for link in root.findall("link")}
    parent = {}
    for joint in root.findall("joint"):
        parent[joint.find("child").get("link")] = (joint.find("parent").get("link"),
                                                   _origin(joint.find("origin")))
    poses: dict[str, np.ndarray] = {}

    def pose(name: str, seen=()) -> np.ndarray:
        if name in poses:
            return poses[name]
        if name in seen:
            raise ValueError("joint loop")
        if name not in parent:
            poses[name] = np.eye(4)
        else:
            up, origin = parent[name]
            poses[name] = pose(up, (*seen, name)) @ origin
        return poses[name]

    found, problems = [], []
    for name, link in links.items():
        for element in link.findall("collision"):
            try:
                mesh = _geometry(element, urdf_path)
                mesh.apply_transform(pose(name) @ _origin(element.find("origin")))
                found.append((name, mesh))
            except (ValueError, OSError) as exc:
                problems.append(f"{urdf_path.name}/{name}: {exc}")
    return found, problems


def package_rotation(urdf_paths: list[Path]) -> np.ndarray:
    found = []
    for path in urdf_paths:
        scene = Path(path).with_name("scene.json")
        up = read_json(scene).get("up_axis") if scene.is_file() else None
        found.append(np.asarray(up["rotation"] if up else np.eye(4), float)[:3, :3])
    if any(not np.array_equal(found[0], rotation) for rotation in found):
        raise ValueError("the URDF files come from packages with different up axes")
    return found[0]


def check_urdf_spaces(urdf_paths: list[Path], truth_doc: dict, inventory: dict,
                      grouping_doc: dict | None = None) -> dict:
    rotation = package_rotation(urdf_paths)
    index = Index(inventory)
    truth = resolve(truth_doc, index)
    links_of_leaf: dict[str, str] = {}
    if grouping_doc is not None:
        links_of_leaf = resolve(grouping_doc, index).leaf_body()
    meshes, problems = [], []
    for path in urdf_paths:
        found, issues = load_collisions(Path(path))
        meshes += found
        problems += issues
    result = {"urdf_files": [str(p) for p in urdf_paths], "collision_meshes": len(meshes),
              "problems": problems,
              "relevance": "grouping_links" if grouping_doc is not None else "all_links", "spaces": []}
    if not truth.spaces:
        result["status"] = "no_truth_spaces"
        return result
    if not meshes:
        result["status"] = "not_applied"
        result["reason"] = "no readable collision geometry"
        return result
    boxes = [box for leaf in index.leaves if (box := index.occurrences[leaf]["bbox_world_m"])]
    ends = np.array([np.min([b["min"] for b in boxes], 0), np.max([b["max"] for b in boxes], 0)]) @ rotation.T
    cad_low, cad_high = ends.min(0), ends.max(0)
    urdf_low = np.min([m.bounds[0] for _, m in meshes], 0)
    urdf_high = np.max([m.bounds[1] for _, m in meshes], 0)
    cad_size, urdf_size = np.linalg.norm(cad_high - cad_low), np.linalg.norm(urdf_high - urdf_low)
    ratio = urdf_size / cad_size if cad_size else np.inf
    offset = np.linalg.norm((urdf_low + urdf_high) / 2 - (cad_low + cad_high) / 2) / max(cad_size, 1e-12)
    result["frame_check"] = {"size_ratio": float(ratio), "centre_offset_fraction": float(offset)}
    if not 0.5 <= ratio <= 2.0:
        result.update(status="not_applied",
                      reason=f"unit mismatch: URDF extent is {ratio:.4g} x the CAD extent")
        return result
    if offset > 0.25:
        result.update(status="not_applied",
                      reason=f"origin mismatch: centres differ by {offset:.2f} of the CAD size")
        return result
    pieces = []
    for link, mesh in meshes:
        leaves = {leaf for leaf, body in links_of_leaf.items() if body == link} if grouping_doc is not None \
            else set(index.leaves)
        hull = collision.hull(mesh.vertices)
        if hull is None:
            problems.append(f"{link}: degenerate collision element skipped")
        else:
            pieces.append((leaves, hull))
    result["note"] = ("each URDF collision element is tested as its convex hull (a convex-hull "
                      "approximation; a simulator using triangle meshes for static bodies could keep concave "
                      "openings)")
    result["spaces"] = [spaces.check(turned_spec(space, rotation), pieces) for space in truth.spaces]
    result["status"] = "applied"
    result["void_blocked"] = sum(s["blocked"] for s in result["spaces"] if s["kind"] == "void")
    result["support_unsupported"] = sum(s["unsupported"] for s in result["spaces"] if s["kind"] == "support")
    return result
