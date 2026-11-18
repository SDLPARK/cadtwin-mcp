"""URDF writing and mass-property aggregation (parallel-axis theorem)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

NO_LIMIT_VELOCITY = 1000.0


def numbers(values) -> str:
    return " ".join(f"{float(v):.12g}" for v in values)


def combine_inertials(rows: list[tuple[float, np.ndarray, np.ndarray]]):
    rows = [row for row in rows if row[0] > 0]
    if not rows:
        return None
    mass = sum(m for m, _, _ in rows)
    centre = sum(m * c for m, c, _ in rows) / mass
    tensor = np.zeros((3, 3))
    for m, c, inertia in rows:
        delta = c - centre
        tensor += inertia + m * (np.dot(delta, delta) * np.eye(3) - np.outer(delta, delta))
    return mass, centre, tensor


def box_inertia(mass: float, size) -> np.ndarray:
    x, y, z = np.maximum(np.asarray(size, float), 1e-6)
    return np.diag([mass / 12 * (y * y + z * z), mass / 12 * (x * x + z * z), mass / 12 * (x * x + y * y)])


def valid_inertia(tensor: np.ndarray) -> bool:
    eigen = np.linalg.eigvalsh(tensor)
    return bool(eigen.min() > 0 and eigen.max() <= eigen.sum() - eigen.max() + 1e-9 * eigen.max())


def locked_pending(joint: dict) -> bool:
    limits = joint.get("limits") or {}
    return joint["type"] in ("revolute", "prismatic") and None in (limits.get("lower"), limits.get("upper"))


def write_urdf(path: Path, robot: str, links: list[dict], joints: list[dict]) -> Path:
    root = ET.Element("robot", name=robot)
    for link in links:
        element = ET.SubElement(root, "link", name=link["name"])
        inertial = ET.SubElement(element, "inertial")
        ET.SubElement(inertial, "origin", xyz=numbers(link["com"]), rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=f"{link['mass']:.12g}")
        tensor = link["inertia"]
        ET.SubElement(inertial, "inertia", **{key: f"{tensor[i][j]:.12g}" for key, i, j in (
            ("ixx", 0, 0), ("ixy", 0, 1), ("ixz", 0, 2), ("iyy", 1, 1), ("iyz", 1, 2), ("izz", 2, 2))})
        if link.get("visual"):
            visual = ET.SubElement(element, "visual")
            ET.SubElement(visual, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename=link["visual"])
            material = ET.SubElement(visual, "material", name=f"{link['name']}_color")
            ET.SubElement(material, "color", rgba=numbers(link.get("rgba", (0.65, 0.7, 0.75, 1))))
        for filename in link.get("collisions", []):
            collision = ET.SubElement(element, "collision")
            ET.SubElement(collision, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(ET.SubElement(collision, "geometry"), "mesh", filename=filename)
    for joint in joints:
        kind = "fixed" if locked_pending(joint) else joint["type"]
        element = ET.SubElement(root, "joint", name=joint["name"], type=kind)
        ET.SubElement(element, "origin", xyz=numbers(joint["xyz"]), rpy="0 0 0")
        ET.SubElement(element, "parent", link=joint["parent"])
        ET.SubElement(element, "child", link=joint["child"])
        if kind != "fixed":
            ET.SubElement(element, "axis", xyz=numbers(joint["axis"]))
        if kind in ("revolute", "prismatic", "continuous"):
            limits = joint.get("limits") or {}
            values = {"effort": 0 if limits.get("effort") is None else limits["effort"],
                      "velocity": NO_LIMIT_VELOCITY if limits.get("velocity") is None else limits["velocity"]}
            if kind != "continuous":
                values.update(lower=limits["lower"], upper=limits["upper"])
            ET.SubElement(element, "limit", **{k: f"{float(v):.12g}" for k, v in values.items()})
            if joint.get("mimic"):  # the joint always stands at multiplier * the leader + offset
                ET.SubElement(element, "mimic", joint=joint["mimic"]["joint"],
                              multiplier=f"{joint['mimic']['multiplier']:.12g}", offset=f"{joint['mimic']['offset']:.12g}")
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path
