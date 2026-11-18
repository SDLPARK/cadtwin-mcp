"""STEP inventory in metres: part BREPs, occurrences and world matrices."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

from ..jsonio import empty_dir, sha256_file, write_json
from ..provenance import provenance

IDENTITY = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


class SourceUnitsUnresolved(ValueError):
    code = "SOURCE_UNITS_UNRESOLVED"


def multiply(parent, local):
    if parent is None or local is None:
        return None
    return [[sum(parent[i][k] * local[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def location_matrix(location):
    try:
        if location is None:
            raise ValueError("missing location")
        transform = location.Transformation()
        matrix = [[float(transform.Value(i + 1, j + 1)) for j in range(4)] for i in range(3)]
        matrix.append([0.0, 0.0, 0.0, 1.0])
        if not all(math.isfinite(v) for row in matrix for v in row):
            raise ValueError("location contains non-finite values")
        return matrix, None
    except Exception as exc:  # noqa: BLE001 - recorded on the occurrence
        return None, f"cannot read location: {exc}"


def matrix_location(matrix):
    from OCP.gp import gp_Trsf
    from OCP.TopLoc import TopLoc_Location

    transform = gp_Trsf()
    transform.SetValues(*[v for row in matrix[:3] for v in row])
    return TopLoc_Location(transform)


def bbox(shape):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    if box.IsVoid() or box.IsOpen():
        raise ValueError("bounding box is empty or open")
    values = box.Get()
    if not all(math.isfinite(v) for v in values):
        raise ValueError("bounding box is not finite")
    return {"min": list(values[:3]), "max": list(values[3:])}


def _entry(label):
    from OCP.TCollection import TCollection_AsciiString
    from OCP.TDF import TDF_Tool

    value = TCollection_AsciiString()
    TDF_Tool.Entry_s(label, value)
    return value.ToCString()


def _name(label):
    from OCP.TDataStd import TDataStd_Name

    attribute = TDataStd_Name()
    return attribute.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), attribute) else None


def _subshapes(shape, kind):
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape

    values = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, values)
    return [values.FindKey(i) for i in range(1, values.Extent() + 1)]


def _counts(shape):
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID

    kinds = {"solids": TopAbs_SOLID, "shells": TopAbs_SHELL, "faces": TopAbs_FACE, "edges": TopAbs_EDGE}
    return {name: len(_subshapes(shape, kind)) for name, kind in kinds.items()}


def _write_brep(shape, path: Path) -> dict:
    from OCP.BRepTools import BRepTools
    from OCP.TopTools import TopTools_FormatVersion_VERSION_3

    if not BRepTools.Write_s(shape, str(path), False, False, TopTools_FormatVersion_VERSION_3):
        raise RuntimeError(f"BREP write failed: {path}")
    return {"brep_path": path.name, "brep_sha256": sha256_file(path)}


def _units(reader) -> dict:
    from OCP.STEPConstruct import STEPConstruct_UnitContext
    from OCP.StepData import StepData_Factors
    from OCP.StepRepr import StepRepr_GlobalUnitAssignedContext
    from OCP.StepShape import StepShape_ShapeRepresentation
    from OCP.TColStd import TColStd_SequenceOfAsciiString

    sequences = [TColStd_SequenceOfAsciiString() for _ in range(3)]
    reader.FileUnits(*sequences)
    names = {key: [seq.Value(i).ToCString() for i in range(1, seq.Length() + 1)]
             for key, seq in zip(("length", "angle", "solid_angle"), sequences, strict=True)}
    model = reader.StepModel()
    factors, problems = set(), []
    target = StepData_Factors()
    target.SetCascadeUnit(1000.0)
    for index in range(1, model.NbEntities() + 1):
        entity = model.Value(index)
        if not isinstance(entity, StepShape_ShapeRepresentation):
            continue
        context = entity.ContextOfItems()
        if not isinstance(context, StepRepr_GlobalUnitAssignedContext):
            accessor = getattr(context, "GlobalUnitAssignedContext", None)
            context = accessor() if accessor else None
        if context is None:
            problems.append(f"representation #{index} has no unit context")
            continue
        decoder = STEPConstruct_UnitContext()
        status = decoder.ComputeFactors(context, target)
        factor = decoder.LengthFactor()
        if status != 0 or not decoder.LengthDone() or not math.isfinite(factor) or factor <= 0:
            problems.append(f"representation #{index} length unit not decoded (status {status})")
        else:
            factors.add(factor)
    return {**names, "length_scales_m": sorted(factors), "problems": problems,
            "length_to_m": next(iter(factors)) if len(factors) == 1 and not problems else None}


def inventory_step(step_path: Path, output_dir: Path,
                   progress: Callable[[str], None] = lambda _: None) -> dict:
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_Label, TDF_LabelSequence
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

    step_path, output_dir = Path(step_path).resolve(), empty_dir(Path(output_dir).resolve())
    shape_dir = output_dir / "shapes"
    shape_dir.mkdir(parents=True, exist_ok=True)
    progress("hashing_source")
    source_sha = sha256_file(step_path)

    progress("reading_step")
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(False)
    reader.SetLayerMode(False)
    if reader.ReadFile(str(step_path)) != IFSelect_RetDone:
        raise ValueError(f"STEP read failed: {step_path}")
    units = _units(reader.Reader())
    if not units["length_scales_m"] or units["problems"]:
        raise SourceUnitsUnresolved("one or more STEP shape representations have no decodable length unit; "
                                    "geometry was not transferred")
    document = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    XCAFDoc_DocumentTool.SetLengthUnit_s(document, 1.0)
    reader.ChangeReader().SetSystemLengthUnit(1000.0)
    progress("transferring_to_metres")
    if not reader.Transfer(document):
        raise ValueError("STEP transfer into XDE failed")
    tool = XCAFDoc_DocumentTool.ShapeTool_s(document.Main())
    roots = TDF_LabelSequence()
    tool.GetFreeShapes(roots)
    if roots.Length() == 0:
        raise ValueError("STEP contains no free shapes")

    parts: dict[str, dict] = {}
    occurrences: list[dict] = []
    errors: list[dict] = []
    leaf_shapes = {}
    limitations = ["STEP carries no native CAD mates or design intent; none are inferred."]
    if units["length_to_m"] is None:
        limitations.append("Representations use more than one length unit; each was converted separately.")

    def visit(label, parent_id, parent_world, path, names, products, ancestors):
        entry = _entry(label)
        path = [*path, entry]
        occurrence_id = "occ:" + "/".join(path)
        definition = label
        if XCAFDoc_ShapeTool.IsReference_s(label):
            definition = TDF_Label()
            if not XCAFDoc_ShapeTool.GetReferredShape_s(label, definition):
                message = f"broken referred shape at {entry}"
                occurrences.append({"occurrence_id": occurrence_id, "parent_id": parent_id, "part_id": None,
                                    "name": _name(label), "product_name": None, "instance_name": _name(label),
                                    "names_path": [*names, _name(label)], "product_path": [*products, None],
                                    "is_assembly": False, "local_matrix": None, "world_matrix": None,
                                    "bbox_world_m": None, "error": message})
                errors.append({"code": "broken_reference", "occurrence_id": occurrence_id,
                               "message": message})
                return
        definition_entry = _entry(definition)
        part_id = "part:" + definition_entry
        assembly = XCAFDoc_ShapeTool.IsAssembly_s(definition)
        local, pose_error = location_matrix(XCAFDoc_ShapeTool.GetLocation_s(label))
        world = multiply(parent_world, local)
        if definition_entry in ancestors:
            world, pose_error = None, f"cyclic assembly reference at {entry}"
        elif world is None and pose_error is None:
            pose_error = "parent world location is unavailable"
        if part_id not in parts:
            part = {"part_id": part_id, "name": _name(definition), "is_assembly": assembly, "brep_path": None,
                    "brep_sha256": None, "bbox_local_m": None, "counts": None, "error": None}
            parts[part_id] = part
            if not assembly:
                try:
                    shape = XCAFDoc_ShapeTool.GetShape_s(definition)
                    if shape.IsNull():
                        raise ValueError("null definition shape")
                    shape = shape.Located(TopLoc_Location())
                    leaf_shapes[part_id] = shape
                    part.update(_write_brep(shape, shape_dir / f"{definition_entry.replace(':', '_')}.brep"))
                    part["counts"] = _counts(shape)
                    part["bbox_local_m"] = bbox(shape)
                except Exception as exc:  # noqa: BLE001 - recorded, the part is unusable
                    part["error"] = str(exc)
                    errors.append({"code": "part_geometry", "part_id": part_id, "message": str(exc)})
        instance_name = _name(label)
        product = parts[part_id]["name"]
        name = instance_name if instance_name and not instance_name.startswith("=>[") else product
        occurrence = {"occurrence_id": occurrence_id, "parent_id": parent_id, "part_id": part_id,
                      "name": name, "product_name": product, "instance_name": instance_name,
                      "names_path": [*names, name], "product_path": [*products, product],
                      "is_assembly": assembly, "local_matrix": local,
                      "world_matrix": world, "bbox_world_m": None, "error": pose_error}
        occurrences.append(occurrence)
        if pose_error:
            errors.append({"code": "occurrence_pose", "occurrence_id": occurrence_id, "message": pose_error})
            if world is None and definition_entry in ancestors:
                return
        if assembly:
            components = TDF_LabelSequence()
            XCAFDoc_ShapeTool.GetComponents_s(definition, components, False)
            for index in range(1, components.Length() + 1):
                visit(components.Value(index), occurrence_id, world, path, [*names, name],
                      [*products, product], {*ancestors, definition_entry})
        elif part_id in leaf_shapes and world is not None:
            try:
                occurrence["bbox_world_m"] = bbox(leaf_shapes[part_id].Moved(matrix_location(world)))
            except Exception as exc:  # noqa: BLE001
                occurrence["error"] = f"cannot compute world bounds: {exc}"
                errors.append({"code": "occurrence_bounds", "occurrence_id": occurrence_id,
                               "message": occurrence["error"]})
        elif parts[part_id]["error"]:
            occurrence["error"] = occurrence["error"] or parts[part_id]["error"]

    progress("walking_assembly")
    for index in range(1, roots.Length() + 1):
        visit(roots.Value(index), None, IDENTITY, [], [], [], set())

    by_id = {o["occurrence_id"]: o for o in occurrences}
    incomplete = set()
    for occurrence in reversed(occurrences):
        if occurrence["occurrence_id"] in incomplete:
            occurrence["bbox_world_m"] = None
        parent = by_id.get(occurrence["parent_id"])
        box = occurrence["bbox_world_m"]
        if parent is None:
            continue
        if box is None:
            incomplete.add(parent["occurrence_id"])
        elif parent["occurrence_id"] not in incomplete:
            current = parent["bbox_world_m"]
            parent["bbox_world_m"] = box if current is None else {
                "min": [min(a, b) for a, b in zip(current["min"], box["min"], strict=True)],
                "max": [max(a, b) for a, b in zip(current["max"], box["max"], strict=True)]}

    has_assembly = any(o["is_assembly"] for o in occurrences)
    split = 0
    if not has_assembly:
        for occurrence in list(occurrences):
            shape = leaf_shapes.get(occurrence["part_id"])
            solids = _subshapes(shape, TopAbs_SOLID) if shape is not None else []
            if len(solids) < 2:
                continue
            occurrence.update(is_assembly=True, split_into_solids=len(solids))
            for index, solid in enumerate(solids, 1):
                part_id = f"{occurrence['part_id']}#solid:{index}"
                part = {"part_id": part_id, "name": "solid", "is_assembly": False, "error": None,
                        **_write_brep(solid, shape_dir / (part_id.replace(":", "_").replace("#", "_")
                                                          + ".brep")),
                        "counts": _counts(solid), "bbox_local_m": bbox(solid)}
                parts[part_id] = part
                world = occurrence["world_matrix"]
                occurrences.append({
                    "occurrence_id": f"{occurrence['occurrence_id']}/solid:{index}",
                    "parent_id": occurrence["occurrence_id"], "part_id": part_id, "name": "solid",
                    "product_name": "solid", "instance_name": None,
                    "names_path": [*occurrence["names_path"], "solid"],
                    "product_path": [*occurrence["product_path"], "solid"], "is_assembly": False,
                    "local_matrix": IDENTITY, "world_matrix": world, "error": occurrence["error"],
                    "bbox_world_m": bbox(solid.Moved(matrix_location(world))) if world else None})
                split += 1
        limitations.append("No assembly structure: multi-solid products were split into one leaf per solid; "
                           "these are geometric pieces, not recovered parts.")

    leaves = [o for o in occurrences if not o["is_assembly"]]
    summary = {"structure": "assembly" if has_assembly else "flat_or_merged",
               "part_definitions": len(parts), "leaf_part_definitions": len(leaf_shapes),
               "occurrences": len(occurrences), "leaf_occurrences": len(leaves), "split_solid_leaves": split,
               "max_depth": max((len(o["names_path"]) for o in occurrences), default=0),
               "errors": len(errors), "length_to_m": units["length_to_m"]}
    inventory = {"schema": "inventory.v1", "source": {"path": str(step_path), "sha256": source_sha,
                                                      "units": units},
                 "unit": "m", "matrix_convention": "4x4 rows, column vectors, world = parent_world @ local",
                 "part_frame": "BREP stored with identity location; apply the occurrence world_matrix once",
                 "parts": list(parts.values()), "occurrences": occurrences,
                 "summary": summary, "errors": errors, "limitations": limitations,
                 "provenance": provenance({"step": step_path})}
    progress("writing_inventory")
    path = write_json(output_dir / "inventory.json", inventory)
    return {"inventory_path": str(path), "inventory_sha256": sha256_file(path), "summary": summary}


def run_job(params: dict, progress: Callable[[str], None]) -> dict:
    step = Path(params["step_path"])
    if step.suffix.lower() not in {".step", ".stp"} or not step.is_file():
        raise ValueError(f"step_path must be an existing .step/.stp file: {step}")
    return inventory_step(step, Path(params["output_dir"]), progress)
