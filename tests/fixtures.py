"""Synthetic STEP models: a nested assembly and the hinged box."""

from __future__ import annotations

import math
from pathlib import Path


def _writer_parts():
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    XCAFDoc_DocumentTool.SetLengthUnit_s(doc, 0.001)

    def name(label, text):
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(text))
        return label

    return doc, tool, name


def _write(doc, path: Path, unit: str) -> Path:
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_AsIs

    writer = STEPCAFControl_Writer()
    Interface_Static.SetCVal_s("write.step.unit", unit)
    try:
        assert writer.Transfer(doc, STEPControl_AsIs)
        assert writer.Write(str(path)) == IFSelect_RetDone
    finally:
        Interface_Static.SetCVal_s("write.step.unit", "MM")
    return path


def _translation(x, y, z, rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1))):
    from OCP.gp import gp_Trsf
    from OCP.TopLoc import TopLoc_Location

    transform = gp_Trsf()
    moved = [sum(row[k] * v for k, v in enumerate((x, y, z))) for row in rotation]
    transform.SetValues(*[float(v) for row, t in zip(rotation, moved, strict=True) for v in (*row, t)])
    return TopLoc_Location(transform)


def write_fixture(path: Path, *, assembly=True, unit="MM", solids=1, repeat_nested=False, located_root=False):
    from OCP.BRep import BRep_Builder
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS_Compound

    doc, tool, name = _writer_parts()
    if assembly:
        shared = name(tool.AddShape(BRepPrimAPI_MakeBox(10, 20, 30).Shape(), False), "duplicate name")
        other = name(tool.AddShape(BRepPrimAPI_MakeBox(40, 10, 10).Shape(), False), "duplicate name")
        nested = name(tool.NewShape(), "nested")
        tool.AddComponent(nested, shared, _translation(100, 0, 0))
        tool.AddComponent(nested, shared, _translation(0, 200, 0))
        root = name(tool.NewShape(), "root")
        pose = gp_Trsf()
        pose.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(0, 0, 1)), math.pi / 2)
        pose.SetTranslationPart(gp_Vec(1000, 2000, 0))
        tool.AddComponent(root, nested, TopLoc_Location(pose))
        if repeat_nested:
            tool.AddComponent(root, nested, _translation(3000, 0, 0))
        tool.AddComponent(root, other, TopLoc_Location())
        tool.UpdateAssemblies()
    else:
        if solids == 1:
            shape = BRepPrimAPI_MakeBox(25.4, 50.8, 76.2).Shape()
        else:
            shape = TopoDS_Compound()
            builder = BRep_Builder()
            builder.MakeCompound(shape)
            for index in range(solids):
                builder.Add(shape, BRepPrimAPI_MakeBox(gp_Pnt(index * 100, 0, 0), 25.4, 50.8, 76.2).Shape())
        if located_root:
            shape = shape.Moved(_translation(1000, 2000, 3000))
        name(tool.AddShape(shape, False), "flat")
    return _write(doc, path, unit)


def write_hinged_box(path: Path, unit: str = "MM", open_shell_lid: bool = False, sketch: bool = False,
                     up: str = "+Z") -> Path:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    from cadtwin.rigid.contract import UP_ROTATIONS

    turn = UP_ROTATIONS[up].T.tolist()
    doc, tool, name = _writer_parts()
    plate = BRepPrimAPI_MakeBox(100, 80, 20).Shape()
    pocket = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(50, 40, 5), gp_Dir(0, 0, 1)), 15, 20).Shape()
    base = name(tool.AddShape(BRepAlgoAPI_Cut(plate, pocket).Shape(), False), "BASE_PLATE")
    lid_shape = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 20), 100, 80, 5).Shape()
    if open_shell_lid:
        explorer = TopExp_Explorer(lid_shape, TopAbs_FACE)
        lid_shape = explorer.Current()
    lid = name(tool.AddShape(lid_shape, False), "LID")
    pin_axis = gp_Ax2(gp_Pnt(0, 80, 25), gp_Dir(1, 0, 0))
    pin = name(tool.AddShape(BRepPrimAPI_MakeCylinder(pin_axis, 3, 100).Shape(), False), "HINGE_PIN")
    screw = name(tool.AddShape(BRepPrimAPI_MakeCylinder(1.5, 8).Shape(), False), "ISO 4762 M3x8")
    sample_axis = gp_Ax2(gp_Pnt(50, 40, 5), gp_Dir(0, 0, 1))
    sample = name(tool.AddShape(BRepPrimAPI_MakeCylinder(sample_axis, 14, 10).Shape(), False), "SAMPLE")
    lid_assy = name(tool.NewShape(), "LID_ASSY")
    tool.AddComponent(lid_assy, lid, _translation(0, 0, 0))
    tool.AddComponent(lid_assy, pin, _translation(0, 0, 0))
    root = name(tool.NewShape(), "HINGED_BOX")
    tool.AddComponent(root, base, _translation(0, 0, 0, turn))
    tool.AddComponent(root, lid_assy, _translation(0, 0, 0, turn))
    for x, y in ((8, 8), (92, 8), (8, 72), (92, 72)):
        tool.AddComponent(root, screw, _translation(x, y, 12, turn))
    tool.AddComponent(root, sample, _translation(0, 0, 0, turn))
    if sketch:
        from OCP.BRep import BRep_Builder
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
        from OCP.TopoDS import TopoDS_Compound

        curves, builder = TopoDS_Compound(), BRep_Builder()
        builder.MakeCompound(curves)
        for start, end in (((0, 0, 30), (100, 0, 30)), ((100, 0, 30), (100, 80, 30))):
            builder.Add(curves, BRepBuilderAPI_MakeEdge(gp_Pnt(*start), gp_Pnt(*end)).Edge())
        tool.AddComponent(root, name(tool.AddShape(curves, False), "SKETCH"), _translation(0, 0, 0, turn))
    tool.UpdateAssemblies()
    return _write(doc, path, unit)


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1] if len(sys.argv) > 1 else "hinged_box.step")
    target.parent.mkdir(parents=True, exist_ok=True)
    print(write_hinged_box(target, unit=sys.argv[2] if len(sys.argv) > 2 else "MM"))
