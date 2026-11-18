"""STEP inventory on real OCP-written fixtures."""

import re
from pathlib import Path
from unittest.mock import patch

import pytest
from fixtures import write_fixture, write_hinged_box

from cadtwin.jsonio import read_json, sha256_file
from cadtwin.rigid.inventory import SourceUnitsUnresolved, inventory_step, location_matrix


def inventory(tmp_path, transform=None, **fixture):
    source = write_fixture(tmp_path / "source.step", **fixture)
    if transform:
        source.write_text(transform(source.read_text()), encoding="utf-8")
    result = inventory_step(source, tmp_path / "out")
    return read_json(result["inventory_path"])


def leaves(data):
    return [o for o in data["occurrences"] if not o["is_assembly"]]


def positions(items):
    return sorted(tuple(round(o["world_matrix"][i][3], 5) for i in range(3)) for o in items)


def test_nested_shared_definition_and_duplicate_names(tmp_path):
    data = inventory(tmp_path)
    parts = [p for p in data["parts"] if p["brep_path"]]
    assert len(leaves(data)) == 3 and len(parts) == 2
    assert len({p["name"] for p in parts}) == 1
    shared_id = next(p["part_id"] for p in parts if abs(p["bbox_local_m"]["max"][2] - 0.03) < 1e-6)
    shared = [o for o in leaves(data) if o["part_id"] == shared_id]
    assert positions(shared) == [(0.8, 2.0, 0.0), (1.0, 2.1, 0.0)]
    bounds = sorted(tuple(round(v, 5) for v in o["bbox_world_m"]["min"]) for o in shared)
    assert bounds == [(0.78, 2.0, 0.0), (0.98, 2.1, 0.0)]
    for part in parts:
        brep = tmp_path / "out" / "shapes" / part["brep_path"]
        assert sha256_file(brep) == part["brep_sha256"]
        assert "\nTriangulations 0\n" in brep.read_text()
    assert data["provenance"]["inputs"]["step"]["sha256"] == data["source"]["sha256"]


def test_names_path_records_the_assembly_route(tmp_path):
    data = inventory(tmp_path)
    nested = [o for o in leaves(data) if o["names_path"][:2] == ["root", "nested"]]
    assert len(nested) == 2


@pytest.mark.parametrize("unit,name,factor", [("MM", "millimetre", 0.001), ("INCH", "INCH", 0.0254)])
def test_mm_and_inch_normalize_to_metres(tmp_path, unit, name, factor):
    data = inventory(tmp_path, assembly=False, unit=unit)
    assert data["unit"] == "m"
    assert name in data["source"]["units"]["length"]
    assert data["source"]["units"]["length_to_m"] == factor
    assert data["parts"][0]["bbox_local_m"]["max"] == pytest.approx([0.0254, 0.0508, 0.0762], abs=1e-6)


@pytest.mark.parametrize("solids", [1, 3])
def test_flat_multisolid_file_splits_into_solid_leaves(tmp_path, solids):
    data = inventory(tmp_path, assembly=False, solids=solids)
    assert data["summary"]["structure"] == "flat_or_merged"
    found = leaves(data)
    assert len(found) == solids
    if solids > 1:
        assert [o["names_path"] for o in found] == [["flat", "solid"]] * solids
        assert data["summary"]["split_solid_leaves"] == solids
        xs = [round(o["bbox_world_m"]["min"][0], 4) for o in found]
        assert xs == [0.0, 0.1, 0.2]
        assert any("one leaf per solid" in text for text in data["limitations"])


def test_missing_pose_stays_null_with_error():
    matrix, error = location_matrix(None)
    assert matrix is None and "location" in error


def test_repeated_subassembly_paths_stay_unique(tmp_path):
    data = inventory(tmp_path, repeat_nested=True)
    assert len(leaves(data)) == 5
    assert len({o["occurrence_id"] for o in leaves(data)}) == 5
    assert {(3.1, 0.0, 0.0), (3.0, 0.2, 0.0)} <= set(positions(leaves(data)))


def test_inch_assembly_translation_is_normalized(tmp_path):
    data = inventory(tmp_path, unit="INCH")
    assert positions(leaves(data)) == [(0.0, 0.0, 0.0), (0.8, 2.0, 0.0), (1.0, 2.1, 0.0)]


def test_located_flat_root_is_not_translated_twice(tmp_path):
    data = inventory(tmp_path, assembly=False, located_root=True)
    assert leaves(data)[0]["bbox_world_m"]["min"] == pytest.approx([1.0, 2.0, 3.0], abs=1e-6)


def test_pose_failure_reaches_descendants(tmp_path):
    with patch("cadtwin.rigid.inventory.location_matrix", return_value=(None, "missing location")):
        data = inventory(tmp_path)
    assert data["errors"]
    for occurrence in data["occurrences"]:
        assert occurrence["world_matrix"] is None and occurrence["bbox_world_m"] is None
        assert "location" in occurrence["error"]


def test_unit_scale_is_read_from_the_file_not_the_name(tmp_path):
    data = inventory(tmp_path, assembly=False, unit="INCH",
                     transform=lambda text: text.replace("'INCH'", "'CUSTOM LENGTH'"))
    assert "CUSTOM LENGTH" in data["source"]["units"]["length"]
    assert data["source"]["units"]["length_to_m"] == pytest.approx(0.0254)


@pytest.mark.parametrize("unit", ["MM", "INCH"])
def test_missing_length_unit_fails_before_transfer(tmp_path, unit):
    source = write_fixture(tmp_path / "source.step", assembly=False, unit=unit)
    source.write_text(re.sub(r"(GLOBAL_UNIT_ASSIGNED_CONTEXT\s*\(\s*\()#\d+,", r"\1", source.read_text()),
                      encoding="utf-8")
    stages = []
    with pytest.raises(SourceUnitsUnresolved):
        inventory_step(source, tmp_path / "out", stages.append)
    assert "transferring_to_metres" not in stages
    assert not (tmp_path / "out" / "inventory.json").exists()
    assert not list((tmp_path / "out" / "shapes").glob("*.brep"))


def test_mixed_units_do_not_invent_one_scale(tmp_path):
    def mixed(text):
        index = text.rfind("SI_UNIT(.MILLI.,.METRE.)")
        return text[:index] + text[index:].replace("SI_UNIT(.MILLI.,.METRE.)", "SI_UNIT(.CENTI.,.METRE.)", 1)

    units = inventory(tmp_path, transform=mixed)["source"]["units"]
    assert units["length_to_m"] is None
    assert units["length_scales_m"] == pytest.approx([0.001, 0.01])


def test_bounds_failure_is_explicit(tmp_path):
    with patch("cadtwin.rigid.inventory.bbox", side_effect=ValueError("broken bounds")):
        data = inventory(tmp_path)
    assert all(o["bbox_world_m"] is None for o in data["occurrences"])
    assert all(p["error"] for p in data["parts"] if not p["is_assembly"])


def test_broken_reference_is_reported_per_occurrence(tmp_path):
    with patch("OCP.XCAFDoc.XCAFDoc_ShapeTool.GetReferredShape_s", return_value=False):
        data = inventory(tmp_path)
    broken = [o for o in data["occurrences"] if o["part_id"] is None]
    assert broken and all("broken referred" in o["error"] for o in broken)


def test_invalid_step_writes_no_inventory(tmp_path):
    source = tmp_path / "broken.step"
    source.write_text("not a STEP file", encoding="utf-8")
    with pytest.raises(ValueError):
        inventory_step(source, tmp_path / "out")
    assert not (tmp_path / "out" / "inventory.json").exists()


def test_output_must_be_new_or_empty(tmp_path):
    source = write_fixture(tmp_path / "source.step")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "keep.txt").write_text("keep")
    with pytest.raises(ValueError, match="new or empty"):
        inventory_step(source, tmp_path / "out")
    assert (tmp_path / "out" / "keep.txt").read_text() == "keep"


def test_hinged_box_fixture_inventory(tmp_path):
    source = write_hinged_box(tmp_path / "box.step")
    data = read_json(inventory_step(source, tmp_path / "out")["inventory_path"])
    names = sorted(o["name"] for o in leaves(data))
    assert names == ["BASE_PLATE", "HINGE_PIN", "ISO 4762 M3x8", "ISO 4762 M3x8", "ISO 4762 M3x8",
                     "ISO 4762 M3x8", "LID", "SAMPLE"]
    assert data["summary"]["leaf_part_definitions"] == 5
    lid = next(o for o in leaves(data) if o["name"] == "LID")
    assert lid["names_path"] == ["HINGED_BOX", "LID_ASSY", "LID"]
    assert lid["product_path"] == ["HINGED_BOX", "LID_ASSY", "LID"]
    assert Path(data["source"]["path"]).name == "box.step"
