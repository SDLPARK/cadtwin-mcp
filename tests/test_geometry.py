"""Part meshing in the worker process: the normal path, the face-by-face fallback, parts that never finish."""

from pathlib import Path

import psutil
import pytest
from test_rigid import make_inventory

from cadtwin.jsonio import read_json
from cadtwin.rigid.geometry import GeometryCache


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    inventory_path = Path(make_inventory(tmp_path_factory.mktemp("geometry")))
    inventory = read_json(inventory_path)
    part = next(p for p in inventory["parts"] if p.get("brep_path") and p["name"].endswith("BASE_PLATE"))
    return inventory_path.parent / "shapes", part


def test_worker_meshes_and_integrates(plate):
    shapes, part = plate
    cache = GeometryCache(shapes)
    geom = cache.part(part)
    cache.close()
    assert geom.mesh is not None and geom.mesh.is_watertight and len(geom.solids) == 1
    assert geom.volume_m3 == pytest.approx(geom.mesh.volume, rel=0.02)
    assert not cache.fallbacks and not geom.issues


def test_a_part_over_its_time_is_meshed_face_by_face(plate):
    shapes, part = plate
    reference = GeometryCache(shapes).part(part)
    cache = GeometryCache(shapes, part_timeout=0.0001, face_timeout=60)
    geom = cache.part(part)
    cache.close()
    fallback = cache.fallbacks[part["part_id"]]
    assert fallback["faces"] > 0 and fallback["faces_skipped"] == 0 and fallback["reason"].startswith("over")
    assert any("meshed face by face, 0 of" in text for text in geom.issues)
    assert geom.volume_m3 == pytest.approx(reference.volume_m3, rel=1e-9)
    assert geom.mesh.bounds == pytest.approx(reference.mesh.bounds, abs=1e-6)
    assert geom.mesh.area == pytest.approx(reference.mesh.area, rel=0.01)


def test_a_part_that_never_finishes_has_no_mesh_and_says_why(plate):
    shapes, part = plate
    cache = GeometryCache(shapes, part_timeout=0.0001, face_timeout=0.0001)
    geom = cache.part(part)
    assert geom.mesh is None and geom.solids == [] and geom.volume_m3 is None
    assert any("mass properties stopped" in text for text in geom.issues)
    cache.part_timeout, cache.face_timeout = 180, 30
    again = cache.part({**part, "part_id": part["part_id"] + "#again"})
    cache.close()
    assert again.mesh is not None and again.volume_m3


def test_decomposition_is_cached_and_falls_back_to_the_hull(plate):
    shapes, part = plate
    before = {child.pid for child in psutil.Process().children()}
    cache = GeometryCache(shapes)
    found = cache.decomposition(part)
    assert len(found.solids) == 1 and len(found.solids[0]) > 1 and not found.issues
    record = found.records[0]
    assert len(found.records) == 1 and record["part_id"] == part["part_id"] and record["solid"] == 1
    assert record["triangles"] == len(cache.part(part).solids[0].faces) > 0
    assert record["pieces"] == len(found.solids[0]) and record["fallback"] is None
    assert record["seconds"] > 0 and record["cpu_seconds"] > 0 and cache.batch_seconds[found.batch] > 0
    assert cache.decomposition(part) is found
    cache.decompose_timeout = 0.0001
    again = {**part, "part_id": part["part_id"] + "#again"}
    found = cache.decomposition(again)
    cache.close()
    assert len(found.solids[0]) == 1 and found.solids[0][0] is cache.part(again).solids[0].vertices
    assert found.issues == [
        "convex decomposition of solid 1 stopped (over 0.0001 s); its convex hull is used"]
    assert found.records[0]["fallback"] == "over 0.0001 s" and found.records[0]["pieces"] == 1
    assert found.records[0]["cpu_seconds"] is None
    assert {child.pid for child in psutil.Process().children()} <= before


def test_stored_decompositions_give_the_same_package(tmp_path, monkeypatch):
    from test_rigid import good_contract, make_inventory

    from cadtwin.rigid import build

    monkeypatch.setenv("CADTWIN_COACD_CACHE", str(tmp_path / "cache"))
    inventory = make_inventory(tmp_path / "box")
    doc = good_contract(inventory)
    doc["collision"]["default"] = "convex_decomposition"
    first = build.build_package(Path(inventory), doc, tmp_path / "first")
    second = build.build_package(Path(inventory), doc, tmp_path / "second")
    stored = read_json(second["report_path"])["convex_decomposition"]
    assert stored["cached"] == stored["solids"] > 0
    assert read_json(first["report_path"])["convex_decomposition"]["cached"] == 0
    a, b = Path(first["report_path"]).parent, Path(second["report_path"]).parent
    files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file() and p.name not in ("report.json", "manifest.json"))
    assert files and all((a / f).read_bytes() == (b / f).read_bytes() for f in files)
