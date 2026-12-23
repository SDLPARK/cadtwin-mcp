import json
import math

import numpy as np
import pytest
import trimesh
from test_rigid import good_contract, make_inventory, numbers, turned_contract

from cadtwin.jsonio import read_json, write_json
from cadtwin.rigid import build, collision, seats
from cadtwin.rigid.contract import UP_ROTATIONS, ContractError

AT = np.array([0.05, 0.04, 0.02])
RADIUS, HEIGHT, HOLE, DEPTH = 0.014, 0.061, 0.0145, 0.010
TUBE = {"id": "S1", "item": "tube", "shape": "cylinder", "size_mm": [28, 61], "at_mm": [50, 40, 20]}
FLOOR = collision.box(AT - [0.05, 0.05, 0.02], AT + [0.05, 0.05, 0.0])


def tube():
    found = seats.resolve([TUBE], np.eye(3))
    return found, found[0]["solids"][0]


def pocket(sectors):
    floor = collision.box(AT - [0.03, 0.03, 0.02], AT + [0.03, 0.03, 0.0])
    edges = np.linspace(0, 2 * math.pi, sectors + 1)
    walls = [collision.hull(AT + [[r * math.cos(t), r * math.sin(t), z] for z in (0.0, DEPTH) for t in span
                                  for r in (HOLE, 0.03)]) for span in zip(edges[:-1], edges[1:], strict=True)]
    return [({"block"}, piece) for piece in (floor, *walls)]


def test_only_the_pieces_an_item_reaches_are_cut():
    plate = collision.box([0.0, 0.0, 0.0], [0.30, 0.06, 0.02])
    rows = [{"id": f"S{i}", "item": "V", "shape": "cylinder", "size_mm": [20, 40], "at_mm": [30 + 60 * i, 30, 5]} for i in range(5)]
    found = seats.resolve(rows, np.eye(3))
    left, count = [({"p"}, plate)], []
    for row in found:
        left, record = seats.carve(left, [row])
        count.append(len(left))
    assert np.ptp(np.diff(count)) <= 2 and sum(mesh.volume for _, mesh in left) < plate.volume
    beside = [mesh for _, mesh in left if mesh.bounds[0][0] > 0.10]
    again = seats.carve([({"p"}, mesh) for mesh in beside], [found[0]])[0]
    assert all(a is b for (_, a), b in zip(again, beside, strict=True))
    assert seats._cut(plate, seats.resolve([{**rows[0], "at_mm": [30, 90, 5]}], np.eye(3))[0]["solids"][0]) == [plate]


def surface(top=HEIGHT):
    turn = np.linspace(0, 2 * math.pi, 3600, endpoint=False)
    ring = np.column_stack([np.cos(turn), np.sin(turn)])
    rings = [(RADIUS, z) for z in np.arange(0.0, top + 1e-9, 0.0005)] + [(f * RADIUS, z) for z in (0.0, HEIGHT)
                                                                        for f in (0.25, 0.5, 0.75)]
    return AT + np.vstack([np.column_stack([r * ring, np.full(len(ring), z)]) for r, z in rings])


def touched(meshes, points, within=seats.MARGIN_M / 2):
    return any(collision.inside(mesh, points, within).any() for mesh in meshes)


def test_chord_pieces_of_a_round_pocket_are_cut_back_to_the_item():
    pieces, (found, item) = pocket(6), tube()
    chord = RADIUS - HOLE * math.cos(math.pi / 6)
    assert [seats.reach(mesh, item) for _, mesh in pieces] == pytest.approx([0.0] + [chord] * 6, abs=1e-6)
    assert touched([mesh for _, mesh in pieces[1:]], surface(DEPTH), -1e-3)
    cut, record = seats.carve(pieces, found)
    walls = [mesh for _, mesh in cut[1:]]
    assert cut[0][1] is pieces[0][1] and all(leaves == {"block"} for leaves, _ in cut)
    assert max(seats.reach(mesh, item) for mesh in walls) == pytest.approx(-seats.MARGIN_M, abs=1e-7)
    assert not touched(walls, surface(DEPTH))
    assert all(any(collision.inside(old, new.vertices, 1e-9).all() for _, old in pieces[1:]) for new in walls)
    row, distance = record.pop("S1"), HOLE * math.cos(math.pi / 6)
    assert not record and (row["pieces"], row["pieces_left"]) == (6, len(walls)) and 6 < len(walls) <= 24
    assert row["depth_m"] == pytest.approx(chord, abs=1e-6)
    low, high = (6 * DEPTH * (r * r * math.acos(distance / r) - distance * math.sqrt(r * r - distance * distance))
                 for r in (RADIUS + seats.MARGIN_M, RADIUS + seats.CORNER_M))
    assert low < row["volume_m3"] < high
    assert sum(mesh.volume for mesh in walls) == pytest.approx(
        sum(mesh.volume for _, mesh in pieces[1:]) - row["volume_m3"], rel=1e-8)
    again, same = seats.carve(pocket(6), found)
    assert same["S1"] == row and len(again) == len(cut)
    assert all(np.array_equal(a.vertices, b.vertices) and np.array_equal(a.faces, b.faces)
               for (_, a), (_, b) in zip(again, cut, strict=True))


def test_the_support_under_an_item_stays():
    found, item = tube()
    plate = collision.box(AT - [0.05, 0.05, 0.02], AT + [0.05, 0.05, 0.0])
    cut, record = seats.carve([({"leaf"}, plate)], found)
    assert cut[0][1] is plate and record == {}
    row = seats.check(found, cut, {"leaf": "base"}, {})[0]
    assert (row["passed"], row["body"], row["depth_m"], row["touching"]) == (True, "base", 0.0, ["base"])
    proud = collision.box(AT - [0.05, 0.05, 0.02], AT + [0.05, 0.05, 0.00005])
    cut, record = seats.carve([({"leaf"}, proud)], found)
    assert len(cut) == 1 and np.array_equal(cut[0][1].bounds, plate.bounds)
    assert record["S1"]["depth_m"] == pytest.approx(0.00005, abs=1e-9)
    block = collision.box(AT - [0.03, 0.03, 0.02], AT + [0.03, 0.03, 0.015])
    cut, record = seats.carve([({"leaf"}, block)], found)
    under = [mesh for _, mesh in cut if mesh.bounds[1][2] <= AT[2]]
    assert len(under) == 1 and len(cut) == 1 + seats._sides(RADIUS) == 15
    assert under[0].bounds == pytest.approx(np.array([AT - [0.03, 0.03, 0.02], AT + [0.03, 0.03, 0.0]]), abs=1e-12)
    assert seats.reach(under[0], item) == pytest.approx(0.0, abs=1e-9)
    assert not touched([mesh for _, mesh in cut if mesh is not under[0]], surface(0.016))
    assert seats.check(found, cut, {"leaf": "base"}, {})[0]["passed"]


def test_a_jaw_keeps_its_face_and_closes_on_the_item():
    found, item = tube()
    opened = collision.box(AT + [RADIUS + 0.005, -0.01, 0.02], AT + [RADIUS + 0.025, 0.01, 0.04])
    closed = collision.box(AT + [-RADIUS - 0.02, -0.01, 0.02], AT + [-RADIUS, 0.01, 0.04])
    cut, record = seats.carve([({"a"}, opened), ({"b"}, closed)], found)
    assert cut[0][1] is opened and cut[1][1] is closed and record == {}
    travelled = opened.copy().apply_translation([-0.005, 0, 0])
    assert [seats.reach(mesh, item) for mesh in (travelled, closed)] == pytest.approx([0.0, 0.0], abs=1e-6)
    row = seats.check(found, cut, {"a": "jaw_a", "b": "jaw_b"}, {})[0]
    assert row["passed"] and row["touching"] == ["jaw_b"] and row["carved"] == []
    turn = np.linspace(-math.pi / 6, math.pi / 6, 13)
    arc = collision.hull(AT + [[r * math.cos(t), r * math.sin(t), z] for z in (0.02, 0.04) for t in turn
                               for r in (RADIUS, RADIUS + 0.02)])
    cut, record = seats.carve([({"c"}, arc)], found)
    assert record["S1"]["depth_m"] == pytest.approx(RADIUS * (1 - math.cos(math.pi / 6)), abs=1e-6)
    assert max(seats.reach(mesh, item) for _, mesh in cut) == pytest.approx(-seats.MARGIN_M, abs=1e-7)
    assert sum(mesh.volume for _, mesh in cut) > 0.9 * arc.volume


def test_a_landing_that_moves_away_is_kept_for_the_item_that_stands_on_it():
    rows = [{"id": key, "item": "slide", "shape": "box", "size_mm": [1, 25, 75], "at_mm": [0, 0, z]} for key, z in (("top", 70), ("low", 0))]
    found = seats.resolve(rows, np.eye(3))
    ramp = collision.hull(np.array([[x, y, z] for x, z in ((0.45, 60), (0.45, 69.96), (1.7, 70.96), (1.7, 60)) for y in (-12.5, 12.5)]) / 1000)
    slide = {"name": "shutter", "type": "prismatic", "axis": [1.0, 0.0, 0.0], "origin": None, "ends": (0.0, 0.09), "bodies": ["cover"]}
    assert seats.away({"cover": ramp}, [slide], found) == {"low": {"cover"}}
    assert seats.away({"cover": ramp}, [{**slide, "ends": (0.0, 0.00001)}], found) == {} == seats.away({"cover": ramp}, [slide], found[:1])
    cut, _ = seats.carve([({"r"}, ramp)], found[:1])
    kept = seats.check(found, cut, {"r": "cover"}, {}, {}, {"low": {"cover"}})
    assert kept[0]["touching"] == ["cover"] and kept[1]["away"] == ["cover"] and all(row["passed"] for row in kept)
    lost, _ = seats.carve([({"r"}, ramp)], found)
    assert seats.check(found, lost, {"r": "cover"}, {})[0]["touching"] == []


def test_a_part_in_the_place_of_the_item_stays_and_fails():
    found, _ = tube()
    part = collision.box(AT + [-0.005, -0.005, 0.01], AT + [0.005, 0.005, 0.02])
    cut, record = seats.carve([({"leaf"}, part), ({"leaf"}, None)], found)
    assert cut[0][1] is part and cut[1][1] is None and record == {}
    row = seats.check(found, cut[:1], {"leaf": "stop"}, {})[0]
    assert (row["passed"], row["body"], row["touching"]) == (False, "stop", [])
    assert row["depth_m"] == pytest.approx(RADIUS, abs=1e-6)
    assert seats.check(found, [], {}, {})[0] == {
        "id": "S1", "item": "tube", "riders": [], "at_m": AT.tolist(), "margin_m": 1e-4, "tolerance_m": 1e-5,
        "carved": [], "touching": [], "body": None, "depth_m": None, "passed": True}


@pytest.mark.parametrize("up", ["+Z", "+Y", "-X"])
def test_a_box_item_with_a_rider_in_a_turned_frame(up):
    turn = UP_ROTATIONS[up]
    row = {"id": "S2", "item": "plate", "shape": "box", "size_mm": [40, 20, 10], "at_mm": [0, 0, 0],
           "riders": [{"item": "lid", "shape": "cylinder", "size_mm": [10, 5], "at_mm": [0, 0, 10]}]}
    found = seats.resolve([row], turn)
    plate, lid = found[0]["solids"]
    wall = collision.hull(collision.box([0.019, -0.03, 0.0], [0.03, 0.03, 0.03]).vertices @ turn.T)
    bar = collision.hull(collision.box([-0.02, -0.001, 0.012], [-0.004, 0.001, 0.014]).vertices @ turn.T)
    floor = collision.hull(collision.box([-0.03, -0.03, -0.01], [0.03, 0.03, 0.0]).vertices @ turn.T)
    assert [seats.reach(wall, plate), seats.reach(bar, lid)] == pytest.approx([0.001, 0.001], abs=1e-6)
    assert not seats._near(bar, plate) and seats.reach(floor, plate) == pytest.approx(0.0, abs=1e-9)
    cut, record = seats.carve([({"w"}, wall), ({"b"}, bar), ({"f"}, floor)], found)
    assert cut[-1][1] is floor and record["S2"]["pieces"] == 2
    assert max(seats.reach(mesh, solid) for _, mesh in cut[:-1] for solid in (plate, lid)) == pytest.approx(
        -seats.MARGIN_M, abs=1e-7)
    result = seats.check(found, cut, {"w": "wall", "b": "bar", "f": "floor"}, {"S2": [{"body": "wall"}]})[0]
    assert (result["passed"], result["riders"], result["touching"]) == (True, ["lid"], ["floor"])
    assert result["carved"] == [{"body": "wall"}] and result["at_m"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_box_that_is_round_about_its_lying_axis_is_a_lying_cylinder(axis):
    size = [250, 100, 100] if axis == "x" else [100, 250, 100]
    solid = seats.resolve([{"id": "S3", "item": "roll", "shape": "box", "size_mm": size, "round": axis, "at_mm": [10, 20, 30]}], np.eye(3))[0]["solids"][0]
    half = np.array(size) / 2000
    assert solid.low == pytest.approx([0.010 - half[0], 0.020 - half[1], 0.030], abs=2e-3)
    assert solid.high == pytest.approx([0.010 + half[0], 0.020 + half[1], 0.130], abs=2e-3)

    def depth(at):
        low = np.array([0.010, 0.020, 0.080]) + at
        return seats.reach(collision.hull(collision.box(low - 0.001, low + 0.001).vertices), solid)
    across, along = (np.array([0, 0.045, 0.045]), np.array([0.12, 0, 0])) if axis == "x" else (np.array([0.045, 0, 0.045]), np.array([0, 0.12, 0]))
    assert depth(across) < 0 < depth(along)


@pytest.mark.parametrize("change,message", [
    ({"shape": "sphere"}, "shape must be one of"), ({"size_mm": [28]}, "size_mm must be 2 numbers above 0"),
    ({"size_mm": [28, 0]}, "size_mm must be 2 numbers above 0"), ({"at_mm": [0, 0]}, "at_mm must be three numbers"),
    ({"id": ""}, "an id of its own"), ({"riders": [{"shape": "box", "size_mm": [1, 1, 1]}]}, "a rider needs at_mm"),
])
def test_seat_rows_are_checked(change, message):
    with pytest.raises(ValueError, match=message):
        seats.resolve([{**TUBE, **change}], np.eye(3))
    with pytest.raises(ValueError, match="an id of its own"):
        seats.resolve([TUBE, TUBE], np.eye(3))


def test_a_pusher_is_cut_where_its_travel_brings_it_to_the_item():
    found, item = tube()
    slide = {"name": "push", "type": "prismatic", "axis": np.array([-1.0, 0.0, 0.0]), "origin": None, "ends": (0.0, 0.009)}
    turn = np.linspace(-math.pi / 6, math.pi / 6, 61)
    away = AT + [0.005, 0.0, 0.0]
    pad = trimesh.util.concatenate([collision.hull(away + [[r * math.cos(t), r * math.sin(t), z] for z in (0.02, 0.04) for t in span
                                                         for r in (RADIUS, RADIUS + 0.02)]) for span in zip(turn[:-1], turn[1:], strict=True)])
    bridge = collision.hull(pad.vertices)
    assert seats.meets(pad, item, slide, slide["ends"]) == pytest.approx([0.005], abs=2e-6)
    assert seats.carve([({"p"}, bridge)], found) == ([({"p"}, bridge)], {})
    met = seats.travel({"pad": pad, "rod": None, "base": FLOOR}, [{**slide, "bodies": ["pad", "rod"]}], found)
    assert sorted(met) == ["pad", "rod"] and met["pad"] is not met["rod"] and met["pad"] == met["rod"]
    row = met["pad"][0]
    assert (len(met["pad"]), row["id"], row["joint"]) == (1, "S1", "push") and row["at"] == pytest.approx(0.005, abs=2e-6)
    sagitta = RADIUS * (1 - math.cos(math.pi / 6))
    assert seats.reach(bridge, row["solids"][0]) == pytest.approx(sagitta, abs=5e-6) and seats.reach(bridge, item) < -0.003
    cut, record = seats.carve([({"p"}, bridge)], [{"id": "S1", "solids": [row["solids"][0]]}], drop=True)
    assert record["S1"]["pieces"] == 1 and record["S1"]["depth_m"] == pytest.approx(sagitta, abs=5e-6)
    assert max(seats.reach(mesh, row["solids"][0]) for _, mesh in cut) == pytest.approx(-seats.MARGIN_M, abs=1e-7)
    assert sum(mesh.volume for _, mesh in cut) > 0.9 * bridge.volume
    there = [mesh.copy().apply_translation([-row["at"], 0, 0]) for _, mesh in cut]
    assert max(seats.reach(mesh, item) for mesh in there) == pytest.approx(-seats.MARGIN_M, abs=1e-7)
    assert not touched(there, surface(0.045))
    result = seats.check(found, cut, {"p": "pad"}, {"S1": [{"body": "pad", "joint": "push", **record["S1"]}]}, {"pad": met["pad"]})[0]
    assert result["passed"] and result["body"] is None and result["met"] == [
        {"joint": "push", "at": pytest.approx(0.005, abs=2e-6), "body": "pad", "depth_m": pytest.approx(-seats.MARGIN_M, abs=1e-7)}]
    failed = seats.check(found, [({"p"}, bridge)], {"p": "pad"}, {}, {"pad": met["pad"]})[0]
    assert not failed["passed"] and failed["met"][0]["depth_m"] == pytest.approx(sagitta, abs=5e-6)
    flat = collision.box(AT + [RADIUS + 0.0055, -0.03, 0.0015], AT + [RADIUS + 0.0095, 0.03, 0.024])
    assert seats.meets(flat, item, slide, slide["ends"]) == pytest.approx([0.0055], abs=2e-6)
    met = seats.travel({"pad": flat, "base": FLOOR}, [{**slide, "bodies": ["pad"]}], found)
    cut, record = seats.carve([({"p"}, flat)], [{"id": "S1", "solids": [*met["pad"][0]["solids"]]}], drop=True)
    assert cut[0][1] is flat and record == {}
    assert seats.check(found, cut, {"p": "pad"}, {}, met)[0]["met"][0]["depth_m"] == pytest.approx(0.0, abs=2e-6)
    assert seats.meets(flat, item, slide, (0.0, 0.005)) == []
    assert seats.meets(flat, item, slide, (-0.009, 0.0)) == [] and seats.meets(None, item, slide, slide["ends"]) == []
    lift = {"name": "lift", "type": "prismatic", "axis": np.array([0.0, 0.0, 1.0]), "origin": None, "ends": (-0.004, 0.01)}
    assert seats.meets(FLOOR, item, lift, lift["ends"]) == []
    low = FLOOR.copy().apply_translation([0, 0, -0.003])
    assert seats.meets(low, item, lift, lift["ends"]) == pytest.approx([0.003], abs=1e-6)
    assert seats.travel({"table": low, "pad": flat}, [{**lift, "bodies": ["table", "pad"]}], found) == {}
    assert seats.holds(FLOOR, item) and not seats.holds(low, item) and not seats.holds(None, item)
    inside = collision.box(AT + [-0.002, -0.002, 0.03], AT + [0.002, 0.002, 0.034])
    kept, record = seats.carve([({"p"}, inside)], found, drop=True)
    assert kept == [] and record["S1"]["pieces_left"] == 0 and seats.carve([({"p"}, inside)], found)[0][0][1] is inside


def test_a_seat_with_a_rider_is_met_once_where_the_first_of_them_is_met():
    capped = seats.resolve([{**TUBE, "riders": [{"item": "cap", "shape": "cylinder", "size_mm": [40, 5], "at_mm": [0, 0, 61]}]}], np.eye(3))
    slide = {"name": "push", "type": "prismatic", "axis": np.array([-1.0, 0.0, 0.0]), "origin": None, "ends": (-0.002, 0.02)}
    flat = collision.box(AT + [0.025, -0.03, 0.03], AT + [0.03, 0.03, 0.07])
    met = seats.travel({"pad": flat, "base": FLOOR}, [{**slide, "bodies": ["pad"]}], capped)["pad"]
    assert len(met) == 1 and met[0]["at"] == pytest.approx(0.005, abs=2e-6) and len(met[0]["solids"]) == 2
    tube_there, cap_there = met[0]["solids"]
    assert seats.reach(flat, cap_there) == pytest.approx(0.0, abs=2e-6) and seats.reach(flat, tube_there) == pytest.approx(-0.006, abs=2e-6)


def test_a_bar_that_turns_onto_the_item_is_followed_to_where_it_touches():
    found, item = tube()
    pivot, reach = AT - [0.05, 0.0, 0.0], 0.05
    hinge = {"name": "swing", "type": "revolute", "axis": np.array([0.0, 0.0, 1.0]), "origin": pivot, "ends": (-0.6, 0.3)}
    start = math.radians(40)
    spin = np.array([[math.cos(start), -math.sin(start), 0.0], [math.sin(start), math.cos(start), 0.0], [0.0, 0.0, 1.0]])
    bar = collision.hull(pivot + collision.box([0.0, 0.0, 0.02], [0.08, 0.01, 0.04]).vertices @ spin.T)
    value = math.asin(RADIUS / reach) - start
    assert seats.meets(bar, item, hinge, hinge["ends"]) == pytest.approx([value], abs=5e-5)
    assert seats.meets(bar, item, hinge, (0.0, 0.3)) == [] and seats.meets(bar, item, hinge, (-0.3, 0.0)) == []
    bulge = collision.hull(np.vstack([bar.vertices, pivot + np.array([[0.048, -0.002, 0.03]]) @ spin.T]))
    met = seats.travel({"bar": bar, "base": FLOOR}, [{**hinge, "bodies": ["bar"]}], found)["bar"]
    assert len(met) == 1 and met[0]["at"] == pytest.approx(value, abs=5e-5)
    cut, record = seats.carve([({"b"}, bar), ({"b"}, bulge)], [{"id": "S1", "solids": [*met[0]["solids"]]}], drop=True)
    assert cut[0][1] is bar and record["S1"]["pieces"] == 1 and record["S1"]["depth_m"] == pytest.approx(0.002, abs=5e-5)
    turned = seats._matrix(hinge, met[0]["at"])
    there = [mesh.copy().apply_transform(turned) for _, mesh in cut]
    assert seats.reach(there[0], item) == pytest.approx(0.0, abs=5e-6)
    assert max(seats.reach(mesh, item) for mesh in there[1:]) == pytest.approx(-seats.MARGIN_M, abs=1e-6)


def sealed(inventory_path, drawn_item: bool, up: str | None = None) -> dict:
    doc = good_contract(inventory_path)
    if up:
        doc = turned_contract(doc, up)
    doc["collision"]["default"] = "convex_hull_per_solid"
    if not drawn_item:
        doc["bodies"][0].pop("collision")
        doc["bodies"] = [body for body in doc["bodies"] if body["name"] != "sample"]
        doc["excluded"] = [{"select": [{"name": "SAMPLE"}], "reason": "the item of the seat, not a part"}]
    return doc


@pytest.fixture(scope="module")
def inventory_path(tmp_path_factory):
    from test_rigid import make_inventory

    return make_inventory(tmp_path_factory.mktemp("seats"))


def test_the_build_opens_a_sealed_pocket_for_its_item_and_reports_the_cut(inventory_path, tmp_path):
    contract_path = write_json(tmp_path / "contract.json", sealed(inventory_path, drawn_item=False))
    seats_path = write_json(tmp_path / "seats.json", [
        {"id": "S1", "item": "I01", "shape": "cylinder", "size_mm": [28, 15], "at_mm": [50, 40, 5], "clearance_mm": 3}])
    params = {"inventory_path": inventory_path, "contract_path": str(contract_path), "review": False}
    with pytest.raises(ContractError, match=r"checks failed: \['pocket'\]"):
        build.run_job({**params, "output_dir": str(tmp_path / "plain")}, lambda _: None)
    plain = read_json(tmp_path / "plain" / "contract" / "report.json")
    assert plain["seats"] == [] and plain["bodies"]["base"]["collision_pieces"] == 1
    for name in ("a", "b"):
        build.run_job({**params, "output_dir": str(tmp_path / name), "seats_path": str(seats_path)}, lambda _: None)
    report = read_json(tmp_path / "a" / "contract" / "report.json")
    seat, pocket = report["seats"][0], report["functional_spaces"][0]
    sides = seats._sides(0.014, seats.FIT * 0.001, 0.001)
    assert report["checks_passed"] and pocket["blocked"] == 0 and report["bodies"]["base"]["collision_pieces"] == 1 + sides == 21
    assert (seat["passed"], seat["body"], seat["depth_m"], seat["touching"]) == (True, "base", 0.0, ["base", "lid"])
    cut = seat["carved"][0]
    assert len(seat["carved"]) == 1 and (cut["body"], cut["pieces"], cut["pieces_left"]) == ("base", 1, 1 + sides)
    assert cut["depth_m"] == pytest.approx(0.0075, abs=1e-6)
    assert seats.FIT * 0.0009 < cut["margin_m"] <= seats.FIT * 0.001
    assert math.pi * 0.0147**2 * 0.015 < cut["volume_m3"] < math.pi * 0.0150**2 * 0.015
    assert any(text.startswith("seats S1: 1 collision pieces reached up to 7.50 mm") for text in report["assumptions"])
    assert report["provenance"]["inputs"]["seats"]["sha256"]
    files = sorted(p.name for p in (tmp_path / "a" / "contract" / "meshes").iterdir())
    for name in files:
        assert (tmp_path / "a" / "contract" / "meshes" / name).read_bytes() == (
            tmp_path / "b" / "contract" / "meshes" / name).read_bytes(), name
    assert read_json(tmp_path / "b" / "contract" / "report.json")["seats"] == report["seats"]
    written = [trimesh.load(tmp_path / "a" / "contract" / "meshes" / name, process=False) for name in files
               if name.startswith("base_c")]
    item = seats.resolve(read_json(seats_path), np.eye(3))[0]["solids"][0]
    assert len(written) == 1 + sides and max(seats.reach(mesh, item) for mesh in written) == pytest.approx(0.0, abs=1e-9)
    turn = np.linspace(0, 2 * math.pi, 3600, endpoint=False)
    points = np.array([[0.05 + 0.014 * math.cos(t), 0.04 + 0.014 * math.sin(t), z] for z in (0.0051, 0.0125, 0.02)
                       for t in turn])
    assert not touched(written, points)


def test_a_drawn_item_in_its_seat_fails_the_package(inventory_path, tmp_path):
    contract_path = write_json(tmp_path / "contract.json", sealed(inventory_path, drawn_item=True))
    seats_path = write_json(tmp_path / "seats.json", [
        {"id": "S1", "item": "I01", "shape": "cylinder", "size_mm": [28, 10], "at_mm": [50, 40, 5]}])
    with pytest.raises(ContractError, match="seat S1: sample reaches 5.00 mm into the place of the item"):
        build.run_job({"inventory_path": inventory_path, "contract_path": str(contract_path), "review": False,
                       "output_dir": str(tmp_path / "out"), "seats_path": str(seats_path)}, lambda _: None)
    report = read_json(tmp_path / "out" / "contract" / "report.json")
    assert report["checks_failed"] == ["seat S1: sample reaches 5.00 mm into the place of the item"]
    seat = report["seats"][0]
    assert (seat["carved"], seat["body"], seat["passed"]) == ([], "sample", False)
    assert report["bodies"]["sample"]["collision_pieces"] == 1
    with pytest.raises(OSError):
        build.run_job({"inventory_path": inventory_path, "contract_path": str(contract_path), "review": False,
                       "output_dir": str(tmp_path / "none"), "seats_path": str(tmp_path / "missing.json")},
                      lambda _: None)


def test_seats_stand_in_the_frame_of_the_package_whatever_the_up_axis_of_the_step(inventory_path, tmp_path):
    turned = make_inventory(tmp_path / "y_up", up="+Y")
    seats_path = write_json(tmp_path / "seats.json", [
        {"id": "S1", "item": "I01", "shape": "cylinder", "size_mm": [28, 15], "at_mm": [50, 40, 5]}])
    for name, inventory, up in (("z", inventory_path, None), ("y", turned, "+Y")):
        contract_path = write_json(tmp_path / f"{name}.json", sealed(inventory, drawn_item=False, up=up))
        build.run_job({"inventory_path": inventory, "contract_path": str(contract_path), "review": False,
                       "output_dir": str(tmp_path / name), "seats_path": str(seats_path)}, lambda _: None)
    z, y = (read_json(tmp_path / name / "contract" / "report.json") for name in ("z", "y"))
    assert y["up_axis"]["axis"] == "+Y" and y["checks_passed"] and y["seats"][0]["at_m"] == [0.05, 0.04, 0.005]
    assert y["seats"][0]["carved"][0]["body"] == "base" and y["seats"][0]["touching"] == ["base", "lid"]

    def rounded(value):
        return json.loads(json.dumps(value), parse_float=lambda v: round(float(v), 8))

    assert rounded(z["seats"]) == rounded(y["seats"]) and rounded(z["bodies"]["base"]) == rounded(y["bodies"]["base"])
    files = sorted(p.name for p in (tmp_path / "z" / "contract" / "meshes").iterdir())
    assert files == sorted(p.name for p in (tmp_path / "y" / "contract" / "meshes").iterdir())
    for name in files:
        assert numbers(tmp_path / "z" / "contract" / "meshes" / name) == pytest.approx(
            numbers(tmp_path / "y" / "contract" / "meshes" / name), abs=1e-8), name


def test_the_build_follows_a_lid_down_to_its_item(inventory_path, tmp_path):
    doc = good_contract(inventory_path)
    doc["bodies"] = [body for body in doc["bodies"] if body["name"] != "sample"]
    doc["excluded"] = [{"select": [{"name": "SAMPLE"}], "reason": "the item of the seat, not a part"}]
    doc["joints"][0]["limits"] = {"lower": -0.3, "upper": 1.0}
    contract_path = write_json(tmp_path / "contract.json", doc)
    seats_path = write_json(tmp_path / "seats.json", [
        {"id": "S1", "item": "I01", "shape": "cylinder", "size_mm": [28, 10], "at_mm": [50, 40, 5]}])
    build.run_job({"inventory_path": inventory_path, "contract_path": str(contract_path), "review": False,
                   "output_dir": str(tmp_path / "out"), "seats_path": str(seats_path)}, lambda _: None)
    report = read_json(tmp_path / "out" / "contract" / "report.json")
    seat = report["seats"][0]
    value = -(math.atan2(10, 54) - math.asin(5 / math.hypot(54, 10)))
    assert seat["passed"] and seat["touching"] == ["base"] and all("joint" not in row for row in seat["carved"])
    assert seat["met"] == [{"joint": "lid_hinge", "at": pytest.approx(value, abs=1e-4), "body": "lid",
                            "depth_m": pytest.approx(0.0, abs=5e-6)}]
    assert not any("where its joint" in text for text in report["assumptions"])


def drawn_pocket(hole):
    ring = trimesh.creation.annulus(r_min=hole, r_max=0.03, height=DEPTH, sections=360)
    ring.apply_translation(AT + [0.0, 0.0, DEPTH / 2])
    return trimesh.util.concatenate([ring, collision.box(AT - [0.03, 0.03, 0.02], AT + [0.03, 0.03, 0.0])])


def test_the_cut_goes_out_to_the_room_the_drawn_shape_leaves():
    found, item = tube()
    drawn = drawn_pocket(HOLE)
    assert seats.room(drawn, item) == pytest.approx(HOLE - RADIUS, abs=2e-6)
    cut, record = seats.carve(pocket(6), found, drawn)
    walls = [mesh for _, mesh in cut[1:]]
    room = HOLE - RADIUS
    assert record["S1"]["margin_m"] == pytest.approx(seats.FIT * room, abs=2e-6)
    assert max(seats.reach(mesh, item) for mesh in walls) == pytest.approx(-seats.FIT * room, abs=2e-6)
    ring = AT + [[(HOLE + 1e-5) * math.cos(t), (HOLE + 1e-5) * math.sin(t), DEPTH / 2] for t in np.linspace(0, 2 * math.pi, 720, endpoint=False)]
    assert touched(walls, np.array(ring), 2e-5)
    near, said = seats.carve(pocket(24), found, drawn)
    assert max(seats.reach(mesh, item) for _, mesh in pocket(24)[1:]) < -3e-4 and said["S1"]["depth_m"] == 0.0
    assert max(seats.reach(mesh, item) for _, mesh in near[1:]) == pytest.approx(-seats.FIT * room, abs=2e-6)
    assert seats.carve(pocket(24), found)[1] == {}
    tight, same = seats.carve(pocket(6), found, drawn_pocket(RADIUS + 5e-5))
    assert same["S1"]["margin_m"] == seats.MARGIN_M and seats.room(drawn_pocket(RADIUS + 5e-5), item) is None
    plain, _ = seats.carve(pocket(6), found)
    assert all(np.array_equal(a.vertices, b.vertices) for (_, a), (_, b) in zip(tight, plain, strict=True))
    assert seats.room(collision.box(AT + [0.1, 0.1, 0.0], AT + [0.2, 0.2, 0.05]), item) is None
    through = collision.box(AT - [0.002, 0.002, -0.01], AT + [0.002, 0.002, 0.02])
    assert seats.room(through, item) is None


def test_a_ramp_that_starts_at_the_edge_of_the_item_is_not_cut():
    found = seats.resolve([{"id": "S1", "item": "slide", "shape": "box", "size_mm": [1, 25, 75], "at_mm": [0, 0, 0]}], np.eye(3))
    ramps = [collision.hull(np.array([[sign * x, y, z] for x, z in ((0.45, -4), (0.45, -0.04), (1.7, 0.96), (1.7, -4)) for y in (-12.5, 12.5)]) / 1000)
             for sign in (1, -1)]
    leaves = [collision.box(np.array([x, -12.5, 0.8]) / 1000, np.array([x + 2, 12.5, 23]) / 1000) for x in (0.75, -2.75)]
    pieces = [({"rack"}, mesh) for mesh in (*ramps, *leaves)]
    cut, record = seats.carve(pieces, found, trimesh.util.concatenate([*ramps, *leaves]))
    assert record == {} and [mesh for _, mesh in cut] == [mesh for _, mesh in pieces]
