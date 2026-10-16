"""
Phase 2C: kinematic prediction, the tick-driven V2X bus, and the AI
context builder (LiDAR x V2X fusion).
"""

import contextlib
import copy
import io
import math
import random
from pathlib import Path

import pytest

from src.ai.context_builder import ContextBuilder, canonical_json, context_hash
from src.ai.predictor import CONFLICT_DISTANCE_M, HORIZONS_S, Predictor
from src.perception import KESKUSTORI_RSU_POSITION, PerceptionSystem
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
from src.v2x_bus import V2XMessageBus, movement_between
from src.v2x_channel import ChannelConfig

MAP_PATH = Path(__file__).resolve().parents[1] / "data" / "maps" / "keskustori.json"
RSU = "rsu_keskustori"


@pytest.fixture(scope="module")
def network():
    rn = RoadNetwork()
    with contextlib.redirect_stdout(io.StringIO()):
        rn.load_from_json(str(MAP_PATH))
    return rn


@pytest.fixture(scope="module")
def predictor(network):
    return Predictor(network)


def _engine(seed, vehicles=40, pedestrians=20, channel=None):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json(str(MAP_PATH))
        e = SimulationEngine(rn)
        if channel is not None:
            e.configure_v2x(channel)
        e.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
    return e


def _state(e):
    return ([(v.id, v.lane_id, v.position, v.speed) for v in e.vehicles],
            [(p.id, p.state, p.position) for p in e.pedestrians])


# ── predictor ───────────────────────────────────────────────────────────

def test_lane_following_on_forward_and_backward_lanes(predictor):
    north = predictor.predict_object({
        "id": "n", "cls": "VEHICLE", "position": (197.5, 100.0),
        "velocity": (0.0, 10.0), "association": {"lane_id": "lane_main_ns_1"}}, 0)
    south = predictor.predict_object({
        "id": "s", "cls": "VEHICLE", "position": (202.5, 300.0),
        "velocity": (0.0, -10.0), "association": {"lane_id": "lane_main_ns_2"}}, 0)
    assert north.model == south.model == "lane_following"
    assert north.at(2.0)[1:3] == pytest.approx((197.5, 120.0), abs=0.05)
    # backward lanes store their centreline already reversed: must not flip
    assert south.at(2.0)[1:3] == pytest.approx((202.5, 280.0), abs=0.05)


def test_every_required_horizon_is_reported(predictor):
    p = predictor.predict_object({"id": "a", "cls": "VEHICLE",
                                  "position": (0.0, 0.0),
                                  "velocity": (5.0, 0.0)}, 0).to_dict()
    assert [h["horizon_s"] for h in p["horizons"]] == list(HORIZONS_S)
    for h in (1.0, 2.0, 3.0, 5.0):
        assert h in HORIZONS_S
    sig = [h["sigma_m"] for h in p["horizons"]]
    conf = [h["confidence"] for h in p["horizons"]]
    assert sig == sorted(sig)
    assert conf == sorted(conf, reverse=True)
    assert p["model_kind"] == "deterministic_kinematic"


def test_braking_vehicle_prediction_never_reverses(predictor):
    p = predictor.predict_object({"id": "b", "cls": "VEHICLE",
                                  "position": (197.5, 100.0),
                                  "velocity": (0.0, 6.0), "accel_long": -4.0,
                                  "association": {"lane_id": "lane_main_ns_1"}}, 0)
    stop_z = 100.0 + 6.0 ** 2 / (2 * 4.0)
    assert p.at(5.0)[2] == pytest.approx(stop_z, abs=0.1)
    assert p.at(5.0)[4] == pytest.approx(0.0, abs=1e-6)


def test_pedestrian_crossing_path_stops_at_far_kerb(predictor):
    p = predictor.predict_object({"id": "p", "cls": "PEDESTRIAN",
                                  "position": (195.0, 210.0),
                                  "velocity": (1.2, 0.0),
                                  "association": {"crosswalk_id": "crosswalk_main_ns"}}, 0)
    assert p.model == "crossing_path"
    assert p.at(5.0)[1] == pytest.approx(201.0, abs=0.05)
    assert p.at(20.0)[1] <= 206.5 + 1e-6
    t = predictor.crossing_completion_s("crosswalk_main_ns", (195.0, 210.0), (1.2, 0.0))
    assert t == pytest.approx(11.5 / 1.2, abs=0.01)


def test_vehicle_pedestrian_conflict_is_predicted_with_time(predictor):
    car = predictor.predict_object({"id": "car", "cls": "VEHICLE",
                                    "position": (197.5, 190.0),
                                    "velocity": (0.0, 8.0),
                                    "association": {"lane_id": "lane_main_ns_1"}}, 0)
    ped = predictor.predict_object({"id": "ped", "cls": "PEDESTRIAN",
                                    "position": (194.0, 209.0),
                                    "velocity": (1.2, 0.0),
                                    "association": {"crosswalk_id": "crosswalk_main_ns"}}, 0)
    conflicts = predictor.conflicts([car, ped])
    assert len(conflicts) == 1
    c = conflicts[0]
    assert c.kind == "vehicle_pedestrian"
    assert 1.5 < c.time_to_conflict_s < 3.0
    assert c.min_distance_m < 2.5
    assert 0.0 < c.probability <= 1.0


def test_conflict_thresholds_cover_every_sorted_class_pair():
    # regression: the table was once keyed ("VEHICLE","PEDESTRIAN") while
    # lookups used the sorted pair, silently skipping every such conflict
    for pair in CONFLICT_DISTANCE_M:
        assert tuple(sorted(pair)) == pair
    assert ("PEDESTRIAN", "VEHICLE") in CONFLICT_DISTANCE_M


def test_far_apart_paths_produce_no_conflict(predictor):
    a = predictor.predict_object({"id": "a", "cls": "VEHICLE", "position": (0, 0),
                                  "velocity": (10, 0)}, 0)
    b = predictor.predict_object({"id": "b", "cls": "VEHICLE", "position": (0, 50),
                                  "velocity": (10, 0)}, 0)
    assert predictor.conflicts([a, b]) == []


def test_queue_forecast_model(predictor):
    q = {"count": 4}
    red = predictor.queue_forecast(q, [(20, 10), (200, 10)], "RED", 10.0, 5.0)
    assert red["arrivals"] == 1 and red["departures"] == 0 and red["forecast"] == 5
    green = predictor.queue_forecast(q, [], "GREEN", 30.0, 5.0)
    assert green["departures"] == 1 and green["forecast"] == 3


def test_movement_classification():
    assert movement_between(0.0, 0.1) == "straight"
    assert movement_between(0.0, math.pi / 2) == "left"
    assert movement_between(0.0, -math.pi / 2) == "right"
    assert movement_between(0.0, math.pi) == "uturn"


# ── V2X bus ─────────────────────────────────────────────────────────────

def test_bsm_and_eva_generated_headless_without_get_state():
    e = _engine(7)
    e.get_state = lambda: (_ for _ in ()).throw(AssertionError("get_state called"))
    bus = V2XMessageBus(seed=7, fixed_receivers={RSU: KESKUSTORI_RSU_POSITION})
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(240):
            e.update(1 / 60)
            if i == 30:
                e.spawn_emergency_response("intersection_main")
            bus.step(e)
    assert bus.stats["generated_BSM"] > 0
    assert bus.stats["generated_EVA"] > 0
    bsm = bus.on_air["BSM"][0].payload
    for field in ("vehicle_id", "timestamp", "position", "lane_id", "speed_mps",
                  "heading_rad", "acceleration_mps2", "emergency_state"):
        assert field in bsm
    eva = bus.on_air["EVA"][0].payload
    for field in ("vehicle_id", "timestamp", "position", "lane_id", "speed_mps",
                  "heading_rad", "route", "priority_state",
                  "intended_intersection"):
        assert field in eva
    # rate: 10 Hz in simulation time -> 40 rounds in 4 s
    assert bus.stats["generated_BSM"] / len(e.vehicles) == pytest.approx(40, abs=2)


def test_bsm_payload_matches_engine_state():
    e = _engine(3, vehicles=20, pedestrians=5)
    bus = V2XMessageBus(seed=3)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(60):
            e.update(1 / 60)
        bus.step(e)
    v = e.vehicles[0]
    m = next(m for m in bus.on_air["BSM"] if m.sender_id == v.id)
    pos, heading = e._resolve_vehicle_pose(v)
    assert m.payload["position"] == pytest.approx(list(pos), abs=1e-3)
    assert m.payload["speed_mps"] == pytest.approx(e._vehicle_speed_mps(v), abs=1e-3)
    assert m.payload["lane_id"] == v.lane_id


def test_range_is_obeyed():
    e = _engine(5)
    bus = V2XMessageBus(seed=5, fixed_receivers={RSU: KESKUSTORI_RSU_POSITION})
    with contextlib.redirect_stdout(io.StringIO()):
        e.update(1 / 60)
    bus.step(e)
    pos = {v.id: e._resolve_vehicle_pose(v)[0] for v in e.vehicles}
    pos[RSU] = KESKUSTORI_RSU_POSITION
    reach = bus.channel.radio_range_m(80.0)
    for m in bus.on_air["BSM"]:
        for rid in m.receivers:
            assert math.dist(m.pos, pos[rid]) <= reach + 1e-6


def test_packet_loss_drops_the_configured_share():
    e = _engine(9, channel=ChannelConfig(packet_loss=0.4))
    bus = V2XMessageBus(seed=9)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(300):
            e.update(1 / 60)
            bus.step(e)
    offered = bus.stats["delivered"] + bus.stats["dropped_packet_loss"]
    share = bus.stats["dropped_packet_loss"] / offered
    assert offered > 1000
    assert share == pytest.approx(0.4, abs=0.03)


def test_latency_delays_inbox_delivery():
    e = _engine(4, channel=ChannelConfig(latency_ms=200.0))
    bus = V2XMessageBus(seed=4, fixed_receivers={RSU: KESKUSTORI_RSU_POSITION})
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(120):
            e.update(1 / 60)
            bus.step(e)
    entries = bus.inbox(RSU)
    assert entries
    assert min(x["latency_s"] for x in entries) >= 0.2 - 1e-6


def test_bus_does_not_change_the_simulation_even_when_lossy():
    lossy = ChannelConfig(packet_loss=0.3, latency_ms=50.0)
    plain = _engine(11, channel=copy.deepcopy(lossy))
    watched = _engine(11, channel=copy.deepcopy(lossy))
    bus = V2XMessageBus(seed=11, fixed_receivers={RSU: KESKUSTORI_RSU_POSITION})
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(360):
            if i == 20:
                for eng in (plain, watched):
                    s = random.getstate()
                    eng.spawn_emergency_response("intersection_main")
                    random.setstate(s)

            s = random.getstate()
            plain.update(1 / 60)
            after = random.getstate()
            random.setstate(s)
            watched.update(1 / 60)
            bus.step(watched)
            assert random.getstate() == after
    assert _state(plain) == _state(watched)
    assert plain.v2x_channel.statistics() == watched.v2x_channel.statistics()


# ── context ─────────────────────────────────────────────────────────────

def _run_stack(seed, ticks=600, channel=None, dispatch_at=120):
    e = _engine(seed, vehicles=70, pedestrians=40, channel=channel)
    ps = PerceptionSystem(seed=seed, road_network=e.road_network)
    bus = V2XMessageBus(seed=seed, fixed_receivers={RSU: KESKUSTORI_RSU_POSITION})
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(ticks):
            e.update(1 / 60)
            if i == dispatch_at:
                e.spawn_emergency_response("intersection_main")
            for v in e.vehicles:
                if v.type == "emergency" and v.id not in bus.inboxes:
                    bus.subscribe_vehicle(v.id)
            bus.step(e)
            ps.step(e)
    return e, ps, bus, ContextBuilder(e.road_network, Predictor(e.road_network))


@pytest.fixture(scope="module")
def stack():
    return _run_stack(7)


def test_context_is_built_from_perception_and_v2x_only(stack):
    e, ps, bus, cb = stack
    ctx = cb.junction_context(e, ps, bus, "intersection_main", RSU, RSU)
    frame = ps.latest[RSU]
    track_ids = {t.track_id for t in frame.tracks}
    heard = {m.sender_id for entry in bus.inbox(RSU) for m in [entry["message"]]}
    for o in ctx["objects"]:
        assert o["sources"]
        if "lidar" in o["sources"]:
            assert o["lidar_track_id"] in track_ids
        if "v2x" in o["sources"]:
            assert o["v2x_sender_id"] in heard
    assert ctx["schema"] == "keskustori.ai_context.v1"
    assert ctx["signals"] and ctx["signals"][0]["intersection_id"] == "intersection_main"
    assert ctx["map"]["legal_movements"]
    assert len(canonical_json(ctx)) < 40000


def test_emergency_vehicle_reaches_the_context_through_eva(stack):
    e, ps, bus, cb = stack
    ctx = cb.junction_context(e, ps, bus, "intersection_main", RSU, RSU)
    amb = [v.id for v in e.vehicles if v.type == "emergency"]
    assert amb
    assert [x["vehicle_id"] for x in ctx["emergency"]] == amb
    ego = cb.ego_context(e, ps, bus, amb[0])
    assert ego["ego"]["vehicle_id"] == amb[0]
    assert ego["ego"]["source"] == "ego self-knowledge"
    assert ego["scope"]["sensor_id"] == f"lidar_{amb[0]}"


def test_context_hash_is_stable_and_sensitive(stack):
    e, ps, bus, cb = stack
    a = cb.junction_context(e, ps, bus, "intersection_main", RSU, RSU)
    b = cb.junction_context(e, ps, bus, "intersection_main", RSU, RSU)
    assert a["context_hash"] == b["context_hash"] == context_hash(a)
    changed = copy.deepcopy(a)
    changed["objects"][0]["speed_mps"] = (changed["objects"][0]["speed_mps"] or 0) + 0.01
    assert context_hash(changed) != a["context_hash"]


def test_without_v2x_objects_are_lidar_only():
    e, ps, bus, cb = _run_stack(7, ticks=240, channel=ChannelConfig.disabled(),
                                dispatch_at=10 ** 9)
    ctx = cb.junction_context(e, ps, bus, "intersection_main", RSU, RSU)
    assert ctx["objects"]
    assert all(o["fusion"] == "lidar_only" for o in ctx["objects"])
    assert ctx["signals"] == []
    assert ctx["controllable_vehicles"] == []


# ── vehicle fragments misclassified as pedestrians ──────────────────────

def test_pedestrian_inside_a_known_vehicle_footprint_is_a_fragment():
    veh = {"id": "car", "position": [100.0, 50.0], "reported_heading_rad": 0.0,
           "vehicle_type": "car"}
    inside = ContextBuilder._inside_footprint
    assert inside([101.5, 50.4], veh)          # on the car's own roof
    assert not inside([100.0, 52.0], veh)      # a person beside the door
    assert not inside([103.5, 50.0], veh)      # a person 1.25 m off the bumper
    assert not inside([101.0, 50.0], {**veh, "reported_heading_rad": None})


def test_fragment_suppression_is_reported_and_never_drops_pvm_senders(stack):
    e, ps, bus, cb = stack
    ctx = cb.junction_context(e, ps, bus, "intersection_main", RSU, RSU)
    notes = ctx["perception_notes"]["suppressed_vehicle_fragments"]
    ids = {o["id"] for o in ctx["objects"]}
    for n in notes:
        assert n["object"] not in ids and n["inside_vehicle"] in ids
