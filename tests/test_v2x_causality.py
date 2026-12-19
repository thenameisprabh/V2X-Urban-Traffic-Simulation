"""
V2X causality: message -> receiver -> response -> measurable state change.

These tests exist because "the system sends messages" and "communication
changes what vehicles do" are different claims, and only the second one is
worth demonstrating. Every test here asserts on a REAL state change
recorded by the engine at the tick it happened (src/v2x_events.py), not on
the existence of a message.

Vehicles are placed directly rather than spawned randomly, so what is being
tested is exactly known — same style as tests/test_ica_conflict.py.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork
from src.simulation_engine import (
    EVA_RANGE_M,
    EVA_YIELD_FACTOR,
    EVA_YIELD_RANGE_M,
    Pedestrian,
    SimulationEngine,
    Vehicle,
)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def make_engine():
    road_network = RoadNetwork()
    road_network.load_from_json(str(MAP_PATH))
    return SimulationEngine(road_network)


def place(engine, vid, lane_id, dist_to_stop_m, speed_mps, vehicle_type="car"):
    lane = engine.road_network.get_lane(lane_id)
    road = engine.road_network.get_road(lane.road_id)
    road_length = engine.road_network.get_road_length(road)
    upcoming = engine.road_network.get_upcoming_stop(lane_id, 0.0)
    assert upcoming is not None
    _ix, t = upcoming
    position = t - (dist_to_stop_m / road_length)
    assert position >= 0.0
    vehicle = Vehicle(id=vid, lane_id=lane_id, position=position,
                      speed=speed_mps / road_length, vehicle_type=vehicle_type)
    engine.vehicles.append(vehicle)
    return vehicle


# ------------------------------------------------------------------ #
# EVA: emergency vehicle -> nearby vehicles yield                    #
# ------------------------------------------------------------------ #

def test_eva_yield_range_equals_eva_broadcast_range():
    """A vehicle must not yield to an alert it never received.

    These were 300 m and 200 m respectively, so vehicles between the two
    distances slowed for an emergency vehicle whose EVA had not reached
    them — behaviour with a stated cause that was not true.
    """
    assert EVA_YIELD_RANGE_M == EVA_RANGE_M


def test_eva_causes_a_recorded_yield_with_real_speeds():
    engine = make_engine()
    responder = place(engine, "veh_responder", "lane_main_ns_1", 200.0, 12.0)
    place(engine, "veh_ev", "lane_main_ns_1", 120.0, 14.0, vehicle_type="emergency")

    speed_before = engine._vehicle_speed_mps(responder)
    engine.update(DT)
    speed_after = engine._vehicle_speed_mps(responder)

    # 1. The behaviour actually changed.
    assert speed_after < speed_before, "vehicle in EVA range did not slow"
    # 2026-11-16: the yield is a slow-down TO EVA_YIELD_FACTOR of free speed,
    # reached at a service-braking rate. It used to be applied in one tick
    # (asserted here as speed_after == speed_before * EVA_YIELD_FACTOR:
    # 12.0 -> 4.2 m/s in 16.7 ms, 468 m/s^2). The cause, the attribution and
    # the recorded speeds below are unchanged; the first tick is now one
    # tick of braking ...
    from src.simulation_engine import SERVICE_BRAKE_DECEL_MPS2
    assert speed_after == pytest.approx(
        speed_before - SERVICE_BRAKE_DECEL_MPS2 * DT, abs=1e-6)
    # ... and the vehicle is on its way down to the yield speed, never below
    # it because of the alert alone.
    assert speed_after > speed_before * EVA_YIELD_FACTOR

    # 2. The change is attributed to the emergency vehicle that caused it.
    events = engine.v2x_events.recent(10)
    eva = [e for e in events if e["type"] == "EVA"]
    assert eva, "no EVA event recorded for a yield caused by an emergency vehicle"

    responders = {r["id"]: r for r in eva[0]["responders"]}
    assert "veh_responder" in responders
    record = responders["veh_responder"]
    assert record["response"] == "YIELD"

    # 3. The recorded speeds are the real ones, not placeholders.
    assert record["speed_before_mps"] == pytest.approx(speed_before, abs=0.05)
    assert record["speed_after_mps"] == pytest.approx(speed_after, abs=0.05)


def test_vehicle_outside_eva_range_neither_yields_nor_is_recorded():
    import math

    engine = make_engine()
    # Eteläkatu runs along z=40, x 470..730 — the far corner of the map from
    # the Keskuskatu approach the emergency vehicle is on.
    # 120 m back from its own stop line, so the signal-approach ramp
    # (SIGNAL_APPROACH_DISTANCE_M = 30 m) cannot slow it either — anything
    # that changes its speed here would have to be the EVA.
    far = place(engine, "veh_far", "lane_etelakatu_1", 120.0, 12.0)
    ev = place(engine, "veh_ev", "lane_main_ns_1", 60.0, 14.0, vehicle_type="emergency")

    far_pos = engine._get_vehicle_world_pos(far)
    ev_pos = engine._get_vehicle_world_pos(ev)
    separation = math.hypot(far_pos[0] - ev_pos[0], far_pos[1] - ev_pos[1])
    assert separation > EVA_RANGE_M, (
        f"test setup places the vehicles only {separation:.0f} m apart, "
        f"inside the {EVA_RANGE_M} m alert range")

    before = engine._vehicle_speed_mps(far)
    engine.update(DT)

    assert engine._vehicle_speed_mps(far) == pytest.approx(before, rel=0.01)
    for event in engine.v2x_events.recent(10):
        assert "veh_far" not in {r["id"] for r in event["responders"]}


def test_emergency_vehicle_is_never_slowed_by_its_own_alert():
    engine = make_engine()
    ev = place(engine, "veh_ev", "lane_main_ns_1", 200.0, 14.0, vehicle_type="emergency")
    place(engine, "veh_other", "lane_main_ns_1", 150.0, 12.0)

    before = engine._vehicle_speed_mps(ev)
    engine.update(DT)
    assert engine._vehicle_speed_mps(ev) == pytest.approx(before, rel=0.01)


# ------------------------------------------------------------------ #
# The ledger's own contract                                          #
# ------------------------------------------------------------------ #

def test_responses_group_under_one_event_rather_than_one_per_tick():
    """One emergency vehicle passing through traffic must produce ONE
    event that accumulates responders, not 60 events a second."""
    engine = make_engine()
    place(engine, "veh_a", "lane_main_ns_1", 210.0, 12.0)
    place(engine, "veh_b", "lane_main_ns_1", 190.0, 12.0)
    place(engine, "veh_ev", "lane_main_ns_1", 120.0, 14.0, vehicle_type="emergency")

    for _ in range(120):
        engine.update(DT)

    eva = [e for e in engine.v2x_events.recent(20) if e["type"] == "EVA"]
    assert len(eva) == 1, f"expected one grouped EVA episode, got {len(eva)}"
    assert len(eva[0]["responders"]) >= 2


def test_ledger_is_bounded():
    """A long run must not accumulate unbounded event history."""
    from src.v2x_events import V2XEventLog

    log = V2XEventLog(max_events=5)
    for i in range(50):
        log.begin_tick(i * 100, i * 1.7)
        log.record_response("ICA", f"trigger_{i}", f"Vehicle trigger_{i}",
                            responder_id=f"veh_{i}", speed_before_mps=10.0,
                            speed_after_mps=2.0)
        log.end_tick()

    assert len(log.recent(100)) == 5
    assert log.summary()["total_events"] == 50   # lifetime count is preserved


def test_ledger_keeps_the_most_severe_slowdown_per_responder():
    from src.v2x_events import V2XEventLog

    log = V2XEventLog()
    log.begin_tick(1, 0.1)
    log.record_response("EVA", "ev", "Ambulance", "veh_1", 10.0, 4.0)
    log.end_tick()
    log.begin_tick(2, 0.2)
    log.record_response("EVA", "ev", "Ambulance", "veh_1", 12.0, 1.0)
    log.end_tick()

    responder = log.recent(1)[0]["responders"][0]
    assert responder["speed_before_mps"] == 12.0   # fastest it was going
    assert responder["speed_after_mps"] == 1.0     # slowest it was brought to


# ------------------------------------------------------------------ #
# PVM: pedestrian -> vehicle yields                                  #
# ------------------------------------------------------------------ #

def test_crossing_pedestrian_causes_a_recorded_vehicle_yield():
    engine = make_engine()
    rn = engine.road_network

    lane_id, entries = next((lid, e) for lid, e in rn.lane_crosswalks.items() if e)
    crosswalk_id, t = entries[0]
    geom = rn.crosswalk_geometry.get(crosswalk_id)
    if geom is None:
        pytest.skip("first lane crossing has no walkable geometry on this map")

    road = rn.get_road(rn.get_lane(lane_id).road_id)
    road_length = rn.get_road_length(road)
    vehicle = Vehicle(id="veh_yielder", lane_id=lane_id,
                      position=max(0.0, t - 12.0 / road_length),
                      speed=10.0 / road_length)
    engine.vehicles.append(vehicle)

    ped = Pedestrian(id="ped_crosser", sidewalk_id=geom["sidewalk_a"],
                     position=geom["t_a"])
    ped.state = "CROSSING"
    ped.crosswalk_id = crosswalk_id
    ped.cross_from = geom["a"]
    ped.cross_to = geom["b"]
    ped.cross_progress = 0.5
    engine.pedestrians.append(ped)

    before = engine._vehicle_speed_mps(vehicle)
    engine.update(DT)
    after = engine._vehicle_speed_mps(vehicle)

    assert after < before, "vehicle did not slow for a pedestrian on its crossing"

    pvm = [e for e in engine.v2x_events.recent(10) if e["type"] == "PVM"]
    assert pvm, "no PVM event recorded for a pedestrian-caused yield"
    assert "veh_yielder" in {r["id"] for r in pvm[0]["responders"]}
    assert pvm[0]["trigger_id"] == "ped_crosser"


# ------------------------------------------------------------------ #
# The live map flag must agree with the ledger                       #
# ------------------------------------------------------------------ #

def test_state_marks_exactly_the_vehicles_the_ledger_records():
    """/api/state's `yielding` flag drives the on-map highlight, and the
    ledger drives the event panel. If they disagree, the panel names one
    vehicle while the map highlights another."""
    engine = make_engine()
    place(engine, "veh_responder", "lane_main_ns_1", 200.0, 12.0)
    place(engine, "veh_ev", "lane_main_ns_1", 120.0, 14.0, vehicle_type="emergency")

    engine.update(DT)
    state = engine.get_state()

    flagged = {v["uid"] for v in state["vehicles"] if v.get("yielding")}
    assert "veh_responder" in flagged
    assert "veh_ev" not in flagged

    recorded = {
        r["id"]
        for event in engine.v2x_events.active()
        for r in event["responders"]
        if not r["id"].startswith("signal:")
    }
    assert flagged <= recorded, "map highlights a vehicle the ledger has no record of"
