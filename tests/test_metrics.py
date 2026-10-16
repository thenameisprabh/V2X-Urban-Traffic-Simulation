"""
Tests for the real metrics pipeline: SimulationEngine.get_metrics() and the
GET /api/metrics endpoint (server.py).

Style matches tests/test_ica_conflict.py — vehicles are placed directly
(bypassing spawn_agents' randomness) so behaviour is exactly known, then a
real engine.update()/.get_state() cycle is run and the actual output is
inspected. No mocking of the metrics logic itself.
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import server
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine, Vehicle

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0  # matches server.py's DELTA_TIME (60 Hz)


def make_engine():
    road_network = RoadNetwork()
    road_network.load_from_json(str(MAP_PATH))
    return SimulationEngine(road_network)


def place_vehicle(engine, vid, lane_id, dist_to_stop_m, speed_mps, vehicle_type="car"):
    """Places a vehicle an exact distance before a stop line on `lane_id`,
    moving at an exact speed.

    The stop line used is the first one on this lane that actually has
    `dist_to_stop_m` of lane behind it. It used to be unconditionally the
    FIRST stop line on the lane, which silently assumed every lane on the
    map begins at least `dist_to_stop_m` before its first junction. That
    stopped being true once stop lines were set back 13 m clear of the
    conflict box: lane_main_ew_2's first stop line sits 57.0 m from the
    start of the lane, so a 60 m setback resolved to a negative position
    and the assert below fired.

    Choosing a stop line with the runway to honour the request keeps the
    requested distance EXACT -- which is what the ICA-style tests in this
    file measure their time-to-collision from -- instead of clamping the
    distance, which would silently change those numbers. Only which stop
    line is used changes, and only when the first one is too close to the
    start of the lane.
    """
    lane = engine.road_network.get_lane(lane_id)
    road = engine.road_network.get_road(lane.road_id)
    road_length = engine.road_network.get_road_length(road)

    stops = engine.road_network.lane_stops.get(lane_id) or []
    assert stops, f"{lane_id} has no stop lines at all"

    required_t = dist_to_stop_m / road_length
    usable = [(iid, t) for iid, t in stops if t >= required_t]
    assert usable, (
        f"{lane_id} is only {stops[-1][1] * road_length:.1f} m long before its "
        f"last stop line -- no stop line has {dist_to_stop_m} m of runway"
    )
    _intersection_id, t = usable[0]
    position = t - required_t
    assert position >= 0.0, "test setup places vehicle before lane start"

    vehicle = Vehicle(
        id=vid,
        lane_id=lane_id,
        position=position,
        speed=speed_mps / road_length,
        vehicle_type=vehicle_type,
    )
    engine.vehicles.append(vehicle)
    return vehicle


# ------------------------------------------------------------------ #
# ENGINE-LEVEL: get_metrics()                                        #
# ------------------------------------------------------------------ #

def test_zero_vehicles_reports_honest_empty_state():
    """With 0 vehicles and no get_state() call ever made, nothing should
    be fabricated: counts are 0 and pdr is None (not a fake 100%)."""
    engine = make_engine()
    m = engine.get_metrics()

    assert m["vehicles"]["active"] == 0
    assert m["vehicles"]["emergency"] == 0
    assert m["vehicles"]["average_speed_mps"] == 0.0
    assert m["vehicles"]["stopped"] == 0
    assert m["vehicles"]["queue_length"] == 0
    assert m["v2x"]["messages_total"] == 0
    assert m["v2x"]["messages_per_second"] == 0.0
    assert m["v2x"]["pdr"] is None
    assert m["v2x"]["average_latency_ms"] == 0.0
    assert m["safety"]["ica_conflicts"] == 0
    assert m["safety"]["ica_active"] == 0
    assert m["safety"]["signal_violations"] == 0


def test_zero_vehicles_still_generates_map_and_spat_traffic():
    """Infrastructure messages (SPAT every tick, MAP periodically) are
    generated even with no vehicles -- get_state() must still be safe to
    call, and metrics must reflect the (undelivered, no-one-in-range)
    messages honestly rather than staying at 0 forever."""
    engine = make_engine()
    engine.update(DT)
    engine.get_state()

    m = engine.get_metrics()
    assert m["v2x"]["messages_total"] > 0
    # No vehicles anywhere in range -> SPAT can't be delivered to anyone.
    assert m["v2x"]["delivered"] < m["v2x"]["messages_total"]


def test_active_vehicle_count_matches_actual_simulation():
    engine = make_engine()
    engine.spawn_agents({"vehicles": 25})
    engine.update(DT)
    engine.get_state()

    m = engine.get_metrics()
    assert m["vehicles"]["active"] == 25 == len(engine.vehicles)


def test_average_speed_uses_real_metres_per_second_not_raw_fraction():
    engine = make_engine()
    place_vehicle(engine, "veh_a", "lane_main_ns_1", 60.0, 20.0)
    engine.update(DT)

    m = engine.get_metrics()
    # Raw vehicle.speed is a tiny lane-fraction/s value (~0.02); the
    # metrics average must be the real m/s conversion, close to 20.0,
    # not the raw fraction.
    assert m["vehicles"]["average_speed_mps"] == pytest.approx(20.0, rel=0.05)


def test_emergency_vehicle_counted_correctly():
    engine = make_engine()
    place_vehicle(engine, "veh_emergency", "lane_main_ns_1", 60.0, 15.0, vehicle_type="emergency")
    place_vehicle(engine, "veh_car", "lane_main_ew_2", 60.0, 15.0)
    engine.update(DT)

    m = engine.get_metrics()
    assert m["vehicles"]["active"] == 2
    assert m["vehicles"]["emergency"] == 1


def test_queue_length_counts_vehicles_blocked_behind_a_leader():
    """A leader stopped at a red plus a follower right on its bumper
    should show up as a real queue -- but a single lone stopped vehicle
    with no one behind it should not count as 'queued'."""
    engine = make_engine()
    place_vehicle(engine, "veh_leader", "lane_main_ns_1", 6.0, 0.0)
    place_vehicle(engine, "veh_follower", "lane_main_ns_1", 9.0, 10.0)

    engine.update(DT)
    m = engine.get_metrics()

    # Follower is within FOLLOWING_HARD_STOP_GAP_M (5.0m) of the leader
    # -> hard following factor 0.0 -> genuinely queued.
    assert m["vehicles"]["queue_length"] >= 1
    assert m["vehicles"]["stopped"] >= 1


def test_lone_stopped_vehicle_is_not_a_queue():
    engine = make_engine()
    place_vehicle(engine, "veh_alone", "lane_main_ns_1", 2.0, 0.0)
    engine.update(DT)

    m = engine.get_metrics()
    assert m["vehicles"]["stopped"] == 1
    assert m["vehicles"]["queue_length"] == 0


def test_ica_conflict_reflected_in_safety_metrics():
    engine = make_engine()
    place_vehicle(engine, "veh_a", "lane_main_ns_1", 60.0, 20.0)  # TTC = 3.0s
    place_vehicle(engine, "veh_b", "lane_main_ew_1", 60.0, 20.0)  # TTC = 3.0s

    engine.update(DT)
    m = engine.get_metrics()

    assert m["safety"]["ica_active"] == 1 == len(engine._active_ica)
    assert m["safety"]["ica_conflicts"] == 1

    # Conflict clears once the sender leaves -> ica_active drops, but the
    # lifetime counter never decreases.
    sender_id = engine._active_ica[0]["sender_uid"]
    engine.vehicles = [v for v in engine.vehicles if v.id != sender_id]
    engine.update(DT)
    m2 = engine.get_metrics()

    assert m2["safety"]["ica_active"] == 0
    assert m2["safety"]["ica_conflicts"] == 1  # lifetime count preserved


def test_signal_violations_are_measured_not_asserted():
    """`signal_violations` must come from the independent detector
    (src/safety/signal_compliance.py), not from a hard-coded 0.

    Compliance is still enforced deterministically by _signal_speed_factor,
    so the expected value is 0 -- but the test checks that the number is
    *wired to a detector that could report otherwise*, by driving the
    detector directly with a vehicle that does cross a red stop line and
    confirming the count rises."""
    engine = make_engine()
    place_vehicle(engine, "veh_a", "lane_main_ns_1", 5.0, 0.0)
    engine.update(DT)

    metrics = engine.get_metrics()["safety"]
    assert metrics["signal_violations"] == 0
    # It is the detector's number, not a literal.
    assert (metrics["signal_violations"]
            is engine.signal_compliance.red_light_violations
            or metrics["signal_violations"]
            == engine.signal_compliance.red_light_violations)
    # And the detector reports its full breakdown.
    breakdown = metrics["signal_compliance"]
    for key in ("red_light_violations", "valid_stops", "green_releases",
                "yellow_crossings", "committed_yellow_crossings",
                "emergency_exceptions", "stop_line_crossings"):
        assert key in breakdown


def test_signal_compliance_detector_can_report_a_violation():
    """The detector is not a constant: given a vehicle that crosses a stop
    line while its own group is RED and it never committed on yellow, the
    count rises. Without this, `signal_violations == 0` would be
    indistinguishable from the hard-coded 0 it replaced."""
    engine = make_engine()
    detector = engine.signal_compliance
    rn = engine.road_network
    im = engine.intersection_manager

    # Find a lane with a stop line ahead, and force that group to RED.
    target = None
    for lane_id, stops in rn.lane_stops.items():
        for intersection_id, stop_t in stops:
            if 0.05 < stop_t < 0.95:
                group = rn.get_lane_group(lane_id, intersection_id)
                if group:
                    target = (lane_id, intersection_id, stop_t, group)
                    break
        if target:
            break
    assert target is not None, "map has no usable signalised stop line"
    lane_id, intersection_id, stop_t, group = target

    # Park the controller on a phase where this group is RED.
    intersection = rn.get_intersection(intersection_id)
    red_idx = next(i for i, p in enumerate(intersection.phases)
                   if (p.direction or "").upper() != group
                   or (p.state or "").upper() == "RED")
    im.current_phases[intersection_id] = red_idx
    im.phase_timers[intersection_id] = 0.0
    assert im.get_signal_state(intersection_id, group) == "RED"

    class FakeVehicle:
        id = "runner"
        type = "car"
        speed = 0.01
        committed_intersection_id = None
        last_transition_tick = None
        last_transition_intersection_id = None

        def __init__(self, lane_id, position):
            self.lane_id = lane_id
            self.position = position

    runner = FakeVehicle(lane_id, stop_t - 0.01)
    before = detector.red_light_violations
    detector.observe_before([runner])
    runner.position = stop_t + 0.01          # drove straight over the line
    detector.observe_after([runner], time=1.0, tick=1)

    assert detector.red_light_violations == before + 1
    assert detector.violations[-1].intersection_id == intersection_id


def test_messages_per_second_is_independent_of_polling():
    """messages_per_second measures what the SIMULATION transmitted.

    Replaced 2026-09-28. The previous test,
    test_messages_per_second_increases_with_more_polling, required the
    rate to RISE when get_state() was called more often -- because
    get_state() used to be where messages were created, so the reported
    message rate depended on how often a browser polled. The AI pass moved
    message generation into the simulation tick (src/v2x_bus.py), as the
    brief required ("rendering must NOT be what creates them"), which makes
    that assertion false by design. The old test is kept in
    attic/pre_ai_2026_09_28/tests/test_metrics.py.orig.

    Same scenario as before; the assertion is now the invariant that
    replaced it: polling every tick or never gives the same, non-zero rate.
    """
    engine = make_engine()
    place_vehicle(engine, "veh_a", "lane_main_ns_1", 60.0, 20.0)
    for _ in range(30):
        engine.update(DT)
    engine.get_state()
    rate_light = engine.get_metrics()["v2x"]["messages_per_second"]

    engine2 = make_engine()
    place_vehicle(engine2, "veh_a", "lane_main_ns_1", 60.0, 20.0)
    for _ in range(30):
        engine2.update(DT)
        engine2.get_state()  # polled every tick this time
    rate_heavy = engine2.get_metrics()["v2x"]["messages_per_second"]

    assert rate_light > 0
    assert rate_heavy == rate_light


def test_pdr_between_zero_and_one_when_messages_exist():
    engine = make_engine()
    engine.spawn_agents({"vehicles": 10})
    for _ in range(10):
        engine.update(DT)
        engine.get_state()

    pdr = engine.get_metrics()["v2x"]["pdr"]
    assert pdr is not None
    assert 0.0 <= pdr <= 1.0


def test_get_metrics_is_deterministic_not_random():
    """Calling get_metrics() twice with no state change must return the
    exact same numbers -- proof nothing here is randomised."""
    engine = make_engine()
    engine.spawn_agents({"vehicles": 12})
    engine.update(DT)
    engine.get_state()

    m1 = engine.get_metrics()
    m2 = engine.get_metrics()
    assert m1 == m2


def test_large_vehicle_count_above_old_serialization_cap():
    """The old >20 vehicle serialization cap is gone; metrics must scale
    with it too."""
    engine = make_engine()
    engine.spawn_agents({"vehicles": 40})
    engine.update(DT)
    engine.get_state()

    m = engine.get_metrics()
    assert m["vehicles"]["active"] == 40


# ------------------------------------------------------------------ #
# SERVER-LEVEL: GET /api/metrics                                     #
# ------------------------------------------------------------------ #

class DummyMetricsEngine:
    def get_metrics(self):
        return {
            "simulation_time": 12.34,
            "simulation_ticks": 740,
            "vehicles": {
                "active": 3,
                "emergency": 1,
                "average_speed_mps": 9.5,
                "stopped": 1,
                "queue_length": 0,
            },
            "pedestrians": {
                "active": 4,
                "crossing": 1,
                "waiting": 1,
                "vehicles_yielding": 1,
            },
            "v2x": {
                "messages_total": 555,
                "messages_per_second": 42.1,
                "delivered": 500,
                "pdr": 0.9009,
                "average_latency_ms": 0.0,
                "events": {
                    "total_events": 7,
                    "total_responses": 19,
                    "active_events": 2,
                    "window_size": 7,
                },
            },
            "emergency": {
                "active_missions": 1,
                "total_missions": 3,
                "missions": [{"vehicle_id": "vehicle_0007", "state": "RESPONDING"}],
            },
            "safety": {
                "ica_conflicts": 2,
                "ica_active": 1,
                "signal_violations": 0,
                "collisions": 0,
                "near_misses": 0,
                "min_separation_m": None,
            },
        }


def test_api_metrics_endpoint_returns_real_engine_data():
    server.simulation_engine = DummyMetricsEngine()

    response = asyncio.run(server.get_metrics())
    payload = json.loads(response.body)

    assert payload["status"] == "ok"
    assert "timestamp" in payload
    assert payload["simulation_time"] == 12.34
    assert payload["simulation_ticks"] == 740
    assert payload["vehicles"]["active"] == 3
    assert payload["vehicles"]["emergency"] == 1
    assert payload["v2x"]["messages_total"] == 555
    assert payload["v2x"]["pdr"] == pytest.approx(0.9009)
    assert payload["safety"]["ica_active"] == 1
    assert payload["pedestrians"]["active"] == 4
    # Causal-ledger and emergency-mission sections must be passed through
    # verbatim -- they are what the V2X event panel and the emergency
    # readout are driven from.
    assert payload["v2x"]["events"]["total_responses"] == 19
    assert payload["emergency"]["active_missions"] == 1
    assert payload["emergency"]["missions"][0]["vehicle_id"] == "vehicle_0007"


def test_api_metrics_endpoint_errors_cleanly_when_engine_missing():
    server.simulation_engine = None

    response = asyncio.run(server.get_metrics())
    assert response.status_code == 500
    payload = json.loads(response.body)
    assert payload["status"] == "error"


def test_api_metrics_matches_api_state_vehicle_count():
    """End-to-end sanity: /api/metrics' active vehicle count must agree
    with what /api/state actually serializes for the same engine."""
    road_network = RoadNetwork()
    road_network.load_from_json(str(MAP_PATH))
    engine = SimulationEngine(road_network)
    engine.spawn_agents({"vehicles": 15})
    engine.update(DT)
    engine.get_state()

    server.simulation_engine = engine
    server.road_network = road_network

    state_response = asyncio.run(server.get_state())
    state_payload = json.loads(state_response.body)

    metrics_response = asyncio.run(server.get_metrics())
    metrics_payload = json.loads(metrics_response.body)

    assert metrics_payload["vehicles"]["active"] == len(state_payload["vehicles"]) == 15
