"""
Tests for Phase 12 — causally effective ICA (real conflict detection +
yield response). See simulation_engine.py's _detect_ica_conflicts and the
SimulationEngine class docstring's "Phase 12" note.

Each test places vehicles directly (bypassing spawn_agents' randomness) at
a controlled distance-to-stop-line and speed, so the resulting
time-to-conflict is known exactly, then runs one real engine.update() tick
and inspects the actual detector output / vehicle speeds / get_state()
messages -- no mocking of the engine itself.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork
from src.simulation_engine import (
    VEHICLE_MAX_ACCEL_MPS2, SimulationEngine, Vehicle,
)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0  # matches server.py's DELTA_TIME (60 Hz)


def make_engine():
    road_network = RoadNetwork()
    road_network.load_from_json(str(MAP_PATH))
    return SimulationEngine(road_network)


def place_vehicle(engine, vid, lane_id, dist_to_stop_m, speed_mps, vehicle_type="car"):
    """
    Place a vehicle `dist_to_stop_m` metres before the next stop line on
    `lane_id`, moving at `speed_mps`. Reads the real stop-line fraction
    from the loaded map (via get_upcoming_stop) instead of hand-computing
    it, so the test stays correct even if map geometry changes.
    """
    lane = engine.road_network.get_lane(lane_id)
    road = engine.road_network.get_road(lane.road_id)
    road_length = engine.road_network.get_road_length(road)
    upcoming = engine.road_network.get_upcoming_stop(lane_id, 0.0)
    assert upcoming is not None, f"{lane_id} has no upcoming stop from position 0"
    _intersection_id, t = upcoming
    position = t - (dist_to_stop_m / road_length)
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
# CASE 1 — parallel lanes, same intersection -> no ICA               #
# ------------------------------------------------------------------ #

def test_case1_parallel_lanes_no_conflict():
    engine = make_engine()
    # "veh_a" and "veh_y" are deterministically classified 'straight' by
    # the engine's own (unmodified) _select_outgoing_lane for both lanes
    # below -- i.e. neither is predicted to turn, so this genuinely
    # exercises "two straight-through vehicles on parallel/opposing lanes
    # of the same road", not an incidental turn.
    inter = engine.road_network.get_intersection("intersection_main")
    assert engine._select_outgoing_lane(inter, "lane_main_ns_1", "veh_a") == "lane_main_ns_1"
    assert engine._select_outgoing_lane(inter, "lane_main_ns_2", "veh_y") == "lane_main_ns_2"

    place_vehicle(engine, "veh_a", "lane_main_ns_1", 40.0, 15.0)
    place_vehicle(engine, "veh_y", "lane_main_ns_2", 40.0, 15.0)

    engine.update(DT)

    assert engine._active_ica == []


# ------------------------------------------------------------------ #
# CASE 2 — crossing directions, separated in time -> no dangerous ICA #
# ------------------------------------------------------------------ #

def test_case2_crossing_but_separated_in_time_no_ica():
    engine = make_engine()
    place_vehicle(engine, "veh_a", "lane_main_ns_1", 60.0, 20.0)  # TTC = 3.0s
    place_vehicle(engine, "veh_b", "lane_main_ew_1", 55.0, 10.0)  # TTC = 5.5s
    # |5.5 - 3.0| = 2.5s > ICA_MAX_TIME_DIFFERENCE_S (2.0s)

    engine.update(DT)

    assert engine._active_ica == []


# ------------------------------------------------------------------ #
# CASE 3 — genuinely conflicting, near-identical arrival -> ICA       #
# ------------------------------------------------------------------ #

def test_case3_genuine_conflict_generates_ica():
    engine = make_engine()
    place_vehicle(engine, "veh_a", "lane_main_ns_1", 60.0, 20.0)  # TTC = 3.0s
    place_vehicle(engine, "veh_b", "lane_main_ew_1", 60.0, 20.0)  # TTC = 3.0s

    engine.update(DT)

    assert len(engine._active_ica) == 1
    conflict = engine._active_ica[0]
    assert conflict["intersection_id"] == "intersection_main"
    assert {conflict["sender_uid"], conflict["receiver_uid"]} == {"veh_a", "veh_b"}


# ------------------------------------------------------------------ #
# CASE 4 — receiver's speed decreases                                 #
# ------------------------------------------------------------------ #

def test_case4_receiver_speed_decreases_sender_unaffected():
    engine = make_engine()
    # Isolate ICA from the cornering rule added 2026-10-16: whether these ids
    # turn at intersection_main is a hash of the id, and a vehicle about to
    # turn now slows for the corner by itself -- which is not ICA's doing and
    # is not what this test measures.
    engine._turn_speed_factor = lambda vehicle, road_length: 1.0
    place_vehicle(engine, "veh_a", "lane_main_ns_1", 60.0, 20.0)
    place_vehicle(engine, "veh_b", "lane_main_ew_1", 60.0, 20.0)

    engine.update(DT)

    conflict = engine._active_ica[0]
    receiver = next(v for v in engine.vehicles if v.id == conflict["receiver_uid"])
    sender = next(v for v in engine.vehicles if v.id == conflict["sender_uid"])

    assert receiver.speed < receiver.base_speed
    assert sender.speed == pytest.approx(sender.base_speed, rel=1e-6)


# ------------------------------------------------------------------ #
# CASE 5 — conflict disappears -> response disappears                 #
# ------------------------------------------------------------------ #

def test_case5_conflict_disappears_when_partner_clears():
    engine = make_engine()
    place_vehicle(engine, "veh_a", "lane_main_ns_1", 60.0, 20.0)
    place_vehicle(engine, "veh_b", "lane_main_ew_1", 60.0, 20.0)

    engine.update(DT)
    conflict = engine._active_ica[0]
    receiver_id = conflict["receiver_uid"]
    sender_id = conflict["sender_uid"]

    receiver = next(v for v in engine.vehicles if v.id == receiver_id)
    assert receiver.speed < receiver.base_speed
    throttled_mps = engine._vehicle_speed_mps(receiver)
    base_mps = throttled_mps / receiver.speed * receiver.base_speed

    # Sender clears the intersection -> the conflict should vanish and the
    # ICA throttle on the former receiver should be released.
    engine.vehicles = [v for v in engine.vehicles if v.id != sender_id]
    engine.update(DT)

    assert engine._active_ica == []
    receiver = next(v for v in engine.vehicles if v.id == receiver_id)

    # This assertion used to read `receiver.speed == approx(base_speed)`:
    # with the throttle gone, the vehicle snapped back to full speed within
    # the same tick. It no longer does, because speed INCREASES are now
    # rate-limited to VEHICLE_MAX_ACCEL_MPS2 (decreases are not -- see the
    # constant's own note for why that asymmetry is what keeps the safety
    # model intact). A vehicle released from a yield now pulls away over
    # about a second instead of teleporting to its cruising speed.
    #
    # What the test is actually about -- "conflict gone, throttle gone" --
    # is asserted exactly, not loosened: the speed must be precisely what
    # the acceleration limiter permits from the throttled speed with NO
    # yield factor still applied. Any residual ICA throttle gives a smaller
    # number and still fails this.
    after_mps = engine._vehicle_speed_mps(receiver)
    expected_mps = min(base_mps, throttled_mps + VEHICLE_MAX_ACCEL_MPS2 * DT)
    assert after_mps == pytest.approx(expected_mps, rel=1e-6)
    assert after_mps > throttled_mps


# ------------------------------------------------------------------ #
# CASE 6 — both stopped safely at RED -> no false ICA                 #
# ------------------------------------------------------------------ #

def test_case6_both_stopped_at_red_no_false_ica():
    engine = make_engine()
    place_vehicle(engine, "veh_a", "lane_main_ns_1", 5.0, 0.0)
    place_vehicle(engine, "veh_b", "lane_main_ew_1", 5.0, 0.0)

    engine.update(DT)

    assert engine._active_ica == []


# ------------------------------------------------------------------ #
# CASE 7 — emergency vehicle -> existing EVA/emergency priority intact #
# ------------------------------------------------------------------ #

def test_case7_emergency_vehicle_never_yields_to_ica():
    engine = make_engine()
    # Isolate ICA from the cornering rule added 2026-10-16: whether these ids
    # turn at intersection_main is a hash of the id, and a vehicle about to
    # turn now slows for the corner by itself -- which is not ICA's doing and
    # is not what this test measures.
    engine._turn_speed_factor = lambda vehicle, road_length: 1.0
    place_vehicle(engine, "veh_emergency", "lane_main_ns_1", 60.0, 20.0,
                  vehicle_type="emergency")
    place_vehicle(engine, "veh_car", "lane_main_ew_1", 60.0, 20.0)

    engine.update(DT)

    assert len(engine._active_ica) == 1
    conflict = engine._active_ica[0]
    assert conflict["sender_uid"] == "veh_emergency"
    assert conflict["receiver_uid"] == "veh_car"

    emergency = next(v for v in engine.vehicles if v.id == "veh_emergency")
    car = next(v for v in engine.vehicles if v.id == "veh_car")
    assert emergency.speed == pytest.approx(emergency.base_speed, rel=1e-6)
    assert car.speed < car.base_speed


# ------------------------------------------------------------------ #
# CASE 8 — normal following queue at RED -> untouched, no fabricated  #
# same-lane ICA                                                       #
# ------------------------------------------------------------------ #

def test_case8_following_queue_untouched_no_same_lane_ica():
    engine = make_engine()
    place_vehicle(engine, "veh_leader", "lane_main_ns_1", 6.0, 0.0)
    place_vehicle(engine, "veh_follower", "lane_main_ns_1", 20.0, 10.0)

    engine.update(DT)

    # Same-lane pairs are a following relationship, never an ICA conflict.
    assert engine._active_ica == []

    follower = next(v for v in engine.vehicles if v.id == "veh_follower")
    assert follower.speed < follower.base_speed  # existing following logic still applies


# ------------------------------------------------------------------ #
# End-to-end: get_state() message pipeline reflects the same conflict #
# ------------------------------------------------------------------ #

def test_get_state_emits_ica_message_matching_detected_conflict():
    engine = make_engine()
    place_vehicle(engine, "veh_a", "lane_main_ns_1", 60.0, 20.0)
    place_vehicle(engine, "veh_b", "lane_main_ew_1", 60.0, 20.0)

    engine.update(DT)
    state = engine.get_state()

    ica_messages = [m for m in state["messages"] if m["type"] == "ICA"]
    assert len(ica_messages) == 1

    msg = ica_messages[0]
    conflict = engine._active_ica[0]
    assert msg["sender_uid"] == conflict["sender_uid"]
    assert msg["receiver_uid"] == conflict["receiver_uid"]
    assert msg["payload"]["intersection_id"] == "intersection_main"
    assert msg["payload"]["conflict_uid"] == conflict["receiver_uid"]
    assert "ttc_s" in msg["payload"]
    assert "severity" in msg["payload"]
