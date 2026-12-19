"""
Regression tests for the bumper-aware signal stop-line calculation (see
SimulationEngine._signal_speed_factor). Vehicles must stop with their FRONT
BUMPER short of the stop line, not their centre -- a bus/truck's centre can
be many metres from the line while its front end has already crossed it.

Style matches tests/test_ica_conflict.py -- vehicles are placed directly at
an exact known distance-to-stop-line, the traffic signal phase is forced
directly via IntersectionManager, and the real (unmocked) speed-factor
method is inspected.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork
from src.simulation_engine import (
    SimulationEngine,
    Vehicle,
    VEHICLE_DIMENSIONS_M,
    SIGNAL_APPROACH_DISTANCE_M,
    SIGNAL_FRONT_BUMPER_GAP_M,
    YELLOW_COMMIT_DISTANCE_M,
    SERVICE_BRAKE_DECEL_MPS2,
    FULL_BRAKE_DECEL_MPS2,
    STOP_ROOM_GUARD_M,
)

DT = 1.0 / 60.0


def expected_stop_speed(speed_mps, room_m, dt=DT):
    """The speed _stop_room_factor commands for a stop in `room_m` (see the
    BRAKING PROFILE block in simulation_engine.py), written out independently:
    the service-stop envelope if the vehicle is at or under it, else one tick
    of braking at the constant rate that uses the room it has.

    2026-11-16: these tests used to pin the proportional ramp
    (gap - stop_gap) / (approach - stop_gap). That shape is what the pass
    replaced -- it braked hardest at its onset and then crawled to the line
    (7.5 s below 1 m/s, tools/brake_profile.py) -- so the expectation is now
    the constant-deceleration profile. WHERE the vehicle stops is unchanged
    and is still asserted below."""
    room = max(0.0, room_m - STOP_ROOM_GUARD_M)
    envelope = (2.0 * SERVICE_BRAKE_DECEL_MPS2 * room) ** 0.5
    if speed_mps <= envelope:
        return envelope
    needed = speed_mps * speed_mps / (2.0 * room)
    assert needed <= FULL_BRAKE_DECEL_MPS2, "test setup: outside the braking regime"
    return max(envelope, speed_mps - max(needed, SERVICE_BRAKE_DECEL_MPS2) * dt)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
LANE_ID = "lane_main_ns_1"


def make_engine():
    road_network = RoadNetwork()
    road_network.load_from_json(str(MAP_PATH))
    return SimulationEngine(road_network)


def place_vehicle(engine, vid, lane_id, dist_to_stop_m, speed_mps, vehicle_type="car"):
    """Places a vehicle an exact distance (centre-to-line) before its next
    stop line, moving at an exact speed. Same helper as test_ica_conflict.py."""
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


def force_signal(engine, lane_id, state):
    """
    Force the signal governing lane_id's next stop line so THIS lane's own
    approach group reads `state` ('RED'/'YELLOW'/'GREEN'). RED has no
    explicit phase in the map data -- every group reads RED whenever a
    phase for the OPPOSING group is active (see
    IntersectionManager.get_signal_state) -- so RED is forced by selecting
    any phase belonging to the opposing group instead.
    """
    upcoming = engine.road_network.get_upcoming_stop(lane_id, 0.0)
    intersection_id, _t = upcoming
    group = engine.road_network.get_lane_group(lane_id).upper()
    intersection = engine.road_network.get_intersection(intersection_id)
    want_direction = group if state.upper() != "RED" else ("EW" if group == "NS" else "NS")
    for idx, phase in enumerate(intersection.phases):
        phase_dir = (phase.direction or "").upper()
        phase_state = (phase.state or "").upper()
        if state.upper() == "RED":
            match = phase_dir == want_direction
        else:
            match = phase_dir == group and phase_state == state.upper()
        if match:
            engine.intersection_manager.current_phases[intersection_id] = idx
            engine.intersection_manager.phase_timers[intersection_id] = 0.0
            return intersection_id
    raise AssertionError(f"no phase for state={state} group={group} at {intersection_id}")


CAR_HALF = VEHICLE_DIMENSIONS_M["car"][0] / 2.0
BUS_HALF = VEHICLE_DIMENSIONS_M["bus"][0] / 2.0
EMERGENCY_HALF = VEHICLE_DIMENSIONS_M["emergency"][0] / 2.0


# a) normal car approaching red -> ramps down, never negative/above 1
def test_car_approaching_red_ramps_down():
    engine = make_engine()
    v = place_vehicle(engine, "veh_a", LANE_ID, 15.0, 10.0)
    force_signal(engine, LANE_ID, "RED")
    factor = engine._signal_speed_factor(v)
    room = 15.0 - CAR_HALF - SIGNAL_FRONT_BUMPER_GAP_M
    expected = expected_stop_speed(10.0, room) / engine._free_speed_mps(v)
    assert 0.0 < factor < 1.0
    assert factor == pytest.approx(expected, abs=1e-6)
    # 10 m/s with 10.25 m of room: a constant 4.9 m/s^2 stop, not a step.
    assert 10.0 - factor * engine._free_speed_mps(v) == pytest.approx(
        (100.0 / (2.0 * (room - STOP_ROOM_GUARD_M))) * DT, abs=1e-6)


# b) long bus approaching red -> must fully stop with FRONT BUMPER at/before
# the line, not creep across it. At centre distance == bus half-length (front
# bumper exactly AT the line), the old centre-based formula produced a
# nonzero ("still creeping") factor; the fix must report a full stop here.
def test_bus_front_bumper_stops_before_line_not_center():
    engine = make_engine()
    v = place_vehicle(engine, "veh_bus", LANE_ID, BUS_HALF, 10.0, vehicle_type="bus")
    force_signal(engine, LANE_ID, "RED")
    factor = engine._signal_speed_factor(v)
    assert factor == 0.0

    # A hair further back, still not fully stopped, but strictly less
    # advanced than the equivalent car would be at the same centre distance
    # (bus's real front-bumper gap to the line is smaller).
    dist = SIGNAL_FRONT_BUMPER_GAP_M + BUS_HALF + 3.0

    bus_engine = make_engine()
    bus_v = place_vehicle(bus_engine, "veh_bus2", LANE_ID, dist, 10.0, vehicle_type="bus")
    force_signal(bus_engine, LANE_ID, "RED")
    bus_factor = bus_engine._signal_speed_factor(bus_v)

    car_engine = make_engine()
    car_v = place_vehicle(car_engine, "veh_car2", LANE_ID, dist, 10.0, vehicle_type="car")
    force_signal(car_engine, LANE_ID, "RED")
    car_factor = car_engine._signal_speed_factor(car_v)

    assert 0.0 < bus_factor < car_factor <= 1.0


# c) vehicle approaching yellow, far from the line -> not committed, ramps
# down same as red
def test_car_approaching_yellow_not_committed_ramps_down():
    engine = make_engine()
    v = place_vehicle(engine, "veh_c", LANE_ID, 25.0, 10.0)
    force_signal(engine, LANE_ID, "YELLOW")
    factor = engine._signal_speed_factor(v)
    # 2026-11-16: at 25 m and 10 m/s a service stop (2.5 m/s^2) needs 20.0 m
    # and the car has 20.25 m, so it is told to stop but does not have to
    # brake on this tick yet -- the old proportional ramp had already cut
    # its speed by a quarter here. What matters: it has NOT committed, it
    # has decided to stop, and its speed is capped by the stopping envelope.
    assert v.committed_intersection_id is None
    assert v.signal_stop_decision is not None
    room = 25.0 - CAR_HALF - SIGNAL_FRONT_BUMPER_GAP_M
    assert factor * engine._free_speed_mps(v) <= expected_stop_speed(10.0, room) + 1e-9
    # Two metres closer it is braking.
    engine2 = make_engine()
    v2 = place_vehicle(engine2, "veh_c2", LANE_ID, 23.0, 10.0)
    force_signal(engine2, LANE_ID, "YELLOW")
    factor2 = engine2._signal_speed_factor(v2)
    assert 0.0 < factor2 < 1.0
    assert v2.committed_intersection_id is None


# d) vehicle already committed during yellow -> continues at full speed,
# does not suddenly brake
def test_car_committed_through_yellow_continues():
    engine = make_engine()
    v = place_vehicle(engine, "veh_d", LANE_ID, 8.0, 10.0)
    force_signal(engine, LANE_ID, "YELLOW")
    factor = engine._signal_speed_factor(v)
    assert factor == 1.0


# d2) "yellow trap" -- a vehicle committed during yellow must keep going at
# full speed even after the phase expires and its group reads RED before it
# has physically reached the stop line (see SimulationEngine.Vehicle's
# committed_intersection_id / _signal_speed_factor docstring). Reproduces a
# real stress-soak collision: a bus committed during yellow, the phase
# expired before it cleared, and it was slammed to a stop mid-approach with
# its long body still overlapping the intersection.
def test_bus_committed_through_yellow_survives_flip_to_red():
    engine = make_engine()
    v = place_vehicle(engine, "veh_d2", LANE_ID, 8.0, 10.0, vehicle_type="bus")
    force_signal(engine, LANE_ID, "YELLOW")
    assert engine._signal_speed_factor(v) == 1.0  # commits here

    force_signal(engine, LANE_ID, "RED")  # phase expired before it cleared
    assert engine._signal_speed_factor(v) == 1.0  # must NOT be yanked to a stop

    # Once it actually reaches/crosses the stop line, commitment to THIS
    # intersection no longer applies (irrelevant -- it's behind it now).
    v.position = engine.road_network.get_upcoming_stop(LANE_ID, 0.0)[1] + 0.001
    assert v.committed_intersection_id is not None
    engine._signal_speed_factor(v)  # re-evaluates against the NEXT intersection
    assert v.committed_intersection_id is None


# e) emergency vehicle -> still complies with red (preemption is a separate
# mechanism, not a bypass of signal compliance), and factor uses its own
# (shorter) half-length like any other vehicle type
def test_emergency_vehicle_still_stops_for_red():
    engine = make_engine()
    v = place_vehicle(engine, "veh_e", LANE_ID, 15.0, 10.0, vehicle_type="emergency")
    force_signal(engine, LANE_ID, "RED")
    factor = engine._signal_speed_factor(v)
    room = 15.0 - EMERGENCY_HALF - SIGNAL_FRONT_BUMPER_GAP_M
    expected = expected_stop_speed(10.0, room) / engine._free_speed_mps(v)
    assert 0.0 < factor < 1.0
    assert factor == pytest.approx(expected, abs=1e-6)

    # Once preempted green for its own group, it proceeds at full speed.
    force_signal(engine, LANE_ID, "GREEN")
    assert engine._signal_speed_factor(v) == 1.0


# f) vehicle already past the stop line -> that line no longer governs it
def test_vehicle_past_stop_line_not_reheld():
    engine = make_engine()
    v = place_vehicle(engine, "veh_f", LANE_ID, -1.0, 10.0)  # 1 m past the line
    first_intersection_id = force_signal(engine, LANE_ID, "RED")
    upcoming = engine._get_upcoming_signal(v)
    assert upcoming is None or upcoming[0] != first_intersection_id


# g) 2026-11-16: a vehicle STANDING short of the line when the light turns
# yellow stays where it is. It used to "commit" whenever its bumper was
# inside the stopping model's fixed 2.5 m margin, and then drove in on red
# as soon as whatever held it let go (traced: 13.1 s standing on a crossing
# in front of a pedestrian with the green).
@pytest.mark.parametrize("front_gap_m", [0.3, 1.0, 2.4])
def test_standing_vehicle_short_of_the_line_does_not_commit_on_yellow(front_gap_m):
    engine = make_engine()
    v = place_vehicle(engine, "veh_g", LANE_ID, front_gap_m + CAR_HALF, 0.0)
    force_signal(engine, LANE_ID, "YELLOW")
    assert engine._signal_speed_factor(v) == 0.0
    assert v.committed_intersection_id is None


def test_moving_vehicle_at_the_line_still_commits_on_yellow():
    engine = make_engine()
    v = place_vehicle(engine, "veh_h", LANE_ID, 1.0 + CAR_HALF, 8.0)
    force_signal(engine, LANE_ID, "YELLOW")
    assert engine._signal_speed_factor(v) == 1.0
    assert v.committed_intersection_id is not None
