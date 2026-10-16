"""
2026-09-27 pass, Priority 4: a turning vehicle and a pedestrian on the
crossing it is turning across.

The scenarios are built by src/experiments/turning_pedestrian.py on the real
Keskustori map: a car turns right from lane_main_ns_1 onto lane_aleks_1 at
intersection_north, across crosswalk_north_ew, which is 10 m past the junction
and carries WALK while the car's own NS approach is GREEN. Nothing is scripted
after build(); the assertions here are about what the ordinary engine rules
then do.

What each test is defending:

  * the turner yields to a pedestrian on the path its TURN will drive, and
    resumes afterwards (not a deadlock);
  * it does NOT yield to a pedestrian on the same street the other side of
    the junction, or 260 m further on -- the response has to be spatially
    justified, or "no collisions" would be satisfied by stopping for
    everyone;
  * a pedestrian's own entry check judges an approaching vehicle along the
    turn it will make, not along its current heading. This is limitation 4 of
    the 2026-09-26 pass, where a pedestrian stepped out 4.4 m in front of a
    turning ambulance and passed within 0.2 m of it.
"""

import contextlib
import io
import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork                          # noqa: E402
from src.simulation_engine import (PEDESTRIAN_ENTRY_SAMPLES,      # noqa: E402
                                   SimulationEngine, Vehicle)
from src.experiments import turning_pedestrian as tp              # noqa: E402

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
RUN_S = 45.0


def make_engine():
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        return SimulationEngine(network)


def run_case(case, entry="on", seconds=RUN_S):
    engine = make_engine()
    if entry == "off":
        engine._entry_path_poses = _straight_entry_poses
    with contextlib.redirect_stdout(io.StringIO()):
        subjects = tp.build(engine, case=case)
        return tp.measure(engine, subjects, seconds=seconds)


def _straight_entry_poses(_vid, pos, heading, speed, step_s):
    """The pre-2026-09-27 entry projection, for the A/B tests below."""
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    return [((pos[0] + cos_h * speed * i * step_s,
              pos[1] + sin_h * speed * i * step_s), heading)
            for i in range(PEDESTRIAN_ENTRY_SAMPLES + 1)]


# ── the whole matrix, in one parametrised pass ──────────────────────────────

@pytest.mark.parametrize("case", tp.CASES)
def test_no_case_ever_touches_a_pedestrian(case):
    """Whatever else happens, nothing is driven into."""
    r = run_case(case)
    assert r["vehicle_pedestrian_collisions"] == 0, r
    assert r["vehicle_vehicle_collisions"] == 0, r
    assert r["red_light_violations"] == 0, r
    if r["min_body_gap_m"] is not None:
        assert r["min_body_gap_m"] > 0.0, r


@pytest.mark.parametrize("case", tp.CASES)
def test_no_case_produces_a_failure_to_yield(case):
    """The independent detector's own verdict, on every case."""
    assert run_case(case)["detector_under_yields"] == 0


@pytest.mark.parametrize("case", tp.MUST_YIELD)
def test_turner_yields_to_a_pedestrian_on_its_path(case):
    """A pedestrian on the path the turn will drive is reacted to."""
    r = run_case(case)
    assert r["yielded_for_subject"], r
    assert r["min_factor_for_subject"] < 1.0, r


@pytest.mark.parametrize("case", tp.MAY_YIELD)
def test_timing_dependent_cases_stay_safe_either_way(case):
    """
    `already_crossing` and `late_entry` are decided by timing: the pedestrian
    may be clear before the car arrives, or may be held on the kerb until it
    has passed. Both are correct, so the requirement is the clearance and the
    completion, not the factor. Asserting a yield here would mean tuning the
    scenario until it produced one, which would make it a test of the tuning.
    """
    r = run_case(case)
    assert r["min_body_gap_m"] > 0.0, r
    assert r["subjects_completed"] == r["subjects_started_crossing"], r
    assert r["subjects_completed"], r


@pytest.mark.parametrize("case", tp.MUST_NOT_YIELD)
def test_turner_ignores_a_pedestrian_it_is_turning_away_from(case):
    """
    The other half of the requirement, and the half a blanket rule fails.

    `parallel_behind` puts a pedestrian on the very street the car turns onto,
    160 m the wrong way; `nowhere_near` puts one 260 m along it. Reacting to
    either would mean the rule is keying off "same road" rather than off the
    path, which is what the 2026-09-26 audit rejected a first version of the
    predicted-turn projection for.
    """
    r = run_case(case)
    assert not r["yielded_for_subject"], r


def test_the_pedestrian_completes_the_crossing_and_the_turner_moves_on():
    """A yield has to terminate. The pedestrian gets across and the car goes."""
    r = run_case("across_turn")
    assert r["subjects_completed"] == r["subjects_started_crossing"], r
    assert r["subjects_completed"], r
    assert r["committed_turn"], r
    assert r["resumed_after_clear_mps"] > 1.0, r


def test_every_one_of_several_pedestrians_gets_across():
    r = run_case("multiple")
    assert len(r["subjects_started_crossing"]) == 3, r
    assert r["subjects_completed"] == r["subjects_started_crossing"], r
    assert r["resumed_after_clear_mps"] > 1.0, r


def test_a_pedestrian_entering_late_is_kept_out_of_the_turn():
    """
    The hardest ordering: the pedestrian is on the kerb and the car is already
    committing its arc across the crossing.

    Measured outcome: the pedestrian's own entry check holds it until the car
    has passed, and it then crosses behind (closest 1.88 m, no contact, and it
    does complete the crossing -- it is not simply frozen out). So the correct
    result here is NO vehicle yield, because the conflict never forms. The
    assertion is therefore on the clearance and on the pedestrian still
    getting across; the entry check that produces it is tested directly, on one
    tick, in test_entry_check_projects_a_vehicle_along_its_turn.
    """
    r = run_case("late_entry")
    assert r["vehicle_pedestrian_collisions"] == 0, r
    assert r["min_body_gap_m"] > 0.0, r
    assert r["subjects_completed"] == r["subjects_started_crossing"], r
    assert r["subjects_completed"], "the pedestrian must still get across"


# ── the entry check: turning-aware vs the straight projection ───────────────

def test_entry_check_projects_a_vehicle_along_its_turn():
    """
    Directly: a vehicle placed just short of its stop line, about to turn
    across crosswalk_north_ew, must be seen as a conflict by the crossing's
    own entry check -- and must NOT be, under the straight projection that
    check used before 2026-09-27.

    This is the mechanism behind limitation 4 of the 2026-09-26 pass isolated
    from traffic: same vehicle, same crossing, same tick, one function
    swapped.
    """
    engine = make_engine()
    engine.vehicles = []
    engine.pedestrians = []
    rn = engine.road_network
    junction = rn.get_intersection(tp.JUNCTION)

    lane_id = tp.TURNER_LANE
    lane = rn.get_lane(lane_id)
    road = rn.get_road(lane.road_id)
    road_len = rn.get_road_length(road)
    stop_t = next(t for i, t in rn.lane_stops[lane_id] if i == tp.JUNCTION)

    vid = None
    for k in range(8000, 8200):
        candidate = f"vehicle_{k:04d}"
        if engine._select_outgoing_lane(junction, lane_id,
                                        candidate) == tp.EXIT_LANE:
            vid = candidate
            break
    assert vid is not None

    # 8 m short of the stop line at 8 m/s: inside the 4 s entry lookahead of
    # the crossing 10 m the other side of the junction.
    speed_mps = 8.0
    vehicle = Vehicle(vid, lane_id, position=stop_t - 8.0 / road_len,
                      speed=speed_mps / road_len, vehicle_type="car")
    engine.vehicles = [vehicle]
    pos, heading = engine._resolve_vehicle_pose(vehicle)
    length, width = engine._vehicle_dimensions(vehicle)
    engine._vehicle_speed_index = {vid: speed_mps}
    engine._vehicle_by_id = {vid: vehicle}
    engine._entry_path_cache = {}
    snapshot = [(vid, pos, heading, length, width)]

    geom = rn.crosswalk_geometry[tp.TURN_CROSSWALK]
    turn_aware = engine._crossing_entry_conflict(geom["a"], geom["b"], snapshot)

    engine._entry_path_cache = {}
    engine._entry_path_poses = _straight_entry_poses
    straight = engine._crossing_entry_conflict(geom["a"], geom["b"], snapshot)

    assert turn_aware is True, (
        "a vehicle about to turn across this crossing must block entry")
    assert straight is False, (
        "the straight projection is expected to MISS it -- that is the "
        "defect this change fixes; if this now fails, the geometry moved and "
        "the test no longer measures what it claims to")


def test_entry_check_unchanged_for_a_vehicle_going_straight():
    """
    The fix must not make pedestrians more timid in general. A vehicle whose
    movement at the junction is straight on has no predicted turn, so the two
    projections are the same path and must give the same answer.
    """
    engine = make_engine()
    engine.vehicles = []
    engine.pedestrians = []
    rn = engine.road_network
    junction = rn.get_intersection(tp.JUNCTION)
    lane_id = tp.TURNER_LANE
    lane = rn.get_lane(lane_id)
    road_len = rn.get_road_length(rn.get_road(lane.road_id))
    stop_t = next(t for i, t in rn.lane_stops[lane_id] if i == tp.JUNCTION)

    vid = None
    for k in range(8000, 8400):
        candidate = f"vehicle_{k:04d}"
        if engine._select_outgoing_lane(junction, lane_id,
                                        candidate) == lane_id:
            vid = candidate           # 'straight' = no lane change
            break
    assert vid is not None, "no id maps to the straight movement here"

    speed_mps = 8.0
    vehicle = Vehicle(vid, lane_id, position=stop_t - 8.0 / road_len,
                      speed=speed_mps / road_len, vehicle_type="car")
    engine.vehicles = [vehicle]
    pos, heading = engine._resolve_vehicle_pose(vehicle)
    length, width = engine._vehicle_dimensions(vehicle)
    engine._vehicle_speed_index = {vid: speed_mps}
    engine._vehicle_by_id = {vid: vehicle}
    snapshot = [(vid, pos, heading, length, width)]

    for crosswalk_id in (tp.TURN_CROSSWALK, tp.APPROACH_CROSSWALK):
        geom = rn.crosswalk_geometry[crosswalk_id]
        engine._entry_path_cache = {}
        engine._entry_path_poses = SimulationEngine._entry_path_poses.__get__(
            engine, SimulationEngine)
        turn_aware = engine._crossing_entry_conflict(geom["a"], geom["b"],
                                                    snapshot)
        engine._entry_path_cache = {}
        engine._entry_path_poses = _straight_entry_poses
        straight = engine._crossing_entry_conflict(geom["a"], geom["b"],
                                                   snapshot)
        assert turn_aware == straight, crosswalk_id


def test_entry_projection_is_cached_per_tick_and_exact():
    """
    The cache must not be able to hand back a stale path. Two calls in the
    same tick agree; a rebuilt cache after the vehicle moves does not have to.
    """
    engine = make_engine()
    engine.vehicles = []
    engine.pedestrians = []
    rn = engine.road_network
    lane_id = tp.TURNER_LANE
    lane = rn.get_lane(lane_id)
    road_len = rn.get_road_length(rn.get_road(lane.road_id))
    stop_t = next(t for i, t in rn.lane_stops[lane_id] if i == tp.JUNCTION)
    vehicle = Vehicle("vehicle_0001", lane_id, position=stop_t - 8.0 / road_len,
                      speed=8.0 / road_len, vehicle_type="car")
    engine.vehicles = [vehicle]
    pos, heading = engine._resolve_vehicle_pose(vehicle)
    engine._vehicle_speed_index = {vehicle.id: 8.0}
    engine._vehicle_by_id = {vehicle.id: vehicle}
    engine._entry_path_cache = {}

    first = engine._entry_path_poses(vehicle.id, pos, heading, 8.0, 0.5)
    second = engine._entry_path_poses(vehicle.id, pos, heading, 8.0, 0.5)
    assert first is second, "same tick must reuse the same path object"

    # ... but the cache must not answer a DIFFERENT question from the one it
    # was asked. Keying it on the vehicle id alone made this return the 8 m/s
    # projection for a stationary vehicle, which
    # test_entry_gate_refuses_a_crossing_in_front_of_a_moving_vehicle caught:
    # it asks about one car at 10 m/s and then at rest, and a car standing
    # 15 m from a crossing is no threat to anyone.
    stopped = engine._entry_path_poses(vehicle.id, pos, heading, 0.0, 0.5)
    assert stopped is not first
    assert all(p[0] == stopped[0][0] for p in stopped), (
        "a stationary vehicle must not be projected anywhere")
    assert first[-1][0] != first[0][0], "a moving one must be"

    vehicle.position += 20.0 / road_len
    engine._entry_path_cache = {}
    pos2, heading2 = engine._resolve_vehicle_pose(vehicle)
    moved = engine._entry_path_poses(vehicle.id, pos2, heading2, 8.0, 0.5)
    assert moved[0][0] != first[0][0], "a rebuilt cache must follow the vehicle"
