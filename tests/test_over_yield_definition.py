"""
2026-09-27 pass, Priority 1: what the independent pedestrian-conflict
detector's `over_yields` figure actually means.

The 2026-09-26 pass measured soft over-yields rising 20-81 % and argued the
rise was a measurement-definition mismatch: the engine's K1 hazard rule
projects the turn a vehicle will make at its stop line, while the detector
projected an uncommitted vehicle straight on past it and only credited an
"anticipatory" yield for a crossing on the vehicle's own road.

Measured (tools/diag_over_yield_taxonomy.py, 70 v / 40 p, seed 1234, 300 s):
of 6 704 over-yield ticks attributable to the predicted-turn pass, 4 813 were
encounters the pedestrian really entered or the vehicle really had to stop
for, 1 430 were anticipation that cleared, 267 were mild easing at the outer
edge of the stopping envelope, and 194 were unconfirmed. So the argument was
right, and the detector's PATH MODEL was what needed fixing.

These tests pin down the fix so it cannot quietly become a way of making an
awkward number smaller:

  * the route-aware model is a strict SUPERSET of the straight one -- every
    conflict the old model saw, the new one still sees. That is what makes it
    impossible for the change to hide a failure to yield.
  * `over_yields_straight_model` still reports the OLD number exactly, so
    every figure published before this pass stays comparable.
  * the two are related by an exact identity, so the difference is always
    accounted for rather than asserted.
  * the constant that separates "reacted before I could see it" from "reacted
    for nothing" tracks the engine's own horizon.
"""

import contextlib
import io
import math
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.simulation_engine as se                               # noqa: E402
from src.road_network import RoadNetwork                          # noqa: E402
from src.safety import pedestrian_conflict as pc                  # noqa: E402
from src.simulation_engine import SimulationEngine, Vehicle       # noqa: E402

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0
D = pc.PedestrianConflictDetector


def make_engine():
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        return SimulationEngine(network)


def run(seconds, vehicles=40, pedestrians=20, seed=1234):
    random.seed(seed)
    engine = make_engine()
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
        for _ in range(int(seconds / DT)):
            engine.update(DT)
    return engine


# ── the constants are tied to the engine's, not chosen freely ───────────────

def test_a_detector_that_crashes_cannot_read_as_a_clean_run():
    """
    The integrity guard. Every safety assertion in this repo reads
    `under_yields == 0` from this detector, and a detector that has stopped
    running reports exactly that. So a failed observation is counted, and any
    non-zero count invalidates the rest of the summary.

    Found the hard way on 2026-09-27: a monkeypatch in this very file restored
    a staticmethod as an instance method, every observe() raised TypeError, the
    engine printed a line and carried on, and the run finished with
    conflicts_detected = 0 and under_yields = 0 -- a perfect score produced by
    not looking.
    """
    engine = make_engine()
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": 6, "pedestrians": 4})
        engine.update(DT)
        assert engine.pedestrian_conflict.summary()["observation_errors"] == 0

        def boom(_engine):
            raise TypeError("detector is broken")

        engine.pedestrian_conflict.observe = boom
        for _ in range(5):
            engine.update(DT)

    summary = engine.pedestrian_conflict.summary()
    assert summary["observation_errors"] == 5, summary
    assert "TypeError" in summary["last_observation_error"]
    # ... and the simulation itself carried on regardless: a read-only
    # detector must never be able to stop it.
    assert engine.vehicles


def test_every_measured_run_here_had_a_working_detector():
    """Guards the other tests in this file: their numbers are only evidence if
    the detector actually ran on every tick."""
    engine = run(10.0)
    assert engine.pedestrian_conflict.summary()["observation_errors"] == 0


def test_the_reaction_horizon_tracks_the_engines_own():
    """
    `early_anticipation` exists to separate a vehicle reacting to a conflict
    the detector cannot yet see from one reacting to nothing. That only holds
    if the horizon it probes with is the engine's own; if the engine's changes
    and this does not, the bucket silently starts absorbing real waste.
    """
    assert pc.ENGINE_REACTION_HORIZON_S == se.PED_HAZARD_HORIZON_S


def test_the_conflict_horizon_is_unchanged():
    """
    The under-yield definition must not have moved. Widening the conflict
    horizon would change what counts as a failure to yield, which is the one
    number in this module that has to stay comparable across every pass.
    """
    assert pc.PREDICTION_HORIZON_S == 3.0


# ── the route-aware model is a superset ─────────────────────────────────────

def test_route_aware_conflicts_are_a_superset_of_straight_on_conflicts():
    """
    Tick by tick, over real traffic: whenever the straight-on projection finds
    a conflict, the route-aware one finds one too.

    This is the property that makes the definition change safe. The union
    keeps the straight path, so no yield that used to be credited can stop
    being credited, and the only thing the predicted turn can do is find MORE.
    A first version replaced the straight path instead of adding to it and 271
    vehicle-ticks in 60 s lost their credit, 54 of them becoming hard
    over-yields.
    """
    random.seed(7)
    engine = make_engine()
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": 40, "pedestrians": 20})
        detector = engine.pedestrian_conflict
        checked = 0
        for tick in range(1200):
            engine.update(DT)
            if tick % 25:
                continue
            ped_states = []
            for ped in engine.pedestrians:
                position, _h = engine._pedestrian_world_pos(ped)
                if position is None:
                    continue
                ped_states.append((ped, position,
                                   D._pedestrian_velocity(engine, ped, position)))
            for vehicle in engine.vehicles:
                position, heading = engine._resolve_vehicle_pose(vehicle)
                if position is None:
                    continue
                length, width = engine._vehicle_dimensions(vehicle)
                speed = engine._vehicle_speed_mps(vehicle)
                free = D._free_speed_mps(engine, vehicle, speed)
                turn = D._predicted_turn(engine, vehicle)
                straight = D._closest_conflict(
                    position, heading, free, length, width, ped_states,
                    D._path_projector(engine, vehicle, turn=False))
                union = detector._closest_conflict_on_routes(
                    engine, vehicle, position, heading, free, length, width,
                    ped_states, turn)
                if straight is not None:
                    checked += 1
                    assert union is not None, (
                        f"tick {tick} {vehicle.id}: straight-on conflict lost")
                    # The union reports the EARLIEST conflict, so its time to
                    # conflict can only be sooner.
                    assert union[2] <= straight[2] + 1e-9
    assert checked > 0, "no straight-on conflicts occurred; test proved nothing"


# ── the old number is still published, and the books balance ────────────────

def test_the_straight_model_counter_reproduces_the_old_definition():
    """
    `over_yields_straight_model` must equal what `over_yields` would have been
    with the predicted turn unavailable -- same seed, same traffic, one
    function neutralised. Measured at 70 v / 40 p, seed 1234: 3 621 at 60 s and
    16 612 at 300 s, both matching the pre-pass detector exactly.
    """
    engine_on = run(20.0)
    summary_on = engine_on.pedestrian_conflict.summary()

    # D._predicted_turn resolves the staticmethod to a plain function;
    # assigning THAT back would rebind it as an instance method and every
    # call would raise. Restore the descriptor from the class dict.
    original = D.__dict__['_predicted_turn']
    try:
        D._predicted_turn = staticmethod(lambda engine, vehicle: None)
        engine_off = run(20.0)
    finally:
        D._predicted_turn = original
    summary_off = engine_off.pedestrian_conflict.summary()

    assert (summary_on["over_yields_straight_model"]
            == summary_off["over_yields"])
    assert (summary_on["over_yields_hard_straight_model"]
            == summary_off["over_yields_hard"])
    # With the turn disabled the two models are the same path, so the straight
    # counter must agree with the live one.
    assert (summary_off["over_yields_straight_model"]
            == summary_off["over_yields"])
    assert summary_off["turn_model_reclassified"] == 0


def test_the_over_yield_identity_holds():
    """
    over_yields_straight_model
        = over_yields + turn_model_reclassified + early_anticipation_straight

    Every tick the definition change moved is in one of the two named
    buckets. Nothing can be quietly dropped: if a future change loses ticks
    between the two models, this fails.
    """
    summary = run(30.0).pedestrian_conflict.summary()
    assert (summary["over_yields_straight_model"]
            == summary["over_yields"]
            + summary["turn_model_reclassified"]
            + summary["early_anticipation_straight"]), summary


def test_the_route_aware_model_never_reports_fewer_conflicts():
    """Aggregate form of the superset property, plus the safety consequence:
    a stronger detector may find more failures to yield, never fewer, and on
    this traffic it finds none either way."""
    engine_on = run(30.0)
    on = engine_on.pedestrian_conflict.summary()
    # D._predicted_turn resolves the staticmethod to a plain function;
    # assigning THAT back would rebind it as an instance method and every
    # call would raise. Restore the descriptor from the class dict.
    original = D.__dict__['_predicted_turn']
    try:
        D._predicted_turn = staticmethod(lambda engine, vehicle: None)
        off = run(30.0).pedestrian_conflict.summary()
    finally:
        D._predicted_turn = original
    assert on["conflicts_detected"] >= off["conflicts_detected"]
    assert on["over_yields"] <= off["over_yields"]
    assert on["under_yields"] == 0 and off["under_yields"] == 0


# ── the geometry the projection is built on ─────────────────────────────────

def test_the_predicted_turn_lands_on_the_outgoing_lane():
    """
    The detector resolves the turn itself, from the map and
    `_select_outgoing_lane`. Its samples past the stop line have to be on the
    street the vehicle will be driving, or the projection is decoration.
    """
    engine = make_engine()
    engine.vehicles = []
    engine.pedestrians = []
    rn = engine.road_network
    junction = rn.get_intersection("intersection_north")
    lane_id, exit_lane = "lane_main_ns_1", "lane_aleks_1"
    lane = rn.get_lane(lane_id)
    road_len = rn.get_road_length(rn.get_road(lane.road_id))
    stop_t = next(t for i, t in rn.lane_stops[lane_id] if i == "intersection_north")

    vid = next(f"vehicle_{k:04d}" for k in range(8000, 8400)
               if engine._select_outgoing_lane(
                   junction, lane_id, f"vehicle_{k:04d}") == exit_lane)
    vehicle = Vehicle(vid, lane_id, position=stop_t - 10.0 / road_len,
                      speed=8.0 / road_len, vehicle_type="car")
    engine.vehicles = [vehicle]

    turn = D._predicted_turn(engine, vehicle)
    assert turn is not None
    distance_m, geom = turn
    assert geom["lane"].id == exit_lane
    assert 0.0 <= distance_m <= 12.0        # 10 m of lane minus half a bumper

    # A point well past the stop line must be close to the outgoing lane's own
    # centreline, and clearly off the incoming one. Since 2026-10-16 the
    # turn is driven along the arc's LENGTH (it used to be compressed into
    # 8.5 m of lane), so "well past" means past the end of the arc: 3 m
    # beyond its length rather than a fixed 14 m, which is now mid-curve.
    from src import vehicle_kinematics as vk
    arc_len = vk.bezier_lut(*geom["join"])[-1]
    x, z, _heading = D._predicted_turn_point(engine, geom, arc_len + 3.0)
    out_lane = geom["lane"]
    out_road = geom["road"]
    nearest_out = min(
        ((x - p[0]) ** 2 + (z - p[1]) ** 2) ** 0.5
        for p in (engine._lane_world_pos(out_lane, out_road, f / 100.0)
                  for f in range(int(geom["end_t"] * 100) - 3,
                                 int(geom["end_t"] * 100) + 8)))
    assert nearest_out < 2.0, nearest_out


def test_the_detectors_turn_is_the_turn_the_engine_will_drive():
    """
    The detector builds its own turn geometry, deliberately, so that it stays
    an independent opinion and so that it works against the archived engines
    in attic/ which have none. Independent is not the same as different: it
    must describe the SAME manoeuvre, or it is measuring a vehicle that does
    not exist.

    Point for point against the engine's own `_predicted_turn_point`, over
    real traffic. This test exists because a first version failed it by up to
    **6.30 m**: it mapped distance onto the curve over the full 12 m
    TURN_ARC_DISTANCE_M, where the engine maps it over the 8.5 m lane span
    between where the vehicle lands (MIN_POST_TURN_ADVANCE_M) and where the
    arc ends. The projected pose lingered in the corner, and manufactured 29
    under-yields on seed 99 against a pedestrian standing on the footway that
    the vehicle in fact passed 3.45 m clear of.
    """
    random.seed(99)
    engine = make_engine()
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": 30, "pedestrians": 15})
        for _ in range(600):
            engine.update(DT)

        rn = engine.road_network
        compared = 0
        worst = 0.0
        for vehicle in engine.vehicles:
            lane = rn.get_lane(vehicle.lane_id)
            road = rn.get_road(lane.road_id) if lane else None
            road_len = rn.get_road_length(road) if road else 0.0
            if road_len <= 0:
                continue
            engine_turn = engine._predicted_turn_path(vehicle, road_len, 40.0)
            detector_turn = D._predicted_turn(engine, vehicle)
            if engine_turn is None or detector_turn is None:
                # They must at least agree that there IS a turn.
                assert (engine_turn is None) == (detector_turn is None), vehicle.id
                continue
            assert engine_turn[1]["lane"].id == detector_turn[1]["lane"].id
            compared += 1
            for metres in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 25.0):
                (ex, ez), _h = engine._predicted_turn_point(engine_turn[1], metres)
                dx, dz, _dh = D._predicted_turn_point(engine, detector_turn[1],
                                                      metres)
                worst = max(worst, math.hypot(ex - dx, ez - dz))

    assert compared > 0, "no vehicle was about to turn; test proved nothing"
    assert worst < 0.05, f"detector turn differs from the engine's by {worst:.3f} m"


def test_the_turn_constants_track_the_engines_own():
    """The geometry above can only agree if these do."""
    assert pc.PREDICTED_TURN_ARC_DISTANCE_M == se.TURN_ARC_DISTANCE_M
    assert pc.PREDICTED_TURN_MIN_POST_ADVANCE_M == se.MIN_POST_TURN_ADVANCE_M


def test_uncommitted_turn_conflicts_are_reported_not_discarded():
    """
    The one place this detector is stricter than the controller -- a conflict
    only on a turn not yet committed, against a pedestrian not on a crossing --
    is counted under its own name rather than folded into `under_yields` or
    dropped. If it stops being reported, this fails.
    """
    summary = run(20.0, vehicles=30, pedestrians=15, seed=99).pedestrian_conflict.summary()
    assert "under_yields_uncommitted_turn" in summary
    assert summary["under_yields_uncommitted_turn"] >= 0
    assert summary["observation_errors"] == 0


def test_a_conflict_on_the_route_being_driven_is_always_an_under_yield():
    """
    The exclusion above must not be able to swallow a real failure. A
    pedestrian ON A CROSSING, or a vehicle already committed to its arc, is
    never excluded -- so the narrow test that decides it is asserted directly.
    """
    engine = make_engine()
    engine.vehicles = []
    engine.pedestrians = []
    rn = engine.road_network
    junction = rn.get_intersection("intersection_north")
    lane_id, exit_lane = "lane_main_ns_1", "lane_aleks_1"
    lane = rn.get_lane(lane_id)
    road_len = rn.get_road_length(rn.get_road(lane.road_id))
    stop_t = next(t for i, t in rn.lane_stops[lane_id] if i == "intersection_north")
    vid = next(f"vehicle_{k:04d}" for k in range(8000, 8400)
               if engine._select_outgoing_lane(
                   junction, lane_id, f"vehicle_{k:04d}") == exit_lane)
    vehicle = Vehicle(vid, lane_id, position=stop_t - 8.0 / road_len,
                      speed=8.0 / road_len, vehicle_type="car")
    engine.vehicles = [vehicle]
    detector = engine.pedestrian_conflict
    turn = D._predicted_turn(engine, vehicle)
    assert turn is not None

    class FakePed:
        def __init__(self, state):
            self.state = state
            self.id = "ped_x"

    pos, heading = engine._resolve_vehicle_pose(vehicle)
    length, width = engine._vehicle_dimensions(vehicle)
    # A CROSSING pedestrian is never excluded, whatever the geometry says.
    assert detector._only_on_an_uncommitted_turn(
        engine, vehicle, pos, heading, 8.0, length, width, [], turn,
        (FakePed("CROSSING"), 0.1, 0.5)) is False
    # Nor is a vehicle already committed to its arc.
    vehicle.turn_arc = {"start_t": 0.0, "end_t": 1.0, "s": (0, 0),
                        "c1": (1, 0), "c2": (2, 0), "e": (3, 0)}
    assert detector._only_on_an_uncommitted_turn(
        engine, vehicle, pos, heading, 8.0, length, width, [], turn,
        (FakePed("SIDEWALK"), 0.1, 0.5)) is False


def test_a_conflict_on_the_straight_route_is_never_excluded():
    """
    The exclusion applies only when the conflict vanishes with the turn. If
    the pedestrian is also on the straight-on continuation -- the route a
    refused turn would take -- it is a full under-yield.
    """
    engine = make_engine()
    engine.vehicles = []
    engine.pedestrians = []
    rn = engine.road_network
    junction = rn.get_intersection("intersection_north")
    lane_id, exit_lane = "lane_main_ns_1", "lane_aleks_1"
    lane = rn.get_lane(lane_id)
    road_len = rn.get_road_length(rn.get_road(lane.road_id))
    stop_t = next(t for i, t in rn.lane_stops[lane_id] if i == "intersection_north")
    vid = next(f"vehicle_{k:04d}" for k in range(8000, 8400)
               if engine._select_outgoing_lane(
                   junction, lane_id, f"vehicle_{k:04d}") == exit_lane)
    vehicle = Vehicle(vid, lane_id, position=stop_t - 8.0 / road_len,
                      speed=8.0 / road_len, vehicle_type="car")
    engine.vehicles = [vehicle]
    detector = engine.pedestrian_conflict
    turn = D._predicted_turn(engine, vehicle)
    assert turn is not None
    pos, heading = engine._resolve_vehicle_pose(vehicle)
    length, width = engine._vehicle_dimensions(vehicle)

    class Ped:
        id, state = "ped_x", "SIDEWALK"

    # A pedestrian standing right in front of the bumper is on the straight
    # route as well, so the straight projection finds it and nothing is
    # excluded.
    ahead = (pos[0] + math.cos(heading) * 6.0, pos[1] + math.sin(heading) * 6.0)
    ped_states = [(Ped(), ahead, (0.0, 0.0))]
    assert detector._only_on_an_uncommitted_turn(
        engine, vehicle, pos, heading, 8.0, length, width, ped_states, turn,
        (Ped(), 0.1, 0.5)) is False


def test_a_committed_vehicle_has_no_predicted_turn():
    """Once the arc exists it IS the path; predicting a second turn on top of
    it would double-count."""
    engine = make_engine()
    engine.vehicles = []
    rn = engine.road_network
    lane_id = "lane_main_ns_1"
    lane = rn.get_lane(lane_id)
    road_len = rn.get_road_length(rn.get_road(lane.road_id))
    stop_t = next(t for i, t in rn.lane_stops[lane_id] if i == "intersection_north")
    vehicle = Vehicle("vehicle_0001", lane_id, position=stop_t - 10.0 / road_len,
                      speed=8.0 / road_len, vehicle_type="car")
    engine.vehicles = [vehicle]
    assert D._predicted_turn(engine, vehicle) is not None
    vehicle.turn_arc = {"start_t": 0.0, "end_t": 1.0, "s": (0, 0),
                        "c1": (1, 0), "c2": (2, 0), "e": (3, 0)}
    assert D._predicted_turn(engine, vehicle) is None


def test_the_detector_survives_an_engine_with_no_turn_geometry():
    """
    The A/B harness runs the CURRENT src/safety against the archived engines in
    attic/, which have no predicted-turn support of their own. The detector
    resolves the turn itself for exactly that reason, but it must also degrade
    quietly rather than raising if an engine cannot answer at all.
    """
    engine = make_engine()
    engine.vehicles = []
    rn = engine.road_network
    lane_id = "lane_main_ns_1"
    lane = rn.get_lane(lane_id)
    road_len = rn.get_road_length(rn.get_road(lane.road_id))
    stop_t = next(t for i, t in rn.lane_stops[lane_id] if i == "intersection_north")
    vehicle = Vehicle("vehicle_0001", lane_id, position=stop_t - 10.0 / road_len,
                      speed=8.0 / road_len, vehicle_type="car")
    engine.vehicles = [vehicle]

    def boom(*_a, **_k):
        raise RuntimeError("this engine cannot resolve movements")

    engine._select_outgoing_lane = boom
    assert D._predicted_turn(engine, vehicle) is None
    # ... and a projector built on it still returns a usable path.
    project = D._path_projector(engine, vehicle)
    assert project is not None
    steps = project(8.0)
    assert len(steps) == pc.PREDICTION_STEPS + 1


def test_the_crosswalk_zone_reaches_across_the_turn():
    """
    A pedestrian WAITING at the kerb of the crossing on the street being turned
    into is stationary and beside the current lane, so no trajectory test can
    see them. Easing off for them is anticipation, and the zone has to say so.
    """
    engine = make_engine()
    engine.vehicles = []
    engine.pedestrians = []
    rn = engine.road_network
    junction = rn.get_intersection("intersection_north")
    lane_id, exit_lane = "lane_main_ns_1", "lane_aleks_1"
    lane = rn.get_lane(lane_id)
    road_len = rn.get_road_length(rn.get_road(lane.road_id))
    stop_t = next(t for i, t in rn.lane_stops[lane_id] if i == "intersection_north")
    vid = next(f"vehicle_{k:04d}" for k in range(8000, 8400)
               if engine._select_outgoing_lane(
                   junction, lane_id, f"vehicle_{k:04d}") == exit_lane)
    vehicle = Vehicle(vid, lane_id, position=stop_t - 8.0 / road_len,
                      speed=8.0 / road_len, vehicle_type="car")
    engine.vehicles = [vehicle]

    class FakePed:
        def __init__(self, crosswalk_id, state):
            self.crosswalk_id = crosswalk_id
            self.state = state

    turn = D._predicted_turn(engine, vehicle)
    assert turn is not None
    waiting = [FakePed("crosswalk_north_ew", "WAITING")]
    assert D._in_crosswalk_zone(engine, vehicle, waiting, turn=turn) is True
    # Without the turn the same pedestrian is on an unrelated street.
    assert D._in_crosswalk_zone(engine, vehicle, waiting, turn=None) is False
    # A pedestrian merely existing there in no crossing-relevant state does not
    # make it a zone.
    idle = [FakePed("crosswalk_north_ew", "SIDEWALK")]
    assert D._in_crosswalk_zone(engine, vehicle, idle, turn=turn) is False
