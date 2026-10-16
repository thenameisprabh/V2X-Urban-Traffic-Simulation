"""
Deterministic turning-vehicle / crossing-pedestrian scenarios on the real
Keskustori network.

The situation, which is a real and ordinary one rather than a contrived
geometry: a car approaches `intersection_north` northbound on lane_main_ns_1
and turns right onto lane_aleksanterinkatu (lane_aleks_1) -- the movement
`_select_outgoing_lane` gives it, not a scripted one. 10 m past that junction,
across the street it is turning into, sits `crosswalk_north_ew`. That crossing
is controlled by the EW vehicle group, which is RED while the car's own NS
approach is GREEN -- so a pedestrian gets WALK across exactly the path the car
is about to drive, at the same moment the car is released to drive it.

This is the permissive right turn across a signalised crossing, and it is the
case both of the engine's blind spots lived in:

  * the vehicle's own hazard rule projected it straight on until it committed
    the turn (the K1 residual, fixed 2026-09-26);
  * the pedestrian's own entry check projected vehicles straight on along
    their current heading, so a car about to turn across the crossing looked
    like a car going past it (limitation 4 of the 2026-09-26 pass -- measured
    closest approach 0.2 m on realism seed 2026; fixed 2026-09-27).

Nothing is scripted after build(): every agent runs the ordinary engine rules,
so any engine version can be run against the same build and compared.

CASES
-----
Each is built by `build(engine, case=...)`. The three "must yield" cases put a
pedestrian on the path the turn will drive; the three "must not yield" cases
put one somewhere a correct rule has no business reacting to, which is what
makes the response spatially justified rather than blanket caution.

MUST yield -- a pedestrian on the path the turn will drive, still there when
the car gets there:

  across_turn       a pedestrian stepping onto crosswalk_north_ew as the car
                    approaches -- directly across the predicted turn path.
  multiple          three pedestrians strung across crosswalk_north_ew.
  perpendicular     a pedestrian on crosswalk_north_ns -- the crossing on the
                    car's OWN approach road, 3 m past its stop line, walking
                    perpendicular to it. On the straight part of the path:
                    the control that shows the pre-existing crossing rule
                    still works.

MAY yield -- the timing decides, and either answer can be correct, so only the
safety properties are required. These are the two orderings the brief asks for
and they are kept as measured cases rather than being tuned until they yield:

  already_crossing  a pedestrian already half way over crosswalk_north_ew when
                    the car appears. Measured: it reaches the far kerb before
                    the car arrives, so no yield is needed and none happens
                    (closest 6.99 m). A correct outcome, and not the same
                    thing as ignoring it -- which is why the assertion is on
                    the clearance and the completion, not on the factor.
  late_entry        the pedestrian still on the kerb, able to step off only
                    once the car has committed its arc. Measured: its own
                    entry check holds it until the car has passed, and it then
                    crosses behind (closest 1.88 m). The mechanism is tested
                    directly in tests/test_turning_pedestrian_safety.py rather
                    than through this closest-approach figure, which moves
                    with the entry TIME and so cannot cleanly A/B the check.

MUST NOT yield -- somewhere a correct rule has no business reacting to. Without
these, "no collisions" would be satisfied by stopping for everybody:

  parallel_behind   a pedestrian on crosswalk_lansi_a_ew: the same street the
                    car is turning ONTO, but 160 m the other way, so the car
                    turns away from it.
  straight_ahead_far  a pedestrian on crosswalk_far_north_ns, 280 m ahead on
                    the road the car is LEAVING -- where it would have gone
                    had it not turned. Reacting to it would mean the rule is
                    keying off "my current road" at a distance no lookahead
                    reaches.
"""

import random

DEFAULT_SEED = 2027
BACKGROUND_VEHICLES = 20
BACKGROUND_PEDESTRIANS = 10

JUNCTION = "intersection_north"
TURNER_LANE = "lane_main_ns_1"
EXIT_LANE = "lane_aleks_1"
# The crossing 10 m past the junction, across the street being turned into.
TURN_CROSSWALK = "crosswalk_north_ew"
# The crossing on the turner's own approach road, 3 m past its stop line.
APPROACH_CROSSWALK = "crosswalk_north_ns"
# Same street as EXIT_LANE but 160 m the other way -- the car turns away.
BEHIND_CROSSWALK = "crosswalk_lansi_a_ew"
# 280 m ahead on the road the car is LEAVING: straight on past the junction,
# where it would have gone had it not turned. Chosen instead of a crossing
# further along the EXIT street, which the car reaches inside the run (measured:
# it passed crosswalk_corner_ne_ew at 2.49 m after 22 s, so that crossing was
# not a "nowhere near" case at all).
FAR_CROSSWALK = "crosswalk_far_north_ns"

# How far back the turner starts, measured to its stop line. Far enough that
# it is still free-running when the scenario begins, so whatever it does next
# is a reaction and not its starting state.
TURNER_BEFORE_STOP_M = 70.0
# Background traffic is cleared from the subject lanes within this distance of
# the junction so the turner meets exactly what it is placed to meet.
CLEAR_RADIUS_M = 140.0

MUST_YIELD = ("across_turn", "multiple", "perpendicular")
MAY_YIELD = ("already_crossing", "late_entry")
MUST_NOT_YIELD = ("parallel_behind", "straight_ahead_far")
CASES = MUST_YIELD + MAY_YIELD + MUST_NOT_YIELD

# Which crossing each case's subject pedestrian(s) use, and their progress
# across it at build time (None = still on the footway, walking to the kerb).
_CASE_SPEC = {
    "across_turn":      (TURN_CROSSWALK,     (0.05,)),
    "already_crossing": (TURN_CROSSWALK,     (0.5,)),
    "late_entry":       (TURN_CROSSWALK,     (None,)),
    "multiple":         (TURN_CROSSWALK,     (0.1, 0.35, 0.6)),
    "perpendicular":    (APPROACH_CROSSWALK, (0.2,)),
    "parallel_behind":  (BEHIND_CROSSWALK,   (0.3,)),
    "straight_ahead_far": (FAR_CROSSWALK,    (0.3,)),
}

# Footway distance to the kerb for a `late_entry` pedestrian: far enough that
# it is still walking when the car commits, close enough that it reaches the
# kerb inside the run.
LATE_ENTRY_BEFORE_KERB_M = 12.0


def _lane_len(rn, lane_id):
    lane = rn.get_lane(lane_id)
    road = rn.get_road(lane.road_id) if lane else None
    return rn.get_road_length(road) if road else 0.0


def _turner_id(engine, junction):
    """First unused vehicle_8xxx id whose deterministic movement at
    `junction` from TURNER_LANE is the turn onto EXIT_LANE.

    Picked rather than forced: the turn under test is the one
    `_select_outgoing_lane` really chooses for this vehicle, so the scenario
    cannot be accused of scripting the manoeuvre it then measures.
    """
    used = {v.id for v in engine.vehicles}
    for k in range(8000, 8200):
        vid = f"vehicle_{k:04d}"
        if vid in used:
            continue
        if engine._select_outgoing_lane(junction, TURNER_LANE, vid) == EXIT_LANE:
            return vid
    raise RuntimeError("no turner id maps to the exit lane")


def build(engine, case="across_turn", seed=DEFAULT_SEED):
    """Reset `engine` to one scenario case; return the named subjects."""
    if case not in _CASE_SPEC:
        raise ValueError(f"unknown case {case!r}; known: {sorted(_CASE_SPEC)}")
    from ..intersection_manager import IntersectionManager
    from ..road_network import polyline_length
    from ..simulation_engine import Pedestrian, Vehicle

    random.seed(seed)
    engine.clear()
    engine.intersection_manager = IntersectionManager(
        engine.road_network.intersections)
    engine.signal_compliance.intersection_manager = engine.intersection_manager
    engine.spawn_agents({"vehicles": BACKGROUND_VEHICLES,
                         "pedestrians": BACKGROUND_PEDESTRIANS})
    rn = engine.road_network
    J = rn.get_intersection(JUNCTION)
    crosswalk_id, progresses = _CASE_SPEC[case]

    # Keep the subject lanes clear near the junction, so nothing except the
    # subjects is in the turner's way.
    subject_lanes = {TURNER_LANE, EXIT_LANE}
    keep = []
    for v in engine.vehicles:
        if v.lane_id in subject_lanes:
            lane = rn.get_lane(v.lane_id)
            base = rn.lane_frame_t(lane, rn.get_road(lane.road_id), J.position)
            if abs(v.position - base) * _lane_len(rn, v.lane_id) <= CLEAR_RADIUS_M:
                continue
        keep.append(v)
    engine.vehicles = keep
    # ... and no background pedestrian may use any crossing this case names,
    # so every reaction is attributable to a subject.
    named = {TURN_CROSSWALK, APPROACH_CROSSWALK, BEHIND_CROSSWALK, FAR_CROSSWALK}
    engine.pedestrians = [
        p for p in engine.pedestrians
        if p.crosswalk_id not in named
        and getattr(p, "approach_crosswalk", None) not in named]

    subjects = {"seed": seed, "case": case, "junction": JUNCTION,
                "crosswalk_id": crosswalk_id,
                "must_yield": case in MUST_YIELD,
                "may_yield": case in MAY_YIELD,
                "must_not_yield": case in MUST_NOT_YIELD}

    # the turning vehicle ---------------------------------------------------
    L = _lane_len(rn, TURNER_LANE)
    stop_t = next(t for i, t in rn.lane_stops[TURNER_LANE] if i == JUNCTION)
    vid = _turner_id(engine, J)
    turner = Vehicle(vid, TURNER_LANE,
                     position=stop_t - TURNER_BEFORE_STOP_M / L,
                     speed=engine._spawn_speed_fraction(TURNER_LANE, "car"),
                     vehicle_type="car")
    turner.smoothed_speed_mps = turner.speed * L
    engine.vehicles.append(turner)
    subjects["turner"] = {"vehicle_id": vid, "lane_id": TURNER_LANE,
                          "exit_lane": EXIT_LANE,
                          "before_stop_m": TURNER_BEFORE_STOP_M}

    # the subject pedestrian(s) ---------------------------------------------
    geom = rn.crosswalk_geometry[crosswalk_id]
    ped_ids = []
    for idx, progress in enumerate(progresses):
        pid = f"ped_subject_{idx}"
        if progress is None:
            # Still on the footway, walking to this crossing's kerb, having
            # already decided to cross here (the engine's own approach state).
            sw = rn.get_sidewalk(geom["sidewalk_a"])
            sw_len = polyline_length(sw["geometry"])
            kerb_t = geom["t_a"]
            ped = Pedestrian(pid, sidewalk_id=geom["sidewalk_a"],
                             position=kerb_t + LATE_ENTRY_BEFORE_KERB_M / sw_len,
                             walk_dir=-1)
            ped.approach_crosswalk = crosswalk_id
            ped.approach_kerb_t = kerb_t
            ped._last_checked_crosswalk = crosswalk_id
        else:
            ped = Pedestrian(pid, sidewalk_id=geom["sidewalk_a"],
                             position=geom["t_a"])
            ped.state = "CROSSING"
            ped.crosswalk_id = crosswalk_id
            ped.cross_from = list(geom["a"])
            ped.cross_to = list(geom["b"])
            ped.cross_progress = progress
        ped.lifetime = 1e9
        engine.pedestrians.append(ped)
        ped_ids.append(pid)
    subjects["pedestrian_ids"] = ped_ids
    return subjects


def measure(engine, subjects, seconds=60.0, dt=1.0 / 60.0):
    """
    Run a built scenario and report what happened, measured from engine state.

    Everything here is observed, not asserted: the caller (a test, or
    tools/turning_pedestrian_scenario.py) decides what the numbers have to be.

    Returned, per run:
      min_body_gap_m        closest footprint-to-body clearance between the
                            turner and any subject pedestrian, over the whole
                            run. The safety number: it must stay positive.
      yielded_for_subject   the turner's pedestrian factor fell below 1.0 on a
                            tick when the binding hazard named a subject
                            pedestrian. Attributed, not merely coincident --
                            a vehicle slowing for something else does not
                            count as yielding to this pedestrian.
      min_factor_for_subject / stopped_for_subject
      committed_turn        the turner actually took the arc onto EXIT_LANE.
      resumed_after_clear   after the last subject pedestrian left the
                            crossing, the turner was moving again. This is
                            what separates "yielded" from "deadlocked".
      subjects_completed    subject pedestrians that finished their crossing.
      collisions            engine collision counters, both kinds.
    """
    turner_id = subjects["turner"]["vehicle_id"]
    subject_ids = set(subjects["pedestrian_ids"])
    exit_lane = subjects["turner"]["exit_lane"]

    min_gap = float("inf")
    min_factor = 1.0
    yielded = stopped = committed = False
    ever_crossing = set()
    completed = set()
    last_subject_on_crossing_t = None
    speed_after_clear = 0.0
    hazard_kinds = set()
    factor_ticks = 0

    for _ in range(int(seconds / dt)):
        engine.update(dt)
        turner = next((v for v in engine.vehicles if v.id == turner_id), None)
        peds = {p.id: p for p in engine.pedestrians if p.id in subject_ids}
        for pid, ped in peds.items():
            if ped.state == "CROSSING":
                ever_crossing.add(pid)
            elif pid in ever_crossing:
                completed.add(pid)
        on_crossing = [p for p in peds.values() if p.state == "CROSSING"]
        if on_crossing:
            last_subject_on_crossing_t = engine.time

        if turner is None:
            continue
        if turner.lane_id == exit_lane or turner.turn_arc is not None:
            committed = True

        factor = engine._last_pedestrian_factors.get(turner_id, 1.0)
        hazard = engine._ped_hazards.get(turner_id)
        if factor < 1.0:
            factor_ticks += 1
            if hazard and hazard.get("pedestrian_id") in subject_ids:
                yielded = True
                hazard_kinds.add(hazard.get("kind"))
                min_factor = min(min_factor, factor)
                if factor <= 0.05:
                    stopped = True
            elif not hazard and _crossing_rule_names_subject(
                    engine, turner, subject_ids):
                # The ordinary crossing/in-lane rules do not publish a
                # hazard record; attribute through the crossing the subject
                # is on instead.
                yielded = True
                min_factor = min(min_factor, factor)
                if factor <= 0.05:
                    stopped = True

        for ped in peds.values():
            try:
                pos, heading = engine._resolve_vehicle_pose(turner)
                ppos, _h = engine._pedestrian_world_pos(ped)
            except Exception:
                continue
            if pos is None or ppos is None:
                continue
            length, width = engine._vehicle_dimensions(turner)
            from ..simulation_engine import PEDESTRIAN_RADIUS_M
            gap = engine._point_rect_gap(ppos, pos, heading, length,
                                         width) - PEDESTRIAN_RADIUS_M
            min_gap = min(min_gap, gap)

        if (last_subject_on_crossing_t is not None
                and not on_crossing
                and engine.time > last_subject_on_crossing_t + 0.5):
            speed_after_clear = max(speed_after_clear,
                                    abs(engine._vehicle_speed_mps(turner)))

    safety = engine.get_metrics()["safety"]
    return {
        "case": subjects["case"],
        "must_yield": subjects["must_yield"],
        "may_yield": subjects["may_yield"],
        "must_not_yield": subjects["must_not_yield"],
        "min_body_gap_m": (None if min_gap == float("inf") else round(min_gap, 3)),
        "yielded_for_subject": yielded,
        "min_factor_for_subject": round(min_factor, 4),
        "stopped_for_subject": stopped,
        "yield_ticks_any_cause": factor_ticks,
        "hazard_kinds": sorted(k for k in hazard_kinds if k),
        "committed_turn": committed,
        "subjects_started_crossing": sorted(ever_crossing),
        "subjects_completed": sorted(completed),
        "resumed_after_clear_mps": round(speed_after_clear, 3),
        "vehicle_pedestrian_collisions":
            safety["vehicle_pedestrian_collisions"],
        "vehicle_vehicle_collisions": safety["vehicle_vehicle_collisions"],
        "red_light_violations":
            safety["signal_compliance"]["red_light_violations"],
        "detector_under_yields": engine.pedestrian_conflict.summary()["under_yields"],
    }


def _crossing_rule_names_subject(engine, turner, subject_ids):
    """True when a subject pedestrian is WAITING/CROSSING at the crossing the
    turner's own crossing rule is looking at, so a slowdown with no hazard
    record is still attributable to that pedestrian."""
    try:
        upcoming = engine.road_network.get_upcoming_crosswalk(
            turner.lane_id, turner.position)
    except Exception:
        return False
    if upcoming is None:
        return False
    crosswalk_id = upcoming[0]
    return any(p.id in subject_ids and p.crosswalk_id == crosswalk_id
               and p.state in ("WAITING", "CROSSING")
               for p in engine.pedestrians)
