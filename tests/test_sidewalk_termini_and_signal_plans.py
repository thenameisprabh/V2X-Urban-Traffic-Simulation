"""
The four invariants the final blocker pass established, asserted directly.

Each maps to a defect that was measured on this map, and each is written
so it fails if the defect returns -- whether the regression comes from the
map data or from the code that interprets it.

  1. NO SIDEWALK TERMINUS IS IN A CARRIAGEWAY.
     22 of 32 sidewalks had a road-overlap stretch running to a polyline
     terminus. A pedestrian walking to such a terminus has not reached a
     kerb, it has reached the middle of a traffic lane, and the polyline
     ends there. That is how ped_0012 walked into lane_main_ns_1 and was
     struck by vehicle_0020 at t=77.90 s (40 veh / 25 ped / seed 2).

  2. A TERMINUS ROAD STRETCH IS NEVER WALKABLE, whatever the map says.
     The junction-centre exemption that lets a pedestrian traverse a side
     street's mouth was unlocking those terminus stretches too, because a
     junction centre IS the middle of the carriageway.

  3. EVERY SIGNALISED CROSSING'S GROUP GOES RED WITHIN ONE CYCLE.
     Four junctions carried a single EW GREEN phase of 9999 s, so four
     crossings never got a protected interval and their pedestrians only
     ever crossed via the 60 s PEDESTRIAN_MAX_WAIT_S cap -- a safety
     fallback firing as the normal case.

  4. A PEDESTRIAN DOES NOT STEP IN FRONT OF A MOVING VEHICLE, even when
     the wait cap has expired and no signal is protecting it.
"""

import math
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import (RoadNetwork, SignalPhase, PEDESTRIAN_PHASE_GROUP,
                              polyline_point_at_fraction)
from src.simulation_engine import (SimulationEngine, Pedestrian, Vehicle,
                                   PEDESTRIAN_MAX_WAIT_S,
                                   PEDESTRIAN_ENTRY_SAFETY_GAP_M,
                                   PEDESTRIAN_RADIUS_M)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def network():
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    return rn


def engine(seed=7):
    random.seed(seed)
    return SimulationEngine(network())


# ------------------------------------------------------------------ #
# 1. Sidewalk geometry: no terminus inside a carriageway              #
# ------------------------------------------------------------------ #

def test_no_sidewalk_terminus_lies_inside_a_carriageway():
    eng = engine()
    rn = eng.road_network

    offenders = []
    for sw in rn.sidewalks:
        sid = sw.get("id")
        if not sid:
            continue
        for endpoint in (0.0, 1.0):
            if eng._sidewalk_point_in_road(sid, endpoint):
                offenders.append((sid, endpoint))

    assert offenders == [], (
        "sidewalk polylines ending inside a vehicle lane corridor: "
        + str(offenders)
    )


def test_no_carriageway_stretch_runs_to_a_sidewalk_terminus():
    """The stronger form of the above: not merely that the endpoint sample
    is clear, but that no masked stretch reaches either end at all."""
    eng = engine()
    offenders = []
    for sw in eng.road_network.sidewalks:
        sid = sw.get("id")
        if not sid:
            continue
        if eng._sidewalk_terminus_road_stretches(sid):
            offenders.append(sid)
    assert offenders == [], (
        "sidewalks whose carriageway overlap runs to a polyline terminus: "
        + str(offenders)
    )


def test_every_crosswalk_lands_on_footway_at_both_ends():
    """A crossing has to start and finish somewhere a pedestrian may
    stand. Before the terminus repair, crosswalk_lansi_a_ew's southern
    landing point was inside Lantinenkatu's carriageway."""
    rn = network()
    offenders = [
        (cw_id, key)
        for cw_id, geom in rn.crosswalk_geometry.items()
        for key in ("a", "b")
        if rn.point_is_on_vehicle_lane(geom[key], margin=0.0)
    ]
    assert offenders == [], (
        "crosswalk landing points inside a lane corridor: " + str(offenders)
    )


# ------------------------------------------------------------------ #
# 2. Interpretation: a terminus stretch is never walkable             #
# ------------------------------------------------------------------ #

def test_a_terminus_road_stretch_is_blocked_even_next_to_a_junction():
    """Independent of the map being correct. A synthetic sidewalk whose
    first stretch is carriageway running to t=0, right beside a junction
    centre (so the crossing exemption applies), must still be refused.

    This is the exact shape of the pre-repair sidewalk_kauppakatu_b: 5 m
    of Keskuskatu's northbound lane, 10 m from intersection_far_north's
    centre, which _sidewalk_step_blocked cleared for walking."""
    eng = engine()
    rn = eng.road_network

    # A footway laid straight down Keskuskatu's northbound lane, starting
    # inside it and running out to the west kerb.
    sid = "sidewalk_synthetic_dead_end"
    rn.sidewalks.append({
        "id": sid,
        "geometry": [[197.5, 762.0], [180.0, 762.0]],
        "width": 2.0,
    })
    rn._build_indexes()

    stretches = eng._sidewalk_terminus_road_stretches(sid)
    assert stretches, "synthetic sidewalk should start inside the carriageway"
    lo, hi = stretches[0]
    assert lo <= 1e-9, "the stretch should run to the t=0 terminus"

    # A point inside that stretch is refused for WALKING even though it is
    # well within SIDEWALK_MASK_CROSSING_EXEMPTION_M of a junction centre.
    inside = (lo + hi) / 2.0
    point = polyline_point_at_fraction(rn.get_sidewalk(sid)["geometry"], inside)
    near_junction = min(
        math.hypot(point[0] - i.position[0], point[1] - i.position[1])
        for i in rn.intersections
    )
    assert near_junction < 14.0, (
        "test is only meaningful where the crossing exemption applies; "
        f"nearest junction is {near_junction:.1f} m away"
    )
    assert eng._sidewalk_step_blocked(sid, inside), (
        "a pedestrian was allowed to walk into a carriageway stretch that "
        "dead-ends in the road"
    )


def test_turnaround_never_parks_a_pedestrian_in_the_road():
    eng = engine()
    offenders = []
    for sw in eng.road_network.sidewalks:
        sid = sw.get("id")
        if not sid:
            continue
        for endpoint, inward in ((0.0, 1), (1.0, -1)):
            where = eng._sidewalk_turnaround_position(sid, endpoint, inward)
            if eng._sidewalk_point_in_road(sid, where):
                offenders.append((sid, endpoint, where))
    assert offenders == [], (
        "turning round at the end of a footway landed in a lane: "
        + str(offenders)
    )


# ------------------------------------------------------------------ #
# 3. Signal plans: every crossing gets a protected interval           #
# ------------------------------------------------------------------ #

def test_every_signalised_crossing_group_goes_red_within_one_cycle():
    """No crossing may depend on a group that is green for the whole
    cycle. Swept for 180 s, comfortably longer than any plan on this map."""
    eng = engine()
    rn = eng.road_network

    groups = sorted({
        (geom["intersection_id"], (geom.get("direction") or "NS").upper())
        for geom in rn.crosswalk_geometry.values()
        if geom.get("intersection_id")
    })
    assert groups, "map has no signalised crossings to check"

    seen_red = set()
    for _ in range(int(180.0 / DT)):
        eng.update(DT)
        for key in groups:
            if key not in seen_red:
                if eng.intersection_manager.get_signal_state(*key) == "RED":
                    seen_red.add(key)
        if len(seen_red) == len(groups):
            break

    starved = sorted(set(groups) - seen_red)
    assert starved == [], (
        "crossing groups that never went RED in 180 s: " + str(starved)
    )


def test_a_single_movement_node_gets_no_phantom_vehicle_phase():
    """The four repaired junctions are two-arm bends. They must keep ONE
    vehicle movement -- inventing an opposing green would be inventing
    traffic that does not exist -- and gain a pedestrian phase instead."""
    rn = network()
    bends = [i for i in rn.intersections
             if len(rn.intersection_movements.get(i.id, [])) == 1
             and any(g.get("intersection_id") == i.id
                     for g in rn.crosswalk_geometry.values())]
    assert bends, "expected at least one single-movement signalised node"

    for intersection in bends:
        greens = {(p.direction or "").upper() for p in intersection.phases
                  if (p.state or "").upper() == "GREEN"}
        assert len(greens) == 1, (
            f"{intersection.id} has one traffic movement but "
            f"{len(greens)} green groups: {greens}"
        )
        assert any((p.direction or "").upper() == PEDESTRIAN_PHASE_GROUP
                   for p in intersection.phases), (
            f"{intersection.id} has a crossing but no pedestrian phase"
        )


def test_validator_repairs_a_plan_that_starves_a_crossing():
    """The loader's guard, exercised directly: a junction reduced to a
    single permanent green is repaired back into a workable plan."""
    rn = network()
    target = next(i for i in rn.intersections
                  if any(g.get("intersection_id") == i.id
                         for g in rn.crosswalk_geometry.values()))
    group = next((p.direction or "").upper() for p in target.phases
                 if (p.state or "").upper() == "GREEN")

    target.phases = [SignalPhase(name="Green " + group, duration=9999.0,
                                 state="GREEN", direction=group)]
    rn._validate_signal_plans()

    repaired = [r for r in rn.signal_plan_repairs
                if r["intersection_id"] == target.id]
    assert repaired, f"{target.id} was starving a crossing and was not repaired"

    durations = [p.duration for p in target.phases]
    assert max(durations) <= 120.0, (
        "permanent-green duration survived the repair: " + str(durations)
    )
    assert any((p.direction or "").upper() == PEDESTRIAN_PHASE_GROUP
               for p in target.phases)


def test_pedestrian_phase_reads_red_to_every_vehicle_group():
    """The pedestrian phase works by being a group no vehicle approach is
    assigned to, so NS and EW both read RED while it runs."""
    rn = network()
    target = next(i for i in rn.intersections
                  if any((p.direction or "").upper() == PEDESTRIAN_PHASE_GROUP
                         for p in i.phases))
    assert PEDESTRIAN_PHASE_GROUP not in {"NS", "EW"}
    assert PEDESTRIAN_PHASE_GROUP not in set(rn.lane_approach_groups.values())


# ------------------------------------------------------------------ #
# 4. A pedestrian never steps into a live vehicle path                #
# ------------------------------------------------------------------ #

def test_entry_gate_refuses_a_crossing_in_front_of_a_moving_vehicle():
    """The near lane is the dangerous one: a pedestrian is in it within a
    second or two of stepping off the kerb.

    A car 15 m west of the crossing line, closing at 10 m/s along the lane
    1 m beyond the kerb, is over that lane at t=1.5 s -- by which time the
    pedestrian has walked 1.7 m and is standing in it."""
    eng = engine()
    cross_from = [200.0, 500.0]
    cross_to = [200.0, 512.0]

    snapshot = [("veh_incoming", [185.0, 501.0], 0.0, 4.5, 2.0)]
    eng._vehicle_speed_index = {"veh_incoming": 10.0}
    assert eng._crossing_entry_conflict(cross_from, cross_to, snapshot)

    # The same car standing still 15 m away is no threat at all: the
    # pedestrian's whole route stays clear of its footprint.
    eng._vehicle_speed_index = {"veh_incoming": 0.0}
    assert not eng._crossing_entry_conflict(cross_from, cross_to, snapshot)


def test_entry_gate_permits_a_car_that_will_be_long_gone():
    """The gate is a prediction, not a proximity alarm. A car crossing the
    far end of the crossing right now, at speed, has cleared it many
    seconds before a 1.15 m/s pedestrian could walk that far -- refusing
    on its account would be the wait cap all over again."""
    eng = engine()
    snapshot = [("veh_passing", [185.0, 511.0], 0.0, 4.5, 2.0)]
    eng._vehicle_speed_index = {"veh_passing": 12.0}
    assert not eng._crossing_entry_conflict([200.0, 500.0], [200.0, 512.0],
                                            snapshot)


def test_entry_gate_still_blocks_a_vehicle_parked_on_the_crossing():
    eng = engine()
    cross_from = [200.0, 500.0]
    cross_to = [200.0, 512.0]
    snapshot = [("veh_stopped", [200.0, 505.0], 0.0, 4.5, 2.0)]
    eng._vehicle_speed_index = {"veh_stopped": 0.0}
    assert eng._crossing_entry_conflict(cross_from, cross_to, snapshot)


def test_entry_gate_allows_an_empty_crossing():
    eng = engine()
    assert not eng._crossing_entry_conflict([200.0, 500.0], [200.0, 512.0], [])


def test_expired_wait_cap_does_not_licence_walking_into_a_car():
    """PEDESTRIAN_MAX_WAIT_S releases a pedestrian from waiting on a
    SIGNAL. It must not release it from looking: the one case where a
    pedestrian crosses with no signal protection is exactly the case where
    it most needs to check."""
    eng = engine()
    cw_id, geom = next(iter(eng.road_network.crosswalk_geometry.items()))

    ped = Pedestrian("ped_under_test", geom["sidewalk_a"],
                     position=geom["t_a"], walk_dir=1)
    ped.state = "WAITING"
    ped.crosswalk_id = cw_id
    ped.sidewalk_id = geom["sidewalk_a"]
    ped.wait_time = PEDESTRIAN_MAX_WAIT_S + 5.0

    # A vehicle sitting squarely on this crossing's near kerb.
    heading = math.atan2(geom["b"][1] - geom["a"][1],
                         geom["b"][0] - geom["a"][0]) + math.pi / 2.0
    snapshot = [("veh_blocker", list(geom["a"]), heading, 4.5, 2.0)]

    eng.pedestrians = [ped]
    eng.vehicles = []
    eng._vehicle_speed_index = {"veh_blocker": 0.0}
    eng._update_pedestrians(DT, snapshot, frozenset())

    assert ped.state == "WAITING", (
        "the wait cap let a pedestrian step into a vehicle standing on the "
        "crossing"
    )


# ------------------------------------------------------------------ #
# 5. A vehicle never teleports onto a pedestrian                      #
# ------------------------------------------------------------------ #

def _bus_turning_round_at_the_end_of(eng, lane_id):
    rn = eng.road_network
    lane = rn.get_lane(lane_id)
    road = rn.get_road(lane.road_id)
    opposite = next(l for l in road.lanes if l.id != lane_id)
    bus = Vehicle(id="veh_bus_under_test", lane_id=lane_id, position=0.999,
                  speed=0.0, vehicle_type="bus")
    return bus, opposite.id


def test_dead_end_turn_round_refuses_to_land_on_a_pedestrian():
    """The seed-2 server replay collision, reduced to its geometry.

    A 12 m bus turned round at the end of lane_puisto_1 is placed on
    lane_puisto_2 in one step with its heading flipped, so its rear lands
    ~6 m behind the new centre -- on the footway corner. The vehicle-only
    landing check passed it; the teleport landing check must not."""
    eng = engine()
    eng.vehicles = []
    bus, return_lane = _bus_turning_round_at_the_end_of(eng, "lane_puisto_1")

    pos, heading = eng._landing_pose(bus, return_lane, 0.0)
    length, _width = eng._vehicle_dimensions(bus)
    rear = [pos[0] - math.cos(heading) * (length / 2.0 - 0.5),
            pos[1] - math.sin(heading) * (length / 2.0 - 0.5)]

    ped = Pedestrian("ped_at_corner", "sidewalk_pohjoiskuja_b", position=0.99)
    eng.pedestrians = [ped]
    eng._pedestrian_world_pos = lambda p, _pt=rear: (_pt, 0.0)

    assert eng._landing_blocker(bus, return_lane, 0.0) is None, (
        "precondition: no vehicle is anywhere near this landing")
    blocker = eng._teleport_landing_blocker(bus, return_lane, 0.0)
    assert blocker is not None and blocker[0] == "ped_at_corner", (
        "a bus was allowed to turn round with its rear landing on a pedestrian")


def test_turn_round_never_lands_within_clearance_of_a_pedestrian():
    """With the natural landing point blocked by a pedestrian, the
    turn-round may still happen -- its slot search looks further down the
    return lane for a clear place -- but wherever it lands must be clear
    of that pedestrian."""
    from src.simulation_engine import TURN_ARC_PEDESTRIAN_CLEARANCE_M

    eng = engine()
    bus, return_lane = _bus_turning_round_at_the_end_of(eng, "lane_puisto_1")
    bus.position = 1.02
    eng.vehicles = [bus]

    corner, _h = eng._landing_pose(bus, return_lane, 0.02)
    eng.pedestrians = [Pedestrian("ped_at_corner", "sidewalk_pohjoiskuja_b")]
    eng._pedestrian_world_pos = lambda p, _pt=list(corner): (_pt, 0.0)

    eng._recycle_vehicle(bus)

    if bus.lane_id == "lane_puisto_1":
        assert bus.awaiting_uturn
        assert "ped_at_corner" in eng._carry_blockers.get(bus.id, {})
    else:
        pos, heading = eng._resolve_vehicle_pose(bus)
        length, width = eng._vehicle_dimensions(bus)
        gap = eng._point_rect_gap(corner, pos, heading, length, width) - PEDESTRIAN_RADIUS_M
        assert gap >= TURN_ARC_PEDESTRIAN_CLEARANCE_M, (
            f"the bus turned round {gap:.2f} m from a pedestrian")


def test_turn_round_waits_when_every_slot_has_a_pedestrian():
    """If no slot within reach is clear, the vehicle must hold at the end
    of its street with a pedestrian recorded as the reason -- otherwise the
    progress invariant sees an unexplained stop."""
    from src.simulation_engine import UTURN_SLOT_SEARCH_RANGE_M

    eng = engine()
    bus, return_lane = _bus_turning_round_at_the_end_of(eng, "lane_puisto_1")
    bus.position = 1.02
    eng.vehicles = [bus]
    road_length = eng.road_network.get_road_length(
        eng.road_network.get_road(eng.road_network.get_lane(return_lane).road_id))

    points = {}
    d = 0.0
    while d <= UTURN_SLOT_SEARCH_RANGE_M + 6.0:
        pos, _h = eng._landing_pose(bus, return_lane, 0.02 + d / road_length)
        points[f"ped_{int(d):02d}"] = list(pos)
        d += 1.5
    eng.pedestrians = [Pedestrian(pid, "sidewalk_pohjoiskuja_b") for pid in points]
    eng._pedestrian_world_pos = lambda p, _pts=points: (_pts[p.id], 0.0)

    eng._recycle_vehicle(bus)

    assert bus.lane_id == "lane_puisto_1", "the bus turned round onto a pedestrian"
    assert bus.awaiting_uturn
    assert set(eng._carry_blockers.get(bus.id, {})) & set(points)


def test_exit_room_checks_still_answer_only_for_vehicles():
    """The crossing- and intersection-exit gates ask whether a STATIONARY
    VEHICLE holds the exit and release when the blocker is not one. A
    pedestrian reported through _landing_blocker could mask a real stopped
    vehicle there, so pedestrians must stay out of that method."""
    eng = engine()
    eng.vehicles = []
    bus, return_lane = _bus_turning_round_at_the_end_of(eng, "lane_puisto_1")
    pos, _heading = eng._landing_pose(bus, return_lane, 0.0)
    eng.pedestrians = [Pedestrian("ped_on_landing", "sidewalk_pohjoiskuja_b")]
    eng._pedestrian_world_pos = lambda p, _pt=list(pos): (_pt, 0.0)
    assert eng._landing_blocker(bus, return_lane, 0.0) is None

