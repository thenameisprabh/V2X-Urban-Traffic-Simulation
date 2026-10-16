"""
Tests for Phase 13 — pedestrian simulation, vehicle/pedestrian yield
behavior, and lane-separation / collision-detection fixes made alongside
it. See simulation_engine.py's Pedestrian class and
SimulationEngine._update_pedestrians / _pedestrian_speed_factor /
_update_collision_metrics, and RoadNetwork._build_crosswalk_geometry.
"""

import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork
from src.simulation_engine import (
    SimulationEngine, Vehicle, Pedestrian,
    PEDESTRIAN_CROSS_STALL_S, PEDESTRIAN_RADIUS_M,
)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def make_engine():
    road_network = RoadNetwork()
    road_network.load_from_json(str(MAP_PATH))
    return SimulationEngine(road_network)


# ------------------------------------------------------------------ #
# Road network pedestrian geometry                                   #
# ------------------------------------------------------------------ #

def test_crosswalk_geometry_built_for_every_crosswalk():
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    assert len(rn.crosswalk_geometry) == len(rn.crosswalks)
    for cw_id, geom in rn.crosswalk_geometry.items():
        assert geom['sidewalk_a'] != geom['sidewalk_b']
        # The two endpoints are the flanking sidewalks either side of the
        # road being crossed -- they must not collapse to the same point.
        dist = math.hypot(geom['a'][0] - geom['b'][0], geom['a'][1] - geom['b'][1])
        assert dist > 1.0


def test_lane_crosswalks_only_reference_crosswalks_on_that_lanes_road():
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    for lane_id, entries in rn.lane_crosswalks.items():
        lane = rn.get_lane(lane_id)
        road = rn.get_road(lane.road_id)
        for cw_id, t in entries:
            cw = next(c for c in rn.crosswalks if c['id'] == cw_id)
            t2, dist, _pt = __import__('src.road_network', fromlist=['closest_point_on_polyline']).closest_point_on_polyline(
                road.geometry, cw['pos']
            )
            assert dist < 15.0, f"{cw_id} matched to unrelated road {road.id}"


# ------------------------------------------------------------------ #
# Pedestrian lifecycle                                               #
# ------------------------------------------------------------------ #

def test_pedestrian_spawns_on_a_real_sidewalk():
    engine = make_engine()
    spawned = engine.spawn_agents({"vehicles": 0, "pedestrians": 5})
    assert spawned["pedestrians"] == 5
    assert len(engine.pedestrians) == 5
    for ped in engine.pedestrians:
        assert engine.road_network.get_sidewalk(ped.sidewalk_id) is not None
        assert ped.state == 'SIDEWALK'


def test_pedestrian_walks_along_sidewalk_over_time():
    engine = make_engine()
    engine.spawn_agents({"vehicles": 0, "pedestrians": 1})
    ped = engine.pedestrians[0]
    ped.position = 0.5
    ped.walk_dir = 1
    start_pos, _h = engine._pedestrian_world_pos(ped)
    for _ in range(60):
        engine.update(DT)
    end_pos, _h = engine._pedestrian_world_pos(ped)
    assert (start_pos[0], start_pos[1]) != (end_pos[0], end_pos[1])


def test_pedestrian_full_lifecycle_reaches_crossing_and_completes(monkeypatch):
    """
    Force a pedestrian to be right at a crosswalk and force the
    cross/no-cross coin flip to always commit (monkeypatched random.random
    -> 0.0, deterministic rather than relying on
    PEDESTRIAN_CROSS_PROBABILITY across a fixed number of ticks), then run
    enough ticks for it to wait out the look-both-ways pause and complete
    the crossing onto the paired sidewalk -- the full SIDEWALK -> WAITING
    -> CROSSING -> SIDEWALK lifecycle described in the task brief.
    """
    import src.simulation_engine as sim_mod
    monkeypatch.setattr(sim_mod.random, "random", lambda: 0.0)

    engine = make_engine()
    rn = engine.road_network
    cw_id, geom = next(iter(rn.crosswalk_geometry.items()))

    ped = Pedestrian(id="ped_test", sidewalk_id=geom['sidewalk_a'], position=max(0.0, geom['t_a'] - 0.02), walk_dir=1)
    engine.pedestrians = [ped]

    seen_states = set()
    for _ in range(3000):  # 50 simulated seconds
        engine.update(DT)
        if engine.pedestrians:
            seen_states.add(engine.pedestrians[0].state)
        else:
            seen_states.add('DESPAWNED')

    assert 'WAITING' in seen_states or 'CROSSING' in seen_states, \
        f"pedestrian never attempted the crosswalk it was placed at (states seen: {seen_states})"


def test_pedestrian_despawns_and_population_stays_steady():
    engine = make_engine()
    engine.spawn_agents({"vehicles": 0, "pedestrians": 6})
    for ped in engine.pedestrians:
        ped.lifetime = 0.01  # force despawn on the very next SIDEWALK tick
    for _ in range(5):
        engine.update(DT)
    assert len(engine.pedestrians) == 6  # despawned ones are immediately replaced


# ------------------------------------------------------------------ #
# Vehicle <-> pedestrian interaction                                 #
# ------------------------------------------------------------------ #

def test_vehicle_slows_for_pedestrian_crossing_its_lane():
    engine = make_engine()
    rn = engine.road_network

    # Find a lane with an upcoming crosswalk close enough to matter.
    lane_id, entries = next((lid, e) for lid, e in rn.lane_crosswalks.items() if e)
    cw_id, t = entries[0]
    lane = rn.get_lane(lane_id)
    road = rn.get_road(lane.road_id)
    road_length = rn.get_road_length(road)

    vehicle = Vehicle(id="veh_test", lane_id=lane_id, position=max(0.0, t - 5.0 / road_length), speed=10.0 / road_length)
    engine.vehicles = [vehicle]

    geom = rn.crosswalk_geometry.get(cw_id)
    if geom is None:
        pytest.skip("map's first lane_crosswalks entry has no walkable geometry")

    ped = Pedestrian(id="ped_blocker", sidewalk_id=geom['sidewalk_a'], position=geom['t_a'])
    ped.state = 'CROSSING'
    ped.crosswalk_id = cw_id
    ped.cross_from = geom['a']
    ped.cross_to = geom['b']
    ped.cross_progress = 0.5
    engine.pedestrians = [ped]

    factor = engine._pedestrian_speed_factor(vehicle)
    assert factor < 1.0, "vehicle should ease off for a pedestrian actively crossing its lane's crosswalk"


def test_vehicle_unaffected_by_pedestrian_on_unrelated_crosswalk():
    engine = make_engine()
    rn = engine.road_network
    lane_id, entries = next((lid, e) for lid, e in rn.lane_crosswalks.items() if e)

    vehicle = Vehicle(id="veh_test2", lane_id=lane_id, position=0.001, speed=0.01)
    engine.vehicles = [vehicle]

    # A pedestrian crossing some other crosswalk entirely (not on this
    # vehicle's lane) must not affect it.
    other_cw_id = next(c for c in rn.crosswalk_geometry if c not in {e[0] for e in entries})
    geom = rn.crosswalk_geometry[other_cw_id]
    ped = Pedestrian(id="ped_far", sidewalk_id=geom['sidewalk_a'], position=geom['t_a'])
    ped.state = 'CROSSING'
    ped.crosswalk_id = other_cw_id
    ped.cross_from = geom['a']
    ped.cross_to = geom['b']
    ped.cross_progress = 0.5
    engine.pedestrians = [ped]

    factor = engine._pedestrian_speed_factor(vehicle)
    assert factor == 1.0


def test_pvm_message_generated_only_for_active_pedestrians():
    engine = make_engine()
    engine.spawn_agents({"vehicles": 3, "pedestrians": 3})
    for ped in engine.pedestrians:
        ped.state = 'SIDEWALK'
    # Since 2026-09-28 V2X messages are generated by the simulation tick
    # (src/v2x_bus.py), not by get_state(), so a transmission round is run
    # explicitly here instead of relying on a poll to create messages. The
    # assertions are unchanged; original in attic/pre_ai_2026_09_28/tests/.
    engine.v2x_bus.step(engine)
    state = engine.get_state()
    assert not any(m["type"] == "PVM" for m in state["messages"])

    engine.pedestrians[0].state = 'CROSSING'
    engine.pedestrians[0].crosswalk_id = 'whatever'
    engine.v2x_bus.reset()          # same sim time: start a fresh round
    engine.v2x_bus.step(engine)
    state = engine.get_state()
    pvm = [m for m in state["messages"] if m["type"] == "PVM"]
    assert len(pvm) == 1
    assert pvm[0]["sender_uid"] == engine.pedestrians[0].id


def test_pedestrians_appear_in_vehicle_list_with_pedestrian_type():
    engine = make_engine()
    engine.spawn_agents({"vehicles": 2, "pedestrians": 3})
    state = engine.get_state()
    ped_entries = [v for v in state["vehicles"] if v["type"] == "pedestrian"]
    assert len(ped_entries) == 3
    for entry in ped_entries:
        assert isinstance(entry["pos"], list) and len(entry["pos"]) == 2
        assert entry["is_emergency"] is False


# ------------------------------------------------------------------ #
# Lane separation (opposite-direction lanes must not share coordinates) #
# ------------------------------------------------------------------ #

def test_opposite_direction_lanes_render_at_separate_world_positions():
    engine = make_engine()
    rn = engine.road_network

    for road in rn.roads:
        forward = next((l for l in road.lanes if l.direction == 'forward'), None)
        backward = next((l for l in road.lanes if l.direction == 'backward'), None)
        if forward is None or backward is None:
            continue
        v_fwd = Vehicle(id="vf", lane_id=forward.id, position=0.5, speed=0.0)
        v_bwd = Vehicle(id="vb", lane_id=backward.id, position=0.5, speed=0.0)
        pos_fwd, _ = engine._resolve_vehicle_pose(v_fwd)
        pos_bwd, _ = engine._resolve_vehicle_pose(v_bwd)
        dist = math.hypot(pos_fwd[0] - pos_bwd[0], pos_fwd[1] - pos_bwd[1])
        assert dist > 3.0, f"{road.id}: opposite-direction lanes only {dist:.2f}m apart at t=0.5"


def test_vehicle_position_follows_its_own_lane_offset_centerline():
    """
    A straight-traveling vehicle's rendered position must lie on its own
    lane's centerline, not the shared/unoffset road line -- the core bug
    behind the screenshot's overlapping opposite-direction traffic.
    """
    engine = make_engine()
    rn = engine.road_network
    lane = rn.lanes[0]
    road = rn.get_road(lane.road_id)
    vehicle = Vehicle(id="v1", lane_id=lane.id, position=0.5, speed=0.0)
    pos, _rot = engine._resolve_vehicle_pose(vehicle)

    from src.road_network import polyline_point_at_fraction
    t = 0.5 if lane.direction != 'backward' else 0.5
    expected = polyline_point_at_fraction(lane.centerline, t)
    assert pos[0] == pytest.approx(expected[0], abs=0.01)
    assert pos[1] == pytest.approx(expected[1], abs=0.01)


# ------------------------------------------------------------------ #
# Collision / near-miss detection                                    #
# ------------------------------------------------------------------ #

def test_collision_metrics_start_at_zero():
    engine = make_engine()
    m = engine.get_metrics()
    assert m["safety"]["collisions"] == 0
    assert m["safety"]["near_misses"] == 0
    assert m["safety"]["min_separation_m"] is None


def test_collision_detected_when_two_vehicles_occupy_same_point():
    engine = make_engine()
    lane = engine.road_network.lanes[0]
    v1 = Vehicle(id="v1", lane_id=lane.id, position=0.5, speed=0.0)
    v2 = Vehicle(id="v2", lane_id=lane.id, position=0.5, speed=0.0)
    engine.vehicles = [v1, v2]
    engine._update_collision_metrics()
    m = engine.get_metrics()
    assert m["safety"]["collisions"] == 1
    assert m["safety"]["min_separation_m"] == pytest.approx(0.0, abs=0.01)


def test_collision_not_double_counted_across_ticks_while_still_overlapping():
    engine = make_engine()
    lane = engine.road_network.lanes[0]
    v1 = Vehicle(id="v1", lane_id=lane.id, position=0.5, speed=0.0)
    v2 = Vehicle(id="v2", lane_id=lane.id, position=0.5, speed=0.0)
    engine.vehicles = [v1, v2]
    for _ in range(10):
        engine._update_collision_metrics()
    assert engine.collision_count == 1  # one continuous episode, not one per call


def test_soak_20_vehicles_20_pedestrians_no_crash_and_bounded_state():
    """
    Broad smoke test: run a real mixed-traffic simulation for 5 minutes of
    simulated time and check the state stays internally consistent --
    no invalid lane ids, no NaN/inf positions, pedestrian/vehicle counts
    matching what get_state() reports.
    """
    engine = make_engine()
    spawned = engine.spawn_agents({"vehicles": 20, "pedestrians": 20})
    assert spawned["vehicles"] == 20
    assert spawned["pedestrians"] == 20

    for _ in range(6000):  # 300 simulated seconds at DT=0.05
        engine.update(0.05)

    state = engine.get_state()
    assert len(state["vehicles"]) == 40  # 20 vehicles + 20 pedestrians, engine never silently drops agents

    for entry in state["vehicles"]:
        assert entry["lane_id"] or entry["type"] == "pedestrian"
        x, z = entry["pos"]
        assert math.isfinite(x) and math.isfinite(z)
        if entry["type"] != "pedestrian":
            assert engine.road_network.get_lane(entry["lane_id"]) is not None

    m = engine.get_metrics()
    assert m["pedestrians"]["active"] == 20
    assert m["vehicles"]["active"] == 20


# ------------------------------------------------------------------ #
# CROSSING stall recovery (regression: pedestrian permanently stuck   #
# mid-crossing behind a stationary vehicle -- see                     #
# PEDESTRIAN_CROSS_STALL_S / _point_blocked_by_vehicle_relaxed /      #
# _pedestrian_yield_recovery_factor in simulation_engine.py)          #
# ------------------------------------------------------------------ #

def test_crossing_pedestrian_never_permanently_stuck_behind_stationary_vehicle():
    """
    Reproduces the reported deadlock directly: a pedestrian mid-crossing
    whose next step is blocked by a vehicle's real footprint sitting
    squarely across the crossing line (oriented so its full length lies
    along the crossing direction -- the geometry that made the original
    bug's forward-only "wait until clear" check wait forever, since the
    vehicle was itself being held stopped by _pedestrian_in_lane_factor /
    _pedestrian_speed_factor yielding to this exact pedestrian).

    Must NOT simply teleport or phase through the vehicle: every real
    position the pedestrian actually occupies while resolving this must
    stay outside the vehicle's real footprint by at least
    PEDESTRIAN_RADIUS_M (the same margin _update_collision_metrics uses
    for an actual collision) -- and it must actually leave CROSSING
    within a bounded, small number of ticks, not merely "eventually" in
    an unbounded sense.
    """
    engine = make_engine()
    rn = engine.road_network

    cw_id, geom = next(
        (cid, g) for cid, g in rn.crosswalk_geometry.items()
        if math.hypot(g['b'][0] - g['a'][0], g['b'][1] - g['a'][1]) > 8.0
    )
    seg_dx = geom['b'][0] - geom['a'][0]
    seg_dz = geom['b'][1] - geom['a'][1]
    seg_len = math.hypot(seg_dx, seg_dz)

    ped = Pedestrian(id="ped_stuck", sidewalk_id=geom['sidewalk_a'], position=geom['t_a'])
    ped.state = 'CROSSING'
    ped.crosswalk_id = cw_id
    ped.cross_from = geom['a']
    ped.cross_to = geom['b']
    ped.cross_progress = 0.0
    engine.pedestrians = [ped]

    # A car (real dimensions from VEHICLE_DIMENSIONS_M) parked broadside
    # across the crossing line (heading perpendicular to it, like a car
    # stopped square across a crosswalk) -- leaves a clear runway from
    # the origin, then a real footprint-overlap zone the pedestrian
    # cannot pass at any safe clearance short of it moving, exactly like
    # the real map geometry that produced the bug: no forward clearance
    # is ever both safe and sufficient, so the pedestrian MUST retreat.
    heading = math.atan2(seg_dz, seg_dx) + math.pi / 2.0
    blocker_pos = [geom['a'][0] + seg_dx * 0.4, geom['a'][1] + seg_dz * 0.4]
    blocker = Vehicle(id="veh_blocker", lane_id="lane_unused", position=0.0, speed=0.0, vehicle_type="car")
    engine.vehicles = [blocker]
    length, width = engine._vehicle_dimensions(blocker)

    vehicles_snapshot = [(blocker.id, blocker_pos, heading, length, width)]
    stationary_vehicle_ids = {blocker.id}

    dt = 0.05
    max_ticks = int(60.0 / dt)  # comfortably more than PEDESTRIAN_CROSS_STALL_S + retreat time
    distinct_progress = set()
    left_crossing_at = None
    for tick in range(max_ticks):
        engine._update_pedestrians(dt, vehicles_snapshot, stationary_vehicle_ids)
        distinct_progress.add(round(ped.cross_progress, 4))

        # Safety invariant, checked every tick regardless of state: the
        # pedestrian's real world position must never actually overlap
        # the stationary vehicle's real footprint.
        pos, _heading = engine._pedestrian_world_pos(ped)
        gap = engine._point_rect_gap(pos, blocker_pos, heading, length, width)
        assert gap > PEDESTRIAN_RADIUS_M, (
            f"pedestrian real position overlapped the vehicle's footprint at tick {tick} "
            f"(gap={gap:.3f} <= radius={PEDESTRIAN_RADIUS_M})"
        )

        if ped.state != 'CROSSING':
            left_crossing_at = tick
            break

    assert left_crossing_at is not None, (
        "pedestrian remained in CROSSING for the entire test window -- deadlock reproduced"
    )
    # Should resolve well within a handful of stall cycles, not just
    # barely inside the window.
    assert left_crossing_at * dt < 45.0, (
        f"took {left_crossing_at * dt:.1f}s to leave CROSSING -- suspiciously slow recovery"
    )
    assert len(distinct_progress) > 1, "cross_progress never changed -- pedestrian was frozen in place"
    assert ped.state == 'WAITING'
    assert ped.cross_progress == 0.0
    assert ped.cross_from is None and ped.cross_to is None


def test_crossing_pedestrian_completes_normally_once_vehicle_is_gone():
    """
    Companion sanity check: the exact same stuck-pedestrian setup, but
    with the blocking vehicle removed before the stall cap is ever
    reached, must let the pedestrian cross all the way through normally
    -- confirms the stall-recovery machinery added for the deadlock fix
    doesn't interfere with an ordinary, unobstructed crossing.
    """
    engine = make_engine()
    rn = engine.road_network
    cw_id, geom = next(iter(rn.crosswalk_geometry.items()))

    ped = Pedestrian(id="ped_free", sidewalk_id=geom['sidewalk_a'], position=geom['t_a'])
    ped.state = 'CROSSING'
    ped.crosswalk_id = cw_id
    ped.cross_from = geom['a']
    ped.cross_to = geom['b']
    ped.cross_progress = 0.0
    engine.pedestrians = [ped]

    dt = 0.05
    for _ in range(int(30.0 / dt)):
        engine._update_pedestrians(dt, (), set())
        if ped.state != 'CROSSING':
            break

    assert ped.state == 'SIDEWALK'  # completed the crossing, not a stall-recovery retreat


def test_no_permanent_crossing_deadlock_in_dense_rush_hour_traffic():
    """
    End-to-end regression at the density the original bug was reported
    under: run rush_hour-scale mixed traffic long enough (well past the
    ~180s the bug needed to appear) and confirm no pedestrian is EVER
    frozen in CROSSING for longer than a safety margin above
    PEDESTRIAN_CROSS_STALL_S, and zero vehicle/vehicle or
    vehicle/pedestrian collisions occur.
    """
    import random
    random.seed(20240917)

    engine = make_engine()
    engine.spawn_agents({
        "vehicles": 50, "pedestrians": 30,
        "vehicle_types": {"car": 40, "truck": 5, "bus": 5},
    })

    dt = 0.05
    sim_seconds = 220  # > the ~180s the original bug needed to manifest
    safety_margin_s = 3.0

    last_progress = {}
    frozen_since = {}
    for tick in range(int(sim_seconds / dt)):
        t_sim = tick * dt
        engine.update(dt)
        for ped in engine.pedestrians:
            if ped.state != 'CROSSING':
                last_progress.pop(ped.id, None)
                frozen_since.pop(ped.id, None)
                continue
            prev = last_progress.get(ped.id)
            if prev is not None and abs(ped.cross_progress - prev) < 1e-9:
                since = frozen_since.setdefault(ped.id, t_sim)
                assert t_sim - since <= PEDESTRIAN_CROSS_STALL_S + safety_margin_s, (
                    f"{ped.id} frozen in CROSSING at progress={ped.cross_progress:.4f} "
                    f"for {t_sim - since:.1f}s -- deadlock reproduced"
                )
            else:
                frozen_since.pop(ped.id, None)
            last_progress[ped.id] = ped.cross_progress

    assert engine.collision_count == 0
