"""
No teleportation: a vehicle's rendered position moves continuously.

Found in this pass by measuring rather than looking. `_turn_arc_is_clear`
sampled the turn arc up to end_t, and `_resolve_vehicle_pose` self-clears
an arc once position >= end_t -- so validating an arc deleted it. Every
turn that passed its own swept-path check was drawn as a jump from the
stop line to the landing point: 101 of 103 lane changes in a 120 s run
jumped more than 2 m in one tick, worst 17.41 m. The same bug silently
disabled every behaviour gated on `turn_arc is not None`.

Dead-end U-turns had no arc at all and were drawn as a sideways slide
(worst 12.99 m in one tick).
"""

import contextlib
import io
import math
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork                            # noqa: E402
from src.simulation_engine import (SimulationEngine,                # noqa: E402
                                   TURN_ARC_STALL_RELEASE_S,
                                   PEDESTRIAN_RADIUS_M)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0

# Fastest vehicle on this map is ~14 m/s: 0.23 m per tick. A turn arc's
# first sample adds at most a few tens of centimetres of curvature. 4 m in
# one tick is unambiguously a discontinuity, not motion.
TELEPORT_M = 4.0


def run_and_measure(seed, vehicles=30, pedestrians=15, seconds=90):
    """
    Returns (engine, jumps, lane_changes, repositions).

    A jump is split from a REPOSITION: when a vehicle has been stuck on a
    turn arc for TURN_ARC_STALL_RELEASE_S the engine drops the arc, which
    moves its rendered pose from the curve back onto its lane. That is a
    deliberate, counted event (see TURN_ARC_STALL_RELEASE_S) and the only
    discontinuity this engine is allowed to produce.
    """
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        engine = SimulationEngine(network)
        engine.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
        last, jumps, lane_changes, repositions = {}, [], 0, 0
        for _ in range(int(60 * seconds)):
            lanes = {v.id: v.lane_id for v in engine.vehicles}
            stalled = {v.id: v.stall_time for v in engine.vehicles}
            released_before = engine.turn_arc_stall_releases
            engine.update(DT)
            released = engine.turn_arc_stall_releases > released_before
            for v in engine.vehicles:
                pos, _h = engine._resolve_vehicle_pose(v)
                if pos is None:
                    continue
                if v.id in last:
                    if lanes.get(v.id) != v.lane_id:
                        lane_changes += 1
                    step = math.dist(pos, last[v.id])
                    if step > TELEPORT_M:
                        stuck = stalled.get(v.id, 0.0)
                        if released and stuck >= TURN_ARC_STALL_RELEASE_S:
                            repositions += 1
                        else:
                            jumps.append((v.id, round(step, 2),
                                          lanes.get(v.id), v.lane_id,
                                          round(stuck, 1)))
                last[v.id] = pos
    return engine, jumps, lane_changes, repositions


@pytest.mark.parametrize("seed", [1234, 4242])
def test_no_vehicle_jumps_across_a_turn_or_u_turn(seed):
    engine, jumps, lane_changes, repositions = run_and_measure(seed)
    assert lane_changes > 20, "setup: not enough turns to test anything"
    assert jumps == [], f"rendered jumps over {TELEPORT_M} m: {jumps[:5]}"
    assert engine.collision_count == 0
    # Repositions are permitted but must stay rare and attributable: one
    # per release at most, and a release only happens to a vehicle that has
    # been stuck mid-turn for 8 s.
    assert repositions <= engine.turn_arc_stall_releases
    # Since 2026-10-22 a release moves the body at most
    # TURN_ARC_RELEASE_MAX_JUMP_M, except the counted last resort after
    # TURN_ARC_LAST_RESORT_RELEASE_S, so only those may exceed TELEPORT_M.
    assert repositions <= engine.turn_arc_last_resort_releases


def test_validating_a_turn_arc_does_not_delete_it():
    """The mechanism itself, independent of traffic."""
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        engine = SimulationEngine(network)
    from src.simulation_engine import Vehicle, Pedestrian

    vehicle = Vehicle("v", "lane_main_ns_1", position=0.40, speed=0.01)
    other = Vehicle("o", "lane_main_ew_1", position=0.10, speed=0.0)
    engine.vehicles = [vehicle, other]
    arc = {'s': [0, 0], 'c1': [0, 1], 'c2': [1, 2], 'e': [2, 2],
           'start_t': 0.40, 'end_t': 0.41, 'intersection_id': None}
    vehicle.turn_arc = dict(arc)
    engine._turn_arc_is_clear(vehicle)
    assert vehicle.turn_arc is not None
    assert vehicle.position == 0.40


def test_arc_release_never_lands_on_a_pedestrian():
    """
    The release that drops a stalled turn arc is a TELEPORT, and must be
    held to the same landing check as every other discontinuous move.

    Found by the complete suite at 25 vehicles / 25 pedestrians, seed 1234,
    after every targeted suite for the pass had passed. vehicle_0001 was
    stopped mid-arc at (46.4, 733.0) yielding to ped_0009, stopped in its
    crosswalk at (48.9, 735.3). At 8.0 s of stall the release fired and
    placed the car at its lane pose (47.2, 733.9) -- 1.2 m TOWARD the
    pedestrian, footprint gap 0.000 m.

    It then deadlocked both of them for the rest of the run: a CROSSING
    pedestrian needs PEDESTRIAN_CROSS_RECOVERY_GAP_M to inch past a stopped
    car, which 0.000 m can never give, so the car waited for the pedestrian
    and the pedestrian could not leave. 149.1 s stall.

    This asserts the invariant directly rather than re-running that seed:
    whenever a release fires, the pose the vehicle lands in is clear.

    2026-10-22: a stalled arc is no longer dropped while the vehicle is
    held by a pedestrian (it waits on its arc), and is dropped at all only
    when the body moves at most TURN_ARC_RELEASE_MAX_JUMP_M
    (_arc_stall_recover). The case above is now a pedestrian wait, so this
    run may see no release; it must still REACH the stalled-arc handling,
    and any vehicle that loses its arc must not land on a pedestrian, nor
    move more than TURN_ARC_RELEASE_MAX_JUMP_M unless it was the counted
    last resort (TURN_ARC_LAST_RESORT_RELEASE_S).
    """
    from src.simulation_engine import TURN_ARC_RELEASE_MAX_JUMP_M
    random.seed(1234)
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        engine = SimulationEngine(network)
        # 2026-11-16: 70 / 40, not 25 / 25. With that pass's braking and
        # following changes no turn arc stalls at all at 25 / 25 (0 releases,
        # pedestrian waits, recoveries and rollbacks in 180 s on seeds 1234,
        # 7, 42, 2024, 5 and 99), so the setup check below could not be met
        # and nothing was being tested. At 70 / 40 stalled arcs still occur.
        engine.spawn_agents({"vehicles": 70, "pedestrians": 40})

        releases = 0
        for _ in range(int(60 * 180)):
            before = engine.turn_arc_stall_releases
            last_resort_before = engine.turn_arc_last_resort_releases
            arcs = {v.id: v.turn_arc is not None for v in engine.vehicles}
            poses = {v.id: engine._resolve_vehicle_pose(v)[0] for v in engine.vehicles}
            engine.update(DT)
            if engine.turn_arc_stall_releases == before:
                continue
            releases += engine.turn_arc_stall_releases - before
            for v in engine.vehicles:
                if (arcs.get(v.id) and v.turn_arc is None and v.id in poses
                        and engine.turn_arc_last_resort_releases == last_resort_before):
                    moved = math.dist(engine._resolve_vehicle_pose(v)[0], poses[v.id])
                    assert moved <= TURN_ARC_RELEASE_MAX_JUMP_M + 0.3, (v.id, moved)
            # Every vehicle that lost its arc this tick must be clear of
            # every pedestrian where it now stands.
            for v in engine.vehicles:
                if not (arcs.get(v.id) and v.turn_arc is None):
                    continue
                pos, heading = engine._resolve_vehicle_pose(v)
                if pos is None:
                    continue
                length, width = engine._vehicle_dimensions(v)
                for ped in engine.pedestrians:
                    ppos, _ = engine._pedestrian_world_pos(ped)
                    if ppos is None:
                        continue
                    gap = (engine._point_rect_gap(ppos, pos, heading,
                                                  length, width)
                           - PEDESTRIAN_RADIUS_M)
                    assert gap > 0.0, (
                        f"{v.id} released its turn arc onto {ped.id} "
                        f"(footprint gap {gap:.3f} m)")

    handled = (releases + engine.turn_arc_stall_pedestrian_wait_ticks
               + engine.turn_arc_stall_recoveries + engine.turn_arc_stall_rollbacks)
    assert handled > 0, "setup: no stalled arc reached, so nothing was tested"
    assert engine.collision_count_vehicle_pedestrian == 0
