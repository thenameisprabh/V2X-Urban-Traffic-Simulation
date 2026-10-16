"""
Emergency response, end to end.

The sequence this asserts is the one an evaluator is asked to watch:

    dispatch -> approach -> EVA broadcast -> nearby vehicles yield
             -> signal preemption -> passes through -> clears
             -> traffic resumes

Every step is checked against real engine state, not against the existence
of an emergency vehicle.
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
    EMERGENCY_ARRIVAL_RADIUS_M,
    SimulationEngine,
)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def make_engine():
    road_network = RoadNetwork()
    road_network.load_from_json(str(MAP_PATH))
    return SimulationEngine(road_network)


# ------------------------------------------------------------------ #
# Dispatch                                                            #
# ------------------------------------------------------------------ #

def test_dispatch_places_the_vehicle_on_an_approach_to_its_target():
    engine = make_engine()
    result = engine.spawn_emergency_response("central intersection", "ambulance")

    assert result["status"] == "ok"
    assert result["target_id"] == "intersection_main"

    target = engine.road_network.get_intersection("intersection_main")
    # The lane it was placed on must genuinely lead INTO that junction,
    # otherwise "dispatched to X" would be a label, not a route.
    assert result["lane_id"] in target.incoming_lanes

    vehicle = next(v for v in engine.vehicles if v.id == result["vehicle_id"])
    assert vehicle.type == "emergency"

    pos = engine._get_vehicle_world_pos(vehicle)
    distance = math.hypot(pos[0] - target.position[0], pos[1] - target.position[1])
    assert distance > EMERGENCY_ARRIVAL_RADIUS_M, (
        "emergency vehicle spawned already at its destination — the approach, "
        "the yielding and the preemption would never be observable")


def test_dispatch_never_reuses_a_live_vehicle_id():
    # The emergency id used to be vehicle_{len(vehicles)}: after any vehicle
    # left, that named a car still on the map (release pass 2026-10-06).
    engine = make_engine()
    engine.spawn_agents({"vehicles": 12, "pedestrians": 0})
    engine.vehicles = engine.vehicles[2:]          # two vehicles have left
    result = engine.spawn_emergency_response(None, "ambulance")
    assert result["status"] == "ok"
    ids = [v.id for v in engine.vehicles]
    assert len(ids) == len(set(ids))
    amb = [v for v in engine.vehicles if v.type == "emergency"]
    assert len(amb) == 1 and amb[0].id in engine.emergency_missions
    engine.spawn_agents({"vehicles": 3, "pedestrians": 0})   # later spawns
    ids = [v.id for v in engine.vehicles]
    assert len(ids) == len(set(ids))


def test_dispatch_to_an_unknown_place_is_refused_not_redirected():
    engine = make_engine()
    result = engine.spawn_emergency_response("Vulcan Central Station")

    assert result["status"] == "error"
    assert "known_locations" in result
    assert not engine.vehicles, "a refused dispatch must not spawn anything"


def test_dispatch_defaults_to_the_maps_own_primary_junction():
    engine = make_engine()
    result = engine.spawn_emergency_response()
    assert result["status"] == "ok"
    assert result["target_id"] == engine.road_network.primary_intersection().id


# ------------------------------------------------------------------ #
# The full mission                                                    #
# ------------------------------------------------------------------ #

def test_mission_runs_approach_arrival_and_clearance_then_traffic_resumes():
    engine = make_engine()
    engine.spawn_agents({"vehicles": 18, "pedestrians": 8})
    dispatch = engine.spawn_emergency_response("central intersection", "ambulance")
    assert dispatch["status"] == "ok"
    ev_id = dispatch["vehicle_id"]

    saw_responding = False
    saw_at_scene = False
    yielded_at_least_once = False

    for _ in range(60 * 200):
        engine.update(DT)
        engine.get_state()          # message generation, as the server does

        mission = engine.emergency_missions.get(ev_id)
        if mission is not None:
            saw_responding |= mission.state == "RESPONDING"
            saw_at_scene |= mission.state == "AT_SCENE"
        yielded_at_least_once |= any(
            reason == "EVA" for reason in engine._yield_reasons.values()
        )
        if mission is None:
            break

    assert saw_responding, "mission never entered RESPONDING"
    assert saw_at_scene, "emergency vehicle never reached its target junction"
    assert yielded_at_least_once, "no vehicle ever yielded to the EVA broadcast"

    # The call ended, and the vehicle left the simulation — which is what
    # makes "normal traffic resumes" observable rather than asserted.
    assert ev_id not in engine.emergency_missions
    assert all(v.id != ev_id for v in engine.vehicles)

    history = engine.emergency_status()["history"]
    record = next(m for m in history if m["vehicle_id"] == ev_id)
    assert record["state"] == "CLEARED"
    assert record["arrived_time"] is not None
    assert record["closest_distance_m"] <= EMERGENCY_ARRIVAL_RADIUS_M

    # Nothing is yielding to an EVA any more.
    engine.update(DT)
    assert not any(r == "EVA" for r in engine._yield_reasons.values())


def test_mission_records_the_junctions_it_actually_preempted():
    """`preempted_intersections` is read back from the signal controller's
    own flag, so it reports what the junction did — not what was intended."""
    engine = make_engine()
    dispatch = engine.spawn_emergency_response("central intersection")
    ev_id = dispatch["vehicle_id"]

    preempted = set()
    for _ in range(60 * 120):
        engine.update(DT)
        mission = engine.emergency_missions.get(ev_id)
        if mission is None:
            break
        preempted |= set(mission.preempted_intersections)

    history = engine.emergency_status()["history"]
    record = next(m for m in history if m["vehicle_id"] == ev_id)
    assert record["preempted_intersections"], (
        "the emergency vehicle reached its target without ever requesting "
        "priority at a single junction")
    assert "intersection_main" in record["preempted_intersections"]


def test_signal_preemption_is_recorded_as_a_v2x_response():
    engine = make_engine()
    engine.spawn_emergency_response("central intersection")

    for _ in range(60 * 60):
        engine.update(DT)
        preempts = [
            r for event in engine.v2x_events.recent(20)
            for r in event["responders"]
            if r["response"] == "PREEMPT"
        ]
        if preempts:
            assert any(r["id"].startswith("signal:") for r in preempts)
            return
    pytest.fail("signal preemption never appeared in the causal V2X ledger")


def test_clearing_the_engine_clears_missions_and_the_ledger():
    engine = make_engine()
    engine.spawn_emergency_response("central intersection")
    for _ in range(120):
        engine.update(DT)

    assert engine.emergency_missions
    engine.clear()

    assert engine.emergency_missions == {}
    assert engine.emergency_status()["history"] == []
    assert engine.v2x_events.recent(10) == []
    assert engine.v2x_events.summary()["total_events"] == 0
