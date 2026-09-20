"""
Applying a scenario SETS the scene; it does not pile onto the last one.

Observed defect, and the single largest cause of "traffic never recovers":
both scenario entry points spawned without ever removing anything. The
preset endpoint (POST /api/scenario/{name}) called spawn_agents directly,
and ScenarioManager.execute did the same, so every use of the scenario
controls — exactly what an evaluator does — stacked another full scenario
on top of the running one.

The live server was found in that state: 53410 ticks, 106 vehicles on a
16-road map, all 106 stationary, average speed 0.0 m/s. No intersection
logic can recover from that, because it is not a deadlock — the network
is simply over capacity. "Create heavy traffic with 25 vehicles" has to
mean the scene ends up with 25 vehicles in it.
"""

import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
from src.prompt_parser import PromptParser
from src.scenario_manager import ScenarioManager

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def engine(seed=42):
    random.seed(seed)
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    return SimulationEngine(rn)


def test_repeated_scenarios_do_not_accumulate():
    """The 106-vehicle gridlock, reproduced as an assertion."""
    eng = engine()
    parser, manager = PromptParser(), ScenarioManager()
    request = parser.to_scenario_request("Create heavy traffic")

    for _ in range(6):
        manager.execute(request, eng)
        for _ in range(int(2 / DT)):
            eng.update(DT)

    assert len(eng.vehicles) <= request.vehicle_count + 1, (
        f"six applications of a {request.vehicle_count}-vehicle scenario left "
        f"{len(eng.vehicles)} vehicles on the map — scenarios are accumulating")


def test_set_population_trims_and_tops_up():
    eng = engine()
    eng.spawn_agents({"vehicles": 30, "pedestrians": 10})
    assert len(eng.vehicles) == 30

    eng.set_population(vehicles=10)
    assert len(eng.vehicles) == 10, "population was not trimmed down"

    eng.set_population(vehicles=25)
    assert len(eng.vehicles) == 25, "population was not topped back up"


def test_population_is_capped_at_network_capacity_and_says_so():
    eng = engine()
    capacity = eng.network_vehicle_capacity()
    result = eng.set_population(vehicles=capacity + 500)
    assert len(eng.vehicles) <= capacity
    assert result["clamped"] is True, (
        "an over-capacity request was clamped but not reported")


def test_emergency_vehicles_are_not_trimmed_away_mid_mission():
    eng = engine()
    eng.spawn_agents({"vehicles": 20, "pedestrians": 0})
    dispatch = eng.spawn_emergency_response(kind="ambulance")
    assert dispatch["status"] == "ok"
    ev_id = dispatch["vehicle_id"]

    eng.set_population(vehicles=5)
    assert any(v.id == ev_id for v in eng.vehicles), (
        "trimming the population deleted an emergency vehicle on an active mission")


def test_crossing_pedestrians_are_not_deleted_out_of_the_road():
    eng = engine(5)
    eng.spawn_agents({"vehicles": 15, "pedestrians": 30})
    for _ in range(int(60 / DT)):
        eng.update(DT)

    crossing = {p.id for p in eng.pedestrians if p.state == "CROSSING"}
    if not crossing:
        return  # nothing mid-crossing at this instant; nothing to assert

    eng.set_population(pedestrians=1)
    survivors = {p.id for p in eng.pedestrians}
    assert crossing <= survivors, (
        "a pedestrian was removed while still in the road mid-crossing")


def test_a_located_scenario_happens_near_that_location():
    """
    `location` was resolved against the map and then used only to aim the
    emergency vehicle, so "near the central intersection" scattered agents
    across the whole 1100x1180 m network.
    """
    eng = engine(3)
    request = PromptParser().to_scenario_request(
        "Spawn 12 pedestrians near the central intersection.")
    result = ScenarioManager().execute(request, eng)
    assert result["status"] == "ok"
    assert result["location"] is not None, "location was not resolved at all"

    import math
    target = result["location"]["position"]
    distances = []
    for ped in eng.pedestrians:
        pos, _h = eng._pedestrian_world_pos(ped)
        distances.append(math.hypot(pos[0] - target[0], pos[1] - target[1]))
    assert distances
    assert min(distances) < 120.0, (
        f"nothing spawned near {result['location']['name']}; closest pedestrian "
        f"was {min(distances):.0f} m away")


def test_scenario_reports_only_what_really_happened():
    """Every reported action must correspond to real engine state."""
    eng = engine()
    request = PromptParser().to_scenario_request(
        "Spawn an ambulance near the central intersection and make traffic yield.")
    result = ScenarioManager().execute(request, eng)

    assert result["status"] == "ok"
    assert result["spawned"]["active_vehicles"] == len(eng.vehicles)
    assert result["spawned"]["active_pedestrians"] == len(eng.pedestrians)
    if request.emergency_vehicle:
        assert eng.get_emergency_vehicle_count() >= 1, (
            "scenario reported an emergency dispatch that did not happen")
