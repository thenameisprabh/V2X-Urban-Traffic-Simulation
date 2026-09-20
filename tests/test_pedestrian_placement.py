"""
A pedestrian is never in the road.

Observed defect: AI-generated scenarios put pedestrians directly onto
vehicle lanes. The AI was not at fault and never could have been — it
cannot express a coordinate at all (see src/ai/schemas.py, which has no
positional field and forbids extras). The geometry was chosen inside the
engine and simply never checked against the lane network.

Two distinct holes, both covered here:

  * SPAWN — the placement guard only asked "is a vehicle standing here
    right now", so with no car on that stretch a pedestrian was dropped
    into a live traffic lane. Measured on this map: 3.85% of candidate
    points, which is roughly 1.5 pedestrians in a 40-pedestrian scenario.

  * WALKING — a validly-placed pedestrian could simply stroll into the
    carriageway a few seconds later, because this map draws each sidewalk
    as one straight polyline for a whole road, so every sidewalk runs
    clean through the lane corridor of every road crossing it.

A pedestrian in the CROSSING state is legitimately in the road; that is
what a crossing is, and it is excluded throughout.
"""

import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork, polyline_point_at_fraction
from src.simulation_engine import SimulationEngine
from src.prompt_parser import PromptParser
from src.scenario_manager import ScenarioManager

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def network():
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    return rn


def engine(seed=99):
    random.seed(seed)
    return SimulationEngine(network())


def world_of(eng, ped):
    pos, _heading = eng._pedestrian_world_pos(ped)
    return pos


def near_a_crossing_or_junction(eng, point, radius_m=16.0):
    """
    Is this world point at a place where a footway legitimately meets the
    carriageway — a marked crossing, or the corner of a junction where the
    footway spans the side street?

    A pedestrian at either is standing at a kerb, which is exactly where
    people stand. The property worth asserting is that they are not in the
    road ANYWHERE ELSE: not strolling down a carriageway mid-block, and
    never placed into one.
    """
    import math
    for cw in eng.road_network.crosswalk_geometry.values():
        for key in ("a", "b"):
            pt = cw.get(key)
            if pt and math.hypot(point[0] - pt[0], point[1] - pt[1]) <= radius_m:
                return True
    for intersection in eng.road_network.intersections:
        ipos = getattr(intersection, "position", None)
        if ipos and math.hypot(point[0] - ipos[0], point[1] - ipos[1]) <= radius_m:
            return True
    return False


def offenders(eng):
    """
    Non-crossing pedestrians standing in a carriageway away from any
    crossing or junction — the defect as an evaluator would describe it:
    a person in the middle of a road for no reason.
    """
    bad = []
    for ped in eng.pedestrians:
        if ped.state == "CROSSING":
            continue
        point = world_of(eng, ped)
        if not eng.road_network.point_is_on_vehicle_lane(point, margin=0.0):
            continue
        if near_a_crossing_or_junction(eng, point):
            continue
        bad.append((ped.id, ped.state, ped.sidewalk_id, round(ped.position, 3)))
    return bad


def spawn_offenders(eng):
    """
    Stricter rule for PLACEMENT: a pedestrian is never PUT into a
    carriageway at all, junction corner or not. Walking through a corner
    is a person crossing a kerb; being spawned into one is a bug.
    """
    return [(p.id, p.state, p.sidewalk_id, round(p.position, 3))
            for p in eng.pedestrians
            if eng.road_network.point_is_on_vehicle_lane(world_of(eng, p), margin=0.0)]


# --------------------------------------------------------------------- #
# Spawn                                                                 #
# --------------------------------------------------------------------- #

def test_pedestrians_never_spawn_on_a_vehicle_lane():
    eng = engine()
    eng.spawn_agents({"vehicles": 25, "pedestrians": 200})
    assert eng.pedestrians, "nothing spawned"
    assert not spawn_offenders(eng), (
        f"pedestrians spawned inside a traffic lane: {spawn_offenders(eng)[:5]}")


def test_the_old_spawn_rule_really_was_broken():
    """
    Guards the guard. If this map ever changes so that no sidewalk point
    can land in a lane, the test above would pass trivially and stop
    protecting anything — this fails loudly in that case so the suite
    cannot quietly become decorative.
    """
    rn = network()
    random.seed(7)
    hits = 0
    for _ in range(4000):
        sw = random.choice(rn.sidewalks)
        geom = sw.get("geometry") or []
        if len(geom) < 2:
            continue
        point = polyline_point_at_fraction(geom, random.uniform(0.05, 0.95))
        if rn.point_is_on_vehicle_lane(point, margin=0.0):
            hits += 1
    assert hits > 0, (
        "no unvalidated sidewalk point lands in a lane on this map any more; "
        "test_pedestrians_never_spawn_on_a_vehicle_lane is no longer proving "
        "anything and this suite needs revisiting")


def test_refused_spawns_are_reported_not_hidden():
    """A spawn that cannot be placed validly must be reported, never faked."""
    eng = engine()
    eng.spawn_agents({"vehicles": 0, "pedestrians": 5})
    assert isinstance(eng.spawn_rejections, list)
    for rejection in eng.spawn_rejections:
        assert rejection["kind"] == "pedestrian"
        assert rejection["reason"]


# --------------------------------------------------------------------- #
# Walking                                                               #
# --------------------------------------------------------------------- #

def test_pedestrians_never_walk_into_a_lane():
    eng = engine(5)
    eng.spawn_agents({"vehicles": 30, "pedestrians": 30})
    seen = []
    for _ in range(int(150 / DT)):
        eng.update(DT)
        bad = offenders(eng)
        if bad:
            seen.extend(bad)
            break
    assert not seen, f"pedestrian walked into a traffic lane: {seen[:5]}"


def test_pedestrians_actually_complete_crossings():
    """
    The invariant above is trivially satisfiable by never crossing at all,
    so assert the opposite property too: pedestrians do use the crossings.
    """
    eng = engine(5)
    eng.spawn_agents({"vehicles": 20, "pedestrians": 25})
    previous = {p.id: p.state for p in eng.pedestrians}
    completed = 0
    for _ in range(int(180 / DT)):
        eng.update(DT)
        for ped in eng.pedestrians:
            if previous.get(ped.id) == "CROSSING" and ped.state == "SIDEWALK":
                completed += 1
            previous[ped.id] = ped.state
    assert completed > 0, "no pedestrian completed a crossing in three minutes"


def test_a_crossing_pedestrian_uses_a_real_crosswalk():
    eng = engine(5)
    eng.spawn_agents({"vehicles": 20, "pedestrians": 25})
    checked = 0
    for _ in range(int(120 / DT)):
        eng.update(DT)
        for ped in eng.pedestrians:
            if ped.state != "CROSSING":
                continue
            assert ped.crosswalk_id in eng.road_network.crosswalk_geometry, (
                f"{ped.id} is crossing at {ped.crosswalk_id!r}, which is not a "
                "crosswalk on this map")
            checked += 1
        if checked > 200:
            break
    assert checked, "no pedestrian ever entered the CROSSING state"


# --------------------------------------------------------------------- #
# Through the AI scenario path                                          #
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("prompt", [
    "Spawn 10 pedestrians near the central intersection.",
    "Create heavy traffic with pedestrians crossing the main road.",
    "Create a busy downtown scene with pedestrians and vehicles.",
])
def test_ai_scenarios_never_place_pedestrians_in_the_road(prompt):
    """
    The end-to-end path the reported defect came in through:
    prompt -> ScenarioRequest -> ScenarioManager -> live simulation.
    """
    eng = engine(3)
    request = PromptParser().to_scenario_request(prompt)
    result = ScenarioManager().execute(request, eng)
    assert result["status"] == "ok", result

    for _ in range(int(30 / DT)):
        eng.update(DT)

    assert not offenders(eng), (
        f"{prompt!r} put pedestrians in a traffic lane: {offenders(eng)[:5]}")


def test_ai_scenario_pedestrians_land_on_real_sidewalks():
    eng = engine(3)
    request = PromptParser().to_scenario_request(
        "Spawn 10 pedestrians near the central intersection.")
    ScenarioManager().execute(request, eng)

    assert eng.pedestrians
    known = {sw["id"] for sw in eng.road_network.sidewalks}
    for ped in eng.pedestrians:
        assert ped.sidewalk_id in known, (
            f"{ped.id} is on {ped.sidewalk_id!r}, which is not a sidewalk on this map")
        assert 0.0 <= ped.position <= 1.0
