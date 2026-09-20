"""
Pedestrian routing: the crossing must be a real route, not a wander.

    SIDEWALK -> (approach) -> WAITING -> CROSSING -> opposite SIDEWALK

These tests assert the geometry of that route against the map — that a
crossing genuinely spans the road it names, that its two ends are on
opposite kerbs, and that a pedestrian completing it ends up on the far
side — plus the population-level behaviour that makes it observable.
"""

import math
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork, closest_point_on_polyline
from src.simulation_engine import SimulationEngine

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


@pytest.fixture(scope="module")
def network():
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    return rn


def make_engine():
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    return SimulationEngine(rn)


@pytest.fixture
def seeded_rng():
    """Pin the module-level RNG the engine draws from for this test only.

    The engine uses the global `random` module, and other test modules
    reseed it, so without this a test's spawn layout depended on which
    tests happened to run before it. The previous state is restored so
    this test does not leak a seed into the rest of the session either.
    """
    saved = random.getstate()
    random.seed(1234)
    yield
    random.setstate(saved)


# ------------------------------------------------------------------ #
# Crossing geometry                                                  #
# ------------------------------------------------------------------ #

def test_every_crossing_resolves_to_a_walkable_kerb_pair(network):
    assert len(network.crosswalk_geometry) == len(network.crosswalks)
    for cw_id, geom in network.crosswalk_geometry.items():
        assert geom["sidewalk_a"] != geom["sidewalk_b"], (
            f"{cw_id} starts and ends on the same pavement")


def test_every_crossing_actually_spans_the_road_it_names(network):
    """A crossing's two ends must sit on OPPOSITE sides of the street it
    crosses. Picking the two nearest sidewalks can put both on the same
    side where two streets meet at a shallow angle, producing a crossing
    that never reaches the far kerb."""
    for cw in network.crosswalks:
        geom = network.crosswalk_geometry[cw["id"]]
        road = network.get_road(cw["road_id"])
        assert road is not None, f"{cw['id']} names a road that does not exist"

        a, b = geom["a"], geom["b"]
        span = math.dist(a, b)
        assert 8.0 <= span <= 26.0, f"{cw['id']} spans {span:.1f} m"

        midpoint = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
        _t, distance, _pt = closest_point_on_polyline(road.geometry, midpoint)
        assert distance < 2.0, (
            f"{cw['id']} midpoint is {distance:.1f} m off {road.id}'s centreline "
            "— it does not cross that road")


def test_every_sidewalk_has_at_least_one_crossing(network):
    """A pedestrian placed on a pavement with no crossing can only ever
    walk its length — which is the 'pedestrians wander along the road'
    behaviour, not a routing system."""
    orphans = [sw["id"] for sw in network.sidewalks
               if sw["id"] not in network.sidewalk_crosswalks]
    assert orphans == [], f"sidewalks with no crossing: {orphans}"


def test_every_lane_meets_a_crossing(network):
    """Every driveable lane must encounter at least one crossing, or
    vehicles on it can never have to yield to a pedestrian."""
    missing = [lane.id for lane in network.lanes
               if not network.lane_crosswalks.get(lane.id)]
    assert missing == [], f"lanes with no crossing: {missing}"


def test_junction_crossings_sit_on_an_approach_not_in_the_junction_box(network):
    """A crossing drawn at the junction's own coordinate puts pedestrians
    in the middle of the box with cars turning around them."""
    for cw in network.crosswalks:
        if cw.get("kind") != "junction":
            continue
        intersection = next(
            (ix for ix in network.intersections
             if ix.traffic_signal_id == cw["signal_id"]), None)
        if intersection is None:
            continue
        offset = math.dist(cw["pos"], intersection.position)
        assert offset >= 5.0, (
            f"{cw['id']} sits {offset:.1f} m from the centre of "
            f"{intersection.id} — inside the junction box")


def test_stop_lines_are_pulled_back_behind_approach_crossings(network):
    """Where an approach carries a crossing, vehicles must stop BEHIND the
    zebra, not on it."""
    checked = 0
    for lane_id, stops in network.lane_stops.items():
        road = network.get_road(network.get_lane(lane_id).road_id)
        road_length = network.get_road_length(road)
        crossings = network.lane_crosswalks.get(lane_id, [])
        for _ix_id, stop_t in stops:
            for _cw_id, cw_t in crossings:
                gap_m = (cw_t - stop_t) * road_length
                # A crossing just ahead of this stop line must be ahead of
                # it, never behind it (which would mean stopping past it).
                if -25.0 < gap_m < 25.0:
                    assert gap_m > 0, (
                        f"{lane_id}: stop line sits {abs(gap_m):.1f} m PAST "
                        "its approach crossing")
                    checked += 1
    assert checked > 0, "no approach crossings found to check"


# ------------------------------------------------------------------ #
# The route, walked                                                  #
# ------------------------------------------------------------------ #

def test_a_pedestrian_completes_sidewalk_to_opposite_sidewalk(monkeypatch, seeded_rng):
    """The route itself, with the decision made deterministic.

    PEDESTRIAN_CROSS_PROBABILITY is pinned to 1.0 here so this test covers
    the GEOMETRY of the route (does a pedestrian that decides to cross end
    up on the far pavement) rather than the odds of deciding to. Whether
    pedestrians choose to cross often enough to be observable is a separate
    property, covered by the population test below.
    """
    import src.simulation_engine as sim
    monkeypatch.setattr(sim, "PEDESTRIAN_CROSS_PROBABILITY", 1.0)

    engine = make_engine()
    rn = engine.road_network

    from src.simulation_engine import Pedestrian

    cw_id, geom = next(iter(rn.crosswalk_geometry.items()))
    ped = Pedestrian(id="ped_route", sidewalk_id=geom["sidewalk_a"],
                     position=max(0.0, geom["t_a"] - 0.01), walk_dir=1)
    engine.pedestrians = [ped]

    start_sidewalk = ped.sidewalk_id
    start_pos, _h = engine._pedestrian_world_pos(ped)

    seen = set()
    for _ in range(60 * 120):
        engine.update(DT)
        seen.add(ped.state)
        if ped.state == "SIDEWALK" and ped.sidewalk_id != start_sidewalk:
            break

    assert "CROSSING" in seen, f"pedestrian never crossed (states seen: {seen})"
    assert ped.sidewalk_id != start_sidewalk, (
        "pedestrian never reached the opposite pavement")

    end_pos, _h = engine._pedestrian_world_pos(ped)
    assert math.dist(start_pos, end_pos) > 5.0


def test_pedestrian_waits_on_the_kerb_not_in_a_side_street_mouth(monkeypatch):
    """Walking west along sidewalk_main_ew_b toward crosswalk_far_east_ew,
    the last 5 m before that crossing's kerb (x=750) run through the mouth
    of Puutarhakatu. A pedestrian that decided to cross used to switch to
    WAITING on the spot -- at x~755, inside lane_puutarha_2 -- and wait
    there. It must walk on and wait on the kerb itself."""
    import src.simulation_engine as sim
    from src.road_network import polyline_length
    from src.simulation_engine import Pedestrian
    monkeypatch.setattr(sim, "PEDESTRIAN_CROSS_PROBABILITY", 1.0)

    engine = make_engine()
    rn = engine.road_network
    geom = rn.crosswalk_geometry["crosswalk_far_east_ew"]
    key = "a" if geom["sidewalk_a"] == "sidewalk_main_ew_b" else "b"
    kerb_t = geom["t_" + key]
    length = polyline_length(rn.get_sidewalk("sidewalk_main_ew_b")["geometry"])
    ped = Pedestrian(id="ped_kerb", sidewalk_id="sidewalk_main_ew_b",
                     position=kerb_t + 6.0 / length, walk_dir=-1)
    engine.pedestrians = [ped]
    engine.vehicles = []

    for _ in range(60 * 20):
        engine.update(DT)
        if ped.state == "WAITING":
            break

    assert ped.state == "WAITING", f"never waited (state {ped.state})"
    pos, _h = engine._pedestrian_world_pos(ped)
    assert abs(ped.position - kerb_t) * length < 0.01, (
        f"waiting {abs(ped.position - kerb_t) * length:.2f} m short of the kerb")
    assert not rn.point_is_on_vehicle_lane(pos, margin=0.0), (
        f"waiting inside a vehicle lane at {pos}")


def test_no_pedestrian_ever_waits_inside_a_vehicle_lane(seeded_rng):
    engine = make_engine()
    rn = engine.road_network
    engine.spawn_agents({"vehicles": 40, "pedestrians": 25})
    waits = 0
    for tick in range(60 * 90):
        engine.update(DT)
        if tick % 6:
            continue
        for p in engine.pedestrians:
            if p.state != "WAITING":
                continue
            waits += 1
            pos, _h = engine._pedestrian_world_pos(p)
            assert not rn.point_is_on_vehicle_lane(pos, margin=0.0), (
                f"{p.id} WAITING inside a vehicle lane at {pos} for {p.crosswalk_id}")
            geom = rn.crosswalk_geometry[p.crosswalk_id]
            kerb = geom["a"] if geom["sidewalk_a"] == p.sidewalk_id else geom["b"]
            assert math.dist(pos, kerb) < 0.6, (
                f"{p.id} waiting {math.dist(pos, kerb):.2f} m from {p.crosswalk_id}'s kerb")
    assert waits > 0, "no pedestrian waited in 90 s"


def test_a_population_produces_continuous_crossing_activity(seeded_rng):
    """The whole point of the pedestrian system is that crossings are used.
    At 0.55 crossing probability with crossings only at junction centres,
    a measured 12-pedestrian population showed 0 crossing and 0 waiting for
    the entire run — the behaviour existed but was never observable."""
    engine = make_engine()
    engine.spawn_agents({"vehicles": 20, "pedestrians": 20})

    completed = 0
    ticks_with_activity = 0
    previous = {p.id: p.state for p in engine.pedestrians}

    for _ in range(60 * 120):
        engine.update(DT)
        states = {p.id: p.state for p in engine.pedestrians}
        for pid, state in states.items():
            if previous.get(pid) == "CROSSING" and state == "SIDEWALK":
                completed += 1
        if any(s in ("WAITING", "CROSSING") for s in states.values()):
            ticks_with_activity += 1
        previous = states

    assert completed >= 8, f"only {completed} crossings completed in 120 s"
    assert ticks_with_activity > 60 * 60, (
        "pedestrians were waiting or crossing for less than half the run")


def test_vehicles_yield_to_crossing_pedestrians_and_nothing_is_hit(seeded_rng):
    engine = make_engine()
    engine.spawn_agents({"vehicles": 22, "pedestrians": 20})

    yielded = False
    for _ in range(60 * 120):
        engine.update(DT)
        if engine.get_metrics()["pedestrians"]["vehicles_yielding"] > 0:
            yielded = True

    assert yielded, "no vehicle ever yielded to a pedestrian"
    safety = engine.get_metrics()["safety"]
    assert safety["collisions"] == 0, (
        f"{safety['collisions']} real footprint collisions occurred")


def test_pedestrians_are_placed_near_the_town_centre(seeded_rng):
    """Spawning is biased toward the map's primary junction, which is also
    where the default camera looks — otherwise the crossing behaviour is
    real but happens off-screen."""
    engine = make_engine()
    engine.spawn_agents({"vehicles": 0, "pedestrians": 40})

    centre = engine.road_network.primary_intersection().position
    near = sum(
        1 for p in engine.pedestrians
        if math.dist(engine._pedestrian_world_pos(p)[0], centre) < 300
    )
    assert near >= 10, (
        f"only {near} of 40 pedestrians spawned within 300 m of the town centre")
