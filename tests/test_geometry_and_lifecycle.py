"""
Three properties that were each silently violated, and each produced a
visible defect:

* a vehicle waiting to turn round at a dead end kept its body inside its
  own street (it did not, and long vehicles reached across the cross road);
* the population stays at what the scenario asked for (it did not, and the
  city quietly emptied);
* the fast closed-form point-to-footprint distance agrees exactly with the
  geometry it replaced (it must, since it is the collision test).
"""

import math
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def _engine(seed, vehicles, pedestrians, vehicle_types=None):
    random.seed(seed)
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    engine = SimulationEngine(rn)
    cfg = {"vehicles": vehicles, "pedestrians": pedestrians}
    if vehicle_types:
        cfg["vehicle_types"] = vehicle_types
    engine.spawn_agents(cfg)
    return engine


# --------------------------------------------------------------------------
# Dead-end overhang
# --------------------------------------------------------------------------

def test_vehicle_waiting_to_turn_round_keeps_its_body_inside_its_street():
    """
    A vehicle's world pose is its lane fraction clamped to [0, 1], so parking
    it at (or past) 1.0 puts its CENTRE on the last point of the lane and
    leaves half its length hanging beyond the end. For a car that is 2.25 m;
    for a 12 m bus it is 6 m, which on this map's short spur streets reaches
    straight across the cross street's own lanes.

    That was the cause of every remaining collision at 70 vehicles: three
    vehicle/vehicle and one vehicle/pedestrian contact, each a stopped bus or
    truck overhanging Aleksanterinkatu from the end of Satamakatu or
    Puistokatu while traffic ran past it.
    """
    engine = _engine(
        1234, 70, 40, {"car": 58, "truck": 6, "bus": 6})

    worst = (0.0, None)
    for _ in range(int(90 / DT)):
        engine.update(DT)
        for v in engine.vehicles:
            if not v.awaiting_uturn:
                continue
            lane = engine.road_network.get_lane(v.lane_id)
            road = engine.road_network.get_road(lane.road_id) if lane else None
            if road is None:
                continue
            road_len = engine.road_network.get_road_length(road)
            half_len = engine._vehicle_dimensions(v)[0] / 2.0
            # Metres of body sticking out past the end of the street.
            overhang = (min(v.position, 1.0) * road_len + half_len) - road_len
            if overhang > worst[0]:
                worst = (overhang, f"{v.id} ({v.type})")

    assert worst[0] <= 0.5, (
        f"{worst[1]} was parked with {worst[0]:.2f} m of its body past the end "
        f"of its street while waiting to turn round")


def test_waiting_to_turn_round_still_gets_retried():
    """
    The overhang existed because "waiting to turn round" was encoded as
    `position > 1.0`, and the movement pass only re-offered the turn while
    that held -- so the vehicle could not be parked anywhere safe without
    wedging it there for good (measured as a 110 s stall when it was clamped
    to exactly 1.0). The state is now explicit, so both properties hold at
    once: park safely AND keep retrying.
    """
    engine = _engine(1234, 40, 10)
    seen_waiting = set()
    resolved = set()

    for _ in range(int(120 / DT)):
        engine.update(DT)
        for v in engine.vehicles:
            if v.awaiting_uturn:
                seen_waiting.add(v.id)
            elif v.id in seen_waiting:
                resolved.add(v.id)

    if not seen_waiting:
        pytest.skip("no vehicle reached a dead end in this window")
    assert resolved, (
        f"{len(seen_waiting)} vehicles began waiting to turn round and none ever "
        f"completed the turn -- the retry is not firing")


# --------------------------------------------------------------------------
# Population maintenance
# --------------------------------------------------------------------------

def test_population_does_not_decay():
    """
    Spawning legitimately refuses when no point on the map is momentarily
    clear of every other agent (it records the refusal rather than stacking
    two agents on one another). Nothing retried those refusals, so the
    population only ever ratcheted DOWN: measured on the live server as
    22 vehicles / 20 pedestrians requested at boot decaying to 19 / 12.

    The target belongs to the scenario, so honouring it later is finishing
    the request, not inventing traffic -- and each retry runs the same
    clearance checks, so a genuinely full map stays short rather than
    over-filling.
    """
    engine = _engine(3, 30, 20)
    assert len(engine.vehicles) <= 30
    assert len(engine.pedestrians) <= 20

    for _ in range(int(180 / DT)):
        engine.update(DT)

    assert len(engine.vehicles) == 30, (
        f"vehicle population decayed to {len(engine.vehicles)} of 30 requested")
    assert len(engine.pedestrians) == 20, (
        f"pedestrian population decayed to {len(engine.pedestrians)} of 20 requested")


def test_population_maintenance_never_overfills():
    """Top-up adds only up to the target, never past it."""
    engine = _engine(4, 12, 8)
    for _ in range(int(60 / DT)):
        engine.update(DT)
        assert len(engine.vehicles) <= 12
        assert len(engine.pedestrians) <= 8


def test_set_population_target_is_respected_downwards_too():
    """An explicit smaller target must not be topped back up."""
    engine = _engine(4, 20, 10)
    for _ in range(int(10 / DT)):
        engine.update(DT)
    engine.set_population(vehicles=8, pedestrians=4)
    for _ in range(int(60 / DT)):
        engine.update(DT)
    assert len(engine.vehicles) == 8
    assert len(engine.pedestrians) <= 10   # mid-crossing pedestrians finish first
    assert engine._target_pedestrians == 4


# --------------------------------------------------------------------------
# Closed-form footprint distance
# --------------------------------------------------------------------------

def _corner_form_gap(point, center, heading, length, width):
    """The corner/segment implementation the closed form replaced."""
    if SimulationEngine._point_in_rect(point, center, heading, length, width):
        return 0.0
    corners = SimulationEngine._rect_corners(center, heading, length, width)
    return min(SimulationEngine._point_seg_dist(point, corners[i], corners[(i + 1) % 4])
               for i in range(4))


def test_point_rect_gap_closed_form_matches_the_geometry_it_replaced():
    """
    _point_rect_gap is the hottest geometric primitive in the engine (~1.9 M
    calls per 1200 ticks at 70 vehicles) and it is what the collision test
    and every pedestrian-yield check are built on, so the faster form has to
    be exactly the same function -- including the degenerate zero-size box
    used for pedestrians, where it must reduce to point-to-point distance.
    """
    random.seed(0)
    worst = 0.0
    for _ in range(20000):
        center = (random.uniform(-50, 50), random.uniform(-50, 50))
        heading = random.uniform(-math.pi, math.pi)
        length = random.choice([0.0, 1.9, 4.5, 8.0, 12.0])
        width = random.choice([0.0, 1.9, 2.6, 3.0])
        point = (center[0] + random.uniform(-15, 15),
                 center[1] + random.uniform(-15, 15))
        a = _corner_form_gap(point, center, heading, length, width)
        b = SimulationEngine._point_rect_gap(point, center, heading, length, width)
        worst = max(worst, abs(a - b))
    assert worst < 1e-9, f"closed form diverges from the corner form by {worst:.3e} m"


# --------------------------------------------------------------------------
# Pavement geometry served to the renderer
# --------------------------------------------------------------------------

def test_paved_segments_exclude_the_carriageway():
    """
    The renderer draws pavement from these segments. If they included the
    stretches where a sidewalk polyline crosses a road, the map would paint a
    pale band straight over every junction -- and, worse, would be showing
    footway where the simulation refuses to put a pedestrian.
    """
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))

    checked = 0
    for sw in rn.sidewalks:
        segments = rn.sidewalk_paved_segments(sw["id"])
        assert segments, f"{sw['id']} has no walkable pavement at all"
        geom = sw["geometry"]
        from src.road_network import polyline_point_at_fraction
        for t0, t1 in segments:
            assert 0.0 <= t0 < t1 <= 1.0
            # Sample inside the segment, away from its own clipped ends.
            for f in (0.25, 0.5, 0.75):
                t = t0 + (t1 - t0) * f
                point = polyline_point_at_fraction(geom, t)
                assert not rn.point_is_on_vehicle_lane(point, margin=0.0), (
                    f"{sw['id']} segment [{t0:.3f},{t1:.3f}] is drawn as pavement "
                    f"but point {point} is inside a vehicle lane")
                checked += 1
    assert checked > 100, "not enough pavement sampled to be meaningful"


def test_paved_segments_actually_clip_something():
    """
    A mask that never removes anything would silently reintroduce the
    original defect, so assert that carriageway is genuinely being taken out.

    Measured by LENGTH removed rather than by segment count: a crossing road
    that meets a sidewalk part-way along splits it in two, but one that meets
    it near an end just trims a tail and leaves a single segment, so counting
    segments understates the work by more than half on this map.

    The check is "every sidewalk that HAS carriageway on it gets that
    carriageway removed", not "at least 80% of all sidewalks have something
    removed". The 80% form was a proxy for the same thing, and it was a
    sound proxy while 22 of the 32 sidewalk polylines ran into a
    carriageway at one of their own ends. Those ends have since been
    trimmed back to the kerb in the map itself
    (tools/fix_sidewalk_termini.py), so 18 sidewalks now touch no
    carriageway at all and there is nothing on them left to clip: the
    proxy has become unreachable, and the only way to satisfy it again
    would be to put the broken geometry back.

    What replaces it is the property the proxy was standing in for, and it
    is the stricter of the two -- a mask that missed a single stretch of
    carriageway would fail this, where the old count could absorb it.
    """
    from src.road_network import polyline_length
    from src.simulation_engine import SimulationEngine

    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    engine = SimulationEngine(rn)

    total = removed_total = 0.0
    has_carriageway = 0
    unclipped = []
    for sw in rn.sidewalks:
        length = polyline_length(sw["geometry"])
        paved = sum(b - a for a, b in rn.sidewalk_paved_segments(sw["id"])) * length
        removed = length - paved
        total += length
        removed_total += removed

        mask = engine._sidewalk_road_mask(sw["id"], allow_crossings=False)
        carriageway_m = sum(hi - lo for lo, hi in mask) * length
        if carriageway_m > 1.0:
            has_carriageway += 1
            if removed < 1.0:
                unclipped.append((sw["id"], round(carriageway_m, 1),
                                  round(removed, 2)))

    assert has_carriageway > 0, (
        "no sidewalk on this map crosses a carriageway at all -- this test "
        "can no longer tell a working mask from a broken one")
    assert unclipped == [], (
        f"{len(unclipped)} sidewalks carry carriageway the paved-segment mask "
        f"left in place: {unclipped}")
    assert removed_total > 300.0, (
        f"only {removed_total:.0f} m of {total:.0f} m removed as carriageway")
