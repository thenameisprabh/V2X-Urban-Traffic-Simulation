"""
K1: pedestrians in the carriageway, and emergency pedestrian priority.

Before 2026-09-25 the engine's pedestrian rules answered three questions:
is someone at the crossing on my road (crosswalk rule), is someone straight
ahead of my CURRENT heading (in-lane rule), and is someone touching-close
while I turn (turning rule). The independent detector kept finding a fourth
case none of them asks about -- a pedestrian standing in the road on the
path a TURNING vehicle is about to drive. Every one of the 28 under-yields
captured by tools/diag_k1_underyields.py (70 v / 40 p, 620 s, seeds 1234
and 7) was that case.

These tests pin the new predicted-path rule (`_pedestrian_hazard_factor`)
and the emergency policy built on it (`_emergency_pedestrian_factor`):

  A  pedestrian already standing in the carriageway
  B  pedestrian entering the carriageway (B1 engine-native at a junction
     mouth, B2 a scripted mid-block jaywalker)
  C  turning vehicle meeting a pedestrian on its outgoing lane
  D  pedestrian beside the path -> no stop
  E  the stop is short of the pedestrian
  F  the vehicle resumes once the pedestrian clears
  G  emergency vehicle and a carriageway pedestrian
  H  live traffic: no vehicle/pedestrian collision, no under-yield

and the emergency list 1-8 from the same brief. Every scenario is built
from the real Keskustori map; pedestrians are scripted (pinned or moved by
the test each tick) so the test controls exactly what the vehicle faces.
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

from src.road_network import RoadNetwork, closest_point_on_polyline  # noqa: E402
from src.simulation_engine import (EMERGENCY_BLOCKED,                  # noqa: E402
                                   EMERGENCY_BLOCKED_SPEED_MPS,
                                   EMERGENCY_CAUTION, EMERGENCY_PRIORITY,
                                   INTERSECTION_ZONE_RADIUS_M,
                                   PED_HAZARD_CARRIAGEWAY,
                                   PEDESTRIAN_RADIUS_M, TURN_ARC_DISTANCE_M,
                                   Pedestrian, SimulationEngine, Vehicle)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0
_NETWORK = None


def make_engine():
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        return SimulationEngine(network)


# ── scenario building ───────────────────────────────────────────────────

def lane_geometry(engine, lane_id):
    rn = engine.road_network
    lane = rn.get_lane(lane_id)
    road = rn.get_road(lane.road_id)
    return lane, road, rn.get_road_length(road)


def lane_point(engine, lane_id, t):
    lane, road, _ = lane_geometry(engine, lane_id)
    return engine._lane_world_pos(lane, road, t)


def lane_heading(engine, lane_id, t):
    a = lane_point(engine, lane_id, max(0.0, t - 0.003))
    b = lane_point(engine, lane_id, min(1.0, t + 0.003))
    return math.atan2(b[1] - a[1], b[0] - a[0])


def straight_clear_stretch(engine, length_m=110.0):
    """
    (lane_id, t_start, road_length) for a straight stretch of lane with no
    stop line and no crossing on it, so neither a signal nor the crosswalk
    rule can be what stops a vehicle there.
    """
    rn = engine.road_network
    for road in rn.roads:
        for lane in getattr(road, "lanes", []):
            length = rn.get_road_length(road)
            if length < length_m + 20:
                continue
            marks = sorted([t for _c, t in rn.lane_crosswalks.get(lane.id, [])]
                           + [t for _i, t in rn.lane_stops.get(lane.id, [])])
            span = length_m / length
            t = 0.02
            while t + span < 0.98:
                if not any(t - 10.0 / length <= m <= t + span + 10.0 / length
                           for m in marks):
                    h0 = lane_heading(engine, lane.id, t + 0.01)
                    h1 = lane_heading(engine, lane.id, t + span - 0.01)
                    bend = abs(math.atan2(math.sin(h1 - h0), math.cos(h1 - h0)))
                    if bend < math.radians(2.0):
                        return lane.id, t, length
                t += 5.0 / length
    raise AssertionError("no straight clear stretch on this map")


class Scene:
    """One subject vehicle, scripted pedestrians, nothing else."""

    def __init__(self, vehicle_type="car", speed_mps=10.0):
        self.engine = make_engine()
        self.engine.vehicles = []
        self.engine.pedestrians = []
        self.lane_id, self.t0, self.length = straight_clear_stretch(self.engine)
        self.vehicle = Vehicle("subject", self.lane_id, position=self.t0,
                               speed=speed_mps / self.length,
                               vehicle_type=vehicle_type)
        self.engine.vehicles.append(self.vehicle)
        self._scripts = []
        self.trace = []

    # pedestrians -----------------------------------------------------
    def pedestrian_at(self, point, ped_id="ped_k1", state="SIDEWALK",
                      heading=0.0, stand=True):
        """
        A pedestrian at world `point`, on a two-point test footway through
        that point along `heading`. SIDEWALK state is what every captured
        K1 case was: a pedestrian on a footway polyline that runs through
        the carriageway.
        """
        rn = self.engine.road_network
        sw_id = f"test_sidewalk_{ped_id}"
        a = [point[0] - math.cos(heading) * 20.0, point[1] - math.sin(heading) * 20.0]
        b = [point[0] + math.cos(heading) * 20.0, point[1] + math.sin(heading) * 20.0]
        sw = {"id": sw_id, "geometry": [a, b]}
        rn.sidewalks.append(sw)
        rn._sidewalk_index[sw_id] = sw
        ped = Pedestrian(ped_id, sidewalk_id=sw_id, position=0.5, walk_dir=1)
        ped.state = state
        ped.lifetime = 1e9
        self.engine.pedestrians.append(ped)
        if stand:
            self._scripts.append(("pin", ped, 0.5))
        return ped

    def walk(self, ped, speed_mps):
        """Move `ped` along its footway at `speed_mps` every tick."""
        self._scripts = [s for s in self._scripts if s[1] is not ped]
        self._scripts.append(("walk", ped, speed_mps))

    def remove(self, ped):
        self._scripts = [s for s in self._scripts if s[1] is not ped]
        if ped in self.engine.pedestrians:
            self.engine.pedestrians.remove(ped)

    # running -----------------------------------------------------------
    def run(self, seconds):
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(int(round(seconds / DT))):
                for kind, ped, value in self._scripts:
                    ped.state = "SIDEWALK"
                    if kind == "pin":
                        ped.position = value
                    else:
                        ped.position = min(1.0, ped.position + value * DT / 40.0)
                self.engine.update(DT)
                self.trace.append(self.snapshot())

    def snapshot(self):
        e = self.engine
        v = self.vehicle
        row = {"t": round(e.time, 3), "speed": e._vehicle_speed_mps(v),
               "pf": e._last_pedestrian_factors.get(v.id, 1.0),
               "hazard": e._ped_hazards.get(v.id),
               "state": getattr(v, "emergency_state", None),
               "cause": getattr(v, "emergency_cause", None),
               "gaps": {}, "ped_pos": {}}
        pos, heading = e._resolve_vehicle_pose(v)
        length, width = e._vehicle_dimensions(v)
        for ped in e.pedestrians:
            p, _ = e._pedestrian_world_pos(ped)
            row["ped_pos"][ped.id] = p
            row["gaps"][ped.id] = (e._point_rect_gap(p, pos, heading, length, width)
                                   - PEDESTRIAN_RADIUS_M)
        return row

    def ahead(self, metres, lateral=0.0):
        """World point `metres` ahead of the vehicle's start, offset sideways."""
        t = self.t0 + metres / self.length
        p = lane_point(self.engine, self.lane_id, t)
        h = lane_heading(self.engine, self.lane_id, t)
        return [p[0] - math.sin(h) * lateral, p[1] + math.cos(h) * lateral], h

    def min_gap(self, ped_id):
        values = [r["gaps"][ped_id] for r in self.trace if ped_id in r["gaps"]]
        return min(values) if values else None


def collisions(engine):
    return engine.get_metrics()["safety"]["vehicle_pedestrian_collisions"]


# ── A / E: already standing in the carriageway ──────────────────────────

def test_A_E_vehicle_stops_short_of_a_pedestrian_standing_in_the_carriageway():
    scene = Scene(speed_mps=12.0)
    point, heading = scene.ahead(45.0)
    ped = scene.pedestrian_at(point, heading=heading + math.pi / 2)
    scene.run(12.0)

    assert scene.trace[-1]["speed"] < 0.05, "vehicle did not come to rest"
    assert scene.min_gap(ped.id) >= 1.0, (
        f"stopped only {scene.min_gap(ped.id):.2f} m from the pedestrian")
    kinds = {r["hazard"]["kind"] for r in scene.trace if r["hazard"]}
    assert PED_HAZARD_CARRIAGEWAY in kinds
    assert collisions(scene.engine) == 0


# ── B: entering the carriageway ─────────────────────────────────────────
#
# Two cases, because this engine's pedestrians enter the carriageway only
# where their footway rule lets them (a crossing, or a junction mouth the
# footway spans -- see SimulationEngine._sidewalk_step_blocked), and the
# hazard rule predicts pedestrians with that same rule
# (_pedestrian_trajectory).

def test_B1_vehicle_anticipates_a_pedestrian_walking_into_a_junction_mouth():
    """
    Engine-native: a real pedestrian on sidewalk_main_ns_a walking into the
    10 m stretch where that footway spans lane_etelakaari_1 at a junction
    mouth (a stretch the footway rule permits), and a car approaching on
    that lane with 153 m of clear road behind the stretch, timed so the two
    genuinely meet. Nothing is
    scripted: the pedestrian walks under the engine's own rules. The car
    must start braking while the pedestrian is still outside its lane.
    """
    from src.road_network import polyline_length, polyline_point_at_fraction
    random.seed(11)
    e = make_engine()
    e.vehicles, e.pedestrians = [], []
    rn = e.road_network
    sw_id, lo, hi = "sidewalk_main_ns_a", 0.8377, 0.8472
    lane_id = "lane_etelakaari_1"
    geom = rn.get_sidewalk(sw_id)["geometry"]
    sw_len = polyline_length(geom)
    assert not e._sidewalk_step_blocked(sw_id, (lo + hi) / 2),         "site is no longer a junction-mouth stretch the footway rule permits"
    ped = Pedestrian("ped_mouth", sidewalk_id=sw_id, position=lo - 4.0 / sw_len,
                     walk_dir=1)
    ped.lifetime = 1e9
    ped._last_checked_crosswalk = "none"          # heading straight on
    e.pedestrians.append(ped)
    lane, road, length = lane_geometry(e, lane_id)
    mid = polyline_point_at_fraction(geom, (lo + hi) / 2)
    lane_t, _d, _p = closest_point_on_polyline(lane.centerline, mid)
    # 65 m out at 10 m/s: the car reaches the stretch ~6.5 s in, when the
    # pedestrian (walking ~1.35 m/s from 4 m short of the kerb) is at the
    # lane edge. At 34 m it passed 4.8 m clear of them -- no conflict, and
    # correctly no reaction.
    car = Vehicle("subject", lane_id, position=lane_t - 65.0 / length,
                  speed=10.0 / length)
    e.vehicles.append(car)
    half_lane = (lane.width or 3.5) / 2.0

    first, min_gap = None, None
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(int(10.0 / DT)):
            e.update(DT)
            p, _h = e._pedestrian_world_pos(ped)
            pos, heading = e._resolve_vehicle_pose(car)
            length_v, width_v = e._vehicle_dimensions(car)
            gap = e._point_rect_gap(p, pos, heading, length_v, width_v) - PEDESTRIAN_RADIUS_M
            min_gap = gap if min_gap is None else min(min_gap, gap)
            hz = e._ped_hazards.get(car.id)
            if first is None and hz and hz["pedestrian_id"] == ped.id                     and e._last_pedestrian_factors.get(car.id, 1.0) < 1.0:
                _t, offset, _pt = closest_point_on_polyline(lane.centerline, p)
                first = (round(e.time, 3), offset, hz)
    assert first is not None, "the car never reacted to the pedestrian"
    assert first[1] > half_lane + PEDESTRIAN_RADIUS_M, (
        f"first reaction at t={first[0]} only once the pedestrian was "
        f"{first[1]:.2f} m from the centreline, i.e. already in the lane")
    assert min_gap > 0.5
    assert e.get_metrics()["safety"]["vehicle_pedestrian_collisions"] == 0


def test_B2_a_scripted_jaywalker_is_met_safely():
    """
    Scripted: a pedestrian made to walk straight into a MID-BLOCK
    carriageway from 5 m to the side -- something this engine's pedestrians
    never do (the footway rule turns them round at that kerb), so the
    hazard rule does not predict it. Measured: the car's first reaction
    comes once the pedestrian is in the lane (1.97 m from the centreline).
    What must still hold is the outcome: no contact, a margin kept.
    """
    scene = Scene(speed_mps=10.0)
    kerb_point, heading = scene.ahead(34.0, lateral=5.0)
    across = heading - math.pi / 2          # towards the lane centreline
    ped = scene.pedestrian_at(
        [kerb_point[0] + math.cos(across) * 20.0, kerb_point[1] + math.sin(across) * 20.0],
        heading=across, stand=False)
    ped.position = 0.0                       # the footway's start = kerb_point
    scene.walk(ped, 1.4)
    scene.run(10.0)
    assert any(r["pf"] < 1.0 for r in scene.trace), "the car never reacted"
    assert scene.min_gap(ped.id) > 0.5, f"{scene.min_gap(ped.id):.2f} m"
    assert collisions(scene.engine) == 0


# ── C: turning vehicle ─────────────────────────────────────────────────

def turning_scene(vehicle_type="car", speed_mps=7.0, ped_beyond_arc_m=4.0):
    """
    A vehicle that has just committed a right-angle turn at
    intersection_main, carrying a turn arc built exactly the way
    _try_intersection_transition builds one, and a pedestrian standing on
    the outgoing lane just beyond the arc's end -- the geometry of every
    captured K1 under-yield.
    """
    scene = Scene.__new__(Scene)
    scene.engine = make_engine()
    scene.engine.vehicles = []
    scene.engine.pedestrians = []
    scene._scripts = []
    scene.trace = []
    e = scene.engine
    rn = e.road_network
    ix = rn.get_intersection("intersection_main")
    in_lane_id = "lane_main_ns_1"
    in_lane, in_road, in_len = lane_geometry(e, in_lane_id)
    stop_t = next(t for i, t in rn.lane_stops[in_lane_id] if i == ix.id)
    in_dir = e._lane_direction_vector(in_lane)
    best = None
    for out_id in ("lane_main_ew_1", "lane_main_ew_2"):
        out_lane, out_road, out_len = lane_geometry(e, out_id)
        base_t, _d, _p = closest_point_on_polyline(out_lane.centerline, ix.position)
        out_dir = e._lane_direction_vector(out_lane)
        cross = in_dir[0] * out_dir[1] - in_dir[1] * out_dir[0]
        if best is None or abs(cross) > best[0]:
            best = (abs(cross), out_id, out_lane, out_road, out_len, base_t, out_dir)
    _c, out_id, out_lane, out_road, out_len, base_t, out_dir = best
    start_world = e._lane_world_pos(in_lane, in_road, stop_t)
    end_t = min(base_t + TURN_ARC_DISTANCE_M / out_len, 0.99)
    end_world = e._lane_world_pos(out_lane, out_road, end_t)
    handle = TURN_ARC_DISTANCE_M * 0.5
    vehicle = Vehicle("subject", out_id, position=base_t,
                      speed=speed_mps / out_len, vehicle_type=vehicle_type)
    vehicle.turn_arc = {
        "s": start_world,
        "c1": [start_world[0] + in_dir[0] * handle, start_world[1] + in_dir[1] * handle],
        "c2": [end_world[0] - out_dir[0] * handle, end_world[1] - out_dir[1] * handle],
        "e": end_world, "start_t": base_t, "end_t": end_t,
        "intersection_id": ix.id,
    }
    vehicle.turn_arc_gating = True
    vehicle.smoothed_speed_mps = speed_mps
    e.vehicles.append(vehicle)
    scene.vehicle = vehicle
    scene.lane_id, scene.length, scene.t0 = out_id, out_len, base_t
    ped_t = end_t + ped_beyond_arc_m / out_len
    point = e._lane_world_pos(out_lane, out_road, ped_t)
    h = lane_heading(e, out_id, ped_t)
    ped = scene.pedestrian_at(point, heading=h + math.pi / 2)
    return scene, ped


def test_C_turning_vehicle_stops_for_a_pedestrian_on_its_outgoing_lane():
    scene, ped = turning_scene()
    e, v = scene.engine, scene.vehicle
    pos, heading = e._resolve_vehicle_pose(v)

    # The gap this rule closes, stated as a measurement: at the start of
    # the turn the two older rules see nothing.
    assert e._pedestrian_in_lane_factor(v, pos, heading) == 1.0
    assert e._turning_pedestrian_clearance_factor(v, pos, heading) == 1.0
    assert e._pedestrian_hazard_factor(v, pos, heading) < 1.0
    assert e._ped_hazards[v.id]["kind"] == PED_HAZARD_CARRIAGEWAY
    assert e._ped_hazards[v.id]["pedestrian_id"] == ped.id

    scene.run(8.0)
    assert scene.trace[-1]["speed"] < 0.05
    assert scene.min_gap(ped.id) >= 1.0, f"{scene.min_gap(ped.id):.2f} m"
    assert collisions(e) == 0


# ── D: pedestrian outside the predicted path ────────────────────────────

@pytest.mark.parametrize("lateral_m", [4.0, -5.0])
def test_D_no_stop_for_a_pedestrian_beside_the_path(lateral_m):
    """
    4 m to the kerb side (outside the 3.5 m lane) and 5 m to the other side
    (the opposite lane's centreline): neither is on this vehicle's path.
    """
    scene = Scene(speed_mps=10.0)
    point, heading = scene.ahead(30.0, lateral=lateral_m)
    ped = scene.pedestrian_at(point, heading=heading)
    scene.run(6.0)
    assert all(r["hazard"] is None for r in scene.trace), next(
        r["hazard"] for r in scene.trace if r["hazard"])
    assert min(r["pf"] for r in scene.trace) == 1.0
    assert min(r["speed"] for r in scene.trace) > 9.0
    assert scene.min_gap(ped.id) > 0.5


def test_D_no_stop_for_a_pedestrian_behind_the_vehicle():
    scene = Scene(speed_mps=10.0)
    scene.vehicle.position = scene.t0 + 20.0 / scene.length
    point, heading = scene.ahead(12.0)       # 8 m behind the vehicle's centre
    scene.pedestrian_at(point, heading=heading + math.pi / 2)
    scene.run(3.0)
    assert all(r["hazard"] is None for r in scene.trace)
    assert min(r["speed"] for r in scene.trace) > 9.0


# ── F: resumes once the pedestrian clears ───────────────────────────────

def test_F_vehicle_resumes_once_the_pedestrian_leaves_the_path():
    scene = Scene(speed_mps=10.0)
    point, heading = scene.ahead(35.0)
    ped = scene.pedestrian_at(point, heading=heading + math.pi / 2)
    # 12 s: on a straight approach the older in-lane rule's linear ramp is
    # also active and approaches its 6 m stop point asymptotically, so the
    # last few centimetres take a while (measured 0.22 m/s at 8 s).
    scene.run(12.0)
    assert scene.trace[-1]["speed"] < 0.05
    stopped_at = len(scene.trace)

    # Walks off the carriageway: 1.4 m/s across the lane, out of it.
    scene.walk(ped, 1.4)
    scene.run(8.0)
    after = scene.trace[stopped_at:]
    cleared = next(i for i, r in enumerate(after) if r["hazard"] is None)
    moving = next(i for i, r in enumerate(after) if r["speed"] > 0.5)
    # Resumes within a second of the path clearing, and keeps going.
    assert (moving - cleared) * DT <= 1.0
    assert after[-1]["speed"] > 5.0
    assert scene.min_gap(ped.id) > 0.5
    assert collisions(scene.engine) == 0


# ── G / emergency 3 / emergency 4 ───────────────────────────────────────

def test_G_emergency_vehicle_keeps_priority_then_stops_only_when_it_must():
    scene = Scene(vehicle_type="emergency", speed_mps=14.0)
    point, heading = scene.ahead(70.0)
    ped = scene.pedestrian_at(point, heading=heading + math.pi / 2)
    scene.run(12.0)

    states = [r["state"] for r in scene.trace]
    assert states[0] == EMERGENCY_PRIORITY
    assert EMERGENCY_CAUTION in states and EMERGENCY_BLOCKED in states
    # Ordered: priority, then caution, then blocked.
    first = {s: states.index(s) for s in (EMERGENCY_PRIORITY, EMERGENCY_CAUTION,
                                          EMERGENCY_BLOCKED)}
    assert first[EMERGENCY_PRIORITY] < first[EMERGENCY_CAUTION] < first[EMERGENCY_BLOCKED]
    assert scene.trace[-1]["cause"] == "pedestrian"
    assert scene.min_gap(ped.id) >= 0.8
    assert collisions(scene.engine) == 0

    # Braking starts much later than an ordinary car's would: the car's
    # comfortable envelope binds at a distance where the EV is still at
    # full priority speed.
    ev_first_slow = next(r for r in scene.trace if r["pf"] < 1.0)
    car = Scene(speed_mps=14.0)
    car.pedestrian_at(car.ahead(70.0)[0], heading=heading + math.pi / 2)
    car.run(12.0)
    car_first_slow = next(r for r in car.trace if r["pf"] < 1.0)
    assert ev_first_slow["t"] > car_first_slow["t"] + 0.5

    # Emergency 4: the moment the path clears it resumes.
    stopped_at = len(scene.trace)
    scene.remove(ped)
    scene.run(3.0)
    after = scene.trace[stopped_at:]
    assert after[0]["state"] == EMERGENCY_PRIORITY
    assert after[1]["speed"] > after[0]["speed"] or after[0]["speed"] > 0.0
    assert after[-1]["speed"] > 6.0


def test_emergency_turning_vehicle_stops_for_carriageway_pedestrian():
    scene, ped = turning_scene(vehicle_type="emergency", speed_mps=8.0)
    scene.run(8.0)
    assert scene.trace[-1]["speed"] < 0.05
    assert scene.trace[-1]["state"] == EMERGENCY_BLOCKED
    assert scene.min_gap(ped.id) >= 0.8
    assert collisions(scene.engine) == 0


# ── emergency 1: no pedestrian conflict ─────────────────────────────────

def test_emergency_1_no_conflict_keeps_full_priority_speed():
    scene = Scene(vehicle_type="emergency", speed_mps=14.0)
    point, heading = scene.ahead(40.0, lateral=4.5)   # on the footway
    scene.pedestrian_at(point, heading=heading)
    scene.run(4.0)
    assert all(r["state"] == EMERGENCY_PRIORITY for r in scene.trace)
    assert min(r["speed"] for r in scene.trace) > 13.5


# ── emergency 2: approaching a pedestrian crossing ──────────────────────

def midblock_crossing(engine):
    from tests.test_pedestrian_conflict import a_crosswalk_lane
    return a_crosswalk_lane(engine.road_network)


def crossing_scene(vehicle_type, gap_m=60.0, speed_mps=14.0):
    from tests.test_pedestrian_conflict import Crossing
    return Crossing(speed_mps=speed_mps, gap_m=gap_m, vehicle_type=vehicle_type)


def test_emergency_2a_a_waiting_pedestrian_does_not_slow_the_emergency_vehicle():
    ev = crossing_scene("emergency")
    ped = ev.place_pedestrian(progress=0.0, state="WAITING", across_m=12.0)
    ev.pin(ped)
    speeds = []
    for _ in range(int(4.0 / DT)):
        ev.run(1)
        speeds.append(ev.speed())
    assert min(speeds) > 13.5, f"emergency vehicle slowed to {min(speeds):.2f} m/s"


def test_emergency_2b_a_pedestrian_on_the_crossing_in_its_path_stops_it():
    ev = crossing_scene("emergency")
    ped = ev.place_pedestrian(progress=0.5, state="CROSSING", across_m=8.0)
    ev.pin(ped)
    ev.run(int(10.0 / DT))
    assert ev.speed() < 0.05
    assert ev.vehicle.emergency_state == EMERGENCY_BLOCKED
    assert ev.vehicle.emergency_cause == "pedestrian"
    assert ev.gap_to_crossing_m() > 0.0
    assert ev.engine.get_metrics()["safety"]["vehicle_pedestrian_collisions"] == 0
    # Emergency 4 at a crossing: clears -> resumes.
    ev.unpin()
    ev.engine.pedestrians = []
    ev.run(int(2.0 / DT))
    assert ev.vehicle.emergency_state == EMERGENCY_PRIORITY
    assert ev.speed() > 3.0


# ── emergency 5 / 6: red light and preemption ───────────────────────────

def red_approach_scene(gap_m=45.0):
    """An EV approaching intersection_main on lane_main_ns_1 with its own
    approach RED, and every other vehicle removed."""
    e = make_engine()
    e.vehicles, e.pedestrians = [], []
    rn = e.road_network
    lane_id = "lane_main_ns_1"
    _lane, _road, length = lane_geometry(e, lane_id)
    stop_t = next(t for i, t in rn.lane_stops[lane_id] if i == "intersection_main")
    ev = Vehicle("ev", lane_id, position=stop_t - gap_m / length,
                 speed=12.0 / length, vehicle_type="emergency")
    e.vehicles.append(ev)
    return e, ev, lane_id, stop_t, length


def test_emergency_5_6_red_light_is_obeyed_and_preemption_serves_the_green():
    e, ev, lane_id, stop_t, length = red_approach_scene()
    group = e.road_network.get_lane_group(lane_id, "intersection_main")
    # Force the approach RED at the start so the EV must deal with it.
    im = e.intersection_manager
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(int(60 / DT)):
            if im.get_signal_state("intersection_main", group) == "RED":
                break
            im.update(DT)
    assert im.get_signal_state("intersection_main", group) == "RED"

    blocked_by_signal = False
    crossed_on_red = False
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(int(40 / DT)):
            before = ev.position
            state = im.get_signal_state("intersection_main", group)
            e.update(DT)
            if ev.lane_id == lane_id and before < stop_t <= ev.position and state == "RED":
                crossed_on_red = True
            if ev.emergency_cause == "signal" and ev.emergency_state == EMERGENCY_BLOCKED:
                blocked_by_signal = True
            if ev.lane_id != lane_id:
                break
    compliance = e.get_metrics()["safety"]["signal_compliance"]
    assert not crossed_on_red
    assert compliance["red_light_violations"] == 0
    log = im.preemption_log + [im.preemption_info("intersection_main")]
    granted = [p for p in log if p.get("granted_at") is not None]
    assert granted, "preemption never served the emergency green"
    assert ev.lane_id != lane_id, "the EV never got through"
    # It waited at the red (held by the SIGNAL, not something else) until
    # preemption served its green.
    assert blocked_by_signal


# ── emergency 7: blocked by traffic ─────────────────────────────────────

def test_emergency_7_blocked_by_a_stopped_vehicle_waits_behind_it():
    scene = Scene(vehicle_type="emergency", speed_mps=14.0)
    # A BUS (2.6 m wide, 0 m/s, cannot move aside). Since 2026-10-16 an
    # emergency vehicle overtakes a stopped CAR through the corridor when the
    # body gap would be >= PASS_LATERAL_CLEARANCE_M (see the next test); a bus
    # in the lane leaves no such gap, so this is still "blocked: waits
    # behind it", which is what this test guards.
    blocker = Vehicle("blocker", scene.lane_id,
                      position=scene.t0 + 60.0 / scene.length, speed=0.0,
                      vehicle_type="bus")
    blocker.base_speed = 0.0
    scene.engine.vehicles.append(blocker)
    # The following ramp approaches its stop gap asymptotically (measured
    # 0.14 m/s at 10 s), so allow it the time to settle.
    scene.run(16.0)
    ev = scene.vehicle
    assert scene.engine._vehicle_speed_mps(ev) < EMERGENCY_BLOCKED_SPEED_MPS
    assert ev.emergency_state == EMERGENCY_BLOCKED
    assert ev.emergency_cause == "vehicle"
    assert scene.engine.get_metrics()["safety"]["vehicle_vehicle_collisions"] == 0
    # The blocker moves off -> the EV follows.
    blocker.base_speed = 10.0 / scene.length
    scene.run(6.0)
    assert scene.engine._vehicle_speed_mps(ev) > 3.0


def test_emergency_7b_overtakes_a_stopped_car_through_the_corridor_with_clearance():
    """2026-10-16: with the opposing side clear, an emergency vehicle moves
    towards the centre line and passes a stopped car instead of waiting
    behind it -- never closer than PASS_LATERAL_CLEARANCE_M body to body,
    never overlapping, and back on its lane centre afterwards."""
    from src.simulation_engine import PASS_LATERAL_CLEARANCE_M
    scene = Scene(vehicle_type="emergency", speed_mps=14.0)
    blocker = Vehicle("blocker", scene.lane_id,
                      position=scene.t0 + 60.0 / scene.length, speed=0.0)
    blocker.base_speed = 0.0
    scene.engine.vehicles.append(blocker)
    e, ev = scene.engine, scene.vehicle
    min_gap, passed = 99.0, False
    for _ in range(int(16.0 / DT)):
        with contextlib.redirect_stdout(io.StringIO()):
            e.update(DT)
        pa, ha = e._resolve_vehicle_pose(ev)
        pb, hb = e._resolve_vehicle_pose(blocker)
        min_gap = min(min_gap, e._rect_rect_gap(pa, ha, 6.0, 2.2, pb, hb, 4.5, 1.9))
        passed = passed or ev.position > blocker.position
    assert passed
    assert min_gap >= PASS_LATERAL_CLEARANCE_M - 1e-6
    assert e.get_metrics()["safety"]["vehicle_vehicle_collisions"] == 0
    assert abs(ev.lateral_offset) < 0.05


# ── emergency 8: never enters an occupied junction ──────────────────────

def test_emergency_8_never_enters_an_occupied_intersection():
    e, ev, lane_id, stop_t, length = red_approach_scene(gap_m=40.0)
    rn = e.road_network
    ix = rn.get_intersection("intersection_main")
    # A car standing in the middle of the junction on the cross street.
    cross_id = "lane_main_ew_1"
    c_lane, _c_road, c_len = lane_geometry(e, cross_id)
    c_t, _d, _p = closest_point_on_polyline(c_lane.centerline, ix.position)
    occupant = Vehicle("occupant", cross_id, position=c_t, speed=0.0)
    occupant.base_speed = 0.0
    e.vehicles.append(occupant)

    def inside(v):
        p = e._get_vehicle_world_pos(v)
        return math.hypot(p[0] - ix.position[0], p[1] - ix.position[1]) <= INTERSECTION_ZONE_RADIUS_M

    both_inside = 0
    with contextlib.redirect_stdout(io.StringIO()):
        for tick in range(int(20 / DT)):
            if tick == int(5.0 / DT):
                occupant.base_speed = 8.0 / c_len    # leaves after 5 s
            e.update(DT)
            if occupant in e.vehicles and inside(occupant) and inside(ev) \
                    and ev.lane_id == lane_id:
                both_inside += 1
    assert both_inside == 0, f"EV inside the occupied box for {both_inside} ticks"
    assert e.get_metrics()["safety"]["vehicle_vehicle_collisions"] == 0


# ── H: live traffic ─────────────────────────────────────────────────────

@pytest.mark.parametrize("seed,seconds", [(7, 40.0)])
def test_H_live_traffic_has_no_carriageway_under_yield_and_no_collision(seed, seconds):
    """
    Seed 7 at 70 v / 40 p is a captured K1 case: before the hazard rule
    the detector recorded 3 under-yields there by 9 s (vehicle_0015
    mid-arc at 10.8 m/s, ped_0021 on sidewalk_main_ns_b in the road).
    """
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        e = make_engine()
        e.spawn_agents({"vehicles": 70, "pedestrians": 40})
        for _ in range(int(seconds / DT)):
            e.update(DT)
    m = e.get_metrics()
    assert m["safety"]["vehicle_pedestrian_collisions"] == 0
    assert m["pedestrians"]["conflicts"]["under_yields"] == 0
