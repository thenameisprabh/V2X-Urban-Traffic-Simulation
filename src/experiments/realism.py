"""
End-to-end realism scenario on the real Keskustori network.

One deterministic set-up that puts every behaviour the platform claims in
front of the viewer at once, each with a named subject so a trace can follow
it:

  signal       a car approaching a signalised junction on RED: brakes,
               stops at the line, waits, gets GREEN, proceeds.
  crossing     a car approaching an unsignalised zebra that a pedestrian is
               already walking across: slows, stops short, the pedestrian
               reaches the far kerb, the car resumes.
  carriageway  a car approaching a stretch of road that a footway runs
               straight through (sidewalk_main_ns_b across lane_lansikatu_1,
               12 m of footway inside the carriageway), with a pedestrian
               walking across it away from any crossing: the car predicts
               the conflict on its path, slows/stops, the pedestrian clears,
               the car resumes.
  emergency    an ambulance dispatched to the map's primary junction: EVA
               broadcast, nearby vehicles yield, signal preemption, progress,
               arrival, clearance.

plus background traffic and pedestrians at a moderate density, V2X on.

Nothing is scripted after build(): every agent then runs on the ordinary
engine rules. That is what lets the same scenario be run headless by
tools/realism_scenario.py and loaded on the live server for the browser
(POST /api/demo/realism) with the same behaviour.
"""

import math
import random
from typing import Any

from ..road_network import closest_point_on_polyline

DEFAULT_SEED = 2026
BACKGROUND_VEHICLES = 30
BACKGROUND_PEDESTRIANS = 15

# The carriageway site, found by scanning every footway's in-road stretches
# (SimulationEngine._sidewalk_road_mask) for one crossing a lane with a long
# clear approach: 202 m with no stop line or crossing upstream.
CARRIAGEWAY_SIDEWALK = "sidewalk_main_ns_b"
CARRIAGEWAY_LANE = "lane_lansikatu_1"

SUBJECT_APPROACH_M = {"signal": 55.0, "crossing": 50.0, "carriageway": 50.0}
SUBJECT_SPEED_MPS = 10.0
CLEAR_AHEAD_M = 90.0
CLEAR_BEHIND_M = 15.0


def _lane_len(rn, lane_id):
    lane = rn.get_lane(lane_id)
    road = rn.get_road(lane.road_id) if lane else None
    return rn.get_road_length(road) if road else 0.0


def _clear_lane_around(engine, lane_id, position, length):
    """Remove background vehicles that would stand between a subject and
    the thing it is meant to meet (and just behind it)."""
    keep = []
    for v in engine.vehicles:
        if v.lane_id == lane_id and getattr(v, "type", None) != "emergency":
            ahead_m = (v.position - position) * length
            if -CLEAR_BEHIND_M <= ahead_m <= CLEAR_AHEAD_M:
                continue
        keep.append(v)
    engine.vehicles = keep


def _place_vehicle(engine, vehicle_cls, vid, lane_id, position, speed_mps,
                   vehicle_type="car"):
    rn = engine.road_network
    length = _lane_len(rn, lane_id)
    _clear_lane_around(engine, lane_id, position, length)
    v = vehicle_cls(vid, lane_id, position=position,
                    speed=speed_mps / length, vehicle_type=vehicle_type)
    v.smoothed_speed_mps = speed_mps
    engine.vehicles.append(v)
    return v


def _pick_signal_approach(engine):
    """
    (lane_id, stop_t, intersection_id) for an approach to a signalised
    junction other than the primary one (the ambulance goes there), whose
    own group is RED right now and which has room for the subject's
    approach run. Deterministic: junctions and lanes in map order.
    """
    rn = engine.road_network
    primary = rn.primary_intersection()
    im = engine.intersection_manager
    for ix in rn.intersections:
        if primary is not None and ix.id == primary.id:
            continue
        for lane_id in getattr(ix, "incoming_lanes", []):
            length = _lane_len(rn, lane_id)
            stop_t = next((t for i, t in rn.lane_stops.get(lane_id, [])
                           if i == ix.id), None)
            if stop_t is None or length <= 0:
                continue
            if stop_t * length < SUBJECT_APPROACH_M["signal"] + 20:
                continue
            group = rn.get_lane_group(lane_id, ix.id)
            if im.get_signal_state(ix.id, group) == "RED":
                return lane_id, stop_t, ix.id
    return None


def build(engine, seed=DEFAULT_SEED, dispatch_emergency=True):
    """
    Reset `engine` to the realism scenario. Returns a dict naming every
    subject (vehicle ids, pedestrian ids, sites) for tracing.
    """
    from ..simulation_engine import Pedestrian, Vehicle

    from ..intersection_manager import IntersectionManager

    random.seed(seed)
    engine.clear()
    # SimulationEngine.clear() resets time but not the signal controller, so
    # on the live server the demo started from whatever phase the junctions
    # happened to be in and was not the scenario tools/realism_scenario.py
    # measures (tools/browser_realism.py once saw the ambulance meet no
    # constraint at all). A fresh controller -- built exactly as the engine
    # builds its own -- makes the live demo the same deterministic scenario.
    # The compliance detector reads the controller too, so it is re-pointed.
    engine.intersection_manager = IntersectionManager(engine.road_network.intersections)
    engine.signal_compliance.intersection_manager = engine.intersection_manager
    engine.spawn_agents({"vehicles": BACKGROUND_VEHICLES,
                         "pedestrians": BACKGROUND_PEDESTRIANS})
    rn = engine.road_network
    subjects: dict[str, Any] = {"seed": seed}

    # emergency first: SimulationEngine.spawn_emergency_response names the
    # vehicle vehicle_<len(vehicles)>, which is only unique while no
    # background vehicle has been removed yet.
    if dispatch_emergency:
        result = engine.spawn_emergency_response(None, kind="ambulance")
        if result.get("status") == "ok":
            subjects["emergency"] = {"vehicle_id": result["vehicle_id"],
                                     "target_id": result["target_id"],
                                     "lane_id": result["lane_id"]}

    # signal ---------------------------------------------------------------
    pick = _pick_signal_approach(engine)
    if pick is not None:
        lane_id, stop_t, ix_id = pick
        length = _lane_len(rn, lane_id)
        pos = stop_t - SUBJECT_APPROACH_M["signal"] / length
        v = _place_vehicle(engine, Vehicle, "subject_signal", lane_id, pos,
                           SUBJECT_SPEED_MPS)
        subjects["signal"] = {"vehicle_id": v.id, "lane_id": lane_id,
                              "stop_t": stop_t, "intersection_id": ix_id}

    # crossing -------------------------------------------------------------
    crossing = None
    for lane_id, entries in rn.lane_crosswalks.items():
        length = _lane_len(rn, lane_id)
        stops = rn.lane_stops.get(lane_id, [])
        for cw_id, t in entries:
            geom = rn.crosswalk_geometry.get(cw_id) or {}
            if geom.get("intersection_id") is not None or not (0.15 < t < 0.85):
                continue
            if any(abs(st - t) * length < 100.0 for _i, st in stops):
                continue
            crossing = (lane_id, cw_id, t, length, geom)
            break
        if crossing:
            break
    if crossing is not None:
        lane_id, cw_id, t, length, geom = crossing
        pos = t - SUBJECT_APPROACH_M["crossing"] / length
        v = _place_vehicle(engine, Vehicle, "subject_crossing", lane_id, pos,
                           SUBJECT_SPEED_MPS)
        ped = Pedestrian("ped_crossing", sidewalk_id=geom["sidewalk_a"],
                         position=geom["t_a"])
        ped.state = "CROSSING"
        ped.crosswalk_id = cw_id
        ped.cross_from = list(geom["a"])
        ped.cross_to = list(geom["b"])
        ped.cross_progress = 0.05
        ped.lifetime = 1e9
        engine.pedestrians = [p for p in engine.pedestrians
                              if p.crosswalk_id != cw_id]
        engine.pedestrians.append(ped)
        subjects["crossing"] = {"vehicle_id": v.id, "pedestrian_id": ped.id,
                                "lane_id": lane_id, "crosswalk_id": cw_id,
                                "crosswalk_t": t}

    # carriageway ----------------------------------------------------------
    sw = rn.get_sidewalk(CARRIAGEWAY_SIDEWALK)
    lane = rn.get_lane(CARRIAGEWAY_LANE)
    if sw is not None and lane is not None:
        interval = None
        from ..road_network import polyline_point_at_fraction, polyline_length
        geom = sw["geometry"]
        sw_len = polyline_length(geom)
        for lo, hi in engine._sidewalk_road_mask(CARRIAGEWAY_SIDEWALK,
                                                 allow_crossings=False):
            mid = polyline_point_at_fraction(geom, (lo + hi) / 2.0)
            _d, nearest = rn.distance_to_nearest_lane(mid)
            if nearest == CARRIAGEWAY_LANE:
                interval = (lo, hi)
                break
        if interval is not None:
            lo, hi = interval
            # 0.5 m inside the road stretch, walking across it: already in
            # the carriageway, so the footway rule lets it continue rather
            # than turning it round at the kerb.
            ped = Pedestrian("ped_carriageway", sidewalk_id=CARRIAGEWAY_SIDEWALK,
                             position=lo + 0.5 / sw_len, walk_dir=1)
            ped.lifetime = 1e9
            engine.pedestrians.append(ped)
            mid = polyline_point_at_fraction(geom, (lo + hi) / 2.0)
            lane_t, _dist, _pt = closest_point_on_polyline(lane.centerline, mid)
            length = _lane_len(rn, CARRIAGEWAY_LANE)
            pos = lane_t - SUBJECT_APPROACH_M["carriageway"] / length
            v = _place_vehicle(engine, Vehicle, "subject_carriageway",
                               CARRIAGEWAY_LANE, pos, SUBJECT_SPEED_MPS)
            subjects["carriageway"] = {
                "vehicle_id": v.id, "pedestrian_id": ped.id,
                "lane_id": CARRIAGEWAY_LANE, "conflict_lane_t": lane_t,
                "sidewalk_id": CARRIAGEWAY_SIDEWALK,
                "road_stretch": [round(lo, 4), round(hi, 4)],
                "road_stretch_m": round((hi - lo) * sw_len, 2)}

    return subjects
