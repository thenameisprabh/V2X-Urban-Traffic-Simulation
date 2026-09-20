"""
Why can't the pedestrian holding a given vehicle move out of its way?

    python tools/diag_frozen_ped.py <vehicles> <peds> <seed> <vehicle_id> <at_time_s>

Dumps, for every pedestrian near that vehicle at that moment, each condition
the walking/escape logic tests -- so "which branch declined to move it" is
read off directly rather than inferred.
"""
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork, polyline_length, polyline_point_at_fraction
from src.simulation_engine import SimulationEngine, PEDESTRIAN_WALK_SPEED_MPS

V, P, SEED = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
TARGET_V = sys.argv[4]
AT_T = float(sys.argv[5])
DT = 1 / 60

random.seed(SEED)
rn = RoadNetwork()
rn.load_from_json(str(ROOT / "data/maps/keskustori.json"))
e = SimulationEngine(rn)
e.spawn_agents({"vehicles": V, "pedestrians": P})

for _ in range(int((AT_T + 1) / DT)):
    e.update(DT)
    if e.time < AT_T:
        continue

    v = next((x for x in e.vehicles if x.id == TARGET_V), None)
    if v is None:
        print(json.dumps({"error": f"{TARGET_V} not in the simulation at t={e.time:.2f}"}))
        break

    vp, vh = e._resolve_vehicle_pose(v)
    vdim = e._vehicle_dimensions(v)
    vs = [(x.id, *e._resolve_vehicle_pose(x), *e._vehicle_dimensions(x))
          for x in e.vehicles]
    stationary = {x.id for x in e.vehicles if x.speed <= 1e-6}

    out = {
        "t": round(e.time, 2),
        "vehicle": {
            "id": v.id,
            "world": [round(vp[0], 2), round(vp[1], 2)],
            "heading_deg": round(math.degrees(vh), 1),
            "lane": v.lane_id, "lane_t": round(v.position, 5),
            "speed_mps": round(e._vehicle_speed_mps(v), 3),
            "applied_pedestrian_factor": e._last_pedestrian_factors.get(v.id),
            "pedestrian_stall_time_s": round(v.pedestrian_stall_time, 2),
            "crosswalk_factor": round(e._pedestrian_speed_factor(v), 4),
            "in_lane_factor": round(e._pedestrian_in_lane_factor(v, vp, vh), 4),
        },
    }

    peds = []
    for p in e.pedestrians:
        pp, _h = e._pedestrian_world_pos(p)
        d = math.hypot(pp[0] - vp[0], pp[1] - vp[1])
        if d > 14:
            continue
        sw = rn.get_sidewalk(p.sidewalk_id) or {}
        geom = sw.get("geometry") or []
        L = polyline_length(geom) if len(geom) >= 2 else 0.0
        step = (PEDESTRIAN_WALK_SPEED_MPS * DT / L) if L > 0 else 0.0
        tent = max(0.0, min(1.0, p.position + step * p.walk_dir))
        mask = e._sidewalk_road_mask(p.sidewalk_id, allow_crossings=False)
        interval = next(([round(lo, 5), round(hi, 5)] for lo, hi in mask
                         if lo <= p.position <= hi), None)
        fwd, back = min(1.0, p.position + step), max(0.0, p.position - step)
        peds.append({
            "id": p.id, "state": p.state, "sidewalk": p.sidewalk_id,
            "pos_t": round(p.position, 6), "walk_dir": p.walk_dir,
            "world": [round(pp[0], 2), round(pp[1], 2)],
            "centre_dist_m": round(d, 2),
            "body_gap_to_vehicle_m": round(
                e._point_rect_gap(pp, vp, vh, *vdim), 3),
            "blocked_ahead": e._pedestrian_blocked_ahead(p, tent, vs),
            "point_in_road_strict": e._sidewalk_point_in_road(p.sidewalk_id, p.position),
            "step_blocked_here": e._sidewalk_step_blocked(p.sidewalk_id, p.position),
            "step_blocked_ahead": e._sidewalk_step_blocked(p.sidewalk_id, tent),
            "mask_interval_here": interval,
            "full_road_mask": [[round(a, 5), round(b, 5)] for a, b in mask],
            "gap_here": round(e._point_min_vehicle_gap(pp, vs), 3),
            "gap_fwd": round(e._point_min_vehicle_gap(
                polyline_point_at_fraction(geom, fwd), vs), 3) if L > 0 else None,
            "gap_back": round(e._point_min_vehicle_gap(
                polyline_point_at_fraction(geom, back), vs), 3) if L > 0 else None,
            "fwd_clamped": fwd == p.position, "back_clamped": back == p.position,
            "nearby_all_stopped_fwd": e._nearby_vehicles_all_stopped(
                polyline_point_at_fraction(geom, fwd), vs, stationary, 2.0)
            if L > 0 else None,
        })
    out["pedestrians_within_14m"] = peds
    print(json.dumps(out, indent=1))
    break
