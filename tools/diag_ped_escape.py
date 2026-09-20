"""
Trace, tick by tick, which branch of the SIDEWALK walk logic a given
pedestrian takes and what each escape condition evaluates to.

    python tools/diag_ped_escape.py <vehicles> <peds> <seed> <ped_id> <from_s> <to_s>

Instruments the real _update_pedestrians by re-evaluating its own
predicates on the live objects immediately after each tick, so what is
printed is the state the branch actually saw -- not a reimplementation of
it.
"""
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork, polyline_length, polyline_point_at_fraction
from src import simulation_engine as SE
from src.simulation_engine import SimulationEngine, PEDESTRIAN_WALK_SPEED_MPS

V, P, SEED = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
TARGET = sys.argv[4]
T0, T1 = float(sys.argv[5]), float(sys.argv[6])
DT = 1 / 60

random.seed(SEED)
rn = RoadNetwork()
rn.load_from_json(str(ROOT / "data/maps/keskustori.json"))
e = SimulationEngine(rn)
e.spawn_agents({"vehicles": V, "pedestrians": P})

prev = None
printed = 0
for _ in range(int(T1 / DT)):
    e.update(DT)
    if e.time < T0:
        continue
    ped = next((p for p in e.pedestrians if p.id == TARGET), None)
    if ped is None:
        print(f"t={e.time:.2f} {TARGET} gone")
        break

    snap = [(v.id, *e._resolve_vehicle_pose(v), *e._vehicle_dimensions(v))
            for v in e.vehicles]
    stationary = {v.id for v in e.vehicles
                  if v.speed <= SE.VEHICLE_STATIONARY_SPEED_EPS}

    sw = rn.get_sidewalk(ped.sidewalk_id) or {}
    geom = sw.get("geometry") or []
    L = polyline_length(geom) if len(geom) >= 2 else 0.0
    step = (PEDESTRIAN_WALK_SPEED_MPS * DT / L) if L > 0 else 0.0
    tentative = max(0.0, min(1.0, ped.position + step * ped.walk_dir))

    blocked = e._pedestrian_blocked_ahead(ped, tentative, snap)
    in_road = e._sidewalk_point_in_road(ped.sidewalk_id, ped.position)

    row = {"t": round(e.time, 3), "state": ped.state,
           "pos": round(ped.position, 8), "walk_dir": ped.walk_dir,
           "moved": None if prev is None else round(ped.position - prev, 8),
           "blocked_ahead": blocked, "point_in_road": in_road}

    if ped.state == 'SIDEWALK' and blocked and in_road and L > 0:
        interval = None
        for lo, hi in e._sidewalk_road_mask(ped.sidewalk_id, allow_crossings=False):
            if lo <= ped.position <= hi:
                interval = (lo, hi)
                break
        row["interval"] = None if interval is None else [round(interval[0], 6),
                                                         round(interval[1], 6)]
        if interval is not None:
            lo, hi = interval
            near_first = -1.0 if (ped.position - lo) <= (hi - ped.position) else 1.0
            here = polyline_point_at_fraction(geom, ped.position)
            gap_here = e._point_min_vehicle_gap(here, snap)
            row["near_first"] = near_first
            row["gap_here"] = round(gap_here, 5)
            row["tries"] = []
            for direction in (near_first, -near_first):
                esc = max(0.0, min(1.0, ped.position + step * direction))
                if esc == ped.position:
                    row["tries"].append({"dir": direction, "clamped": True})
                    continue
                there = polyline_point_at_fraction(geom, esc)
                gap_there = e._point_min_vehicle_gap(there, snap)
                leaving = ((hi - esc) < (hi - ped.position) if direction > 0
                           else (esc - lo) < (ped.position - lo))
                all_stopped = e._nearby_vehicles_all_stopped(
                    there, snap, stationary, radius_m=gap_there + 1.0)
                movers = [vid for vid, vp, vh, vl, vw in snap
                          if e._point_rect_gap(there, vp, vh, vl, vw) <= gap_there + 1.0
                          and vid not in stationary]
                row["tries"].append({
                    "dir": direction, "gap_there": round(gap_there, 5),
                    "normal_ok": gap_there >= gap_here, "leaving": leaving,
                    "keeps_min_gap": gap_there >= SE.PEDESTRIAN_ROAD_ESCAPE_MIN_GAP_M,
                    "all_stopped": all_stopped, "movers_in_range": movers,
                })
    prev = ped.position
    print(json.dumps(row, default=str))
    printed += 1
    if printed >= 12:
        break
