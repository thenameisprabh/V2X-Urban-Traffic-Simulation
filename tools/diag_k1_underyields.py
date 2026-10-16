#!/usr/bin/env python
"""
K1 audit: capture every pedestrian-detector under-yield with its context.

    python tools/diag_k1_underyields.py [vehicles] [pedestrians] [seconds] [seed] [out.json]

Read-only instrumentation: wraps the detector's `_can_still_stop` so that
whenever it returns False (the exact branch that increments
`under_yields`), the vehicle/pedestrian geometry is recomputed with the
detector's own static helpers and recorded along with what each engine
pedestrian rule would say at that moment. Nothing is written to engine
state.
"""
import collections
import contextlib
import io
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from src.road_network import RoadNetwork                 # noqa: E402
from src.simulation_engine import SimulationEngine       # noqa: E402
from src.safety import pedestrian_conflict as pc         # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
VEH = int(args[0]) if len(args) > 0 else 70
PED = int(args[1]) if len(args) > 1 else 40
SECS = float(args[2]) if len(args) > 2 else 300
SEED = int(args[3]) if len(args) > 3 else 1234
OUT = args[4] if len(args) > 4 else None
DT = 1.0 / 60.0

records = []
D = pc.PedestrianConflictDetector
_orig_can_stop = D._can_still_stop


def classify(engine, vehicle):
    pos, heading = engine._resolve_vehicle_pose(vehicle)
    speed = engine._vehicle_speed_mps(vehicle)
    length, width = engine._vehicle_dimensions(vehicle)
    ped_states = []
    for ped in engine.pedestrians:
        p, _h = engine._pedestrian_world_pos(ped)
        if p is None:
            continue
        ped_states.append((ped, p, D._pedestrian_velocity(engine, ped, p)))
    path_fn = D._path_projector(engine, vehicle)
    c = D._closest_conflict(pos, heading, speed, length, width, ped_states, path_fn)
    if c is None:
        return None
    ped, gap, ttc = c
    ppos, _ = engine._pedestrian_world_pos(ped)
    dx, dz = ppos[0] - pos[0], ppos[1] - pos[1]
    ch, sh = math.cos(heading), math.sin(heading)
    along = dx * ch + dz * sh
    lateral = -dx * sh + dz * ch
    lane = engine.road_network.get_lane(vehicle.lane_id)
    lane_w = (getattr(lane, "width", None) or 3.5)
    in_lane_f = engine._pedestrian_in_lane_factor(vehicle, pos, heading)
    cw_f = engine._pedestrian_speed_factor(vehicle)
    turn_f = (engine._turning_pedestrian_clearance_factor(vehicle, pos, heading)
              if vehicle.turn_arc is not None else None)
    try:
        in_road = engine.road_network.point_is_on_vehicle_lane(ppos)
    except Exception:
        in_road = None
    dist_lane, near_lane = engine.road_network.distance_to_nearest_lane(ppos)
    body_gap = engine._point_rect_gap(ppos, pos, heading, length, width) - 0.3
    return {
        "tick": engine.tick, "time": round(engine.time, 2),
        "vehicle": vehicle.id, "vtype": vehicle.type,
        "speed": round(speed, 2), "lane": vehicle.lane_id,
        "pos_t": round(vehicle.position, 4),
        "arc": vehicle.turn_arc is not None,
        "arc_gating": bool(getattr(vehicle, "turn_arc_gating", False)),
        "ped": ped.id, "ped_state": ped.state,
        "ped_crosswalk": getattr(ped, "crosswalk_id", None),
        "ped_sidewalk": getattr(ped, "sidewalk_id", None),
        "ped_in_road": in_road,
        "ped_dist_nearest_lane_m": round(dist_lane, 2),
        "ped_nearest_lane": near_lane,
        "ped_on_own_lane": near_lane == vehicle.lane_id,
        "pred_gap": round(gap, 3), "ttc": round(ttc, 2),
        "body_gap_now": round(body_gap, 2),
        "along": round(along, 2), "lateral": round(lateral, 2),
        "lane_half_w": lane_w / 2.0,
        "f_crosswalk": round(cw_f, 3), "f_in_lane": round(in_lane_f, 3),
        "f_turn": None if turn_f is None else round(turn_f, 3),
        "stop_dist": round(engine._stopping_distance_m(vehicle, include_margin=False), 2),
    }


CURRENT = {}


def wrapped(engine, vehicle, distance_available_m):
    ok = _orig_can_stop(engine, vehicle, distance_available_m)
    if not ok:
        try:
            r = classify(engine, vehicle)
        except Exception as exc:          # pragma: no cover - diagnostic
            r = {"error": repr(exc), "vehicle": vehicle.id}
        if r is not None:
            r["distance_available"] = round(distance_available_m, 2)
            records.append(r)
    return ok


D._can_still_stop = staticmethod(wrapped)

random.seed(SEED)
with contextlib.redirect_stdout(io.StringIO()):
    rn = RoadNetwork()
    rn.load_from_json("data/maps/keskustori.json")
    e = SimulationEngine(rn)
    e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
    for _ in range(int(SECS / DT)):
        e.update(DT)

m = e.get_metrics()
summary = m["pedestrians"]["conflicts"]


def bucket(r):
    if "error" in r:
        return "error"
    if r["arc"]:
        return "turning_arc" + ("" if r["arc_gating"] else "_nogate")
    if r["ped_state"] == "CROSSING":
        return "crossing_ped_straight"
    return f"{r['ped_state'].lower()}_ped_straight"


cats = collections.Counter(bucket(r) for r in records)
pairs = collections.Counter((r["vehicle"], r["ped"]) for r in records if "error" not in r)
report = {
    "config": {"vehicles": VEH, "pedestrians": PED, "seconds": SECS, "seed": SEED},
    "detector_under_yields": summary["under_yields"],
    "captured": len(records),
    "distinct_pairs": len(pairs),
    "worst_unyielded_gap_m": summary["worst_unyielded_gap_m"],
    "collisions_vp": m["safety"]["vehicle_pedestrian_collisions"],
    "categories": dict(cats),
    "ped_state": dict(collections.Counter(r.get("ped_state") for r in records)),
    "ped_in_road": dict(collections.Counter(str(r.get("ped_in_road")) for r in records)),
    "vtype": dict(collections.Counter(r.get("vtype") for r in records)),
    "f_in_lane_eq1": sum(1 for r in records if r.get("f_in_lane") == 1.0),
    "records": records,
}
if OUT:
    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=1)
slim = {k: v for k, v in report.items() if k != "records"}
print(json.dumps(slim, indent=1))
for r in records[:40]:
    print(r)
