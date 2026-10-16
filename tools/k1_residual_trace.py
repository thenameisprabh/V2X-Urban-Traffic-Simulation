#!/usr/bin/env python
"""
Trace the residual K1 under-yields: seed 7, 70 v / 40 p, current engine.

    python tools/k1_residual_trace.py

Follows vehicle_0017 x ped_0124 (t ~ 406.6 s) and vehicle_0026 x ped_0166
(t ~ 607.7 s), both captured by tools/diag_k1_underyields.py, tick by tick
around the event: lane, turn arc, speed, applied pedestrian factor, the
crosswalk rule's own value, body gap, and the detector's under-yield count.
The question it answers: after the one tick the detector scores, how close
does the vehicle actually get?
"""
import contextlib
import io
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from src.road_network import RoadNetwork            # noqa: E402
from src.simulation_engine import SimulationEngine  # noqa: E402

DT = 1.0 / 60.0
EVENTS = [("vehicle_0017", "ped_0124", 405.9, 409.5),
          ("vehicle_0026", "ped_0166", 607.0, 610.5)]

random.seed(7)
out = []
with contextlib.redirect_stdout(io.StringIO()):
    rn = RoadNetwork()
    rn.load_from_json("data/maps/keskustori.json")
    e = SimulationEngine(rn)
    e.spawn_agents({"vehicles": 70, "pedestrians": 40})
    while e.time < EVENTS[-1][3]:
        e.update(DT)
        for vid, pid, t0, t1 in EVENTS:
            if not (t0 <= e.time <= t1):
                continue
            v = next((x for x in e.vehicles if x.id == vid), None)
            p = next((x for x in e.pedestrians if x.id == pid), None)
            if v is None or p is None:
                continue
            pos, h = e._resolve_vehicle_pose(v)
            pp, _ = e._pedestrian_world_pos(p)
            length, width = e._vehicle_dimensions(v)
            out.append({"event": vid, "tick": e.tick, "t": round(e.time, 3),
                        "lane": v.lane_id, "arc": v.turn_arc is not None,
                        "speed": round(e._vehicle_speed_mps(v), 3),
                        "applied_pf": round(e._last_pedestrian_factors.get(v.id, 1.0), 4),
                        "crosswalk_rule_now": round(e._pedestrian_speed_factor(v), 4),
                        "ped_state": p.state,
                        "body_gap_m": round(e._point_rect_gap(pp, pos, h, length, width) - 0.3, 3),
                        "UY": e.pedestrian_conflict.under_yields})

for vid, pid, t0, t1 in EVENTS:
    rows = [r for r in out if r["event"] == vid]
    scored = [r for r in rows if r["UY"] > (rows[0]["UY"] if rows else 0)]
    first = scored[0] if scored else None
    after = [r for r in rows if first and r["tick"] >= first["tick"]]
    print(f"== {vid} x {pid}: detector scored at t={first['t'] if first else None}; "
          f"min body gap from then on {min((r['body_gap_m'] for r in after), default=None)} m; "
          f"vp collisions {e.get_metrics()['safety']['vehicle_pedestrian_collisions']}")
    for r in rows:
        if first and abs(r["tick"] - first["tick"]) <= 6 or r["tick"] % 20 == 0:
            print("  ", r)
with open("artifacts/k1/residual_trace_seed7.json", "w") as fh:
    json.dump(out, fh, indent=1)
