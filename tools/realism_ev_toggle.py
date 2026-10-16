#!/usr/bin/env python
"""
Realism scenario (seed 2026), ambulance only, current engine with each of
this pass's changes switched on/off, to attribute a change in the
ambulance's pedestrian margin / stall to exactly one of them.

    python tools/realism_ev_toggle.py [config ...]

configs: all, no_turn (K1 predicted-turn projection off), no_corridor
(EMERGENCY_EXIT_CORRIDOR_ONLY off), no_eva_exit (EVA_EXIT_CORRIDOR_EXEMPT
off), none (all three off). Prints min ambulance-pedestrian gap with the
tick, pedestrian and ambulance state around it, max stall, stop count.
"""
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

import src.simulation_engine as se                 # noqa: E402
from src.experiments import realism                # noqa: E402
from src.road_network import RoadNetwork           # noqa: E402

DT = 1.0 / 60.0
CONFIGS = sys.argv[1:] or ["all", "no_turn", "no_corridor", "no_eva_exit", "none"]


def run(cfg):
    se.EMERGENCY_EXIT_CORRIDOR_ONLY = cfg not in ("no_corridor", "none")
    se.EVA_EXIT_CORRIDOR_EXEMPT = cfg not in ("no_eva_exit", "none")
    random.seed(2026)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = se.SimulationEngine(rn)
        if cfg in ("no_turn", "none"):
            e._predicted_turn_path = lambda *a, **k: None
        subj = realism.build(e, seed=2026)
    ev_id = subj["emergency"]["vehicle_id"]
    best = None
    rows = []
    stops, moving, stall, stall_max = 0, True, 0.0, 0.0
    for _ in range(int(120 / DT)):
        with contextlib.redirect_stdout(io.StringIO()):
            e.update(DT)
        ev = next((v for v in e.vehicles if v.id == ev_id), None)
        if ev is None:
            break
        pos, h = e._resolve_vehicle_pose(ev)
        L, W = e._vehicle_dimensions(ev)
        sp = e._vehicle_speed_mps(ev)
        if sp <= 0.1:
            stall += DT
            if moving:
                stops += 1
            moving = False
        elif sp > 0.5:
            moving = True
            stall = 0.0
        stall_max = max(stall_max, stall)
        near = []
        for p in e.pedestrians:
            pp, _ = e._pedestrian_world_pos(p)
            g = e._point_rect_gap(pp, pos, h, L, W) - 0.3
            near.append((g, p))
        g, p = min(near, key=lambda x: x[0]) if near else (None, None)
        row = {"t": round(e.time, 3), "lane": ev.lane_id, "arc": ev.turn_arc is not None,
               "speed": round(sp, 3), "state": ev.emergency_state, "cause": ev.emergency_cause,
               "ped_f": round((e._emergency_factor_breakdown.get(ev_id) or {}).get("pedestrian", 1), 3),
               "hazard": e._ped_hazards.get(ev_id),
               "nearest_ped": p.id if p else None, "ped_state": p.state if p else None,
               "gap": round(g, 3) if g is not None else None}
        rows.append(row)
        if g is not None and (best is None or g < best[0]):
            best = (g, len(rows) - 1)
    i = best[1]
    print(f"== {cfg}: min gap {best[0]:.3f} m at t={rows[i]['t']}  max stall {stall_max:.2f} s  "
          f"stops {stops}  vp {e.get_metrics()['safety']['vehicle_pedestrian_collisions']}")
    for r in rows[max(0, i - 90):i + 20:10]:
        print("   ", json.dumps(r))


for c in CONFIGS:
    run(c)
