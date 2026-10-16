#!/usr/bin/env python
"""
Explain the longest stall of a run: which vehicle, where, and what holds it.

    python tools/diag_long_stall_trace.py VEH PED SECONDS SEED [--threshold=60] [--no-turn]

Runs the current engine (optionally with the K1 predicted-turn projection
switched off: --no-turn). Whenever any vehicle's engine stall_time first
crosses the threshold, and every 20 s after, prints that vehicle's state:
lane / position / arc, the factors the engine applied this tick (captured
from _record_v2x_responses: eva, ica, pedestrian, signal), the K1 hazard
record, its recorded blockers and theirs (the wait-for chain, 4 deep), its
gate holds, and the nearest pedestrians with state and gap. Read-only.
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

from src.road_network import RoadNetwork            # noqa: E402
from src.simulation_engine import SimulationEngine  # noqa: E402

a = [x for x in sys.argv[1:] if not x.startswith("--")]
VEH, PED, SECS, SEED = int(a[0]), int(a[1]), float(a[2]), int(a[3])
THR = float(next((x.split("=")[1] for x in sys.argv if x.startswith("--threshold=")), 60))
NO_TURN = "--no-turn" in sys.argv
DT = 1.0 / 60.0

random.seed(SEED)
with contextlib.redirect_stdout(io.StringIO()):
    rn = RoadNetwork()
    rn.load_from_json("data/maps/keskustori.json")
    e = SimulationEngine(rn)
    e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
if NO_TURN:
    e._predicted_turn_path = lambda *x, **k: None
applied = {}
orig = e._record_v2x_responses


def wrap(vehicle, sb, eva, src, ica, ped, sig=1.0):
    applied[vehicle.id] = {"eva": round(eva, 3), "ica": round(ica, 3),
                           "ped": round(ped, 3), "signal": round(sig, 3)}
    return orig(vehicle, sb, eva, src, ica, ped, sig)


e._record_v2x_responses = wrap


def describe(v):
    pos, h = e._resolve_vehicle_pose(v)
    L, W = e._vehicle_dimensions(v)
    peds = []
    for p in e.pedestrians:
        pp, _ = e._pedestrian_world_pos(p)
        peds.append((round(e._point_rect_gap(pp, pos, h, L, W) - 0.3, 2), p.id, p.state,
                     p.crosswalk_id, round(p.cross_progress, 3) if p.state == "CROSSING" else None))
    peds.sort()
    chain, cur, seen = [], v.id, set()
    for _ in range(4):
        b = e._blocking_sources.get(cur)
        if not b or cur in seen:
            break
        seen.add(cur)
        chain.append({cur: {k: round(g, 2) for k, g in b.items()}})
        cur = min(b, key=b.get)
    return {"t": round(e.time, 2), "vehicle": v.id, "type": v.type, "lane": v.lane_id,
            "pos_t": round(v.position, 5), "xy": [round(pos[0], 1), round(pos[1], 1)],
            "arc": v.turn_arc is not None, "speed": round(e._vehicle_speed_mps(v), 3),
            "stall_s": round(v.stall_time, 1), "applied": applied.get(v.id),
            "hazard": e._ped_hazards.get(v.id), "upcoming_stop": rn.get_upcoming_stop(v.lane_id, v.position),
            "gate_hold": e._gate_holds.get(v.id), "exit_hold": e._exit_block_holds.get(v.id),
            "crossing_gate_hold": e._crossing_gate_holds.get(v.id),
            "wait_for_chain": chain, "nearest_peds": peds[:4]}


reported = {}
while e.time < SECS:
    applied.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        e.update(DT)
    for v in e.vehicles:
        if v.stall_time >= THR:
            last = reported.get(v.id)
            if last is None or v.stall_time - last >= 20.0:
                reported[v.id] = v.stall_time
                print(json.dumps(describe(v)), flush=True)
m = e.get_metrics()
print("END", json.dumps({"vv": m["safety"]["vehicle_vehicle_collisions"],
                         "vp": m["safety"]["vehicle_pedestrian_collisions"],
                         "no_turn": NO_TURN}))
