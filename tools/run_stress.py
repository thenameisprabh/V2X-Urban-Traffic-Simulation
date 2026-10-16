#!/usr/bin/env python
"""
Stress test: high density, long run, every invariant checked.

    python tools/run_stress.py [vehicles] [pedestrians] [seconds] [seed] [--no-detector]

Reports tick cost, collisions, violations, and -- the part a snapshot
cannot show -- the longest continuous stall of any vehicle across the whole
run, and whether every stall that began also ended (no permanent deadlock).
"""

import contextlib
import io
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from src.road_network import RoadNetwork          # noqa: E402
from src.simulation_engine import SimulationEngine  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
VEH = int(args[0]) if len(args) > 0 else 120
PED = int(args[1]) if len(args) > 1 else 60
SECS = int(args[2]) if len(args) > 2 else 180
SEED = int(args[3]) if len(args) > 3 else 1234
NO_DET = "--no-detector" in sys.argv
DT = 1.0 / 60.0

random.seed(SEED)
with contextlib.redirect_stdout(io.StringIO()):
    rn = RoadNetwork()
    rn.load_from_json("data/maps/keskustori.json")
    e = SimulationEngine(rn)
    e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
    if NO_DET:
        e.pedestrian_conflict.observe = lambda engine: None
    longest = (0.0, None)
    still_stalled_at_end = []
    started = time.perf_counter()
    for _ in range(int(60 * SECS)):
        e.update(DT)
        for v in e.vehicles:
            if v.stall_time > longest[0]:
                longest = (v.stall_time, v.id)
    elapsed = time.perf_counter() - started
    for v in e.vehicles:
        if v.stall_time > 60.0:
            still_stalled_at_end.append((v.id, round(v.stall_time, 1)))

m = e.get_metrics()
s = m["safety"]
report = {
    "config": {"vehicles": VEH, "pedestrians": PED, "seconds": SECS, "seed": SEED,
               "pedestrian_detector": not NO_DET},
    "ms_per_tick": round(elapsed / (60 * SECS) * 1000, 2),
    "sustainable_hz": round(1.0 / (elapsed / (60 * SECS)), 1),
    "vehicles_at_end": len(e.vehicles),
    "collisions_vv": s["vehicle_vehicle_collisions"],
    "collisions_vp": s["vehicle_pedestrian_collisions"],
    "red_violations": s["signal_violations"],
    "stop_line_guard_holds": s["stop_line_guard"]["holds"],
    "near_misses": s["near_misses"],
    "min_separation_m": s["min_separation_m"],
    "longest_continuous_stall_s": round(longest[0], 1),
    "longest_stall_vehicle": longest[1],
    "vehicles_stalled_over_60s_at_end": still_stalled_at_end,
    "pedestrian_under_yields": m["pedestrians"]["conflicts"]["under_yields"],
}
print(json.dumps(report, indent=2))
