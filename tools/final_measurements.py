#!/usr/bin/env python
"""
Every figure quoted in the final report, re-measured on the final engine.

    python tools/final_measurements.py [pre_session_src_dir]

If a copy of the pre-session `src/` tree is given, the performance and
emergency rows are also measured on it, in a subprocess, for a direct A/B.
"""

import contextlib
import io
import json
import math
import os
import random
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
DT = 1.0 / 60.0

PROBE = r'''
import contextlib, io, json, math, random, sys, time
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
mode = sys.argv[1]
def build(v, p, seed):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork(); rn.load_from_json("data/maps/keskustori.json")
        e = SimulationEngine(rn); e.spawn_agents({"vehicles": v, "pedestrians": p})
    return e
out = {}
if mode == "perf":
    # Three repetitions, because a single figure is not reproducible on
    # this machine: the same code measured 14.2, 19.3 and 21.4 ms/tick in
    # different sessions. The spread is machine state (thermal, background
    # load), not the engine, so the report quotes the range and relies on
    # same-process A/B for any claim about what a change cost.
    reps = []
    for _ in range(3):
        e = build(70, 40, 1234)
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(300): e.update(1/60)
            t = time.perf_counter()
            for _ in range(1800): e.update(1/60)
            reps.append(round((time.perf_counter() - t) / 1800 * 1000, 3))
    out["ms_per_tick_70v40p"] = min(reps)
    out["ms_per_tick_70v40p_reps"] = reps
    e = build(120, 60, 1234)
    with contextlib.redirect_stdout(io.StringIO()):
        t = time.perf_counter()
        for _ in range(60 * 120): e.update(1/60)
        out["ms_per_tick_120v60p"] = round((time.perf_counter() - t) / 7200 * 1000, 3)
    m = e.get_metrics()["safety"]
    out["stress_120v60p_120s"] = {k: m[k] for k in ("vehicle_vehicle_collisions",
        "vehicle_pedestrian_collisions", "signal_violations", "near_misses", "min_separation_m")}
    out["stress_max_stall_s"] = round(max((v.stall_time for v in e.vehicles), default=0), 1)
elif mode == "emergency":
    rows = {}
    for seed in (1234, 4242, 777, 2026):
        e = build(40, 25, seed)
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(900): e.update(1/60)
            ev = e.spawn_emergency_response()["vehicle_id"]; t0 = e.time
            cleared = None; ms = 0.0; arrived = None
            for _ in range(60 * 180):
                e.update(1/60)
                mi = e.emergency_missions.get(ev)
                if mi and mi.state == "AT_SCENE" and arrived is None: arrived = e.time - t0
                v = next((x for x in e.vehicles if x.id == ev), None)
                if v is None: cleared = e.time - t0; break
                ms = max(ms, v.stall_time)
        s = e.get_metrics()["safety"]
        rows[seed] = {"arrived_s": round(arrived, 1) if arrived else None,
                      "cleared_s": round(cleared, 1) if cleared else None,
                      "max_ev_stall_s": round(ms, 1),
                      "VV": s["vehicle_vehicle_collisions"], "VP": s["vehicle_pedestrian_collisions"],
                      "red_violations": s["signal_violations"], "min_sep_m": s["min_separation_m"]}
    out = rows
print(json.dumps(out))
'''


def probe(src_root, mode):
    path = os.path.join(src_root, "_probe.py")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(PROBE)
    try:
        result = subprocess.run([sys.executable, "_probe.py", mode], cwd=src_root,
                                capture_output=True, text=True, timeout=3600)
        return json.loads(result.stdout.strip().splitlines()[-1])
    finally:
        os.remove(path)


def live(seed, vehicles=40, pedestrians=25, seconds=120):
    from src.road_network import RoadNetwork
    from src.simulation_engine import SimulationEngine
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork(); rn.load_from_json("data/maps/keskustori.json")
        e = SimulationEngine(rn)
        e.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
        last, jumps, lane_changes, repositions = {}, 0, 0, 0
        for _ in range(60 * seconds):
            lanes = {v.id: v.lane_id for v in e.vehicles}
            arcs = {v.id: v.turn_arc is not None for v in e.vehicles}
            released_before = e.turn_arc_stall_releases
            e.update(DT)
            released = e.turn_arc_stall_releases > released_before
            for v in e.vehicles:
                pos, _h = e._resolve_vehicle_pose(v)
                if pos is None:
                    continue
                if v.id in last:
                    lane_changes += lanes.get(v.id) != v.lane_id
                    if math.dist(pos, last[v.id]) > 4.0:
                        # A stalled vehicle whose turn arc was dropped this
                        # tick has been REPOSITIONED on purpose (see
                        # TURN_ARC_STALL_RELEASE_S) and is counted and
                        # bounded. Lumping it in with teleports reported a
                        # 0 that meant "no release happened in this run"
                        # rather than "nothing jumped", which is not what
                        # the field name claims.
                        if released and arcs.get(v.id) and v.turn_arc is None:
                            repositions += 1
                        else:
                            jumps += 1
                last[v.id] = pos
    m = e.get_metrics()
    return {
        "seed": seed,
        "signal_compliance": {k: m["safety"]["signal_compliance"][k] for k in (
            "red_light_violations", "committed_yellow_crossings", "yellow_crossings",
            "green_crossings", "stop_line_crossings", "valid_stops", "green_releases",
            "emergency_exceptions")},
        "stop_line_guard_holds": m["safety"]["stop_line_guard"]["holds"],
        "pedestrian_conflicts": {k: v for k, v in m["pedestrians"]["conflicts"].items()
                                 if k not in ("recent_conflicts", "model")},
        "collisions_vv": m["safety"]["vehicle_vehicle_collisions"],
        "collisions_vp": m["safety"]["vehicle_pedestrian_collisions"],
        "near_misses": m["safety"]["near_misses"],
        "min_separation_m": m["safety"]["min_separation_m"],
        "avg_speed_mps": m["vehicles"]["average_speed_mps"],
        "lane_changes": lane_changes,
        "rendered_jumps_over_4m": jumps,
        "arc_release_repositions_over_4m": repositions,
        "turn_arc_stall_releases": e.turn_arc_stall_releases,
        "turn_arc_stall_release_blocked_ticks":
            e.turn_arc_stall_release_blocked_ticks,
        "max_stall_s": round(max((v.stall_time for v in e.vehicles), default=0), 1),
    }


if __name__ == "__main__":
    pre = sys.argv[1] if len(sys.argv) > 1 else None
    report = {"live": [live(1234), live(4242)]}
    report["emergency_current"] = probe(ROOT, "emergency")
    report["perf_current"] = probe(ROOT, "perf")
    if pre:
        report["emergency_pre_session"] = probe(pre, "emergency")
        report["perf_pre_session"] = probe(pre, "perf")
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/final_measurements.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
