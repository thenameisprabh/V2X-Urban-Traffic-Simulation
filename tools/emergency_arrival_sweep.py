#!/usr/bin/env python
"""
Does the ambulance actually GET there? A deterministic sweep, both engines.

    python tools/emergency_arrival_sweep.py [--veh=70] [--ped=40] [--seeds=...]
                                            [--targets=all|primary|a,b,c]
                                            [--secs=260] [--out=f.json]

Why this exists
---------------
Limitation 8 of the 2026-09-26 pass: one browser run where the ambulance
mission "cleared" on the EMERGENCY_MAX_MISSION_S ceiling having never
arrived, with 0 server errors, not reproduced in later runs, not diagnosed.

The brief for this pass says not to dismiss it as browser flakiness and to
try to reproduce it systematically. It is reproducible, and it has nothing
to do with the browser:

  * `spawn_emergency_response` places the ambulance on a lane that APPROACHES
    the target junction, and
  * until 2026-09-27 nothing steered it after that. At every junction it
    picked straight/left/right from `_select_outgoing_lane`, a hash of its
    own id and the junction's -- the same rule as every other car, with no
    reference to the mission target.

So an ambulance arrived when that fixed walk happened to pass within
EMERGENCY_ARRIVAL_RADIUS_M of the target. On a short approach it did; where
an intermediate junction lay between the spawn point and the target, the hash
could turn it off, and then it never came back. Same seed, same result --
deterministic, which is why it reproduces here and why it looked random
across live runs that differ in which vehicle id the ambulance gets.

This sweep dispatches one ambulance per (seed, target), runs the mission to
its own end, and records the outcome from the mission record:

    arrived   reached the target and cleared
    timeout   hit the mission ceiling having never arrived  <-- the defect
    lost      left the simulation before arriving

`--route=off` disables `_emergency_guided_movement`, which is the pre-pass
behaviour, so the two columns are the same engine with one function
neutralised. Nothing else differs.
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

from src.road_network import RoadNetwork                  # noqa: E402
from src.simulation_engine import SimulationEngine        # noqa: E402


def arg(name, default):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


VEH = int(arg("veh", 70))
PED = int(arg("ped", 40))
SECS = float(arg("secs", 260))
WARMUP_S = float(arg("warmup", 15))
OUT = arg("out", None)
SEEDS = [int(s) for s in arg("seeds", "1,2,3,7,11,42,99,1234,2024,2026").split(",")]
DT = 1.0 / 60.0


def run(seed, target, guided):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = SimulationEngine(rn)
        if not guided:
            e._emergency_guided_movement = lambda *a, **k: None
        e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
        for _ in range(int(WARMUP_S / DT)):
            e.update(DT)
        dispatch = e.spawn_emergency_response(location=target)
        if dispatch.get("status") != "ok":
            return {"seed": seed, "target": target, "error": dispatch}
        for _ in range(int(SECS / DT)):
            e.update(DT)
            if not e.emergency_missions:
                break
        m = e.get_metrics()["safety"]
        hist = [h for h in e.emergency_status()["history"]]
        rec = hist[-1] if hist else {}
    return {
        "seed": seed, "target": target,
        "spawn_lane": dispatch.get("lane_id"),
        "outcome": rec.get("outcome"),
        "arrived": rec.get("arrived"),
        "dispatch_to_arrival_s": rec.get("dispatch_to_arrival_s"),
        "closest_distance_m": rec.get("closest_distance_m"),
        "max_no_progress_s": rec.get("max_no_progress_s"),
        "watchdog_trips": rec.get("watchdog_trips"),
        "preempted": rec.get("preempted_intersections"),
        "vv_collisions": m["vehicle_vehicle_collisions"],
        "vp_collisions": m["vehicle_pedestrian_collisions"],
        "red_light_violations": m["signal_compliance"]["red_light_violations"],
        "emergency_exceptions": m["signal_compliance"]["emergency_exceptions"],
    }


with contextlib.redirect_stdout(io.StringIO()):
    _rn = RoadNetwork()
    _rn.load_from_json("data/maps/keskustori.json")
    ALL_TARGETS = [loc["id"] for loc in _rn.list_locations()]

spec = arg("targets", "all")
if spec == "all":
    targets = ALL_TARGETS
elif spec == "primary":
    targets = [None]
else:
    targets = spec.split(",")

modes = arg("route", "both")
modes = ["off", "on"] if modes == "both" else [modes]

results = {}
for mode in modes:
    rows = []
    for seed in SEEDS:
        for target in targets:
            rows.append(run(seed, target, mode == "on"))
            r = rows[-1]
            print(f"[route={mode}] seed={seed:5d} target={str(target):24s} "
                  f"outcome={str(r.get('outcome')):8s} "
                  f"arrival={str(r.get('dispatch_to_arrival_s')):7s} "
                  f"closest={str(r.get('closest_distance_m')):7s} "
                  f"watchdog={r.get('watchdog_trips')}")
    results[mode] = rows

summary = {}
for mode, rows in results.items():
    n = len(rows)
    arrived = sum(1 for r in rows if r.get("outcome") == "arrived")
    times = [r["dispatch_to_arrival_s"] for r in rows
             if r.get("dispatch_to_arrival_s") is not None]
    summary[mode] = {
        "missions": n,
        "arrived": arrived,
        "timeout": sum(1 for r in rows if r.get("outcome") == "timeout"),
        "lost": sum(1 for r in rows if r.get("outcome") == "lost"),
        "arrival_rate": round(arrived / n, 4) if n else None,
        "mean_dispatch_to_arrival_s": (round(sum(times) / len(times), 2)
                                       if times else None),
        "max_dispatch_to_arrival_s": (round(max(times), 2) if times else None),
        "watchdog_trips": sum(r.get("watchdog_trips") or 0 for r in rows),
        "vv_collisions": sum(r.get("vv_collisions") or 0 for r in rows),
        "vp_collisions": sum(r.get("vp_collisions") or 0 for r in rows),
        "red_light_violations": sum(r.get("red_light_violations") or 0
                                    for r in rows),
        "emergency_exceptions": sum(r.get("emergency_exceptions") or 0
                                    for r in rows),
        "non_arrivals": [
            {"seed": r["seed"], "target": r["target"],
             "spawn_lane": r.get("spawn_lane"),
             "closest_distance_m": r.get("closest_distance_m"),
             "max_no_progress_s": r.get("max_no_progress_s")}
            for r in rows if r.get("outcome") != "arrived"],
    }

report = {"config": {"vehicles": VEH, "pedestrians": PED, "seconds": SECS,
                     "warmup_s": WARMUP_S, "seeds": SEEDS,
                     "targets": [str(t) for t in targets]},
          "summary": summary, "rows": results}
print()
print(json.dumps(summary, indent=1))
if OUT:
    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=1)
