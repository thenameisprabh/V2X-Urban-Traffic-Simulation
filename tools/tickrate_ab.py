#!/usr/bin/env python
"""
Same-process tick-cost A/B: pre-change engine vs current engine.

    python tools/tickrate_ab.py [vehicles] [pedestrians] [rounds]

Absolute ms/tick is not reproducible across sessions on this machine, so
the two engines are timed in ONE process, alternating (before, after,
before, after, ...) to spread any drift over both. Each timing: seed 1234,
10 s warm-up, then 30 s of simulated time at 60 Hz, pedestrian detector on
(as the live server runs it).
"""
import contextlib
import importlib
import io
import json
import os
import random
import shutil
import statistics
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
a = [x for x in sys.argv[1:] if not x.startswith("--")]
VEH = int(a[0]) if len(a) > 0 else 70
PED = int(a[1]) if len(a) > 1 else 40
ROUNDS = int(a[2]) if len(a) > 2 else 3
DT = 1.0 / 60.0

tmp = tempfile.mkdtemp(prefix="tickab_")
shutil.copytree(os.path.join(ROOT, "src"), os.path.join(tmp, "srcbase"),
                ignore=shutil.ignore_patterns("__pycache__"))
BASE_DIR = next((x.split("=", 1)[1] for x in sys.argv if x.startswith("--base=")),
                "pre_k1_2026_09_25")
shutil.copy(os.path.join(ROOT, "attic", BASE_DIR, "simulation_engine.py"),
            os.path.join(tmp, "srcbase", "simulation_engine.py"))
sys.path.insert(0, tmp)
engines = {"before": (importlib.import_module("srcbase.simulation_engine"),
                      importlib.import_module("srcbase.road_network")),
           "after": (importlib.import_module("src.simulation_engine"),
                     importlib.import_module("src.road_network"))}


def time_one(mod, rn_mod):
    random.seed(1234)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = rn_mod.RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = mod.SimulationEngine(rn)
        e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
        for _ in range(int(10 / DT)):
            e.update(DT)
        t0 = time.perf_counter()
        for _ in range(int(30 / DT)):
            e.update(DT)
        return (time.perf_counter() - t0) / (30 / DT) * 1000.0


res = {"before": [], "after": []}
for _ in range(ROUNDS):
    for label in ("before", "after"):
        res[label].append(time_one(*engines[label]))
out = {"config": [VEH, PED, ROUNDS], "baseline": BASE_DIR}
for label, xs in res.items():
    out[label] = {"ms_per_tick": [round(x, 2) for x in xs],
                  "median_ms": round(statistics.median(xs), 2),
                  "median_hz": round(1000.0 / statistics.median(xs), 1)}
out["after_over_before"] = round(out["after"]["median_ms"] / out["before"]["median_ms"], 3)
print(json.dumps(out))
