#!/usr/bin/env python
"""
Same-process A/B: the pre-K1 engine against the current one, identical seed,
identical population, identical timestep.

    python tools/k1_ab_compare.py [vehicles] [pedestrians] [seconds] [seed] [out.json]

The baseline engine is the byte-for-byte copy kept in
attic/pre_k1_2026_09_25/simulation_engine.py. It is loaded as a sibling
package (a temporary copy of src/ with only that one file swapped), so both
engines share every other module and differ ONLY in the engine file. Runs
are sequential in one process (tick cost across processes is not
reproducible on this machine), each from `random.seed(seed)`.

Every figure is read from the engine's own independent detectors and the
collision metrics; nothing here is inferred.
"""
import contextlib
import importlib
import io
import json
import os
import random
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
VEH = int(args[0]) if len(args) > 0 else 70
PED = int(args[1]) if len(args) > 1 else 40
SECS = float(args[2]) if len(args) > 2 else 180
SEED = int(args[3]) if len(args) > 3 else 1234
OUT = args[4] if len(args) > 4 else None
ONLY = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), None)
DT = 1.0 / 60.0
# --base=<attic subdirectory> picks the baseline; default is the pre-K1 engine.
# --base=pre_2026_09_26 compares against the accepted K1 baseline instead.
BASE_DIR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--base=")),
                "pre_k1_2026_09_25")
BASELINE_FILE = os.path.join(ROOT, "attic", BASE_DIR, "simulation_engine.py")


def load_engines():
    tmp = tempfile.mkdtemp(prefix="k1ab_")
    pkg = os.path.join(tmp, "srcbase")
    shutil.copytree(os.path.join(ROOT, "src"), pkg,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(BASELINE_FILE, os.path.join(pkg, "simulation_engine.py"))
    sys.path.insert(0, tmp)
    base = importlib.import_module("srcbase.simulation_engine")
    base_rn = importlib.import_module("srcbase.road_network")
    cur = importlib.import_module("src.simulation_engine")
    cur_rn = importlib.import_module("src.road_network")
    return {"before": (base, base_rn), "after": (cur, cur_rn)}


def run(label, engine_mod, rn_mod):
    random.seed(SEED)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = rn_mod.RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = engine_mod.SimulationEngine(rn)
        e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
        longest = (0.0, None)
        speed_sum, speed_n = 0.0, 0
        started = time.perf_counter()
        for _ in range(int(SECS / DT)):
            e.update(DT)
            for v in e.vehicles:
                if v.stall_time > longest[0]:
                    longest = (v.stall_time, v.id)
                speed_sum += e._vehicle_speed_mps(v)
                speed_n += 1
        elapsed = time.perf_counter() - started
    m = e.get_metrics()
    s = m["safety"]
    c = m["pedestrians"]["conflicts"]
    return {
        "engine": label,
        "ms_per_tick": round(elapsed / (SECS / DT) * 1000, 2),
        "collisions_vv": s["vehicle_vehicle_collisions"],
        "collisions_vp": s["vehicle_pedestrian_collisions"],
        "red_light_violations": s["signal_compliance"]["red_light_violations"],
        "near_misses": s["near_misses"],
        "min_separation_m": s["min_separation_m"],
        "under_yields": c["under_yields"],
        # Conflicts only on a turn not yet committed, against a pedestrian not
        # on a crossing -- reported separately, see pedestrian_conflict.py.
        "under_yields_uncommitted_turn": c["under_yields_uncommitted_turn"],
        # Must be 0 for any figure here to mean anything.
        "observation_errors": c["observation_errors"],
        "worst_unyielded_gap_m": c["worst_unyielded_gap_m"],
        "over_yields": c["over_yields"],
        "over_yields_hard": c["over_yields_hard"],
        # The 2026-09-27 definition change, reported both ways so the figures
        # stay comparable with every earlier pass. `*_straight_model` is the
        # pre-2026-09-27 number exactly (uncommitted vehicles projected
        # straight on past their stop line); `over_yields` is the same traffic
        # measured against the route each vehicle will actually drive. See
        # src/safety/pedestrian_conflict.py.
        "over_yields_straight_model": c["over_yields_straight_model"],
        "over_yields_hard_straight_model": c["over_yields_hard_straight_model"],
        "turn_model_reclassified": c["turn_model_reclassified"],
        "early_anticipation": c["early_anticipation"],
        "justified_yields": c["justified_yields"],
        "anticipatory_yields": c["anticipatory_yields"],
        "held_yields": c["held_yields"],
        "not_yet_reacting": c["not_yet_reacting"],
        "distinct_encounters": c["distinct_encounters"],
        "resolved_encounters": c["resolved_encounters"],
        "yield_precision": c["yield_precision"],
        "mean_vehicle_speed_mps": round(speed_sum / max(1, speed_n), 3),
        "longest_stall_s": round(longest[0], 1),
        "longest_stall_vehicle": longest[1],
        "progress_violations_total": getattr(e, "_progress_violations_total", None),
    }


engines = load_engines()
results = []
for label in ("before", "after"):
    if ONLY and ONLY != label:
        continue
    mod, rn_mod = engines[label]
    r = run(label, mod, rn_mod)
    results.append(r)
    print(json.dumps(r), flush=True)

report = {"config": {"vehicles": VEH, "pedestrians": PED, "seconds": SECS,
                     "seed": SEED, "dt": DT, "baseline": BASE_DIR}, "runs": results}
if OUT:
    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=1)
