#!/usr/bin/env python
"""
Run the deterministic turning-vehicle / crossing-pedestrian scenarios.

    python tools/turning_pedestrian_scenario.py [case ...] [--secs=60]
                                                [--seed=2027] [--entry=on|off]
                                                [--out=f.json]

With no case named, every case in src/experiments/turning_pedestrian.py runs.
See that module for what each one is and why.

`--entry=off` neutralises the 2026-09-27 turning-aware pedestrian ENTRY check
(`_entry_path_poses`), restoring the straight-line projection a pedestrian used
to judge approaching vehicles with. That is the A/B for limitation 4 of the
2026-09-26 pass: run both and compare `min_body_gap_m`.

Every figure is read from engine state after the run. Nothing is scripted
after build().
"""
import contextlib
import io
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from src.road_network import RoadNetwork                       # noqa: E402
from src.simulation_engine import (SimulationEngine,           # noqa: E402
                                   PEDESTRIAN_ENTRY_SAMPLES)
from src.experiments import turning_pedestrian as tp           # noqa: E402


def straight_entry_poses(_vid, pos, heading, speed, step_s):
    """The pre-2026-09-27 entry projection: constant heading, constant speed."""
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    return [((pos[0] + cos_h * speed * i * step_s,
              pos[1] + sin_h * speed * i * step_s), heading)
            for i in range(PEDESTRIAN_ENTRY_SAMPLES + 1)]


def arg(name, default):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


SECS = float(arg("secs", 60))
SEED = int(arg("seed", tp.DEFAULT_SEED))
ENTRY = arg("entry", "on")
OUT = arg("out", None)
cases = [a for a in sys.argv[1:] if not a.startswith("--")] or list(tp.CASES)


def run(case):
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        engine = SimulationEngine(rn)
        if ENTRY == "off":
            # Pre-2026-09-27 behaviour: a pedestrian judges every vehicle as
            # continuing straight along its current heading.
            engine._entry_path_poses = straight_entry_poses
        subjects = tp.build(engine, case=case, seed=SEED)
        result = tp.measure(engine, subjects, seconds=SECS)
    result["entry_check"] = ENTRY
    return result


rows = [run(case) for case in cases]

hdr = (f"{'case':18s} {'yield?':7s} {'expect':7s} {'minfac':7s} {'gap m':7s} "
       f"{'turned':7s} {'crossed':9s} {'resumed':8s} {'vp':3s} {'uy':3s}")
print(hdr)
print("-" * len(hdr))
ok = True
for r in rows:
    expect = ("YES" if r["must_yield"] else
              "no" if r["must_not_yield"] else "either")
    got = "YES" if r["yielded_for_subject"] else "no"
    yield_ok = (r["yielded_for_subject"] if r["must_yield"]
                else (not r["yielded_for_subject"]) if r["must_not_yield"]
                else True)
    agree = (yield_ok
             and r["vehicle_pedestrian_collisions"] == 0
             and r["detector_under_yields"] == 0
             and (r["min_body_gap_m"] is None or r["min_body_gap_m"] > 0))
    ok = ok and agree
    print(f"{r['case']:18s} {got:7s} {expect:7s} "
          f"{r['min_factor_for_subject']:<7.3f} "
          f"{str(r['min_body_gap_m']):7s} "
          f"{str(r['committed_turn']):7s} "
          f"{len(r['subjects_completed'])}/{len(r['subjects_started_crossing']):<7d} "
          f"{r['resumed_after_clear_mps']:<8.2f} "
          f"{r['vehicle_pedestrian_collisions']:<3d} "
          f"{r['detector_under_yields']:<3d}"
          + ("" if agree else "   <-- MISMATCH"))
print()
print("all cases behaved as specified:", ok)
if OUT:
    with open(OUT, "w") as fh:
        json.dump({"config": {"secs": SECS, "seed": SEED, "entry": ENTRY},
                   "rows": rows, "all_ok": ok}, fh, indent=1)
sys.exit(0 if ok else 1)
