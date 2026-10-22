#!/usr/bin/env python
"""
Classify every near-miss episode the engine counts (footprint gap < 1.0 m,
SimulationEngine._update_collision_metrics) by what the two parties were
doing at that tick.

    python tools/near_miss_census.py --seed=7 --seconds=300 [--engine=current|<attic dir>]

Categories (first match): involves an emergency vehicle; a party in an
emergency-yield / lateral manoeuvre / laterally offset; vehicle-pedestrian;
a party on a turn arc; both stationary; same lane (following); other.
"""
import collections
import contextlib
import io
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import tools.realism_metrics as rm  # noqa: E402


def main():
    seed = int(rm.arg("seed", "7"))
    secs = float(rm.arg("seconds", "300"))
    se, rn = rm.load_engine(rm.arg("engine", "current"))
    eng = rm.make(se, rn)
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        eng.set_population(vehicles=70, pedestrians=40)
    dispatch = [float(x) for x in rm.arg("dispatch", "120").split(",") if x]
    prev = set()
    cats = collections.Counter()
    samples = collections.defaultdict(list)
    t = 0.0
    while t < secs:
        if dispatch and t >= dispatch[0]:
            dispatch.pop(0)
            with contextlib.redirect_stdout(io.StringIO()):
                eng.spawn_emergency_response(None)
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(rm.DT)
        t += rm.DT
        cur = {k for k, v in eng._pair_severity.items() if v == 'near_miss'}
        new = cur - prev
        prev = cur
        if not new:
            continue
        by = {v.id: v for v in eng.vehicles}
        for (ka, kb) in new:
            parts = [by.get(k[1]) if k[0] == 'V' else None for k in (ka, kb)]
            vs = [p for p in parts if p is not None]
            def lat(v):
                return abs(getattr(v, 'lateral_offset', 0.0) or 0.0) > 0.05 or getattr(v, 'lateral_maneuver', None)
            if any(v.type == 'emergency' for v in vs):
                c = 'emergency_vehicle'
            elif any(getattr(v, 'emergency_yield', None) or lat(v) for v in vs):
                c = 'yield_or_lateral'
            elif ka[0] == 'P' or kb[0] == 'P':
                c = 'vehicle_pedestrian'
            elif any(v.turn_arc is not None for v in vs):
                c = 'turn_arc'
            elif all(abs(eng._vehicle_speed_mps(v)) < 0.3 for v in vs):
                c = 'both_stationary'
            elif len(vs) == 2 and vs[0].lane_id == vs[1].lane_id:
                c = 'same_lane'
            else:
                c = 'other'
            cats[c] += 1
            if len(samples[c]) < 6:
                samples[c].append({"t": round(t, 2), "pair": [ka[1], kb[1]],
                                   "types": [v.type for v in vs],
                                   "lanes": [v.lane_id for v in vs],
                                   "speeds": [round(eng._vehicle_speed_mps(v), 2) for v in vs],
                                   "arcs": [v.turn_arc is not None for v in vs]})
    out = {"seed": seed, "seconds": secs, "engine_near_misses": eng.near_miss_count,
           "categories": dict(cats), "samples": samples}
    print(json.dumps(out, indent=1, default=str))
    o = rm.arg("out")
    if o:
        with open(o, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
