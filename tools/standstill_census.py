#!/usr/bin/env python
"""
How long vehicles really stand still, measured from POSITIONS (2026-11-16).

    python tools/standstill_census.py [--engine=current|<attic dir>] [--seed=1234]
        [--vehicles=70] [--pedestrians=40] [--seconds=180] [--out=file.json]

The engine's own `stall_time` is not comparable across this pass: before it,
the deadlock arbitration granted queued vehicles a creep and reset their
stall clocks, so a car inching 4 m in a minute never showed a long stall.
This tool does not read `stall_time`. A vehicle is "standing" while it has
moved less than MOVE_M (1.0 m, along its own track) since it last did;
reported: the longest such spell, the distribution, the share of
vehicle-time spent in spells over 30 / 60 s, and vehicles still in a spell
over 60 s at the end. Same population call as tools/run_stress.py.
"""
import contextlib
import io
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import tools.realism_metrics as rm  # noqa: E402

MOVE_M = 1.0


def main():
    which = rm.arg("engine", "current")
    seed = int(rm.arg("seed", "1234"))
    nveh = int(rm.arg("vehicles", "70"))
    nped = int(rm.arg("pedestrians", "40"))
    secs = float(rm.arg("seconds", "180"))
    se, rn = rm.load_engine(which)
    random.seed(seed)
    eng = rm.make(se, rn)
    with contextlib.redirect_stdout(io.StringIO()):
        eng.spawn_agents({"vehicles": nveh, "pedestrians": nped})
    anchor = {}      # vid -> (pos, since)
    spells = []
    longest = (0.0, None, None)
    t = 0.0
    travelled = 0.0
    last = {}
    while t < secs:
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(rm.DT)
        t += rm.DT
        alive = set()
        for v in eng.vehicles:
            alive.add(v.id)
            pos = eng._resolve_vehicle_pose(v)[0]
            if pos is None:
                continue
            if v.id in last:
                step = math.dist(pos, last[v.id])
                if step < 5.0:
                    travelled += step
            last[v.id] = pos
            a = anchor.get(v.id)
            if a is None:
                anchor[v.id] = (pos, t)
                continue
            if math.dist(pos, a[0]) >= MOVE_M:
                spells.append(t - a[1])
                anchor[v.id] = (pos, t)
            elif t - a[1] > longest[0]:
                longest = (t - a[1], v.id, v.lane_id)
        for vid in list(anchor):
            if vid not in alive:
                anchor.pop(vid)
                last.pop(vid, None)
    open_spells = sorted(((round(t - a[1], 1), vid) for vid, a in anchor.items()),
                         reverse=True)
    all_spells = spells + [s for s, _ in open_spells]
    total = nveh * secs
    out = {
        "engine": which, "seed": seed, "vehicles": nveh, "pedestrians": nped,
        "seconds": secs,
        "longest_standstill_s": round(longest[0], 1),
        "longest_standstill_vehicle": longest[1], "longest_standstill_lane": longest[2],
        "spells_over_30s": sum(1 for s in all_spells if s > 30.0),
        "spells_over_60s": sum(1 for s in all_spells if s > 60.0),
        "vehicle_time_share_in_spells_over_30s": round(
            sum(s for s in all_spells if s > 30.0) / total, 4),
        "standing_over_60s_at_end": [x for x in open_spells if x[0] > 60.0],
        "vehicle_km": round(travelled / 1000.0, 2),
        "mean_speed_mps": round(travelled / total, 3),
        "vv_collisions": eng.collision_count_vehicle_vehicle,
        "vp_collisions": eng.collision_count_vehicle_pedestrian,
        "near_misses": eng.near_miss_count,
        "red_light_violations": eng.signal_compliance.summary()["red_light_violations"],
        "ped_under_yields": eng.pedestrian_conflict.summary().get("under_yields"),
        "engine_longest_stall_time_s": round(max((v.stall_time for v in eng.vehicles),
                                                 default=0.0), 1),
    }
    txt = json.dumps(out, indent=1)
    o = rm.arg("out")
    if o:
        os.makedirs(os.path.dirname(o) or ".", exist_ok=True)
        with open(o, "w", encoding="utf-8") as f:
            f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
