#!/usr/bin/env python
"""
Where and why vehicles are stalled: run a seed (same setup as
tools/realism_health.py) and print, every `--every` seconds after `--from`,
each vehicle stalled longer than `--min` s with its lane, position, arc,
lateral offset, yield state and named blockers.

    python tools/stall_census.py --seed=5 --seconds=420 --from=300 --every=30 --min=30
"""
import contextlib
import io
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import tools.realism_metrics as rm  # noqa: E402

seed = int(rm.arg("seed", "5"))
secs = float(rm.arg("seconds", "420"))
t_from = float(rm.arg("from", "300"))
every = float(rm.arg("every", "30"))
min_s = float(rm.arg("min", "30"))
dispatch = [float(x) for x in rm.arg("dispatch", "120,360").split(",") if x]
se, rn = rm.load_engine(rm.arg("engine", "current"))
eng = rm.make(se, rn)
random.seed(seed)
with contextlib.redirect_stdout(io.StringIO()):
    eng.set_population(vehicles=70, pedestrians=40)
nxt = t_from
while eng.time < secs:
    if dispatch and eng.time >= dispatch[0]:
        dispatch.pop(0)
        with contextlib.redirect_stdout(io.StringIO()):
            r = eng.spawn_emergency_response(None)
        print(f"{eng.time:7.2f} dispatched {r.get('vehicle_id')} on {r.get('lane_id')}", flush=True)
    with contextlib.redirect_stdout(io.StringIO()):
        eng.update(rm.DT)
    if eng.time < nxt:
        continue
    nxt += every
    stalled = sorted((v for v in eng.vehicles if v.stall_time >= min_s), key=lambda v: -v.stall_time)
    print(f"--- t={eng.time:.1f}  stalled>={min_s}s: {len(stalled)}", flush=True)
    for v in stalled[:25]:
        L = rm.lane_len(eng, v.lane_id)
        p, _h = eng._resolve_vehicle_pose(v)
        ys = (v.emergency_yield or {}) if getattr(v, "emergency_yield", None) else {}
        print(f"  {v.id} {v.type[:3]} {v.lane_id} s={v.position*L:6.1f} pos={[round(c,1) for c in p]} "
              f"stall={v.stall_time:5.1f} arc={(v.turn_arc or {}).get('turn') if v.turn_arc else '-'} "
              f"rec={'Y' if v.turn_arc is not None and getattr(v, 'arc_stall_recovery', None) is v.turn_arc else '-'} "
              f"lat={v.lateral_offset:+.2f} man={(v.lateral_maneuver or {}).get('kind')} "
              f"yield={ys.get('strategy')}/{ys.get('relation')} ind={v.indicator} "
              f"pf={round(eng._last_pedestrian_factors.get(v.id, 1), 2)} ff={round(eng._last_following_factors.get(v.id, 1), 2)} "
              f"blk={ {k: round(x, 2) for k, x in (eng._blocking_sources.get(v.id) or {}).items()} }", flush=True)
