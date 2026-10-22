#!/usr/bin/env python
"""
Trace an ambulance dispatched into live traffic (same setup as
tools/realism_health.py): each sample prints its lane, speed, driving state
and binding factor, corridor offset, and every vehicle within 40 m with its
yield strategy / lateral offset.

    python tools/ev_live_trace.py --seed=7 --dispatch=60 --seconds=110 [--every=0.5]
        [--engine=current|<attic dir>] [--from=70]
"""
import contextlib
import io
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import tools.realism_metrics as rm  # noqa: E402

seed = int(rm.arg("seed", "7"))
disp = float(rm.arg("dispatch", "60"))
secs = float(rm.arg("seconds", "110"))
every = float(rm.arg("every", "0.5"))
start_print = float(rm.arg("from", str(disp)))
se, rn = rm.load_engine(rm.arg("engine", "current"))
eng = rm.make(se, rn)
random.seed(seed)
with contextlib.redirect_stdout(io.StringIO()):
    eng.set_population(vehicles=int(rm.arg("vehicles", "70")), pedestrians=int(rm.arg("pedestrians", "40")))
t = 0.0
ev = None
nxt = start_print
while t < secs:
    if ev is None and t >= disp:
        before = {v.id for v in eng.vehicles}
        with contextlib.redirect_stdout(io.StringIO()):
            eng.spawn_emergency_response(None)
        ev = next((v for v in eng.vehicles if v.id not in before), None)
        print("dispatched", ev.id if ev else None, ev.lane_id if ev else None)
    with contextlib.redirect_stdout(io.StringIO()):
        eng.update(rm.DT)
    t += rm.DT
    if ev is None or t + 1e-9 < nxt:
        continue
    nxt += every
    if ev not in eng.vehicles:
        print(f"{t:7.2f} EV gone")
        break
    L = rm.lane_len(eng, ev.lane_id)
    p, h = eng._resolve_vehicle_pose(ev)
    bd = eng._emergency_factor_breakdown.get(ev.id, {})
    up = eng._get_upcoming_signal(ev)
    sig = ""
    if up:
        g = eng.road_network.get_lane_group(ev.lane_id, up[0])
        sig = f"{up[0][13:]}:{eng.intersection_manager.get_signal_state(up[0], g)}@{up[2]:.0f}m"
    print(f"{t:7.2f} {ev.lane_id} s={ev.position*L:6.1f} v={eng._vehicle_speed_mps(ev):5.2f} "
          f"{(ev.emergency_state or '')[10:]}/{ev.emergency_cause} lat={ev.lateral_offset:+.2f}->{ev.corridor_target:+.2f} "
          f"arc={'Y' if ev.turn_arc else '-'} {sig} f={ {k: round(v, 2) for k, v in bd.items() if v < 0.999} } "
          f"blk={ {k: round(v, 2) for k, v in (eng._blocking_sources.get(ev.id) or {}).items()} }")
    near = []
    for v in eng.vehicles:
        if v is ev:
            continue
        q, _ = eng._resolve_vehicle_pose(v)
        d = math.dist(p, q)
        if d < 40:
            ys = (v.emergency_yield or {}).get("strategy") if getattr(v, "emergency_yield", None) else None
            near.append(f"{v.id[-4:]}:{v.lane_id[5:]}:{d:4.1f}m:{eng._vehicle_speed_mps(v):4.1f}:"
                        f"{v.lateral_offset:+.2f}:{(ys or '-')[:6]}")
    print("          " + " ".join(near))
