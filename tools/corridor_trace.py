#!/usr/bin/env python
"""
Second-by-second trace of the emergency corridor scenario built by
tools/realism_metrics.py (queue at a red / moving traffic): the ambulance's
speed, binding factor, lateral offset and corridor target, the signal, and
every queued vehicle's lateral offset, yield strategy and indicator.

    python tools/corridor_trace.py [queue|moving] [seconds] [--every=1.0]
"""
import contextlib
import io
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import tools.realism_metrics as rm  # noqa: E402

kind = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else 'queue'
secs = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else 40.0
every = float(rm.arg('every', '1.0'))
se, rn = rm.load_engine(rm.arg('engine', 'current'))

# Build exactly as run_emergency does, but step manually.
eng = rm.make(se, rn)
EW = "lane_main_ew_1"
L = rm.lane_len(eng, EW)
stop_m = dict(eng.road_network.lane_stops[EW])["intersection_main"] * L
if kind == 'queue':
    for i in range(8):
        rm.place(se, eng, f"q{i}", EW, stop_m - 2.5 - 2.25 - 0.1 - i * 9.6, 0.0)
    amb = rm.place(se, eng, "amb", EW, 150.0, 13.9, "emergency")
else:
    for i in range(6):
        c = rm.place(se, eng, f"m{i}", EW, 150.0 + i * 22.0, 8.0)
        c.base_speed = 8.0 / L
    amb = rm.place(se, eng, "amb", EW, 90.0, 13.9, "emergency")
for i, m in enumerate((640.0, 700.0, 770.0)):
    rm.place(se, eng, f"o{i}", "lane_main_ew_2", m, 11.0)
for i, m in enumerate((250.0, 300.0)):
    rm.place(se, eng, f"x{i}", "lane_main_ns_1", m, 11.0)

t = 0.0
next_print = 0.0
while t < secs:
    with contextlib.redirect_stdout(io.StringIO()):
        eng.update(rm.DT)
    t += rm.DT
    if t + 1e-9 < next_print:
        continue
    next_print += every
    if amb not in eng.vehicles:
        print(f"{t:6.2f} ambulance gone")
        break
    sig = eng.intersection_manager.get_signal_state("intersection_main", "EW")
    pre = eng.intersection_manager.preemption_info("intersection_main").get("state")
    a_len = rm.lane_len(eng, amb.lane_id)
    bd = eng._emergency_factor_breakdown.get(amb.id, {})
    cb = getattr(eng, "_corridor_bounds", {}).get(amb.id)
    print(f"{t:6.2f} EW={sig:6s} pre={pre:10s} amb {amb.lane_id[-6:]} s={amb.position*a_len:7.2f} "
          f"v={eng._vehicle_speed_mps(amb):5.2f} lat={getattr(amb,'lateral_offset',0):+.2f}"
          f"->{getattr(amb,'corridor_target',0):+.2f} st={amb.emergency_state} "
          f"cause={amb.emergency_cause} ind={getattr(amb,'indicator',None)} cb={cb} "
          f"f={ {k: round(v, 2) for k, v in bd.items() if v < 0.999} }")
    row = []
    for v in sorted(eng.vehicles, key=lambda x: x.id):
        if v.id[0] not in "qmo":
            continue
        ys = getattr(v, "emergency_yield", None) or {}
        vl = rm.lane_len(eng, v.lane_id)
        row.append(f"{v.id}:{v.position*vl:6.1f}/{eng._vehicle_speed_mps(v):4.1f}/"
                   f"{getattr(v,'lateral_offset',0):+.2f}/{(ys.get('strategy') or '-')[:4]}/"
                   f"{(getattr(v,'indicator',None) or '-')[0]}")
    print("        " + " ".join(row))
