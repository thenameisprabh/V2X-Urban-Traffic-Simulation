"""
Signal phasing and red-light compliance, measured independently of the
engine's own metrics.

    python tools/verify_signal_phasing.py [seconds] [vehicles] [pedestrians] [seed]

Why independent: /api/metrics safety.signal_violations is a constant 0 by
design (see SimulationEngine.get_metrics) -- the engine asserts compliance
structurally rather than detecting it. This tool detects it: every tick,
for every vehicle, it notes the stop line ahead and its own approach
group's state BEFORE update(), and flags a violation when update() carries
the vehicle's centre past that line while the group was RED and the
vehicle had not committed on YELLOW (the engine's legitimate
committed_intersection_id rule, which the all-red clearance exists for).

An ambulance is dispatched a third of the way in, so emergency pre-emption
is inside the measured run.

Per intersection it also records the actual phase sequence and verifies:
  * every GREEN is followed by a YELLOW of the same group
  * no YELLOW is followed directly by any GREEN (an all-red clearance or a
    pedestrian phase always intervenes)
  * all-red clearance intervals last INTERGREEN_CLEARANCE_S
  * every signalised crossing's group gives at least one RED window long
    enough to walk that crossing at PEDESTRIAN_CROSS_SPEED_MPS
"""
import contextlib
import io
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork, INTERGREEN_CLEARANCE_S   # noqa: E402
from src.simulation_engine import (SimulationEngine,                 # noqa: E402
                                   PEDESTRIAN_CROSS_SPEED_MPS)

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 180.0
VEH = int(sys.argv[2]) if len(sys.argv) > 2 else 40
PED = int(sys.argv[3]) if len(sys.argv) > 3 else 25
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1234
DT = 1.0 / 60.0
TOL = 1.5 * DT

random.seed(SEED)
with contextlib.redirect_stdout(io.StringIO()):
    rn = RoadNetwork()
    rn.load_from_json(str(ROOT / "data/maps/keskustori.json"))
    e = SimulationEngine(rn)
    e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
im = e.intersection_manager
signalised = [ix for ix in rn.intersections if ix.phases]

segments = {ix.id: [] for ix in signalised}     # [phase_idx, name, state, dir, t0, t1]
red_windows = {}                                 # (iid, group) -> [[t0, t1], ...]
violations, crossings_of_red_line, ev_dispatch = [], 0, None

for tick in range(int(SECONDS / DT)):
    if ev_dispatch is None and e.time >= SECONDS / 3:
        with contextlib.redirect_stdout(io.StringIO()):
            ev_dispatch = e.spawn_emergency_response(location="Keskustori Square")

    pre = {}
    for v in e.vehicles:
        up = rn.get_upcoming_stop(v.lane_id, v.position)
        if up is None or up[1] <= 1e-9:
            continue
        iid, stop_t = up
        group = rn.get_lane_group(v.lane_id, iid)
        pre[v.id] = (v.lane_id, iid, stop_t, group, im.get_signal_state(iid, group),
                     getattr(v, "committed_intersection_id", None) == iid, v.type)

    e.update(DT)
    t = e.time

    for v in e.vehicles:
        p = pre.get(v.id)
        if p is None or v.lane_id != p[0] or v.position < p[2]:
            continue
        lane_id, iid, stop_t, group, state, committed, vtype = p
        if state == "RED":
            crossings_of_red_line += 1
            if not committed:
                violations.append({"t": round(t, 2), "vehicle": v.id, "type": vtype,
                                   "intersection": iid, "group": group, "lane": lane_id})

    for ix in signalised:
        info = im.get_phase_info(ix.id)
        seg = segments[ix.id]
        key = (info["phase_index"], info["phase_name"], info["phase_state"],
               info["phase_direction"])
        if seg and tuple(seg[-1][:4]) == key:
            seg[-1][5] = t
        else:
            seg.append([*key, t - DT, t])
        for group in ("NS", "EW"):
            win = red_windows.setdefault((ix.id, group), [])
            if im.get_signal_state(ix.id, group) == "RED":
                if win and abs(win[-1][1] - (t - DT)) < TOL:
                    win[-1][1] = t
                else:
                    win.append([t - DT, t])

# ---------------------------------------------------------------- report
problems = []
print("=" * 96)
print(f"SIGNAL PHASING -- {SECONDS:.0f} s, {VEH} vehicles / {PED} pedestrians, seed {SEED}; "
      f"ambulance dispatched at t={SECONDS / 3:.0f} s "
      f"({(ev_dispatch or {}).get('vehicle_id')})")
print("=" * 96)
allred, yellows = [], []
for ix in signalised:
    seg = segments[ix.id]
    # Interior segments only: the first and last are cut by the window.
    for a, b in zip(seg, seg[1:]):
        if a[2] == "GREEN" and not (b[2] == "YELLOW" and b[3] == a[3]):
            problems.append(f"{ix.id}: GREEN {a[3]} -> {b[2]} {b[3]} (no yellow)")
        if a[2] == "YELLOW" and b[2] == "GREEN":
            problems.append(f"{ix.id}: YELLOW {a[3]} -> GREEN {b[3]} (no clearance)")
    for s in seg[1:-1]:
        d = s[5] - s[4]
        if s[3] == "ALLRED":
            allred.append((ix.id, round(d, 3)))
            if abs(d - INTERGREEN_CLEARANCE_S) > TOL:
                problems.append(f"{ix.id}: all-red lasted {d:.2f} s at t={s[4]:.1f}")
        if s[2] == "YELLOW":
            yellows.append((ix.id, round(d, 3)))
    seq = " > ".join(f"{s[2][0]}{'' if s[3] in ('ALLRED', 'PED') else ':' + s[3]}"
                     f"{'(' + s[3] + ')' if s[3] in ('ALLRED', 'PED') else ''}"
                     f"{s[5] - s[4]:.1f}" for s in seg[:9])
    print(f"{ix.id:<26} {seq}")

ar = [d for _i, d in allred]
yl = [d for _i, d in yellows]
print(f"\nall-red clearance intervals observed : {len(ar)}   "
      f"min {min(ar):.3f} s  max {max(ar):.3f} s  (INTERGREEN_CLEARANCE_S = "
      f"{INTERGREEN_CLEARANCE_S} s)")
off = [(i, d) for i, d in allred if abs(d - INTERGREEN_CLEARANCE_S) > TOL]
print(f"   of which not {INTERGREEN_CLEARANCE_S} s               : {len(off)} {off[:6]}")
print(f"yellow intervals observed            : {len(yl)}   min {min(yl):.3f} s  max {max(yl):.3f} s")
short_yellow = [(i, d) for i, d in yellows if d < 3.0 - TOL]
print(f"   of which shorter than 3.0 s        : {len(short_yellow)} {short_yellow[:6]}")

print("\nPROTECTED CROSSING OPPORTUNITY (crossing's own group RED long enough to walk it)")
print(f"{'crosswalk':<24} {'intersection':<24} {'grp':<4} {'span':>5} {'need':>5} "
      f"{'windows':>7} {'longest':>7}")
starved = []
for cw_id, g in sorted(rn.crosswalk_geometry.items()):
    iid = g.get("intersection_id")
    if not iid:
        continue
    span = math.dist(g["a"], g["b"])
    need = span / PEDESTRIAN_CROSS_SPEED_MPS
    wins = [w for w in red_windows.get((iid, g["direction"]), [])]
    longest = max((w[1] - w[0] for w in wins), default=0.0)
    ok = longest >= need
    if not ok:
        starved.append(cw_id)
    print(f"{cw_id:<24} {iid:<24} {g['direction']:<4} {span:5.1f} {need:5.1f} "
          f"{len(wins):>7} {longest:7.1f}{'' if ok else '  <== NOT PROTECTED'}")
if starved:
    problems.append(f"crossings without a protected window: {starved}")

print("\nRED-LINE COMPLIANCE (independent detector)")
print(f"stop lines crossed while own group RED, committed on YELLOW : {crossings_of_red_line - len(violations)}")
print(f"stop lines crossed while own group RED, NOT committed       : {len(violations)}")
for v in violations[:10]:
    print("   !!", json.dumps(v))
if violations:
    problems.append(f"{len(violations)} red-light violations")
safety = e.get_metrics()["safety"]
print(f"engine safety: VV={safety['vehicle_vehicle_collisions']} "
      f"VP={safety['vehicle_pedestrian_collisions']} near_misses={safety['near_misses']}")

print("\n" + "=" * 96)
print(f"PROBLEMS: {len(problems)}")
for p in problems:
    print("  !!", p)
sys.exit(1 if problems else 0)
