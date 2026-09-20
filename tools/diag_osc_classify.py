"""Classify a flagged 'oscillation': legitimate end-of-sidewalk turnaround,
or a genuine in-place limit cycle?

A turnaround reverses walk_dir ONCE at a polyline terminus (t==0 or t==1).
A limit cycle reverses repeatedly away from the termini, or holds a tiny
position band while _pedestrian_blocked_ahead keeps flipping.
"""
import math, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine

V, P, SEED = 50, 25, 1234
TARGETS = sys.argv[1:] or ["ped_0002", "ped_0009", "ped_0011", "ped_0018"]
DT = 1/60
random.seed(SEED)
rn = RoadNetwork(); rn.load_from_json(str(ROOT/"data/maps/keskustori.json"))
e = SimulationEngine(rn); e.spawn_agents({"vehicles": V, "pedestrians": P})

rev = {t: 0 for t in TARGETS}          # walk_dir reversals
rev_at_terminus = {t: 0 for t in TARGETS}
rev_mid = {t: 0 for t in TARGETS}
prev_dir = {}
band = {t: [1e9, -1e9] for t in TARGETS}
states = {t: set() for t in TARGETS}
escape_engaged = {t: 0 for t in TARGETS}

for _ in range(int(300/DT)):
    e.update(DT)
    for p in e.pedestrians:
        if p.id not in rev:
            continue
        states[p.id].add(p.state)
        if p.state == 'SIDEWALK':
            band[p.id][0] = min(band[p.id][0], p.position)
            band[p.id][1] = max(band[p.id][1], p.position)
        if p.road_escape_dir is not None:
            escape_engaged[p.id] += 1
        pd = prev_dir.get(p.id)
        if pd is not None and pd != p.walk_dir:
            rev[p.id] += 1
            at_end = p.position <= 1e-6 or p.position >= 1.0 - 1e-6
            if at_end:
                rev_at_terminus[p.id] += 1
            else:
                rev_mid[p.id] += 1
        prev_dir[p.id] = p.walk_dir

print(f"{'ped':<11} {'revs':>5} {'@terminus':>10} {'mid-walk':>9} "
      f"{'sw band (t)':<22} {'escape ticks':>12}  states")
print("-"*95)
for t in TARGETS:
    lo, hi = band[t]
    bd = f"{lo:.4f}..{hi:.4f}" if lo < 1e8 else "n/a"
    print(f"{t:<11} {rev[t]:>5} {rev_at_terminus[t]:>10} {rev_mid[t]:>9} "
          f"{bd:<22} {escape_engaged[t]:>12}  {sorted(states[t])}")
print()
print("interpretation: reversals only @terminus = normal walk to the end of a")
print("sidewalk and back. mid-walk reversals with a tiny band = limit cycle.")
