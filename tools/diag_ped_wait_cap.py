"""
Do pedestrians reach the PEDESTRIAN_MAX_WAIT_S safety cap, and if so, at
which crossings and why?

Captures wait_time on the LAST tick a pedestrian is WAITING before it
flips to CROSSING (the cap fires inside update(), so sampling after the
tick always shows CROSSING and misses it).
"""
import random, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine, PEDESTRIAN_MAX_WAIT_S

V, P, SEED, SECS = (int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]),
                    float(sys.argv[4])) if len(sys.argv) > 4 else (40, 25, 2, 300.0)
DT = 1/60
random.seed(SEED)
rn = RoadNetwork(); rn.load_from_json(str(ROOT/"data/maps/keskustori.json"))
e = SimulationEngine(rn); e.spawn_agents({"vehicles": V, "pedestrians": P})

prev = {}            # ped id -> (state, wait_time, crosswalk_id)
starts = []          # every WAITING -> CROSSING transition
for _ in range(int(SECS/DT)):
    e.update(DT)
    cur = {}
    for p in e.pedestrians:
        cur[p.id] = (p.state, p.wait_time, p.crosswalk_id)
        pv = prev.get(p.id)
        if pv and pv[0] == 'WAITING' and p.state == 'CROSSING':
            geom = rn.crosswalk_geometry.get(pv[2]) or {}
            iid, dirn = geom.get('intersection_id'), geom.get('direction')
            sig = e.intersection_manager.get_signal_state(iid, dirn) if iid else None
            starts.append(dict(ped=p.id, wait=pv[1], cw=pv[2], iid=iid,
                               dirn=dirn, signal=sig, t=e.time))
    prev = cur

capped = [s for s in starts if s['wait'] >= PEDESTRIAN_MAX_WAIT_S - 1e-6]
print(f"config: {V} veh / {P} ped / seed {SEED} / {SECS:.0f} s")
print(f"WAITING -> CROSSING transitions : {len(starts)}")
print(f"  ... of which hit the {PEDESTRIAN_MAX_WAIT_S:.0f}s SAFETY CAP : {len(capped)}"
      f"  ({100*len(capped)/max(1,len(starts)):.1f}%)")
print()
print("signal state of the crossed road AT THE MOMENT the pedestrian stepped out:")
for st, n in Counter(str(s['signal']) for s in starts).most_common():
    print(f"   {st:<8} {n:>4}")
print()
print("of the CAPPED starts, signal state at step-out:")
for st, n in Counter(str(s['signal']) for s in capped).most_common():
    print(f"   {st:<8} {n:>4}   <-- stepping out on {st} is unprotected"
          if st != 'RED' else f"   {st:<8} {n:>4}")
print()
print("crossings where the cap fired:")
cnt = Counter((s['cw'], s['iid'], s['dirn']) for s in capped)
print(f"{'crosswalk':<26} {'intersection':<22} {'dir':<5} {'n':>4}")
print("-"*60)
for (cw, iid, dirn), n in cnt.most_common(15):
    print(f"{str(cw):<26} {str(iid):<22} {str(dirn):<5} {n:>4}")

# Does that group ever read RED at all?
print()
print("signal-group availability over a 120 s sweep (no agents):")
rn2 = RoadNetwork(); rn2.load_from_json(str(ROOT/"data/maps/keskustori.json"))
e2 = SimulationEngine(rn2)
groups = sorted({(s['iid'], s['dirn']) for s in capped if s['iid']})
hist = {g: Counter() for g in groups}
for _ in range(int(120/DT)):
    e2.update(DT)
    for g in groups:
        hist[g][e2.intersection_manager.get_signal_state(g[0], g[1])] += 1
print(f"{'intersection':<22} {'dir':<5} {'distribution':<44} {'RED?':>5}")
print("-"*78)
for g in groups:
    tot = sum(hist[g].values())
    desc = ", ".join(f"{k}:{100*v/tot:.0f}%" for k, v in sorted(hist[g].items()))
    print(f"{g[0]:<22} {str(g[1]):<5} {desc:<44} {str('RED' in hist[g]):>5}")
