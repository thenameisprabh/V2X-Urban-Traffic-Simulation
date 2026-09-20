"""
Section 3 -- pedestrian verification against a real run.

Two independent things are proved here:

  A) LIMIT-CYCLE DETECTOR. Every pedestrian's WORLD position is sampled
     each tick. Over a sliding 10 s window we compare total path walked
     against net displacement. A pedestrian that walks >= 1.5 m of path
     but ends up < 0.35 m from where it started is oscillating in place --
     that is exactly the 0.45 m two-tick cycle signature. Also reported:
     longest continuous WAITING spell (the "60 s yield cycle") and longest
     continuous CROSSING spell.

  B) A FULL CROSSING TRACE for a real pedestrian, printing position,
     target, state, speed, near_first / road-escape commitment, leaving,
     and crossing progress over time, from footway through kerb, wait,
     crosswalk, carriageway, far side, back to footway.

Usage: python tools/verify_pedestrians.py [vehicles] [peds] [seed] [seconds]
"""
import math, random, sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src import simulation_engine as SE
from src.simulation_engine import SimulationEngine

V = int(sys.argv[1]) if len(sys.argv) > 1 else 50
P = int(sys.argv[2]) if len(sys.argv) > 2 else 25
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1234
SECS = float(sys.argv[4]) if len(sys.argv) > 4 else 300.0
DT = 1 / 60

WIN_S = 10.0
WIN_N = int(WIN_S / DT)
PATH_MIN_M = 1.5      # walked at least this far ...
NET_MAX_M = 0.35      # ... but got nowhere

random.seed(SEED)
rn = RoadNetwork()
rn.load_from_json(str(ROOT / "data/maps/keskustori.json"))
e = SimulationEngine(rn)
e.spawn_agents({"vehicles": V, "pedestrians": P})

hist = {}              # ped id -> deque[(t, x, z)]
osc = {}               # ped id -> worst (path, net, t)
wait_run = {}          # ped id -> (start_t)
max_wait = {}
cross_run = {}
max_cross = {}
completed = 0
prev_state = {}
trace_id = None
trace = []
in_road_ticks = {}

for step in range(int(SECS / DT)):
    e.update(DT)
    t = e.time
    live = set()
    for p in e.pedestrians:
        live.add(p.id)
        pos, _h = e._pedestrian_world_pos(p)
        h = hist.setdefault(p.id, deque(maxlen=WIN_N))
        h.append((t, pos[0], pos[1]))

        # --- A) oscillation over the sliding window ---
        if len(h) == WIN_N:
            path = 0.0
            for i in range(1, len(h)):
                path += math.hypot(h[i][1] - h[i-1][1], h[i][2] - h[i-1][2])
            net = math.hypot(h[-1][1] - h[0][1], h[-1][2] - h[0][2])
            if path >= PATH_MIN_M and net < NET_MAX_M:
                worst = osc.get(p.id)
                if worst is None or path > worst[0]:
                    osc[p.id] = (path, net, t, p.state)

        # --- state dwell ---
        st = p.state
        if st == 'WAITING':
            wait_run.setdefault(p.id, t)
            max_wait[p.id] = max(max_wait.get(p.id, 0.0), t - wait_run[p.id])
        else:
            wait_run.pop(p.id, None)
        if st == 'CROSSING':
            cross_run.setdefault(p.id, t)
            max_cross[p.id] = max(max_cross.get(p.id, 0.0), t - cross_run[p.id])
        else:
            cross_run.pop(p.id, None)

        if prev_state.get(p.id) == 'CROSSING' and st != 'CROSSING':
            completed += 1
        prev_state[p.id] = st

        # --- B) pick the first pedestrian that actually enters WAITING,
        #        then trace it until it is back on footway past the road ---
        if trace_id is None and st == 'WAITING':
            trace_id = p.id
        if p.id == trace_id and (len(trace) == 0 or t - trace[-1]['t'] >= 0.25):
            spd = math.hypot(pos[0] - h[-2][1], pos[1] - h[-2][2]) / DT if len(h) >= 2 else 0.0
            trace.append(dict(t=t, state=st, x=pos[0], z=pos[1],
                              sw=p.sidewalk_id, position=p.position,
                              walk_dir=p.walk_dir, speed=spd,
                              cw=p.crosswalk_id, cfrom=p.cross_from,
                              cto=p.cross_to, prog=p.cross_progress,
                              wait=p.wait_time,
                              esc_dir=p.road_escape_dir,
                              esc_int=p.road_escape_interval,
                              retreat=p.cross_retreating,
                              squeeze=p.cross_squeezing))
    for gone in [k for k in hist if k not in live]:
        hist.pop(gone, None); wait_run.pop(gone, None); cross_run.pop(gone, None)
    if trace_id is not None and trace_id not in live and trace:
        trace.append(dict(t=t, state='DESPAWNED', x=0, z=0, sw='', position=0,
                          walk_dir=0, speed=0, cw=None, cfrom=None, cto=None,
                          prog=0, wait=0, esc_dir=None, esc_int=None,
                          retreat=False, squeeze=False))
        trace_id = 'DONE'

print("=" * 78)
print(f"PEDESTRIAN VERIFICATION  {V} vehicles / {P} pedestrians / seed {SEED} / {SECS:.0f} s")
print("=" * 78)
print(f"pedestrians alive at end        : {len(e.pedestrians)}")
print(f"crossings completed             : {completed}")
print(f"longest WAITING spell (any ped) : "
      f"{max(max_wait.values()) if max_wait else 0.0:.2f} s")
print(f"longest CROSSING spell (any ped): "
      f"{max(max_cross.values()) if max_cross else 0.0:.2f} s")
print()
print(f"LIMIT-CYCLE DETECTOR  (>= {PATH_MIN_M} m walked, < {NET_MAX_M} m net, "
      f"in any {WIN_S:.0f} s window)")
if not osc:
    print("   CLEAN -- no pedestrian oscillated in place at any point in the run.")
else:
    print(f"   {len(osc)} pedestrian(s) flagged:")
    for pid, (path, net, tt, st) in sorted(osc.items(), key=lambda kv: -kv[1][0]):
        print(f"     {pid}: walked {path:.2f} m, net {net:.2f} m, at t={tt:.1f}s, state={st}")
print()
worst_wait = sorted(max_wait.items(), key=lambda kv: -kv[1])[:5]
print("longest WAITING spells (top 5):")
for pid, w in worst_wait:
    print(f"     {pid}: {w:.2f} s")
print()
print("=" * 78)
print(f"FULL CROSSING TRACE -- pedestrian {trace[0]['sw'] if trace else '?'}")
print("=" * 78)
hdr = (f"{'t':>7} {'state':>9} {'x':>7} {'z':>7} {'sw_t':>6} {'dir':>4} "
       f"{'m/s':>5} {'crosswalk':>22} {'prog':>5} {'wait':>6} {'esc':>5} {'retr':>5}")
print(hdr); print("-" * len(hdr))
shown = 0
last_state = None
for r in trace:
    keep = (r['state'] != last_state) or (shown % 8 == 0)
    last_state = r['state']
    if not keep:
        shown += 1
        continue
    print(f"{r['t']:>7.2f} {r['state']:>9} {r['x']:>7.1f} {r['z']:>7.1f} "
          f"{r['position']:>6.3f} {r['walk_dir']:>4} {r['speed']:>5.2f} "
          f"{str(r['cw'] or '-'):>22} {r['prog']:>5.2f} {r['wait']:>6.2f} "
          f"{str(r['esc_dir'] or '-'):>5} {str(r['retreat']):>5}")
    shown += 1
