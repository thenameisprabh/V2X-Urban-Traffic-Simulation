"""Phase 10 regression matrix: every density x seed, in parallel."""
import json, sys, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
# The three densities Phase 10 names, plus the density the server
# actually boots at, so the default experience is covered too.
DENSITIES = [(25, 25), (40, 25), (50, 25), (70, 40)]
SEEDS = [1, 2, 3, 1234]
SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "artifacts" / "regression.json"

def one(args):
    (v, p), seed = args
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "regression_harness.py"),
         "--vehicles", str(v), "--pedestrians", str(p),
         "--seed", str(seed), "--seconds", str(SECONDS)],
        capture_output=True, text=True, cwd=str(ROOT),
        encoding="utf-8", errors="replace")
    txt = r.stdout[r.stdout.index("{"):]
    return json.loads(txt)

jobs = [(d, s) for d in DENSITIES for s in SEEDS]
# Threads, not processes: each job is a separate OS process already
# (the harness runs in its own interpreter), so the pool only needs to
# wait on them -- and this stays portable to Windows spawn semantics.
#
# Results are written to disk as each job lands, not only at the end: a
# 300 s run at 70 vehicles takes several minutes of wall time under
# contention, and losing a whole matrix because the last job was still
# going is a waste of an hour.
OUT.parent.mkdir(parents=True, exist_ok=True)
results = []
with ThreadPoolExecutor(max_workers=4) as ex:
    for r in ex.map(one, jobs):
        results.append(r)
        OUT.write_text(json.dumps(results, indent=2))
        c = r["config"]
        print(f"  done {c['vehicles']}/{c['pedestrians']} seed {c['seed']} "
              f"({len(results)}/{len(jobs)})", flush=True)

hdr = (f"{'veh/ped':>9} {'seed':>5} {'avg m/s':>8} {'final':>7} {'moving':>7} "
       f"{'maxVstall':>10} {'maxPstall':>10} {'cross':>6} {'VVcol':>6} {'VPcol':>6} "
       f"{'near':>5} {'minsep':>7} {'Hz':>6}")
print(hdr); print("-" * len(hdr))
for r in results:
    c = r["config"]
    print(f"{c['vehicles']:4d}/{c['pedestrians']:<4d} {c['seed']:>5} "
          f"{r['average_speed_mps']:>8.2f} {r['final_30s_average_speed_mps']:>7.2f} "
          f"{r['final_30s_moving_vehicles']:>7.1f} {r['max_vehicle_stall_s']:>10.1f} "
          f"{r['max_pedestrian_wait_or_cross_s']:>10.1f} "
          f"{r['pedestrian_crossings_completed']:>6d} "
          f"{r['vehicle_vehicle_collisions']:>6} {str(r['vehicle_pedestrian_collisions']):>6} "
          f"{r['near_misses']:>5} {str(r['min_separation_m']):>7} {r['tick_rate_hz']:>6.0f}")
OUT.write_text(json.dumps(results, indent=2))
print(f"\nwritten: {OUT}")
worst_v = max(r["max_vehicle_stall_s"] for r in results)
worst_p = max(r["max_pedestrian_wait_or_cross_s"] for r in results)
print(f"WORST vehicle stall: {worst_v:.1f}s   WORST pedestrian wait/cross: {worst_p:.1f}s")
