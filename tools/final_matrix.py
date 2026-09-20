"""
Final verification matrix: the exact densities, seeds and durations the
acceptance brief names, run against the real engine headless.

  25/25, 40/25, 50/25  x  seeds 1, 2, 3, 1234  @ 300 s
  50/25                x  seed 1234             @ 600 s   (endurance)

Each job is a separate interpreter (tools/regression_harness.py), so a
crash in one density cannot take the matrix with it, and results are
written to disk as they land.
"""
import json, sys, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [1, 2, 3, 1234]
JOBS = ([((25, 25), s, 300.0) for s in SEEDS]
        + [((40, 25), s, 300.0) for s in SEEDS]
        + [((50, 25), s, 300.0) for s in SEEDS]
        + [((50, 25), 1234, 600.0)])
OUT = ROOT / "artifacts" / "final" / "verification_matrix.json"


def one(job):
    (v, p), seed, secs = job
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "regression_harness.py"),
         "--vehicles", str(v), "--pedestrians", str(p),
         "--seed", str(seed), "--seconds", str(secs)],
        capture_output=True, text=True, cwd=str(ROOT),
        encoding="utf-8", errors="replace")
    if "{" not in r.stdout:
        return {"config": {"vehicles": v, "pedestrians": p, "seconds": secs,
                           "seed": seed},
                "ERROR": (r.stderr or r.stdout)[-2000:]}
    return json.loads(r.stdout[r.stdout.index("{"):])


OUT.parent.mkdir(parents=True, exist_ok=True)
results = []
with ThreadPoolExecutor(max_workers=6) as ex:
    for r in ex.map(one, JOBS):
        results.append(r)
        OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
        c = r["config"]
        print(f"  done {c['vehicles']}/{c['pedestrians']} seed {c['seed']} "
              f"{c['seconds']:.0f}s ({len(results)}/{len(JOBS)})"
              + ("  ERROR" if "ERROR" in r else ""), flush=True)

hdr = (f"{'veh/ped':>8} {'seed':>5} {'dur':>5} {'VVcol':>5} {'VPcol':>5} {'near':>5} "
       f"{'minsep':>7} {'avg':>6} {'min':>6} {'final':>6} {'maxVstall':>9} "
       f"{'maxPstall':>9} {'maxPwait':>8} {'cap':>4} {'cycles':>6} {'cross':>6} {'Hz':>5}")
print(); print(hdr); print("-" * len(hdr))
for r in results:
    c = r["config"]
    if "ERROR" in r:
        print(f"{c['vehicles']:3d}/{c['pedestrians']:<4d} {c['seed']:>5} ERROR")
        continue
    print(f"{c['vehicles']:3d}/{c['pedestrians']:<4d} {c['seed']:>5} "
          f"{c['seconds']:>5.0f} {r['vehicle_vehicle_collisions']:>5} "
          f"{r['vehicle_pedestrian_collisions']:>5} {r['near_misses']:>5} "
          f"{str(r['min_separation_m']):>7} {r['average_speed_mps']:>6.2f} "
          f"{r['min_average_speed_mps']:>6.2f} "
          f"{r['final_30s_average_speed_mps']:>6.2f} "
          f"{r['max_vehicle_stall_s']:>9.1f} "
          f"{r['max_pedestrian_wait_or_cross_s']:>9.1f} "
          f"{r['max_pedestrian_wait_s']:>8.1f} "
          f"{r['pedestrian_wait_cap_activations']:>4} "
          f"{r['wait_for_cycles_open_at_end']:>6} "
          f"{r['pedestrian_crossings_completed']:>6} {r['tick_rate_hz']:>5.0f}")

ok = [r for r in results if "ERROR" not in r]
print()
print(f"WORST vehicle stall : {max(r['max_vehicle_stall_s'] for r in ok):.1f} s")
print(f"WORST ped wait/cross: {max(r['max_pedestrian_wait_or_cross_s'] for r in ok):.1f} s")
print(f"TOTAL VV collisions : {sum(r['vehicle_vehicle_collisions'] for r in ok)}")
print(f"TOTAL VP collisions : {sum(r['vehicle_pedestrian_collisions'] for r in ok)}")
print(f"OPEN wait-for cycles: {sum(r['wait_for_cycles_open_at_end'] for r in ok)}")
print(f"WAIT-CAP activations: {sum(r['pedestrian_wait_cap_activations'] for r in ok)}")
print(f"ERRORED jobs        : {len(results) - len(ok)}")
print("NOTE: Hz above is measured with 6 jobs in parallel -- not a capacity figure.")
print(f"written: {OUT}")
