"""
Run a reproducible experiment matrix and write its results.

    python tools/run_experiments.py [--conditions baseline,v2x,v2x_lossy]
        [--seeds 1234,5678,9012] [--vehicles 40] [--pedestrians 25]
        [--duration 120] [--warmup 15] [--weather clear]
        [--emergency-at 30] [--out artifacts/experiments]

Every run is fully specified by its config, and the same config with the
same seed reproduces it exactly. The report written alongside the numbers
carries the caveats for the conditions used — in particular, which
conditions differ in how traffic BEHAVES and which differ only in how a
scenario was specified or what was measured.

Outputs, under --out:
    <name>.json   the full report: plan, caveats, aggregate, comparison
    <name>.csv    one row per run, every metric a column
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments import (CONDITIONS, ExperimentConfig,         # noqa: E402
                             ExperimentMatrix, write_csv, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="matrix")
    parser.add_argument("--conditions", default="baseline,v2x,v2x_lossy",
                        help="comma-separated condition names")
    parser.add_argument("--seeds", default="1234,5678,9012",
                        help="comma-separated integer seeds")
    parser.add_argument("--vehicles", type=int, default=40)
    parser.add_argument("--pedestrians", type=int, default=25)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--warmup", type=float, default=15.0)
    parser.add_argument("--weather", default="clear")
    parser.add_argument("--weather-intensity", type=float, default=1.0)
    parser.add_argument("--emergency-at", type=float, default=30.0,
                        help="dispatch an emergency this many seconds after "
                             "warm-up; negative to dispatch none")
    parser.add_argument("--out", default="artifacts/experiments")
    parser.add_argument("--list-conditions", action="store_true")
    args = parser.parse_args()

    if args.list_conditions:
        print(f"{'name':<16} {'label':<26} differs by")
        print("-" * 96)
        for condition in CONDITIONS.values():
            print(f"{condition.name:<16} {condition.label:<26} "
                  f"{condition.differs_by}")
            if condition.caveat:
                print(f"{'':<16} CAVEAT: {condition.caveat[:70]}...")
        return 0

    condition_names = [c.strip() for c in args.conditions.split(",") if c.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    base = ExperimentConfig(
        name=args.name,
        vehicles=args.vehicles, pedestrians=args.pedestrians,
        duration_s=args.duration, warmup_s=args.warmup,
        weather=args.weather, weather_intensity=args.weather_intensity,
        emergency_at_s=(None if args.emergency_at < 0 else args.emergency_at))

    matrix = ExperimentMatrix(base, conditions=condition_names, seeds=seeds,
                              name=args.name)
    planned = matrix.plan()

    print("=" * 96)
    print(f"EXPERIMENT MATRIX '{args.name}'  —  {len(planned)} runs")
    print("=" * 96)
    print(f"conditions : {', '.join(condition_names)}")
    print(f"seeds      : {seeds}")
    print(f"population : {args.vehicles} vehicles, {args.pedestrians} pedestrians")
    print(f"duration   : {args.warmup:.0f} s warm-up + {args.duration:.0f} s "
          f"measured, weather={args.weather}")
    print(f"emergency  : "
          f"{'none' if args.emergency_at < 0 else f'dispatched at +{args.emergency_at:.0f} s'}")
    print()

    started = time.perf_counter()

    def progress(index, total, config):
        print(f"  [{index + 1:>2}/{total}] {config.condition:<14} "
              f"seed {config.seed} ...", flush=True)

    matrix.run(progress=progress)
    elapsed = time.perf_counter() - started

    report = matrix.report()

    # ── results table ───────────────────────────────────────────────────
    print()
    print("RESULTS BY CONDITION (mean over seeds, +/- standard deviation)")
    print("-" * 96)
    columns = [
        ("safety.vehicle_vehicle_collisions", "VV"),
        ("safety.vehicle_pedestrian_collisions", "VP"),
        ("safety.near_misses", "near"),
        ("safety.signal_violations", "sigviol"),
        ("traffic.average_speed_mps", "avg m/s"),
        ("traffic.stopped_fraction", "stopped"),
        ("emergency.response_time_s", "EV resp s"),
        ("emergency.yielding_vehicles", "EV yield"),
        ("v2x.eva_yield_ticks", "EVA ticks"),
    ]
    header = f"{'condition':<16}" + "".join(f"{label:>12}" for _k, label in columns)
    print(header)
    for condition_name, summary in report["aggregate"].items():
        cells = []
        for key, _label in columns:
            entry = summary.get(key)
            if not isinstance(entry, dict):
                cells.append(f"{'n/a':>12}")
            elif entry["missing"]:
                cells.append(f"{entry['mean']:>8.2f}({entry['missing']}?)")
            else:
                cells.append(f"{entry['mean']:>12.2f}")
        print(f"{condition_name:<16}" + "".join(cells))
    print()
    print("standard deviations across seeds:")
    for condition_name, summary in report["aggregate"].items():
        spreads = []
        for key, label in columns:
            entry = summary.get(key)
            if isinstance(entry, dict):
                spreads.append(f"{label}={entry['stdev']:.2f}")
        print(f"  {condition_name:<16} {'  '.join(spreads)}")

    # ── comparison ──────────────────────────────────────────────────────
    comparison = report["comparison"]
    if "conditions" in comparison:
        print()
        print(f"AGAINST '{comparison['reference']}'")
        print("-" * 96)
        for condition_name, entry in comparison["conditions"].items():
            print(f"\n{condition_name}:")
            for metric, delta in entry["metrics"].items():
                verdict = ("within seed noise" if delta["within_noise"]
                           else ("BETTER" if delta.get("better")
                                 else ("WORSE" if delta.get("better") is False
                                       else "differs")))
                relative = ("" if delta["relative"] is None
                            else f" ({delta['relative'] * 100:+.1f}%)")
                print(f"   {metric:<42} {delta['reference_mean']:>9.3f} -> "
                      f"{delta['condition_mean']:>9.3f}"
                      f"{relative:<12} {verdict}")
            if entry["caveat"]:
                print(f"   CAVEAT: {entry['caveat']}")
        print()
        print(comparison["interpretation"])

    # ── safety invariants ───────────────────────────────────────────────
    print()
    print("SAFETY INVARIANTS ACROSS EVERY RUN")
    print("-" * 96)
    failures = []
    for result in matrix.results:
        safety = result.metrics["safety"]
        label = f"{result.config.condition}/{result.config.seed}"
        if safety["vehicle_vehicle_collisions"]:
            failures.append(f"{label}: {safety['vehicle_vehicle_collisions']} "
                            "vehicle/vehicle collisions")
        if safety["vehicle_pedestrian_collisions"]:
            failures.append(f"{label}: {safety['vehicle_pedestrian_collisions']} "
                            "vehicle/pedestrian collisions")
        if safety["signal_violations"]:
            failures.append(f"{label}: {safety['signal_violations']} "
                            "red-light violations (independently detected)")
    if failures:
        for failure in failures:
            print(f"  !! {failure}")
    else:
        print("  0 vehicle/vehicle collisions, 0 vehicle/pedestrian "
              "collisions, 0 red-light violations across all "
              f"{len(matrix.results)} runs")

    if report["notes"]:
        print()
        print("NOTES")
        print("-" * 96)
        for note in report["notes"]:
            print(f"  - {note}")

    # ── write ───────────────────────────────────────────────────────────
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = write_json(report, out_dir / f"{args.name}.json")
    csv_path = write_csv(report["rows"], out_dir / f"{args.name}.csv")

    print()
    print("=" * 96)
    print(f"{len(matrix.results)} runs in {elapsed:.1f} s wall time")
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")
    print(f"VERDICT: {'PASS' if not failures else 'FAIL'} "
          f"({len(failures)} invariant failures)")
    print("=" * 96)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
