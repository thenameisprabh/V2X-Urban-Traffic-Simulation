"""
LiDAR pipeline verification, measured against exact ground truth.

    python tools/verify_lidar_pipeline.py [--seed N] [--vehicles N]
        [--pedestrians N] [--density F] [--noise F] [--dropout F]
        [--json OUT] [--candidate-map OUT]

What it does, and why each step is there:

  1. Spawns a real simulation and runs it, so the vehicles and pedestrians
     being scanned are where the *simulation* says they are, in a traffic
     state it actually produced — not hand-placed boxes.
  2. Generates a synthetic scan of that state from the authoritative map.
     Ground truth is therefore exact, and every accuracy figure below is a
     real measurement of the pipeline rather than an estimate.
  3. Runs the full ingestion pipeline: preprocess -> ground -> kerb split
     -> cluster -> detect -> markings -> road graph -> EnvironmentModel.
  4. Scores the reconstruction against the truth.
  5. Builds a candidate simulation map and validates its structure.

The scan is synthetic, and the report says so on every page. See
GENERATOR_LIMITATIONS in src/lidar/synthetic.py for exactly what it does
not model. Nothing here is a claim about a field scan of Tampere.

Exit code 0 when every stated threshold is met, 1 otherwise.
"""

import argparse
import contextlib
import io
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.road_network import RoadNetwork                          # noqa: E402
from src.simulation_engine import SimulationEngine                # noqa: E402
from src.lidar import (PipelineConfig, build_candidate_map,       # noqa: E402
                       run_pipeline, validate_candidate_map,
                       write_candidate_map)
from src.lidar.synthetic import (generate_from_map,               # noqa: E402
                                 pedestrians_from_engine,
                                 vehicles_from_engine)
from src.lidar.validation import validate                         # noqa: E402

MAP_PATH = ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0

# Acceptance thresholds. Set from measured behaviour with headroom, and
# stated here so the verdict is checkable rather than asserted.
THRESHOLDS = {
    "vehicle_recall":            0.90,
    "vehicle_precision":         0.90,
    "pedestrian_recall":         0.80,
    "pedestrian_precision":      0.90,
    "centreline_median_error_m": 1.50,   # upper bound
    "centreline_coverage":       0.90,
    "crossing_recall":           0.85,
    "surface_error_fraction":    0.25,   # upper bound, absolute
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--vehicles", type=int, default=30)
    parser.add_argument("--pedestrians", type=int, default=20)
    parser.add_argument("--warmup", type=float, default=10.0,
                        help="simulation seconds to run before scanning")
    parser.add_argument("--density", type=float, default=4.0,
                        help="ground points per square metre")
    parser.add_argument("--noise", type=float, default=0.02,
                        help="per-point Gaussian range noise, metres")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="fraction of returns deleted at random")
    parser.add_argument("--voxel", type=float, default=0.25)
    parser.add_argument("--json", dest="json_out",
                        default="artifacts/lidar/verification.json")
    parser.add_argument("--candidate-map", dest="candidate_out",
                        default="artifacts/lidar/candidate_map.json")
    args = parser.parse_args()

    random.seed(args.seed)
    started = time.perf_counter()

    # ── 1. a real traffic state ─────────────────────────────────────────
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        engine = SimulationEngine(network)
        engine.spawn_agents({"vehicles": args.vehicles,
                             "pedestrians": args.pedestrians})
        for _ in range(int(args.warmup / DT)):
            engine.update(DT)
        vehicles = vehicles_from_engine(engine)
        pedestrians = pedestrians_from_engine(engine)

    print("=" * 92)
    print("LiDAR PIPELINE VERIFICATION  —  SYNTHETIC SCAN, EXACT GROUND TRUTH")
    print("=" * 92)
    print(f"traffic state : {len(vehicles)} vehicles, {len(pedestrians)} "
          f"pedestrians after {args.warmup:.0f} s of simulation (seed {args.seed})")

    # ── 2. scan it ──────────────────────────────────────────────────────
    scan_started = time.perf_counter()
    cloud, truth = generate_from_map(
        network, seed=args.seed, ground_density=args.density,
        range_noise_m=args.noise, dropout=args.dropout,
        vehicles=vehicles, pedestrians=pedestrians)
    scan_elapsed = time.perf_counter() - scan_started
    print(f"scan          : {len(cloud):,} points in {scan_elapsed:.2f} s "
          f"(density {args.density}/m2, noise {args.noise} m, "
          f"dropout {args.dropout})")

    # ── 3. reconstruct ──────────────────────────────────────────────────
    config = PipelineConfig(voxel_size=args.voxel, denoise=False,
                            cluster_tolerance=0.6, seed=args.seed)
    result = run_pipeline(cloud, config)
    print(f"pipeline      : {result.report['elapsed_s']:.2f} s")
    print()
    print(f"{'stage':<26} {'detail'}")
    print("-" * 92)
    for stage in result.report["stages"]:
        name = stage.pop("stage")
        detail = ", ".join(f"{k}={v}" for k, v in stage.items()
                           if not isinstance(v, (list, dict)))
        print(f"{name:<26} {detail[:64]}")
        stage["stage"] = name

    # ── 4. score it ─────────────────────────────────────────────────────
    scored = validate(result, truth,
                      expected_junctions=len(network.intersections))
    headline = scored["headline"]

    print()
    print("OBJECT DETECTION (against exactly what the generator placed)")
    print("-" * 92)
    for kind in ("vehicles", "pedestrians"):
        report = scored["objects"][kind]
        print(f"{kind:<12} truth={report['truth_count']:<4} "
              f"detected={report['detected_count']:<4} "
              f"matched={report['matched']:<4} "
              f"missed={report['missed']:<4} "
              f"false+={report['false_positives']:<4} "
              f"recall={_fmt(report['recall'])} "
              f"precision={_fmt(report['precision'])}")
        if report["matched"]:
            print(f"{'':<12} position error mean={report['position_error_mean_m']} m "
                  f"max={report['position_error_max_m']} m", end="")
            if "heading_error_deg_mean" in report:
                print(f"   heading error mean={report['heading_error_deg_mean']}°"
                      f" max={report['heading_error_deg_max']}°", end="")
            print()
        if report["missed_ids"]:
            print(f"{'':<12} missed: {report['missed_ids'][:6]}")

    print()
    print("ROAD NETWORK RECONSTRUCTION")
    print("-" * 92)
    graph = scored["graph"]
    print(f"connected={graph.get('connected')}  components={graph.get('components')}  "
          f"nodes={graph.get('nodes')}  edges={graph.get('edges')}  "
          f"junctions found={graph.get('junctions_found')} "
          f"(map has {graph.get('junctions_expected')})")
    print(f"total length={graph.get('total_length_m')} m "
          f"(truth {graph.get('truth_length_m')} m, "
          f"error {_pct(graph.get('length_error_fraction'))})   "
          f"mean width={graph.get('mean_width_m')} m "
          f"(truth {graph.get('truth_mean_width_m')} m)")
    error = scored["centreline_error"]
    print(f"centreline error: median={error.get('median_error_m')} m  "
          f"mean={error.get('mean_error_m')} m  p95={error.get('p95_error_m')} m  "
          f"max={error.get('max_error_m')} m  "
          f"within 2 m={_pct(error.get('within_2m'))}")
    coverage = scored["centreline_coverage"]
    print(f"coverage: {_pct(coverage.get('covered_fraction'))} of the true "
          f"network within {coverage.get('tolerance_m')} m; "
          f"{coverage.get('roads_fully_covered')}/{coverage.get('roads_total')} "
          f"roads fully covered")
    surface = scored["surface"]
    print(f"carriageway area: {surface['measured_m2']} m2 measured vs "
          f"{surface['truth_m2']} m2 truth ({_pct(surface['error_fraction'])})")
    crossings = scored["crossings"]
    print(f"crossings: {crossings.get('crossings_found')}/"
          f"{crossings.get('crossings_truth')} found from "
          f"{crossings.get('markings_total')} detected markings "
          f"(recall {_fmt(crossings.get('recall'))})")

    # ── 5. candidate map ────────────────────────────────────────────────
    candidate, build_report = build_candidate_map(result.environment)
    map_validation = validate_candidate_map(candidate) if candidate else {
        "valid": False, "problems": ["no candidate produced"]}

    print()
    print("CANDIDATE SIMULATION MAP")
    print("-" * 92)
    print(f"roads={build_report.get('roads')}  lanes={build_report.get('lanes')}  "
          f"intersections={build_report.get('intersections')}  "
          f"markings={build_report.get('detected_markings')}")
    print(f"structurally valid={map_validation['valid']}  "
          f"connected={map_validation.get('connected')}  "
          f"problems={len(map_validation.get('problems', []))}")
    for problem in map_validation.get("problems", [])[:6]:
        print(f"   !! {problem}")
    print(f"usable to drive the simulation: "
          f"{map_validation.get('usable_for_simulation')}")
    print(f"   {map_validation.get('usable_reason')}")
    print(f"empty sections (not present in a point cloud): "
          f"{map_validation.get('empty_sections')}")

    print()
    print("WHAT THIS RUN COULD NOT DETERMINE")
    print("-" * 92)
    for note in result.environment.notes:
        print(f"  - {note}")

    # ── verdict ─────────────────────────────────────────────────────────
    failures = []

    def check(name, value, threshold, upper=False):
        if value is None:
            failures.append(f"{name}: not measured")
            return
        ok = (value <= threshold) if upper else (value >= threshold)
        if not ok:
            failures.append(
                f"{name}={value} {'>' if upper else '<'} threshold {threshold}")

    check("vehicle_recall", headline["vehicle_recall"],
          THRESHOLDS["vehicle_recall"])
    check("vehicle_precision", headline["vehicle_precision"],
          THRESHOLDS["vehicle_precision"])
    check("pedestrian_recall", headline["pedestrian_recall"],
          THRESHOLDS["pedestrian_recall"])
    check("pedestrian_precision", headline["pedestrian_precision"],
          THRESHOLDS["pedestrian_precision"])
    check("centreline_median_error_m", headline["centreline_median_error_m"],
          THRESHOLDS["centreline_median_error_m"], upper=True)
    check("centreline_coverage", headline["centreline_coverage"],
          THRESHOLDS["centreline_coverage"])
    check("crossing_recall", headline["crossing_recall"],
          THRESHOLDS["crossing_recall"])
    check("surface_error_fraction", abs(surface["error_fraction"] or 0.0),
          THRESHOLDS["surface_error_fraction"], upper=True)
    if not headline["road_graph_connected"]:
        failures.append("road graph is not connected")
    if map_validation.get("problems"):
        failures.append(
            f"candidate map has {len(map_validation['problems'])} structural problems")

    elapsed = time.perf_counter() - started
    print()
    print("=" * 92)
    print(f"THRESHOLD CHECKS: {len(failures)} failed  "
          f"(total wall time {elapsed:.1f} s)")
    for failure in failures:
        print(f"  !! {failure}")
    print(f"VERDICT: {'PASS' if not failures else 'FAIL'}")
    print("NOTE: the scan is SYNTHETIC. See GENERATOR_LIMITATIONS in "
          "src/lidar/synthetic.py.")
    print("=" * 92)

    payload = {
        "arguments":        vars(args),
        "thresholds":       THRESHOLDS,
        "traffic_state":    {"vehicles": len(vehicles),
                             "pedestrians": len(pedestrians),
                             "warmup_s": args.warmup},
        "cloud":            cloud.summary(),
        "pipeline_report":  result.report,
        "environment":      result.environment.summary(),
        "ground_truth":     truth.to_dict(),
        "validation":       scored,
        "candidate_map":    {"build": build_report,
                             "validation": map_validation},
        "failures":         failures,
        "verdict":          "PASS" if not failures else "FAIL",
        "synthetic":        True,
        "wall_time_s":      round(elapsed, 2),
    }
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {out}")
    if args.candidate_out and candidate:
        out = Path(args.candidate_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_candidate_map(candidate, out)
        print(f"wrote {out}")

    return 1 if failures else 0


def _fmt(value):
    return "n/a" if value is None else f"{value:.3f}"


def _pct(value):
    return "n/a" if value is None else f"{value * 100:+.1f}%"


if __name__ == "__main__":
    sys.exit(main())
