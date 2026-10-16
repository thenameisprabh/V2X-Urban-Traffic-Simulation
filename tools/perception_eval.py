"""
Measure the simulated-LiDAR perception pipeline on the real engine.

    python tools/perception_eval.py [vehicles] [pedestrians] [seconds] [seeds...]
        [--ambulance] [--weather rain] [--out path.json]

For each seed: build the engine from the authoritative map, spawn the
population exactly as the A/B tools do (`random.seed(seed)` then
`spawn_agents`), run it, and sweep every sensor on its own cadence. Every
frame is scored against ground truth by src/perception/evaluation.py.

Reports detection recall (by how many points an object returned),
class-correct recall, precision, splits, merges, the class confusion
matrix, position error, and per-stage timing. All figures are counts from
the run; ratios are derived at the end and are None when undefined.

The sensor is SIMULATED LiDAR. These numbers measure the perception code
on simulated measurements; they say nothing about a physical sensor.
"""

import contextlib
import io
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.perception import PerceptionSystem, aggregate             # noqa: E402
from src.road_network import RoadNetwork                           # noqa: E402
from src.simulation_engine import SimulationEngine                 # noqa: E402

DT = 1.0 / 60.0


def run(vehicles, pedestrians, seconds, seed, ambulance=False, weather=None,
        background=True):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        engine = SimulationEngine(rn)
        engine.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
        if weather:
            engine.set_weather(weather)
    perception = PerceptionSystem(seed=seed, evaluate=True, history=1,
                                  road_network=engine.road_network,
                                  background_subtraction=background)
    per_sensor = {}
    engine_s = 0.0
    perception_s = 0.0
    dispatched = False
    for _ in range(int(seconds / DT)):
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            engine.update(DT)
            if ambulance and not dispatched and engine.time >= 5.0:
                engine.spawn_emergency_response(None)
                dispatched = True
        t1 = time.perf_counter()
        frames = perception.step(engine)
        t2 = time.perf_counter()
        engine_s += t1 - t0
        perception_s += t2 - t1
        for f in frames:
            kind = "vehicle_mount" if f.sensor["mount"] == "vehicle" else f.sensor_id
            bucket = per_sensor.setdefault(kind, {"evals": [], "points": 0,
                                                  "scan_ms": [], "detect_ms": []})
            bucket["evals"].append(f.evaluation)
            bucket["points"] += f.scan_stats["points"]
            bucket["scan_ms"].append(f.scan_stats["scan_ms"])
            bucket["detect_ms"].append(f.detector_report["detect_ms"])
    ticks = int(seconds / DT)
    tracking = {sid: ev.summary() for sid, ev in perception.tracking_eval.items()}
    prediction = {sid: ev.summary() for sid, ev in perception.prediction_eval.items()}
    out = {"background_subtraction": background,
           "seed": seed, "vehicles": vehicles, "pedestrians": pedestrians,
           "seconds": seconds, "weather": weather or "clear",
           "ambulance": ambulance, "sweeps": perception.sweeps,
           "engine_ms_per_tick": round(engine_s / ticks * 1000, 3),
           "perception_ms_per_tick": round(perception_s / ticks * 1000, 3),
           # the same, minus ground-truth scoring (which a live run skips)
           "perception_ms_per_tick_excl_eval": round(
               (perception_s * 1000 - perception.timing_totals_ms["evaluate"])
               / ticks, 3),
           "stage_totals_ms": {k: round(v, 1) for k, v in
                               perception.timing_totals_ms.items()},
           "tracking": tracking,
           "prediction": prediction,
           "sensors": {}}
    for kind, b in per_sensor.items():
        n = len(b["scan_ms"])
        out["sensors"][kind] = {
            "frames": n,
            "mean_points": round(b["points"] / n, 1),
            "scan_ms_mean": round(sum(b["scan_ms"]) / n, 3),
            "scan_ms_max": round(max(b["scan_ms"]), 3),
            "detect_ms_mean": round(sum(b["detect_ms"]) / n, 3),
            "detect_ms_max": round(max(b["detect_ms"]), 3),
            "quality": aggregate(b["evals"]),
        }
    return out


def main(argv):
    flags = [a for a in argv if a.startswith("--")]
    pos = [a for a in argv if not a.startswith("--")]
    out_path = None
    weather = None
    if "--out" in argv:
        out_path = argv[argv.index("--out") + 1]
        pos.remove(out_path)
    if "--weather" in argv:
        weather = argv[argv.index("--weather") + 1]
        pos.remove(weather)
    vehicles = int(pos[0]) if pos else 70
    pedestrians = int(pos[1]) if len(pos) > 1 else 40
    seconds = float(pos[2]) if len(pos) > 2 else 60.0
    seeds = [int(s) for s in pos[3:]] or [7]
    results = []
    for seed in seeds:
        r = run(vehicles, pedestrians, seconds, seed,
                ambulance="--ambulance" in flags, weather=weather,
                background="--no-background" not in flags)
        results.append(r)
        for kind, s in r["sensors"].items():
            q = s["quality"]
            print(f"seed {seed} {kind}: frames {s['frames']} pts {s['mean_points']} "
                  f"scan {s['scan_ms_mean']}ms detect {s['detect_ms_mean']}ms | "
                  f"recall>=1/5/10 {q['recall_ge1pts']}/{q['recall_ge5pts']}/"
                  f"{q['recall_ge10pts']} class_recall>=10 {q['class_recall_ge10pts']} "
                  f"precision {q['dynamic_precision']} class_prec "
                  f"{q['dynamic_class_precision']} splits {q['counts'].get('splits', 0)} "
                  f"merges {q['counts'].get('merges', 0)} pos_err "
                  f"{(q['position_error_m'] or {}).get('median')}/"
                  f"{(q['position_error_m'] or {}).get('p95')} "
                  f"unseen {q['occluded_or_unseen_share']}")
        for sid, t in r["tracking"].items():
            ve = t["velocity_error_mps"]
            pr = t["truth_pose_speed_ratio"]
            print(f"seed {seed} track {sid}: idsw/100 {t['id_switches_per_100_updates']} "
                  f"purity {t['track_purity_mean']} tracks {t['tracks_scored']} "
                  f"vel_err veh {(ve['vehicle'] or {}).get('median')}/"
                  f"{(ve['vehicle'] or {}).get('p95')} ped "
                  f"{(ve['pedestrian'] or {}).get('median')}/"
                  f"{(ve['pedestrian'] or {}).get('p95')} | truth pose/nominal "
                  f"straight {(pr['straight'] or {}).get('median')} arc "
                  f"{(pr['turn_arc'] or {}).get('median')} (n={(pr['turn_arc'] or {}).get('n')})")
        print(f"seed {seed}: engine {r['engine_ms_per_tick']} ms/tick, "
              f"perception {r['perception_ms_per_tick']} ms/tick amortised "
              f"({r['perception_ms_per_tick_excl_eval']} excluding evaluation); "
              f"stage totals {r['stage_totals_ms']}")
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1:])
