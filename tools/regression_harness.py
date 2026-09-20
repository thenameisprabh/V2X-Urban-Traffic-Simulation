"""
Regression harness: runs the real engine headless at a given density/seed
and reports the numbers Phase 10 asks for.

Every figure below is read out of live engine state -- there is no
modelling or estimation layer between the simulation and this report.

Usage:
    python tools/regression_harness.py --vehicles 50 --pedestrians 25 \
        --seed 1234 --seconds 300 [--json out.json]
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine, PEDESTRIAN_MAX_WAIT_S

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0

# A vehicle is "stalled" below this speed. Well under walking pace, so
# creeping through a queue does not count as a stall.
STALL_SPEED_MPS = 0.15


def run(vehicles, pedestrians, seconds, seed, vehicle_types=None, verbose=False):
    random.seed(seed)
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    engine = SimulationEngine(rn)
    cfg = {"vehicles": vehicles, "pedestrians": pedestrians}
    if vehicle_types:
        cfg["vehicle_types"] = vehicle_types
    engine.spawn_agents(cfg)

    ticks = int(seconds / DT)
    stall_since = {}          # vehicle id -> sim time it stopped moving
    max_stall = 0.0
    max_stall_id = None
    ped_stall_since = {}
    max_ped_stall = 0.0
    max_ped_stall_id = None
    speed_samples = []
    moving_samples = []
    crossings_completed = 0
    crossings_started = 0
    # WAITING -> CROSSING transitions released by the PEDESTRIAN_MAX_WAIT_S
    # safety override rather than by a protected signal/gap. Read from the
    # previous tick's wait_time: the cap fires inside update(), so after
    # the tick the pedestrian already reads CROSSING.
    wait_cap_activations = 0
    max_ped_wait = 0.0
    prev_ped_states = {}
    prev_ped_wait = {}
    wall_start = time.perf_counter()

    for tick in range(ticks):
        engine.update(DT)
        t = engine.time

        # --- vehicle stall tracking (per-vehicle continuous low speed) ---
        live = set()
        for v in engine.vehicles:
            live.add(v.id)
            mps = engine._vehicle_speed_mps(v)
            if mps < STALL_SPEED_MPS:
                stall_since.setdefault(v.id, t)
                dur = t - stall_since[v.id]
                if dur > max_stall:
                    max_stall, max_stall_id = dur, v.id
            else:
                stall_since.pop(v.id, None)
        for gone in [k for k in stall_since if k not in live]:
            stall_since.pop(gone, None)

        # --- pedestrian stall + completed-crossing tracking ---
        ped_live = set()
        for p in engine.pedestrians:
            ped_live.add(p.id)
            prev = prev_ped_states.get(p.id)
            if prev == 'CROSSING' and p.state != 'CROSSING':
                crossings_completed += 1
            if prev == 'WAITING' and p.state == 'CROSSING':
                crossings_started += 1
                if prev_ped_wait.get(p.id, 0.0) >= PEDESTRIAN_MAX_WAIT_S - 1e-6:
                    wait_cap_activations += 1
            if p.state == 'WAITING':
                max_ped_wait = max(max_ped_wait, p.wait_time)
            prev_ped_states[p.id] = p.state
            prev_ped_wait[p.id] = p.wait_time
            if p.state in ('WAITING', 'CROSSING'):
                ped_stall_since.setdefault(p.id, t)
                dur = t - ped_stall_since[p.id]
                if dur > max_ped_stall:
                    max_ped_stall, max_ped_stall_id = dur, p.id
            else:
                ped_stall_since.pop(p.id, None)
        for gone in [k for k in ped_stall_since if k not in ped_live]:
            ped_stall_since.pop(gone, None)
        for gone in [k for k in prev_ped_states if k not in ped_live]:
            prev_ped_states.pop(gone, None)
            prev_ped_wait.pop(gone, None)

        if tick % 60 == 0:
            m = engine.get_metrics()
            speed_samples.append(m["vehicles"]["average_speed_mps"])
            moving = sum(
                1 for v in engine.vehicles
                if engine._vehicle_speed_mps(v) >= STALL_SPEED_MPS
            )
            moving_samples.append(moving)
            if verbose and tick % 1800 == 0:
                print(f"  t={t:6.1f}s avg={speed_samples[-1]:5.2f} "
                      f"moving={moving}/{len(engine.vehicles)} "
                      f"maxstall={max_stall:5.1f} crossings={crossings_completed}")

    wall = time.perf_counter() - wall_start
    m = engine.get_metrics()
    tail = speed_samples[-30:] if len(speed_samples) >= 30 else speed_samples
    tail_moving = moving_samples[-30:] if len(moving_samples) >= 30 else moving_samples

    return {
        "config": {"vehicles": vehicles, "pedestrians": pedestrians,
                   "seconds": seconds, "seed": seed},
        "average_speed_mps": round(sum(speed_samples) / max(1, len(speed_samples)), 3),
        # Worst 1 s sample of fleet-average speed over the whole run. A
        # genuine jam dips here and recovers; permanent gridlock pins it
        # at 0.0 and never comes back -- which is why the minimum alone
        # is not a failure signal, only the minimum plus the tail.
        "min_average_speed_mps": round(min(speed_samples), 3) if speed_samples else None,
        "min_moving_vehicles": min(moving_samples) if moving_samples else None,
        "final_30s_average_speed_mps": round(sum(tail) / max(1, len(tail)), 3),
        "final_30s_moving_vehicles": round(sum(tail_moving) / max(1, len(tail_moving)), 2),
        "vehicles_active": len(engine.vehicles),
        "pedestrians_active": len(engine.pedestrians),
        "max_vehicle_stall_s": round(max_stall, 2),
        "max_vehicle_stall_id": max_stall_id,
        "max_pedestrian_wait_or_cross_s": round(max_ped_stall, 2),
        "max_pedestrian_stall_id": max_ped_stall_id,
        "max_pedestrian_wait_s": round(max_ped_wait, 2),
        "pedestrian_crossings_started": crossings_started,
        "pedestrian_crossings_completed": crossings_completed,
        "pedestrian_wait_cap_activations": wait_cap_activations,
        "deadlock_groups_arbitrated": getattr(engine, "_deadlocks_resolved", None),
        "wait_for_cycles_open_at_end": len(getattr(engine, "_deadlock_groups", []) or []),
        "vehicle_vehicle_collisions": m["safety"]["vehicle_vehicle_collisions"],
        "vehicle_pedestrian_collisions": m["safety"]["vehicle_pedestrian_collisions"],
        "near_misses": m["safety"]["near_misses"],
        "min_separation_m": m["safety"]["min_separation_m"],
        "sim_seconds": seconds,
        "wall_seconds": round(wall, 2),
        "tick_rate_hz": round(ticks / wall, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicles", type=int, default=50)
    ap.add_argument("--pedestrians", type=int, default=25)
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--json", type=str, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    r = run(args.vehicles, args.pedestrians, args.seconds, args.seed,
            verbose=args.verbose)
    print(json.dumps(r, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
