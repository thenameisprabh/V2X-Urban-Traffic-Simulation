#!/usr/bin/env python
"""
Emergency response, pre-change engine vs current engine, identical conditions.

    python tools/emergency_ab.py [vehicles] [pedestrians] [settle_s] [seeds...] [--out=file.json]

For each seed and each engine: random.seed(seed), spawn the population,
settle for `settle_s`, dispatch one ambulance to the map's primary junction
(spawn_emergency_response(None)), and run until the mission clears or the
240 s mission ceiling. Both engines are measured by the SAME independent
EmergencyObserver instance type, attached from outside, plus the engine's
collision metrics and the independent signal-compliance detector.

The two engines differ only in src/simulation_engine.py (baseline copy in
attic/pre_k1_2026_09_25/). Runs are sequential in one process.
"""
import contextlib
import importlib
import io
import json
import os
import random
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
VEH = int(args[0]) if len(args) > 0 else 40
PED = int(args[1]) if len(args) > 1 else 20
SETTLE = float(args[2]) if len(args) > 2 else 30.0
SEEDS = [int(a) for a in args[3:]] or [7, 11, 1234]
OUT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out=")), None)
# --realism: instead of population + settle + dispatch, build the realism
# scenario (src/experiments/realism.py) with each engine's own copy of the
# builder, and follow its ambulance. Contains a genuine ambulance/pedestrian
# encounter, which the random seeds above do not.
REALISM = "--realism" in sys.argv
# --base=<attic subdirectory>: baseline engine (default: the pre-K1 engine).
BASE_DIR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--base=")),
                "pre_k1_2026_09_25")
DT = 1.0 / 60.0
MAX_S = 250.0


def load():
    tmp = tempfile.mkdtemp(prefix="evab_")
    pkg = os.path.join(tmp, "srcbase")
    shutil.copytree(os.path.join(ROOT, "src"), pkg,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(ROOT, "attic", BASE_DIR, "simulation_engine.py"),
                os.path.join(pkg, "simulation_engine.py"))
    sys.path.insert(0, tmp)
    return {
        "before": (importlib.import_module("srcbase.simulation_engine"),
                   importlib.import_module("srcbase.road_network"), "srcbase"),
        "after": (importlib.import_module("src.simulation_engine"),
                  importlib.import_module("src.road_network"), "src"),
    }


def run(engine_mod, rn_mod, pkg, seed):
    from src.safety.emergency_observer import EmergencyObserver
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = rn_mod.RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = engine_mod.SimulationEngine(rn)
        if REALISM:
            realism = importlib.import_module(pkg + ".experiments.realism")
            subjects = realism.build(e, seed=seed)
        else:
            e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
            for _ in range(int(SETTLE / DT)):
                e.update(DT)
        base = e.get_metrics()["safety"]
        base_vv = base["vehicle_vehicle_collisions"]
        base_vp = base["vehicle_pedestrian_collisions"]
        base_red = base["signal_compliance"]["red_light_violations"]
        if REALISM:
            dispatch = {"vehicle_id": subjects["emergency"]["vehicle_id"],
                        "lane_id": subjects["emergency"]["lane_id"]}
        else:
            dispatch = e.spawn_emergency_response(None)
        ev_id = dispatch["vehicle_id"]
        obs = EmergencyObserver()
        min_ped_gap = None
        # Ticks per binding cause, from the engine's own
        # `emergency_cause` -- which is what the brief's "time spent
        # following ordinary traffic" and "time waiting at signals" are.
        # Observational: read after the speed was applied, never written back.
        cause_ticks = {}
        for _ in range(int(MAX_S / DT)):
            e.update(DT)
            obs.observe(e)
            ev = next((v for v in e.vehicles if v.id == ev_id), None)
            if ev is not None:
                cause = getattr(ev, "emergency_cause", None) or "none"
                cause_ticks[cause] = cause_ticks.get(cause, 0) + 1
            if ev is not None:
                pos, heading = e._resolve_vehicle_pose(ev)
                length, width = e._vehicle_dimensions(ev)
                for ped in e.pedestrians:
                    p, _ = e._pedestrian_world_pos(ped)
                    g = e._point_rect_gap(p, pos, heading, length, width) - 0.3
                    if min_ped_gap is None or g < min_ped_gap:
                        min_ped_gap = g
            if ev_id not in e.emergency_missions:
                break
    m = e.get_metrics()
    s = m["safety"]
    summary = obs.summary(e)
    veh = next((v for v in summary["vehicles"] if v["vehicle_id"] == ev_id), {})
    # The mission record itself, for the arrival/outcome fields the observer
    # does not carry. Older engines have no `outcome`; .get() keeps the
    # baseline column readable rather than raising.
    hist = e.emergency_status().get("history", [])
    mission_rec = next((h for h in reversed(hist) if h["vehicle_id"] == ev_id), {})
    preempt = [p for p in m["emergency"]["preemption_episodes"]
               if p.get("requested_at") is not None
               and p["requested_at"] >= (0.0 if REALISM else SETTLE) - 1e-6]
    return {
        "seed": seed,
        "approach_lane": dispatch.get("lane_id"),
        "dispatch_to_arrival_s": veh.get("dispatch_to_arrival_s"),
        "arrival_to_clear_s": veh.get("arrival_to_clear_s"),
        "mission_state": veh.get("mission_state"),
        "max_stall_s": veh.get("max_stall_s"),
        "stops_necessary": veh.get("stops_necessary"),
        "stops_unnecessary": veh.get("stops_unnecessary"),
        "stops": veh.get("stops"),
        "state_ticks": veh.get("state_ticks"),
        "vehicles_yielded": veh.get("distinct_vehicles_yielded"),
        # Whether it ACTUALLY GOT THERE, not merely whether the mission
        # ended. See EmergencyMission.outcome: before 2026-09-27 a mission
        # that ran to the ceiling without arriving was recorded identically
        # to one that arrived.
        "outcome": mission_rec.get("outcome"),
        "arrived": mission_rec.get("arrived"),
        "closest_distance_m": mission_rec.get("closest_distance_m"),
        "max_no_progress_s": mission_rec.get("max_no_progress_s"),
        "watchdog_trips": mission_rec.get("watchdog_trips"),
        "preemptions": len(preempt),
        "preemption_transition_s": [p.get("transition_time_s") for p in preempt],
        # How long each junction actually held the requested green: granted
        # to released. None while an episode is still open.
        "preemption_duration_s": [
            (None if (p.get("granted_at") is None or p.get("released_at") is None)
             else round(p["released_at"] - p["granted_at"], 2))
            for p in preempt],
        "preempted_intersections": mission_rec.get("preempted_intersections"),
        # Seconds under each binding cause. "following" is time behind
        # ordinary traffic; "signal" is time held at a light.
        "cause_seconds": {k: round(v * DT, 2)
                          for k, v in sorted(cause_ticks.items(),
                                             key=lambda kv: -kv[1])},
        "min_ev_pedestrian_gap_m": None if min_ped_gap is None else round(min_ped_gap, 3),
        "collisions_vv_during": s["vehicle_vehicle_collisions"] - base_vv,
        "collisions_vp_during": s["vehicle_pedestrian_collisions"] - base_vp,
        "red_light_violations_during": s["signal_compliance"]["red_light_violations"] - base_red,
        "emergency_exceptions": s["signal_compliance"].get("emergency_exceptions"),
        "exit_beside_ignored": getattr(e, "emergency_exit_beside_ignored", None),
        "gate_releases": getattr(e, "emergency_gate_releases", None),
        "eva_yielded_vehicles": veh.get("distinct_vehicles_yielded"),
    }


engines = load()
rows = []
for seed in SEEDS:
    for label in ("before", "after"):
        r = run(*engines[label], seed)
        r["engine"] = label
        rows.append(r)
        slim = {k: v for k, v in r.items() if k != "stops"}
        print(json.dumps(slim), flush=True)
if OUT:
    with open(OUT, "w") as fh:
        json.dump({"config": {"vehicles": VEH, "pedestrians": PED, "settle_s": SETTLE,
                              "seeds": SEEDS, "dt": DT}, "runs": rows}, fh, indent=1)
