"""
AI A/B: the same simulation with and without the AI layer.

    python tools/ai_ab.py [vehicles] [pedestrians] [seconds] [seeds...]
        [--conditions=baseline,fallback,live] [--out path.json]

Conditions (identical seed, map, population, ambulance dispatch, duration):

  baseline   deterministic engine, no AI stack
  fallback   AI stack with the deterministic FALLBACK policy (not an AI)
  live       AI stack with the configured live/local model (sync mode).
             Run ONLY when a provider is available; otherwise reported as
             "not run: <reason>" -- never substituted.

An ambulance is dispatched to Keskustori at t = 10 s in every condition.

Every figure is measured from the run. Same-seed runs diverge as soon as
any vehicle's speed differs (documented in docs/PASS_2026_09_26.md,
lesson 2), so per-seed differences are outcomes of different traffic, not
paired observations; read the six-seed totals, and the causal traces in
tools/ai_scenarios.py for "did this action cause that".

Braking is measured from each vehicle's speed change per tick. The
deterministic engine brakes without a deceleration limit, so single-tick
decelerations far above physical limits occur; they are reported as they
are (p95, max, counts above 3 and 6 m/s^2), not clipped.
"""

import contextlib
import io
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import numpy as np                                            # noqa: E402

from src.ai.provider import get_provider                      # noqa: E402
from src.ai.stack import AIStack                              # noqa: E402
from src.road_network import RoadNetwork                      # noqa: E402
from src.simulation_engine import SimulationEngine            # noqa: E402

DT = 1.0 / 60.0
HARD_DECEL = 3.0
SEVERE_DECEL = 6.0
DISPATCH_AT_S = 10.0


def build(seed, veh, ped):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = SimulationEngine(rn)
        e.spawn_agents({"vehicles": veh, "pedestrians": ped})
    return e


def run(condition, seed, veh, ped, seconds):
    e = build(seed, veh, ped)
    stack = None
    if condition == "fallback":
        stack = AIStack(e, seed=seed, provider=None)
    elif condition == "live":
        provider = get_provider()
        if not provider.is_available():
            return {"condition": condition, "seed": seed,
                    "not_run": "no live/local provider available "
                               f"({provider.describe()})"}
        # sync: decision QUALITY measured independently of latency; the
        # budget must fit a real model call or every cycle times out.
        stack = AIStack(e, seed=seed, provider=provider, mode="sync",
                        timeout_s=float(os.environ.get("KESKUSTORI_AI_TIMEOUT_S", "30")))
    e.ai_stack = stack

    ticks = int(seconds / DT)
    prev_speed = {}
    decels = []
    hard = severe = 0
    speed_sum = 0.0
    speed_n = 0
    stopped_vs = 0.0
    longest = (0.0, None)
    transitions = 0
    last_tr = {}
    min_ped_m = math.inf
    started = time.perf_counter()
    for i in range(ticks):
        with contextlib.redirect_stdout(io.StringIO()):
            if abs(e.time - DISPATCH_AT_S) < DT / 2:
                e.spawn_emergency_response("intersection_main")
            e.update(DT)
        vpos = []
        for v in e.vehicles:
            sp = e._vehicle_speed_mps(v)
            speed_sum += sp
            speed_n += 1
            if sp < 0.5:
                stopped_vs += DT
            p = prev_speed.get(v.id)
            if p is not None and p > sp:
                d = (p - sp) / DT
                decels.append(d)
                if d > HARD_DECEL:
                    hard += 1
                if d > SEVERE_DECEL:
                    severe += 1
            prev_speed[v.id] = sp
            if v.stall_time > longest[0]:
                longest = (v.stall_time, v.id)
            lt = getattr(v, "last_transition_tick", None)
            if lt is not None and last_tr.get(v.id) != lt:
                if v.id in last_tr:
                    transitions += 1
                last_tr[v.id] = lt
            if sp > 0.5:
                pos = e._get_vehicle_world_pos(v)
                if pos:
                    vpos.append(pos)
        if vpos and e.pedestrians:
            pp = np.array([e._pedestrian_world_pos(p)[0] for p in e.pedestrians])
            vv = np.array(vpos)
            d = np.sqrt(((vv[:, None, :] - pp[None, :, :]) ** 2).sum(-1)).min()
            min_ped_m = min(min_ped_m, float(d))
    wall = time.perf_counter() - started
    m = e.get_metrics()
    s = m["safety"]
    c = m["pedestrians"]["conflicts"]
    obs = e.emergency_observer.summary(e)
    # completed missions leave the active list; the log keeps them
    log = list(getattr(e, "_emergency_log", ()))
    active = list(e.emergency_missions.values())
    mobj = (log + active)[0] if (log or active) else None
    mission = mobj.to_dict() if mobj is not None else None
    dec = np.array(decels) if decels else np.zeros(1)
    out = {
        "condition": condition, "seed": seed, "vehicles": veh,
        "pedestrians": ped, "seconds": seconds,
        "ms_per_tick": round(wall / ticks * 1000, 2),
        "collisions_vv": s["vehicle_vehicle_collisions"],
        "collisions_vp": s["vehicle_pedestrian_collisions"],
        "near_misses": s["near_misses"],
        "min_separation_m": s["min_separation_m"],
        "red_light_violations": s["signal_compliance"]["red_light_violations"],
        "under_yields": c["under_yields"],
        "over_yields": c["over_yields"],
        "over_yields_hard": c["over_yields_hard"],
        "over_yields_soft": c["over_yields"] - c["over_yields_hard"],
        "observation_errors": c["observation_errors"],
        "mean_speed_mps": round(speed_sum / max(1, speed_n), 3),
        "stopped_vehicle_seconds": round(stopped_vs, 1),
        "junction_transitions": transitions,
        "longest_stall_s": round(longest[0], 1),
        "min_moving_vehicle_to_pedestrian_centre_m": (round(min_ped_m, 2)
                                                      if min_ped_m < math.inf else None),
        "braking": {"ticks_braking": len(decels),
                    "hard_ticks_gt3": hard, "severe_ticks_gt6": severe,
                    "decel_p50": round(float(np.percentile(dec, 50)), 3),
                    "decel_p95": round(float(np.percentile(dec, 95)), 3),
                    "decel_p99": round(float(np.percentile(dec, 99)), 3),
                    "decel_max": round(float(dec.max()), 3)},
        "emergency": {
            "dispatch_to_arrival_s": (mission or {}).get("dispatch_to_arrival_s"),
            "arrived": (mission or {}).get("arrived"),
            "outcome": (mission or {}).get("outcome"),
            "mission_state": (mission or {}).get("state"),
            "stops_unnecessary": obs["stops_unnecessary"],
            "stops_necessary": obs["stops_necessary"],
            "max_stall_s": obs["max_stall_s"],
            "arrival_to_clear_s": next((v.get("arrival_to_clear_s")
                                        for v in obs["vehicles"]
                                        if v.get("arrival_to_clear_s") is not None),
                                       None),
        },
    }
    if stack is not None:
        st = stack.status()
        led = stack.runtime.ledger
        c = st["ai"]["counts"]
        pc = st["ai"]["provider_calls"] or {}
        ex = st["executor"] or {}
        out["live_metrics"] = {
            "provider": st["ai"]["provider"], "model": st["ai"]["model"],
            "provider_state": st["ai"]["provider_state"],
            "llm_calls": pc.get("requests", 0),
            "successful_calls": pc.get("successes", 0),
            "failed_calls": sum((pc.get("failures") or {}).values()),
            "failures_by_category": pc.get("failures") or {},
            "timeouts": c.get("llm_timeout", 0),
            "malformed_responses": c.get("malformed", 0),
            "fallback_count": c.get("fallback_decisions", 0),
            "decision_sources": st["ai"]["decision_sources"],
            "latency_p50_ms": st["ai"]["latency_ms"]["p50"],
            "latency_p95_ms": st["ai"]["latency_ms"]["p95"],
            "tokens": st["ai"]["tokens"],
            "decisions": c.get("cycles", 0),
            "items_accepted": c.get("items_accepted", 0),
            "items_modified": c.get("items_modified", 0),
            "items_rejected": c.get("items_rejected", 0),
            "stale": c.get("items_stale", 0),
            "speed_actions_applied": ex.get("speed_applied", 0),
            "priority_actions_applied": ex.get("priority_applied", 0),
            "route_actions_taken": ex.get("route_taken", 0)}
        out["ai"] = {"mode": st["ai"]["mode"], "counts": st["ai"]["counts"],
                     "latency_ms": st["ai"]["latency_ms"],
                     "tokens": st["ai"]["tokens"],
                     "executor": st["executor"],
                     "ledger_events": dict(led.counts),
                     "stack_errors": e.ai_stack_errors,
                     "stack_last_error": e.ai_stack_last_error,
                     "perception_sweeps": st["perception"]["sweeps"]}
    return out


def main(argv):
    conds = next((a.split("=", 1)[1] for a in argv if a.startswith("--conditions=")),
                 "baseline,fallback,live").split(",")
    out = None
    if "--out" in argv:
        out = argv[argv.index("--out") + 1]
    pos = [a for a in argv if not a.startswith("--") and a != out]
    veh = int(pos[0]) if pos else 70
    ped = int(pos[1]) if len(pos) > 1 else 40
    secs = float(pos[2]) if len(pos) > 2 else 300.0
    seeds = [int(s) for s in pos[3:]] or [7, 1234, 2024, 42, 99, 5]
    results = []
    for seed in seeds:
        for cond in conds:
            r = run(cond, seed, veh, ped, secs)
            results.append(r)
            print(json.dumps(r))
            sys.stdout.flush()
            if out:
                os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
                with open(out, "w", encoding="utf-8") as fh:
                    json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main(sys.argv[1:])
