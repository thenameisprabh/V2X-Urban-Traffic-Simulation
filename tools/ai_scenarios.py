"""
Causal traces of AI actions, by counterfactual twin.

    python tools/ai_scenarios.py [seeds...] [--seconds 240] [--out path.json]

Runs the simulation with the AI stack (deterministic FALLBACK policy unless
a live provider is configured) and, the first time each kind of AI action
takes effect --

    speed:YIELD_TO_PEDESTRIAN  speed:PREPARE_FOR_RED  speed:YIELD_TO_EMERGENCY
    priority                   route

-- deep-copies the whole simulation into two twins at that tick:

    WITH     the AI item stays in force
    WITHOUT  the AI item is removed

Neither twin runs the AI stack afterwards, so no later AI action can
confound the comparison, and both twins draw from the same global random
stream from the same state. They are identical except for that one item,
so every difference between them is CAUSED by it. Reported per trace:

  * the decision's causal chain from the ledger (perception -> prediction
    -> decision -> validation), exactly as recorded
  * the target vehicle's speed in both twins over the horizon, its peak
    deceleration, whether it stopped, closest real pedestrian, and
    collisions / red-light violations in each twin
  * priority: the emergency vehicle's progress to its target and the
    signal state for its approach, in both twins
  * route: the lane the vehicle actually took and its stopped time after
    the junction, in both twins

A kind that never occurs in the runs is reported as "not observed" -- never
constructed.
"""

import contextlib
import copy
import io
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from src.ai.stack import AIStack                              # noqa: E402
from src.road_network import RoadNetwork                      # noqa: E402
from src.simulation_engine import SimulationEngine            # noqa: E402

DT = 1.0 / 60.0
KINDS = ("speed:YIELD_TO_PEDESTRIAN", "speed:PREPARE_FOR_RED",
         "speed:YIELD_TO_EMERGENCY", "priority", "route")
HORIZON_S = {"speed": 8.0, "priority": 40.0, "route": 40.0}


def build(seed, veh=70, ped=40):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = SimulationEngine(rn)
        e.spawn_agents({"vehicles": veh, "pedestrians": ped})
    return e


def new_items(e, before):
    out = []
    # Detected at the end of the tick in which the executor WROTE the item;
    # the engine applies it on the next tick, so both twins start from the
    # last state the item has not touched. (Detecting only once it had
    # bound -- the first version of this tool -- put its first effect into
    # BOTH twins and hid it.)
    for vid, a in e.ai_advisories.items():
        if ("s", vid, a["decision_id"]) not in before:
            out.append(("speed:" + a["action_type"], vid, a))
    for vid, r in e.ai_priority_requests.items():
        if ("p", vid, r["decision_id"]) not in before:
            out.append(("priority", vid, r))
    for (vid, ix), r in e.ai_route_preferences.items():
        if ("r", vid, r["decision_id"]) not in before:
            out.append(("route", vid, {**r, "intersection_id": ix}))
    return out


def seen_keys(e):
    k = {("s", v, a["decision_id"]) for v, a in e.ai_advisories.items()}
    k |= {("p", v, r["decision_id"]) for v, r in e.ai_priority_requests.items()}
    k |= {("r", v, r["decision_id"]) for (v, _ix), r in e.ai_route_preferences.items()}
    return k


def nearest_ped(e, v):
    pos = e._get_vehicle_world_pos(v)
    if not pos or not e.pedestrians:
        return None
    return min(math.dist(pos, e._pedestrian_world_pos(p)[0]) for p in e.pedestrians)


def measure(twins, kind, vid, item, horizon):
    rstate = random.getstate()
    states = {k: rstate for k in twins}
    series = {k: [] for k in twins}
    peaks = {k: 0.0 for k in twins}
    prev = {k: None for k in twins}
    near = {k: math.inf for k in twins}
    stopped_after = {k: 0.0 for k in twins}
    arrived = {k: None for k in twins}
    lane_after = {k: None for k in twins}
    ix = item.get("intersection_id")
    bound_ticks = {k: 0 for k in twins}
    for step in range(int(horizon / DT)):
        for k, e in twins.items():
            random.setstate(states[k])
            with contextlib.redirect_stdout(io.StringIO()):
                e.update(DT)
            states[k] = random.getstate()
            if vid in e._ai_bound or vid in e._ai_priority_applied:
                bound_ticks[k] += 1
            v = next((x for x in e.vehicles if x.id == vid), None)
            if v is None:
                continue
            sp = e._vehicle_speed_mps(v)
            if prev[k] is not None and prev[k] > sp:
                peaks[k] = max(peaks[k], (prev[k] - sp) / DT)
            prev[k] = sp
            if step % 30 == 0:
                series[k].append(round(sp, 2))
            d = nearest_ped(e, v)
            if d is not None:
                near[k] = min(near[k], d)
            if kind == "priority":
                m = e.emergency_missions.get(vid)
                if m is not None and m.arrived_time is not None and arrived[k] is None:
                    arrived[k] = round(m.arrived_time - e.time + step * DT, 2)
            if kind == "route" and lane_after[k] is None and \
                    getattr(v, "last_transition_intersection_id", None) == ix:
                lane_after[k] = v.lane_id
            if kind == "route" and lane_after[k] is not None and sp < 0.5:
                stopped_after[k] += DT
    out = {}
    for k, e in twins.items():
        s = e.get_metrics()["safety"]
        out[k] = {"ai_binding_ticks": bound_ticks[k],
                  "speed_every_0.5s": series[k],
                  "peak_decel_mps2": round(peaks[k], 2),
                  "stopped": bool(series[k]) and min(series[k]) < 0.1,
                  "closest_pedestrian_m": None if near[k] == math.inf else round(near[k], 2),
                  "collisions_total": s["collisions"],
                  "red_light_violations_total": s["signal_compliance"]["red_light_violations"]}
        if kind == "priority":
            m = e.emergency_missions.get(vid)
            log = [x for x in e._emergency_log if x.vehicle_id == vid]
            mm = m or (log[-1] if log else None)
            out[k]["mission_state"] = mm.state if mm else None
            out[k]["dispatch_to_arrival_s"] = (round(mm.arrived_time - mm.dispatched_time, 2)
                                               if mm and mm.arrived_time is not None else None)
        if kind == "route":
            out[k]["lane_taken"] = lane_after[k]
            out[k]["stopped_s_after_junction"] = round(stopped_after[k], 2)
    return out


def chain(stack, decision_id):
    rec = stack.runtime.ledger.get(decision_id)
    if rec is None:
        return None
    return [{k: v for k, v in ev.items() if k != "tick"} for ev in rec.events
            if ev["type"] in ("AI_PERCEPTION", "AI_PREDICTION", "AI_DECISION",
                              "SAFETY_VALIDATION")]


def run_seed(seed, seconds, found):
    e = build(seed)
    e.ai_stack = AIStack(e, seed=seed, provider="auto")
    seen = set()
    traces = []
    for i in range(int(seconds / DT)):
        with contextlib.redirect_stdout(io.StringIO()):
            if abs(e.time - 10.0) < DT / 2:
                e.spawn_emergency_response("intersection_main")
            e.update(DT)
        for kind, vid, item in new_items(e, seen):
            if kind in found or kind not in KINDS:
                continue
            base = kind.split(":")[0]
            with_ai = copy.deepcopy(e)
            without = copy.deepcopy(e)
            for twin in (with_ai, without):
                twin.ai_stack = None
            # isolate THIS item: WITH keeps only it, WITHOUT keeps nothing
            keep = {"speed": "ai_advisories", "priority": "ai_priority_requests",
                    "route": "ai_route_preferences"}[base]
            for reg in ("ai_advisories", "ai_priority_requests", "ai_route_preferences"):
                getattr(without, reg).clear()
                if reg != keep:
                    getattr(with_ai, reg).clear()
            if base == "speed":
                with_ai.ai_advisories = {vid: e.ai_advisories[vid]}
            elif base == "priority":
                with_ai.ai_priority_requests = {vid: e.ai_priority_requests[vid]}
            else:
                k = (vid, item["intersection_id"])
                with_ai.ai_route_preferences = {k: e.ai_route_preferences[k]}
            result = measure({"with_ai": with_ai, "without_ai": without},
                             base, vid, item, HORIZON_S[base])
            trace = {"kind": kind, "seed": seed, "sim_time": round(e.time, 3),
                     "vehicle_id": vid, "decision_id": item["decision_id"],
                     "source": e.ai_stack.runtime.ledger.get(item["decision_id"]).source
                     if e.ai_stack.runtime.ledger.get(item["decision_id"]) else None,
                     "item": {k: v for k, v in item.items() if k != "key"},
                     "causal_chain": chain(e.ai_stack, item["decision_id"]),
                     "counterfactual": result}
            traces.append(trace)
            found.add(kind)
            print(json.dumps({"kind": kind, "seed": seed, "t": trace["sim_time"],
                              "with": {k: result["with_ai"][k] for k in list(result["with_ai"])[:4]},
                              "without": {k: result["without_ai"][k] for k in list(result["without_ai"])[:4]}}))
            sys.stdout.flush()
        seen |= seen_keys(e)
        if found >= set(KINDS):
            break
    return traces


def main(argv):
    out = None
    seconds = 240.0
    if "--out" in argv:
        out = argv[argv.index("--out") + 1]
    if "--seconds" in argv:
        seconds = float(argv[argv.index("--seconds") + 1])
    skip = {out, str(seconds)} if out else {str(seconds)}
    seeds = [int(a) for a in argv if a.lstrip("-").isdigit() and a not in skip
             and not a.startswith("--")] or [7, 1234, 2024, 42, 99, 5]
    found, traces = set(), []
    for seed in seeds:
        traces += run_seed(seed, seconds, found)
        if found >= set(KINDS):
            break
    report = {"traces": traces,
              "not_observed": [k for k in KINDS if k not in found],
              "seeds_run": seeds}
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
    print("found:", sorted(found), "not observed:", report["not_observed"])


if __name__ == "__main__":
    main(sys.argv[1:])
