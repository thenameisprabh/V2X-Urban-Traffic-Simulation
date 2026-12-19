#!/usr/bin/env python
"""
Longitudinal-kinematics census (2026-11-16 pass): how vehicles actually
gain and lose speed, measured from outside the engine.

    python tools/kinematics_census.py --seed=7 [--engine=current|<attic dir>]
        [--vehicles=70] [--pedestrians=40] [--seconds=300]
        [--dispatch=120] [--out=file.json]

Every figure is derived from each vehicle's speed along its path
(engine._vehicle_speed_mps) sampled once per tick; nothing reads a speed
factor to score the result. Factors are read only to LABEL the cause of a
hard-braking tick (which rule's value fell the most on that tick).

Reported:
  decel ticks        vehicle-ticks decelerating harder than 3.5 / 6 / 9
                     m/s^2 (firm / emergency-stop / beyond the ~8-9 m/s^2
                     tyre limit of a road car), per vehicle-hour; and the
                     subset that shed at least 0.2 m/s in the tick
  speed steps        vehicle-ticks that lose more than 0.5 m/s in ONE tick
                     (>= 30 m/s^2: not braking, a step in the speed signal)
  braking episodes   contiguous runs of deceleration; share whose peak is
                     above 3.5 / 6 / 9 m/s^2, percentiles of the peak
  stops              a vehicle that was above 3 m/s comes to rest; the time
                     it spent crawling (0.05-1.0 m/s) on the way down. A
                     constant 2.5 m/s^2 stop spends 0.4 s there.
  accel              the same percentiles for acceleration
"""
import contextlib
import io
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import tools.realism_metrics as rm  # noqa: E402

FIRM, EMERGENCY, IMPOSSIBLE = 3.5, 6.0, 9.0
STEP_MPS = 0.5
# A tick is also counted separately when it sheds at least this much speed:
# a 0.1 m/s drop in one 16.7 ms tick is 6 m/s^2 on paper and nothing to look
# at (the last tick of any stop is one).
VISIBLE_DROP_MPS = 0.2
CRAWL_HI, REST = 1.0, 0.05
WRAPPED = {
    "_signal_speed_factor": "signal",
    "_following_speed_factor": "following",
    "_turn_clearance_factor": "turning_leader",
    "_turning_self_clearance_factor": "own_turn_clearance",
    "_cross_traffic_clearance_factor": "cross_traffic",
    "_pedestrian_speed_factor": "pedestrian_crossing",
    "_pedestrian_in_lane_factor": "pedestrian_in_lane",
    "_pedestrian_hazard_factor": "pedestrian_path",
    "_turning_pedestrian_clearance_factor": "pedestrian_turn",
    "_emergency_pedestrian_factor": "pedestrian_emergency",
    "_intersection_entry_factor": "junction_gate",
    "_crossing_entry_factor": "crossing_gate",
    "_turn_entry_yield_factor": "turn_entry_yield",
    "_turn_speed_factor": "corner_speed",
    "_ev_arbiter_entry_factor": "ev_arbiter",
    "_emergency_yield_factor_for": "emergency_yield",
}


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q / 100.0 * len(xs)))], 3)


def instrument(eng):
    """Record the last value each speed rule returned per vehicle this tick."""
    seen = {}
    for name, label in WRAPPED.items():
        fn = getattr(eng, name, None)
        if fn is None:
            continue

        def wrap(fn=fn, label=label):
            def inner(vehicle, *a, **k):
                out = fn(vehicle, *a, **k)
                val = out[0] if isinstance(out, tuple) else out
                vid = getattr(vehicle, "id", None)
                if vid is not None and isinstance(val, (int, float)):
                    d = seen.setdefault(vid, {})
                    d[label] = min(d.get(label, 1.0), float(val))
                return out
            return inner
        setattr(eng, name, wrap())
    ica = getattr(eng, "_detect_ica_conflicts", None)
    if ica is not None:
        def ica_wrap(*a, **k):
            out = ica(*a, **k)
            for vid, val in (out[0] or {}).items():
                seen.setdefault(vid, {})["ica"] = float(val)
            return out
        eng._detect_ica_conflicts = ica_wrap
    for name, label in (("_enforce_signal_stop_line", "stop_line_clamp"),
                        ("_try_intersection_transition", "junction_transition"),
                        ("_hold_refused_turn", "refused_turn")):
        fn = getattr(eng, name, None)
        if fn is None:
            continue

        def wrap2(fn=fn, label=label):
            def inner(vehicle, *a, **k):
                before = (vehicle.speed, vehicle.lane_id)
                out = fn(vehicle, *a, **k)
                if vehicle.lane_id == before[1] and vehicle.speed < before[0] - 1e-12:
                    seen.setdefault(vehicle.id, {})[label] = 0.0
                return out
            return inner
        setattr(eng, name, wrap2())
    return seen


def main():
    seed = int(rm.arg("seed", "7"))
    which = rm.arg("engine", "current")
    nveh = int(rm.arg("vehicles", "70"))
    nped = int(rm.arg("pedestrians", "40"))
    secs = float(rm.arg("seconds", "300"))
    dispatch = [float(x) for x in rm.arg("dispatch", "120").split(",") if x]
    se, rn = rm.load_engine(which)
    eng = rm.make(se, rn)
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        eng.set_population(vehicles=nveh, pedestrians=nped)
    seen = instrument(eng)
    dt = rm.DT
    prev_v = {}          # vid -> speed
    prev_f = {}          # vid -> factor dict
    episode = {}         # vid -> peak decel of the open braking episode
    crawl = {}           # vid -> {"from": peak speed in last window, "crawl": s}
    recent_peak = {}     # vid -> (speed, time) last time it was above 3 m/s
    decel_ticks = {FIRM: 0, EMERGENCY: 0, IMPOSSIBLE: 0}
    visible_ticks = {FIRM: 0, EMERGENCY: 0, IMPOSSIBLE: 0}
    steps = 0
    step_cause, hard_cause = {}, {}
    peaks, accels, decels = [], [], []
    stops = []
    step_samples = []
    prev_lane = {}
    max_decel = (0.0, None, None)
    vehicle_ticks = 0
    ev_ticks = {FIRM: 0, EMERGENCY: 0, IMPOSSIBLE: 0}
    t = 0.0
    wall0 = time.time()
    pending = list(dispatch)
    while t < secs:
        if pending and t >= pending[0]:
            pending.pop(0)
            with contextlib.redirect_stdout(io.StringIO()):
                eng.spawn_emergency_response(None)
        seen.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(dt)
        t += dt
        alive = set()
        for v in eng.vehicles:
            vid = v.id
            alive.add(vid)
            sp = abs(eng._vehicle_speed_mps(v))
            vehicle_ticks += 1
            f = dict(seen.get(vid, {}))
            p = prev_v.get(vid)
            if p is not None:
                a = (sp - p) / dt
                if a > 1e-6:
                    accels.append(a)
                if a < -1e-6:
                    d = -a
                    decels.append(d)
                    episode[vid] = max(episode.get(vid, 0.0), d)
                    if d > max_decel[0]:
                        max_decel = (round(d, 2), vid, round(t, 2))
                    cause = None
                    if d > FIRM:
                        pf = prev_f.get(vid, {})
                        drop, cause = 0.0, "other"
                        for k, val in f.items():
                            dv = pf.get(k, 1.0) - val
                            if dv > drop + 1e-9:
                                drop, cause = dv, k
                        hard_cause[cause] = hard_cause.get(cause, 0) + 1
                    for th in decel_ticks:
                        if d > th:
                            decel_ticks[th] += 1
                            if p - sp >= VISIBLE_DROP_MPS:
                                visible_ticks[th] += 1
                            if getattr(v, "type", None) == "emergency":
                                ev_ticks[th] += 1
                    if p - sp > STEP_MPS:
                        steps += 1
                        step_cause[cause or "other"] = step_cause.get(cause or "other", 0) + 1
                        if len(step_samples) < 400:
                            pf = prev_f.get(vid, {})
                            step_samples.append({
                                "t": round(t, 2), "vehicle": vid, "type": getattr(v, "type", None),
                                "from_mps": round(p, 2), "to_mps": round(sp, 2), "cause": cause,
                                "lane": v.lane_id, "lane_before": prev_lane.get(vid),
                                "arc": v.turn_arc is not None,
                                "changed": {k: [round(pf.get(k, 1.0), 3), round(val, 3)]
                                            for k, val in f.items()
                                            if abs(pf.get(k, 1.0) - val) > 0.02}})
                elif vid in episode:
                    peaks.append(episode.pop(vid))
                # stop approach
                if sp > 3.0:
                    recent_peak[vid] = t
                    crawl.pop(vid, None)
                elif REST < sp <= CRAWL_HI and vid in recent_peak:
                    crawl[vid] = crawl.get(vid, 0.0) + dt
                elif sp <= REST and vid in recent_peak:
                    if t - recent_peak[vid] < 30.0:
                        stops.append(round(crawl.get(vid, 0.0), 3))
                    recent_peak.pop(vid, None)
                    crawl.pop(vid, None)
            prev_v[vid] = sp
            prev_f[vid] = f
            prev_lane[vid] = v.lane_id
        for vid in list(prev_v):
            if vid not in alive:
                prev_v.pop(vid, None)
                prev_f.pop(vid, None)
                episode.pop(vid, None)
                crawl.pop(vid, None)
                recent_peak.pop(vid, None)
    hours = vehicle_ticks * dt / 3600.0
    out = {
        "engine": which, "seed": seed, "vehicles": nveh, "pedestrians": nped,
        "seconds": secs, "wall_s": round(time.time() - wall0, 1),
        "vehicle_hours": round(hours, 3),
        "decel_ticks_per_vehicle_hour": {
            f"gt_{k}": round(n / hours, 1) for k, n in decel_ticks.items()},
        "decel_ticks": {f"gt_{k}": n for k, n in decel_ticks.items()},
        "decel_ticks_losing_0_2mps_or_more": {
            f"gt_{k}": n for k, n in visible_ticks.items()},
        "emergency_vehicle_decel_ticks": {f"gt_{k}": n for k, n in ev_ticks.items()},
        "speed_steps_gt_0_5mps": steps,
        "speed_steps_per_vehicle_hour": round(steps / hours, 1),
        "speed_step_causes": dict(sorted(step_cause.items(), key=lambda kv: -kv[1])),
        "hard_decel_tick_causes": dict(sorted(hard_cause.items(), key=lambda kv: -kv[1])),
        "max_decel_mps2": max_decel[0], "max_decel_vehicle": max_decel[1],
        "max_decel_time": max_decel[2],
        "braking_episodes": len(peaks),
        "episode_peak_share": {
            f"gt_{k}": round(sum(1 for x in peaks if x > k) / max(1, len(peaks)), 4)
            for k in (FIRM, EMERGENCY, IMPOSSIBLE)},
        "episode_peak_p50_p90_p99": [pct(peaks, 50), pct(peaks, 90), pct(peaks, 99)],
        "decel_tick_p50_p90_p99": [pct(decels, 50), pct(decels, 90), pct(decels, 99)],
        "accel_tick_p50_p90_p99_max": [pct(accels, 50), pct(accels, 90), pct(accels, 99),
                                       round(max(accels), 3) if accels else None],
        "stops": len(stops),
        "stop_crawl_s_p50_p90_max": [pct(stops, 50), pct(stops, 90),
                                     max(stops) if stops else None],
        "stops_crawling_over_2s_share": round(
            sum(1 for x in stops if x > 2.0) / max(1, len(stops)), 3),
        "brake_overrides": getattr(eng, "brake_overrides", None),
        "step_samples": step_samples,
        "vv_collisions": eng.collision_count_vehicle_vehicle,
        "vp_collisions": eng.collision_count_vehicle_pedestrian,
        "near_misses": eng.near_miss_count,
        "red_light_violations": eng.signal_compliance.summary()["red_light_violations"],
        "ped_under_yields": eng.pedestrian_conflict.summary().get("under_yields"),
    }
    txt = json.dumps(out, indent=1, default=str)
    o = rm.arg("out")
    if o:
        os.makedirs(os.path.dirname(o) or ".", exist_ok=True)
        with open(o, "w", encoding="utf-8") as f:
            f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
