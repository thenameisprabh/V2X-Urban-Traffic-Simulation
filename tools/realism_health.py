#!/usr/bin/env python
"""
Whole-network health + realism measurements for one engine variant and seed
(2026-10-16 pass), with an ambulance dispatched into live traffic.

    python tools/realism_health.py --seed=7 [--engine=current|<attic dir>]
        [--vehicles=70] [--pedestrians=40] [--seconds=620]
        [--dispatch=120,360] [--out=file.json]

Everything flagged as a defect is measured from outside the engine on the
broadcast poses (tools/realism_metrics.Recorder): footprint overlaps
(own SAT test), pose jumps (> 2 m in one tick = teleport), heading steps
(> 10 deg in one tick = snap). Engine counters are reported beside them.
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
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import tools.realism_metrics as rm  # noqa: E402


def main():
    seed = int(rm.arg("seed", "7"))
    which = rm.arg("engine", "current")
    nveh = int(rm.arg("vehicles", "70"))
    nped = int(rm.arg("pedestrians", "40"))
    secs = float(rm.arg("seconds", "620"))
    dispatch = [float(x) for x in rm.arg("dispatch", "120,360").split(",") if x]
    se, rn = rm.load_engine(which)
    eng = rm.make(se, rn)
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        eng.set_population(vehicles=nveh, pedestrians=nped)
    rec = rm.Recorder(eng)
    teleports = []
    snaps = []
    prev = {}
    speeds = []
    stopped_frac = []
    max_stall = 0.0
    max_stall_id = None
    arcs_seen = {}
    turns_done = 0
    ev_ids = []
    ev_log = {}
    yielded = set()
    pulled = set()
    t = 0.0
    wall0 = time.time()
    next_dispatch = list(dispatch)
    while t < secs:
        if next_dispatch and t >= next_dispatch[0]:
            next_dispatch.pop(0)
            before = {v.id for v in eng.vehicles}
            with contextlib.redirect_stdout(io.StringIO()):
                eng.spawn_emergency_response(None)
            new = [v.id for v in eng.vehicles if v.id not in before and v.type == "emergency"]
            for vid in new:
                ev_ids.append(vid)
                ev_log[vid] = {"dispatched": round(t, 2), "stopped_s": 0.0, "longest_stop_s": 0.0,
                               "cur_stop": 0.0, "gone": None}
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(rm.DT)
        t += rm.DT
        rec.step()
        n_stop = 0
        vs = 0.0
        for v in eng.vehicles:
            pos, rot = eng._resolve_vehicle_pose(v)
            p = prev.get(v.id)
            if p is not None:
                d = math.hypot(pos[0] - p[0][0], pos[1] - p[0][1])
                if d > 2.0:
                    teleports.append({"t": round(t, 2), "vehicle": v.id, "jump_m": round(d, 2),
                                      "arc_before": p[2], "arc_now": v.turn_arc is not None,
                                      "lane_before": p[3], "lane_now": v.lane_id})
                hd = abs(math.degrees(rm.wrap(rot - p[1])))
                if hd > 10.0 and d <= 2.0:
                    snaps.append({"t": round(t, 2), "vehicle": v.id, "deg": round(hd, 1),
                                  "arc": v.turn_arc is not None})
            prev[v.id] = (pos, rot, v.turn_arc is not None, v.lane_id)
            sp = abs(eng._vehicle_speed_mps(v))
            vs += sp
            if sp < 0.5:
                n_stop += 1
            if v.stall_time > max_stall:
                max_stall, max_stall_id = v.stall_time, v.id
            arc = v.turn_arc
            if arc is not None:
                arcs_seen[v.id] = id(arc)
            elif v.id in arcs_seen:
                arcs_seen.pop(v.id)
                turns_done += 1
            if getattr(v, "emergency_yield", None):
                yielded.add(v.id)
                if v.lateral_offset > 0.3:
                    pulled.add(v.id)
        if eng.vehicles:
            speeds.append(vs / len(eng.vehicles))
            stopped_frac.append(n_stop / len(eng.vehicles))
        live = {v.id: v for v in eng.vehicles}
        for vid in ev_ids:
            e = ev_log[vid]
            if e["gone"] is not None:
                continue
            v = live.get(vid)
            if v is None:
                e["gone"] = round(t, 2)
                continue
            if abs(eng._vehicle_speed_mps(v)) < 0.5:
                e["stopped_s"] += rm.DT
                e["cur_stop"] += rm.DT
                e["longest_stop_s"] = max(e["longest_stop_s"], e["cur_stop"])
            else:
                e["cur_stop"] = 0.0
    wall = time.time() - wall0
    m = eng.get_metrics()
    missions = []
    for mis in list(getattr(eng, "_emergency_log", [])) + list(getattr(eng, "emergency_missions", {}).values()):
        try:
            d = mis.to_dict()
        except Exception:
            continue
        missions.append({k: d.get(k) for k in ("vehicle_id", "state", "dispatched_time", "arrived_time",
                                                 "cleared_time", "eta_s", "distance_m")})
    for e in ev_log.values():
        e["stopped_s"] = round(e["stopped_s"], 2)
        e["longest_stop_s"] = round(e["longest_stop_s"], 2)
        e.pop("cur_stop", None)
    em = m.get("emergency", {}) if isinstance(m.get("emergency"), dict) else {}
    out = {
        "engine": which, "seed": seed, "vehicles": nveh, "pedestrians": nped, "seconds": secs,
        "wall_s": round(wall, 1), "tick_rate_hz": round(secs / rm.DT / max(wall, 1e-6), 1),
        "average_speed_mps": round(sum(speeds) / max(1, len(speeds)), 3),
        "stopped_fraction": round(sum(stopped_frac) / max(1, len(stopped_frac)), 3),
        "max_vehicle_stall_s": round(max_stall, 2), "max_vehicle_stall_id": max_stall_id,
        "vehicles_stalled_over_60s_at_end": sum(1 for v in eng.vehicles if v.stall_time > 60),
        "arcs_completed": turns_done,
        "independent_overlap_pairs": len(rec.overlaps),
        "independent_overlap_ticks": rec.overlap_ticks,
        "teleports_gt_2m": len(teleports), "teleport_samples": teleports[:8],
        "heading_snaps_gt_10deg": len(snaps), "snap_samples": snaps[:8],
        "vv_collisions": eng.collision_count_vehicle_vehicle,
        "vp_collisions": eng.collision_count_vehicle_pedestrian,
        "near_misses": eng.near_miss_count,
        "red_light_violations": eng.signal_compliance.summary()["red_light_violations"],
        "ped_under_yields": eng.pedestrian_conflict.summary().get("under_yields"),
        "ped_detector_errors": getattr(eng.pedestrian_conflict, "observation_errors", None),
        "turn_arc_stall_releases": getattr(eng, "turn_arc_stall_releases", None),
        "turn_arc_stall_rollbacks": getattr(eng, "turn_arc_stall_rollbacks", None),
        "turn_arc_last_resort_releases": getattr(eng, "turn_arc_last_resort_releases", None),
        "turn_arc_stall_reverse_ticks": getattr(eng, "turn_arc_stall_reverse_ticks", None),
        "turn_arc_stall_pedestrian_wait_ticks": getattr(eng, "turn_arc_stall_pedestrian_wait_ticks", None),
        "refused_turn_hold_expiries": getattr(eng, "refused_turn_hold_expiries", None),
        "emergency_vehicles": ev_log,
        "missions": missions,
        "emergency_observer": {k: v for k, v in eng.emergency_observer.summary(eng).items() if k != "vehicles"},
        "vehicles_ever_in_yield": len(yielded), "vehicles_ever_pulled_aside_gt_0_3m": len(pulled),
        "realism": eng.realism_metrics() if hasattr(eng, "realism_metrics") else None,
        "preemption_log_len": len(eng.intersection_manager.preemption_log),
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
