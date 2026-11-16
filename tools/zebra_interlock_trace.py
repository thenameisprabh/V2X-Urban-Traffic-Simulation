#!/usr/bin/env python
"""
Seed-2024 zebra interlock (docs/PASS_2026_10_16.md open item 1): the first
ambulance, dispatched into live traffic, held before crosswalk_midblock_01
by vehicle_0016, which had pulled over for it just beyond the zebra.

    python tools/zebra_interlock_trace.py [--seed=2024] [--dispatch=120]
        [--seconds=200] [--crosswalk=crosswalk_midblock_01]
        [--blocker=vehicle_0016] [--engine=current|<attic dir>] [--out=f.json]

Reports the ambulance's longest stop, when it first shifted laterally while
stopped, its offset when it moved off again, the crossing-gate hold, the
smallest body gap to the blocker, the pedestrians on that crossing while the
ambulance was within 40 m of it, when the ambulance's body cleared the band,
and the run's overlap / collision / red-light / pedestrian under-yield
counts (overlaps from tools/realism_metrics.Recorder, own SAT test).
"""
import contextlib
import io
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import tools.realism_metrics as rm  # noqa: E402


def main():
    seed = int(rm.arg("seed", "2024"))
    disp = float(rm.arg("dispatch", "120"))
    secs = float(rm.arg("seconds", "200"))
    cw = rm.arg("crosswalk", "crosswalk_midblock_01")
    blk_id = rm.arg("blocker", "vehicle_0016")
    which = rm.arg("engine", "current")
    se, rn = rm.load_engine(which)
    eng = rm.make(se, rn)
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        eng.set_population(vehicles=70, pedestrians=40)
    rec = rm.Recorder(eng)
    t, ev = 0.0, None
    cur_stop = longest = 0.0
    longest_end = None
    prep_start = None
    gate_hold_max = 0.0
    min_gap = None
    peds = {}
    crossed_t = None
    seen_cw = False
    lat_at_move = None
    stopped_lat = None
    lat_max_inward = 0.0
    timeline = []
    gone = None
    while t < secs:
        if ev is None and t >= disp:
            before = {v.id for v in eng.vehicles}
            with contextlib.redirect_stdout(io.StringIO()):
                eng.spawn_emergency_response(None)
            ev = next((v for v in eng.vehicles if v.id not in before), None)
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(rm.DT)
        t += rm.DT
        rec.step()
        if ev is None or gone is not None:
            continue
        if ev not in eng.vehicles:
            gone = round(t, 2)
            continue
        sp = abs(eng._vehicle_speed_mps(ev))
        lat = ev.lateral_offset
        lat_max_inward = min(lat_max_inward, lat)
        if sp < 0.5:
            if cur_stop == 0.0:
                stopped_lat = lat
            cur_stop += rm.DT
            if cur_stop > longest:
                longest, longest_end = cur_stop, t
            if prep_start is None and stopped_lat is not None and abs(lat - stopped_lat) > 0.01:
                prep_start = round(t, 2)
        else:
            if cur_stop >= 1.0 and lat_at_move is None:
                lat_at_move = round(lat, 3)
            cur_stop = 0.0
        gate_hold_max = max(gate_hold_max, eng._crossing_gate_holds.get(ev.id, 0.0))
        p, h = eng._resolve_vehicle_pose(ev)
        b = next((v for v in eng.vehicles if v.id == blk_id), None)
        if b is not None:
            bp, bh = eng._resolve_vehicle_pose(b)
            if math.dist(p, bp) < 20:
                L1, W1 = eng._vehicle_dimensions(ev)
                L2, W2 = eng._vehicle_dimensions(b)
                g = eng._rect_rect_gap(p, h, L1, W1, bp, bh, L2, W2)
                min_gap = g if min_gap is None else min(min_gap, g)
        band = eng._crossing_band_state(ev)
        near_cw = band is not None and band[0] == cw and band[2] < 40
        if near_cw:
            for ped in eng.pedestrians:
                if ped.crosswalk_id == cw and ped.state in ("WAITING", "CROSSING"):
                    peds.setdefault(ped.id, set()).add(ped.state)
        # _crossing_band_state stops reporting a crossing once the body is
        # fully past its band: that tick is when the ambulance cleared it.
        if band is not None and band[0] == cw:
            seen_cw = True
        elif seen_cw and crossed_t is None:
            crossed_t = round(t, 2)
        if int(round(t / rm.DT)) % 30 == 0:
            bd = eng._emergency_factor_breakdown.get(ev.id, {})
            timeline.append({
                "t": round(t, 2), "lane": ev.lane_id, "v": round(sp, 2),
                "lat": round(lat, 3), "target": ev.corridor_target,
                "cw": band[0] if band else None,
                "cw_d": round(band[2], 1) if band else None,
                "gate_hold": round(eng._crossing_gate_holds.get(ev.id, 0.0), 2),
                "f": {k: round(v, 2) for k, v in bd.items() if v < 0.999},
                "blk_lat": round(b.lateral_offset, 2) if b is not None else None,
                "passable": eng._passable_by_emergency(ev, b) if b is not None and b.lane_id == ev.lane_id else None,
            })
    rm_ = eng.realism_metrics()
    out = {
        "engine": which, "seed": seed, "dispatch": disp, "ambulance": ev.id if ev else None,
        "longest_ambulance_stop_s": round(longest, 2),
        "longest_stop_ended_t": round(longest_end, 2) if longest_end else None,
        "stationary_prep_start_t": prep_start,
        "lateral_when_moving_off": lat_at_move,
        "max_inward_lateral": round(lat_max_inward, 3),
        "crossing_gate_hold_max_s": round(gate_hold_max, 2),
        "min_body_gap_to_blocker_m": round(min_gap, 3) if min_gap is not None else None,
        "pedestrians_on_crossing_while_near": {k: sorted(v) for k, v in peds.items()},
        "crossing_cleared_t": crossed_t,
        "ambulance_gone_t": gone,
        "independent_overlap_pairs": len(rec.overlaps),
        "vv_collisions": eng.collision_count_vehicle_vehicle,
        "vp_collisions": eng.collision_count_vehicle_pedestrian,
        "red_light_violations": eng.signal_compliance.summary()["red_light_violations"],
        "ped_under_yields": eng.pedestrian_conflict.summary().get("under_yields"),
        "max_heading_step_deg": round(rec.max_heading_step_deg, 2),
        "max_lateral_step_m": round(rec.lat_step_max, 4),
        "stationary_corridor_prep_ticks": rm_.get("stationary_corridor_prep_ticks"),
        "emergency_crossing_passable_releases": rm_.get("emergency_crossing_passable_releases"),
        "timeline": timeline,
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
