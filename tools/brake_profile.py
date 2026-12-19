#!/usr/bin/env python
"""
Scripted braking profiles (2026-11-16 pass): one vehicle, one cause, the
speed it actually drove tick by tick.

    python tools/brake_profile.py [--engine=current|<attic dir>] [--out=file.json]

Scenes, all on lane_main_ns_1 approaching intersection_main:
  red_light      alone, free speed, light red throughout
  queue          a car standing at the red line; a second arrives behind it
  yellow_20m     light turns yellow when the front bumper is 20 m out
  yellow_14m     ... 14 m out (inside the old instant-ramp, outside commit)
  green_platoon  four cars on green: headway kept at speed
  junction_held  green, but a vehicle stands in the box

Per scene: peak deceleration, largest single-tick speed drop, time spent
between 1.0 and 0.05 m/s before rest (crawl), where it came to rest (front
bumper to the stop line), and whether it crossed the line on red.
"""
import contextlib
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import tools.realism_metrics as rm  # noqa: E402

LANE = "lane_main_ns_1"
DT = rm.DT


def force(eng, lane_id, state):
    ix_id, _t = eng.road_network.get_upcoming_stop(lane_id, 0.0)
    group = eng.road_network.get_lane_group(lane_id).upper()
    ix = eng.road_network.get_intersection(ix_id)
    want = group if state != "RED" else ("EW" if group == "NS" else "NS")
    for idx, ph in enumerate(ix.phases):
        d, s = (ph.direction or "").upper(), (ph.state or "").upper()
        if (state == "RED" and d == want and s == "GREEN") or \
                (state != "RED" and d == group and s == state):
            eng.intersection_manager.current_phases[ix_id] = idx
            eng.intersection_manager.phase_timers[ix_id] = 0.0
            return ix_id
    raise SystemExit(f"no phase for {state}")


def setup(se, rn):
    eng = rm.make(se, rn)
    with contextlib.redirect_stdout(io.StringIO()):
        eng.clear()
    lane = eng.road_network.get_lane(LANE)
    L = eng.road_network.get_road_length(eng.road_network.get_road(lane.road_id))
    stop_t = eng.road_network.get_upcoming_stop(LANE, 0.0)[1]
    return eng, L, stop_t * L


def add(se, eng, vid, centre_to_line_m, stop_m, mps, free_mps=11.0, vtype="car"):
    v = rm.place(se, eng, vid, LANE, stop_m - centre_to_line_m, mps, vtype)
    L = eng.road_network.get_road_length(
        eng.road_network.get_road(eng.road_network.get_lane(LANE).road_id))
    v.base_speed = free_mps / L
    return v


def run(eng, watch, seconds, hold=None, on_tick=None, stop_m=None):
    """Step; return the watched vehicle's kinematic summary."""
    prev = abs(eng._vehicle_speed_mps(watch))
    peak, step, crawl, t = 0.0, 0.0, 0.0, 0.0
    rest_at = None
    trace = []
    moved_before = prev > 3.0
    length = eng._vehicle_dimensions(watch)[0]
    lane0 = watch.lane_id
    while t < seconds:
        if hold:
            force(eng, LANE, hold)
        if on_tick:
            on_tick(t)
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(DT)
        t += DT
        if watch not in eng.vehicles:
            break
        sp = abs(eng._vehicle_speed_mps(watch))
        moved_before = moved_before or sp > 3.0
        if prev - sp > 0:
            peak = max(peak, (prev - sp) / DT)
            step = max(step, prev - sp)
        if moved_before and rest_at is None:
            if 0.05 < sp <= 1.0:
                crawl += DT
            elif sp <= 0.05:
                rest_at = round(t, 2)
        if int(round(t / DT)) % 15 == 0:
            trace.append((round(t, 2), round(sp, 2)))
        prev = sp
    L = eng.road_network.get_road_length(
        eng.road_network.get_road(eng.road_network.get_lane(watch.lane_id).road_id))
    front_gap = (stop_m - watch.position * L - length / 2.0
                 if stop_m is not None and watch.lane_id == lane0 else None)
    return {
        "peak_decel_mps2": round(peak, 2),
        "largest_one_tick_drop_mps": round(step, 3),
        "crawl_s": round(crawl, 2) if rest_at is not None else None,
        "at_rest_s": rest_at,
        "front_bumper_to_stop_line_m": None if front_gap is None else round(front_gap, 2),
        "final_speed_mps": round(prev, 2),
        "red_light_violations": eng.signal_compliance.summary()["red_light_violations"],
        "collisions": eng.collision_count_vehicle_vehicle,
        "speed_trace_every_0_25s": trace[:120],
    }


def scenes(se, rn):
    """Run every scene on the given engine modules; returns {scene: result}."""
    out = {}

    eng, L, stop = setup(se, rn)
    v = add(se, eng, "probe", 90.0, stop, 11.0)
    out["red_light"] = run(eng, v, 25.0, hold="RED", stop_m=stop)

    eng, L, stop = setup(se, rn)
    add(se, eng, "standing", 2.5 + 2.25, stop, 0.0)
    v = add(se, eng, "probe", 90.0, stop, 11.0)
    out["queue"] = run(eng, v, 25.0, hold="RED", stop_m=stop)
    out["queue"]["gap_to_leader_m"] = round(90.0 - 4.75 - 4.5 - (
        (v.position * L) - (stop - 90.0)), 2)

    for name, at in (("yellow_20m", 20.0), ("yellow_14m", 14.0)):
        eng, L, stop = setup(se, rn)
        v = add(se, eng, "probe", 70.0, stop, 11.0)
        state = {"sw": None}

        def tick(t, v=v, L=L, stop=stop, at=at, state=state, eng=eng):
            gap = stop - v.position * L - 2.25
            if state["sw"] is None and gap <= at:
                state["sw"] = t
            if state["sw"] is None:
                force(eng, LANE, "GREEN")
            elif t - state["sw"] < 4.0:
                force(eng, LANE, "YELLOW")
            else:
                force(eng, LANE, "RED")
        out[name] = run(eng, v, 14.0, on_tick=tick, stop_m=stop)
        out[name]["yellow_at_s"] = state["sw"]

    eng, L, stop = setup(se, rn)
    cars = [add(se, eng, f"p{i}", 170.0 + 14.0 * i, stop, 11.0) for i in range(4)]
    gaps = []
    t = 0.0
    step_max = 0.0
    prev = {c.id: 11.0 for c in cars}
    while t < 12.0:
        force(eng, LANE, "GREEN")
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(DT)
        t += DT
        for c in cars:
            sp = abs(eng._vehicle_speed_mps(c))
            step_max = max(step_max, prev[c.id] - sp)
            prev[c.id] = sp
    same = [c for c in cars if c.lane_id == LANE]
    same.sort(key=lambda c: -c.position)
    for a, b in zip(same, same[1:]):
        gaps.append(round((a.position - b.position) * L - 4.5, 2))
    out["green_platoon"] = {
        "bumper_gaps_m_after_12s": gaps,
        "speeds_mps": [round(abs(eng._vehicle_speed_mps(c)), 2) for c in same],
        "largest_one_tick_drop_mps": round(step_max, 3),
    }

    eng, L, stop = setup(se, rn)
    ix = eng.road_network.get_intersection(eng.road_network.get_upcoming_stop(LANE, 0.0)[0])
    # A vehicle standing in the middle of the box, on the crossing road.
    cross = "lane_main_ew_1"
    cl = eng.road_network.get_lane(cross)
    croad = eng.road_network.get_road(cl.road_id)
    cL = eng.road_network.get_road_length(croad)
    ct = eng.road_network.lane_frame_t(cl, croad, ix.position)
    blocker = rm.place(se, eng, "in_box", cross, ct * cL, 0.0)
    blocker.base_speed = 0.0
    v = add(se, eng, "probe", 90.0, stop, 11.0)
    out["junction_held"] = run(eng, v, 14.0, hold="GREEN", stop_m=stop)

    # Queue discharge: six cars standing at the red line, then green. The
    # time each front bumper crosses the stop line, and the headways.
    eng, L, stop = setup(se, rn)
    cars = []
    centre = 2.5 + 2.25
    for i in range(6):
        cars.append(add(se, eng, f"q{i}", centre, stop, 0.0))
        centre += 4.5 + 5.0
    t, crossed = 0.0, {}
    step_max = 0.0
    prev = {c.id: 0.0 for c in cars}
    lane0 = {c.id: c.lane_id for c in cars}
    while t < 60.0 and len(crossed) < len(cars):
        force(eng, LANE, "RED" if t < 8.0 else "GREEN")
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(DT)
        t += DT
        for c in cars:
            if c not in eng.vehicles:
                crossed.setdefault(c.id, round(t - 8.0, 2))
                continue
            sp = abs(eng._vehicle_speed_mps(c))
            step_max = max(step_max, prev[c.id] - sp)
            prev[c.id] = sp
            if c.id not in crossed and (c.lane_id != lane0[c.id]
                                        or c.position * L + 2.25 >= stop):
                crossed[c.id] = round(t - 8.0, 2)
    times = [crossed.get(c.id) for c in cars]
    done = [x for x in times if x is not None]
    out["discharge"] = {
        "standing_gaps_m_before_green": 5.0,
        "front_crosses_line_s_after_green": times,
        "headways_s": [round(b - a, 2) for a, b in zip(done, done[1:])],
        "largest_one_tick_drop_mps": round(step_max, 3),
        "collisions": eng.collision_count_vehicle_vehicle,
        "red_light_violations": eng.signal_compliance.summary()["red_light_violations"],
    }

    return out


def main():
    which = rm.arg("engine", "current")
    se, rn = rm.load_engine(which)
    out = {"engine": which}
    out.update(scenes(se, rn))
    txt = json.dumps(out, indent=1)
    o = rm.arg("out")
    if o:
        os.makedirs(os.path.dirname(o) or ".", exist_ok=True)
        with open(o, "w", encoding="utf-8") as f:
            f.write(txt)
    for k, val in out.items():
        if isinstance(val, dict):
            print(k, {a: b for a, b in val.items() if a != "speed_trace_every_0_25s"})


if __name__ == "__main__":
    main()
