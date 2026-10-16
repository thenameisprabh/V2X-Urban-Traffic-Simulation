#!/usr/bin/env python
"""
What vehicles do on YELLOW, at full tick resolution.

    python tools/yellow_behaviour_trace.py [VEH] [PED] [SECS] [SEED] [--out=f.json]

Priority 5 of the 2026-09-27 brief asks for two behaviours to be shown:

  C  a vehicle that can still stop safely STOPS on yellow
  D  a vehicle already committed CONTINUES

`tools/browser_signal_demo.py` shows the rest of the sequence in the live
browser, where a human can watch it. It cannot reliably catch these two: it
samples the HTTP API, and on a loaded machine that fell to 0.33 Hz against a
4.0 s yellow (measured: 49 samples in 150 s), so a phase could begin and end
between two samples. Sampling loss is a property of the observer, not of the
behaviour, so the behaviour is measured here instead -- headless, every tick,
nothing missed.

For every YELLOW onset at every signalised junction, each vehicle approaching
on that group is recorded with its distance to the stop line and its speed,
and classified by the same criterion the engine's own yield logic uses:

    stopping distance = v * REACTION_S + v^2 / (2 * COMFORTABLE_DECEL)

    can stop      -> it should come to rest short of the line
    cannot stop   -> it is inside the dilemma zone and should continue

Then it is followed to the end of the phase and what it actually did is
recorded. The independent signal-compliance detector's own counters are
reported alongside, and any red-light violation fails the run: "it continued"
is only acceptable behaviour while the light is still yellow.
"""
import contextlib
import io
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from src.road_network import RoadNetwork                  # noqa: E402
from src.simulation_engine import SimulationEngine        # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
VEH = int(args[0]) if args else 70
PED = int(args[1]) if len(args) > 1 else 40
SECS = float(args[2]) if len(args) > 2 else 240.0
SEED = int(args[3]) if len(args) > 3 else 1234
OUT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out=")), None)
DT = 1.0 / 60.0

# Same model the engine's own signal onset uses.
REACTION_S, COMFORTABLE_DECEL = 0.4, 3.0
STOPPED_MPS = 0.2
MOVING_MPS = 2.0


def stopping_distance(v):
    return v * REACTION_S + v * v / (2.0 * COMFORTABLE_DECEL)


def main():
    random.seed(SEED)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        engine = SimulationEngine(rn)
        engine.spawn_agents({"vehicles": VEH, "pedestrians": PED})

        im = engine.intersection_manager
        prev_state = {}
        pending = []           # entries still being followed to a resolution
        stopped_cases, continued_cases = [], []
        unexpected_stop, unexpected_continue = [], []
        unresolved = 0

        # Each vehicle caught by a yellow is followed until it RESOLVES --
        # it either crosses the stop line or comes to rest short of it --
        # rather than only to the end of the yellow phase. A vehicle that
        # brakes on yellow is usually still rolling when the phase ends and
        # comes to rest during the red that follows; judging it at the phase
        # boundary recorded that as neither behaviour (measured: 0 "could
        # stop and stopped" in 120 s, against 250 valid stops counted by the
        # independent compliance detector over a comparable window).
        RESOLVE_S = 12.0

        for _ in range(int(SECS / DT)):
            engine.update(DT)
            by_id = {v.id: v for v in engine.vehicles}

            still = []
            for e in pending:
                v = by_id.get(e["vehicle"])
                e["ticks_left"] -= 1
                if v is None:
                    unresolved += 1
                    continue
                speed_now = abs(engine._vehicle_speed_mps(v))
                crossed = (v.lane_id != e["lane_id"]
                           or v.position > e["stop_t"])
                rec = {k: val for k, val in e.items()
                       if k not in ("stop_t", "lane_id", "ticks_left")}
                rec["speed_after_mps"] = round(speed_now, 2)
                if crossed:
                    rec["resolution"] = "crossed"
                    (continued_cases if not e["can_stop"]
                     else unexpected_continue).append(rec)
                    continue
                if speed_now < STOPPED_MPS:
                    rec["resolution"] = "stopped short of the line"
                    (stopped_cases if e["can_stop"]
                     else unexpected_stop).append(rec)
                    continue
                if e["ticks_left"] > 0:
                    still.append(e)
                else:
                    unresolved += 1
            pending = still

            for ix in rn.intersections:
                for group in ("NS", "EW"):
                    key = (ix.id, group)
                    state = im.get_signal_state(ix.id, group)
                    was = prev_state.get(key)
                    prev_state[key] = state
                    if not (state == "YELLOW" and was != "YELLOW"):
                        continue
                    watched = {e["vehicle"] for e in pending}
                    for v in engine.vehicles:
                        if v.type == "emergency" or v.id in watched:
                            continue   # emergency vehicles have their own policy
                        if rn.get_lane_group(v.lane_id, ix.id) != group:
                            continue
                        stop = next((t for i, t in
                                     rn.lane_stops.get(v.lane_id, [])
                                     if i == ix.id), None)
                        if stop is None or v.position > stop:
                            continue
                        lane = rn.get_lane(v.lane_id)
                        road = rn.get_road(lane.road_id)
                        road_len = rn.get_road_length(road)
                        d = (stop - v.position) * road_len
                        speed = abs(engine._vehicle_speed_mps(v))
                        if speed < MOVING_MPS or d > 60.0:
                            continue
                        pending.append({
                            "vehicle": v.id, "junction": ix.id,
                            "group": group, "time": round(engine.time, 2),
                            "distance_m": round(d, 2),
                            "speed_mps": round(speed, 2),
                            "stopping_distance_m": round(stopping_distance(speed), 2),
                            "can_stop": stopping_distance(speed) <= d,
                            "stop_t": stop, "lane_id": v.lane_id,
                            "ticks_left": int(RESOLVE_S / DT),
                        })

        metrics = engine.get_metrics()["safety"]
        compliance = metrics["signal_compliance"]

    report = {
        "config": {"vehicles": VEH, "pedestrians": PED, "seconds": SECS,
                   "seed": SEED},
        "C_could_stop_and_stopped": len(stopped_cases),
        "D_could_not_stop_and_continued": len(continued_cases),
        "could_stop_but_continued": len(unexpected_continue),
        "could_not_stop_but_stopped": len(unexpected_stop),
        "unresolved_within_window": unresolved,
        "examples_could_stop_but_continued": unexpected_continue[:5],
        "examples_C": stopped_cases[:5],
        "examples_D": continued_cases[:5],
        "compliance": compliance,
        "collisions_vv": metrics["vehicle_vehicle_collisions"],
        "collisions_vp": metrics["vehicle_pedestrian_collisions"],
    }
    ok = (report["C_could_stop_and_stopped"] > 0
          and report["D_could_not_stop_and_continued"] > 0
          and compliance["red_light_violations"] == 0)
    report["ok"] = ok

    print(f"YELLOW behaviour, {VEH} v / {PED} p, {SECS:.0f} s, seed {SEED}\n")
    print(f"  C  could stop safely, and stopped        {report['C_could_stop_and_stopped']}")
    print(f"  D  could not stop safely, and continued  {report['D_could_not_stop_and_continued']}")
    print(f"     could stop but continued anyway       {report['could_stop_but_continued']}")
    print(f"     could not stop but stopped anyway     {report['could_not_stop_but_stopped']}")
    print(f"     unresolved inside the follow window   {report['unresolved_within_window']}")
    print()
    print(f"  red-light violations        {compliance['red_light_violations']}")
    print(f"  committed yellow crossings  {compliance['committed_yellow_crossings']}")
    print(f"  yellow crossings            {compliance['yellow_crossings']}")
    print(f"  collisions v-v / v-p        {report['collisions_vv']} / {report['collisions_vp']}")
    for e in stopped_cases[:2]:
        print(f"\n  C: {e['vehicle']} at {e['junction']} {e['group']}, "
              f"{e['distance_m']} m out at {e['speed_mps']} m/s "
              f"(needs {e['stopping_distance_m']} m) -> stopped")
    for e in continued_cases[:2]:
        print(f"  D: {e['vehicle']} at {e['junction']} {e['group']}, "
              f"{e['distance_m']} m out at {e['speed_mps']} m/s "
              f"(needs {e['stopping_distance_m']} m) -> continued through")
    print(f"\nboth yellow behaviours observed, no red-light violations: {ok}")
    if OUT:
        with open(OUT, "w") as fh:
            json.dump(report, fh, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
