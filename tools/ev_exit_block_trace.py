#!/usr/bin/env python
"""
Audit the emergency exit-block hold (the ~6.02 s ambulance stall).

    python tools/ev_exit_block_trace.py [seeds...] [--out=file.json]

Same conditions as tools/emergency_ab.py (40 v / 20 p, 30 s settle,
spawn_emergency_response(None)), current engine only. Every tick records:
  ambulance: lane, t, speed, nearest junction ahead, per-factor breakdown,
             exit-block hold entry (junction, elapsed, blocker), selected
             outgoing lane, upcoming signal
  blocker:   id, lane, position, world pose, speed, stall_time, its own
             factors this tick (captured from _record_v2x_responses),
             its own recorded blockers, whether it is ON the ambulance's
             outgoing lane, its leader, its upcoming stop
Read-only: nothing in the engine is changed; a wrapper around
_record_v2x_responses copies the factor values the engine applied.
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

from src.road_network import RoadNetwork            # noqa: E402
from src.simulation_engine import SimulationEngine  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
SEEDS = [int(a) for a in args] or [7, 11, 1234, 42]
OUT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out=")), None)
DT = 1.0 / 60.0
VEH, PED, SETTLE, MAX_S = 40, 20, 30.0, 250.0


def lane_len(e, lane_id):
    lane = e.road_network.get_lane(lane_id)
    return e.road_network.get_road_length(e.road_network.get_road(lane.road_id))


def run(seed, engine_factory=None):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = (engine_factory or SimulationEngine)(rn)
        e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
        for _ in range(int(SETTLE / DT)):
            e.update(DT)
        d = e.spawn_emergency_response(None)
    ev_id = d["vehicle_id"]
    applied = {}
    orig = e._record_v2x_responses

    def wrap(vehicle, speed_before, eva, eva_src, ica, ped, sig=1.0):
        applied[vehicle.id] = {"eva": round(eva, 3), "eva_src": eva_src,
                               "ica": round(ica, 3), "ped": round(ped, 3),
                               "signal": round(sig, 3)}
        return orig(vehicle, speed_before, eva, eva_src, ica, ped, sig)
    e._record_v2x_responses = wrap

    rows = []
    for _ in range(int(MAX_S / DT)):
        applied.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            e.update(DT)
        ev = next((v for v in e.vehicles if v.id == ev_id), None)
        if ev is None:
            break
        pos, h = e._resolve_vehicle_pose(ev)
        near = None
        for I in e.road_network.intersections:
            ip = I.position
            dist = math.hypot(ip[0] - pos[0], ip[1] - pos[1])
            ahead = (ip[0] - pos[0]) * math.cos(h) + (ip[1] - pos[1]) * math.sin(h) > 0
            if dist < 40 and ahead and (near is None or dist < near[1]):
                near = (I, dist)
        hold = e._exit_block_holds.get(ev_id)
        row = {"tick": e.tick, "t": round(e.time, 3), "lane": ev.lane_id,
               "pos_t": round(ev.position, 4), "arc": ev.turn_arc is not None,
               "xy": [round(pos[0], 2), round(pos[1], 2)],
               "speed": round(e._vehicle_speed_mps(ev), 3),
               "state": getattr(ev, "emergency_state", None),
               "factors": {k: round(v, 3) for k, v in
                           (e._emergency_factor_breakdown.get(ev_id) or {}).items()},
               "junction": near[0].id if near else None,
               "junction_dist": round(near[1], 2) if near else None,
               "hold": list(hold) if hold else None,
               "ev_blockers": e._blocking_sources.get(ev_id),
               "mission_active": ev_id in e.emergency_missions}
        if near:
            row["ev_outgoing_lane"] = e._select_outgoing_lane(near[0], ev.lane_id, ev.id)
            sig = e._get_upcoming_signal(ev)
            row["upcoming_signal"] = [sig[0], round(sig[2], 2)] if sig else None
        if hold:
            b = next((v for v in e.vehicles if v.id == hold[2]), None)
            if b is not None:
                bpos, bh = e._resolve_vehicle_pose(b)
                blk = {
                    "id": b.id, "type": getattr(b, "type", None),
                    "lane": b.lane_id, "pos_t": round(b.position, 4),
                    "arc": b.turn_arc is not None,
                    "xy": [round(bpos[0], 2), round(bpos[1], 2)],
                    "heading_deg": round(math.degrees(bh), 1),
                    "speed": round(e._vehicle_speed_mps(b), 3),
                    "stall_time": round(getattr(b, "stall_time", 0.0), 2),
                    "on_ev_outgoing_lane": b.lane_id == row.get("ev_outgoing_lane"),
                    "applied": applied.get(b.id),
                    "its_blockers": e._blocking_sources.get(b.id),
                    "its_gate_hold": e._exit_block_holds.get(b.id),
                    "its_signal_factor_now": round(e._signal_speed_factor(b), 3),
                }
                if near:
                    blk["dist_to_junction"] = round(math.hypot(
                        bpos[0] - near[0].position[0], bpos[1] - near[0].position[1]), 2)
                ahead = sorted((v for v in e.vehicles if v.lane_id == b.lane_id
                                and v.position > b.position and v.id != b.id),
                               key=lambda v: v.position)
                if ahead:
                    a = ahead[0]
                    blk["leader"] = {
                        "id": a.id,
                        "gap_along_m": round((a.position - b.position) * lane_len(e, b.lane_id), 2),
                        "speed": round(e._vehicle_speed_mps(a), 3),
                        "applied": applied.get(a.id)}
                up = e.road_network.get_upcoming_stop(b.lane_id, b.position)
                blk["upcoming_stop"] = [str(x) for x in up] if up else None
                row["blocker"] = blk
        rows.append(row)
        if ev_id not in e.emergency_missions:
            break
    return {"seed": seed, "ev_id": ev_id, "dispatch": d, "rows": rows,
            "preempt_withdrawals": list(e.preempt_withdrawals),
            "gate_releases": e.emergency_gate_releases}


def summarise(res):
    rows = res["rows"]
    held = [r for r in rows if r["hold"]]
    print(f"== seed {res['seed']}  ev {res['ev_id']}  approach {res['dispatch'].get('lane_id')}  "
          f"gate_releases {res['gate_releases']}  withdrawals {len(res['preempt_withdrawals'])}")
    if not held:
        print("   no exit-block hold")
        return
    first, last = held[0], held[-1]
    print(f"   hold ticks {len(held)}  first t={first['t']} last t={last['t']}  "
          f"junction {first['hold'][0]}  blockers {sorted({r['hold'][2] for r in held})}")
    for r in rows:
        if r["tick"] < first["tick"] - 30 or r["tick"] > last["tick"] + 30:
            continue
        edge = min(abs(r["tick"] - first["tick"]), abs(r["tick"] - last["tick"])) <= 2
        if r["tick"] % 30 and not edge:
            continue
        slim = {k: r.get(k) for k in ("t", "lane", "pos_t", "arc", "speed", "state",
                                       "junction_dist", "hold", "ev_outgoing_lane",
                                       "upcoming_signal", "factors")}
        print("  ", json.dumps(slim))
        if r.get("blocker"):
            print("      blocker", json.dumps(r["blocker"]))
    for w in res["preempt_withdrawals"]:
        print("   withdrawal", w)


if __name__ == "__main__":
    results = [run(s) for s in SEEDS]
    for r in results:
        summarise(r)
    if OUT:
        with open(OUT, "w") as fh:
            json.dump(results, fh, indent=1)
