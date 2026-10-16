#!/usr/bin/env python
"""
Deterministic emergency exit-block scenario (src/experiments/emergency_exit.py),
run on one or more engine versions in ONE process, with a timestamped trace.

    python tools/emergency_exit_scenario.py [seed] [--engines=before,after] [--out=file.json]

Engines:
  before   attic/pre_2026_09_26/simulation_engine.py (the accepted K1 baseline)
  after    src/simulation_engine.py (current)
Both run the SAME builder (current src/experiments/emergency_exit.py) and are
measured by the same independent instruments: the EmergencyObserver from the
CURRENT src/safety (attached from outside), the engine's collision metrics,
the signal-compliance detector, and this tool's own exit-corridor test (a
stationary vehicle whose footprint lies within the ambulance's half-width +
0.6 m of the exit lane's centreline at its landing pose, with a footprint gap
under 3.0 m -- geometry only).

Every phase is derived from the recorded trace, never from an engine flag
saying it happened.
"""
import contextlib
import importlib
import io
import json
import math
import os
import random
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
SEED = int(args[0]) if args else 2026
ENGINES = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--engines=")),
               "before,after").split(",")
OUT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out=")), None)
DT = 1.0 / 60.0
MAX_S = 90.0
STOP, MOVING = 0.1, 2.0


def load(label):
    if label == "after":
        return (importlib.import_module("src.simulation_engine"),
                importlib.import_module("src.road_network"),
                importlib.import_module("src.experiments.emergency_exit"))
    tmp = tempfile.mkdtemp(prefix="eeexit_")
    pkg = os.path.join(tmp, "srcpre")
    shutil.copytree(os.path.join(ROOT, "src"), pkg, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(ROOT, "attic", "pre_2026_09_26", "simulation_engine.py"),
                os.path.join(pkg, "simulation_engine.py"))
    sys.path.insert(0, tmp)
    return (importlib.import_module("srcpre.simulation_engine"),
            importlib.import_module("srcpre.road_network"),
            importlib.import_module("srcpre.experiments.emergency_exit"))


def corridor_blockers(e, ev, junction, out_lane):
    """Independent: vehicles (moving or not) whose footprint is in the
    ambulance's exit corridor within 3.0 m of its landing pose."""
    rn = e.road_network
    lane = rn.get_lane(out_lane)
    road = rn.get_road(lane.road_id)
    L = rn.get_road_length(road)
    half_l, half_w = (x / 2.0 for x in e._vehicle_dimensions(ev))
    base = rn.lane_frame_t(lane, road, junction.position)
    exit_t = min(0.999, base + (10.0 + half_l + 3.0) / L)
    lp, lh = e._landing_pose(ev, out_lane, exit_t)
    c, s = math.cos(lh), math.sin(lh)
    found = []
    for o in e.vehicles:
        if o is ev:
            continue
        op, oh = e._resolve_vehicle_pose(o)
        ol, ow = e._vehicle_dimensions(o)
        if math.hypot(op[0] - lp[0], op[1] - lp[1]) > 20:
            continue
        gap = e._rect_rect_gap(lp, lh, 2 * half_l, 2 * half_w, op, oh, ol, ow)
        if gap >= 3.0:
            continue
        oc, os_ = math.cos(oh), math.sin(oh)
        lats = []
        for fx, fy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            x = op[0] + oc * fx * ol / 2 - os_ * fy * ow / 2
            z = op[1] + os_ * fx * ol / 2 + oc * fy * ow / 2
            lats.append(-(x - lp[0]) * s + (z - lp[1]) * c)
        lat = 0.0 if min(lats) <= 0 <= max(lats) else min(abs(v) for v in lats)
        found.append({"id": o.id, "gap": round(gap, 2), "lateral": round(lat, 2),
                      "speed": round(e._vehicle_speed_mps(o), 2),
                      "in_corridor": lat <= half_w + 0.6})
    return found


def run(label, mods):
    from src.safety.emergency_observer import EmergencyObserver
    eng_mod, rn_mod, builder = mods
    random.seed(SEED)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = rn_mod.RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = eng_mod.SimulationEngine(rn)
        subj = builder.build(e, seed=SEED)
    ev_id = subj["emergency"]["vehicle_id"]
    J = e.road_network.get_intersection(subj["junction"])
    out_lane = subj["emergency"]["exit_lane"]
    ped_a_id = subj["pedestrians"]["hold"]
    ped_b_id = subj["pedestrians"]["route_conflict"]
    obs = EmergencyObserver()
    rows = []
    min_ped_gap = None
    for _ in range(int(MAX_S / DT)):
        with contextlib.redirect_stdout(io.StringIO()):
            e.update(DT)
        obs.observe(e)
        by_id = {v.id: v for v in e.vehicles}
        ev = by_id.get(ev_id)
        peds = {p.id: p for p in e.pedestrians}
        row = {"tick": e.tick, "t": round(e.time, 3)}
        if ev is not None:
            pos, h = e._resolve_vehicle_pose(ev)
            L, W = e._vehicle_dimensions(ev)
            group = e.road_network.get_lane_group(subj["emergency"]["lane_id"], J.id)
            f = e._emergency_factor_breakdown.get(ev_id) or {}
            row.update({
                "lane": ev.lane_id, "speed": round(e._vehicle_speed_mps(ev), 3),
                "xy": [round(pos[0], 2), round(pos[1], 2)],
                "dist_J": round(math.hypot(pos[0] - J.position[0], pos[1] - J.position[1]), 2),
                "state": getattr(ev, "emergency_state", None),
                "cause": getattr(ev, "emergency_cause", None),
                "gate": round(f.get("gate", 1.0), 3), "ped_f": round(f.get("pedestrian", 1.0), 3),
                "veh_f": round(f.get("vehicle", 1.0), 3), "sig_f": round(f.get("signal", 1.0), 3),
                "hold": list(e._exit_block_holds.get(ev_id) or []) or None,
                "signal": e.intersection_manager.get_signal_state(J.id, group),
                "preempt": e.intersection_manager.is_emergency_active(J.id),
                "mission": (e.emergency_missions[ev_id].state
                            if ev_id in e.emergency_missions else "CLEARED"),
                "yielders": e._eva_yielders_by_source.get(ev_id, 0),
                "hazard": e._ped_hazards.get(ev_id),
            })
            if ev.lane_id == subj["emergency"]["lane_id"]:
                row["corridor"] = corridor_blockers(e, ev, J, out_lane)
            for pid in (ped_a_id, ped_b_id):
                p = peds.get(pid)
                if p is None:
                    continue
                pp, _ = e._pedestrian_world_pos(p)
                g = e._point_rect_gap(pp, pos, h, L, W) - 0.3
                row[pid] = {"state": p.state, "gap": round(g, 2),
                            "progress": round(p.cross_progress, 3) if p.state == "CROSSING" else None}
            for p in e.pedestrians:
                pp, _ = e._pedestrian_world_pos(p)
                g = e._point_rect_gap(pp, pos, h, L, W) - 0.3
                if min_ped_gap is None or g < min_ped_gap:
                    min_ped_gap = g
        row["queue"] = {vid: (round(e._vehicle_speed_mps(by_id[vid]), 2)
                              if vid in by_id else None)
                        for vid in subj["exit_queue"]["vehicle_ids"]}
        row["queue_eva"] = {vid: e._yield_reasons.get(vid)
                            for vid in subj["exit_queue"]["vehicle_ids"]}
        b = by_id.get(subj["beside"]["vehicle_id"])
        if b is not None:
            bp, _ = e._resolve_vehicle_pose(b)
            row["beside"] = {"speed": round(e._vehicle_speed_mps(b), 2),
                             "xy": [round(bp[0], 2), round(bp[1], 2)]}
        rows.append(row)
        if ev is None or ev_id not in e.emergency_missions:
            break
    m = e.get_metrics()
    s = m["safety"]
    summ = obs.summary(e)
    veh = next((v for v in summ["vehicles"] if v["vehicle_id"] == ev_id), {})
    eva_events = [x.to_dict() for x in e.v2x_events._all_events()
                  if x.type == "EVA" and x.trigger_id == ev_id]
    return {
        "engine": label, "rows": rows, "subjects": subj,
        "observer": veh,
        "metrics": {
            "vv_collisions": s["vehicle_vehicle_collisions"],
            "vp_collisions": s["vehicle_pedestrian_collisions"],
            "red_light_violations": s["signal_compliance"]["red_light_violations"],
            "emergency_exceptions": s["signal_compliance"].get("emergency_exceptions"),
            "ped_under_yields": m["pedestrians"]["conflicts"]["under_yields"],
            "v2x_total_events": m["v2x"]["events"]["total_events"],
            "v2x_total_responses": m["v2x"]["events"]["total_responses"],
            "eva_events": len(eva_events),
            "eva_responses": sum(len(x.get("responders", []) or []) if isinstance(
                x.get("responders"), list) else x.get("responder_count", 0) or 0
                for x in eva_events),
            "eva_receivers_max": max((x.get("receivers", 0) for x in eva_events), default=0),
            "preemption_episodes": m["emergency"]["preemption_episodes"],
            "preempt_withdrawals": m["emergency"].get("preempt_withdrawal_count"),
            "emergency_gate_releases": m["emergency"].get("emergency_gate_releases"),
            "min_ev_ped_gap_m": None if min_ped_gap is None else round(min_ped_gap, 3),
        },
    }


SUBJECTS_FALLBACK = {
    "junction": "intersection_north",
    "emergency": {"vehicle_id": "vehicle_9001", "lane_id": "lane_main_ns_1",
                  "exit_lane": "lane_aleks_1"},
    "pedestrians": {"hold": "ped_exit_hold", "route_conflict": "ped_route_conflict"},
    "exit_queue": {"vehicle_ids": [f"exitq_{k}" for k in range(8)]},
    "beside": {"vehicle_id": "beside_0"}}


def first(rows, pred, start=0):
    for i in range(start, len(rows)):
        if pred(rows[i]):
            return i
    return None


def sequence(res):
    """Derive the expected event sequence, with timestamps, from the trace."""
    rows = res["rows"]
    subj = res["subjects"]
    a_id = subj["pedestrians"]["hold"]
    b_id = subj["pedestrians"]["route_conflict"]
    out_lane = subj["emergency"]["exit_lane"]
    ev = []

    def add(name, i, detail=""):
        ev.append({"event": name, "t": rows[i]["t"] if i is not None else None,
                   "detail": detail})
        return i

    add("AMBULANCE DISPATCHED", 0, f"{subj['emergency']['vehicle_id']} on "
        f"{subj['emergency']['lane_id']}, {rows[0].get('dist_J')} m from {subj['junction']}")
    i_yield = first(rows, lambda r: r.get("yielders", 0) > 0)
    add("EVA BROADCAST / NORMAL VEHICLES YIELD", i_yield,
        f"{max(r.get('yielders', 0) for r in rows)} vehicles yielding at peak")
    i_pre = first(rows, lambda r: r.get("preempt"))
    add("SIGNAL PREEMPTION REQUESTED", i_pre)
    i_green = first(rows, lambda r: r.get("preempt") and r.get("signal") == "GREEN")
    add("AMBULANCE APPROACH GREEN", i_green)
    i_hold = first(rows, lambda r: r.get("hold"))
    if i_hold is not None:
        r = rows[i_hold]
        add("EXIT HOLD BEGINS", i_hold, f"gate 0, blocker {r['hold'][2]}, "
            f"{r['dist_J']} m from junction; corridor test: {r.get('corridor')}")
    i_clear = first(rows, lambda r: r.get("corridor") is not None
                    and not any(c["in_corridor"] for c in r["corridor"]), i_hold or 0) \
        if i_hold is not None else None
    add("EXIT CORRIDOR CLEARS (no vehicle, moving or not, in it)", i_clear,
        "" if i_clear is None else f"vehicles beside (not in) the corridor: "
        f"{[c for c in rows[i_clear].get('corridor') or [] if not c['in_corridor']]}")
    i_release = first(rows, lambda r: r.get("gate", 1.0) >= 1.0 and r.get("lane") == subj["emergency"]["lane_id"],
                      i_hold) if i_hold is not None else None
    add("GATE RELEASES", i_release)
    i_commit = first(rows, lambda r: r.get("lane") == out_lane)
    add("AMBULANCE PROCEEDS (turn committed)", i_commit)
    # The conflict: the ambulance's APPLIED pedestrian factor is binding
    # (< 1) while pedestrian B is on the crossing within 12 m of its body --
    # whichever pedestrian rule produced it (predicted-path hazard or the
    # turning rule, which still applies to emergency vehicles on an arc).
    def b_binding(r):
        b = r.get(b_id) or {}
        return (r.get("ped_f", 1.0) < 1.0 and b.get("state") == "CROSSING"
                and b.get("gap", 99) < 12.0)
    i_conf = first(rows, b_binding, i_commit) if i_commit is not None else None
    add("PEDESTRIAN CONFLICT (pedestrian B binding the ambulance)", i_conf,
        "" if i_conf is None else f"cause {rows[i_conf].get('cause')}, "
        f"B {rows[i_conf].get(b_id)}, A {rows[i_conf].get(a_id)}")
    if i_conf is not None:
        i_ok = first(rows, lambda r: not b_binding(r), i_conf)
        seg = rows[i_conf:(i_ok or len(rows))]
        low = min(seg, key=lambda r: r.get("speed", 99))
        add("AMBULANCE SLOWS (lowest speed while constrained)", rows.index(low),
            f"{low['speed']} m/s, state {low['state']}, gap to B {low.get(b_id, {}).get('gap')} m")
        add("PEDESTRIAN CLEARS THE PATH (factor back to 1)", i_ok)
        i_res = first(rows, lambda r: r.get("speed", 0) >= MOVING and r.get("state") == "EMERGENCY_PRIORITY",
                      i_ok or i_conf)
        add("AMBULANCE RESUMES PRIORITY (state PRIORITY, >= 2 m/s)", i_res,
            "" if i_res is not None or i_ok is None else
            "not before destination; binding constraints after the pedestrian cleared: "
            + str(sorted({r.get("cause") for r in rows[i_ok:] if r.get("cause")})))
    # A cleared ambulance is removed from the simulation, so the destination
    # is the first row with no ambulance in it.
    i_dest = first(rows, lambda r: "lane" not in r)
    add("DESTINATION (mission cleared, vehicle retired)", i_dest,
        "" if i_dest is not None else f"not reached by t={rows[-1]['t']}")
    return ev


def hold_stats(res):
    rows = res["rows"]
    held = [r for r in rows if r.get("hold") and r.get("gate", 1.0) < 1.0]
    beside_only = [r for r in held if r.get("corridor") is not None
                   and not any(c["in_corridor"] and c.get("speed", 0) <= 0.05
                               for c in r["corridor"])]
    return {"exit_hold_s": round(len(held) * DT, 3),
            "exit_hold_beside_only_s": round(len(beside_only) * DT, 3),
            "exit_hold_genuine_s": round((len(held) - len(beside_only)) * DT, 3)}


def main():
    if "--from-json" in sys.argv:
        with open(OUT) as fh:
            saved = json.load(fh)
        for run_ in saved["runs"]:
            res = {"rows": run_["trace"], "subjects": run_.get("subjects") or SUBJECTS_FALLBACK}
            run_["sequence"] = sequence(res)
            print(f"\n===== engine {run_['engine']} (re-derived) =====")
            for s_ in run_["sequence"]:
                print(f"  {str(s_['t']):>8s}  {s_['event']:52s} {s_['detail']}")
        with open(OUT, "w") as fh:
            json.dump(saved, fh, indent=1, default=str)
        return
    out = []
    for label in ENGINES:
        res = run(label, load(label))
        seq = sequence(res)
        hs = hold_stats(res)
        obs = res["observer"]
        print(f"\n===== engine {label}  seed {SEED} =====")
        for s_ in seq:
            print(f"  {str(s_['t']):>8s}  {s_['event']:52s} {s_['detail']}")
        summary = {
            "dispatch_to_arrival_s": obs.get("dispatch_to_arrival_s"),
            "arrival_to_clear_s": obs.get("arrival_to_clear_s"),
            "max_stall_s": obs.get("max_stall_s"),
            "stops_necessary": obs.get("stops_necessary"),
            "stops_unnecessary": obs.get("stops_unnecessary"),
            "stops": [{k: s_[k] for k in ("time", "necessary", "constraints",
                                           "engine_cause", "duration_s")}
                      for s_ in obs.get("stops", [])],
            "vehicles_yielded": obs.get("distinct_vehicles_yielded"),
            **hs, **{k: v for k, v in res["metrics"].items() if k != "preemption_episodes"},
            "preemption_transition_s": [p.get("transition_time_s")
                                        for p in res["metrics"]["preemption_episodes"]],
        }
        print("  summary:", json.dumps(summary))
        out.append({"engine": label, "sequence": seq, "summary": summary,
                    "subjects": res["subjects"], "trace": res["rows"]})
    if OUT:
        with open(OUT, "w") as fh:
            json.dump({"seed": SEED, "runs": out}, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
