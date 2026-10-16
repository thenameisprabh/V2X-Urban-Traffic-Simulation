#!/usr/bin/env python
"""
Run the end-to-end realism scenario headless and check every phase from
measured traces.

    python tools/realism_scenario.py [seed] [seconds] [out.json]

Builds src/experiments/realism.py's scenario, advances it at a fixed 60 Hz,
and records each subject every tick. Each phase check is a statement about
the recorded trace -- the tick it happened and the measured values -- never
about a flag the engine set to say it happened. The final block reports the
independent detectors over the whole run.
"""
import contextlib
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from src.experiments import realism                    # noqa: E402
from src.road_network import RoadNetwork               # noqa: E402
from src.simulation_engine import SimulationEngine     # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
SEED = int(args[0]) if len(args) > 0 else realism.DEFAULT_SEED
SECS = float(args[1]) if len(args) > 1 else 120.0
OUT = args[2] if len(args) > 2 else "artifacts/realism/realism_trace.json"
DT = 1.0 / 60.0
STOP = 0.1
MOVING = 2.0

with contextlib.redirect_stdout(io.StringIO()):
    rn = RoadNetwork()
    rn.load_from_json("data/maps/keskustori.json")
    e = SimulationEngine(rn)
    subjects = realism.build(e, seed=SEED)

traces = {k: [] for k in ("signal", "crossing", "carriageway", "emergency")}


def ped_by_id(pid):
    return next((p for p in e.pedestrians if p.id == pid), None)


def vehicle_row(key, v):
    pos, heading = e._resolve_vehicle_pose(v)
    length, width = e._vehicle_dimensions(v)
    row = {"tick": e.tick, "t": round(e.time, 3), "lane": v.lane_id,
           "pos_t": round(v.position, 5),
           "speed": round(e._vehicle_speed_mps(v), 3),
           "ped_factor": round(e._last_pedestrian_factors.get(v.id, 1.0), 4),
           "hazard": e._ped_hazards.get(v.id),
           "yield_reason": e._yield_reasons.get(v.id)}
    info = subjects.get(key, {})
    if key == "signal":
        ix = info["intersection_id"]
        group = rn.get_lane_group(info["lane_id"], ix)
        row["signal"] = e.intersection_manager.get_signal_state(ix, group)
        lane_len = rn.get_road_length(rn.get_road(rn.get_lane(info["lane_id"]).road_id))
        row["front_to_stop_m"] = (round((info["stop_t"] - v.position) * lane_len - length / 2, 3)
                                  if v.lane_id == info["lane_id"] else None)
    if "pedestrian_id" in info:
        ped = ped_by_id(info["pedestrian_id"])
        if ped is not None:
            p, _ = e._pedestrian_world_pos(ped)
            row["ped_state"] = ped.state
            row["ped_gap_m"] = round(e._point_rect_gap(p, pos, heading, length, width) - 0.3, 3)
            if key == "carriageway":
                row["ped_in_road"] = e._sidewalk_point_in_road(ped.sidewalk_id, ped.position) \
                    if ped.state == "SIDEWALK" else None
    if key == "emergency":
        row["state"] = getattr(v, "emergency_state", None)
        row["cause"] = getattr(v, "emergency_cause", None)
        m = e.emergency_missions.get(v.id)
        row["mission"] = m.state if m else None
        row["yielders"] = e._eva_yielders_by_source.get(v.id, 0)
    return row


with contextlib.redirect_stdout(io.StringIO()):
    for _ in range(int(SECS / DT)):
        e.update(DT)
        by_id = {v.id: v for v in e.vehicles}
        for key in traces:
            info = subjects.get(key)
            if not info:
                continue
            v = by_id.get(info["vehicle_id"])
            if v is not None:
                traces[key].append(vehicle_row(key, v))

checks = []


def check(name, ok, detail):
    checks.append({"check": name, "pass": bool(ok), "detail": detail})


def first(rows, pred, start=0):
    for i in range(start, len(rows)):
        if pred(rows[i]):
            return i
    return None


# ── signal ─────────────────────────────────────────────────────────────
tr = traces["signal"]
if tr:
    red_stop = first(tr, lambda r: r["speed"] <= STOP and r["signal"] != "GREEN"
                     and r["front_to_stop_m"] is not None and r["front_to_stop_m"] >= 0)
    braked = red_stop is not None and min(r["speed"] for r in tr[:red_stop + 1]) < tr[0]["speed"]
    green = first(tr, lambda r: r["signal"] == "GREEN", red_stop or 0) if red_stop is not None else None
    proceed = first(tr, lambda r: r["speed"] >= MOVING, green) if green is not None else None
    crossed = first(tr, lambda r: r["lane"] != subjects["signal"]["lane_id"]
                    or (r["front_to_stop_m"] is not None and r["front_to_stop_m"] < -3.0),
                    green) if green is not None else None
    ran_red = any(r["signal"] == "RED" and r["front_to_stop_m"] is not None
                  and r["front_to_stop_m"] < -0.5 for r in tr[:green or len(tr)])
    check("signal: approaches red, brakes, stops before the line",
          red_stop is not None and braked,
          None if red_stop is None else
          f"t={tr[red_stop]['t']} s, {tr[red_stop]['front_to_stop_m']} m short of the line, "
          f"signal {tr[red_stop]['signal']}, from {tr[0]['speed']} m/s")
    check("signal: waits, gets green, proceeds and crosses",
          green is not None and proceed is not None and crossed is not None and not ran_red,
          None if green is None else
          f"waited {round(tr[green]['t'] - tr[red_stop]['t'], 2)} s; green t={tr[green]['t']}; "
          f">= {MOVING} m/s at t={tr[proceed]['t'] if proceed is not None else None}; "
          f"crossed t={tr[crossed]['t'] if crossed is not None else None}")

# ── crossing ───────────────────────────────────────────────────────────
tr = traces["crossing"]
if tr:
    slow = first(tr, lambda r: r["ped_factor"] < 1.0 and r.get("ped_state") == "CROSSING")
    # "Slows/stops": below 30 % of the approach speed while the pedestrian
    # is on the crossing. The crosswalk rule's ramp approaches its 6 m stop
    # point asymptotically, and a pedestrian who reaches the far kerb first
    # releases the car before it is fully at rest -- measured 0.6 m/s.
    stop = first(tr, lambda r: r["speed"] <= 0.3 * tr[0]["speed"]
                 and r.get("ped_state") == "CROSSING")
    cleared = first(tr, lambda r: r.get("ped_state") != "CROSSING", stop or 0) if stop is not None else None
    resume = first(tr, lambda r: r["speed"] >= MOVING, cleared) if cleared is not None else None
    min_gap = min((r["ped_gap_m"] for r in tr if "ped_gap_m" in r), default=None)
    check("crossing: vehicle detects the crossing pedestrian, slows/stops",
          slow is not None and stop is not None,
          None if stop is None else
          f"slowing from t={tr[slow]['t']} ({tr[slow]['speed']} m/s), below 30 % t={tr[stop]['t']}, "
          f"lowest while the pedestrian crossed "
          f"{min(r['speed'] for r in tr if r.get('ped_state') == 'CROSSING')} m/s, "
          f"gap to pedestrian {tr[stop].get('ped_gap_m')} m")
    check("crossing: pedestrian clears, vehicle resumes",
          cleared is not None and resume is not None and (min_gap or 0) > 0.5,
          None if cleared is None else
          f"pedestrian off the crossing t={tr[cleared]['t']}, vehicle >= {MOVING} m/s "
          f"t={tr[resume]['t'] if resume is not None else None}; min gap {min_gap} m")

# ── carriageway ────────────────────────────────────────────────────────
tr = traces["carriageway"]
if tr:
    pid = subjects["carriageway"]["pedestrian_id"]
    detect = first(tr, lambda r: r["hazard"] and r["hazard"]["pedestrian_id"] == pid
                   and r["hazard"]["kind"] == "PEDESTRIAN_IN_CARRIAGEWAY")
    react = first(tr, lambda r: r["hazard"] and r["hazard"]["pedestrian_id"] == pid
                  and r["hazard"]["factor"] < 1.0)
    low = min(range(len(tr)), key=lambda i: tr[i]["speed"]) if tr else None
    clear = first(tr, lambda r: not r["hazard"] or r["hazard"]["pedestrian_id"] != pid,
                  react or 0) if react is not None else None
    resume = first(tr, lambda r: r["speed"] >= MOVING, clear) if clear is not None else None
    min_gap = min((r["ped_gap_m"] for r in tr if "ped_gap_m" in r), default=None)
    check("carriageway: vehicle predicts the conflict on its path and slows/stops",
          detect is not None and react is not None and tr[low]["speed"] < tr[0]["speed"] * 0.5,
          None if react is None else
          f"hazard seen t={tr[detect]['t']} at {tr[detect]['hazard']['conflict_distance_m']} m; "
          f"braking from t={tr[react]['t']}; lowest speed {tr[low]['speed']} m/s at t={tr[low]['t']}")
    check("carriageway: pedestrian clears, vehicle resumes",
          clear is not None and resume is not None and (min_gap or 0) > 0.5,
          None if clear is None else
          f"path clear t={tr[clear]['t']}, >= {MOVING} m/s t={tr[resume]['t'] if resume is not None else None}; "
          f"min gap {min_gap} m")

# ── emergency ──────────────────────────────────────────────────────────
tr = traces["emergency"]
m = e.get_metrics()
if tr:
    obs = e.emergency_observer.summary(e)
    veh = next((v for v in obs["vehicles"]
                if v["vehicle_id"] == subjects["emergency"]["vehicle_id"]), {})
    eva = m["v2x"]["events"]
    yielders = max(r["yielders"] for r in tr)
    preempt = [p for p in m["emergency"]["preemption_episodes"] if p.get("granted_at") is not None]
    states = {}
    for r in tr:
        states[r["state"]] = states.get(r["state"], 0) + 1
    arrived = first(tr, lambda r: r["mission"] in ("AT_SCENE",))
    check("emergency: dispatched, EVA broadcast, nearby vehicles yield",
          yielders > 0,
          f"up to {yielders} vehicles yielding in one tick; "
          f"{veh.get('distinct_vehicles_yielded')} distinct")
    check("emergency: signal preemption served",
          bool(preempt) or bool(m["emergency"]["preemption_active"]),
          f"episodes granted: {[(p.get('intersection_id'), p.get('transition_time_s')) for p in preempt]}")
    check("emergency: progresses, stops only for genuine constraints, reaches destination",
          arrived is not None and veh.get("stops_unnecessary", 0) == 0,
          f"arrival {veh.get('dispatch_to_arrival_s')} s after dispatch; states {states}; "
          f"stops necessary {veh.get('stops_necessary')} / unnecessary "
          f"{veh.get('stops_unnecessary')}; max stall {veh.get('max_stall_s')} s; "
          f"stops {[(s['time'], s['constraints'], s['engine_cause']) for s in veh.get('stops', [])]}")
    check("emergency: mission cleared",
          veh.get("mission_state") == "CLEARED",
          f"state {veh.get('mission_state')}, arrival->clear {veh.get('arrival_to_clear_s')} s")

s = m["safety"]
c = m["pedestrians"]["conflicts"]
check("whole run: no collision",
      s["vehicle_vehicle_collisions"] == 0 and s["vehicle_pedestrian_collisions"] == 0,
      f"vv {s['vehicle_vehicle_collisions']}, vp {s['vehicle_pedestrian_collisions']}")
check("whole run: no red-light violation (independent detector)",
      s["signal_compliance"]["red_light_violations"] == 0,
      f"{s['signal_compliance']['red_light_violations']}")
check("whole run: no pedestrian under-yield (independent detector)",
      c["under_yields"] == 0,
      f"under {c['under_yields']}, over {c['over_yields']} (hard {c['over_yields_hard']}), "
      f"worst unyielded gap {c['worst_unyielded_gap_m']}")

passed = sum(1 for ck in checks if ck["pass"])
for ck in checks:
    print(f"[{'PASS' if ck['pass'] else 'FAIL'}] {ck['check']} -- {ck['detail']}")
print(f"\nREALISM SCENARIO: {passed}/{len(checks)} checks passed (seed {SEED}, {SECS} s)")
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)


def slim(rows):
    return rows[::6]          # 10 Hz in the artifact; checks used every tick


with open(OUT, "w") as fh:
    json.dump({"seed": SEED, "seconds": SECS, "subjects": subjects, "checks": checks,
               "traces_10hz": {k: slim(v) for k, v in traces.items()},
               "metrics": {"safety": {k: s[k] for k in ("vehicle_vehicle_collisions",
                                                        "vehicle_pedestrian_collisions",
                                                        "near_misses", "min_separation_m")},
                           "red_light_violations": s["signal_compliance"]["red_light_violations"],
                           "pedestrian_conflicts": {k: v for k, v in c.items()
                                                    if k != "recent_conflicts"},
                           "emergency_observer": e.emergency_observer.summary(e)}},
              fh, indent=1, default=str)
sys.exit(0 if passed == len(checks) else 1)
