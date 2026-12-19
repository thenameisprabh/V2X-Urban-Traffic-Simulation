#!/usr/bin/env python
"""
Faithful, read-only replay of tools/realism_health.py for one seed, with a
per-tick trace of chosen vehicles.

    python replay_trace.py --seed=99 --engine=<path to simulation_engine.py>
        --seconds=320 --focus=vehicle_0057:200:280,vehicle_0054:260:320
        --out=<trace.jsonl>

Engine: a copy of src/ with simulation_engine.py replaced by --engine
(default: the current file), imported as a separate package. Nothing in the
project is written. The loop is realism_health.main's loop, line for line
(set_population, dispatch 120/360, Recorder.step, per-vehicle pose reads),
so the RNG stream and the order of engine calls are the same. Hooks wrap
engine methods and only read state.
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

ROOT = r"f:\Projects\keskustori-v2x"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import tools.realism_metrics as rm  # noqa: E402

seed = int(rm.arg("seed", "7"))
eng_file = rm.arg("engine")
secs = float(rm.arg("seconds", "620"))
out_path = rm.arg("out")
focus = {}
for item in (rm.arg("focus", "") or "").split(","):
    if item:
        vid, a, b = item.split(":")
        focus[vid] = (float(a), float(b))
COARSE_S = 1.0

tmp = tempfile.mkdtemp(prefix="replay_", dir=os.path.dirname(os.path.abspath(__file__)))
pkg = os.path.join(tmp, "srcreplay")
shutil.copytree(os.path.join(ROOT, "src"), pkg, ignore=shutil.ignore_patterns("__pycache__"))
if eng_file:
    shutil.copy(eng_file, os.path.join(pkg, "simulation_engine.py"))
sys.path.insert(0, tmp)
se = importlib.import_module("srcreplay.simulation_engine")
rn = importlib.import_module("srcreplay.road_network")

out = open(out_path, "w", encoding="utf-8")


def emit(rec):
    out.write(json.dumps(rec, default=str) + "\n")


eng = rm.make(se, rn)
random.seed(seed)
with contextlib.redirect_stdout(io.StringIO()):
    eng.set_population(vehicles=70, pedestrians=40)
emit({"kind": "meta", "seed": seed, "engine": eng_file or "current", "seconds": secs,
      "focus": focus, "n_veh": len(eng.vehicles), "n_ped": len(eng.pedestrians)})

# ── read-only hooks ──────────────────────────────────────────────────────
applied = {}
_orig_rec = eng._record_v2x_responses


def _rec(vehicle, sb, eva, src, ica, ped, sig=1.0):
    applied[vehicle.id] = {"eva": round(eva, 3), "ica": round(ica, 3),
                           "ped": round(ped, 3), "signal": round(sig, 3)}
    return _orig_rec(vehicle, sb, eva, src, ica, ped, sig)


eng._record_v2x_responses = _rec

dl_factors = {}
_orig_dl = eng._resolve_deadlocks


def _dl(dt, clearance_factors, other_factors):
    for vid in focus:
        dl_factors[vid] = (clearance_factors.get(vid), other_factors.get(vid))
    grants = _orig_dl(dt, clearance_factors, other_factors)
    for vid in focus:
        dl_factors[vid] = dl_factors[vid] + (grants.get(vid),)
    return grants


eng._resolve_deadlocks = _dl


def in_window(vid):
    w = focus.get(vid)
    return w is not None and w[0] <= eng.time <= w[1]


COUNTERS = ("turn_arc_stall_releases", "turn_arc_last_resort_releases",
            "turn_arc_stall_reverse_ticks", "turn_arc_stall_pedestrian_wait_ticks",
            "turn_arc_stall_release_blocked_ticks", "turn_arc_stall_recoveries")
_orig_asr = eng._arc_stall_recover


def _asr(vehicle, dt):
    watch = vehicle.id in focus or vehicle.stall_time >= se.TURN_ARC_LAST_RESORT_RELEASE_S - 1.0
    if not watch:
        return _orig_asr(vehicle, dt)
    box = {}
    try:
        return _asr_traced(vehicle, dt, box)
    except Exception as ex:  # trace failure must never change the run
        emit({"kind": "trace_error", "where": "asr", "t": eng.time, "vehicle": vehicle.id, "err": repr(ex)})
        if not box.get("called"):
            return _orig_asr(vehicle, dt)


def _asr_traced(vehicle, dt, box):
    c0 = {k: getattr(eng, k, 0) for k in COUNTERS}
    pos0, h0 = eng._resolve_vehicle_pose(vehicle)
    lane_pos, lane_h = eng._landing_pose(vehicle, vehicle.lane_id, vehicle.position)
    arc = vehicle.turn_arc
    prog = ((vehicle.position - arc['start_t']) / max(1e-9, arc['end_t'] - arc['start_t'])) if arc else None
    blocker = eng._arc_release_blocker(vehicle)
    st = vehicle.stall_time
    prev_blk = dict((getattr(eng, '_prev_blocking_sources', {}) or {}).get(vehicle.id) or {})
    pedf = eng._last_pedestrian_factors.get(vehicle.id, 1.0)
    box["called"] = True
    r = _orig_asr(vehicle, dt)
    pos1, h1 = eng._resolve_vehicle_pose(vehicle)
    dc = {k: getattr(eng, k, 0) - c0[k] for k in COUNTERS if getattr(eng, k, 0) != c0[k]}
    branch = ("LAST_RESORT" if dc.get("turn_arc_last_resort_releases") else
              "RELEASE_BOUNDED" if dc.get("turn_arc_stall_releases") else
              "PED_WAIT" + ("+REVERSE" if dc.get("turn_arc_stall_reverse_ticks") else "")
              if dc.get("turn_arc_stall_pedestrian_wait_ticks") else
              "REVERSE" if dc.get("turn_arc_stall_reverse_ticks") else
              "BLOCKED_HOLD" if dc.get("turn_arc_stall_release_blocked_ticks") else "OTHER")
    if branch != "PED_WAIT" or vehicle.id in focus and in_window(vehicle.id) or branch == "LAST_RESORT":
        emit({"kind": "arc_stall_recover", "t": round(eng.time, 4), "vehicle": vehicle.id,
              "branch": branch, "stall_s": round(st, 3), "arc_prog": None if prog is None else round(prog, 4),
              "arc_turn": arc.get('turn') if arc else None, "iid": arc.get('intersection_id') if arc else None,
              "from_lane": arc.get('from_lane') if arc else None, "lane": vehicle.lane_id,
              "pose_before": [round(pos0[0], 3), round(pos0[1], 3), round(math.degrees(h0), 2)],
              "lane_pose": None if lane_pos is None else [round(lane_pos[0], 3), round(lane_pos[1], 3),
                                                          round(math.degrees(lane_h), 2)],
              "arc_to_lane_m": None if lane_pos is None else round(math.dist(pos0, lane_pos), 3),
              "landing_blocker": blocker, "prev_blockers": {k: round(v, 3) for k, v in prev_blk.items()},
              "last_ped_factor": round(pedf, 3),
              "pose_after": [round(pos1[0], 3), round(pos1[1], 3), round(math.degrees(h1), 2)],
              "moved_m": round(math.dist(pos0, pos1), 3), "arc_after": vehicle.turn_arc is not None,
              "counters": dc})
    return r


eng._arc_stall_recover = _asr

_orig_rb = eng._rollback_unstarted_turn


def _rb(vehicle):
    try:
        pos0, h0 = eng._resolve_vehicle_pose(vehicle)
        arc = dict(vehicle.turn_arc or {})
    except Exception:
        pos0, arc = None, {}
    try:
        ok = _orig_rb(vehicle)
    except Exception as ex:      # logged, then re-raised: the engine sees exactly what it would have
        emit({"kind": "rollback_exception", "t": round(eng.time, 4), "vehicle": vehicle.id,
              "err": repr(ex), "arc_turn": arc.get('turn'), "iid": arc.get('intersection_id'),
              "from_lane": arc.get('from_lane'), "lane": vehicle.lane_id,
              "stall_s": round(vehicle.stall_time, 2)})
        raise
    if ok:
        try:
            pos1, h1 = eng._resolve_vehicle_pose(vehicle)
            emit({"kind": "rollback", "t": round(eng.time, 4), "vehicle": vehicle.id,
                  "stall_s": round(vehicle.stall_time, 2), "iid": arc.get('intersection_id'),
                  "from_lane": arc.get('from_lane'),
                  "moved_m": None if pos0 is None else round(math.dist(pos0, pos1), 3)})
        except Exception as ex:
            emit({"kind": "trace_error", "where": "rb", "err": repr(ex)})
    return ok


eng._rollback_unstarted_turn = _rb

_orig_hold = eng._hold_refused_turn


def _hold(vehicle, stop_t, old_len, must_turn):
    e0 = eng.refused_turn_hold_expiries
    r = _orig_hold(vehicle, stop_t, old_len, must_turn)
    if vehicle.id in focus or eng.refused_turn_hold_expiries != e0:
        try:
            emit({"kind": "refused_turn", "t": round(eng.time, 4), "vehicle": vehicle.id,
              "lane": vehicle.lane_id, "must_turn": must_turn,
              "reason": getattr(eng, '_arc_refusal_reason', None),
              "hold": getattr(vehicle, 'refused_turn_hold', None),
              "expired": eng.refused_turn_hold_expiries != e0})
        except Exception as ex:
            emit({"kind": "trace_error", "where": "hold", "err": repr(ex)})
    return r


eng._hold_refused_turn = _hold


# ── focus state ──────────────────────────────────────────────────────────
def lane_len(v):
    _l, _r, L = eng._lane_and_length(v)
    return L


def signal_for(v):
    stop = eng.road_network.get_upcoming_stop(v.lane_id, v.position)
    if not stop:
        return None
    iid, t_stop = stop
    group = eng.road_network.get_lane_group(v.lane_id, iid)
    ph = eng.intersection_manager.get_phase_info(iid) or {}
    L = lane_len(v)
    return {"iid": iid, "group": group, "to_line_m": round((t_stop - v.position) * L, 2),
            "state": eng.intersection_manager.get_signal_state(iid, group),
            "phase": ph.get("phase_name"), "elapsed": round(ph.get("elapsed_time") or 0, 2),
            "duration": ph.get("duration")}


def state(v):
    pos, h = eng._resolve_vehicle_pose(v)
    L, W = eng._vehicle_dimensions(v)
    arc = v.turn_arc
    near_v = []
    for o in eng.vehicles:
        if o is v:
            continue
        opos, oh = eng._resolve_vehicle_pose(o)
        if opos is None or math.dist(opos, pos) > 20:
            continue
        ol, ow = eng._vehicle_dimensions(o)
        g = eng._rect_rect_gap(pos, h, L, W, opos, oh, ol, ow)
        near_v.append((round(g, 2), o.id, o.lane_id, round(eng._vehicle_speed_mps(o), 2),
                       None if o.turn_arc is None else o.turn_arc.get('from_lane'),
                       round(o.stall_time, 1)))
    near_v.sort()
    near_p = []
    for p in eng.pedestrians:
        pp = eng._pedestrian_world_pos(p)[0]
        if pp is None or math.dist(pp, pos) > 15:
            continue
        near_p.append((round(eng._point_rect_gap(pp, pos, h, L, W) - 0.3, 2), p.id,
                       p.state, getattr(p, 'crosswalk_id', None)))
    near_p.sort()
    groups = [g for g in eng._deadlock_groups if v.id in g.get("members", ())]
    claim = v.creep_claim
    return {
        "kind": "focus", "t": round(eng.time, 4), "vehicle": v.id, "type": v.type,
        "lane": v.lane_id, "pos_t": round(v.position, 6), "s_m": round(v.position * lane_len(v), 2),
        "xy": [round(pos[0], 3), round(pos[1], 3)], "hdg": round(math.degrees(h), 2),
        "speed": round(eng._vehicle_speed_mps(v), 3), "base_speed": round(v.base_speed, 4),
        "stall_s": round(v.stall_time, 2),
        "arc": None if arc is None else {
            "iid": arc.get('intersection_id'), "turn": arc.get('turn'), "from_lane": arc.get('from_lane'),
            "prog": round((v.position - arc['start_t']) / max(1e-9, arc['end_t'] - arc['start_t']), 4),
            "v_turn": arc.get('v_turn')},
        "gating": getattr(v, 'turn_arc_gating', None),
        "arc_recovery": getattr(v, 'arc_stall_recovery', None) is not None,
        "creep_claim": None if not claim else {"blockers": sorted(claim.get('blockers', ())),
                                               "age": round(claim.get('age', 0), 2)},
        "refused_hold": getattr(v, 'refused_turn_hold', None),
        "applied": applied.get(v.id), "dl_clear_other_grant": dl_factors.get(v.id),
        "blockers": {k: round(g, 3) for k, g in (eng._blocking_sources.get(v.id) or {}).items()},
        "gate_hold": eng._gate_holds.get(v.id), "exit_hold": eng._exit_block_holds.get(v.id),
        "crossing_gate_hold": eng._crossing_gate_holds.get(v.id),
        "last_ped_factor": eng._last_pedestrian_factors.get(v.id),
        "ped_hazard": eng._ped_hazards.get(v.id),
        "deadlock_group": groups or None,
        "signal": signal_for(v),
        "ev_yield": getattr(v, 'emergency_yield', None), "lat": round(getattr(v, 'lateral_offset', 0.0), 3),
        "near_vehicles": near_v[:5], "near_peds": near_p[:4],
    }


# ── realism_health.main loop, verbatim apart from the trace calls ───────
rec = rm.Recorder(eng)
teleports = []
snaps = []
prev = {}
max_stall = 0.0
max_stall_id = None
ev_ids = []
ev_log = {}
t = 0.0
next_dispatch = [120.0, 360.0]
last_coarse = {}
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
                           "cur_stop": 0.0, "gone": None, "stops": []}
            emit({"kind": "ev_dispatch", "t": round(t, 2), "vehicle": vid})
    applied.clear()
    dl_factors.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        eng.update(rm.DT)
    for line in buf.getvalue().splitlines():
        if "❌" in line:
            emit({"kind": "engine_error", "t": round(eng.time, 4), "line": line.strip()})
    t += rm.DT
    rec.step()
    for v in eng.vehicles:
        pos, rot = eng._resolve_vehicle_pose(v)
        p = prev.get(v.id)
        if p is not None:
            d = math.hypot(pos[0] - p[0][0], pos[1] - p[0][1])
            if d > 2.0:
                tp = {"t": round(t, 2), "vehicle": v.id, "jump_m": round(d, 2),
                      "arc_before": p[2], "arc_now": v.turn_arc is not None,
                      "lane_before": p[3], "lane_now": v.lane_id}
                teleports.append(tp)
                emit(dict(tp, kind="teleport", t_engine=round(eng.time, 4),
                          from_pose=[round(p[0][0], 3), round(p[0][1], 3), round(math.degrees(p[1]), 2)],
                          to_pose=[round(pos[0], 3), round(pos[1], 3), round(math.degrees(rot), 2)],
                          speed=round(eng._vehicle_speed_mps(v), 3), stall_s=round(v.stall_time, 2)))
            hd = abs(math.degrees(rm.wrap(rot - p[1])))
            if hd > 10.0 and d <= 2.0:
                snaps.append({"t": round(t, 2), "vehicle": v.id, "deg": round(hd, 1),
                              "arc": v.turn_arc is not None})
        prev[v.id] = (pos, rot, v.turn_arc is not None, v.lane_id)
        abs(eng._vehicle_speed_mps(v))          # realism_health reads this per vehicle
        if v.stall_time > max_stall:
            max_stall, max_stall_id = v.stall_time, v.id
        if v.id in focus:
            if in_window(v.id):
                emit(state(v))
            elif eng.time - last_coarse.get(v.id, -9) >= COARSE_S:
                last_coarse[v.id] = eng.time
                s = state(v)
                s["kind"] = "focus_coarse"
                for k in ("near_vehicles", "near_peds", "ped_hazard", "deadlock_group"):
                    s.pop(k, None)
                emit(s)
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
            if e["cur_stop"] == 0.0:
                e["stops"].append({"t0": round(t, 2), "lane": v.lane_id,
                                   "blockers": dict(eng._blocking_sources.get(vid) or {}),
                                   "applied": applied.get(vid), "near": state(v)["near_vehicles"][:3]})
            e["stopped_s"] += rm.DT
            e["cur_stop"] += rm.DT
            e["longest_stop_s"] = max(e["longest_stop_s"], e["cur_stop"])
            e["stops"][-1]["dur"] = round(e["cur_stop"], 2)
        else:
            e["cur_stop"] = 0.0
    if int(t * 60) % 600 == 0:
        out.flush()
        print(f"t={t:.1f}", flush=True)

for e in ev_log.values():
    e["stopped_s"] = round(e["stopped_s"], 2)
    e["longest_stop_s"] = round(e["longest_stop_s"], 2)
    e.pop("cur_stop", None)
stalls = sorted(((round(v.stall_time, 2), v.id, v.lane_id) for v in eng.vehicles), reverse=True)[:8]
emit({"kind": "end", "t": round(t, 2), "max_vehicle_stall_s": round(max_stall, 2),
      "max_vehicle_stall_id": max_stall_id,
      "vehicles_stalled_over_60s_at_end": sum(1 for v in eng.vehicles if v.stall_time > 60),
      "top_stalls_at_end": stalls, "teleports": teleports, "snaps": snaps,
      "turn_arc_last_resort_releases": eng.turn_arc_last_resort_releases,
      "turn_arc_stall_rollbacks": eng.turn_arc_stall_rollbacks,
      "refused_turn_hold_expiries": eng.refused_turn_hold_expiries,
      "vv": eng.collision_count_vehicle_vehicle, "vp": eng.collision_count_vehicle_pedestrian,
      "near_misses": eng.near_miss_count, "ev": ev_log})
out.close()
shutil.rmtree(tmp, ignore_errors=True)
print("done", flush=True)
