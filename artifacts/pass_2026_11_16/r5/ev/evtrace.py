"""
Seed-1234 replay of tools/realism_health.py (set_population 70/40, ambulances
at 120 s and 360 s) for the ambulance-regression investigation. Read-only.

    evtrace.py MODE OUTPREFIX [--detail]

MODE:
  patched           current engine (queue-behind-turner rule)
  r3                round-3 _resolve_deadlocks from engine_r3rule.py, whole run
  patched_until:T   patched, then the round-3 rule from T
  r3_until:T        round-3 rule, then patched from T

Writes OUTPREFIX.summary.json (EV result), OUTPREFIX.fp.txt (per-second state
fingerprint) and OUTPREFIX.act.jsonl (ticks where the two queue rules
disagree for a stalled vehicle). --detail adds OUTPREFIX.ev.jsonl.
"""
import contextlib, hashlib, importlib.util, io, json, math, os, random, sys, types
ROOT = r"f:\Projects\keskustori-v2x"; sys.path.insert(0, ROOT); os.chdir(ROOT)
import tools.realism_metrics as rm

MODE, OUT = sys.argv[1], sys.argv[2]
DETAIL = "--detail" in sys.argv
END = float(os.environ.get("EVTRACE_END", "420"))
se, rnm = rm.load_engine("current")
e = rm.make(se, rnm)
random.seed(1234)
with contextlib.redirect_stdout(io.StringIO()):
    e.set_population(vehicles=70, pedestrians=40)

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("src.se_r3rule", os.path.join(here, "engine_r3rule.py"))
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
OLD_RD = types.MethodType(old.SimulationEngine._resolve_deadlocks, e)
NEW_RD = e._resolve_deadlocks

def use(rule):
    e._resolve_deadlocks = OLD_RD if rule == "r3" else NEW_RD

if MODE == "patched": schedule = [(0.0, "patched")]
elif MODE == "r3": schedule = [(0.0, "r3")]
elif MODE.startswith("patched_until:"): schedule = [(0.0, "patched"), (float(MODE.split(":")[1]), "r3")]
elif MODE.startswith("r3_until:"): schedule = [(0.0, "r3"), (float(MODE.split(":")[1]), "patched")]
else: raise SystemExit("bad mode")

# Record (without extra calls) what the gate functions return for the EV.
gate_log = {}
_go, _xb = e._gate_occupants, e._intersection_exit_blocked
def gate_occ(vehicle, intersection, occupants):
    r = _go(vehicle, intersection, occupants)
    if vehicle.type == "emergency":
        gate_log.setdefault(vehicle.id, {})["occ"] = (intersection.id, sorted(occupants), sorted(r) if r else [])
    return r
def exit_blk(vehicle, intersection, *a, **k):
    r = _xb(vehicle, intersection, *a, **k)
    if vehicle.type == "emergency":
        gate_log.setdefault(vehicle.id, {})["exit"] = (intersection.id, r)
    return r
e._gate_occupants, e._intersection_exit_blocked = gate_occ, exit_blk
applied = {}
_rv = e._record_v2x_responses
def rec(vehicle, sb, eva, src, ica, ped, sig=1.0):
    applied[vehicle.id] = {"eva": round(eva, 3), "ica": round(ica, 3), "ped": round(ped, 3), "signal": round(sig, 3)}
    return _rv(vehicle, sb, eva, src, ica, ped, sig)
e._record_v2x_responses = rec

TRIG = se.DEADLOCK_STALL_TRIGGER_S
def rule_disagreements():
    """Stalled vehicles the patched rule calls queued and the round-3 rule does
    not: exactly the case the patch changes (blocker on an arc from v's lane,
    every other blocker a lane-mate ahead)."""
    out = []
    by = {v.id: v for v in e.vehicles}
    for v in e.vehicles:
        if v.stall_time < TRIG or v.turn_arc is not None or v.creep_claim:
            continue
        src = e._blocking_sources.get(v.id) or {}
        if not src:
            continue
        via_arc, ok = [], True
        for b in src:
            o = by.get(b)
            if o is None: ok = False; break
            if o.turn_arc is not None:
                if o.turn_arc.get("from_lane") != v.lane_id: ok = False; break
                via_arc.append(b)
            elif o.lane_id != v.lane_id or o.position <= v.position: ok = False; break
        if ok and via_arc and all(by[b].stall_time >= TRIG for b in src if b in by):
            out.append({"v": v.id, "lane": v.lane_id, "blockers": {b: round(g, 2) for b, g in src.items()},
                        "via_arc": via_arc, "stall": round(v.stall_time, 1)})
    return out

def fingerprint():
    h = hashlib.sha1()
    for v in sorted(e.vehicles, key=lambda x: x.id):
        h.update(f"{v.id}|{v.lane_id}|{v.position:.6f}|{v.speed:.6f}|{v.turn_arc is not None}".encode())
    return h.hexdigest()[:12]

def vstate(v):
    pos, hd = e._resolve_vehicle_pose(v)
    up = e.road_network.get_upcoming_stop(v.lane_id, v.position)
    sig = None
    if up:
        try:
            g = e.road_network.get_lane_group(v.lane_id, up[0])
            info = e.intersection_manager.get_phase_info(up[0]) or {}
            sig = {"ix": up[0], "group": g, "state": e.intersection_manager.get_signal_state(up[0], g),
                   "phase": {k: info.get(k) for k in ("phase_name", "phase_state", "phase_direction", "elapsed_time", "duration") if k in info},
                   "preemption": str(e.intersection_manager.preemption_info(up[0]))[:300]}
        except Exception as ex:
            sig = repr(ex)
    return {"id": v.id, "type": v.type, "lane": v.lane_id, "pos_t": round(v.position, 5),
            "xy": [round(pos[0], 1), round(pos[1], 1)] if pos else None,
            "arc": ({k: v.turn_arc.get(k) for k in ("intersection_id", "from_lane", "turn")} if v.turn_arc else None),
            "speed": round(e._vehicle_speed_mps(v), 2), "stall": round(v.stall_time, 1),
            "applied": applied.get(v.id), "follow_f": e._last_following_factors.get(v.id),
            "blockers": {b: round(g, 2) for b, g in (e._blocking_sources.get(v.id) or {}).items()},
            "gate": e._gate_holds.get(v.id), "signal": sig, "creep": bool(v.creep_claim),
            "yield": bool(getattr(v, "emergency_yield", None))}

fp = open(OUT + ".fp.txt", "w"); act = open(OUT + ".act.jsonl", "w")
evf = open(OUT + ".ev.jsonl", "w") if DETAIL else None
nd0 = [float(x) for x in os.environ.get("EVTRACE_DISPATCH", "120,360").split(",")]
LAST = nd0[-1]
t, nd, ev, stopped, si = 0.0, list(nd0), None, 0.0, 0
next_fp = 0.0; last_ev = -1.0
while t < END:
    while si < len(schedule) and t >= schedule[si][0]:
        use(schedule[si][1]); si += 1
    if nd and t >= nd[0]:
        when = nd.pop(0); before = {v.id for v in e.vehicles}
        if DETAIL and when >= LAST:
            json.dump({"t": round(t, 2), "pre_dispatch": [vstate(v) for v in e.vehicles]}, evf); evf.write("\n")
        with contextlib.redirect_stdout(io.StringIO()): e.spawn_emergency_response(None)
        if when >= LAST:
            ev = [v.id for v in e.vehicles if v.id not in before][0]
    applied.clear(); gate_log.clear()
    with contextlib.redirect_stdout(io.StringIO()): e.update(rm.DT)
    t += rm.DT
    if t >= next_fp:
        fp.write(f"{next_fp:.0f} {fingerprint()}\n"); next_fp += 1.0
    for d in rule_disagreements():
        d["t"] = round(t, 2); act.write(json.dumps(d) + "\n")
    if ev:
        v = next((x for x in e.vehicles if x.id == ev), None)
        if v is not None:
            if abs(e._vehicle_speed_mps(v)) < 0.5: stopped += rm.DT
            if DETAIL and t - last_ev >= 0.25:
                last_ev = t
                s = vstate(v); s["t"] = round(t, 2); s["gate_calls"] = gate_log.get(v.id)
                by = {x.id: x for x in e.vehicles}
                s["near"] = [vstate(by[b]) for b in list(s["blockers"])[:3] if b in by]
                occ = (gate_log.get(v.id) or {}).get("occ")
                if occ:
                    s["occupants"] = [vstate(by[o]) for o in occ[2] if o in by]
                json.dump(s, evf); evf.write("\n")
missions = [m.to_dict() for m in list(getattr(e, "_emergency_log", [])) + list(getattr(e, "emergency_missions", {}).values())]
m = [x for x in missions if x.get("vehicle_id") == ev]
res = {"mode": MODE, "ev": ev, "stopped_s": round(stopped, 2),
       "arrival_s": [(round(x["arrived_time"] - x["dispatched_time"], 2) if x.get("arrived_time") else None) for x in m],
       "missions": m}
json.dump(res, open(OUT + ".summary.json", "w"), indent=1, default=str)
print(json.dumps({k: res[k] for k in ("mode", "ev", "stopped_s", "arrival_s")}))
