#!/usr/bin/env python
"""
Audit the one-tick K1 residual under-yield (turn commit onto a lane whose
crossing has a pedestrian on it).

    python tools/k1_residual_audit.py SEED STOP_S [--out=file.json]

Runs the CURRENT engine at 70 v / 40 p with the ordinary detector attached
(engine.pedestrian_conflict) and wraps the detector's _can_still_stop and
_closest_conflict (read-only) so that every under-yield is captured with:

  vehicle   lane, fraction, speed, applied pedestrian factor, the K1 hazard
            record, arc start_t/end_t, arc span in lane metres vs the arc's
            real geometric length (numerically integrated Bezier)
  detector  free/actual conflict (ped, predicted gap, time to conflict),
            distance available (speed x ttc), physical stopping distance,
            and the same in WORLD metres along the arc (pose path length to
            the conflict sample)
  engine    every pedestrian rule evaluated on the post-commit state
            (crosswalk, in-lane, turning, K1 hazard)
  history   the subject vehicle's last 20 ticks before the commit: lane,
            fraction, speed, applied factor, hazard record, and the lane
            _select_outgoing_lane would pick at the upcoming junction
            (to answer "could the controller have known the new lane?")
  after     the next 30 ticks: speed, applied factor, body gap
"""
import collections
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

from src.road_network import RoadNetwork                 # noqa: E402
from src.simulation_engine import SimulationEngine       # noqa: E402
from src.safety import pedestrian_conflict as pc         # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
SEED = int(args[0]) if args else 7
STOP_S = float(args[1]) if len(args) > 1 else 620.0
OUT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out=")), None)
VEH, PED, DT = 70, 40, 1.0 / 60.0

D = pc.PedestrianConflictDetector
_orig_can_stop = D._can_still_stop
_orig_closest = D._closest_conflict
last_conflicts = collections.deque(maxlen=2)
captured = []


def closest(*a, **k):
    r = _orig_closest(*a, **k)
    last_conflicts.append(r)
    return r


def bezier(arc, t):
    u = 1.0 - t
    (sx, sz), (ax, az), (bx, bz), (ex, ez) = arc["s"], arc["c1"], arc["c2"], arc["e"]
    return (u**3 * sx + 3 * u**2 * t * ax + 3 * u * t**2 * bx + t**3 * ex,
            u**3 * sz + 3 * u**2 * t * az + 3 * u * t**2 * bz + t**3 * ez)


def arc_length(arc, t0=0.0, t1=1.0, n=400):
    total, prev = 0.0, bezier(arc, t0)
    for i in range(1, n + 1):
        p = bezier(arc, t0 + (t1 - t0) * i / n)
        total += math.hypot(p[0] - prev[0], p[1] - prev[1])
        prev = p
    return total


def lane_len(e, lane_id):
    lane = e.road_network.get_lane(lane_id)
    return e.road_network.get_road_length(e.road_network.get_road(lane.road_id))


def can_stop(engine, vehicle, distance_available_m):
    ok = _orig_can_stop(engine, vehicle, distance_available_m)
    if ok:
        return ok
    try:
        captured.append(describe(engine, vehicle, distance_available_m))
    except Exception as exc:  # noqa: BLE001
        captured.append({"error": repr(exc), "vehicle": vehicle.id, "tick": engine.tick})
    return ok


def describe(e, v, available):
    free_c, act_c = (list(last_conflicts) + [None, None])[:2]
    act_c = last_conflicts[-1] if last_conflicts else None
    free_c = last_conflicts[0] if len(last_conflicts) == 2 else act_c
    ped, pred_gap, ttc = act_c
    pos, h = e._resolve_vehicle_pose(v)
    ppos, _ = e._pedestrian_world_pos(ped)
    L, W = e._vehicle_dimensions(v)
    speed = e._vehicle_speed_mps(v)
    new_len = lane_len(e, v.lane_id)
    rec = {
        "tick": e.tick, "t": round(e.time, 3), "vehicle": v.id, "lane": v.lane_id,
        "pos_t": round(v.position, 5), "speed_mps": round(speed, 3),
        "committed_this_tick": getattr(v, "last_transition_tick", None) == e.tick,
        "last_transition_tick": getattr(v, "last_transition_tick", None),
        "applied_pf": e._last_pedestrian_factors.get(v.id, 1.0),
        "ped": ped.id, "ped_state": ped.state, "ped_crosswalk": ped.crosswalk_id,
        "ped_xy": [round(ppos[0], 2), round(ppos[1], 2)],
        "vehicle_xy": [round(pos[0], 2), round(pos[1], 2)],
        "body_gap_m": round(e._point_rect_gap(ppos, pos, h, L, W) - 0.3, 3),
        "det_pred_gap_m": round(pred_gap, 3), "det_ttc_s": ttc,
        "det_free_conflict": None if free_c is None else
        {"ped": free_c[0].id, "gap": round(free_c[1], 3), "ttc": free_c[2]},
        "det_distance_available_m": round(available, 3),
        "det_stop_dist_physical_m": round(e._stopping_distance_m(v, include_margin=False), 3),
        "stop_dist_components": {
            "reaction_m": round(speed * 0.4, 3),
            "braking_6mps2_m": round(speed * speed / 12.0, 3)},
    }
    arc = v.turn_arc
    if arc:
        span_m = (arc["end_t"] - arc["start_t"]) * new_len
        geo = arc_length(arc)
        # world distance the POSE travels to reach the detector's conflict
        # sample: fraction advance speed*ttc -> arc parameter
        frac_at = min(1.0, v.position + speed * ttc / new_len)
        if frac_at < arc["end_t"]:
            tp = (frac_at - arc["start_t"]) / (arc["end_t"] - arc["start_t"])
            tp0 = (v.position - arc["start_t"]) / (arc["end_t"] - arc["start_t"])
            world_to_conflict = arc_length(arc, max(0.0, tp0), max(0.0, tp))
        else:
            tp0 = (v.position - arc["start_t"]) / (arc["end_t"] - arc["start_t"])
            world_to_conflict = (arc_length(arc, max(0.0, tp0), 1.0)
                                 + (frac_at - arc["end_t"]) * new_len)
        rec["arc"] = {"start_t": round(arc["start_t"], 5), "end_t": round(arc["end_t"], 5),
                      "span_lane_m": round(span_m, 3), "geometric_len_m": round(geo, 3),
                      "pose_speed_ratio": round(geo / span_m, 3) if span_m > 0 else None,
                      "pose_speed_mps": round(speed * geo / span_m, 3) if span_m > 0 else None,
                      "intersection": arc.get("intersection_id"),
                      "world_path_to_conflict_m": round(world_to_conflict, 3)}
    # every engine pedestrian rule on the post-commit state (pure calls)
    rules = {}
    for name, fn in (("crosswalk", lambda: e._pedestrian_speed_factor(v)),
                     ("in_lane", lambda: e._pedestrian_in_lane_factor(v, pos, h)),
                     ("turning", lambda: e._turning_pedestrian_clearance_factor(v, pos, h)
                      if v.turn_arc is not None else None)):
        try:
            r = fn()
            rules[name] = None if r is None else round(r, 4)
        except Exception as exc:  # noqa: BLE001
            rules[name] = repr(exc)
    try:
        saved = dict(e._ped_hazards)
        cm, hp, free = e._pedestrian_path_conflict(v, pos, h)
        rules["hazard_conflict_m"] = None if cm is None else round(cm, 3)
        rules["hazard_ped"] = None if hp is None else hp.id
        rules["hazard_factor"] = (1.0 if hp is None else
                                  round(e._hazard_factor_from_conflict(
                                      cm, free, 3.0 if not hasattr(sys.modules[
                                          e.__module__], "PED_HAZARD_DECEL_MPS2") else
                                      sys.modules[e.__module__].PED_HAZARD_DECEL_MPS2,
                                      sys.modules[e.__module__].PED_HAZARD_STOP_BUFFER_M), 4))
        e._ped_hazards.clear()
        e._ped_hazards.update(saved)
    except Exception as exc:  # noqa: BLE001
        rules["hazard_err"] = repr(exc)
    rec["rules_post_commit"] = rules
    rec["history"] = [dict(h_) for h_ in history.get(v.id, [])]
    rec["_ped_id"] = ped.id
    return rec


D._can_still_stop = staticmethod(can_stop)
D._closest_conflict = staticmethod(closest)

random.seed(SEED)
with contextlib.redirect_stdout(io.StringIO()):
    rn = RoadNetwork()
    rn.load_from_json("data/maps/keskustori.json")
    e = SimulationEngine(rn)
    e.spawn_agents({"vehicles": VEH, "pedestrians": PED})

history = collections.defaultdict(lambda: collections.deque(maxlen=20))
followups = []   # (record, vehicle_id, ped_id, ticks_left)
while e.time < STOP_S:
    n_before = len(captured)
    with contextlib.redirect_stdout(io.StringIO()):
        e.update(DT)
    for rec in captured[n_before:]:
        rec["after"] = []
        followups.append([rec, rec["vehicle"], rec.get("_ped_id"), 30])
    # per-tick history for vehicles near a junction stop line (cheap)
    for v in e.vehicles:
        up = e.road_network.get_upcoming_stop(v.lane_id, v.position)
        if not up:
            continue
        L = lane_len(e, v.lane_id)
        dist = (up[1] - v.position) * L
        if dist > 30.0:
            continue
        I = next((i for i in e.road_network.intersections if i.id == up[0]), None)
        history[v.id].append({
            "tick": e.tick, "lane": v.lane_id, "pos_t": round(v.position, 5),
            "dist_to_stop_m": round(dist, 2),
            "speed": round(e._vehicle_speed_mps(v), 3),
            "applied_pf": round(e._last_pedestrian_factors.get(v.id, 1.0), 4),
            "hazard": e._ped_hazards.get(v.id),
            "predicted_outgoing": e._select_outgoing_lane(I, v.lane_id, v.id) if I else None,
        })
    for f in followups:
        rec, vid, pid, left = f
        if left <= 0:
            continue
        v = next((x for x in e.vehicles if x.id == vid), None)
        p = next((x for x in e.pedestrians if x.id == pid), None)
        if v is None or p is None:
            f[3] = 0
            continue
        pos, h = e._resolve_vehicle_pose(v)
        pp, _ = e._pedestrian_world_pos(p)
        L, W = e._vehicle_dimensions(v)
        rec["after"].append({
            "tick": e.tick, "speed": round(e._vehicle_speed_mps(v), 3),
            "applied_pf": round(e._last_pedestrian_factors.get(v.id, 1.0), 4),
            "hazard": e._ped_hazards.get(v.id),
            "body_gap_m": round(e._point_rect_gap(pp, pos, h, L, W) - 0.3, 3)})
        f[3] = left - 1

m = e.get_metrics()
summary = {"seed": SEED, "stop_s": STOP_S,
           "detector_under_yields": m["pedestrians"]["conflicts"]["under_yields"],
           "captured": len(captured),
           "vp_collisions": m["safety"]["vehicle_pedestrian_collisions"]}
print(json.dumps(summary))
for rec in captured:
    slim = {k: v for k, v in rec.items() if k not in ("history", "after")}
    print(json.dumps(slim, indent=1))
    print(" history (last 20 ticks before):")
    for h_ in rec.get("history", [])[-12:]:
        print("   ", json.dumps(h_))
    print(" after:")
    for a in rec.get("after", [])[:8]:
        print("   ", json.dumps(a))
    if rec.get("after"):
        print("   min body gap over next 30 ticks:",
              min(a["body_gap_m"] for a in rec["after"]))
if OUT:
    with open(OUT, "w") as fh:
        json.dump({"summary": summary, "records": captured}, fh, indent=1, default=str)
