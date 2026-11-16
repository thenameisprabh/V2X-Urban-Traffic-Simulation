#!/usr/bin/env python
"""
Classify every near-miss episode the engine counts (footprint gap < 1.0 m,
SimulationEngine._update_collision_metrics) by what the two parties were
doing at that tick.

    python tools/near_miss_census.py --seed=7 --seconds=300 [--engine=current|<attic dir>]

Categories (first match): involves an emergency vehicle; a party in an
emergency-yield / lateral manoeuvre / laterally offset; vehicle-pedestrian;
a party on a turn arc; both stationary; same lane (following); other.

Each episode is also followed from onset to end (2026-10-22) and reported in
`census`: RAW (every engine-counted episode) and HAZARDOUS, by category
(ambulance_corridor, lateral_maneuver, pedestrian, turn_arc, stationary_pair,
normal_following, other). Scored only on ticks where a vehicle of the pair
is moving (> 0.3 m/s), an episode is HAZARDOUS if its body gap fell below
HAZARD_MIN_GAP_M, or if, while the gap was closing faster than
HAZARD_MIN_CLOSING_MPS, the time to contact (gap / closing speed, closing
speed over HAZARD_RATE_WINDOW ticks) fell below HAZARD_TTC_S. An ambulance
episode with a vehicle that was yielding to it or pulled aside, with the gap
never below PASS_LATERAL_CLEARANCE_M, is a validated corridor pass: counted
in RAW, listed separately (not HAZARDOUS), never silently dropped.
"""
import collections
import contextlib
import io
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import tools.realism_metrics as rm  # noqa: E402

HAZARD_MIN_GAP_M = 0.3
HAZARD_TTC_S = 1.0
HAZARD_MIN_CLOSING_MPS = 0.5
HAZARD_RATE_WINDOW = 6          # ticks (0.1 s)
PASS_CLEARANCE_M = 0.5          # PASS_LATERAL_CLEARANCE_M
CENSUS_ORDER = ("normal_following", "pedestrian", "turn_arc", "ambulance_corridor",
                "lateral_maneuver", "stationary_pair", "other")
OLD_TO_NEW = {"emergency_vehicle": "ambulance_corridor", "yield_or_lateral": "lateral_maneuver",
              "vehicle_pedestrian": "pedestrian", "turn_arc": "turn_arc",
              "both_stationary": "stationary_pair", "same_lane": "normal_following", "other": "other"}


def pair_gap(eng, ka, kb, by_v, by_p):
    def ent(k):
        if k[0] == 'V':
            v = by_v.get(k[1])
            if v is None:
                return None
            p, h = eng._resolve_vehicle_pose(v)
            L, W = eng._vehicle_dimensions(v)
            return ('V', p, h, L, W, v)
        q = by_p.get(k[1])
        if q is None:
            return None
        return ('P', eng._pedestrian_world_pos(q)[0], 0.0, 0.0, 0.0, q)
    a, b = ent(ka), ent(kb)
    if a is None or b is None:
        return None
    if a[0] == 'V' and b[0] == 'V':
        return max(0.0, eng._rect_rect_gap(a[1], a[2], a[3], a[4], b[1], b[2], b[3], b[4]))
    v, p = (a, b) if a[0] == 'V' else (b, a)
    from_mod = sys.modules[type(eng).__module__]
    return max(0.0, eng._point_rect_gap(p[1], v[1], v[2], v[3], v[4]) - from_mod.PEDESTRIAN_RADIUS_M)


def main():
    seed = int(rm.arg("seed", "7"))
    secs = float(rm.arg("seconds", "300"))
    se, rn = rm.load_engine(rm.arg("engine", "current"))
    eng = rm.make(se, rn)
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        eng.set_population(vehicles=70, pedestrians=40)
    dispatch = [float(x) for x in rm.arg("dispatch", "120").split(",") if x]
    prev = set()
    cats = collections.Counter()
    samples = collections.defaultdict(list)
    episodes = {}        # pair -> live episode
    done = []
    t = 0.0

    def finish(key):
        ep = episodes.pop(key)
        ep["validated_corridor_pass"] = (ep["cat"] == "ambulance_corridor" and ep["corridor_party"]
                                         and ep["min_gap"] >= PASS_CLEARANCE_M)
        ep["hazardous"] = (not ep["validated_corridor_pass"]
                           and (ep["min_gap_moving"] < HAZARD_MIN_GAP_M
                                or (ep["min_ttc"] is not None and ep["min_ttc"] < HAZARD_TTC_S)))
        ep.pop("hist")
        ep["min_gap"] = round(ep["min_gap"], 3)
        ep["min_gap_moving"] = round(ep["min_gap_moving"], 3) if ep["min_gap_moving"] < 9.0 else None
        ep["min_ttc"] = None if ep["min_ttc"] is None else round(ep["min_ttc"], 2)
        ep["end_t"] = round(t, 2)
        done.append(ep)

    while t < secs:
        if dispatch and t >= dispatch[0]:
            dispatch.pop(0)
            with contextlib.redirect_stdout(io.StringIO()):
                eng.spawn_emergency_response(None)
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(rm.DT)
        t += rm.DT
        # Follow every live episode (near-miss or worse) from outside.
        live = set(eng._pair_severity)
        by_v = {v.id: v for v in eng.vehicles}
        by_p = {p.id: p for p in eng.pedestrians}
        for key in list(episodes):
            if key not in live:
                finish(key)
        for key, ep in episodes.items():
            g = pair_gap(eng, key[0], key[1], by_v, by_p)
            if g is None:
                continue
            ep["min_gap"] = min(ep["min_gap"], g)
            # Hazard is scored only while a vehicle of the pair is itself
            # moving: a pedestrian squeezing past a parked car is close, but
            # nothing is being driven at them.
            moving = any(abs(eng._vehicle_speed_mps(by_v[k[1]])) > 0.3
                         for k in key if k[0] == 'V' and k[1] in by_v)
            if moving:
                ep["min_gap_moving"] = min(ep["min_gap_moving"], g)
            ep["hist"].append(g)
            del ep["hist"][:-(HAZARD_RATE_WINDOW + 1)]
            if len(ep["hist"]) > HAZARD_RATE_WINDOW:
                closing = (ep["hist"][-HAZARD_RATE_WINDOW - 1] - g) / (HAZARD_RATE_WINDOW * rm.DT)
                if moving and closing > HAZARD_MIN_CLOSING_MPS:
                    ttc = g / closing
                    ep["min_ttc"] = ttc if ep["min_ttc"] is None else min(ep["min_ttc"], ttc)
                    ep["max_closing_mps"] = round(max(ep["max_closing_mps"], closing), 2)
        cur = {k for k, v in eng._pair_severity.items() if v == 'near_miss'}
        new = cur - prev
        prev = cur
        if not new:
            continue
        by = by_v
        for (ka, kb) in new:
            parts = [by.get(k[1]) if k[0] == 'V' else None for k in (ka, kb)]
            vs = [p for p in parts if p is not None]
            def lat(v):
                return abs(getattr(v, 'lateral_offset', 0.0) or 0.0) > 0.05 or getattr(v, 'lateral_maneuver', None)
            if any(v.type == 'emergency' for v in vs):
                c = 'emergency_vehicle'
            elif any(getattr(v, 'emergency_yield', None) or lat(v) for v in vs):
                c = 'yield_or_lateral'
            elif ka[0] == 'P' or kb[0] == 'P':
                c = 'vehicle_pedestrian'
            elif any(v.turn_arc is not None for v in vs):
                c = 'turn_arc'
            elif all(abs(eng._vehicle_speed_mps(v)) < 0.3 for v in vs):
                c = 'both_stationary'
            elif len(vs) == 2 and vs[0].lane_id == vs[1].lane_id:
                c = 'same_lane'
            else:
                c = 'other'
            cats[c] += 1
            if (ka, kb) not in episodes:
                g = pair_gap(eng, ka, kb, by_v, by_p)
                evs = [v for v in vs if v.type == 'emergency']
                others = [v for v in vs if v.type != 'emergency']
                episodes[(ka, kb)] = {
                    "t": round(t, 2), "pair": [ka[1], kb[1]], "cat": OLD_TO_NEW[c],
                    "min_gap": g if g is not None else 1.0, "min_gap_moving": 9.9,
                    "min_ttc": None, "max_closing_mps": 0.0,
                    "hist": [g] if g is not None else [],
                    "corridor_party": bool(evs and others and all(
                        getattr(o, 'emergency_yield', None) or (getattr(o, 'lateral_offset', 0.0) or 0.0) > 0.15
                        for o in others)),
                    "speeds": [round(eng._vehicle_speed_mps(v), 2) for v in vs],
                }
            if len(samples[c]) < 6:
                samples[c].append({"t": round(t, 2), "pair": [ka[1], kb[1]],
                                   "types": [v.type for v in vs],
                                   "lanes": [v.lane_id for v in vs],
                                   "speeds": [round(eng._vehicle_speed_mps(v), 2) for v in vs],
                                   "arcs": [v.turn_arc is not None for v in vs]})
    for key in list(episodes):
        finish(key)
    raw = collections.Counter(ep["cat"] for ep in done)
    haz = collections.Counter(ep["cat"] for ep in done if ep["hazardous"])
    census = {
        "raw_total": len(done),
        "hazardous_total": sum(haz.values()),
        "validated_corridor_passes": sum(1 for ep in done if ep["validated_corridor_pass"]),
        "raw": {k: raw.get(k, 0) for k in CENSUS_ORDER},
        "hazardous": {k: haz.get(k, 0) for k in CENSUS_ORDER},
        "definition": {"min_gap_m": HAZARD_MIN_GAP_M, "ttc_s": HAZARD_TTC_S,
                       "min_closing_mps": HAZARD_MIN_CLOSING_MPS,
                       "rate_window_ticks": HAZARD_RATE_WINDOW,
                       "corridor_pass_min_gap_m": PASS_CLEARANCE_M},
        "hazardous_episodes": [ep for ep in done if ep["hazardous"]],
        "corridor_pass_episodes": [ep for ep in done if ep["validated_corridor_pass"]],
    }
    out = {"seed": seed, "seconds": secs, "engine_near_misses": eng.near_miss_count,
           "categories": dict(cats), "census": census, "samples": samples}
    print(json.dumps(out, indent=1, default=str))
    o = rm.arg("out")
    if o:
        with open(o, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
