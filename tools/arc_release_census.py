#!/usr/bin/env python
"""
Turn-arc stall releases in live traffic (docs/PASS_2026_10_16.md open
item 2): for every release, what was holding the vehicle on its arc, how far
along the arc it was, and how far the release moved its body.

    python tools/arc_release_census.py --seed=1234 [--seconds=620]
        [--dispatch=120,360] [--engine=current|<attic dir>] [--out=f.json]

Each record: the vehicle, its arc (turn, driven / total metres), the body
jump the release made (broadcast pose before vs after), its binding factors
on the tick before (following / pedestrian group, as the engine recorded
them) and who the engine recorded as blocking it. Also lists every pose jump
> 2 m from any cause, as tools/realism_health.py measures them.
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
    seed = int(rm.arg("seed", "1234"))
    secs = float(rm.arg("seconds", "620"))
    dispatch = [float(x) for x in rm.arg("dispatch", "120,360").split(",") if x]
    which = rm.arg("engine", "current")
    se, rn = rm.load_engine(which)
    vk = __import__(se.__name__.rsplit(".", 1)[0] + ".vehicle_kinematics", fromlist=["x"])
    eng = rm.make(se, rn)
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        eng.set_population(vehicles=70, pedestrians=40)
    t = 0.0
    releases = []
    jumps = []
    prev = {}
    nxt = list(dispatch)
    while t < secs:
        if nxt and t >= nxt[0]:
            nxt.pop(0)
            with contextlib.redirect_stdout(io.StringIO()):
                eng.spawn_emergency_response(None)
        cand = {}
        for v in eng.vehicles:
            arc = v.turn_arc
            if arc is not None and v.turn_arc_gating and v.stall_time >= se.TURN_ARC_STALL_RELEASE_S - 2 * rm.DT:
                _l, _r, L = eng._lane_and_length(v)
                scale = vk.arc_rate_scale(arc, L) if L else 1.0
                driven = (v.position - arc["start_t"]) * L / max(1e-6, scale)
                total = (arc["end_t"] - arc["start_t"]) * L / max(1e-6, scale)
                pos, h = eng._resolve_vehicle_pose(v)
                cand[v.id] = {
                    "t": round(t, 2), "vehicle": v.id, "type": v.type, "turn": arc.get("turn"),
                    "ix": arc.get("intersection_id"), "lane": v.lane_id,
                    "driven_m": round(driven, 2), "arc_len_m": round(total, 2),
                    "stall_s": round(v.stall_time, 2),
                    "following_f": round(eng._last_following_factors.get(v.id, 1.0), 3),
                    "pedestrian_f": round(eng._last_pedestrian_factors.get(v.id, 1.0), 3),
                    "blockers": {k: round(x, 2) for k, x in (eng._blocking_sources.get(v.id) or {}).items()},
                    "pose": pos, "h": h, "arc_id": id(arc),
                }
        rel0 = eng.turn_arc_stall_releases
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(rm.DT)
        t += rm.DT
        live = {v.id: v for v in eng.vehicles}
        if eng.turn_arc_stall_releases > rel0:
            for vid, c in cand.items():
                v = live.get(vid)
                if v is None or (v.turn_arc is not None and id(v.turn_arc) == c["arc_id"]):
                    continue
                pos, h = eng._resolve_vehicle_pose(v)
                c["jump_m"] = round(math.dist(pos, c["pose"]), 2)
                c["heading_step_deg"] = round(abs(math.degrees(rm.wrap(h - c["h"]))), 1)
                c["lane_after"] = v.lane_id
                c.pop("arc_id")
                c.pop("pose")
                c.pop("h")
                releases.append(c)
        for v in eng.vehicles:
            pos, _h = eng._resolve_vehicle_pose(v)
            p = prev.get(v.id)
            if p is not None:
                d = math.dist(pos, p[0])
                if d > 2.0:
                    jumps.append({"t": round(t, 2), "vehicle": v.id, "jump_m": round(d, 2),
                                  "arc_before": p[1], "arc_now": v.turn_arc is not None})
            prev[v.id] = (pos, v.turn_arc is not None)
    out = {"engine": which, "seed": seed, "seconds": secs,
           "turn_arc_stall_releases": eng.turn_arc_stall_releases,
           "turn_arc_stall_rollbacks": eng.turn_arc_stall_rollbacks,
           "release_blocked_ticks": eng.turn_arc_stall_release_blocked_ticks,
           "jumps_gt_2m": len(jumps), "jumps": jumps, "releases": releases}
    txt = json.dumps(out, indent=1, default=str)
    o = rm.arg("out")
    if o:
        os.makedirs(os.path.dirname(o) or ".", exist_ok=True)
        with open(o, "w", encoding="utf-8") as f:
            f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
