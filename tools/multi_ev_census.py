"""
Multi-emergency-vehicle census: the before/after measurement for the
2026-11-10 arbitration pass.

Every number comes from outside the arbitration code: positions, speeds, the
signal state and the engine's own independent safety counters, sampled each
tick. Nothing here reads an arbiter decision to score it, so the same script
measures the code before the arbiter existed and after.

    python tools/multi_ev_census.py --out after.json
    python tools/multi_ev_census.py --root <snapshot> --out before.json

`--root` selects which tree's src/ is imported. The map is always the
project's own. Output: one JSON document, per scene and seed, plus a table.

Metrics, per scene:
  request_to_entry   first preemption request -> front of the box, per EV
  wait_s             time at < 0.5 m/s within 60 m of the stop line, not entered
  clear_s            first request -> last EV out of the box
  passed             EVs that went through the box
  deadlocks          episodes where every EV still due at the junction (2+)
                     stood still for >= DEADLOCK_WINDOW_S (20 s, longer than
                     any protected interval sequence), plus engine deadlock
                     groups containing an EV; all_evs_stopped_10s is the same
                     at 10 s, which ordinary queuing can also reach
  conflicts          ticks-episodes with two EVs in the box on crossing paths
                     (independent path geometry, not the arbiter's table)
  collisions         engine's footprint collision counters (v-v, v-ped)
  resume_s           last EV out -> controller back to NONE
  normal_resume_s    last EV out -> first ordinary vehicle enters the box
  red_entries        crossings of a RED stop line (independent detector)
  group_flips        changes of the group asked of the signal controller
"""

import argparse
import contextlib
import io
import json
import math
import random
import sys
from pathlib import Path

DT = 1.0 / 60.0
JUNCTION = "intersection_main"
EW1, EW2, NS1, NS2 = "lane_main_ew_1", "lane_main_ew_2", "lane_main_ns_1", "lane_main_ns_2"
BOX_R = 10.0                 # INTERSECTION_ZONE_RADIUS_M, restated on purpose
WAIT_MPS = 0.5
WAIT_RANGE_M = 60.0
STOPPED_WINDOW_S = 10.0
DEADLOCK_WINDOW_S = 20.0
MAP_REL = Path("data") / "maps" / "keskustori.json"
PROJECT = Path(__file__).resolve().parents[1]


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


class Lab:
    """One engine plus the placement helpers a scene needs."""

    def __init__(self, seed):
        from src.road_network import RoadNetwork
        from src.simulation_engine import SimulationEngine, Vehicle, Pedestrian
        from src.intersection_manager import IntersectionManager
        random.seed(seed)
        self.Vehicle, self.Pedestrian = Vehicle, Pedestrian
        with _quiet():
            self.rn = RoadNetwork()
            self.rn.load_from_json(str(PROJECT / MAP_REL))
            self.e = SimulationEngine(self.rn)
            self.e.clear()
            self.e.intersection_manager = IntersectionManager(self.rn.intersections)
            self.e.signal_compliance.intersection_manager = self.e.intersection_manager
        self.ix = self.rn.get_intersection(JUNCTION)

    def lane_len(self, lane_id):
        return self.rn.get_road_length(self.rn.get_road(self.rn.get_lane(lane_id).road_id))

    def stop_t(self, lane_id, junction=JUNCTION):
        return dict(self.rn.lane_stops[lane_id])[junction]

    def route_id(self, lane_id, want, prefix):
        """An id whose deterministic route from lane_id is `want`
        (STRAIGHT / LEFT / RIGHT) at the junction."""
        in_dir = self.e._lane_direction_vector(self.rn.get_lane(lane_id))
        for k in range(600):
            vid = f"{prefix}_{k}"
            out = self.e._select_outgoing_lane(self.ix, lane_id, vid)
            if out is None:
                continue
            if out == lane_id:
                if want == "STRAIGHT":
                    return vid
                continue
            turn = self.e._turn_direction(
                in_dir, self.e._lane_direction_vector(self.rn.get_lane(out)))
            if turn == want:
                return vid
        raise AssertionError(f"no {want} id on {lane_id}")

    def place(self, vid, lane_id, before_stop_m, mps, vtype="car", free_mps=None):
        L = self.lane_len(lane_id)
        t = self.stop_t(lane_id) - before_stop_m / L
        v = self.Vehicle(id=vid, lane_id=lane_id, position=t, speed=mps / L, vehicle_type=vtype)
        limit = (self.rn.get_lane(lane_id).speed_limit or 40) / 3.6
        if vtype == "emergency" and free_mps is None:
            v.base_speed = limit * 1.15 / L
        else:
            v.base_speed = (free_mps if free_mps is not None else (mps if mps > 0 else limit)) / L
        v.smoothed_speed_mps = mps
        self.e.vehicles.append(v)
        return v

    def ev(self, lane_id, want, before_stop_m, tag, mps=13.9):
        return self.place(self.route_id(lane_id, want, f"ev{tag}"), lane_id,
                          before_stop_m, mps, "emergency")

    def queue(self, lane_id, n, tag):
        for i in range(n):
            self.place(self.route_id(lane_id, "STRAIGHT", f"q{tag}{i}"), lane_id,
                       4.85 + i * 9.6, 0.0)

    def crossing_ped(self, crosswalk_id, progress, tag, reverse=False):
        g = self.rn.crosswalk_geometry[crosswalk_id]
        a, b = list(g["a"]), list(g["b"])
        side = g["sidewalk_a"]
        pos = g["t_a"]
        if reverse:
            a, b, side, pos = b, a, g["sidewalk_b"], g["t_b"]
        p = self.Pedestrian(f"ped_{tag}", sidewalk_id=side, position=pos)
        p.state, p.crosswalk_id = "CROSSING", crosswalk_id
        p.cross_from, p.cross_to, p.cross_progress = a, b, progress
        self.e.pedestrians.append(p)
        return p


# ── scenes: name -> (builder, sim seconds) ──────────────────────────────

def s_perpendicular(lab):
    lab.ev(EW1, "STRAIGHT", 100.0, "a")
    lab.ev(NS1, "STRAIGHT", 100.0, "b")


def s_three(lab):
    lab.ev(EW1, "STRAIGHT", 100.0, "a")
    lab.ev(EW2, "STRAIGHT", 104.0, "b")
    lab.ev(NS1, "STRAIGHT", 102.0, "c")


def s_four(lab):
    for lane, tag, d in ((EW1, "a", 100.0), (NS1, "b", 100.5), (EW2, "c", 101.0), (NS2, "d", 101.5)):
        lab.ev(lane, "STRAIGHT", d, tag)


def s_four_turning(lab):
    lab.ev(EW1, "LEFT", 100.0, "a")
    lab.ev(NS1, "LEFT", 100.0, "b")
    lab.ev(EW2, "STRAIGHT", 101.0, "c")
    lab.ev(NS2, "RIGHT", 101.0, "d")


def s_opposing_straight(lab):
    lab.ev(EW1, "STRAIGHT", 100.0, "a")
    lab.ev(EW2, "STRAIGHT", 100.0, "b")


def s_opposing_left(lab):
    lab.ev(EW1, "LEFT", 100.0, "a")
    lab.ev(EW2, "STRAIGHT", 100.0, "b")


def s_same_approach(lab):
    lab.ev(EW1, "STRAIGHT", 100.0, "a")
    lab.ev(EW1, "STRAIGHT", 130.0, "b")


def s_mixed_queues(lab):
    for lane, tag in ((EW1, "a"), (NS1, "b"), (EW2, "c"), (NS2, "d")):
        lab.queue(lane, 3, tag)
    lab.ev(EW1, "STRAIGHT", 110.0, "a")
    lab.ev(NS1, "LEFT", 112.0, "b")
    lab.ev(EW2, "RIGHT", 114.0, "c")
    lab.ev(NS2, "STRAIGHT", 116.0, "d")


def s_pedestrians(lab):
    lab.ev(EW1, "STRAIGHT", 70.0, "a")
    lab.ev(NS1, "STRAIGHT", 70.0, "b")
    lab.ev(EW2, "STRAIGHT", 75.0, "c")
    for i, (cw, pr, rev) in enumerate((("crosswalk_main_ns", 0.15, False),
                                       ("crosswalk_main_ns", 0.45, True),
                                       ("crosswalk_main_ew", 0.20, False),
                                       ("crosswalk_main_ew", 0.40, True))):
        lab.crossing_ped(cw, pr, i, rev)


def s_waves(lab):
    """Repeated requests: three perpendicular pairs, 90 m apart in depth."""
    for i, d in enumerate((80.0, 170.0, 260.0)):
        lab.ev(EW1, "STRAIGHT", d, f"a{i}")
        lab.ev(NS1, "STRAIGHT", d + 3.0, f"b{i}")


def s_sequential(lab):
    lab.ev(EW1, "STRAIGHT", 60.0, "a")
    lab.ev(NS1, "STRAIGHT", 100.0, "b")
    lab.ev(EW2, "STRAIGHT", 140.0, "c")


def s_dispatch_traffic(lab):
    """The way a user hits this: four calls to one place, through traffic."""
    with _quiet():
        lab.e.spawn_agents({"vehicles": 40, "pedestrians": 20})
        for _ in range(int(10 / DT)):
            lab.e.update(DT)
        for _ in range(4):
            lab.e.spawn_emergency_response(JUNCTION)


SCENES = {
    "perpendicular":     (s_perpendicular, 120.0),
    "three":             (s_three, 120.0),
    "four":              (s_four, 150.0),
    "four_turning":      (s_four_turning, 150.0),
    "opposing_straight": (s_opposing_straight, 90.0),
    "opposing_left":     (s_opposing_left, 120.0),
    "same_approach":     (s_same_approach, 90.0),
    "mixed_queues":      (s_mixed_queues, 180.0),
    "pedestrians":       (s_pedestrians, 120.0),
    "waves":             (s_waves, 180.0),
    "sequential":        (s_sequential, 120.0),
    "dispatch_traffic":  (s_dispatch_traffic, 240.0),
}


# ── independent movement geometry ───────────────────────────────────────

def _movement_path(lab, in_lane, out_lane):
    """Path sampled through the box, built from the lanes' own geometry:
    entry on the incoming lane, exit on the outgoing lane, joined by a
    quadratic curve whose control point is the junction side of the lines'
    intersection. Deliberately not the engine's Bezier."""
    e, rn = lab.e, lab.rn
    ipos = lab.ix.position

    def at(lane_id, sign):
        lane = rn.get_lane(lane_id)
        road = rn.get_road(lane.road_id)
        L = rn.get_road_length(road)
        t = rn.lane_frame_t(lane, road, ipos) + sign * BOX_R / L
        return e._lane_world_pos(lane, road, t), e._lane_direction_vector(lane)

    (p0, d0), (p2, d2) = at(in_lane, -1), at(out_lane, +1)
    denom = d0[0] * d2[1] - d0[1] * d2[0]
    if abs(denom) < 1e-6:
        ctrl = [(p0[0] + p2[0]) / 2, (p0[1] + p2[1]) / 2]
    else:
        s = ((p2[0] - p0[0]) * d2[1] - (p2[1] - p0[1]) * d2[0]) / denom
        ctrl = [p0[0] + d0[0] * s, p0[1] + d0[1] * s]
    pts = []
    for i in range(25):
        u = i / 24
        pts.append(((1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * ctrl[0] + u * u * p2[0],
                    (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * ctrl[1] + u * u * p2[1]))
    return pts


def _paths_conflict(a, b, clearance=2.6):
    """Two movements conflict when their centre paths come within one
    ambulance width (2.2 m) plus margin of each other."""
    return any(math.hypot(p[0] - q[0], p[1] - q[1]) < clearance for p in a for q in b)


# ── run one scene ───────────────────────────────────────────────────────

class Rec:
    __slots__ = ("vid", "lane0", "out", "first_request", "entered", "exited",
                 "wait", "max_wait", "cur_wait", "stops", "moving")

    def __init__(self, vid, lane0, out):
        self.vid, self.lane0, self.out = vid, lane0, out
        self.first_request = self.entered = self.exited = None
        self.wait = self.max_wait = self.cur_wait = 0.0
        self.stops, self.moving = 0, True


def run_scene(name, seed):
    builder, duration = SCENES[name]
    lab = Lab(seed)
    e = lab.e
    builder(lab)
    random.seed(seed + 1)
    ipos = lab.ix.position
    recs, paths = {}, {}
    conflict_pairs = {}
    open_conflicts = set()
    open_followers = set()
    followers_together = set()
    group_flips = 0
    last_group = None
    deadlock_episodes = 0
    all_stopped_episodes = 0
    deadlock_since = None
    counted = set()
    engine_groups = set()
    last_ev_exit = None
    resume_at = None
    normal_at = None
    normal_in_box_before = None
    phases = []
    im = e.intersection_manager

    def ev_list():
        return [v for v in e.vehicles if getattr(v, "type", None) == "emergency"]

    for _ in range(int(duration / DT)):
        for v in ev_list():
            if v.id in recs:
                continue
            up = e.road_network.get_upcoming_stop(v.lane_id, v.position)
            if up is None or up[0] != JUNCTION:
                continue
            out = e._select_outgoing_lane(lab.ix, v.lane_id, v.id)
            recs[v.id] = Rec(v.id, v.lane_id, out)
            paths[v.id] = _movement_path(lab, v.lane_id, out or v.lane_id)

        with _quiet():
            e.update(DT)
        now = e.time

        req = im.is_emergency_active(JUNCTION)
        if req and req != last_group:
            if last_group is not None:
                group_flips += 1
            last_group = req
        ph = im.get_phase_info(JUNCTION)
        label = f"{ph['phase_state']}:{ph['phase_direction']}"
        if not phases or phases[-1][1] != label:
            phases.append((round(now, 2), label))

        in_box = []
        alive = {v.id: v for v in ev_list()}
        for vid, r in recs.items():
            v = alive.get(vid)
            if v is None:
                if r.entered is not None and r.exited is None:
                    r.exited = now
                continue
            if r.first_request is None and vid in e._emergency_preempt_reasons:
                up = e._get_upcoming_signal(v)
                if up is not None and up[0] == JUNCTION:
                    r.first_request = now
            pos = e._get_vehicle_world_pos(v)
            d = math.hypot(pos[0] - ipos[0], pos[1] - ipos[1])
            if d <= BOX_R:
                if r.entered is None:
                    r.entered = now
                in_box.append(vid)
            elif r.entered is not None and r.exited is None:
                r.exited = now
            speed = abs(e._vehicle_speed_mps(v))
            if r.entered is None and d <= WAIT_RANGE_M + BOX_R:
                if speed < WAIT_MPS:
                    r.wait += DT
                    r.cur_wait += DT
                    r.max_wait = max(r.max_wait, r.cur_wait)
                    if r.moving:
                        r.stops += 1
                    r.moving = False
                else:
                    r.cur_wait, r.moving = 0.0, True

        # Conflicting occupancy of the box (independent geometry).
        now_open = set()
        now_followers = set()
        for i, a in enumerate(in_box):
            for b in in_box[i + 1:]:
                if recs[a].lane0 == recs[b].lane0:
                    # Same approach: one follows the other in (2026-11-16,
                    # the entry gate now lets a moving leader's follower
                    # through). A following relation, not crossing paths --
                    # counted on its own so it stays visible.
                    pair = tuple(sorted((a, b)))
                    if pair not in open_followers:
                        followers_together.add(pair)
                    now_followers.add(pair)
                    continue
                if _paths_conflict(paths[a], paths[b]):
                    pair = tuple(sorted((a, b)))
                    now_open.add(pair)
                    if pair not in open_conflicts:
                        conflict_pairs[pair] = conflict_pairs.get(pair, 0) + 1
        open_conflicts = now_open
        open_followers = now_followers

        # EV-vs-EV deadlock, judged from outside: every EV still due at the
        # junction stationary at once. Counted at two lengths -- 10 s (also
        # reached by ordinary queuing through a change interval) and 20 s
        # (longer than any protected sequence the controller runs: minimum
        # green 7 + yellow 4 + all-red 2.5 = 13.5 s), the deadlock figure.
        waiting = [vid for vid, r in recs.items() if vid in alive and r.exited is None
                   and r.first_request is not None]
        speeds = [abs(e._vehicle_speed_mps(alive[v])) for v in waiting]
        if len(waiting) >= 2 and all(s < WAIT_MPS for s in speeds):
            if deadlock_since is None:
                deadlock_since = now
                counted = set()
            for window in (STOPPED_WINDOW_S, DEADLOCK_WINDOW_S):
                if now - deadlock_since >= window and window not in counted:
                    counted.add(window)
                    if window == DEADLOCK_WINDOW_S:
                        deadlock_episodes += 1
                    else:
                        all_stopped_episodes += 1
        else:
            deadlock_since = None
        for g in e._deadlock_groups:
            evs = [m for m in g["members"] if m in alive]
            if evs:
                engine_groups.add(tuple(g["members"]))

        if recs and all(r.exited is not None for r in recs.values()):
            if last_ev_exit is None:
                last_ev_exit = now
            if resume_at is None and im.preemption_info(JUNCTION)["state"] == "NONE":
                resume_at = now
            if normal_at is None:
                occ = set(e._intersection_occupants.get(JUNCTION) or ())
                ord_in = {v.id for v in e.vehicles if v.id in occ
                          and getattr(v, "type", None) != "emergency"}
                if normal_in_box_before is None:
                    normal_in_box_before = ord_in
                elif ord_in - normal_in_box_before:
                    normal_at = now
            if resume_at is not None and (normal_at is not None or now - last_ev_exit > 45.0):
                break

    records = []
    for r in recs.values():
        records.append({
            "vehicle": r.vid, "lane": r.lane0, "out": r.out,
            "first_request": _r(r.first_request), "entered": _r(r.entered),
            "exited": _r(r.exited),
            "request_to_entry_s": (_r(r.entered - r.first_request)
                                   if r.entered is not None and r.first_request is not None
                                   else None),
            "wait_s": _r(r.wait), "max_wait_s": _r(r.max_wait), "stops": r.stops,
        })
    firsts = [r.first_request for r in recs.values() if r.first_request is not None]
    exits = [r.exited for r in recs.values() if r.exited is not None]
    r2e = [x["request_to_entry_s"] for x in records if x["request_to_entry_s"] is not None]
    compliance = e.signal_compliance.summary()
    ped = e.pedestrian_conflict.summary()
    return {
        "scene": name, "seed": seed, "sim_end": _r(e.time), "evs": len(recs),
        "passed": sum(1 for r in recs.values() if r.exited is not None),
        "request_to_entry_mean_s": _r(sum(r2e) / len(r2e)) if r2e else None,
        "request_to_entry_max_s": _r(max(r2e)) if r2e else None,
        "wait_total_s": _r(sum(r.wait for r in recs.values())),
        "wait_max_s": _r(max((r.max_wait for r in recs.values()), default=0.0)),
        "clear_s": (_r(max(exits) - min(firsts))
                    if firsts and len(exits) == len(recs) and recs else None),
        "deadlocks_outside": deadlock_episodes,
        "all_evs_stopped_10s": all_stopped_episodes,
        "deadlock_groups_with_ev": len(engine_groups),
        "conflicts": sum(conflict_pairs.values()),
        "same_approach_pairs_in_box": len(followers_together),
        "conflict_pairs": {f"{a}+{b}": n for (a, b), n in conflict_pairs.items()},
        "collisions_vv": e.collision_count_vehicle_vehicle,
        "collisions_vp": e.collision_count_vehicle_pedestrian,
        "near_miss": e.near_miss_count,
        "min_separation_m": _r(e.min_separation_observed),
        "resume_s": _r(resume_at - last_ev_exit) if resume_at and last_ev_exit else None,
        "normal_resume_s": _r(normal_at - last_ev_exit) if normal_at and last_ev_exit else None,
        "red_entries": _compliance_reds(compliance),
        "ped_under_yields": ped.get("under_yields", ped.get("under_yield", None)),
        "group_flips": group_flips,
        "preemption_episodes": sum(1 for p in im.preemption_log
                                   if p.get("intersection_id") == JUNCTION),
        "phases": phases[:40],
        "records": records,
    }


def _r(x):
    return None if x is None else round(float(x), 3)


def _compliance_reds(summary):
    for key in ("red_light_violations", "violations", "red_violations"):
        if key in summary:
            return summary[key]
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(PROJECT), help="tree whose src/ to import")
    ap.add_argument("--out", default=None)
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("--seeds", default="42,7,1234")
    ap.add_argument("--dispatch-seeds", default="42,7,1234,2024,5")
    args = ap.parse_args()
    sys.path.insert(0, args.root)
    results = []
    print(f"{'scene':<18}{'seed':>5}{'pass':>6}{'r2e_mean':>9}{'r2e_max':>8}"
          f"{'wait_max':>9}{'clear':>8}{'s10':>4}{'dl':>3}{'cf':>3}{'vv':>3}{'vp':>3}"
          f"{'res':>7}{'norm':>7}{'flips':>6}")
    for name in args.scenes.split(","):
        stochastic = name == "dispatch_traffic"
        seeds = (args.dispatch_seeds if stochastic else args.seeds.split(",")[0])
        for seed in str(seeds).split(","):
            res = run_scene(name, int(seed))
            results.append(res)
            print(f"{name:<18}{seed:>5}{res['passed']:>3}/{res['evs']:<2}"
                  f"{_f(res['request_to_entry_mean_s']):>9}{_f(res['request_to_entry_max_s']):>8}"
                  f"{_f(res['wait_max_s']):>9}{_f(res['clear_s']):>8}"
                  f"{res['all_evs_stopped_10s']:>4}"
                  f"{res['deadlocks_outside'] + res['deadlock_groups_with_ev']:>3}"
                  f"{res['conflicts']:>3}{res['collisions_vv']:>3}{res['collisions_vp']:>3}"
                  f"{_f(res['resume_s']):>7}{_f(res['normal_resume_s']):>7}"
                  f"{res['group_flips']:>6}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")
        print("wrote", args.out)


def _f(x):
    return "-" if x is None else f"{x:.1f}"


if __name__ == "__main__":
    main()
