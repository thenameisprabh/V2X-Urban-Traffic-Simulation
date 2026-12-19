#!/usr/bin/env python
"""
Driving-realism measurements (2026-10-16 pass): emergency corridor, turns,
lateral manoeuvres, indicators -- measured from OUTSIDE the engine.

    python tools/realism_metrics.py [--engine=current|<attic dir>] [--out=file.json]
                                    [--scenarios=queue,moving,turns] [--seed=N]

`--engine=<attic dir>` runs the engine copy in attic/<dir>/ (a full src/ copy
with that directory's simulation_engine.py / intersection_manager.py dropped
in), so the "before" numbers are produced by the same tool, same scenario
builders and same detectors as the "after" numbers.

Independent measurements (none read back from the engine's own metrics):
  * footprint overlap: own separating-axis test on the broadcast poses;
  * lateral displacement: distance of the broadcast position from the
    vehicle's lane centreline (closest point on the polyline);
  * pose speed: |pose(t) - pose(t-1)| / dt, i.e. what the viewer sees;
  * heading change per tick: wrapped difference of the broadcast rotation;
  * red-light crossings: the engine's independent SignalCompliance detector
    (it is a separate module that only observes);
  * pedestrian conflicts: the independent PedestrianConflict detector.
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

DT = 1.0 / 60.0
MAP = os.path.join(ROOT, "data", "maps", "keskustori.json")


def arg(name, default=None):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


def load_engine(which):
    if which in (None, "current"):
        se = importlib.import_module("src.simulation_engine")
        rn = importlib.import_module("src.road_network")
        return se, rn
    tmp = tempfile.mkdtemp(prefix="realism_", dir=os.environ.get("KESKUSTORI_TMP") or None)
    pkg = os.path.join(tmp, "srcvariant")
    # A snapshot that carries a whole src/ tree (2026-11-16 onwards) is used
    # as it is; older ones hold single files laid over the current tree.
    whole = os.path.join(ROOT, "attic", which, "src")
    shutil.copytree(whole if os.path.isdir(whole) else os.path.join(ROOT, "src"), pkg,
                    ignore=shutil.ignore_patterns("__pycache__"))
    for name, dest in (("simulation_engine.py", "simulation_engine.py"),
                       ("intersection_manager.py", "intersection_manager.py"),
                       ("pedestrian_conflict.py", os.path.join("safety", "pedestrian_conflict.py")),
                       ("emergency_observer.py", os.path.join("safety", "emergency_observer.py")),
                       ("v2x_bus.py", "v2x_bus.py")):
        p = os.path.join(ROOT, "attic", which, name)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(pkg, dest))
    sys.path.insert(0, tmp)
    return (importlib.import_module("srcvariant.simulation_engine"),
            importlib.import_module("srcvariant.road_network"))


# ── geometry (independent of the engine) ─────────────────────────────────
def corners(c, h, L, W):
    ch, sh = math.cos(h), math.sin(h)
    out = []
    for a, b in ((L / 2, W / 2), (L / 2, -W / 2), (-L / 2, -W / 2), (-L / 2, W / 2)):
        out.append((c[0] + a * ch - b * sh, c[1] + a * sh + b * ch))
    return out


def overlap(ra, rb):
    """Separating-axis test for two convex quads. True if they intersect."""
    for poly in (ra, rb):
        for i in range(4):
            x1, z1 = poly[i]
            x2, z2 = poly[(i + 1) % 4]
            ax, az = -(z2 - z1), x2 - x1
            pa = [ax * x + az * z for x, z in ra]
            pb = [ax * x + az * z for x, z in rb]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def lateral_from_centreline(points, p):
    best = None
    for i in range(len(points) - 1):
        (x1, z1), (x2, z2) = points[i], points[i + 1]
        dx, dz = x2 - x1, z2 - z1
        L2 = dx * dx + dz * dz
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - x1) * dx + (p[1] - z1) * dz) / L2))
        qx, qz = x1 + t * dx, z1 + t * dz
        # signed: + = to the RIGHT of travel in canvas coords (z down)
        cross = dx * (p[1] - z1) - dz * (p[0] - x1)
        d = math.hypot(p[0] - qx, p[1] - qz)
        s = d if cross > 0 else -d
        if best is None or d < abs(best):
            best = s
    return best or 0.0


def wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


DIMS = {'car': (4.5, 1.9), 'truck': (8.0, 2.4), 'bus': (12.0, 2.6), 'emergency': (6.0, 2.2)}


class Recorder:
    """Per-tick independent observer for one engine run."""

    def __init__(self, engine):
        self.e = engine
        self.prev = {}
        self.overlaps = set()
        self.overlap_ticks = 0
        self.max_jump_ratio = 0.0
        self.max_jump = None
        self.lateral = {}          # vid -> max |lateral|
        self.lat_step_max = 0.0    # max lateral change per tick (m)
        self.prev_lat = {}
        self.max_heading_step_deg = 0.0
        self.max_heading_step = None
        self.min_gap_pair = None

    def step(self):
        e = self.e
        poses = {}
        for v in e.vehicles:
            pos, rot = e._resolve_vehicle_pose(v)
            poses[v.id] = (pos, rot, v)
        # overlap (vehicle-vehicle)
        items = list(poses.items())
        for i in range(len(items)):
            ia, (pa, ha, va) = items[i]
            La, Wa = DIMS.get(va.type, DIMS['car'])
            ra = None
            for j in range(i + 1, len(items)):
                ib, (pb, hb, vb) = items[j]
                if abs(pa[0] - pb[0]) > 14 or abs(pa[1] - pb[1]) > 14:
                    continue
                Lb, Wb = DIMS.get(vb.type, DIMS['car'])
                ra = ra or corners(pa, ha, La, Wa)
                if overlap(ra, corners(pb, hb, Lb, Wb)):
                    key = tuple(sorted((ia, ib)))
                    if key not in self.overlaps:
                        self.overlaps.add(key)
                    self.overlap_ticks += 1
        # kinematics
        for vid, (pos, rot, v) in poses.items():
            lane = e.road_network.get_lane(v.lane_id)
            lat = lateral_from_centreline(lane.centerline, pos) if lane else 0.0
            if vid in self.prev:
                ppos, prot, plane, plat = self.prev[vid]
                d = math.hypot(pos[0] - ppos[0], pos[1] - ppos[1])
                cmd = abs(e._vehicle_speed_mps(v)) * DT
                ratio = d / max(cmd, 0.02)
                if d > 0.05 and ratio > self.max_jump_ratio:
                    self.max_jump_ratio = ratio
                    self.max_jump = {"vehicle": vid, "step_m": round(d, 3),
                                     "commanded_step_m": round(cmd, 3), "tick": e.tick}
                hd = abs(math.degrees(wrap(rot - prot)))
                if hd > self.max_heading_step_deg:
                    self.max_heading_step_deg = hd
                    self.max_heading_step = {"vehicle": vid, "deg": round(hd, 2), "tick": e.tick,
                                             "on_arc": v.turn_arc is not None,
                                             "lane_changed": plane != v.lane_id}
                if plane == v.lane_id and v.turn_arc is None:
                    self.lat_step_max = max(self.lat_step_max, abs(lat - plat))
            self.prev[vid] = (pos, rot, v.lane_id, lat)
            if v.turn_arc is None:
                self.lateral[vid] = max(self.lateral.get(vid, 0.0), abs(lat))


def make(se, rn):
    net = rn.RoadNetwork()
    with contextlib.redirect_stdout(io.StringIO()):
        net.load_from_json(MAP)
        eng = se.SimulationEngine(net)
    return eng


def place(se, eng, vid, lane_id, pos_m, mps, vtype="car"):
    lane = eng.road_network.get_lane(lane_id)
    L = eng.road_network.get_road_length(eng.road_network.get_road(lane.road_id))
    v = se.Vehicle(id=vid, lane_id=lane_id, position=pos_m / L, speed=mps / L,
                   vehicle_type=vtype)
    limit = (lane.speed_limit or 40) / 3.6
    v.base_speed = (mps if mps > 0 else limit) / L
    if vtype == "emergency":
        v.base_speed = (limit * 1.15) / L
    v.smoothed_speed_mps = mps
    eng.vehicles.append(v)
    return v


def lane_len(eng, lane_id):
    lane = eng.road_network.get_lane(lane_id)
    return eng.road_network.get_road_length(eng.road_network.get_road(lane.road_id))


def run_emergency(se, rn, kind, max_s=120.0):
    """kind: 'queue' (red light, 8 queued cars) or 'moving' (traffic ahead moving)."""
    eng = make(se, rn)
    random.seed(7)
    EW = "lane_main_ew_1"
    L = lane_len(eng, EW)
    stop_m = dict(eng.road_network.lane_stops[EW])["intersection_main"] * L
    cars = []
    if kind == "queue":
        for i in range(8):
            cars.append(place(se, eng, f"q{i}", EW, stop_m - 2.5 - 2.25 - 0.1 - i * 9.6, 0.0))
        amb = place(se, eng, "amb", EW, 150.0, 13.9, "emergency")
    else:
        for i in range(6):
            cars.append(place(se, eng, f"m{i}", EW, 150.0 + i * 22.0, 8.0))
            cars[-1].base_speed = 8.0 / L
        amb = place(se, eng, "amb", EW, 90.0, 13.9, "emergency")
    # opposing traffic leaving the junction westbound, i.e. past the queue
    # towards the ambulance, and cross traffic on the green NS approach.
    W = "lane_main_ew_2"
    LW = lane_len(eng, W)
    for i, m in enumerate((640.0, 700.0, 770.0)):
        place(se, eng, f"o{i}", W, m, 11.0)
    for i, m in enumerate((250.0, 300.0)):
        place(se, eng, f"x{i}", "lane_main_ns_1", m, 11.0)

    rec = Recorder(eng)
    t = 0.0
    start_x = None
    travelled = 0.0
    line_travelled = None
    stopped = 0.0
    longest_stop = 0.0
    passed_line_t = None
    done_t = None
    preempt_first = None
    yielders = set()
    yield_states = set()
    states_seen = {}
    while t < max_s:
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(DT)
        t += DT
        rec.step()
        if amb not in eng.vehicles:
            break
        pos, _ = eng._resolve_vehicle_pose(amb)
        if start_x is not None:
            travelled += math.hypot(pos[0] - start_x[0], pos[1] - start_x[1])
        start_x = pos
        sp = eng._vehicle_speed_mps(amb)
        if sp < 0.5:
            stopped += DT
            longest_stop = max(longest_stop, stopped)
        else:
            stopped = 0.0
        for vid, r in eng._yield_reasons.items():
            if r == "EVA":
                yielders.add(vid)
        for v in eng.vehicles:
            ys = getattr(v, "emergency_yield", None)
            if ys:
                yield_states.add(v.id)
                states_seen[ys.get("strategy")] = states_seen.get(ys.get("strategy"), 0) + 1
        info = eng.intersection_manager.preemption_info("intersection_main")
        if preempt_first is None and info.get("state") not in (None, "NONE"):
            preempt_first = (round(t, 2), info.get("state"))
        if passed_line_t is None and (amb.lane_id != EW or amb.position * L > stop_m + 3.0):
            passed_line_t = t
            line_travelled = travelled
        if line_travelled is not None and travelled >= line_travelled + 40.0:
            done_t = t
            break
    # recovery: run 25 s more, check every yield state cleared
    for _ in range(int(25 / DT)):
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(DT)
        rec.step()
    still = [v.id for v in eng.vehicles if getattr(v, "emergency_yield", None)]
    lat_now = {}
    for v in eng.vehicles:
        if v.type != "emergency":
            pos, _ = eng._resolve_vehicle_pose(v)
            lane = eng.road_network.get_lane(v.lane_id)
            lat_now[v.id] = (round(abs(lateral_from_centreline(lane.centerline, pos)), 3)
                             if v.turn_arc is None else "on_turn_arc")
            lat_now[v.id + ".engine_offset"] = round(getattr(v, "lateral_offset", 0.0) or 0.0, 3)
    cleared = sorted(vid for vid, m in rec.lateral.items()
                     if vid != "amb" and m >= 0.4)
    sc = eng.signal_compliance.summary()
    pc = eng.pedestrian_conflict.summary()
    log = list(eng.intersection_manager.preemption_log)
    return {
        "scenario": kind,
        "ambulance_line_plus_40m_s": round(done_t, 2) if done_t else None,
        "ambulance_crossed_stop_line_s": round(passed_line_t, 2) if passed_line_t else None,
        "ambulance_longest_stop_s": round(longest_stop, 2),
        "vehicles_eva_yielded": len(yielders),
        "vehicles_in_yield_state": len(yield_states),
        "yield_strategy_ticks": states_seen,
        "vehicles_physically_cleared_ge_0_4m": cleared,
        "max_lateral_by_vehicle_m": {k: round(v, 3) for k, v in sorted(rec.lateral.items())},
        "first_preemption": preempt_first,
        "preemption_episodes_logged": len(log),
        "independent_overlaps": sorted(rec.overlaps),
        "independent_overlap_ticks": rec.overlap_ticks,
        "engine_collisions": eng.collision_count,
        "engine_near_misses": eng.near_miss_count,
        "red_light_violations": sc["red_light_violations"],
        "emergency_exceptions": sc["emergency_exceptions"],
        "ped_under_yields": pc.get("under_yields"),
        "max_pose_jump_ratio": round(rec.max_jump_ratio, 2),
        "max_pose_jump": rec.max_jump,
        "max_lateral_step_per_tick_m": round(rec.lat_step_max, 4),
        "max_heading_step_deg": round(rec.max_heading_step_deg, 2),
        "max_heading_step": rec.max_heading_step,
        "ambulance_exit_lane": amb.lane_id,
        "yield_state_after_recovery": still,
        "lateral_after_recovery_m": lat_now,
    }


def run_turns(se, rn, seed=7, vehicles=70, peds=40, seconds=180.0):
    eng = make(se, rn)
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        eng.set_population(vehicles=vehicles, pedestrians=peds)
    rec = Recorder(eng)
    history = {}      # vid -> list of (t, pose_speed, rot, has_arc, indicator)
    turns = []
    active = {}
    t = 0.0
    prev_pose = {}
    while t < seconds:
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(DT)
        t += DT
        rec.step()
        for v in eng.vehicles:
            pos, rot = eng._resolve_vehicle_pose(v)
            pp = prev_pose.get(v.id)
            ps = (math.hypot(pos[0] - pp[0][0], pos[1] - pp[0][1]) / DT
                  if pp and pp[2] == v.lane_id or (pp and v.turn_arc is not None) else None)
            prev_pose[v.id] = (pos, rot, v.lane_id)
            ind = getattr(v, "indicator", None)
            h = history.setdefault(v.id, [])
            h.append((t, ps, rot, v.turn_arc is not None, ind, eng._vehicle_speed_mps(v)))
            if len(h) > 900:
                del h[:300]
            arc = v.turn_arc
            if arc is not None and v.id not in active:
                active[v.id] = {"start": t, "start_idx": len(h) - 1,
                                "turn": arc.get("turn") or arc.get("direction")}
            elif arc is None and v.id in active:
                a = active.pop(v.id)
                a["end"] = t
                a["end_idx"] = len(h) - 1
                a["vid"] = v.id
                a["type"] = v.type
                turns.append((a, h))
    out = []
    for a, h in turns:
        si = a["start_idx"]
        # start_idx may shift when history was trimmed; recompute by time
        idx = {round(x[0], 4): k for k, x in enumerate(h)}
        si = idx.get(round(a["start"], 4))
        ei = idx.get(round(a["end"], 4))
        if si is None or ei is None or ei <= si:
            continue
        during = [x for x in h[si:ei] if x[1] is not None]
        if not during:
            continue
        pre = [x for x in h[max(0, si - 240):si] if x[1] is not None]
        post = [x for x in h[ei:ei + 180] if x[1] is not None]
        steps = [abs(math.degrees(wrap(h[k][2] - h[k - 1][2]))) for k in range(si + 1, ei)]
        total = abs(math.degrees(wrap(h[ei - 1][2] - h[si][2])))
        cmd_during = [x[5] for x in h[si:ei]]
        pose_during = [x[1] for x in during]
        ind_before = None
        for k in range(si, max(-1, si - 600), -1):
            if h[k][4] in ("LEFT", "RIGHT"):
                ind_before = round(a["start"] - h[k][0], 2)
            else:
                break
        out.append({
            "vid": a["vid"], "type": a["type"], "turn": a.get("turn"),
            "duration_s": round(a["end"] - a["start"], 2),
            "heading_change_deg": round(total, 1),
            "max_heading_step_deg": round(max(steps) if steps else 0.0, 2),
            "approach_speed_mps": round(sum(x[1] for x in pre[:30]) / max(1, len(pre[:30])), 2) if pre else None,
            "entry_speed_mps": round(pre[-1][1], 2) if pre else None,
            "min_turn_speed_mps": round(min(pose_during), 2),
            "mean_turn_pose_speed_mps": round(sum(pose_during) / len(pose_during), 2),
            "mean_turn_commanded_mps": round(sum(cmd_during) / len(cmd_during), 2),
            "exit_speed_3s_mps": round(post[-1][1], 2) if post else None,
            "indicator_lead_s": ind_before,
            "indicator_during": sorted({str(x[4]) for x in h[si:ei]}),
            "indicator_after_1s": str(h[min(len(h) - 1, ei + 60)][4]) if ei + 60 < len(h) else None,
        })
    big = [x for x in out if x["heading_change_deg"] >= 60]
    def stat(key, rows):
        vals = sorted(r[key] for r in rows if r.get(key) is not None)
        if not vals:
            return None
        return {"min": vals[0], "median": vals[len(vals) // 2], "max": vals[-1], "n": len(vals)}
    ratio = [r["mean_turn_pose_speed_mps"] / r["mean_turn_commanded_mps"]
             for r in big if r["mean_turn_commanded_mps"] > 0.5]
    sc = eng.signal_compliance.summary()
    return {
        "seed": seed, "seconds": seconds, "turns_total": len(out), "turns_ge_60deg": len(big),
        "max_heading_step_deg_any_turn": max((r["max_heading_step_deg"] for r in big), default=None),
        "max_heading_step_deg_all_vehicles": round(rec.max_heading_step_deg, 2),
        "max_heading_step_all_vehicles": rec.max_heading_step,
        "duration_s": stat("duration_s", big),
        "approach_speed_mps": stat("approach_speed_mps", big),
        "entry_speed_mps": stat("entry_speed_mps", big),
        "min_turn_speed_mps": stat("min_turn_speed_mps", big),
        "mean_turn_pose_speed_mps": stat("mean_turn_pose_speed_mps", big),
        "exit_speed_3s_mps": stat("exit_speed_3s_mps", big),
        "pose_to_commanded_speed_ratio": ({"min": round(min(ratio), 2), "median": round(sorted(ratio)[len(ratio) // 2], 2),
                                           "max": round(max(ratio), 2)} if ratio else None),
        "indicator_lead_s": stat("indicator_lead_s", big),
        "turns_with_indicator_before": sum(1 for r in big if r["indicator_lead_s"]),
        "turns_indicator_off_1s_after": sum(1 for r in big if r["indicator_after_1s"] in ("None", "OFF")),
        "independent_overlaps": len(rec.overlaps),
        "engine_collisions": eng.collision_count,
        "red_light_violations": sc["red_light_violations"],
        "ped_under_yields": eng.pedestrian_conflict.summary().get("under_yields"),
        "max_pose_jump_ratio": round(rec.max_jump_ratio, 2),
        "max_pose_jump": rec.max_jump,
        "samples": big[:12],
    }


def main():
    which = arg("engine", "current")
    se, rn = load_engine(which)
    scen = arg("scenarios", "queue,moving,turns").split(",")
    seed = int(arg("seed", "7"))
    res = {"engine": which}
    if "queue" in scen:
        res["queue"] = run_emergency(se, rn, "queue")
    if "moving" in scen:
        res["moving"] = run_emergency(se, rn, "moving")
    if "turns" in scen:
        res["turns"] = run_turns(se, rn, seed=seed, seconds=float(arg("seconds", "180")))
    txt = json.dumps(res, indent=1, default=str)
    out = arg("out")
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
