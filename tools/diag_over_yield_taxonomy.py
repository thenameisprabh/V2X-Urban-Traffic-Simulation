#!/usr/bin/env python
"""
Taxonomy of every SOFT over-yield tick: A / B / C / D.

    python tools/diag_over_yield_taxonomy.py VEH PED SECONDS SEED [--out=f.json]
                                             [--rows=f.jsonl] [--no-turn]

The question this answers
------------------------
The 2026-09-26 pass raised the detector's `over_yields` by 20-81 %. The
write-up attributed that to a MEASUREMENT mismatch: the engine's K1 hazard
rule projects the turn a vehicle will make at the stop line, while the
independent detector projects an uncommitted vehicle STRAIGHT ON along its
incoming lane and only credits an "anticipatory" yield for a crossing on the
vehicle's OWN road. A vehicle braking for a pedestrian on the zebra of the
street it is about to turn into is therefore an over-yield by construction.

That attribution was an argument. This tool measures it, one tick at a time,
and splits the ticks into the four cases the brief names:

  A  genuine necessary precaution -- the vehicle is going to turn across or
     near the pedestrian's actual path, and the encounter really happened:
     the pair came within PED_HAZARD_MARGIN_M of contact later, or the
     detector's own conflict model scored them in conflict once the turn was
     committed.
  B  useful anticipatory slowing -- same geometry, but the pedestrian was
     clear before the vehicle needed to stop (factor never reached a stop,
     and the pair never came inside the margin).
  C  unnecessary braking -- no plausible future conflict under ANY model:
     the detector disagrees on the true route as well, the pedestrian never
     entered the path, and the closest approach stayed wide.
  D  false positive of the MEASUREMENT -- the detector's own conflict model,
     given the vehicle's real route instead of a straight-on projection,
     agrees there is a conflict. The behaviour is not the error; the
     classification is.

A and B are subsets of D by construction (D is "the detector would agree");
they are reported both ways so the split between "had to" and "did not have
to" is visible inside D.

Per-tick record (--rows writes one JSON object per line)
-------------------------------------------------------
vehicle, pedestrian, current lane, predicted outgoing lane, the predicted
turn path (sampled), the pedestrian's projected path, time to conflict,
distance to conflict, speed before, speed after, applied pedestrian factor,
pedestrian CROSSING?, pedestrian inside the predicted swept corridor NOW,
whether the vehicle ultimately stopped, whether the pedestrian ever entered
the vehicle's path.

The detector is not modified. Its own counters are reported verbatim; every
extra number here is computed read-only beside it.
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

from src.road_network import RoadNetwork                  # noqa: E402
from src.simulation_engine import SimulationEngine        # noqa: E402
import src.simulation_engine as se                        # noqa: E402
from src.safety import pedestrian_conflict as pc          # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
VEH = int(args[0]) if args else 70
PED = int(args[1]) if len(args) > 1 else 40
SECS = float(args[2]) if len(args) > 2 else 300.0
SEED = int(args[3]) if len(args) > 3 else 1234
OUT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out=")), None)
ROWS = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--rows=")), None)
NO_TURN = "--no-turn" in sys.argv
DT = 1.0 / 60.0
D = pc.PedestrianConflictDetector

# How long after an over-yield tick the outcome is followed. 8 s is past the
# detector's horizon (3 s) and past the engine's (4 s), so "the pedestrian
# never entered the path" is a statement about the whole encounter and not
# about the end of a projection window.
FOLLOW_S = 8.0
FOLLOW_TICKS = int(FOLLOW_S / DT)

counts = collections.Counter()
rows = []
row_fh = open(ROWS, "w") if ROWS else None

# Open episodes: (vehicle_id, ped_id) -> mutable outcome record.
episodes = {}


def turn_path_fn(engine, v, turn, lane, road, road_len):
    """The DETECTOR's projector shape, following the predicted turn.

    Identical to pedestrian_conflict._path_projector except that past the
    stop line it continues along engine._predicted_turn_point instead of
    holding at the lane end. Nothing else about the detector changes, so a
    conflict found here is the detector's own conflict model answering the
    same question about the route the vehicle will really drive.
    """
    step_dt = pc.PREDICTION_HORIZON_S / pc.PREDICTION_STEPS
    dist_stop, geom = turn

    def project(speed):
        out, last = [], None
        for k in range(pc.PREDICTION_STEPS + 1):
            d = abs(speed) * k * step_dt
            if d > dist_stop:
                (x, z), hd = engine._predicted_turn_point(geom, d - dist_stop)
            else:
                f = min(1.0, v.position + d / road_len)
                x, z = engine._lane_world_pos(lane, road, f)
                x2, z2 = engine._lane_world_pos(lane, road, min(1.0, f + 0.005))
                hd = math.atan2(z2 - z, x2 - x) if (x2 - x or z2 - z) else None
            if hd is None:
                hd = last if last is not None else 0.0
            last = hd
            out.append((x, z, hd))
        return out
    return project


def swept_corridor_gap(engine, v, lane, road, road_len, turn, ped_pos,
                       vehicle_pos, vehicle_heading, n_samples):
    """Smallest clearance from the pedestrian's CURRENT position to the
    vehicle's predicted swept footprint (turn included). Answers "is the
    pedestrian inside the corridor now", as opposed to "will they walk into
    it"."""
    samples = engine._vehicle_path_samples(v, lane, road, road_len, n_samples,
                                           vehicle_pos, vehicle_heading,
                                           turn=turn)
    length, width = engine._vehicle_dimensions(v)
    best = None
    for sx, sz, c, s in samples:
        heading = math.atan2(s, c)
        g = engine._point_rect_gap(ped_pos, (sx, sz), heading, length, width)
        g -= se.PEDESTRIAN_RADIUS_M
        if best is None or g < best:
            best = g
    return best


def body_gap(engine, v, ped):
    """Live clearance between a vehicle's footprint and a pedestrian's body."""
    try:
        pos, heading = engine._resolve_vehicle_pose(v)
        ppos, _ = engine._pedestrian_world_pos(ped)
    except Exception:
        return None
    length, width = engine._vehicle_dimensions(v)
    return engine._point_rect_gap(ppos, pos, heading, length,
                                  width) - se.PEDESTRIAN_RADIUS_M


orig_observe = D.observe


def observe(self, engine):
    before_over = self.over_yields
    orig_observe(self, engine)

    # ── follow open episodes first (outcome of earlier over-yield ticks) ──
    veh_by_id = {v.id: v for v in engine.vehicles}
    ped_by_id = {p.id: p for p in engine.pedestrians}
    for key, rec in list(episodes.items()):
        vid, pid = key
        v, ped = veh_by_id.get(vid), ped_by_id.get(pid)
        if v is None or ped is None:
            rec["closed"] = "agent_gone"
            _close(key, rec)
            continue
        g = body_gap(engine, v, ped)
        if g is not None and (rec["min_gap_after_m"] is None
                              or g < rec["min_gap_after_m"]):
            rec["min_gap_after_m"] = g
        sp = abs(engine._vehicle_speed_mps(v))
        if sp <= pc.STOPPED_SPEED_MPS:
            rec["vehicle_stopped"] = True
        # The detector's OWN conflict model on the vehicle's ACTUAL path
        # (arc active once committed). If it fires for this pair, the
        # pedestrian genuinely entered the path the vehicle drove.
        if not rec["ped_entered_path"]:
            if g is not None and g <= se.PED_HAZARD_MARGIN_M:
                rec["ped_entered_path"] = True
            else:
                pos, heading = engine._resolve_vehicle_pose(v)
                ppos, _ = engine._pedestrian_world_pos(ped)
                fn = D._path_projector(engine, v)
                length, width = engine._vehicle_dimensions(v)
                free = D._free_speed_mps(engine, v, sp)
                st = [(ped, ppos, D._pedestrian_velocity(engine, ped, ppos))]
                if D._closest_conflict(pos, heading, free, length, width,
                                       st, fn) is not None:
                    rec["ped_entered_path"] = True
        rec["ticks_left"] -= 1
        if rec["ticks_left"] <= 0:
            rec["closed"] = "followed"
            _close(key, rec)

    if self.over_yields == before_over:
        return

    # ── classify this tick's over-yields ────────────────────────────────
    factors = engine._last_pedestrian_factors
    ped_states = []
    for ped in engine.pedestrians:
        p, _ = engine._pedestrian_world_pos(ped)
        ped_states.append((ped, p, D._pedestrian_velocity(engine, ped, p)))

    for v in engine.vehicles:
        f = factors.get(v.id, 1.0)
        if f >= pc.YIELD_FACTOR_THRESHOLD:
            continue
        speed = engine._vehicle_speed_mps(v)
        if abs(speed) <= pc.STOPPED_SPEED_MPS:
            continue
        pos, heading = engine._resolve_vehicle_pose(v)
        length, width = engine._vehicle_dimensions(v)
        free = D._free_speed_mps(engine, v, speed)
        # Reproduce the detector's own over-yield test exactly.
        if D._closest_conflict(pos, heading, free, length, width, ped_states,
                               D._path_projector(engine, v)) is not None:
            continue
        if D._in_crosswalk_zone(engine, v, engine.pedestrians):
            continue

        hard = f <= pc.HARD_YIELD_FACTOR
        hz = engine._ped_hazards.get(v.id)
        # Which sub-rule is binding, recomputed read-only.
        if v.type == "emergency":
            cands = {"emergency": f}
        else:
            cands = {
                "crosswalk": engine._pedestrian_speed_factor(v),
                "in_lane": engine._pedestrian_in_lane_factor(v, pos, heading),
                "turning": (engine._turning_pedestrian_clearance_factor(v, pos, heading)
                            if v.turn_arc is not None and v.turn_arc_gating else 1.0),
                "hazard": hz["factor"] if hz else 1.0,
            }
        rule = min(cands, key=cands.get) if min(cands.values()) < 1.0 else "post-processing"

        if rule not in ("hazard", "emergency") or hz is None:
            counts["other_rule/" + rule + ("/hard" if hard else "/soft")] += 1
            continue

        lane = engine.road_network.get_lane(v.lane_id)
        road = engine.road_network.get_road(lane.road_id) if lane else None
        road_len = engine.road_network.get_road_length(road) if road else 0.0
        if road_len <= 0:
            continue
        turn = (None if NO_TURN
                else engine._predicted_turn_path(v, road_len, 60.0))

        ped = ped_by_id.get(hz["pedestrian_id"])
        if turn is None or ped is None:
            counts["hazard/no_predicted_turn" + ("/hard" if hard else "/soft")] += 1
            continue

        agrees_fn = turn_path_fn(engine, v, turn, lane, road, road_len)
        conflict = D._closest_conflict(pos, heading, free, length, width,
                                       ped_states, agrees_fn)
        detector_agrees = conflict is not None

        n_samples = max(1, int(math.ceil(
            max(se.PED_HAZARD_MIN_LOOKAHEAD_M,
                turn[0] + se.TURN_ARC_DISTANCE_M) / se.PED_HAZARD_SAMPLE_M)))
        ppos, _ = engine._pedestrian_world_pos(ped)
        corridor_gap = swept_corridor_gap(engine, v, lane, road, road_len,
                                          turn, ppos, pos, heading, n_samples)

        key = (v.id, ped.id)
        rec = episodes.get(key)
        if rec is None:
            traj = engine._pedestrian_trajectory(ped, ppos)
            rec = {
                "t": round(engine.time, 3),
                "tick": engine.tick,
                "vehicle": v.id,
                "vehicle_type": v.type,
                "pedestrian": ped.id,
                "pedestrian_state": ped.state,
                "pedestrian_crossing": ped.state == "CROSSING",
                "pedestrian_crosswalk_id": getattr(ped, "crosswalk_id", None),
                "current_lane": v.lane_id,
                "predicted_outgoing_lane": turn[1]["lane"].id,
                "distance_to_stop_line_m": round(turn[0], 2),
                "predicted_turn_path": [
                    [round(c, 2) for c in engine._predicted_turn_point(
                        turn[1], d)[0]]
                    for d in (0.0, 4.0, 8.0, 12.0, 16.0)],
                "pedestrian_path": ([[round(c, 2) for c in p] for p in traj[::10]]
                                    if traj else None),
                "time_to_conflict_s": (round(conflict[2], 3) if conflict else None),
                "distance_to_conflict_m": hz["conflict_distance_m"],
                "speed_before_mps": None,
                "speed_after_mps": round(speed, 3),
                "applied_pedestrian_factor": round(f, 4),
                "free_speed_mps": round(free, 3),
                "in_predicted_swept_corridor": (corridor_gap is not None
                                                and corridor_gap <= se.PED_HAZARD_MARGIN_M),
                "swept_corridor_gap_m": (round(corridor_gap, 3)
                                         if corridor_gap is not None else None),
                "detector_model_agrees_on_true_route": detector_agrees,
                "hard": hard,
                "ticks": 0,
                "min_factor": f,
                # outcome, filled by the follow phase
                "vehicle_stopped": abs(speed) <= pc.STOPPED_SPEED_MPS,
                "ped_entered_path": False,
                "min_gap_after_m": body_gap(engine, v, ped),
                "ticks_left": FOLLOW_TICKS,
                "closed": None,
                "detector_agreed_any_tick": detector_agrees,
            }
            episodes[key] = rec
        rec["ticks"] += 1
        rec["ticks_left"] = FOLLOW_TICKS
        rec["min_factor"] = min(rec["min_factor"], f)
        if detector_agrees:
            rec["detector_agreed_any_tick"] = True
        if rec["speed_before_mps"] is None:
            rec["speed_before_mps"] = round(free, 3)

        bucket = ("hazard/predicted_turn/"
                  + ("detector_agrees" if detector_agrees else "detector_disagrees")
                  + ("/hard" if hard else "/soft"))
        counts[bucket] += 1
        counts["_ticks_total"] += 1


def _close(key, rec):
    episodes.pop(key, None)
    rec.pop("ticks_left", None)
    # A / B / C / D
    d = rec["detector_agreed_any_tick"]
    entered = rec["ped_entered_path"]
    stopped = rec["vehicle_stopped"]
    if d and (entered or stopped):
        rec["case"] = "A_necessary_precaution"
    elif d:
        rec["case"] = "B_useful_anticipation"
    elif entered:
        # The detector's model missed it on both projections, but the
        # pedestrian did reach the path: the slowing was warranted.
        rec["case"] = "A_necessary_precaution"
    elif (rec["min_gap_after_m"] is not None
          and rec["min_gap_after_m"] > 3.0
          and not rec["in_predicted_swept_corridor"]):
        rec["case"] = "C_unnecessary_braking"
    else:
        rec["case"] = "D_projection_mismatch_unconfirmed"
    counts["case/" + rec["case"]] += 1
    counts["case_ticks/" + rec["case"]] += rec["ticks"]
    if row_fh:
        row_fh.write(json.dumps(rec, default=str) + "\n")
    if len(rows) < 40:
        rows.append(rec)


D.observe = observe

random.seed(SEED)
with contextlib.redirect_stdout(io.StringIO()):
    rn = RoadNetwork()
    rn.load_from_json("data/maps/keskustori.json")
    e = SimulationEngine(rn)
    if NO_TURN:
        e._predicted_turn_path = lambda *a, **k: None
    e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
    for _ in range(int(SECS / DT)):
        e.update(DT)

for key, rec in list(episodes.items()):
    rec["closed"] = "run_ended"
    _close(key, rec)

c = e.pedestrian_conflict
m = e.get_metrics()
report = {
    "config": {"vehicles": VEH, "pedestrians": PED, "seconds": SECS,
               "seed": SEED, "engine": "no_turn" if NO_TURN else "current"},
    "detector": {
        "over_yields": c.over_yields,
        "over_yields_hard": c.over_yields_hard,
        "under_yields": c.under_yields,
        "justified_yields": c.justified_yields,
        "anticipatory_yields": c.anticipatory_yields,
        "held_yields": c.held_yields,
    },
    "safety": {
        "vp_collisions": m["safety"]["vehicle_pedestrian_collisions"],
        "vv_collisions": m["safety"]["vehicle_vehicle_collisions"],
    },
    "over_yield_ticks_attributed": dict(sorted(counts.items(),
                                               key=lambda kv: -kv[1])),
    "episodes": dict(sorted(
        ((k.split("/", 1)[1], v) for k, v in counts.items()
         if k.startswith("case/")), key=lambda kv: -kv[1])),
    "episode_ticks": dict(sorted(
        ((k.split("/", 1)[1], v) for k, v in counts.items()
         if k.startswith("case_ticks/")), key=lambda kv: -kv[1])),
    "examples": rows,
}
print(json.dumps(report, indent=1, default=str))
if OUT:
    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=1, default=str)
if row_fh:
    row_fh.close()
