#!/usr/bin/env python
"""
Where do SOFT over-yields come from after the predicted-turn change?

    python tools/diag_soft_over_yields.py VEH PED SECONDS SEED [--no-turn] [--out=f.json]

An over-yield is the detector's classification: the vehicle's applied
pedestrian factor is < 1.0, the detector's path model finds no conflict,
the vehicle is moving and not in an in-use crossing zone.

The detector projects a vehicle that has not yet committed a turn STRAIGHT
ON along its incoming lane. Since 2026-09-26 the engine's K1 rule projects
the turn it will make. So a vehicle braking for a pedestrian on the street
it is about to turn into is, by construction, an over-yield to the
detector. This tool re-classifies every over-yield tick:

  binding rule  which engine sub-rule had the minimum factor (crosswalk,
                in-lane, turning, hazard) -- recomputed read-only;
  turn_conflict for hazard-bound ticks with a predicted turn: the
                detector's OWN _closest_conflict, at the vehicle's free
                speed, run on a path that follows the predicted turn
                (engine._predicted_turn_point) instead of straight on.
                True = the detector's conflict model, given the real route,
                agrees there is a conflict.

The detector itself is not changed; its counts are reported as they are.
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
from src.safety import pedestrian_conflict as pc          # noqa: E402

a = [x for x in sys.argv[1:] if not x.startswith("--")]
VEH, PED, SECS, SEED = int(a[0]), int(a[1]), float(a[2]), int(a[3])
NO_TURN = "--no-turn" in sys.argv
OUT = next((x.split("=", 1)[1] for x in sys.argv if x.startswith("--out=")), None)
DT = 1.0 / 60.0
D = pc.PedestrianConflictDetector
counts = collections.Counter()
examples = []
orig_observe = D.observe


def turn_path_fn(engine, v, turn):
    """Detector-style projector: lane until the stop line, then the turn."""
    lane = engine.road_network.get_lane(v.lane_id)
    road = engine.road_network.get_road(lane.road_id)
    L = engine.road_network.get_road_length(road)
    step_dt = pc.PREDICTION_HORIZON_S / pc.PREDICTION_STEPS
    dist_stop, geom = turn

    def project(speed):
        out = []
        for k in range(pc.PREDICTION_STEPS + 1):
            d = abs(speed) * k * step_dt
            if d > dist_stop:
                (x, z), hd = engine._predicted_turn_point(geom, d - dist_stop)
            else:
                f = min(1.0, v.position + d / L)
                x, z = engine._lane_world_pos(lane, road, f)
                x2, z2 = engine._lane_world_pos(lane, road, min(1.0, f + 0.005))
                hd = math.atan2(z2 - z, x2 - x)
            out.append((x, z, hd if hd is not None else 0.0))
        return out
    return project


def observe(self, engine):
    before = self.over_yields
    orig_observe(self, engine)
    if self.over_yields == before:
        return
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
        pos, h = engine._resolve_vehicle_pose(v)
        L, W = engine._vehicle_dimensions(v)
        free = D._free_speed_mps(engine, v, speed)
        if D._closest_conflict(pos, h, free, L, W, ped_states,
                               D._path_projector(engine, v)) is not None:
            continue
        if D._in_crosswalk_zone(engine, v, engine.pedestrians):
            continue
        hard = f <= pc.HARD_YIELD_FACTOR
        if v.type == "emergency":
            cands = {"emergency": f}
        else:
            cands = {"crosswalk": engine._pedestrian_speed_factor(v),
                     "in_lane": engine._pedestrian_in_lane_factor(v, pos, h),
                     "turning": (engine._turning_pedestrian_clearance_factor(v, pos, h)
                                 if v.turn_arc is not None and v.turn_arc_gating else 1.0)}
            hz = engine._ped_hazards.get(v.id)
            cands["hazard"] = hz["factor"] if hz else 1.0
        rule = min(cands, key=cands.get) if min(cands.values()) < 1.0 else "post-processing"
        key = rule
        if rule == "hazard":
            road_len = engine.road_network.get_road_length(
                engine.road_network.get_road(engine.road_network.get_lane(v.lane_id).road_id))
            turn = None if NO_TURN else engine._predicted_turn_path(v, road_len, 60.0)
            if turn is not None:
                agrees = D._closest_conflict(pos, h, free, L, W, ped_states,
                                             turn_path_fn(engine, v, turn)) is not None
                key = "hazard/predicted_turn/" + ("detector_model_agrees" if agrees
                                                   else "detector_model_disagrees")
                if len(examples) < 15 and not agrees:
                    examples.append({"t": round(engine.time, 2), "vehicle": v.id,
                                     "speed": round(speed, 2), "factor": round(f, 3),
                                     "hazard": engine._ped_hazards.get(v.id),
                                     "dist_to_stop": round(turn[0], 1)})
            else:
                key = "hazard/no_turn"
        counts[key + ("/hard" if hard else "")] += 1


D.observe = observe
random.seed(SEED)
with contextlib.redirect_stdout(io.StringIO()):
    rn = RoadNetwork()
    rn.load_from_json("data/maps/keskustori.json")
    e = SimulationEngine(rn)
    if NO_TURN:
        e._predicted_turn_path = lambda *x, **k: None
    e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
    for _ in range(int(SECS / DT)):
        e.update(DT)
c = e.pedestrian_conflict
report = {"config": [VEH, PED, SECS, SEED, "no_turn" if NO_TURN else "current"],
          "detector_over_yields": c.over_yields, "detector_over_yields_hard": c.over_yields_hard,
          "detector_under_yields": c.under_yields,
          "attributed": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
          "disagree_examples": examples}
print(json.dumps(report, indent=1, default=str))
if OUT:
    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=1, default=str)
