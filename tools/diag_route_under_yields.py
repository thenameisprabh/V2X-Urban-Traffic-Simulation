#!/usr/bin/env python
"""
What are the under-yields the ROUTE-AWARE detector finds?

    python tools/diag_route_under_yields.py VEH PED SECONDS SEED [--out=f.json]

Since 2026-09-27 the independent detector projects an uncommitted vehicle
along both routes it may drive: straight on, and the turn
`_select_outgoing_lane` will make at the stop line. That is strictly more
than it used to look at, so it can find failures to yield the old model could
not see -- which is the point, and which means any it does find have to be
audited rather than assumed to be artefacts.

For every under-yield tick this records:

  which route the conflict is on   straight-only, turn-only, or both;
  the pedestrian's state           the engine's own K1 turn projection is
                                   applied ONLY to CROSSING pedestrians (it
                                   was narrowed to them on 2026-09-26 after
                                   projecting the turn against everyone
                                   raised soft over-yields 63 % and reached
                                   two latent junction interlocks), so a
                                   turn-only conflict with a SIDEWALK
                                   pedestrian is a known, deliberate gap
                                   rather than a new defect;
  every engine pedestrian rule's value on that tick;
  the real body gap that followed, over the next 4 s.

The last one is the test that matters: a predicted conflict that never came
within a body length is a prediction that did not come true, and a detector
over a 3 s horizon makes those. A predicted conflict the vehicle then drove
close to is a real lag.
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

import src.simulation_engine as se                        # noqa: E402
from src.road_network import RoadNetwork                  # noqa: E402
from src.simulation_engine import SimulationEngine        # noqa: E402
from src.safety import pedestrian_conflict as pc          # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
VEH = int(args[0]) if args else 70
PED = int(args[1]) if len(args) > 1 else 40
SECS = float(args[2]) if len(args) > 2 else 120.0
SEED = int(args[3]) if len(args) > 3 else 99
OUT = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out=")), None)
DT = 1.0 / 60.0
D = pc.PedestrianConflictDetector

records = []
follow = {}          # (vehicle_id, ped_id) -> record still being followed
counts = collections.Counter()
orig_observe = D.observe


def body_gap(engine, vehicle, ped):
    try:
        pos, heading = engine._resolve_vehicle_pose(vehicle)
        ppos, _ = engine._pedestrian_world_pos(ped)
    except Exception:
        return None
    if pos is None or ppos is None:
        return None
    length, width = engine._vehicle_dimensions(vehicle)
    return engine._point_rect_gap(ppos, pos, heading, length,
                                  width) - se.PEDESTRIAN_RADIUS_M


def observe(self, engine):
    before = self.under_yields
    orig_observe(self, engine)

    veh_by_id = {v.id: v for v in engine.vehicles}
    ped_by_id = {p.id: p for p in engine.pedestrians}
    for key, rec in list(follow.items()):
        v, p = veh_by_id.get(key[0]), ped_by_id.get(key[1])
        if v is None or p is None:
            rec["followed_ticks"] = rec.get("followed_ticks", 0)
            follow.pop(key)
            continue
        g = body_gap(engine, v, p)
        if g is not None and (rec["min_body_gap_after_m"] is None
                              or g < rec["min_body_gap_after_m"]):
            rec["min_body_gap_after_m"] = round(g, 3)
        rec["ticks_left"] -= 1
        if rec["ticks_left"] <= 0:
            rec.pop("ticks_left", None)
            follow.pop(key)

    if self.under_yields == before:
        return

    ped_states = []
    for ped in engine.pedestrians:
        position, _h = engine._pedestrian_world_pos(ped)
        if position is None:
            continue
        ped_states.append((ped, position, D._pedestrian_velocity(engine, ped, position)))

    factors = engine._last_pedestrian_factors
    for vehicle in engine.vehicles:
        position, heading = engine._resolve_vehicle_pose(vehicle)
        if position is None:
            continue
        speed = engine._vehicle_speed_mps(vehicle)
        length, width = engine._vehicle_dimensions(vehicle)
        free = D._free_speed_mps(engine, vehicle, speed)
        turn = D._predicted_turn(engine, vehicle)
        union = self._closest_conflict_on_routes(
            engine, vehicle, position, heading, free, length, width,
            ped_states, turn)
        if union is None:
            continue
        if factors.get(vehicle.id, 1.0) < pc.YIELD_FACTOR_THRESHOLD:
            continue
        actual = self._closest_conflict_on_routes(
            engine, vehicle, position, heading, speed, length, width,
            ped_states, turn) if abs(speed) < free - 1e-9 else union
        if actual is None:
            continue
        if D._can_still_stop(engine, vehicle, abs(speed) * actual[2]):
            continue

        ped = union[0]
        straight = D._closest_conflict(
            position, heading, free, length, width, ped_states,
            D._path_projector(engine, vehicle, turn=False))
        on_straight = straight is not None
        on_turn = turn is not None and D._closest_conflict(
            position, heading, free, length, width, ped_states,
            D._path_projector(engine, vehicle, turn=turn)) is not None
        route = ("both" if on_straight and on_turn
                 else "straight_only" if on_straight
                 else "turn_only" if on_turn else "unresolved")

        hz = engine._ped_hazards.get(vehicle.id)
        rec = {
            "t": round(engine.time, 3), "vehicle": vehicle.id,
            "vehicle_type": vehicle.type, "pedestrian": ped.id,
            "pedestrian_state": ped.state,
            "route": route,
            "engine_projects_turn_for_this_pedestrian": ped.state == "CROSSING",
            "on_turn_arc": getattr(vehicle, "turn_arc", None) is not None,
            "predicted_outgoing_lane": (turn[1]["lane"].id if turn else None),
            "speed_mps": round(speed, 3), "free_speed_mps": round(free, 3),
            "time_to_conflict_s": round(union[2], 3),
            "predicted_gap_m": round(union[1], 3),
            "crosswalk_rule": round(engine._pedestrian_speed_factor(vehicle), 4),
            "in_lane_rule": round(
                engine._pedestrian_in_lane_factor(vehicle, position, heading), 4),
            "hazard_rule": (hz["factor"] if hz else 1.0),
            "applied_factor": round(factors.get(vehicle.id, 1.0), 4),
            "min_body_gap_after_m": body_gap(engine, vehicle, ped),
            "ticks_left": int(4.0 / DT),
        }
        records.append(rec)
        follow[(vehicle.id, ped.id)] = rec
        counts[route + "/" + ped.state] += 1


D.observe = observe
random.seed(SEED)
with contextlib.redirect_stdout(io.StringIO()):
    rn = RoadNetwork()
    rn.load_from_json("data/maps/keskustori.json")
    engine = SimulationEngine(rn)
    engine.spawn_agents({"vehicles": VEH, "pedestrians": PED})
    for _ in range(int(SECS / DT)):
        engine.update(DT)

for rec in records:
    rec.pop("ticks_left", None)
summary = engine.pedestrian_conflict.summary()
metrics = engine.get_metrics()["safety"]
gaps = [r["min_body_gap_after_m"] for r in records
        if r["min_body_gap_after_m"] is not None]
report = {
    "config": {"vehicles": VEH, "pedestrians": PED, "seconds": SECS, "seed": SEED},
    "detector_under_yields": summary["under_yields"],
    "observation_errors": summary["observation_errors"],
    "captured": len(records),
    "by_route_and_state": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
    "min_body_gap_after_m": {
        "min": round(min(gaps), 3) if gaps else None,
        "median": round(sorted(gaps)[len(gaps) // 2], 3) if gaps else None,
        "under_1m": sum(1 for g in gaps if g < 1.0),
        "under_0m": sum(1 for g in gaps if g < 0.0),
    },
    "vp_collisions": metrics["vehicle_pedestrian_collisions"],
    "worst_unyielded_gap_m": summary["worst_unyielded_gap_m"],
    "examples": records[:12],
}
print(json.dumps(report, indent=1, default=str))
if OUT:
    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=1, default=str)
