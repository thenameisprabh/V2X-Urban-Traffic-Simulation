#!/usr/bin/env python
"""
Where do HARD over-yields come from?

    python tools/diag_over_yields.py [vehicles] [pedestrians] [seconds] [seed] [out.json]

A hard over-yield is the detector's: a MOVING vehicle whose applied
pedestrian factor is <= 0.05 while the detector predicts no conflict and
the vehicle is not in a crossing's zone. This wraps the detector's own
classification (by re-running its public pieces after each tick, read-only)
and, for every hard over-yield tick, records which engine pedestrian
sub-rule was at or below 0.05 -- crosswalk, in-lane, turning, predicted-path
hazard (with the hazard record) -- or none of them (i.e. the stall-recovery
or crossing-escape post-processing).
"""
import collections
import contextlib
import io
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from src.road_network import RoadNetwork                  # noqa: E402
from src.simulation_engine import SimulationEngine        # noqa: E402
from src.safety import pedestrian_conflict as pc          # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
VEH = int(args[0]) if len(args) > 0 else 70
PED = int(args[1]) if len(args) > 1 else 40
SECS = float(args[2]) if len(args) > 2 else 300
SEED = int(args[3]) if len(args) > 3 else 7
OUT = args[4] if len(args) > 4 else None
DT = 1.0 / 60.0
D = pc.PedestrianConflictDetector

records = []
orig_observe = D.observe


def observe(self, engine):
    hard_before = self.over_yields_hard
    orig_observe(self, engine)
    if self.over_yields_hard == hard_before:
        return
    # Re-identify which vehicles were hard over-yields this tick, with the
    # detector's own tests.
    factors = engine._last_pedestrian_factors
    ped_states = []
    for ped in engine.pedestrians:
        p, _ = engine._pedestrian_world_pos(ped)
        ped_states.append((ped, p, D._pedestrian_velocity(engine, ped, p)))
    for v in engine.vehicles:
        f = factors.get(v.id, 1.0)
        if f > pc.HARD_YIELD_FACTOR:
            continue
        speed = engine._vehicle_speed_mps(v)
        if abs(speed) <= pc.STOPPED_SPEED_MPS:
            continue
        pos, h = engine._resolve_vehicle_pose(v)
        length, width = engine._vehicle_dimensions(v)
        free = D._free_speed_mps(engine, v, speed)
        if D._closest_conflict(pos, h, free, length, width, ped_states,
                               D._path_projector(engine, v)) is not None:
            continue
        if D._in_crosswalk_zone(engine, v, engine.pedestrians):
            continue
        cw = engine._pedestrian_speed_factor(v)
        lane = engine._pedestrian_in_lane_factor(v, pos, h)
        turn = (engine._turning_pedestrian_clearance_factor(v, pos, h)
                if v.turn_arc is not None and v.turn_arc_gating else 1.0)
        hz = engine._ped_hazards.get(v.id)
        hz_f = hz["factor"] if hz else 1.0
        rules = [name for name, val in (("crosswalk", cw), ("in_lane", lane),
                                        ("turning", turn), ("hazard", hz_f))
                 if val <= pc.HARD_YIELD_FACTOR]
        records.append({"tick": engine.tick, "vehicle": v.id, "speed": round(speed, 3),
                        "rules": rules or ["post-processing"],
                        "hazard": hz, "arc": v.turn_arc is not None,
                        "stall_s": round(v.pedestrian_stall_time, 2)})


D.observe = observe
random.seed(SEED)
with contextlib.redirect_stdout(io.StringIO()):
    rn = RoadNetwork()
    rn.load_from_json("data/maps/keskustori.json")
    e = SimulationEngine(rn)
    e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
    for _ in range(int(SECS / DT)):
        e.update(DT)

c = e.pedestrian_conflict
by_rule = collections.Counter("+".join(r["rules"]) for r in records)
hz_state = collections.Counter(r["hazard"]["pedestrian_state"] for r in records if r["hazard"])
report = {"config": [VEH, PED, SECS, SEED], "detector_hard_over_yields": c.over_yields_hard,
          "recaptured": len(records), "by_binding_rule": dict(by_rule),
          "hazard_pedestrian_state": dict(hz_state),
          "speeds": {"<0.5": sum(1 for r in records if r["speed"] < 0.5),
                     ">=0.5": sum(1 for r in records if r["speed"] >= 0.5)},
          "sample": records[:12]}
print(json.dumps(report, indent=1, default=str))
if OUT:
    with open(OUT, "w") as fh:
        json.dump({"report": report, "records": records}, fh, indent=1, default=str)
