#!/usr/bin/env python
"""
Attribute the high-density stall regression to one change of this pass by
reverting each change in isolation at runtime.

    python tools/bisect_stall.py <variant>

variants:
  current       everything as shipped
  old_arcs      reproduce the old arc-deletion bug and no U-turn arcs
  old_yellow    distance-only yellow commit
  no_detector   pedestrian-conflict detector not observing
"""
import contextlib, io, json, os, random, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from src.road_network import RoadNetwork                  # noqa: E402
from src.simulation_engine import SimulationEngine        # noqa: E402

variant = sys.argv[1] if len(sys.argv) > 1 else "current"
VEH = int(os.environ.get("BISECT_VEH", 120))
PED = int(os.environ.get("BISECT_PED", 60))
SECS, SEED = 180, 1234

if variant == "old_arcs":
    orig = SimulationEngine._turn_arc_is_clear

    def buggy(self, vehicle):
        ok = orig(self, vehicle)
        vehicle.turn_arc = None          # what the old sampling did
        return ok
    SimulationEngine._turn_arc_is_clear = buggy
    SimulationEngine._assign_uturn_arc = lambda self, *a, **k: None
if variant == "no_release":
    import src.simulation_engine as se
    se.TURN_ARC_STALL_RELEASE_S = 1e9
if variant == "old_yellow":
    SimulationEngine._can_stop_safely = lambda self, v, gap: False

random.seed(SEED)
with contextlib.redirect_stdout(io.StringIO()):
    rn = RoadNetwork(); rn.load_from_json("data/maps/keskustori.json")
    e = SimulationEngine(rn)
    e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
    if variant == "no_detector":
        e.pedestrian_conflict.observe = lambda engine: None
    longest = 0.0
    t = time.perf_counter()
    for _ in range(60 * SECS):
        e.update(1 / 60)
        for v in e.vehicles:
            longest = max(longest, v.stall_time)
    el = time.perf_counter() - t
s = e.get_metrics()["safety"]
print(json.dumps({"variant": variant, "ms_per_tick": round(el / (60 * SECS) * 1000, 2),
                  "longest_stall_s": round(longest, 1),
                  "stalled_over_60s_at_end": sum(v.stall_time > 60 for v in e.vehicles),
                  "vv": s["vehicle_vehicle_collisions"], "vp": s["vehicle_pedestrian_collisions"],
                  "near": s["near_misses"], "minsep": s["min_separation_m"]}))
