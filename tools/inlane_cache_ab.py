"""Same-process A/B for the 2026-09-27 flat pedestrian-position list.

Alternates the two forms of _pedestrian_in_lane_factor in ONE process, same
seed, and reports both tick cost and every safety counter, so 'faster' and
'identical' are measured together rather than argued.
"""
import contextlib, io, json, math, os, random, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
import src.simulation_engine as se

VEH = int(sys.argv[1]) if len(sys.argv) > 1 else 70
PED = int(sys.argv[2]) if len(sys.argv) > 2 else 40
SECS = float(sys.argv[3]) if len(sys.argv) > 3 else 60
ROUNDS = int(sys.argv[4]) if len(sys.argv) > 4 else 3
SEED = 1234
DT = 1.0 / 60.0

ORIGINAL = SimulationEngine._pedestrian_in_lane_factor

def legacy(self, vehicle, vehicle_pos, vehicle_heading):
    """The pre-2026-09-27 form: resolve every pedestrian per vehicle."""
    lane = self.road_network.get_lane(vehicle.lane_id)
    if lane is None:
        return 1.0
    half_width = (getattr(lane, 'width', None) or 3.5) / 2.0
    vehicle_length, _ = self._vehicle_dimensions(vehicle)
    half_length = vehicle_length / 2.0
    cos_h, sin_h = math.cos(vehicle_heading), math.sin(vehicle_heading)
    blocking_dist = None
    for ped in self.pedestrians:
        ped_pos, _h = self._pedestrian_world_pos(ped)
        dx = ped_pos[0] - vehicle_pos[0]
        dz = ped_pos[1] - vehicle_pos[1]
        ahead = dx * cos_h + dz * sin_h
        front_gap = ahead - half_length
        if front_gap >= se.PED_VEHICLE_SLOW_DISTANCE_M or ahead <= -half_length:
            continue
        lateral = abs(-dx * sin_h + dz * cos_h)
        if lateral > half_width + se.PEDESTRIAN_RADIUS_M:
            continue
        front_gap = max(0.0, front_gap)
        if blocking_dist is None or front_gap < blocking_dist:
            blocking_dist = front_gap
    if blocking_dist is None:
        return 1.0
    if blocking_dist <= se.PED_VEHICLE_STOP_DISTANCE_M:
        return 0.0
    span = se.PED_VEHICLE_SLOW_DISTANCE_M - se.PED_VEHICLE_STOP_DISTANCE_M
    return max(0.0, min(1.0, (blocking_dist - se.PED_VEHICLE_STOP_DISTANCE_M) / span))

def run(which):
    SimulationEngine._pedestrian_in_lane_factor = (
        ORIGINAL if which == "cached" else legacy)
    random.seed(SEED)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork(); rn.load_from_json("data/maps/keskustori.json")
        e = SimulationEngine(rn)
        e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
        ticks = int(SECS / DT)
        t0 = time.perf_counter()
        for _ in range(ticks):
            e.update(DT)
        elapsed = time.perf_counter() - t0
    m = e.get_metrics()["safety"]
    d = e.pedestrian_conflict.summary()
    return {
        "ms_per_tick": round(elapsed / ticks * 1000.0, 4),
        "vv": m["vehicle_vehicle_collisions"], "vp": m["vehicle_pedestrian_collisions"],
        "red": m["signal_compliance"]["red_light_violations"],
        "under_yields": d["under_yields"], "over_yields": d["over_yields"],
        "justified": d["justified_yields"], "anticipatory": d["anticipatory_yields"],
        "held": d["held_yields"], "conflicts": d["conflicts_detected"],
        "sum_positions": round(sum(v.position for v in e.vehicles), 9),
    }

rows = {"legacy": [], "cached": []}
for _ in range(ROUNDS):
    for which in ("legacy", "cached"):
        rows[which].append(run(which))
SimulationEngine._pedestrian_in_lane_factor = ORIGINAL

def med(xs):
    xs = sorted(xs); return xs[len(xs) // 2]

out = {"config": {"vehicles": VEH, "pedestrians": PED, "seconds": SECS,
                  "rounds": ROUNDS, "seed": SEED},
       "legacy_ms_per_tick": [r["ms_per_tick"] for r in rows["legacy"]],
       "cached_ms_per_tick": [r["ms_per_tick"] for r in rows["cached"]],
       "legacy_median_ms": med([r["ms_per_tick"] for r in rows["legacy"]]),
       "cached_median_ms": med([r["ms_per_tick"] for r in rows["cached"]])}
out["ratio"] = round(out["cached_median_ms"] / out["legacy_median_ms"], 4)
keys = [k for k in rows["legacy"][0] if k != "ms_per_tick"]
out["identical_behaviour"] = all(
    rows["legacy"][i][k] == rows["cached"][i][k]
    for i in range(ROUNDS) for k in keys)
out["counters_legacy"] = {k: rows["legacy"][0][k] for k in keys}
out["counters_cached"] = {k: rows["cached"][0][k] for k in keys}
print(json.dumps(out, indent=1))
if len(sys.argv) > 5:
    json.dump(out, open(sys.argv[5], "w"), indent=1)
