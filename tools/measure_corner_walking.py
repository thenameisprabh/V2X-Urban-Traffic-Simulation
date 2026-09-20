"""
Measure the "junction-corner walking" limitation, rather than asserting it.

A pedestrian following a sidewalk along an avenue passes the mouths of the
side streets that join it. The map's footways are continuous polylines, so
at those mouths the pedestrian is briefly on a carriageway without using a
crosswalk. That is a real modelling gap, and the honest thing to do with it
is to say how big it is.

This walks a full population for a fixed time and, every tick, tests every
pedestrian that is NOT crossing against the real lane geometry
(RoadNetwork.point_is_on_vehicle_lane -- the same test the crossing proof
uses). It reports:

  * what fraction of non-crossing pedestrian time is spent on a carriageway
  * the longest single such episode, and where
  * the closest any vehicle came to a pedestrian during one, so the safety
    consequence is measured and not assumed

    python tools/measure_corner_walking.py [seconds] [seed] [out.json]
"""

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.road_network import RoadNetwork          # noqa: E402
from src.simulation_engine import SimulationEngine  # noqa: E402

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1234
OUT = sys.argv[3] if len(sys.argv) > 3 else "artifacts/final/corner_walking.json"
DT = 1 / 60


def main():
    random.seed(SEED)
    rn = RoadNetwork()
    rn.load_from_json(str(ROOT / "data" / "maps" / "keskustori.json"))
    engine = SimulationEngine(rn)
    engine.spawn_agents({"vehicles": 70, "pedestrians": 40})

    noncross_ticks = 0
    in_road_ticks = 0
    run = {}                 # ped id -> current continuous seconds in road
    worst = {"s": 0.0, "id": None, "sidewalk": None, "pos": None}
    closest = {"m": None, "ped": None, "vehicle": None}
    episodes = 0

    for _ in range(int(SECONDS / DT)):
        engine.update(DT)
        veh = [(v.id, engine._resolve_vehicle_pose(v)[0]) for v in engine.vehicles]
        veh = [(vid, p) for vid, p in veh if p]
        for ped in engine.pedestrians:
            if ped.state == "CROSSING":
                run.pop(ped.id, None)
                continue
            noncross_ticks += 1
            pos, _h = engine._pedestrian_world_pos(ped)
            if not rn.point_is_on_vehicle_lane(pos):
                if ped.id in run:
                    run.pop(ped.id, None)
                continue

            in_road_ticks += 1
            if ped.id not in run:
                episodes += 1
                run[ped.id] = 0.0
            run[ped.id] += DT
            if run[ped.id] > worst["s"]:
                worst = {"s": run[ped.id], "id": ped.id,
                         "sidewalk": ped.sidewalk_id,
                         "pos": [round(pos[0], 1), round(pos[1], 1)]}
            for vid, vp in veh:
                d = math.hypot(vp[0] - pos[0], vp[1] - pos[1])
                if closest["m"] is None or d < closest["m"]:
                    closest = {"m": round(d, 2), "ped": ped.id, "vehicle": vid}

    metrics = engine.get_metrics()["safety"]
    report = {
        "seconds": SECONDS,
        "seed": SEED,
        "population": {"vehicles": 70, "pedestrians": 40},
        "non_crossing_pedestrian_ticks": noncross_ticks,
        "ticks_on_a_carriageway": in_road_ticks,
        "fraction_of_non_crossing_time_on_a_carriageway":
            round(in_road_ticks / max(1, noncross_ticks), 5),
        "episodes": episodes,
        "longest_episode_s": round(worst["s"], 2),
        "longest_episode_pedestrian": worst["id"],
        "longest_episode_sidewalk": worst["sidewalk"],
        "longest_episode_position": worst["pos"],
        # Centre-to-centre, not footprint gap -- deliberately the harsher
        # reading of the two.
        "closest_vehicle_centre_during_an_episode_m": closest["m"],
        "closest_pair": [closest["ped"], closest["vehicle"]],
        "vehicle_pedestrian_collisions_over_the_run":
            metrics["vehicle_pedestrian_collisions"],
        "near_misses_over_the_run": metrics["near_misses"],
    }
    print(json.dumps(report, indent=2))
    out = Path(OUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("written:", out)


if __name__ == "__main__":
    main()
