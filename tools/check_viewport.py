"""How many agents are actually inside the map's own default camera view?

The default view is the first thing an evaluator sees, so "is there traffic
in it" is a measurable property, not a matter of taste.
"""
import json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine

V = int(sys.argv[1]) if len(sys.argv) > 1 else 45
P = int(sys.argv[2]) if len(sys.argv) > 2 else 30
SEC = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
DT = 1/60
random.seed(7)
rn = RoadNetwork(); rn.load_from_json(str(ROOT/"data/maps/keskustori.json"))
view = rn.metadata["default_view"]
cx, cz = view["center"]
w = float(sys.argv[4]) if len(sys.argv) > 4 else view["width_m"]
h = w * 950 / 1600
e = SimulationEngine(rn)
e.spawn_agents({"vehicles": V, "pedestrians": P,
                "vehicle_types": {"car": int(V*0.8), "truck": max(1,V//12),
                                  "bus": max(1,V//12)}})

def count(tag):
    vs = [v for v in e.vehicles
          if abs(e._resolve_vehicle_pose(v)[0][0]-cx) <= w/2
          and abs(e._resolve_vehicle_pose(v)[0][1]-cz) <= h/2]
    ps = [p for p in e.pedestrians
          if abs(e._pedestrian_world_pos(p)[0][0]-cx) <= w/2
          and abs(e._pedestrian_world_pos(p)[0][1]-cz) <= h/2]
    print(f"{tag:>8}  in view: {len(vs):2d} vehicles / {len(e.vehicles):2d} total,"
          f"  {len(ps):2d} pedestrians / {len(e.pedestrians):2d} total")
    return len(vs), len(ps)

print(f"default view: centre=({cx},{cz}) {w:.0f} x {h:.0f} m")
count("t=0")
samples = []
for tick in range(int(SEC/DT)):
    e.update(DT)
    if tick and tick % 600 == 0:
        samples.append(count(f"t={e.time:.0f}s"))
if samples:
    print(f"\nmean in view: {sum(s[0] for s in samples)/len(samples):.1f} vehicles, "
          f"{sum(s[1] for s in samples)/len(samples):.1f} pedestrians")
