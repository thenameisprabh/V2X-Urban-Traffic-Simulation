import sys, random
sys.path.insert(0,'.')
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
DT=1/60
random.seed(int(sys.argv[1]) if len(sys.argv)>1 else 1234)
rn=RoadNetwork(); rn.load_from_json("data/maps/keskustori.json")
e=SimulationEngine(rn)
e.spawn_agents({"vehicles":70,"pedestrians":40,"vehicle_types":{"car":58,"truck":6,"bus":6}})
for i in range(int(300/DT)):
    e.update(DT)
    if i % 3600 == 0:
        m=e.get_metrics()
        print(f"t={e.time:6.1f} VV={e.collision_count_vehicle_vehicle} VP={e.collision_count_vehicle_pedestrian} "
              f"near={e.near_miss_count} veh={len(e.vehicles)} peds={len(e.pedestrians)} avg={m['vehicles']['average_speed_mps']}", flush=True)
print("FINAL VV", e.collision_count_vehicle_vehicle, "VP", e.collision_count_vehicle_pedestrian,
      "near", e.near_miss_count, "minsep", e.min_separation_observed)
