import math, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
DT=1/60
random.seed(1234)
rn=RoadNetwork(); rn.load_from_json(str(ROOT/"data/maps/keskustori.json"))
e=SimulationEngine(rn); e.spawn_agents({"vehicles":40,"pedestrians":10})
since={}
worst=(0,None)
for i in range(int(120/DT)):
    e.update(DT)
    live=set()
    for v in e.vehicles:
        if v.awaiting_uturn:
            live.add(v.id); since.setdefault(v.id, e.time)
            held=e.time-since[v.id]
            if held>worst[0]: worst=(held, v.id)
        else:
            since.pop(v.id, None)
print(f"longest continuous awaiting_uturn: {worst[0]:.1f}s  {worst[1]}")
v=next((x for x in e.vehicles if x.id==worst[1]), None)
if v:
    lane=rn.get_lane(v.lane_id); road=rn.get_road(lane.road_id)
    opp=next((o for o in road.lanes if o.id!=v.lane_id), None)
    print("  lane", v.lane_id, "pos", round(v.position,4), "type", v.type,
          "road", road.id, "len", round(rn.get_road_length(road),1))
    print("  opposite lane", opp.id if opp else None)
    if opp:
        b=e._landing_blocker(v, opp.id, 0.0)
        print("  landing at 0.0 blocked by:", b)
        for t in [0.02,0.05,0.1,0.2,0.35,0.5]:
            print(f"    landing at {t}: {e._landing_blocker(v, opp.id, t)}")
    print("  vehicles on opposite lane:",
          [(o.id, round(o.position,3), round(e._vehicle_speed_mps(o),2)) for o in e.vehicles if opp and o.lane_id==opp.id])
