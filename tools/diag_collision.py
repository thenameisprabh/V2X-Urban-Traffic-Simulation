"""Reproduce a collision and dump the full state of both parties."""
import math, os, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
DT = 1/60
random.seed(1234)
rn = RoadNetwork(); rn.load_from_json(str(ROOT/"data/maps/keskustori.json"))
e = SimulationEngine(rn)
e.spawn_agents({"vehicles":70,"pedestrians":40,"vehicle_types":{"car":58,"truck":6,"bus":6}})

def dump(v, tag):
    pos, hd = e._resolve_vehicle_pose(v)
    lane = rn.get_lane(v.lane_id)
    L, W = e._vehicle_dimensions(v)
    print(f"  {tag} {v.id} type={v.type} lane={v.lane_id} pos_t={v.position:.4f} "
          f"world=({pos[0]:.2f},{pos[1]:.2f}) hd={math.degrees(hd):.1f} L={L} W={W} "
          f"turn_arc={'YES' if v.turn_arc else 'no'} mps={e._vehicle_speed_mps(v):.2f} "
          f"lane_w={getattr(lane,'width',None)}")
    if v.turn_arc:
        a = v.turn_arc
        print(f"      arc s={a['s']} e={a['e']} start_t={a['start_t']:.4f} end_t={a['end_t']:.4f}")
    print(f"      following_f={e._last_following_factors.get(v.id)} ped_f={e._last_pedestrian_factors.get(v.id)}")

prev = 0
for i in range(int(200/DT)):
    e.update(DT)
    if e.collision_count > prev:
        prev = e.collision_count
        print(f"\n=== COLLISION #{prev} at tick {e.tick} t={e.time:.2f} ===")
        for key, sev in e._pair_severity.items():
            if sev != 'collision':
                continue
            (ka, ida), (kb, idb) = key
            for kind, eid in ((ka, ida), (kb, idb)):
                if kind == 'V':
                    v = next((x for x in e.vehicles if x.id == eid), None)
                    if v: dump(v, 'VEH')
                else:
                    p = next((x for x in e.pedestrians if x.id == eid), None)
                    if p:
                        pp, ph = e._pedestrian_world_pos(p)
                        print(f"  PED {p.id} state={p.state} sw={p.sidewalk_id} cw={p.crosswalk_id} "
                              f"world=({pp[0]:.2f},{pp[1]:.2f}) prog={p.cross_progress:.3f} "
                              f"squeeze={p.cross_squeezing} retreat={p.cross_retreating} "
                              f"stall={p.cross_stall_time:.1f}")
        if prev >= 4: break
print("\nTOTAL VV", e.collision_count_vehicle_vehicle, "VP", e.collision_count_vehicle_pedestrian)
