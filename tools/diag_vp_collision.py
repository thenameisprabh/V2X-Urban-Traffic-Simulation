"""Locate the vehicle/pedestrian collision at 40 veh / 25 ped / seed 2 and
report which crossing it happened on."""
import math, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine

V, P, SEED, SECS = 40, 25, 2, 300.0
DT = 1/60
random.seed(SEED)
rn = RoadNetwork(); rn.load_from_json(str(ROOT/"data/maps/keskustori.json"))
e = SimulationEngine(rn); e.spawn_agents({"vehicles": V, "pedestrians": P})

prev_vp = 0
for _ in range(int(SECS/DT)):
    # snapshot pedestrian context BEFORE the tick so we can attribute
    snap = {p.id: (p.state, p.crosswalk_id, p.cross_progress, p.wait_time,
                   e._pedestrian_world_pos(p)[0]) for p in e.pedestrians}
    e.update(DT)
    if e.collision_count_vehicle_pedestrian > prev_vp:
        prev_vp = e.collision_count_vehicle_pedestrian
        print(f"*** VEHICLE/PEDESTRIAN COLLISION #{prev_vp} at t={e.time:.2f}s")
        # find the closest vehicle/pedestrian pair right now
        best = None
        for p in e.pedestrians:
            pp, _ = e._pedestrian_world_pos(p)
            for v in e.vehicles:
                vp_, vh = e._resolve_vehicle_pose(v)
                vl, vw = e._vehicle_dimensions(v)
                g = e._point_rect_gap(pp, vp_, vh, vl, vw)
                if best is None or g < best[0]:
                    best = (g, p, v, pp)
        g, p, v, pp = best
        st, cw, prog, wt, _ = snap.get(p.id, ('?', None, 0, 0, None))
        geom = rn.crosswalk_geometry.get(cw) or {}
        iid, dirn = geom.get('intersection_id'), geom.get('direction')
        sig = e.intersection_manager.get_signal_state(iid, dirn) if iid else None
        print(f"    pedestrian  : {p.id} state={st} pos={pp}")
        print(f"    crosswalk   : {cw}  -> {iid} {dirn}   signal={sig}")
        print(f"    cross_progress={prog:.2f}  wait_time={wt:.2f}s")
        print(f"    vehicle     : {v.id} type={getattr(v,"vehicle_type","?")} lane={v.lane_id} "
              f"speed={e._vehicle_speed_mps(v):.2f} m/s")
        print(f"    footprint gap: {g:.3f} m")
        print(f"    ped sidewalk : {p.sidewalk_id} t={p.position:.4f} walk_dir={p.walk_dir}")
        print(f"    sidewalk point INSIDE a carriageway: "
              f"{e._sidewalk_point_in_road(p.sidewalk_id, p.position)}")
        print(f"    road_escape_dir={p.road_escape_dir} interval={p.road_escape_interval}")
        mask = e._sidewalk_road_mask(p.sidewalk_id, allow_crossings=False)
        print(f"    road mask on this sidewalk: {[(round(a,4),round(b,4)) for a,b in mask]}")
        vpos, vh = e._resolve_vehicle_pose(v)
        print(f"    vehicle world pos {vpos} heading {vh:.2f}")
        break
else:
    print("no vehicle/pedestrian collision reproduced")
