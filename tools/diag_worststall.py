"""Find and explain the longest vehicle stall in a given run."""
import math, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine

V   = int(sys.argv[1]) if len(sys.argv) > 1 else 50
P   = int(sys.argv[2]) if len(sys.argv) > 2 else 25
SEED= int(sys.argv[3]) if len(sys.argv) > 3 else 2
SEC = float(sys.argv[4]) if len(sys.argv) > 4 else 300.0
DT  = 1/60
STALL = 0.15

random.seed(SEED)
rn = RoadNetwork(); rn.load_from_json(str(ROOT/"data/maps/keskustori.json"))
e  = SimulationEngine(rn); e.spawn_agents({"vehicles": V, "pedestrians": P})

since, best = {}, (0.0, None, None)
snapshots = {}
for tick in range(int(SEC/DT)):
    e.update(DT)
    t = e.time
    live = set()
    for v in e.vehicles:
        live.add(v.id)
        if e._vehicle_speed_mps(v) < STALL:
            since.setdefault(v.id, t)
            dur = t - since[v.id]
            if dur > best[0]:
                best = (dur, v.id, since[v.id])
            # snapshot the peak context for the current champion
            if v.id == best[1] and dur > 15 and int(dur) % 10 == 0:
                pos, hd = e._resolve_vehicle_pose(v)
                snapshots[round(dur)] = {
                    "t": round(t,1), "pos": [round(pos[0],2), round(pos[1],2)],
                    "lane": v.lane_id, "position": round(v.position,4),
                    "heading_deg": round(math.degrees(hd),1),
                    "following_f": e._last_following_factors.get(v.id),
                    "ped_f": e._last_pedestrian_factors.get(v.id),
                    "blockers": dict(e._blocking_sources.get(v.id) or {}),
                    "gate_hold": e._gate_holds.get(v.id),
                    "crossing_gate_hold": e._crossing_gate_holds.get(v.id),
                    "stall_time": round(v.stall_time,1),
                    "creep_claim": bool(v.creep_claim),
                    "crossing_dwell": round(v.crossing_dwell_time,2),
                    "band": e._crossing_band_state(v),
                    "near": sorted(
                        [(o.id, round(math.hypot(*(a-b for a,b in zip(
                            e._resolve_vehicle_pose(o)[0], pos))),2),
                          round(e._vehicle_speed_mps(o),2))
                         for o in e.vehicles if o.id != v.id
                         and math.hypot(*(a-b for a,b in zip(
                             e._resolve_vehicle_pose(o)[0], pos))) < 22],
                        key=lambda r: r[1])[:6],
                    "peds_near": [
                        (p.id, p.state, round(math.hypot(*(a-b for a,b in zip(
                            e._pedestrian_world_pos(p)[0], pos))),2))
                        for p in e.pedestrians
                        if math.hypot(*(a-b for a,b in zip(
                            e._pedestrian_world_pos(p)[0], pos))) < 15],
                }
        else:
            since.pop(v.id, None)
    for gone in [k for k in since if k not in live]:
        since.pop(gone, None)

print(f"worst stall: {best[0]:.1f}s  vehicle={best[1]}  started t={best[2]:.1f}")
import json
for k in sorted(snapshots): print(f"\n--- stalled {k}s ---\n{json.dumps(snapshots[k], indent=1)}")
