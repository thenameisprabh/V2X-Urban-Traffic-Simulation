"""Reproduce and explain the longest vehicle stall in a run."""
import json, math, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine

V, P, SEED, SEC = 50, 25, 1234, 300.0
if len(sys.argv) > 1: V, P, SEED = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
if len(sys.argv) > 4: SEC = float(sys.argv[4])
DT = 1/60
STALL = 0.15

random.seed(SEED)
rn = RoadNetwork(); rn.load_from_json(str(ROOT/"data/maps/keskustori.json"))
e = SimulationEngine(rn); e.spawn_agents({"vehicles": V, "pedestrians": P})

since, best, snaps = {}, (0.0, None, 0.0), {}
for tick in range(int(SEC/DT)):
    e.update(DT)
    t = e.time
    live = set()
    for v in e.vehicles:
        live.add(v.id)
        if e._vehicle_speed_mps(v) < STALL:
            since.setdefault(v.id, t)
            d = t - since[v.id]
            if d > best[0]:
                best = (d, v.id, since[v.id])
            if v.id == best[1] and d > 20 and int(d) % 20 == 0 and round(d) not in snaps:
                pos, hd = e._resolve_vehicle_pose(v)
                band = e._crossing_band_state(v)
                snaps[round(d)] = {
                    "t": round(t,1), "held_s": round(d,1),
                    "pos": [round(pos[0],2), round(pos[1],2)],
                    "lane": v.lane_id, "lane_t": round(v.position,4),
                    "heading_deg": round(math.degrees(hd),1),
                    "type": v.type,
                    "awaiting_uturn": v.awaiting_uturn,
                    "following_f": e._last_following_factors.get(v.id),
                    "pedestrian_f": e._last_pedestrian_factors.get(v.id),
                    "signal": (lambda u: None if u is None else
                               {"intersection": u[0], "dist_m": round(u[2],1),
                                "state": e.intersection_manager.get_signal_state(
                                    u[0], rn.get_lane_group(v.lane_id))})(
                                        e._get_upcoming_signal(v)),
                    "gate_hold": e._gate_holds.get(v.id),
                    "crossing_gate_hold": e._crossing_gate_holds.get(v.id),
                    "blockers": dict(e._blocking_sources.get(v.id) or {}),
                    "crossing_band": None if band is None else {
                        "id": band[0], "d_center_m": round(band[2],2),
                        "half_len": band[3]},
                    "crossing_dwell": round(v.crossing_dwell_time,2),
                    "peds_near": [(p.id, p.state,
                                   round(math.hypot(*(a-b for a,b in zip(
                                       e._pedestrian_world_pos(p)[0], pos))),2))
                                  for p in e.pedestrians
                                  if math.hypot(*(a-b for a,b in zip(
                                      e._pedestrian_world_pos(p)[0], pos))) < 18],
                }
        else:
            since.pop(v.id, None)
    for g in [k for k in since if k not in live]:
        since.pop(g, None)

print(f"worst stall {best[0]:.1f}s  vehicle={best[1]}  from t={best[2]:.1f}")
for k in sorted(snaps):
    print(f"\n--- held {k}s ---\n{json.dumps(snaps[k], indent=1, default=str)}")
