"""
Why is nobody moving through a given intersection?

    python tools/diag_box.py <vehicles> <peds> <seed> <intersection_id> <at_time_s>

For every vehicle near the junction this replays, READ-ONLY, each test
_try_intersection_transition actually applies -- upcoming stop, chosen
outgoing lane, landing fraction, landing footprint, swept arc -- and names
the vehicle that fails it. That turns "winner: null" into "vehicle X cannot
turn because vehicle Y is standing on its landing point".
"""
import json, math, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src import simulation_engine as SE
from src.simulation_engine import SimulationEngine

V, P, SEED = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
XID = sys.argv[4]
AT_T = float(sys.argv[5])
DT = 1/60

random.seed(SEED)
rn = RoadNetwork(); rn.load_from_json(str(ROOT/"data/maps/keskustori.json"))
e = SimulationEngine(rn); e.spawn_agents({"vehicles": V, "pedestrians": P})
for _ in range(int(AT_T/DT)):
    e.update(DT)

X = rn.get_intersection(XID)
xp = X.position
out = {"t": round(e.time,2), "intersection": XID, "pos": list(xp),
       "zone_radius_m": SE.INTERSECTION_ZONE_RADIUS_M,
       "occupants": sorted(e._intersection_occupants.get(XID) or []),
       "signal_phase": e.intersection_manager.get_intersection_state(XID)
                       if hasattr(e.intersection_manager,'get_intersection_state') else None,
       "vehicles": []}

for v in e.vehicles:
    pos, hd = e._resolve_vehicle_pose(v)
    if pos is None: continue
    d = math.hypot(pos[0]-xp[0], pos[1]-xp[1])
    if d > 35: continue
    lane = rn.get_lane(v.lane_id); road = rn.get_road(lane.road_id)
    rl = rn.get_road_length(road)
    rec = {"id": v.id, "type": v.type, "dist_to_box_m": round(d,2),
           "world": [round(pos[0],2), round(pos[1],2)],
           "heading_deg": round(math.degrees(hd),1),
           "lane": v.lane_id, "lane_t": round(v.position,5),
           "speed_mps": round(e._vehicle_speed_mps(v),4),
           "stall_s": round(v.stall_time,1),
           "following_f": e._last_following_factors.get(v.id),
           "pedestrian_f": e._last_pedestrian_factors.get(v.id),
           "blockers": {k: round(g,3) for k,g in (e._blocking_sources.get(v.id) or {}).items()},
           "deadlock_grants": v.deadlock_grants,
           "awaiting_uturn": v.awaiting_uturn,
           "in_turn_arc": v.turn_arc is not None}
    up = rn.get_upcoming_stop(v.lane_id, v.position)
    rec["upcoming_stop"] = None if up is None else {"intersection": up[0], "stop_t": round(up[1],5),
                                                   "reached": v.position >= up[1],
                                                   "dist_m": round((up[1]-v.position)*rl,2)}
    sig = e._get_upcoming_signal(v)
    if sig is not None:
        rec["signal"] = {"intersection": sig[0], "dist_m": round(sig[2],1),
                         "state": e.intersection_manager.get_signal_state(sig[0], rn.get_lane_group(v.lane_id))}
    if up is not None and up[0] == XID:
        oid = e._select_outgoing_lane(X, v.lane_id, v.id)
        rec["outgoing_lane"] = oid
        if oid and oid != v.lane_id:
            nl = rn.get_lane(oid); nr = rn.get_road(nl.road_id); nlen = rn.get_road_length(nr)
            nbt = rn.lane_frame_t(nl, nr, xp)
            over = max(SE.MIN_POST_TURN_ADVANCE_M, (v.position-up[1])*rl)
            npos = nbt + over/nlen
            rec["landing"] = {"lane": oid, "base_t": round(nbt,5), "land_t": round(npos,5)}
            frac_block = [o.id for o in e.vehicles
                          if o is not v and o.lane_id == oid
                          and abs(o.position-npos) < SE.MIN_TURN_LANDING_GAP_M/nlen]
            rec["landing"]["fraction_blocked_by"] = frac_block
            pl, pp_ = v.lane_id, v.position; pa = v.turn_arc
            v.lane_id, v.position, v.turn_arc = oid, min(max(npos,0.0),0.999), None
            lp, lh = e._resolve_vehicle_pose(v)
            v.lane_id, v.position, v.turn_arc = pl, pp_, pa
            L, W = e._vehicle_dimensions(v)
            fp = []
            if lp is not None:
                for o in e.vehicles:
                    if o is v: continue
                    op, oh = e._resolve_vehicle_pose(o)
                    if op is None: continue
                    g = e._rect_rect_gap(lp, lh, L, W, op, oh, *e._vehicle_dimensions(o))
                    if g < SE.MIN_TURN_LANDING_FOOTPRINT_GAP_M:
                        fp.append([o.id, round(g,3), round(o.speed*rn.get_road_length(rn.get_road(rn.get_lane(o.lane_id).road_id)),3)])
            rec["landing"]["footprint_blocked_by"] = fp
            rec["landing"]["min_gap_required_m"] = SE.MIN_TURN_LANDING_FOOTPRINT_GAP_M
    out["vehicles"].append(rec)

out["vehicles"].sort(key=lambda r: r["dist_to_box_m"])
out["deadlock_groups"] = e._deadlock_groups
out["deadlocks_resolved_total"] = e._deadlocks_resolved
print(json.dumps(out, indent=1, default=str))
