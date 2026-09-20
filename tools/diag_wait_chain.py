"""
Follow the wait-for chain out of a stalled vehicle.

    python tools/diag_wait_chain.py <vehicles> <peds> <seed> <vehicle_id> <at_time_s>

Prints, for the vehicle and every vehicle it is transitively waiting on, the
factors actually applied this tick and why arbitration did or did not treat
the group as a deadlock -- so a genuine cycle can be told apart from a queue
behind something that is legitimately waiting.
"""
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import (
    DEADLOCK_STALL_TRIGGER_S, DEADLOCK_CREEP_FACTOR, SimulationEngine,
)

V, P, SEED = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
TARGET = sys.argv[4]
AT_T = float(sys.argv[5])
DT = 1 / 60

random.seed(SEED)
rn = RoadNetwork()
rn.load_from_json(str(ROOT / "data/maps/keskustori.json"))
e = SimulationEngine(rn)
e.spawn_agents({"vehicles": V, "pedestrians": P})

for _ in range(int((AT_T + 1) / DT)):
    e.update(DT)
    if e.time < AT_T:
        continue

    by_id = {v.id: v for v in e.vehicles}

    def describe(vid, depth):
        v = by_id.get(vid)
        if v is None:
            return {"id": vid, "note": "no longer in the simulation"}
        pos, hd = e._resolve_vehicle_pose(v)
        upcoming = e._get_upcoming_signal(v)
        sig = None
        if upcoming is not None:
            group = rn.get_lane_group(v.lane_id)
            sig = {"intersection": upcoming[0], "dist_m": round(upcoming[2], 1),
                   "state": e.intersection_manager.get_signal_state(upcoming[0], group)}
        return {
            "depth": depth, "id": vid, "type": v.type,
            "world": [round(pos[0], 2), round(pos[1], 2)],
            "heading_deg": round(math.degrees(hd), 1),
            "lane": v.lane_id, "lane_t": round(v.position, 5),
            "speed_mps": round(e._vehicle_speed_mps(v), 4),
            "stall_time_s": round(v.stall_time, 1),
            "deadlock_stall_trigger_s": DEADLOCK_STALL_TRIGGER_S,
            "counts_as_stalled": v.stall_time >= DEADLOCK_STALL_TRIGGER_S,
            "following_factor": e._last_following_factors.get(vid),
            "pedestrian_factor": e._last_pedestrian_factors.get(vid),
            "signal": sig,
            "gate_hold_s": e._gate_holds.get(vid),
            "crossing_gate_hold_s": e._crossing_gate_holds.get(vid),
            "creep_claim": None if not v.creep_claim else {
                "blockers": sorted(v.creep_claim["blockers"]),
                "age_s": round(v.creep_claim["age"], 2)},
            "deadlock_grants": v.deadlock_grants,
            "blocking_sources": {k: round(g, 3) for k, g in
                                 (e._blocking_sources.get(vid) or {}).items()},
        }

    chain, seen, frontier = [], set(), [(TARGET, 0)]
    while frontier:
        vid, depth = frontier.pop(0)
        if vid in seen or depth > 6:
            continue
        seen.add(vid)
        info = describe(vid, depth)
        chain.append(info)
        for b in (info.get("blocking_sources") or {}):
            frontier.append((b, depth + 1))

    cycle = [c["id"] for c in chain
             if TARGET in (c.get("blocking_sources") or {}) and c["id"] != TARGET]

    print(json.dumps({
        "t": round(e.time, 2),
        "target": TARGET,
        "wait_for_chain": chain,
        "blocks_the_target_back (cycle)": cycle,
        "deadlock_groups_this_tick": e._deadlock_groups,
        "deadlocks_resolved_total": e._deadlocks_resolved,
        "creep_factor": DEADLOCK_CREEP_FACTOR,
    }, indent=1))
    break
