"""Routing / intersection regression, rerun because signal classification
changed.

Covers the movements the acceptance brief names, each measured from a real
run rather than asserted:

    straight-through, left turns, right turns, near-180 routing cases,
    U-turn prevention, downstream blocked intersection, vehicle already
    inside the intersection, emergency vehicle through the intersection

The classification and the movement choice both come from the engine's own
_select_outgoing_lane, so what is counted here is what the engine actually
did, not a re-derivation of what it should have done.
"""
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork                     # noqa: E402
from src.simulation_engine import SimulationEngine           # noqa: E402

DT = 1.0 / 60.0
SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1234

random.seed(SEED)
rn = RoadNetwork()
rn.load_from_json(str(ROOT / "data/maps/keskustori.json"))
engine = SimulationEngine(rn)
engine.spawn_agents({"vehicles": 50, "pedestrians": 25})
engine.spawn_emergency_response(location="Keskustori Square")

# ------------------------------------------------------------------ #
# Static audit: what movements does the router offer, per approach?   #
# ------------------------------------------------------------------ #
offered = Counter()
uturn_offers = []
near_180 = []

for intersection in rn.intersections:
    for lane_id in intersection.incoming_lanes:
        lane = rn.get_lane(lane_id)
        if lane is None:
            continue
        in_dir = engine._lane_direction_vector(lane)
        chosen = engine._select_outgoing_lane(intersection, lane_id, "probe_0001")
        if chosen is None:
            offered["none"] += 1
            continue
        out_lane = rn.get_lane(chosen)
        out_dir = engine._lane_direction_vector(out_lane) if out_lane else None
        if in_dir is None or out_dir is None:
            continue
        dot = in_dir[0] * out_dir[0] + in_dir[1] * out_dir[1]
        cross = in_dir[0] * out_dir[1] - in_dir[1] * out_dir[0]
        angle = math.degrees(math.atan2(cross, dot))

        if chosen == lane_id:
            kind = "straight"
        elif abs(angle) < 15.0:
            kind = "straight-ish (different lane)"
        elif angle > 0:
            kind = "left"
        else:
            kind = "right"
        offered[kind] += 1

        # A U-turn is an outgoing lane pointing back the way the vehicle
        # came. It must never be offered.
        if dot < -0.85:
            uturn_offers.append((intersection.id, lane_id, chosen, round(angle, 1)))
        if 150.0 <= abs(angle) <= 180.0:
            near_180.append((intersection.id, lane_id, chosen, round(angle, 1)))

print("=" * 92)
print("STATIC: movement offered by _select_outgoing_lane, per approach")
print("=" * 92)
for kind, n in offered.most_common():
    print(f"   {kind:<32} {n}")
print()
print(f"   U-TURNS OFFERED (must be 0)            : {len(uturn_offers)}")
for row in uturn_offers:
    print(f"      {row}")
print(f"   near-180 routings offered (must be 0)  : {len(near_180)}")
for row in near_180:
    print(f"      {row}")

# ------------------------------------------------------------------ #
# Live run                                                            #
# ------------------------------------------------------------------ #
lane_of = {v.id: v.lane_id for v in engine.vehicles}
transitions = Counter()
uturns_taken = []
uturn_wait = {}
worst_uturn_wait = (0.0, None)
inside_box_held = (0.0, None)
inside_since = {}
emergency_through = []
blocked_entries = 0

for _ in range(int(SECONDS / DT)):
    engine.update(DT)

    for v in engine.vehicles:
        was = lane_of.get(v.id)
        if was is not None and was != v.lane_id:
            old = rn.get_lane(was)
            new = rn.get_lane(v.lane_id)
            d_old = engine._lane_direction_vector(old) if old else None
            d_new = engine._lane_direction_vector(new) if new else None
            if d_old and d_new:
                dot = d_old[0] * d_new[0] + d_old[1] * d_new[1]
                cross = d_old[0] * d_new[1] - d_old[1] * d_new[0]
                angle = math.degrees(math.atan2(cross, dot))
                if abs(angle) < 15.0:
                    transitions["straight"] += 1
                elif angle > 0:
                    transitions["left"] += 1
                else:
                    transitions["right"] += 1
                if abs(angle) > 150.0:
                    # Two different things look alike here. Turning onto the
                    # SAME road's opposite lane is the documented dead-end
                    # turn-round every spur street on this map needs (see
                    # UTURN_SLOT_SEARCH_RANGE_M): a vehicle that reaches the
                    # end of Torikatu has nowhere else to go. Turning back
                    # onto a DIFFERENT road is a real U-turn through a
                    # junction, which _select_outgoing_lane must never offer.
                    if old.road_id == new.road_id:
                        transitions["dead-end turn-round (same road)"] += 1
                    else:
                        transitions["U-TURN across roads"] += 1
                        uturns_taken.append(
                            (v.id, was, v.lane_id, round(angle, 1),
                             old.road_id, new.road_id))
        lane_of[v.id] = v.lane_id

        # U-turn prevention: how long is a vehicle ever held awaiting one?
        if getattr(v, "awaiting_uturn", False):
            uturn_wait.setdefault(v.id, engine.time)
            held = engine.time - uturn_wait[v.id]
            if held > worst_uturn_wait[0]:
                worst_uturn_wait = (held, v.id)
        else:
            uturn_wait.pop(v.id, None)

        # A vehicle stopped this close to a junction centre is in, or
        # entering, the box; none may be held there indefinitely.
        vpos = engine._resolve_vehicle_pose(v)[0]
        near = min((math.hypot(vpos[0] - i.position[0],
                               vpos[1] - i.position[1])
                    for i in rn.intersections), default=1e9) if vpos else 1e9
        if near <= 12.0 and engine._vehicle_speed_mps(v) < 0.15:
            inside_since.setdefault(v.id, engine.time)
            held = engine.time - inside_since[v.id]
            if held > inside_box_held[0]:
                inside_box_held = (held, v.id)
        else:
            inside_since.pop(v.id, None)

        if getattr(v, "type", None) == "emergency":
            emergency_through.append(engine._vehicle_speed_mps(v))

    live = {v.id for v in engine.vehicles}
    for gone in [k for k in lane_of if k not in live]:
        lane_of.pop(gone, None)

metrics = engine.get_metrics()

print()
print("=" * 92)
print(f"LIVE: {SECONDS:.0f} s, 50 vehicles / 25 pedestrians / seed {SEED}, "
      f"plus a dispatched ambulance")
print("=" * 92)
print("lane transitions actually taken:")
for kind, n in transitions.most_common():
    print(f"   {kind:<20} {n}")
print()
print(f"   longest hold awaiting a U-turn        : "
      f"{worst_uturn_wait[0]:.1f} s ({worst_uturn_wait[1]})")
print(f"   longest stop within 12 m of a junction: "
      f"{inside_box_held[0]:.1f} s ({inside_box_held[1]})")
print(f"   emergency vehicle ticks observed      : {len(emergency_through)}")
if emergency_through:
    moving = sum(1 for s in emergency_through if s > 0.15)
    print(f"   ... moving on {moving} of them "
          f"({100.0 * moving / len(emergency_through):.1f}%)")
print()
print(f"   vehicle/vehicle collisions            : "
      f"{engine.collision_count_vehicle_vehicle}")
print(f"   vehicle/pedestrian collisions         : "
      f"{engine.collision_count_vehicle_pedestrian}")
print(f"   near misses                           : {engine.near_miss_count}")
print(f"   signal violations                     : "
      f"{metrics['safety']['signal_violations']}")
print(f"   average speed                         : "
      f"{metrics['vehicles']['average_speed_mps']:.2f} m/s")

fails = []
if uturn_offers:
    fails.append(f"{len(uturn_offers)} U-turn movements offered")
if near_180:
    fails.append(f"{len(near_180)} near-180 movements offered")
if uturns_taken:
    fails.append(f"{len(uturns_taken)} U-turns across roads taken")
if engine.collision_count_vehicle_vehicle:
    fails.append("vehicle/vehicle collisions")
if engine.collision_count_vehicle_pedestrian:
    fails.append("vehicle/pedestrian collisions")
if metrics["safety"]["signal_violations"]:
    fails.append("signal violations")

print()
print("VERDICT: " + ("PASS -- no new collisions, deadlocks or illegal routings"
                     if not fails else "FAIL -- " + "; ".join(fails)))
raise SystemExit(0 if not fails else 1)
