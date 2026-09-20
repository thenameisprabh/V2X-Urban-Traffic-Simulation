"""
Section 2 -- exit-blocking verification at intersection_mid_n, the junction
where road_puistokatu and road_satamakatu BEGIN (junction_t == 1.0 for the
inbound lanes, so the OLD own-lane-continued check was structurally inert).

Proves, against the real engine:
  1. _intersection_exit_blocked routes through _select_outgoing_lane.
  2. With the selected outgoing lane jammed by STATIONARY traffic, the
     approaching vehicle is refused entry.
  3. With that same lane clear, it is permitted.
  4. With the far side jammed but the queue still ROLLING, it is permitted
     (a moving queue vacates itself).
  5. A vehicle ALREADY INSIDE the box is never held by this gate.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.road_network import RoadNetwork
from src.simulation_engine import (SimulationEngine, Vehicle,
                                   INTERSECTION_ZONE_RADIUS_M,
                                   INTERSECTION_EXIT_CLEARANCE_M)

MAP = str(ROOT / "data" / "maps" / "keskustori.json")
DT = 1.0 / 60.0


def engine():
    rn = RoadNetwork()
    rn.load_from_json(MAP)
    return SimulationEngine(rn)


def inter(e, iid):
    ints = e.road_network.intersections
    ints = list(ints.values()) if isinstance(ints, dict) else ints
    return next(i for i in ints if i.id == iid)


def place(e, vid, lane_id, t, speed_mps=0.0):
    lane = e.road_network.get_lane(lane_id)
    road = e.road_network.get_road(lane.road_id)
    L = e.road_network.get_road_length(road)
    v = Vehicle(id=vid, lane_id=lane_id, position=t, speed=speed_mps / L)
    e.vehicles.append(v)
    return v


def report(title, incoming_lane, iid, jam, jam_speed):
    e = engine()
    I = inter(e, iid)
    rn = e.road_network
    lane = rn.get_lane(incoming_lane)
    road = rn.get_road(lane.road_id)
    L = rn.get_road_length(road)
    stop = rn.get_upcoming_stop(incoming_lane, 0.0)
    stop_t = stop[1]
    # subject: 6 m before its real stop line, rolling at 5 m/s
    subj = place(e, 1, incoming_lane, stop_t - 6.0 / L, 5.0)

    out_id = e._select_outgoing_lane(I, incoming_lane, subj.id)
    out_lane = rn.get_lane(out_id) if out_id else None
    out_road = rn.get_road(out_lane.road_id) if out_lane else None
    outL = rn.get_road_length(out_road) if out_road else 0.0
    base_t = rn.lane_frame_t(out_lane, out_road, I.position) if out_lane else None

    downstream = []
    if jam and out_lane is not None:
        # park cars from just past the box outward, in the outgoing lane's
        # own travel frame, so the landing zone is genuinely occupied
        for k in range(4):
            d = INTERSECTION_ZONE_RADIUS_M + 2.0 + k * 6.0
            t = base_t + d / outL
            if t >= 1.0:
                break
            downstream.append(place(e, 100 + k, out_id, t, jam_speed))

    blocked = e._intersection_exit_blocked(subj, I)

    # And the real gate: run one tick, see whether the subject is held.
    before = e._vehicle_speed_mps(subj)
    e.update(DT)
    after = e._vehicle_speed_mps(subj)

    print(f"--- {title} ---")
    print(f"  intersection        : {iid} at {I.position}")
    print(f"  incoming lane       : {incoming_lane} (road {lane.road_id}, len {L:.1f} m)")
    print(f"  stop line t         : {stop_t:.4f}   subject placed t={subj.position:.4f}")
    print(f"  _select_outgoing_lane -> {out_id}"
          + (f" (road {out_lane.road_id}, len {outL:.1f} m, junction at t={base_t:.4f})"
             if out_lane else ""))
    print(f"  downstream occupancy: {len(downstream)} vehicle(s) parked past the box, "
          f"speed {jam_speed} m/s")
    print(f"  _intersection_exit_blocked -> {blocked}")
    print(f"  subject speed  before tick {before:.2f} m/s  -> after {after:.2f} m/s")
    print(f"  ENTRY PERMITTED     : {blocked is None}")
    print()
    return blocked, after


print("=" * 74)
print("intersection_mid_n : road_puistokatu / road_satamakatu / "
      "road_aleksanterinkatu")
print("=" * 74)
e0 = engine()
I0 = inter(e0, "intersection_mid_n")
print(f"incoming_lanes: {list(I0.incoming_lanes)}")
print(f"outgoing_lanes: {list(I0.outgoing_lanes)}")
print()

for lane_id in ("lane_satama_2", "lane_puisto_2"):
    report(f"{lane_id}: far side CLEAR", lane_id, "intersection_mid_n", False, 0.0)
    b_jam, _ = report(f"{lane_id}: far side JAMMED, stationary", lane_id,
                      "intersection_mid_n", True, 0.0)
    b_roll, _ = report(f"{lane_id}: far side occupied but ROLLING (4 m/s)", lane_id,
                       "intersection_mid_n", True, 4.0)
    print(f"  >>> {lane_id}: stationary-jam blocks = {b_jam is not None}, "
          f"rolling-queue blocks = {b_roll is not None}")
    print()

print("=" * 74)
print("Vehicle ALREADY INSIDE the box must not be held by the exit gate")
print("=" * 74)
e = engine()
I = inter(e, "intersection_mid_n")
rn = e.road_network
lane = rn.get_lane("lane_satama_2")
road = rn.get_road(lane.road_id)
L = rn.get_road_length(road)
jt = rn.lane_frame_t(lane, road, I.position)
inside = place(e, 1, "lane_satama_2", jt - 2.0 / L, 4.0)   # 2 m from centre => inside r=10
out_id = e._select_outgoing_lane(I, "lane_satama_2", inside.id)
out_lane, out_road = rn.get_lane(out_id), rn.get_road(rn.get_lane(out_id).road_id)
outL = rn.get_road_length(out_road)
base_t = rn.lane_frame_t(out_lane, out_road, I.position)
for k in range(4):
    d = INTERSECTION_ZONE_RADIUS_M + 2.0 + k * 6.0
    t = base_t + d / outL
    if t < 1.0:
        place(e, 100 + k, out_id, t, 0.0)
import math
dist = math.hypot(*(a - b for a, b in zip(e._get_vehicle_world_pos(inside), I.position)))
print(f"  subject at {dist:.2f} m from junction centre "
      f"(zone radius {INTERSECTION_ZONE_RADIUS_M} m) -> inside = {dist <= INTERSECTION_ZONE_RADIUS_M}")
print(f"  far side jammed with stationary traffic on {out_id}")
held = e._gate_holds.get(inside.id, 0.0)
e.update(DT)
print(f"  gate hold accumulated for subject after one tick: "
      f"{e._gate_holds.get(inside.id, 0.0):.4f} s (was {held:.4f})")
print(f"  speed after tick: {e._vehicle_speed_mps(inside):.2f} m/s")
print(f"  NOT HELD BY ENTRY GATE: {e._gate_holds.get(inside.id, 0.0) == 0.0}")
