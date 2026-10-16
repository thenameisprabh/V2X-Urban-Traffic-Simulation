"""
Deterministic emergency-exit scenario on the real Keskustori network.

One ambulance, one signalised junction (intersection_north), an exit lane
that is GENUINELY occupied, a car that stops beside (not in) the exit lane,
and a pedestrian conflict on the emergency route after the junction:

  ambulance   northbound on lane_main_ns_1, 150 m before intersection_north,
              turning right onto lane_aleks_1 (its _select_outgoing_lane
              movement), dispatched to intersection_north.
  exit queue  eight cars standing on lane_aleks_1 between the junction and
              the mid-block zebra crosswalk_midblock_06 (65 m downstream),
              held by pedestrian A who is walking across that zebra. The
              last car stands in the ambulance's landing zone: a real exit
              blocker. When A reaches the far kerb the queue departs by the
              ordinary following rules and the exit corridor empties.
  beside      a car on lane_aleks_2 (the opposing lane of the exit road)
              approaching intersection_north; under preemption its approach
              is RED, so it stops at its own stop line -- 5 m to the side of
              the ambulance's landing zone, in its own lane.
  pedestrian  pedestrian B walking to crosswalk_north_ew, the signalised
              crossing on the exit arm 10 m past the junction, having
              decided to cross there (the engine's own approach state). It
              may start only while the exit road's signal group is RED --
              i.e. under the ambulance's own preemption -- so B walks
              straight across the ambulance's right turn, as a pedestrian
              with a WALK signal does.

plus background traffic and pedestrians. Nothing is scripted after build():
every agent runs on the ordinary engine rules, so the same build can be run
against any engine version and compared tick for tick.
"""

import random

DEFAULT_SEED = 2026
BACKGROUND_VEHICLES = 25
BACKGROUND_PEDESTRIANS = 12

JUNCTION = "intersection_north"
AMBULANCE_LANE = "lane_main_ns_1"
AMBULANCE_BEFORE_STOP_M = 150.0
EXIT_LANE = "lane_aleks_1"
ZEBRA = "crosswalk_midblock_06"
# Queue car centres, metres past the junction centre along lane_aleks_1:
# a standing queue from the zebra's stop point back to the landing zone, at
# the ~0.5 m bumper gaps the engine itself packs a standing queue to. (A
# queue placed with wider gaps is compacted by deadlock-arbitration creep --
# a frozen pre-existing rule -- and while it creeps it is, correctly under
# the gate's stationary-only rule, not an exit blocker.) The last car
# (21.75 m) stands in the ambulance's landing zone.
QUEUE_CENTRES_M = (56.75, 51.75, 46.75, 41.75, 36.75, 31.75, 26.75, 21.75)
PED_A_PROGRESS = 0.0             # just stepped onto the 13 m zebra
BESIDE_LANE = "lane_aleks_2"
BESIDE_BEFORE_STOP_M = 45.0
PED_B_CROSSWALK = "crosswalk_north_ew"   # the exit arm's signalised crossing
PED_B_BEFORE_KERB_M = 18.0       # walking distance to that crossing's north kerb
CLEAR_RADIUS_M = 130.0           # background vehicles removed from subject lanes


def _lane_len(rn, lane_id):
    lane = rn.get_lane(lane_id)
    road = rn.get_road(lane.road_id) if lane else None
    return rn.get_road_length(road) if road else 0.0


def _ambulance_id(engine, junction):
    """First vehicle_9xxx id whose deterministic movement at `junction`
    from AMBULANCE_LANE is the right turn onto EXIT_LANE."""
    used = {v.id for v in engine.vehicles}
    for k in range(9000, 9100):
        vid = f"vehicle_{k:04d}"
        if vid in used:
            continue
        if engine._select_outgoing_lane(junction, AMBULANCE_LANE, vid) == EXIT_LANE:
            return vid
    raise RuntimeError("no ambulance id maps to the exit lane")


def build(engine, seed=DEFAULT_SEED):
    """Reset `engine` to the scenario; return the named subjects."""
    from ..intersection_manager import IntersectionManager
    from ..simulation_engine import (EMERGENCY_KIND_LABELS, EmergencyMission,
                                     Pedestrian, Vehicle)

    random.seed(seed)
    engine.clear()
    engine.intersection_manager = IntersectionManager(engine.road_network.intersections)
    engine.signal_compliance.intersection_manager = engine.intersection_manager
    engine.spawn_agents({"vehicles": BACKGROUND_VEHICLES,
                         "pedestrians": BACKGROUND_PEDESTRIANS})
    rn = engine.road_network
    J = rn.get_intersection(JUNCTION)

    # Keep the subject lanes free of background traffic near the junction
    # so every subject meets exactly what it is placed to meet.
    subject_lanes = {AMBULANCE_LANE, EXIT_LANE, BESIDE_LANE}
    keep = []
    for v in engine.vehicles:
        if v.lane_id in subject_lanes:
            L = _lane_len(rn, v.lane_id)
            lane = rn.get_lane(v.lane_id)
            base = rn.lane_frame_t(lane, rn.get_road(lane.road_id), J.position)
            if abs(v.position - base) * L <= CLEAR_RADIUS_M + AMBULANCE_BEFORE_STOP_M:
                continue
        keep.append(v)
    engine.vehicles = keep
    # ... and pedestrians off the zebra, so A and B are the only users.
    engine.pedestrians = [p for p in engine.pedestrians if p.crosswalk_id != ZEBRA
                          and getattr(p, "approach_crosswalk", None) != ZEBRA]

    subjects = {"seed": seed, "junction": JUNCTION}

    # ambulance ------------------------------------------------------------
    L = _lane_len(rn, AMBULANCE_LANE)
    stop_t = next(t for i, t in rn.lane_stops[AMBULANCE_LANE] if i == JUNCTION)
    vid = _ambulance_id(engine, J)
    amb = Vehicle(vid, AMBULANCE_LANE,
                  position=stop_t - AMBULANCE_BEFORE_STOP_M / L,
                  speed=engine._spawn_speed_fraction(AMBULANCE_LANE, "emergency"),
                  vehicle_type="emergency")
    amb.smoothed_speed_mps = amb.speed * L
    engine.vehicles.append(amb)
    label = f"{EMERGENCY_KIND_LABELS['ambulance']} EV-{len(engine.emergency_missions) + 1:02d}"
    mission = EmergencyMission(vid, label, "ambulance", J.id, J.position, engine.time)
    engine.emergency_missions[vid] = mission
    engine._emergency_log.append(mission)
    subjects["emergency"] = {"vehicle_id": vid, "lane_id": AMBULANCE_LANE,
                             "exit_lane": EXIT_LANE, "target_id": J.id}

    # exit queue -------------------------------------------------------------
    Lx = _lane_len(rn, EXIT_LANE)
    lane_x = rn.get_lane(EXIT_LANE)
    base_x = rn.lane_frame_t(lane_x, rn.get_road(lane_x.road_id), J.position)
    queue = []
    for k, d in enumerate(QUEUE_CENTRES_M):
        v = Vehicle(f"exitq_{k}", EXIT_LANE, position=base_x + d / Lx,
                    speed=engine._spawn_speed_fraction(EXIT_LANE, "car"),
                    vehicle_type="car")
        v.speed = 0.0            # standing; base_speed keeps its free-flow value
        v.smoothed_speed_mps = 0.0
        engine.vehicles.append(v)
        queue.append(v.id)
    subjects["exit_queue"] = {"vehicle_ids": queue, "lane_id": EXIT_LANE,
                              "centres_m": list(QUEUE_CENTRES_M),
                              "landing_zone_vehicle": queue[-1]}

    # pedestrian A on the zebra, holding the queue --------------------------
    geom = rn.crosswalk_geometry[ZEBRA]
    ped_a = Pedestrian("ped_exit_hold", sidewalk_id=geom["sidewalk_a"], position=geom["t_a"])
    ped_a.state = "CROSSING"
    ped_a.crosswalk_id = ZEBRA
    ped_a.cross_from = list(geom["a"])
    ped_a.cross_to = list(geom["b"])
    ped_a.cross_progress = PED_A_PROGRESS
    ped_a.lifetime = 1e9
    engine.pedestrians.append(ped_a)

    # pedestrian B walking to the exit arm's crossing -------------------------
    # crosswalk_north_ew crosses aleksanterinkatu (the exit road) at x = 210,
    # 10 m past the junction: straight across the ambulance's right turn.
    # It is signalised with the EW group, so B may step off the kerb only
    # while EW is RED -- which is exactly what preemption for the ambulance's
    # NS approach produces. B walks west along the north footway from east
    # of the crossing (never across the NS road) and has already decided to
    # cross here (the engine's own approach state).
    g_b = rn.crosswalk_geometry[PED_B_CROSSWALK]
    sw = rn.get_sidewalk(g_b["sidewalk_a"])
    from ..road_network import polyline_length
    sw_len = polyline_length(sw["geometry"])
    kerb_t = g_b["t_a"]
    ped_b = Pedestrian("ped_route_conflict", sidewalk_id=g_b["sidewalk_a"],
                       position=kerb_t + PED_B_BEFORE_KERB_M / sw_len, walk_dir=-1)
    ped_b.approach_crosswalk = PED_B_CROSSWALK
    ped_b.approach_kerb_t = kerb_t
    ped_b._last_checked_crosswalk = PED_B_CROSSWALK
    ped_b.lifetime = 1e9
    engine.pedestrians = [p for p in engine.pedestrians
                          if p.crosswalk_id != PED_B_CROSSWALK
                          and getattr(p, "approach_crosswalk", None) != PED_B_CROSSWALK]
    engine.pedestrians.append(ped_b)
    subjects["pedestrians"] = {"hold": ped_a.id, "route_conflict": ped_b.id,
                               "hold_crosswalk_id": ZEBRA,
                               "route_crosswalk_id": PED_B_CROSSWALK}

    # the car that will stop BESIDE the exit lane ----------------------------
    Lb = _lane_len(rn, BESIDE_LANE)
    stop_b = next(t for i, t in rn.lane_stops[BESIDE_LANE] if i == JUNCTION)
    beside = Vehicle("beside_0", BESIDE_LANE, position=stop_b - BESIDE_BEFORE_STOP_M / Lb,
                     speed=engine._spawn_speed_fraction(BESIDE_LANE, "car"),
                     vehicle_type="car")
    beside.smoothed_speed_mps = beside.speed * Lb
    engine.vehicles.append(beside)
    subjects["beside"] = {"vehicle_id": beside.id, "lane_id": BESIDE_LANE}
    return subjects
