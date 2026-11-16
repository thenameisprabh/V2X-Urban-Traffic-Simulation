"""
Deterministic driving-realism demonstration scenes (2026-10-16 pass) for the
live server and the browser acceptance tool (tools/browser_corridor.py).

  queue       RED for EW at intersection_main: 8 cars queued at the
              lane_main_ew_1 stop line, an ambulance approaching from 197 m
              behind, oncoming traffic driving out of the junction towards
              it, cross traffic on the green NS approach.
  moving      Six cars moving at 8 m/s on lane_main_ew_1 with an ambulance
              closing from behind (they pull aside on the move).
  turn_left   One car approaching intersection_main on the green NS
  turn_right  approach that will turn left / right there.
  zebra       A car stopped at the kerb just beyond crosswalk_midblock_01 on
              lane_main_ew_2, an ambulance coming up behind it (the seed-2024
              interlock): it is held short of the zebra, shifts into its
              corridor while stopped, then crosses and passes the car.

Same geometry as tests/test_driving_realism.py and tools/realism_metrics.py,
so what the browser shows is what those measure. The signal controller is
rebuilt fresh so every load starts from the same phase (NS green, EW red),
as src/experiments/realism.py does.
"""
EW = "lane_main_ew_1"
NS = "lane_main_ns_1"
JUNCTION = "intersection_main"
SCENES = ("queue", "moving", "turn_left", "turn_right", "zebra")
ZEBRA_LANE = "lane_main_ew_2"
ZEBRA_CW = "crosswalk_midblock_01"


def _lane_len(rn, lane_id):
    lane = rn.get_lane(lane_id)
    return rn.get_road_length(rn.get_road(lane.road_id))


def _place(engine, Vehicle, vid, lane_id, pos_m, mps, vtype="car", free_mps=None):
    rn = engine.road_network
    L = _lane_len(rn, lane_id)
    v = Vehicle(id=vid, lane_id=lane_id, position=pos_m / L, speed=mps / L, vehicle_type=vtype)
    lane = rn.get_lane(lane_id)
    limit = (lane.speed_limit or 40) / 3.6
    v.base_speed = (free_mps if free_mps is not None else (mps if mps > 0 else limit)) / L
    if vtype == "emergency" and free_mps is None:
        v.base_speed = limit * 1.15 / L
    v.smoothed_speed_mps = mps
    engine.vehicles.append(v)
    return v


def _turning_id(engine, lane_id, ix_id, want):
    ix = engine.road_network.get_intersection(ix_id)
    in_dir = engine._lane_direction_vector(engine.road_network.get_lane(lane_id))
    for k in range(400):
        vid = f"turn_{want.lower()}_{k}"
        out = engine._select_outgoing_lane(ix, lane_id, vid)
        if out is None or out == lane_id:
            continue
        d = engine._turn_direction(in_dir, engine._lane_direction_vector(
            engine.road_network.get_lane(out)))
        if d == want:
            return vid
    return None


def build(engine, scene="queue"):
    """Reset `engine` to one of SCENES. Returns the subjects for tracing."""
    from ..intersection_manager import IntersectionManager
    from ..simulation_engine import Vehicle

    if scene not in SCENES:
        raise ValueError(f"unknown scene {scene!r}; one of {SCENES}")
    engine.clear()
    engine.intersection_manager = IntersectionManager(engine.road_network.intersections)
    engine.signal_compliance.intersection_manager = engine.intersection_manager
    rn = engine.road_network
    subjects: dict[str, Any] = {"scene": scene}
    if scene in ("queue", "moving"):
        L = _lane_len(rn, EW)
        stop_m = dict(rn.lane_stops[EW])[JUNCTION] * L
        if scene == "queue":
            ids = [_place(engine, Vehicle, f"queue_{i}", EW, stop_m - 4.85 - i * 9.6, 0.0).id
                   for i in range(8)]
            amb = _place(engine, Vehicle, "ambulance_demo", EW, 150.0, 13.9, "emergency")
        else:
            ids = [_place(engine, Vehicle, f"moving_{i}", EW, 150.0 + i * 22.0, 8.0,
                          free_mps=8.0).id for i in range(6)]
            amb = _place(engine, Vehicle, "ambulance_demo", EW, 90.0, 13.9, "emergency")
        for i, m in enumerate((640.0, 700.0, 770.0)):
            _place(engine, Vehicle, f"oncoming_{i}", "lane_main_ew_2", m, 11.0)
        for i, m in enumerate((250.0, 300.0)):
            _place(engine, Vehicle, f"cross_{i}", NS, m, 11.0)
        subjects.update({"vehicles": ids, "emergency": amb.id, "lane_id": EW,
                         "stop_m": stop_m, "intersection_id": JUNCTION})
    elif scene == "zebra":
        L = _lane_len(rn, ZEBRA_LANE)
        cw_m = dict(rn.lane_crosswalks[ZEBRA_LANE])[ZEBRA_CW] * L
        parked = _place(engine, Vehicle, "parked_beyond_zebra", ZEBRA_LANE, cw_m + 6.3, 0.0,
                        free_mps=0.0)
        parked.lateral_offset = engine._kerb_pull_offset(parked, rn.get_lane(ZEBRA_LANE))
        amb = _place(engine, Vehicle, "ambulance_demo", ZEBRA_LANE, cw_m - 80.0, 13.9, "emergency")
        lane, road = rn.get_lane(ZEBRA_LANE), rn.get_road(rn.get_lane(ZEBRA_LANE).road_id)
        cw_pos = engine._lane_world_pos(lane, road, cw_m / L)
        ahead = engine._lane_world_pos(lane, road, (cw_m + 1.0) / L)
        norm = max(1e-9, ((ahead[0] - cw_pos[0]) ** 2 + (ahead[1] - cw_pos[1]) ** 2) ** 0.5)
        subjects.update({"vehicles": [parked.id], "emergency": amb.id, "lane_id": ZEBRA_LANE,
                         "crosswalk_id": ZEBRA_CW, "crosswalk_m": cw_m,
                         "crosswalk_pos": [cw_pos[0], cw_pos[1]],
                         "lane_dir": [(ahead[0] - cw_pos[0]) / norm, (ahead[1] - cw_pos[1]) / norm]})
    else:
        want = "LEFT" if scene == "turn_left" else "RIGHT"
        L = _lane_len(rn, NS)
        stop_m = dict(rn.lane_stops[NS])[JUNCTION] * L
        vid = _turning_id(engine, NS, JUNCTION, want)
        if vid is None:
            raise ValueError(f"no {want} movement from {NS} at {JUNCTION}")
        v = _place(engine, Vehicle, vid, NS, stop_m - 90.0, 12.0, free_mps=12.0)
        subjects.update({"vehicle": v.id, "turn": want, "lane_id": NS,
                         "stop_m": stop_m, "intersection_id": JUNCTION})
    return subjects
from typing import Any
