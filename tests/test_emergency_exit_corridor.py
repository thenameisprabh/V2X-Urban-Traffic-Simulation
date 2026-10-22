"""
2026-09-26 pass: emergency exit corridor, EVA exit-lane exemption, K1
predicted-turn projection, the observer's exit constraint, and the
per-tick pedestrian cache.

Each test builds the exact geometry measured in the audit
(tools/ev_exit_block_trace.py, tools/k1_residual_audit.py) on the real
Keskustori map:

  exit corridor  ambulance on lane_main_ew_1 17.7 m before intersection_main,
                 turning right onto lane_main_ns_2; a car standing at its own
                 red stop line on lane_main_ns_1 (the opposing lane of the
                 exit road) sits 2.95 m from the landing pose, BESIDE it.
  K1 residual    vehicle_0011 on lane_hallitus_1 turning onto lane_torikatu_1
                 at intersection_mid_e with a pedestrian on
                 crosswalk_mid_e_ew (seed 1234, t = 534.05 s).
"""

import contextlib
import io
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.simulation_engine as se                               # noqa: E402
from src.road_network import RoadNetwork                          # noqa: E402
from src.safety.emergency_observer import EmergencyObserver       # noqa: E402
from src.simulation_engine import (INTERSECTION_GATE_MAX_HOLD_S,  # noqa: E402
                                   Pedestrian, SimulationEngine, Vehicle)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0
JUNCTION = "intersection_main"
AMB_LANE, EXIT_LANE, BESIDE_LANE = "lane_main_ew_1", "lane_main_ns_2", "lane_main_ns_1"


def make_engine():
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        engine = SimulationEngine(network)
    engine.vehicles = []
    engine.pedestrians = []
    return engine


def lane_len(engine, lane_id):
    rn = engine.road_network
    return rn.get_road_length(rn.get_road(rn.get_lane(lane_id).road_id))


def junction_t(engine, lane_id, junction=JUNCTION):
    rn = engine.road_network
    lane = rn.get_lane(lane_id)
    return rn.lane_frame_t(lane, rn.get_road(lane.road_id),
                           rn.get_intersection(junction).position)


def vehicle_id_for(engine, lane_id, target_lane, junction=JUNCTION, start=0):
    ix = engine.road_network.get_intersection(junction)
    for k in range(start, start + 400):
        vid = f"vehicle_{k:04d}"
        if engine._select_outgoing_lane(ix, lane_id, vid) == target_lane:
            return vid
    raise AssertionError("no id turns onto " + target_lane)


def place(engine, vid, lane_id, t, speed_mps, vtype="car"):
    L = lane_len(engine, lane_id)
    v = Vehicle(vid, lane_id, position=t, speed=speed_mps / L, vehicle_type=vtype)
    v.base_speed = max(v.speed, 10.0 / L)
    v.smoothed_speed_mps = speed_mps
    engine.vehicles.append(v)
    return v


def exit_scene(vtype="emergency", beside=True, in_corridor=False):
    e = make_engine()
    amb_id = vehicle_id_for(e, AMB_LANE, EXIT_LANE)
    amb = place(e, amb_id, AMB_LANE,
                junction_t(e, AMB_LANE) - 17.7 / lane_len(e, AMB_LANE), 0.0, vtype)
    if beside:
        # at its own stop line, where the audit found it (lane t 0.3229)
        place(e, "beside_car", BESIDE_LANE, 0.3229, 0.0)
    if in_corridor:
        place(e, "exit_car", EXIT_LANE,
              junction_t(e, EXIT_LANE) + 20.0 / lane_len(e, EXIT_LANE), 0.0)
    e._update_intersection_occupancy()
    return e, amb


# ── exit corridor ───────────────────────────────────────────────────────

def test_car_beside_the_exit_lane_no_longer_holds_the_ambulance():
    e, amb = exit_scene()
    ix = e.road_network.get_intersection(JUNCTION)
    # the frozen exit-room rule still names the car beside the landing pose
    blocked = e._intersection_exit_blocked(amb, ix)
    assert blocked is not None and blocked[0] == "beside_car"
    assert 2.9 < blocked[1] < 3.0
    # ... and the emergency corridor filter drops it
    assert e._intersection_entry_factor(amb, DT) == 1.0
    assert e.emergency_exit_beside_ignored == 1
    last = e.emergency_exit_beside_last
    assert last["ignored_blocker_id"] == "beside_car"
    assert last["ignored_blocker_lane"] == BESIDE_LANE
    assert last["exit_lane"] == EXIT_LANE


def test_a_vehicle_in_the_exit_lane_still_holds_the_ambulance_until_the_backstop():
    e, amb = exit_scene(beside=True, in_corridor=True)
    held = 0
    while e._intersection_entry_factor(amb, DT) == 0.0:
        held += 1
        assert held * DT <= INTERSECTION_GATE_MAX_HOLD_S + DT
    # held for the full unchanged backstop, by the real blocker
    assert abs(held * DT - INTERSECTION_GATE_MAX_HOLD_S) <= 2 * DT
    assert e._exit_block_holds[amb.id][2] == "exit_car"
    assert e.emergency_exit_beside_ignored == 0


def test_ordinary_wide_vehicle_is_unchanged():
    """The filter is emergency-only: a 2.4 m truck in the same place is
    still held by the car beside its landing pose (frozen rule)."""
    e, truck = exit_scene(vtype="truck")
    assert e._intersection_entry_factor(truck, DT) == 0.0
    assert e.emergency_exit_beside_ignored == 0


def test_filter_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(se, "EMERGENCY_EXIT_CORRIDOR_ONLY", False)
    e, amb = exit_scene()
    assert e._intersection_entry_factor(amb, DT) == 0.0


# ── EVA exit-lane exemption ────────────────────────────────────────────

def _eva_scene():
    e = make_engine()
    amb_id = vehicle_id_for(e, AMB_LANE, EXIT_LANE)
    place(e, amb_id, AMB_LANE,
          junction_t(e, AMB_LANE) - 40.0 / lane_len(e, AMB_LANE), 10.0, "emergency")
    Lx = lane_len(e, EXIT_LANE)
    place(e, "down_car", EXIT_LANE, junction_t(e, EXIT_LANE) + 35.0 / Lx, 5.0)
    place(e, "up_car", EXIT_LANE, junction_t(e, EXIT_LANE) - 60.0 / Lx, 5.0)
    return e, amb_id


def test_vehicles_downstream_on_the_exit_lane_are_not_slowed_by_eva():
    e, amb_id = _eva_scene()
    assert e._emergency_exit_lane_ahead(
        next(v for v in e.vehicles if v.id == amb_id))[0] == EXIT_LANE
    with contextlib.redirect_stdout(io.StringIO()):
        e.update(DT)
    assert e._yield_reasons.get("down_car") != "EVA"
    assert e._yield_reasons.get("up_car") == "EVA"


def test_eva_exit_exemption_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(se, "EVA_EXIT_CORRIDOR_EXEMPT", False)
    e, _ = _eva_scene()
    with contextlib.redirect_stdout(io.StringIO()):
        e.update(DT)
    assert e._yield_reasons.get("down_car") == "EVA"


# ── K1: predicted turn ─────────────────────────────────────────────────

K1_JUNCTION, K1_IN, K1_OUT = "intersection_mid_e", "lane_hallitus_1", "lane_torikatu_1"


def _k1_scene(crosswalk_id, before_stop_m=15.0, speed=9.37):
    e = make_engine()
    rn = e.road_network
    stop_t = next(t for i, t in rn.lane_stops[K1_IN] if i == K1_JUNCTION)
    vid = vehicle_id_for(e, K1_IN, K1_OUT, junction=K1_JUNCTION)
    v = place(e, vid, K1_IN, stop_t - before_stop_m / lane_len(e, K1_IN), speed)
    g = rn.crosswalk_geometry[crosswalk_id]
    # Walking north (towards lane_torikatu_1), mid-road, as ped_0140 was in
    # the audited case (479.86, 338.34).
    south, north = sorted((list(g["a"]), list(g["b"])), key=lambda pt: pt[1])
    side = g["sidewalk_a"] if list(g["a"]) == south else g["sidewalk_b"]
    p = Pedestrian("ped_k1", sidewalk_id=side,
                   position=g["t_a"] if side == g["sidewalk_a"] else g["t_b"])
    p.state, p.crosswalk_id = "CROSSING", crosswalk_id
    p.cross_from, p.cross_to, p.cross_progress = south, north, 0.5
    e.pedestrians.append(p)
    pos, h = e._resolve_vehicle_pose(v)
    return e, v, p, pos, h


def test_turning_vehicle_sees_a_pedestrian_on_the_crossing_it_turns_into():
    # 8 m before the stop line (was 15 m). Since 2026-10-16 a committed turn
    # arc is driven at the vehicle's own speed along its LENGTH; before, the
    # pose swept the corner at ~2.3x speed, so the predicted path reached
    # this crossing inside the 4 s horizon already 15 m out. Along the true
    # arc the projected conflict starts 10 m out (measured: factor 1.0 at 15
    # and 12 m, 0.968 at 10 m, 0.94 at 8 m). What this test guards is
    # unchanged: the TURN projection sees the pedestrian, the straight one
    # (next test) does not.
    e, v, p, pos, h = _k1_scene("crosswalk_mid_e_ew", before_stop_m=8.0)
    f = e._pedestrian_hazard_factor(v, pos, h)
    assert f < 1.0
    assert e._ped_hazards[v.id]["pedestrian_id"] == p.id


def test_without_the_turn_projection_it_is_the_audited_one_tick_lag(monkeypatch):
    e, v, p, pos, h = _k1_scene("crosswalk_mid_e_ew")
    monkeypatch.setattr(e, "_predicted_turn_path", lambda *a, **k: None)
    assert e._pedestrian_hazard_factor(v, pos, h) == 1.0


def test_predicted_arc_is_the_arc_the_transition_builds():
    e, v, p, pos, h = _k1_scene("crosswalk_mid_e_ew", before_stop_m=0.05, speed=9.37)
    e.pedestrians = []
    L = lane_len(e, K1_IN)
    turn = e._predicted_turn_path(v, L, 50.0)
    assert turn is not None
    v.position += 0.2 / L          # past the stop line
    assert e._try_intersection_transition(v, v.position - 0.2 / L)
    arc = v.turn_arc
    pts = [arc["s"], arc["c1"], arc["c2"], arc["e"]]
    for a, b in zip(pts, turn[1]["arc"]):
        assert abs(a[0] - b[0]) < 1e-9 and abs(a[1] - b[1]) < 1e-9
    assert abs(arc["end_t"] - turn[1]["end_frac"]) < 1e-12


# ── observer exit constraint ───────────────────────────────────────────

def test_observer_counts_an_occupied_exit_lane_but_not_a_car_beside_it():
    e, amb = exit_scene(beside=True, in_corridor=False)
    ix = e.road_network.get_intersection(JUNCTION)
    L, W = e._vehicle_dimensions(amb)
    assert not EmergencyObserver._exit_occupied(e, amb, ix, L, W)
    e2, amb2 = exit_scene(beside=False, in_corridor=True)
    assert EmergencyObserver._exit_occupied(e2, amb2, ix, L, W)


# ── per-tick pedestrian cache is exact ─────────────────────────────────

def test_pedestrian_cache_changes_nothing():
    def build():
        random.seed(99)
        with contextlib.redirect_stdout(io.StringIO()):
            rn = RoadNetwork()
            rn.load_from_json(str(MAP_PATH))
            eng = SimulationEngine(rn)
            eng.spawn_agents({"vehicles": 25, "pedestrians": 20})
        return eng, random.getstate()

    a, sa = build()
    b, sb = build()
    real = SimulationEngine._pedestrian_path_conflict

    def uncached(*args, **kw):
        b._hazard_ped_cache = None
        return real(b, *args, **kw)
    b._pedestrian_path_conflict = uncached
    for _ in range(480):
        random.setstate(sa)
        with contextlib.redirect_stdout(io.StringIO()):
            a.update(DT)
        sa = random.getstate()
        random.setstate(sb)
        with contextlib.redirect_stdout(io.StringIO()):
            b.update(DT)
        sb = random.getstate()
        assert ([(v.id, v.lane_id, v.position, v.speed) for v in a.vehicles]
                == [(v.id, v.lane_id, v.position, v.speed) for v in b.vehicles])


# ── refused turn on a lane that ends at the junction ───────────────────

def test_refused_turn_on_a_lane_that_ends_holds_at_the_line():
    """
    lane_satama_2 has no straight-on movement at intersection_mid_n (its
    road ends there). A refused turn commit used to let the vehicle drive
    on into the box to the lane end (1.21 m from the junction centre on
    both engines) and U-turn there; on seed 7 that became a 237 s
    interlock. It must now wait short of its stop line and turn when
    allowed.
    """
    e = make_engine()
    rn = e.road_network
    ix = rn.get_intersection("intersection_mid_n")
    lane = "lane_satama_2"
    L = lane_len(e, lane)
    stop_t = next(t for i, t in rn.lane_stops[lane] if i == ix.id)
    v = place(e, "vehicle_9000", lane, stop_t - 25.0 / L, 6.5)
    real = e._turn_arc_is_clear
    left = {"n": 3}

    def refuse_first(veh):
        if veh.id == v.id and left["n"] > 0:
            left["n"] -= 1
            return False
        return real(veh)
    e._turn_arc_is_clear = refuse_first
    held_positions = []
    for _ in range(int(40 / DT)):
        with contextlib.redirect_stdout(io.StringIO()):
            e.update(DT)
        if 0 < left["n"] < 3 and v.lane_id == lane:
            held_positions.append(v.position)
        if v.lane_id != lane:
            break
    assert left["n"] == 0, "the turn was never attempted"
    assert v.lane_id == e._select_outgoing_lane(ix, lane, v.id)
    assert e.refused_turn_holds == 3
    assert held_positions and max(held_positions) < stop_t


def test_refused_turn_hold_is_bounded():
    """A turn refused for good must not become a permanent hold: after
    REFUSED_TURN_MAX_HOLD_S the pre-existing fallback applies again."""
    e = make_engine()
    rn = e.road_network
    ix = rn.get_intersection("intersection_mid_n")
    lane = "lane_satama_2"
    L = lane_len(e, lane)
    stop_t = next(t for i, t in rn.lane_stops[lane] if i == ix.id)
    v = place(e, "vehicle_9000", lane, stop_t - 25.0 / L, 6.5)
    real = e._turn_arc_is_clear
    e._turn_arc_is_clear = lambda veh: False if veh.id == v.id else real(veh)
    first_hold = None
    for _ in range(int(60 / DT)):
        with contextlib.redirect_stdout(io.StringIO()):
            e.update(DT)
        if first_hold is None and e.refused_turn_holds:
            first_hold = e.time
        if v.position > stop_t:
            break
    assert first_hold is not None
    assert v.position > stop_t, "vehicle still held after the bound"
    assert e.refused_turn_hold_expiries >= 1
    assert e.time - first_hold <= se.REFUSED_TURN_MAX_HOLD_S + 1.0
