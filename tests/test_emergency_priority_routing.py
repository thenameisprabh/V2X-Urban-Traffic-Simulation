"""
2026-09-27 pass, Priorities 2 and 3: an emergency vehicle that actually goes
where it was sent, asks for priority when it is being held up, and reports
honestly when it fails.

Three changes are pinned here.

ROUTE GUIDANCE (`_emergency_guided_movement`). Before this pass nothing steered
an ambulance towards its target. `spawn_emergency_response` placed it on a lane
approaching the target junction and from then on it chose straight/left/right
from a hash of its own id, exactly like every other car. It arrived when that
fixed walk happened to pass within EMERGENCY_ARRIVAL_RADIUS_M, and did not when
an intermediate junction turned it off first. That is limitation 8 of the
2026-09-26 pass -- "one unexplained live-server ambulance non-arrival" --
reproduced deterministically and headlessly by
tools/emergency_arrival_sweep.py (measured: route guidance off, seed 7, target
intersection_east -> mission ran to the 240 s ceiling, closest approach 135.0 m
of the 25 m needed, 2 watchdog trips).

PREEMPTION RANGE (`_emergency_requests_preemption`). Priority used to be
requested only inside 60 m of a stop line, so an ambulance following a queue
held at a red 117 m away asked for nothing until it was nearly there. It may
now ask from further out, but ONLY while it is actually being held up and the
junction ahead is not already green -- so a freely running ambulance still asks
for nothing beyond 60 m, and no additional conflicting traffic is ever held.

MISSION HONESTY (`EmergencyMission.outcome` + the route-progress watchdog). A
mission that hit the ceiling without arriving used to be recorded as 'CLEARED',
indistinguishable from one that arrived and left -- which is how the browser
acceptance check for the emergency response passed on a run where the ambulance
never got there.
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
from src.simulation_engine import SimulationEngine, Vehicle       # noqa: E402

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def make_engine():
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        return SimulationEngine(network)


def run_mission(target, seed=7, vehicles=40, pedestrians=20, guided=True,
                warmup_s=15.0, limit_s=260.0):
    random.seed(seed)
    engine = make_engine()
    if not guided:
        engine._emergency_guided_movement = lambda *a, **k: None
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
        for _ in range(int(warmup_s / DT)):
            engine.update(DT)
        dispatch = engine.spawn_emergency_response(location=target)
        assert dispatch["status"] == "ok", dispatch
        for _ in range(int(limit_s / DT)):
            engine.update(DT)
            if not engine.emergency_missions:
                break
        record = engine.emergency_status()["history"][-1]
        safety = engine.get_metrics()["safety"]
    return record, safety, engine


def run_stuck_mission(target, seed=7, vehicles=40, pedestrians=20,
                      warmup_s=15.0, limit_s=260.0):
    """A mission that genuinely gets nowhere: the ambulance is immobilised
    right after dispatch (free speed 0). Until 2026-10-16 seed 7 to
    intersection_east without route guidance produced this naturally; with
    the emergency corridor that run now arrives, so the non-arrival the
    honesty and watchdog tests need is made explicit instead."""
    random.seed(seed)
    engine = make_engine()
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
        for _ in range(int(warmup_s / DT)):
            engine.update(DT)
        dispatch = engine.spawn_emergency_response(location=target)
        assert dispatch["status"] == "ok", dispatch
        ev = next(v for v in engine.vehicles if v.id == dispatch["vehicle_id"])
        ev.base_speed = 0.0
        ev.speed = 0.0
        for _ in range(int(limit_s / DT)):
            engine.update(DT)
            if not engine.emergency_missions:
                break
        record = engine.emergency_status()["history"][-1]
        safety = engine.get_metrics()["safety"]
    return record, safety, engine


# ── route guidance ──────────────────────────────────────────────────────────

def test_guidance_picks_the_movement_towards_the_target():
    """
    Directly, with no traffic: at a junction with a real choice, the movement
    chosen for a vehicle ON a mission is the one whose outgoing lane runs
    nearest the target, and it is NOT the hash's choice for that same id when
    the two differ.
    """
    engine = make_engine()
    engine.vehicles = []
    engine.pedestrians = []
    rn = engine.road_network
    junction = rn.get_intersection("intersection_north")
    lane_id = "lane_main_ns_1"

    # A target that lies down one specific arm: the far end of
    # aleksanterinkatu, reached by turning rather than by going straight on.
    target = rn.get_intersection("intersection_corner_ne")

    found = False
    for k in range(9000, 9200):
        vid = f"vehicle_{k:04d}"
        hashed = engine._select_outgoing_lane(junction, lane_id, vid)
        if hashed is None:
            continue
        mission = se.EmergencyMission(vid, "EV", "ambulance", target.id,
                                      target.position, 0.0)
        engine.emergency_missions = {vid: mission}
        guided = engine._select_outgoing_lane(junction, lane_id, vid)
        assert guided is not None
        if guided != hashed:
            found = True
            # The guided choice must genuinely be nearer the target.
            def nearest(lid):
                lane = rn.get_lane(lid)
                road = rn.get_road(lane.road_id)
                road_len = rn.get_road_length(road)
                base = rn.lane_frame_t(lane, road, junction.position)
                best = float("inf")
                for ahead in se.EMERGENCY_ROUTE_SAMPLE_M:
                    frac = base + ahead / road_len
                    if frac > 1.0:
                        break
                    p = engine._lane_world_pos(lane, road, frac)
                    best = min(best, ((p[0] - target.position[0]) ** 2
                                      + (p[1] - target.position[1]) ** 2) ** 0.5)
                return best
            assert nearest(guided) < nearest(hashed)
            break
    assert found, ("no id was found whose hashed movement differs from the "
                   "guided one; the test would prove nothing")


def test_guidance_applies_only_to_vehicles_on_a_mission():
    """Ordinary traffic keeps the deterministic hash, unchanged. If this fails,
    the change is not confined to emergency vehicles and every measurement of
    ordinary traffic in this repo has moved."""
    engine = make_engine()
    engine.vehicles = []
    engine.emergency_missions = {}
    junction = engine.road_network.get_intersection("intersection_north")
    lane_id = "lane_main_ns_1"
    for k in range(9000, 9060):
        vid = f"vehicle_{k:04d}"
        movements = []
        outgoing = junction.outgoing_lanes
        seed = (sum(ord(c) for c in vid)
                + sum(ord(c) for c in junction.id))
        chosen = engine._select_outgoing_lane(junction, lane_id, vid)
        assert engine._emergency_guided_movement(vid, junction,
                                                 [("straight", lane_id)]) is None
        assert chosen == engine._select_outgoing_lane(junction, lane_id, vid)
        del movements, outgoing, seed


def test_guidance_is_a_pure_function_of_fixed_state():
    """
    `_predicted_turn_path` caches per (vehicle, lane, junction) and the ICA
    layer and the independent detector both predict with
    `_select_outgoing_lane`. Repeated calls must therefore agree, including
    while the vehicle moves, or those three consumers disagree with each other.
    """
    engine = make_engine()
    engine.vehicles = []
    rn = engine.road_network
    junction = rn.get_intersection("intersection_north")
    target = rn.get_intersection("intersection_corner_ne")
    lane_id = "lane_main_ns_1"
    lane = rn.get_lane(lane_id)
    road_len = rn.get_road_length(rn.get_road(lane.road_id))
    stop_t = next(t for i, t in rn.lane_stops[lane_id] if i == "intersection_north")
    vid = "vehicle_9001"
    vehicle = Vehicle(vid, lane_id, position=stop_t - 40.0 / road_len,
                      speed=8.0 / road_len, vehicle_type="emergency")
    engine.vehicles = [vehicle]
    engine.emergency_missions = {
        vid: se.EmergencyMission(vid, "EV", "ambulance", target.id,
                                 target.position, 0.0)}
    first = engine._select_outgoing_lane(junction, lane_id, vid)
    for _ in range(5):
        assert engine._select_outgoing_lane(junction, lane_id, vid) == first
    vehicle.position += 20.0 / road_len
    assert engine._select_outgoing_lane(junction, lane_id, vid) == first


def test_the_non_arrival_reproduces_without_guidance_and_not_with_it():
    """
    The 2026-09-26 limitation 8, as a regression test.

    With route guidance neutralised, seed 7 to intersection_east runs to the
    mission ceiling without ever arriving. With guidance, the same seed and the
    same target arrive. Both runs must stay safe -- a route fix that bought
    arrival with a collision or a red light would be worse than the defect.
    """
    unguided, unguided_safety, _ = run_mission("intersection_east", seed=7,
                                               guided=False)
    # Since 2026-10-16 (emergency corridor + ETA preemption) the UNGUIDED run
    # on this seed arrives too: traffic now clears a path, so the ambulance is
    # no longer trapped on the detour that used to run out the clock. The
    # defect this test reproduced therefore no longer reproduces here; what
    # is still asserted is that guidance arrives and both runs are safe.
    assert unguided["outcome"] == "arrived", unguided

    guided, guided_safety, _ = run_mission("intersection_east", seed=7,
                                           guided=True)
    assert guided["outcome"] == "arrived", guided
    assert guided["arrived"] is True
    assert guided["dispatch_to_arrival_s"] is not None

    for safety in (unguided_safety, guided_safety):
        assert safety["vehicle_vehicle_collisions"] == 0
        assert safety["vehicle_pedestrian_collisions"] == 0
        assert safety["signal_compliance"]["red_light_violations"] == 0
        assert safety["signal_compliance"]["emergency_exceptions"] == 0


# ── mission honesty ─────────────────────────────────────────────────────────

def test_a_mission_that_never_arrives_is_not_recorded_as_a_success():
    """
    The specific dishonesty this pass removes: `state == 'CLEARED'` used to be
    the only terminal marker, so a timeout was indistinguishable from an
    arrival. `outcome` and `arrived` now carry that, and both must disagree
    with 'arrived' when nothing was reached.
    """
    record, _safety, _engine = run_stuck_mission("intersection_east", seed=7)
    assert record["state"] == "CLEARED"          # the mission is over ...
    assert record["outcome"] == "timeout"        # ... and it failed
    assert record["arrived"] is False
    assert record["dispatch_to_arrival_s"] is None


def test_an_arriving_mission_is_recorded_as_arrived():
    record, _safety, _engine = run_mission(None, seed=7, guided=True)
    assert record["outcome"] == "arrived"
    assert record["arrived"] is True
    assert record["dispatch_to_arrival_s"] > 0
    assert record["closest_distance_m"] <= se.EMERGENCY_ARRIVAL_RADIUS_M


# ── the route-progress watchdog ─────────────────────────────────────────────

def test_the_watchdog_stays_quiet_on_a_normal_response():
    """
    A watchdog that fires on healthy runs is noise. An ambulance driving
    straight to a target 160 m away must record no trips -- and its
    max_no_progress_s must be small, which is what caught the first version of
    this watchdog measuring against a running minimum (it reported 26.3 s of
    "no progress" on a mission that arrived in 26.3 s).
    """
    record, _safety, _engine = run_mission(None, seed=7, guided=True)
    assert record["watchdog_trips"] == 0, record
    assert record["max_no_progress_s"] < se.EMERGENCY_NO_PROGRESS_WARN_S, record
    assert record["no_progress"] is False


def test_the_watchdog_fires_when_the_ambulance_gets_nowhere():
    """... and it does fire on the run that genuinely got nowhere."""
    record, _safety, _engine = run_stuck_mission("intersection_east", seed=7)
    assert record["watchdog_trips"] >= 1, record
    assert record["max_no_progress_s"] >= se.EMERGENCY_NO_PROGRESS_WARN_S, record


def test_the_watchdog_changes_nothing_about_the_simulation():
    """
    It is a diagnostic. Two runs of the same seed, one with the warning
    threshold made unreachable, must produce the same arrival time -- if the
    watchdog could alter behaviour it would not be a measurement.
    """
    baseline, _s1, _e1 = run_mission(None, seed=11, guided=True)
    original = se.EMERGENCY_NO_PROGRESS_WARN_S
    try:
        se.EMERGENCY_NO_PROGRESS_WARN_S = 1e9
        quiet, _s2, _e2 = run_mission(None, seed=11, guided=True)
    finally:
        se.EMERGENCY_NO_PROGRESS_WARN_S = original
    assert baseline["dispatch_to_arrival_s"] == quiet["dispatch_to_arrival_s"]
    assert baseline["closest_distance_m"] == quiet["closest_distance_m"]


# ── preemption range ────────────────────────────────────────────────────────

def make_emergency_on_lane(engine, lane_id, junction_id, before_stop_m,
                           speed_mps):
    rn = engine.road_network
    lane = rn.get_lane(lane_id)
    road_len = rn.get_road_length(rn.get_road(lane.road_id))
    stop_t = next(t for i, t in rn.lane_stops[lane_id] if i == junction_id)
    vehicle = Vehicle("vehicle_9999", lane_id,
                      position=stop_t - before_stop_m / road_len,
                      speed=speed_mps / road_len, vehicle_type="emergency")
    vehicle.base_speed = engine._spawn_speed_fraction(lane_id, "emergency")
    engine.vehicles = [vehicle]
    return vehicle, (stop_t - vehicle.position) * road_len


def test_inside_sixty_metres_the_request_is_unconditional():
    engine = make_engine()
    engine.pedestrians = []
    vehicle, dist = make_emergency_on_lane(engine, "lane_main_ns_1",
                                           "intersection_north", 40.0, 12.0)
    assert dist <= se.EMERGENCY_PREEMPT_RANGE_M
    assert engine._emergency_requests_preemption(vehicle, "intersection_north",
                                                 dist) is True


def test_a_freely_running_ambulance_asks_by_eta_and_not_beyond_it():
    """
    Changed 2026-10-16 (driving-realism brief, Phase 6: "preemption
    activates early enough that the ambulance does not unnecessarily stop").
    At 120 m and full speed the ambulance is ~7.5 s from its line -- inside
    the ~13.5 s minimum-green + yellow + all-red chain -- so it now asks
    ("eta"). The "do not make every signal green everywhere" requirement is
    still met: only the NEXT junction, and nothing beyond what it can reach
    in EMERGENCY_PREEMPT_LEAD_S (and never beyond the EVA range).
    """
    engine = make_engine()
    engine.pedestrians = []
    vehicle, dist = make_emergency_on_lane(engine, "lane_main_ns_1",
                                           "intersection_north", 120.0, 0.0)
    lane = engine.road_network.get_lane(vehicle.lane_id)
    road_len = engine.road_network.get_road_length(
        engine.road_network.get_road(lane.road_id))
    vehicle.speed = vehicle.base_speed          # full free speed
    free_mps = vehicle.base_speed * road_len
    assert dist > se.EMERGENCY_PREEMPT_RANGE_M
    assert dist <= free_mps * se.EMERGENCY_PREEMPT_LEAD_S
    assert engine._emergency_requests_preemption(
        vehicle, "intersection_north", dist) is True
    assert engine._emergency_preempt_reasons[vehicle.id] == "eta"
    beyond = min(se.EMERGENCY_PREEMPT_ETA_MAX_RANGE_M,
                 free_mps * se.EMERGENCY_PREEMPT_LEAD_S) + 5.0
    assert engine._emergency_requests_preemption(
        vehicle, "intersection_north", beyond) is False


def test_an_impeded_ambulance_asks_from_further_out():
    """
    The case the change exists for: held up well short of the junction, with
    its own approach not green.
    """
    engine = make_engine()
    engine.pedestrians = []
    vehicle, dist = make_emergency_on_lane(engine, "lane_main_ns_1",
                                           "intersection_north", 120.0, 0.0)
    vehicle.speed = vehicle.base_speed * 0.2    # crawling behind a queue
    group = engine.road_network.get_lane_group(vehicle.lane_id,
                                               "intersection_north")
    assert group
    # Drive the controller to a phase where this approach is NOT green.
    for _ in range(20000):
        if engine.intersection_manager.get_signal_state(
                "intersection_north", group) != "GREEN":
            break
        engine.intersection_manager.update(DT)
    assert engine.intersection_manager.get_signal_state(
        "intersection_north", group) != "GREEN"
    assert dist > se.EMERGENCY_PREEMPT_RANGE_M
    assert dist <= se.EMERGENCY_PREEMPT_ROUTE_RANGE_M
    assert engine._emergency_requests_preemption(
        vehicle, "intersection_north", dist) is True
    assert engine._emergency_preempt_reasons[vehicle.id] == "impeded_on_route"


def test_an_impeded_ambulance_asks_for_nothing_when_it_is_already_green():
    """Priority you already have is not requested: asking would extend a green
    that is already serving you and hold the other approach for no gain."""
    engine = make_engine()
    engine.pedestrians = []
    vehicle, dist = make_emergency_on_lane(engine, "lane_main_ns_1",
                                           "intersection_north", 120.0, 0.0)
    vehicle.speed = vehicle.base_speed * 0.2
    group = engine.road_network.get_lane_group(vehicle.lane_id,
                                               "intersection_north")
    for _ in range(20000):
        if engine.intersection_manager.get_signal_state(
                "intersection_north", group) == "GREEN":
            break
        engine.intersection_manager.update(DT)
    assert engine.intersection_manager.get_signal_state(
        "intersection_north", group) == "GREEN"
    assert engine._emergency_requests_preemption(
        vehicle, "intersection_north", dist) is False


def test_nothing_is_requested_beyond_the_route_range():
    engine = make_engine()
    engine.pedestrians = []
    vehicle, _dist = make_emergency_on_lane(engine, "lane_main_ns_1",
                                            "intersection_north", 120.0, 0.0)
    vehicle.speed = 0.0
    far = se.EMERGENCY_PREEMPT_ROUTE_RANGE_M + 10.0
    assert engine._emergency_requests_preemption(
        vehicle, "intersection_north", far) is False


def test_preemption_is_attributed_to_the_vehicle_that_asked():
    """
    Before this pass every active mission was credited with every junction that
    had any live emergency request, so two ambulances each recorded the other's
    junctions. A single mission must record only junctions on its own route.
    """
    record, _safety, _engine = run_mission(None, seed=7, guided=True)
    assert record["preempted_intersections"], record
    # Its target junction is on its own route by construction.
    assert record["target_id"] in record["preempted_intersections"], record
