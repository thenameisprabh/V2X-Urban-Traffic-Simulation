"""
Emergency priority: preemption, safe traversal, graded yielding, and the
self-inflicted deadlock found in this pass.

What the brief asks for, and what is asserted here:

  * an emergency vehicle requests preemption and does not wait through a
    normal red phase it could have been spared;
  * the minimum yellow / all-red intervals are never skipped for it;
  * it is never given a licence to cross a red -- priority is the light
    changing, not the rule changing;
  * nearby traffic yields, far and opposing traffic is not braked as if it
    were at the junction;
  * a junction cannot deadlock against the emergency vehicle it is serving
    (measured: 47.8 s stationary at its own green before the fix);
  * the mission completes.
"""

import contextlib
import io
import math
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork                            # noqa: E402
from src.simulation_engine import (EVA_YIELD_FACTOR,                # noqa: E402
                                   EVA_YIELD_FULL_RANGE_M,
                                   EVA_YIELD_RANGE_M,
                                   SimulationEngine, Vehicle)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def make_engine():
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        return SimulationEngine(network)


def run(engine, ticks):
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(ticks):
            engine.update(DT)


def live_mission(seed, vehicles=40, pedestrians=25, warmup_s=15, limit_s=180):
    """Dispatch one ambulance into live traffic and follow it to the end."""
    random.seed(seed)
    engine = make_engine()
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
        for _ in range(int(60 * warmup_s)):
            engine.update(DT)
        dispatch = engine.spawn_emergency_response()
    ev_id = dispatch["vehicle_id"]
    start = engine.time
    trace = {"arrived_s": None, "cleared_s": None, "max_stall_s": 0.0,
             "states": [], "ev_id": ev_id, "yielders": set(),
             "preempted": set()}
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(int(60 * limit_s)):
            engine.update(DT)
            mission = engine.emergency_missions.get(ev_id)
            if mission is not None:
                if not trace["states"] or trace["states"][-1] != mission.state:
                    trace["states"].append(mission.state)
                if mission.state == "AT_SCENE" and trace["arrived_s"] is None:
                    trace["arrived_s"] = engine.time - start
                trace["preempted"] |= set(mission.preempted_intersections)
            for vid, reason in engine._yield_reasons.items():
                if reason == "EVA":
                    trace["yielders"].add(vid)
            ev = next((v for v in engine.vehicles if v.id == ev_id), None)
            if ev is None:
                trace["cleared_s"] = engine.time - start
                break
            trace["max_stall_s"] = max(trace["max_stall_s"], ev.stall_time)
    return engine, trace


@pytest.fixture(scope="module")
def deadlock_seed_mission():
    """Seed 1234: the configuration that deadlocked before the fix."""
    return live_mission(1234)


# ── the full chain ──────────────────────────────────────────────────────

def test_dispatch_warn_yield_preempt_arrive_clear(deadlock_seed_mission):
    """
    ambulance dispatched -> V2X warning -> vehicles yield -> signal
    preemption -> ambulance proceeds -> destination reached -> cleared.
    Each link asserted from real engine state.
    """
    engine, trace = deadlock_seed_mission
    assert trace["states"][:2] == ["RESPONDING", "AT_SCENE"]
    assert trace["yielders"], "no vehicle yielded to the EVA"
    assert trace["preempted"], "no junction was preempted"
    assert trace["arrived_s"] is not None
    assert trace["cleared_s"] is not None, "mission never cleared"
    eva_events = [e for e in engine.v2x_events.recent(200) if e["type"] == "EVA"]
    assert eva_events, "no EVA episode in the causal ledger"


def test_the_emergency_vehicle_is_not_deadlocked_at_its_own_green(
        deadlock_seed_mission):
    """
    Before the fix: 47.8 s stationary 4.0 m from a GREEN stop line with
    preemption ACTIVE, mutually blocked with a vehicle in the adjacent
    opposing lane. The emergency gate backstop bounds that at
    INTERSECTION_GATE_MAX_HOLD_S (6.0 s).
    """
    _engine, trace = deadlock_seed_mission
    assert trace["max_stall_s"] <= 6.5, (
        f"emergency vehicle stalled {trace['max_stall_s']:.1f} s")
    assert trace["cleared_s"] < 90.0


def test_the_deadlock_rescue_is_recorded_not_silent(deadlock_seed_mission):
    """
    The seed-1234 hold was a vehicle in the ADJACENT OPPOSING lane counted
    as an exit blocker. Before 2026-09-26 the 6.0 s emergency backstop
    released it (emergency_gate_releases > 0, max stall 6.02 s). Since
    EMERGENCY_EXIT_CORRIDOR_ONLY the blocker is recognised as standing
    beside the exit corridor and the ambulance is not held at all -- and
    that decision is recorded, naming the vehicle it did not wait for.
    """
    engine, _trace = deadlock_seed_mission
    emergency = engine.get_metrics()["emergency"]
    assert (emergency["emergency_gate_releases"] > 0
            or emergency["emergency_exit_beside_ignored"] > 0)
    last = emergency["emergency_exit_beside_last"]
    if emergency["emergency_exit_beside_ignored"] > 0:
        assert last["ignored_blocker_id"]
        assert last["ignored_blocker_lane"] != last["exit_lane"]
    assert "preempt_withdrawal_count" in emergency


def test_no_collision_or_red_light_violation_during_the_mission(
        deadlock_seed_mission):
    engine, _trace = deadlock_seed_mission
    safety = engine.get_metrics()["safety"]
    assert safety["vehicle_vehicle_collisions"] == 0
    assert safety["vehicle_pedestrian_collisions"] == 0
    assert safety["signal_violations"] == 0
    assert safety["signal_compliance"]["emergency_exceptions"] == 0


@pytest.mark.parametrize("seed", [4242, 777])
def test_missions_complete_safely_on_other_seeds(seed):
    engine, trace = live_mission(seed)
    assert trace["cleared_s"] is not None
    safety = engine.get_metrics()["safety"]
    assert safety["collisions"] == 0
    assert safety["signal_violations"] == 0
    # The backstop is a rescue, not a routine behaviour.
    assert engine.get_metrics()["emergency"]["emergency_gate_releases"] == 0


# ── preemption and clearance intervals ──────────────────────────────────

def _signalised_approach(engine):
    for lane_id, stops in engine.road_network.lane_stops.items():
        for intersection_id, stop_t in stops:
            if 0.2 < stop_t < 0.9:
                group = engine.road_network.get_lane_group(lane_id, intersection_id)
                if group:
                    return lane_id, intersection_id, stop_t, group
    raise AssertionError("no signalised approach")


def _place(engine, vid, lane_id, stop_t, gap_m, speed_mps, vtype="car"):
    lane = engine.road_network.get_lane(lane_id)
    length = engine.road_network.get_road_length(
        engine.road_network.get_road(lane.road_id))
    v = Vehicle(vid, lane_id, position=stop_t - gap_m / length,
                speed=speed_mps / length, vehicle_type=vtype)
    engine.vehicles.append(v)
    return v


def _hold_red(engine, iid, group):
    im = engine.intersection_manager
    ix = engine.road_network.get_intersection(iid)
    for idx in range(len(ix.phases)):
        im.current_phases[iid] = idx
        im.phase_timers[iid] = 0.0
        if im.get_signal_state(iid, group) == "RED":
            return
    raise AssertionError("no red phase")


def test_an_approaching_emergency_vehicle_requests_preemption():
    engine = make_engine()
    lane_id, iid, stop_t, group = _signalised_approach(engine)
    engine.vehicles = []
    _place(engine, "ev", lane_id, stop_t, 40.0, 12.0, "emergency")
    _hold_red(engine, iid, group)
    run(engine, 5)
    info = engine.intersection_manager.preemption_info(iid)
    assert info.get("state") in ("TRANSITION", "ACTIVE")
    assert info.get("group") == group


def test_preemption_serves_the_emergency_green_sooner_than_the_plan():
    """Does not wait through an unnecessary normal red phase."""
    def time_to_green(with_ev):
        engine = make_engine()
        lane_id, iid, stop_t, group = _signalised_approach(engine)
        engine.vehicles = []
        if with_ev:
            _place(engine, "ev", lane_id, stop_t, 40.0, 0.0, "emergency")
        _hold_red(engine, iid, group)
        with contextlib.redirect_stdout(io.StringIO()):
            for tick in range(60 * 120):
                engine.update(DT)
                if engine.intersection_manager.get_signal_state(iid, group) == "GREEN":
                    return tick * DT
        return None

    without = time_to_green(False)
    with_ev = time_to_green(True)
    assert with_ev is not None
    assert without is None or with_ev < without


def test_preemption_never_skips_yellow_or_all_red():
    """
    Watch the conflicting group through the whole transition: it must pass
    through YELLOW before RED, and the junction must show an all-red
    interval before the emergency group goes green.
    """
    engine = make_engine()
    lane_id, iid, stop_t, group = _signalised_approach(engine)
    engine.vehicles = []
    im = engine.intersection_manager
    ix = engine.road_network.get_intersection(iid)
    # Start on the conflicting green.
    for idx, phase in enumerate(ix.phases):
        if (phase.state or "").upper() == "GREEN" and \
                (phase.direction or "").upper() != group:
            im.current_phases[iid] = idx
            im.phase_timers[iid] = 0.0
            break
    _place(engine, "ev", lane_id, stop_t, 40.0, 0.0, "emergency")

    states = []
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(60 * 60):
            engine.update(DT)
            info = im.get_phase_info(iid)
            s = (info.get("phase_state") or "").upper()
            if not states or states[-1] != s:
                states.append(s)
            if im.get_signal_state(iid, group) == "GREEN":
                break
    assert im.get_signal_state(iid, group) == "GREEN", states
    first_yellow = states.index("YELLOW")
    assert "RED" in states[first_yellow:], (
        f"no all-red interval before the emergency green: {states}")


# ── graded yielding ─────────────────────────────────────────────────────

def test_yield_is_full_strength_inside_the_full_range():
    engine = make_engine()
    v = Vehicle("v", "lane_main_ns_1", 0.5, 0.01)
    ev = Vehicle("ev", "lane_main_ns_1", 0.4, 0.01, "emergency")
    engine.vehicles = [v, ev]
    assert engine._emergency_yield_factor(v, "ev", 50.0) == EVA_YIELD_FACTOR
    assert engine._emergency_yield_factor(v, "ev",
                                          EVA_YIELD_FULL_RANGE_M) == EVA_YIELD_FACTOR


def test_yield_eases_off_with_distance_and_ends_at_the_alert_range():
    engine = make_engine()
    v = Vehicle("v", "lane_main_ns_1", 0.5, 0.01)
    ev = Vehicle("ev", "lane_main_ns_1", 0.4, 0.01, "emergency")
    engine.vehicles = [v, ev]
    near = engine._emergency_yield_factor(v, "ev", 120.0)
    far = engine._emergency_yield_factor(v, "ev", 180.0)
    edge = engine._emergency_yield_factor(v, "ev", EVA_YIELD_RANGE_M)
    assert EVA_YIELD_FACTOR < near < far < 1.0
    assert edge == 1.0


def test_far_opposing_traffic_is_not_braked():
    engine = make_engine()
    same = Vehicle("same", "lane_main_ns_1", 0.6, 0.01)
    opposing = Vehicle("opp", "lane_main_ns_2", 0.4, 0.01)
    ev = Vehicle("ev", "lane_main_ns_1", 0.4, 0.01, "emergency")
    engine.vehicles = [same, opposing, ev]
    assert engine._emergency_yield_factor(opposing, "ev", 150.0) == 1.0
    assert engine._emergency_yield_factor(same, "ev", 150.0) < 1.0
    # Inside the full-yield band opposing traffic still yields
    # (intersection clearance).
    assert engine._emergency_yield_factor(opposing, "ev", 60.0) == EVA_YIELD_FACTOR


def test_a_vehicle_outside_the_alert_range_does_not_yield():
    engine = make_engine()
    v = Vehicle("v", "lane_main_ns_1", 0.5, 0.01)
    ev = Vehicle("ev", "lane_main_ns_1", 0.4, 0.01, "emergency")
    engine.vehicles = [v, ev]
    assert engine._emergency_yield_factor(v, "ev", EVA_YIELD_RANGE_M + 50) == 1.0


def test_an_emergency_vehicle_is_never_teleported():
    """No teleportation: per-tick displacement bounded by speed * dt."""
    engine, trace = live_mission(4242, limit_s=60)
    # Re-run a short window watching the EV explicitly.
    random.seed(4242)
    engine = make_engine()
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": 30, "pedestrians": 15})
        for _ in range(60 * 10):
            engine.update(DT)
        ev_id = engine.spawn_emergency_response()["vehicle_id"]
        last = None
        worst = 0.0
        for _ in range(60 * 40):
            engine.update(DT)
            ev = next((v for v in engine.vehicles if v.id == ev_id), None)
            if ev is None:
                break
            pos = engine._get_vehicle_world_pos(ev)
            if last is not None:
                worst = max(worst, math.dist(pos, last))
            last = pos
    # 20 m/s * dt = 0.33 m; a turn transition may add
    # MIN_POST_TURN_ADVANCE_M. 5 m per tick would be teleportation.
    assert worst < 5.0, f"emergency vehicle jumped {worst:.2f} m in one tick"
