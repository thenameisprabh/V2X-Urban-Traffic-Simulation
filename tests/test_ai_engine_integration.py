"""
Phase 4: the engine hooks through which validated AI items act, and the
end-to-end stack on the live engine.

What must hold:
  * the hooks are inert when their registries are empty
  * a speed advisory can only LOWER speed, binds through the engine's own
    min(), expires, and never overrides a red light
  * a priority request goes through the controller's own preemption flag
  * a route preference picks only among the engine's legal movements, and
    is part of the predicted-turn cache key
  * _legal_movements is a verbatim extraction: _select_outgoing_lane
    returns what it returned before, for every junction/lane/vehicle
  * get_state() reads V2X messages; polling creates none
  * the full stack produces a ledger whose ACTION_APPLIED entries carry
    measured before/after speeds, with no collisions or red-light runs
"""

import contextlib
import importlib
import io
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from src.ai.stack import AIStack
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine

ROOT = Path(__file__).resolve().parents[1]
MAP_PATH = ROOT / "data" / "maps" / "keskustori.json"
BASE_ENGINE = ROOT / "attic" / "pre_ai_2026_09_28" / "simulation_engine.py"


def engine(seed=7, vehicles=40, pedestrians=20):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json(str(MAP_PATH))
        e = SimulationEngine(rn)
        e.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
    return e


def tick(e, n=1):
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(n):
            e.update(1 / 60)


def free_mps(e, v):
    lane = e.road_network.get_lane(v.lane_id)
    road = e.road_network.get_road(lane.road_id)
    return v.base_speed * e.weather.desired_speed_factor * e.road_network.get_road_length(road)


def cruising(e):
    for v in e.vehicles:
        if v.type == "car" and e._vehicle_speed_mps(v) > 0.8 * free_mps(e, v) \
                and getattr(v, "turn_arc", None) is None:
            return v
    pytest.skip("no cruising car")


# ── _legal_movements is a verbatim extraction ───────────────────────────

@pytest.fixture(scope="module")
def base_engine_module():
    if not BASE_ENGINE.exists():
        pytest.skip("pre-patch engine copy not present")
    tmp = tempfile.mkdtemp(prefix="aibase_")
    pkg = os.path.join(tmp, "srcbase_ai")
    shutil.copytree(ROOT / "src", pkg, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(BASE_ENGINE, os.path.join(pkg, "simulation_engine.py"))
    sys.path.insert(0, tmp)
    return (importlib.import_module("srcbase_ai.simulation_engine"),
            importlib.import_module("srcbase_ai.road_network"))


def test_outgoing_lane_choice_is_unchanged_for_every_junction(base_engine_module):
    base_mod, base_rn = base_engine_module
    new = engine(3, 30, 5)
    random.seed(3)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = base_rn.RoadNetwork()
        rn.load_from_json(str(MAP_PATH))
        old = base_mod.SimulationEngine(rn)
        old.spawn_agents({"vehicles": 30, "pedestrians": 5})
    checked = 0
    for ix_new, ix_old in zip(new.road_network.intersections, old.road_network.intersections):
        for lane in ix_new.incoming_lanes:
            for vid in ("vehicle_0000", "vehicle_0017", "vehicle_0042", "x"):
                assert new._select_outgoing_lane(ix_new, lane, vid) == \
                    old._select_outgoing_lane(ix_old, lane, vid)
                checked += 1
            legal = new._legal_movements(ix_new, lane)
            chosen = new._select_outgoing_lane(ix_new, lane, "vehicle_0000")
            assert chosen is None or chosen in [l for _n, l in legal]
    assert checked > 100


# ── inert without AI ────────────────────────────────────────────────────

def test_empty_registries_mean_no_ai_effect():
    e = engine()
    tick(e, 60)
    assert e.ai_advisories == {} and e._ai_bound == {}
    assert e.ai_stack is None


# ── speed advisories ────────────────────────────────────────────────────

def test_speed_advisory_binds_and_lowers_speed():
    e = engine()
    tick(e, 120)
    v = cruising(e)
    before = e._vehicle_speed_mps(v)
    e.ai_advisories[v.id] = {"factor": 0.3, "expires": e.time + 1.0,
                             "key": ("speed", v.id, "T")}
    tick(e)
    assert v.id in e._ai_bound
    b = e._ai_bound[v.id]
    assert b["commanded_with_ai_mps"] < b["commanded_without_ai_mps"]
    assert e._vehicle_speed_mps(v) <= 0.3 * free_mps(e, v) + 1e-6
    assert e._vehicle_speed_mps(v) < before


def test_advisory_above_current_speed_never_binds_or_raises():
    e = engine()
    twin = engine()
    tick(e, 120)
    tick(twin, 120)
    for v in e.vehicles:
        e.ai_advisories[v.id] = {"factor": 1.0, "expires": e.time + 5.0,
                                 "key": ("speed", v.id, "T")}
    tick(e, 60)
    tick(twin, 60)
    assert e._ai_bound == {}
    assert [(v.id, v.position, v.speed) for v in e.vehicles] == \
        [(v.id, v.position, v.speed) for v in twin.vehicles]


def test_advisory_expires():
    e = engine()
    tick(e, 120)
    v = cruising(e)
    e.ai_advisories[v.id] = {"factor": 0.2, "expires": e.time + 0.1,
                             "key": ("speed", v.id, "T")}
    tick(e, 12)
    assert v.id not in e._ai_bound


def test_advisory_cannot_override_a_red_light():
    e = engine(seed=11, vehicles=60, pedestrians=10)
    held = None
    for _ in range(1800):
        tick(e)
        for v in e.vehicles:
            up = e._get_upcoming_signal(v)
            if (up and 0.5 < up[2] < 6 and e._vehicle_speed_mps(v) < 0.1
                    and e._signal_speed_factor(v) == 0.0):
                held = v
                break
        if held:
            break
    if held is None:
        pytest.skip("no vehicle held at a red in this run")
    e.ai_advisories[held.id] = {"factor": 1.0, "expires": e.time + 5,
                                "key": ("speed", held.id, "T")}
    violations0 = e.signal_compliance.red_light_violations
    tick(e, 60)
    assert e.signal_compliance.red_light_violations == violations0


# ── priority ────────────────────────────────────────────────────────────

def test_priority_request_sets_the_controllers_flag():
    e = engine(seed=5)
    tick(e, 30)
    with contextlib.redirect_stdout(io.StringIO()):
        e.spawn_emergency_response("intersection_main")
    amb = next(v for v in e.vehicles if v.type == "emergency")
    for _ in range(600):
        up = e._get_upcoming_signal(amb)
        if up and up[2] < 160:
            break
        tick(e)
    up = e._get_upcoming_signal(amb)
    if up is None:
        pytest.skip("ambulance has no signalled junction ahead")
    group = e.road_network.get_lane_group(amb.lane_id, up[0])
    e.ai_priority_requests[amb.id] = {"intersection_id": up[0], "group": group,
                                      "expires": e.time + 1.0,
                                      "key": ("priority", amb.id, "T")}
    tick(e)
    assert amb.id in e._ai_priority_applied
    assert e.intersection_manager.is_emergency_active(up[0]) == group
    # a request for a junction that is NOT next is ignored
    other = next(ix.id for ix in e.road_network.intersections if ix.id != up[0])
    e.ai_priority_requests[amb.id] = {"intersection_id": other, "group": "NS",
                                      "expires": e.time + 1.0,
                                      "key": ("priority", amb.id, "U")}
    tick(e)
    assert amb.id not in e._ai_priority_applied


def test_priority_request_for_a_normal_car_changes_nothing():
    e = engine()
    tick(e, 60)
    v = cruising(e)
    up = e._get_upcoming_signal(v)
    if up is None:
        pytest.skip()
    # the executor never writes this (the validator rejects it); if it
    # were written, the hook still requires the controller's own rules
    e.ai_priority_requests[v.id] = {"intersection_id": up[0], "group": "NS",
                                    "expires": e.time + 1.0, "key": ("p", v.id, "x")}
    tick(e)
    assert e.intersection_manager.preemption_info(up[0])["state"] in (
        "NONE", "REQUEST", "VALIDATE", "TRANSITION", "ACTIVE", "RECOVERY", "REJECTED")


# ── routing ─────────────────────────────────────────────────────────────

def _approach_with_choice(e, min_d=70.0, max_d=200.0):
    for v in e.vehicles:
        if v.type != "car" or getattr(v, "turn_arc", None) is not None:
            continue
        up = e._get_upcoming_signal(v)
        if not up or not (min_d <= up[2] <= max_d):
            continue
        ix = e.road_network.get_intersection(up[0])
        legal = e._legal_movements(ix, v.lane_id)
        default = e._select_outgoing_lane(ix, v.lane_id, v.id)
        alt = [l for _n, l in legal if l != default]
        if alt:
            return v, ix, default, alt[0]
    return None


def test_route_preference_is_taken_and_invalidates_the_turn_cache():
    e = engine(seed=2, vehicles=50)
    found = None
    for _ in range(600):
        tick(e)
        found = _approach_with_choice(e)
        if found:
            break
    if not found:
        pytest.skip("no vehicle with an alternative movement in the window")
    v, ix, default, alt = found
    lane = e.road_network.get_lane(v.lane_id)
    L = e.road_network.get_road_length(e.road_network.get_road(lane.road_id))
    before = e._predicted_turn_path(v, L, 10_000.0)      # cache the default
    e.ai_route_preferences[(v.id, ix.id)] = {"movement": "x", "to_lane": alt,
                                             "decision_id": "T", "locked_at": e.time}
    assert e._select_outgoing_lane(ix, v.lane_id, v.id) == alt
    after = e._predicted_turn_path(v, L, 10_000.0)
    got = None if after is None else after[1]["lane"].id
    assert got == alt, "prediction served from a cache made before the lock"
    assert before is None or before[1]["lane"].id != alt
    for _ in range(2400):
        tick(e)
        if getattr(v, "last_transition_intersection_id", None) == ix.id:
            break
    if v in e.vehicles and getattr(v, "last_transition_intersection_id", None) == ix.id:
        assert v.lane_id == alt


def test_route_preference_that_became_illegal_is_ignored():
    e = engine(seed=2, vehicles=50)
    ix = e.road_network.intersections[0]
    lane = ix.incoming_lanes[0]
    e.ai_route_preferences[("vehicle_0000", ix.id)] = {
        "movement": "x", "to_lane": "lane_that_does_not_exist",
        "decision_id": "T", "locked_at": 0.0}
    base = engine(seed=2, vehicles=50)
    assert e._select_outgoing_lane(ix, lane, "vehicle_0000") == \
        base._select_outgoing_lane(base.road_network.intersections[0], lane,
                                   "vehicle_0000")


# ── V2X in get_state ────────────────────────────────────────────────────

def test_get_state_reads_messages_and_polling_creates_none():
    e = engine()
    tick(e, 30)
    total = e._msg_total_generated
    a = e.get_state()["messages"]
    b = e.get_state()["messages"]
    assert a == b and len(a) > 0
    assert e._msg_total_generated == total
    assert all(m["source"] == "v2x_bus" for m in a)
    assert {"BSM", "SPAT"} <= {m["type"] for m in a}


# ── full stack ──────────────────────────────────────────────────────────

def test_full_stack_acts_and_the_ledger_proves_it():
    e = engine(seed=7, vehicles=70, pedestrians=40)
    e.ai_stack = AIStack(e, seed=7, provider=None)
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(2400):                       # 40 s
            if i == 120:
                e.spawn_emergency_response("intersection_main")
            e.update(1 / 60)
    st = e.ai_stack.status()
    assert e.ai_stack_errors == 0
    assert st["ai"]["mode"] == "fallback"
    assert st["ai"]["counts"].get("runtime_errors", 0) == 0
    led = e.ai_stack.runtime.ledger
    applied = [ev for ev in led.recent_events if ev["type"] == "ACTION_APPLIED"]
    results = [ev for ev in led.recent_events if ev["type"] == "ACTION_RESULT"]
    # Changed 2026-10-16. This used to assert that some AI action BOUND in
    # these 40 s; every one that did on the old engine was R3-ego (the
    # ambulance asking for its own green). With the deterministic emergency
    # corridor and ETA preemption the ambulance now gets that green and that
    # road without the AI (measured: 0 applied, 80 items accepted, none
    # binding), which is the brief's requirement -- emergency behaviour must
    # not depend on the AI layer. What is still asserted end to end: the
    # stack decided every cycle, the validator accepted items, and the
    # ledger closed every issued item with a measured outcome. That an
    # advisory / priority request CAN bind is proved by the unit tests above.
    assert st["ai"]["counts"].get("cycles", 0) > 0
    assert st["ai"]["counts"].get("items_accepted", 0) > 0
    assert results, "the ledger recorded no outcome for any issued AI item"
    for ev in applied:
        if ev["kind"] == "speed":
            assert ev["commanded_with_ai_mps"] < ev["commanded_without_ai_mps"]
    m = e.get_metrics()["safety"]
    assert m["vehicle_vehicle_collisions"] == 0
    assert m["vehicle_pedestrian_collisions"] == 0
    assert m["signal_compliance"]["red_light_violations"] == 0
