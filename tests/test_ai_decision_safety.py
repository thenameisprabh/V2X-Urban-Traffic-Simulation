"""
Phase 3A: the AI decision schema, the deterministic safety validator, and
the deterministic FALLBACK policy.
"""

import contextlib
import copy
import io
import json
import random
from pathlib import Path

import pytest

from src.ai.context_builder import context_hash
from src.ai.decision_schema import (AIDecision, DecisionParseError,
                                    decision_json_schema, parse_decision)
from src.ai.fallback_policy import FallbackPolicy, comfortable_speed
from src.road_network import RoadNetwork
from src.safety.ai_validator import (ACCEPTED, DECISION_MAX_AGE_S,
                                     HOLD_BUDGET_S, MIN_AI_SPEED_FACTOR,
                                     MODIFIED, REJECTED, AIDecisionValidator,
                                     HoldBudget)
from src.simulation_engine import SimulationEngine

MAP_PATH = Path(__file__).resolve().parents[1] / "data" / "maps" / "keskustori.json"


# ── fixtures ────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def engine():
    random.seed(21)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json(str(MAP_PATH))
        e = SimulationEngine(rn)
        e.spawn_agents({"vehicles": 40, "pedestrians": 10})
        for _ in range(120):
            e.update(1 / 60)
    return e


def free_vehicle(engine):
    """A car that is not clearing any conflict zone right now."""
    v = AIDecisionValidator()
    for veh in engine.vehicles:
        if veh.type == "car" and v._in_conflict_zone(engine, veh) is None \
                and engine._vehicle_speed_mps(veh) > 2.0:
            return veh
    pytest.skip("no free-running car in this scene")


def make_ctx(engine, controllable, objects=(), conflicts=(), emergency=(),
             signals=(), ego=None, t=None, queues=(), map_ix="intersection_main"):
    ctx = {"schema": "keskustori.ai_context.v1",
           "scope": {"kind": "junction", "id": map_ix, "centre": [200, 200]},
           "time": {"sim_time_s": engine.time if t is None else t,
                    "tick": engine.tick},
           "objects": list(objects), "conflicts": list(conflicts),
           "emergency": list(emergency), "signals": list(signals),
           "queues": list(queues), "ego": ego,
           "map": {"intersection_id": map_ix, "legal_movements": []},
           "v2x": {"ica": []},
           "controllable_vehicles": sorted(controllable)}
    ctx["context_hash"] = context_hash(ctx)
    return ctx


def veh_obj(vid, pos=(0.0, 0.0), speed=10.0, **map_):
    return {"id": vid, "class": "VEHICLE", "sources": ["lidar", "v2x"],
            "v2x_sender_id": vid, "position": list(pos), "speed_mps": speed,
            "velocity": [speed, 0.0], "map": dict(map_)}


def decision(ctx, **kw):
    body = {"context_hash": ctx["context_hash"], "actions": [],
            "route_preferences": [], "priority_requests": [], "hazards": [],
            "explanation": "test"}
    body.update(kw)
    return parse_decision(body)


def speed_action(vid, target=3.0, duration=1.5, evidence=None, typ="REDUCE_SPEED",
                 target_object=None):
    return {"type": typ, "vehicle_id": vid, "target_speed_mps": target,
            "duration_s": duration, "confidence": 0.9,
            "target_object": target_object, "reason": "test",
            "evidence": evidence if evidence is not None else [vid]}


# ── schema ──────────────────────────────────────────────────────────────

VALID = {"context_hash": "a" * 64,
         "actions": [speed_action("vehicle_0011")],
         "route_preferences": [], "priority_requests": [], "hazards": [],
         "explanation": "ok"}


def test_valid_decision_parses():
    d = parse_decision(json.dumps(VALID))
    assert isinstance(d, AIDecision)
    assert d.actions[0].vehicle_id == "vehicle_0011"


@pytest.mark.parametrize("mutate, where", [
    (lambda d: d["actions"][0].update(type="ACCELERATE"), "actions.0.type"),
    (lambda d: d["actions"][0].update(confidence=1.2), "actions.0.confidence"),
    (lambda d: d["actions"][0].update(confidence=-0.1), "actions.0.confidence"),
    (lambda d: d["actions"][0].pop("confidence"), "actions.0.confidence"),
    (lambda d: d["actions"][0].update(vehicle_id="v; drop"), "actions.0.vehicle_id"),
    (lambda d: d["actions"][0].update(target_speed_mps=-1), "actions.0.target_speed_mps"),
    (lambda d: d["actions"][0].update(target_speed_mps=90), "actions.0.target_speed_mps"),
    (lambda d: d["actions"][0].update(duration_s=0), "actions.0.duration_s"),
    (lambda d: d["actions"][0].update(duration_s=60), "actions.0.duration_s"),
    (lambda d: d.pop("explanation"), "explanation"),
    (lambda d: d.update(context_hash="nope"), "context_hash"),
    (lambda d: d.update(set_signal="GREEN"), "set_signal"),
    (lambda d: d["actions"][0].update(position=[0, 0]), "actions.0.position"),
])
def test_malformed_decisions_are_rejected(mutate, where):
    bad = copy.deepcopy(VALID)
    mutate(bad)
    with pytest.raises(DecisionParseError) as err:
        parse_decision(bad)
    assert where in str(err.value)


def test_non_json_is_rejected():
    with pytest.raises(DecisionParseError):
        parse_decision("Sure! Slow down vehicle 11.")


def test_schema_is_closed_and_fully_required():
    s = decision_json_schema()

    def walk(n):
        if isinstance(n, dict):
            if n.get("type") == "object" and "properties" in n:
                assert n["additionalProperties"] is False
                assert sorted(n["required"]) == sorted(n["properties"])
            for v in n.values():
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)
    walk(s)
    assert "$defs" not in json.dumps(s)


# ── validator: speed ────────────────────────────────────────────────────

def test_accepts_a_safe_advisory(engine):
    v = free_vehicle(engine)
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
    rep = AIDecisionValidator().validate(
        decision(ctx, actions=[speed_action(v.id, target=1.5)]), ctx, engine,
        engine.time)
    item = rep.items[0]
    assert item.status in (ACCEPTED, MODIFIED), item.reasons
    assert item.applied["factor"] <= 1.0
    assert item.applied["expires_sim_time"] == pytest.approx(engine.time + 1.5, abs=1e-3)


def test_ai_can_never_raise_speed(engine):
    v = free_vehicle(engine)
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
    rep = AIDecisionValidator().validate(
        decision(ctx, actions=[speed_action(v.id, target=39.0)]), ctx, engine,
        engine.time)
    item = rep.items[0]
    assert item.applied["factor"] <= 1.0
    assert item.applied["binding"] is False
    assert any("cannot raise speed" in r for r in item.reasons)


def test_target_below_floor_is_modified_not_a_stop(engine):
    v = free_vehicle(engine)
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
    rep = AIDecisionValidator().validate(
        decision(ctx, actions=[speed_action(v.id, target=0.0)]), ctx, engine,
        engine.time)
    item = rep.items[0]
    assert item.status == MODIFIED
    assert item.applied["factor"] == pytest.approx(MIN_AI_SPEED_FACTOR, abs=1e-3)
    assert item.applied["target_speed_mps"] > 0


@pytest.mark.parametrize("case", ["unknown_vehicle", "not_controllable",
                                  "evidence_missing", "evidence_invented",
                                  "target_invented"])
def test_rejects_unsafe_or_unsupported_advisories(engine, case):
    v = free_vehicle(engine)
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
    act = speed_action(v.id)
    if case == "unknown_vehicle":
        act = speed_action("vehicle_9999", evidence=[v.id])
        ctx = make_ctx(engine, [v.id, "vehicle_9999"], objects=[veh_obj(v.id)])
    elif case == "not_controllable":
        ctx = make_ctx(engine, [], objects=[veh_obj(v.id)])
    elif case == "evidence_missing":
        act = speed_action(v.id, evidence=[])
    elif case == "evidence_invented":
        act = speed_action(v.id, evidence=[v.id, "ped_ghost"])
    elif case == "target_invented":
        act = speed_action(v.id, target_object="ped_ghost")
    rep = AIDecisionValidator().validate(decision(ctx, actions=[act]), ctx,
                                         engine, engine.time)
    assert rep.items[0].status == REJECTED
    assert rep.items[0].applied is None


def test_stale_and_mismatched_decisions_are_rejected(engine):
    v = free_vehicle(engine)
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
    d = decision(ctx, actions=[speed_action(v.id)])
    stale = AIDecisionValidator().validate(d, ctx, engine,
                                           engine.time + DECISION_MAX_AGE_S + 0.1)
    assert stale.decision_status == REJECTED
    assert "stale" in stale.reasons[0]
    other = make_ctx(engine, [v.id], objects=[veh_obj(v.id, speed=9.0)])
    mismatch = AIDecisionValidator().validate(d, other, engine, engine.time)
    assert mismatch.decision_status == REJECTED
    assert "mismatch" in mismatch.reasons[0]


def test_context_ahead_of_the_engine_clock_is_rejected(engine):
    # Only possible after engine.clear() reset the clock under a pending
    # request; age < 0 must not count as fresh.
    v = free_vehicle(engine)
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)], t=engine.time + 300.0)
    rep = AIDecisionValidator().validate(decision(ctx, actions=[speed_action(v.id)]),
                                         ctx, engine, engine.time)
    assert rep.decision_status == REJECTED
    assert "ahead of the engine clock" in rep.reasons[0]


def test_expired_action_is_rejected(engine):
    v = free_vehicle(engine)
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)], t=engine.time - 0.9)
    rep = AIDecisionValidator().validate(
        decision(ctx, actions=[speed_action(v.id, duration=0.5)]), ctx, engine,
        engine.time)
    assert rep.items[0].status == REJECTED
    assert rep.items[0].checks["not_expired"] is False


def test_vehicle_clearing_a_conflict_zone_is_not_slowed(engine):
    v = free_vehicle(engine)
    saved = v.turn_arc
    v.turn_arc = {"fake": True}
    try:
        ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
        rep = AIDecisionValidator().validate(
            decision(ctx, actions=[speed_action(v.id)]), ctx, engine, engine.time)
    finally:
        v.turn_arc = saved
    assert rep.items[0].status == REJECTED
    assert rep.items[0].checks["not_clearing_conflict_zone"] is False


def test_emergency_vehicle_is_not_slowed_from_a_junction_scope(engine):
    v = free_vehicle(engine)
    saved = v.type
    v.type = "emergency"
    try:
        ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
        rep = AIDecisionValidator().validate(
            decision(ctx, actions=[speed_action(v.id)]), ctx, engine, engine.time)
    finally:
        v.type = saved
    assert rep.items[0].status == REJECTED


def test_duplicate_advisories_for_one_vehicle(engine):
    v = free_vehicle(engine)
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
    rep = AIDecisionValidator().validate(
        decision(ctx, actions=[speed_action(v.id, 3.0), speed_action(v.id, 2.0)]),
        ctx, engine, engine.time)
    assert [i.status for i in rep.items][1] == REJECTED


def test_hold_budget_bounds_repeated_ai_holds(engine):
    v = free_vehicle(engine)
    budget = HoldBudget()
    val = AIDecisionValidator(budget)
    now = engine.time
    budget.record(v.id, now - HOLD_BUDGET_S, now)       # budget already spent
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
    rep = val.validate(decision(ctx, actions=[speed_action(v.id, target=0.5)]),
                       ctx, engine, now)
    assert rep.items[0].status == REJECTED
    assert rep.items[0].checks["hold_budget"] is False
    # a gentle, non-hold advisory is still allowed
    free = val._free_speed_mps(engine, v)
    rep2 = val.validate(decision(ctx, actions=[speed_action(v.id, target=0.8 * free)]),
                        ctx, engine, now)
    assert rep2.items[0].status == ACCEPTED


def test_hold_budget_accounting():
    b = HoldBudget()
    b.record("v", 0.0, 3.0)
    b.record("v", 2.0, 5.0)          # merges
    assert b.used("v", 5.0) == pytest.approx(5.0)
    assert b.used("v", 23.0) == pytest.approx(2.0)
    assert b.used("v", 40.0) == 0.0


# ── validator: route and priority ───────────────────────────────────────

def test_route_preference_needs_the_engines_legality_source(engine):
    v = free_vehicle(engine)
    up = engine._get_upcoming_signal(v)
    if up is None:
        pytest.skip("vehicle has no upcoming junction")
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
    rep = AIDecisionValidator().validate(decision(ctx, route_preferences=[{
        "vehicle_id": v.id, "intersection_id": up[0], "movement": "left",
        "confidence": 0.8, "reason": "r", "evidence": [v.id]}]), ctx, engine,
        engine.time)
    item = rep.items[0]
    assert item.status == REJECTED           # never accepted unverified
    assert item.applied is None


def test_route_to_a_junction_that_is_not_next_is_rejected(engine):
    v = free_vehicle(engine)
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
    up = engine._get_upcoming_signal(v)
    wrong = next(ix.id for ix in engine.road_network.intersections
                 if up is None or ix.id != up[0])
    rep = AIDecisionValidator().validate(decision(ctx, route_preferences=[{
        "vehicle_id": v.id, "intersection_id": wrong, "movement": "straight",
        "confidence": 0.8, "reason": "r", "evidence": [v.id]}]), ctx, engine,
        engine.time)
    assert rep.items[0].status == REJECTED
    assert rep.items[0].checks["junction_is_next"] is False


def test_priority_only_for_an_emergency_vehicle_on_mission(engine):
    v = free_vehicle(engine)
    up = engine._get_upcoming_signal(v)
    ix = up[0] if up else "intersection_main"
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
    rep = AIDecisionValidator().validate(decision(ctx, priority_requests=[{
        "emergency_vehicle_id": v.id, "intersection_id": ix, "duration_s": 1.5,
        "confidence": 0.9, "reason": "r", "evidence": [v.id]}]), ctx, engine,
        engine.time)
    assert rep.items[0].status == REJECTED
    assert rep.items[0].checks["is_emergency"] is False


def test_hazard_citing_unknown_objects_is_rejected(engine):
    v = free_vehicle(engine)
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
    rep = AIDecisionValidator().validate(decision(ctx, hazards=[{
        "type": "pedestrian_conflict", "object_ids": ["ped_ghost"],
        "vehicle_id": None, "time_to_conflict_s": 1.0, "confidence": 0.9,
        "description": "d"}]), ctx, engine, engine.time)
    assert rep.items[0].status == REJECTED


@pytest.mark.parametrize("with_action", [False, True])
def test_stale_or_mismatched_decision_with_hazards_is_rejected(engine, with_action):
    # A hazard is informational, but a late answer is still a late answer:
    # it must not turn a stale/mismatched decision into an ACCEPTED/PARTIAL
    # one (that would count it as a model decision in force, release pass
    # 2026-10-06: live Nemotron answers 12-169 s late were counted as "llm").
    v = free_vehicle(engine)
    ctx = make_ctx(engine, [v.id], objects=[veh_obj(v.id)])
    hz = {"type": "pedestrian_conflict", "object_ids": [v.id],
          "vehicle_id": None, "time_to_conflict_s": 1.0, "confidence": 0.9,
          "description": "d"}
    d = decision(ctx, hazards=[hz],
                 actions=[speed_action(v.id)] if with_action else [])
    fresh = AIDecisionValidator().validate(d, ctx, engine, engine.time)
    assert fresh.decision_status != REJECTED
    late = AIDecisionValidator().validate(d, ctx, engine, engine.time + 60.0)
    assert late.decision_status == REJECTED
    assert all(i.status == REJECTED for i in late.items)
    other = make_ctx(engine, [v.id], objects=[veh_obj(v.id, speed=9.0)])
    mismatch = AIDecisionValidator().validate(d, other, engine, engine.time)
    assert mismatch.decision_status == REJECTED


# ── fallback policy ─────────────────────────────────────────────────────

def test_fallback_is_labelled_and_schema_valid(engine):
    ctx = make_ctx(engine, [])
    out = FallbackPolicy().decide(ctx)
    d = parse_decision(out)
    assert d.explanation.startswith("FALLBACK")
    assert FallbackPolicy.kind == "fallback"


def test_fallback_is_a_pure_function_of_the_context(engine):
    v = free_vehicle(engine)
    ctx = make_ctx(engine, [v.id], objects=[
        veh_obj(v.id, (190.0, 200.0), 10.0),
        {"id": "trk_1", "class": "PEDESTRIAN", "sources": ["lidar"],
         "position": [200.0, 205.0], "speed_mps": 1.2, "velocity": [0, -1.2]}],
        conflicts=[{"a": v.id, "b": "trk_1", "kind": "vehicle_pedestrian",
                    "time_to_conflict_s": 1.5, "min_distance_m": 0.8,
                    "time_of_min_s": 1.6, "probability": 0.7,
                    "point": [201.0, 200.0], "threshold_m": 2.5}])
    a = FallbackPolicy().decide(copy.deepcopy(ctx))
    b = FallbackPolicy().decide(copy.deepcopy(ctx))
    assert a == b
    act = a["actions"][0]
    assert act["type"] == "YIELD_TO_PEDESTRIAN"
    assert act["target_speed_mps"] == pytest.approx(
        comfortable_speed(11.0, 4.0), abs=0.01)
    assert act["confidence"] == 0.7                 # = conflict probability
    assert set(act["evidence"]) >= {v.id, "trk_1"}
    rep = AIDecisionValidator().validate(parse_decision(a), ctx, engine, engine.time)
    assert rep.items[0].status in (ACCEPTED, MODIFIED), rep.items[0].reasons


def test_fallback_prepares_for_red_from_spat(engine):
    ctx = make_ctx(engine, ["car_a"], objects=[veh_obj(
        "car_a", (0, 0), 12.0, distance_to_stop_line_m=20.0,
        approach_group="NS", next_stop_intersection_id="intersection_main")],
        signals=[{"intersection_id": "intersection_main", "ns": "RED",
                  "ew": "GREEN", "time_to_change_s": 10.0, "age_s": 0.05}])
    out = FallbackPolicy().decide(ctx)
    assert out["actions"][0]["type"] == "PREPARE_FOR_RED"
    assert out["actions"][0]["target_speed_mps"] == pytest.approx(
        comfortable_speed(20.0, 1.5), abs=0.01)
    # far enough to stop comfortably from its current speed: no advice yet
    far = copy.deepcopy(ctx)
    far["objects"][0]["map"]["distance_to_stop_line_m"] = 40.0
    assert FallbackPolicy().decide(far)["actions"] == []
    green = copy.deepcopy(ctx)
    green["signals"][0]["ns"] = "GREEN"
    assert FallbackPolicy().decide(green)["actions"] == []


def test_fallback_requests_priority_and_never_slows_vehicles_ahead(engine):
    amb = {"vehicle_id": "amb", "intended_intersection": "intersection_main",
           "approach_group": "EW", "eta_to_scope_s": 6.0,
           "distance_to_stop_line_m": 70.0, "priority_state": "EMERGENCY_PRIORITY",
           "age_s": 0.05}
    ahead = veh_obj("ahead", (150, 200), 8.0, distance_to_stop_line_m=30.0,
                    approach_group="EW", next_stop_intersection_id="intersection_main")
    cross = veh_obj("cross", (200, 160), 10.0, distance_to_stop_line_m=15.0,
                    approach_group="NS", next_stop_intersection_id="intersection_main")
    ctx = make_ctx(engine, ["ahead", "cross"], objects=[ahead, cross],
                   emergency=[amb],
                   signals=[{"intersection_id": "intersection_main", "ns": "GREEN",
                             "ew": "RED", "time_to_change_s": 12.0, "age_s": 0.05}])
    out = FallbackPolicy().decide(ctx)
    assert [p["emergency_vehicle_id"] for p in out["priority_requests"]] == ["amb"]
    slowed = {a["vehicle_id"] for a in out["actions"]}
    assert "ahead" not in slowed
    assert "cross" in slowed
    assert any(h["type"] == "emergency_approach" for h in out["hazards"])
