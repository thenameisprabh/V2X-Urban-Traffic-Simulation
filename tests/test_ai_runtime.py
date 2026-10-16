"""
Phase 3C: the AI runtime -- cadence, sync/async/replay modes, failure
handling, staleness, and replay reproducibility. Uses a DryRunExecutor so
nothing is applied to the engine (that is Phase 4).

MockProvider is used ONLY here, as a stand-in model; it reports mode
"test", never "live".
"""

import contextlib
import io
import json
import random
import threading
from pathlib import Path

import pytest

from src.ai.fallback_policy import FallbackPolicy
from src.ai.provider import MockProvider, NullProvider
from src.ai.runtime import AIRuntime, DryRunExecutor, ReplayLog
from src.perception import KESKUSTORI_RSU_POSITION, PerceptionSystem
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
from src.v2x_bus import V2XMessageBus

MAP_PATH = Path(__file__).resolve().parents[1] / "data" / "maps" / "keskustori.json"


def stack(seed=7, vehicles=50, pedestrians=25):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json(str(MAP_PATH))
        e = SimulationEngine(rn)
        e.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
    ps = PerceptionSystem(seed=seed, road_network=rn)
    bus = V2XMessageBus(seed=seed,
                        fixed_receivers={"rsu_keskustori": KESKUSTORI_RSU_POSITION})
    return e, ps, bus


def run(e, ps, bus, rt, ticks, dispatch_at=None, hook=None):
    out = []
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(ticks):
            e.update(1 / 60)
            if dispatch_at is not None and i == dispatch_at:
                e.spawn_emergency_response("intersection_main")
            bus.step(e)
            ps.step(e)
            out += rt.step(e, ps, bus)
            if hook:
                hook(i)
    return out


def fallback_as_model(user_prompt):
    """A deterministic stand-in model: answers what the fallback would."""
    ctx = json.loads(user_prompt.split("\n", 1)[1])
    d = FallbackPolicy().decide(ctx)
    d["explanation"] = "stand-in model"
    return d


def test_fallback_mode_runs_at_cadence_and_is_labelled():
    e, ps, bus = stack()
    rt = AIRuntime(e.road_network, provider=NullProvider(), cadence_hz=2.0)
    recs = run(e, ps, bus, rt, 240)
    st = rt.status()
    assert st["mode"] == "fallback"
    assert st["provider_available"] is False
    assert st["connected"] is None
    junction = [r for r in recs if r.scope.startswith("junction:")]
    route = [r for r in recs if r.scope.startswith("route:")]
    assert 8 <= len(junction) <= 9                    # 2 Hz over 4 s
    assert len({r.scope for r in route}) == len(route)   # one per vehicle/junction
    assert st["counts"]["cycles"] == len(recs)
    assert all(r.source == "fallback" for r in recs)
    assert st["counts"]["fallback_decisions"] == st["counts"]["cycles"]
    # containment must not hide a real bug: the pipeline itself raised nothing
    assert st["counts"].get("runtime_errors", 0) == 0, st["last_error"]


def test_sync_mode_uses_the_model_and_records_latency():
    e, ps, bus = stack()
    mock = MockProvider(response=fallback_as_model)
    rt = AIRuntime(e.road_network, provider=mock, mode="sync", cadence_hz=2.0)
    recs = run(e, ps, bus, rt, 120)
    st = rt.status()
    assert st["mode"] == "test"                       # never "live"
    assert all(r.source == "test" for r in recs)
    # a stand-in provider is never labelled as an LLM
    assert all(r.decision_source == "test" for r in recs)
    assert st["counts"]["llm_success"] == st["counts"]["cycles"] > 0
    assert st["latency_ms"]["n"] == st["counts"]["cycles"]
    assert st["counts"].get("runtime_errors", 0) == 0, st["last_error"]
    kinds = [ev["type"] for ev in recs[0].events]
    assert kinds[:4] == ["AI_PERCEPTION", "AI_PREDICTION", "AI_DECISION",
                         "SAFETY_VALIDATION"]


@pytest.mark.parametrize("provider, counter", [
    (MockProvider(error="connection reset"), "llm_provider_error"),
    (MockProvider(response="Sure! Slow down vehicle 11."), "malformed"),
    (MockProvider(response=fallback_as_model, delay_s=0.3), "llm_timeout"),
])
def test_failures_fall_back_and_the_simulation_continues(provider, counter):
    e, ps, bus = stack(vehicles=30, pedestrians=10)
    rt = AIRuntime(e.road_network, provider=provider, mode="sync",
                   cadence_hz=2.0, timeout_s=0.1)
    tick0 = e.tick
    recs = run(e, ps, bus, rt, 70)
    assert e.tick == tick0 + 70
    st = rt.status()
    assert st["counts"][counter] >= 1
    assert st["counts"]["fallback_decisions"] >= 1
    assert any(r.source == "fallback" for r in recs)
    assert st["last_error"] or counter == "malformed"


def test_async_answer_that_arrives_late_is_rejected_as_stale():
    e, ps, bus = stack(seed=3, vehicles=70, pedestrians=30)
    release = threading.Event()

    def slow_model(user_prompt):
        release.wait(10)
        ctx = json.loads(user_prompt.split("\n", 1)[1])
        vid = (ctx["controllable_vehicles"] or [None])[0]
        acts = [] if vid is None else [{
            "type": "REDUCE_SPEED", "vehicle_id": vid, "target_speed_mps": 3.0,
            "duration_s": 1.0, "confidence": 0.9, "target_object": None,
            "reason": "test", "evidence": [vid]}]
        return {"context_hash": ctx["context_hash"], "actions": acts,
                "route_preferences": [], "priority_requests": [], "hazards": [],
                "explanation": "late"}

    rt = AIRuntime(e.road_network, provider=MockProvider(response=slow_model),
                   mode="async", cadence_hz=2.0, timeout_s=30.0)
    # the simulation keeps running while the model "thinks"
    run(e, ps, bus, rt, 120)
    assert "junction:intersection_main" in rt._inflight
    assert rt.status()["queue_depth"] >= 1
    assert rt.status()["counts"]["skipped_busy"] >= 1
    release.set()
    for fut, *_ in list(rt._inflight.values()):
        fut.result(timeout=10)
    recs = run(e, ps, bus, rt, 1)
    rt.shutdown()
    late = [r for r in recs if r.source == "test"
            and r.scope == "junction:intersection_main"]
    assert late, "late answer was not collected"
    v = late[0].validation
    if v["counts"]["REJECTED"]:
        assert "stale" in " ".join(v["reasons"])
    assert all(i["status"] == "REJECTED" for i in v["items"]
               if i["kind"] == "speed")
    assert e.time - late[0].events[0]["sim_time"] > 1.0


def test_replay_reproduces_decisions_exactly(tmp_path):
    log = tmp_path / "replay.jsonl"
    e, ps, bus = stack(seed=11, vehicles=40, pedestrians=20)
    rec_rt = AIRuntime(e.road_network, provider=MockProvider(response=fallback_as_model),
                       mode="sync", replay=ReplayLog(str(log), "record"))
    first = run(e, ps, bus, rec_rt, 300, dispatch_at=30)
    e2, ps2, bus2 = stack(seed=11, vehicles=40, pedestrians=20)
    rep_rt = AIRuntime(e2.road_network, provider=None, mode="replay",
                       replay=ReplayLog(str(log), "replay"))
    second = run(e2, ps2, bus2, rep_rt, 300, dispatch_at=30)
    st = rep_rt.status()
    assert st["mode"] == "replay"
    assert st["counts"].get("replay_misses", 0) == 0
    assert st["counts"]["replay_hits"] == len(second) == len(first) > 0
    assert [(r.tick, r.scope, r.context_hash, r.raw_response) for r in first] == \
        [(r.tick, r.scope, r.context_hash, r.raw_response) for r in second]
    assert all(r.source == "replay:test" for r in second)
    assert all(r.decision_source == "replay" for r in second)
    entry = json.loads(log.read_text().splitlines()[0])
    for field in ("context_hash", "context", "tick", "sim_time", "source",
                  "policy", "call", "response_text", "validation"):
        assert field in entry


def test_unavailable_provider_goes_straight_to_fallback():
    e, ps, bus = stack(vehicles=20, pedestrians=5)
    rt = AIRuntime(e.road_network, provider=MockProvider(fail=True))
    run(e, ps, bus, rt, 40)
    st = rt.status()
    assert st["mode"] == "fallback" and st["provider_available"] is False
    assert st["counts"].get("llm_requests", 0) == 0
    assert st["counts"]["fallback_decisions"] == st["counts"]["cycles"]


def test_runtime_errors_never_reach_the_engine(monkeypatch):
    e, ps, bus = stack(vehicles=20, pedestrians=5)
    rt = AIRuntime(e.road_network, provider=None)
    monkeypatch.setattr(rt.builder, "junction_context",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    run(e, ps, bus, rt, 40)
    assert rt.status()["counts"]["runtime_errors"] >= 1
    assert "RuntimeError" in rt.status()["last_error"]


def test_emergency_vehicle_gets_its_own_scope_and_an_event_trigger():
    e, ps, bus = stack(seed=7, vehicles=50, pedestrians=20)
    rt = AIRuntime(e.road_network, provider=None, cadence_hz=0.5)
    recs = run(e, ps, bus, rt, 360, dispatch_at=60)
    scopes = {r.scope for r in recs}
    assert any(s.startswith("ego:") for s in scopes)
    assert rt.status()["counts"].get("event_triggered_cycles", 0) >= 1


def test_engine_clear_restarts_the_ai_clock():
    # engine.clear() sets time back to 0; the runtime's cadence used to stay
    # due at the OLD time, so no cycle ran until the new clock caught up
    # (release pass 2026-10-06: 60 cycles in 30 s before a clear, 0 after).
    from src.ai.stack import AIStack
    e, _, _ = stack(seed=3, vehicles=30, pedestrians=10)
    e.ai_stack = AIStack(e, seed=0, provider=NullProvider(), mode="sync",
                         cadence_hz=2.0, enabled=True)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(60 * 40):
            e.update(1 / 60)
        e.clear()
        e.spawn_agents({"vehicles": 30, "pedestrians": 10})
        before = e.ai_stack.runtime.metrics["cycles"]
        for _ in range(60 * 10):
            e.update(1 / 60)
    assert e.ai_stack.runtime.metrics["cycles"] - before >= 15


def test_answer_in_flight_across_an_engine_clear_is_discarded():
    e, ps, bus = stack(seed=3, vehicles=70, pedestrians=30)
    release = threading.Event()

    def slow_model(user_prompt):
        release.wait(10)
        return fallback_as_model(user_prompt)

    rt = AIRuntime(e.road_network, provider=MockProvider(response=slow_model),
                   mode="async", cadence_hz=2.0, timeout_s=30.0)
    run(e, ps, bus, rt, 600)                     # 10 s: context time ~10 s
    assert rt._inflight
    pending = [fut for fut, *_ in rt._inflight.values()]
    with contextlib.redirect_stdout(io.StringIO()):
        e.clear()
        e.spawn_agents({"vehicles": 70, "pedestrians": 30})
    rt.reset_clock()                             # what AIStack.reset does
    release.set()
    for fut in pending:
        fut.result(timeout=10)
    recs = run(e, ps, bus, rt, 60)
    rt.shutdown()
    assert rt.metrics["discarded_on_reset"] >= 1
    assert not [r for r in recs if r.source == "test" and r.sim_time < 1.0
                and r.validation and r.validation["decision_status"] != "REJECTED"
                and r.events[0]["sim_time"] > r.sim_time]
