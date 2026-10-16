"""
Live-provider readiness: configuration -> provider -> REAL SDK request ->
structured answer -> validator -> ledger, and every failure category.

No credential exists on the development machine, so no model is called
here. What IS real: the `anthropic` SDK (client construction, request
serialisation, HTTP, response parsing, its exception classes). The far end
is a local HTTP server speaking the Messages API wire format -- a stand-in
for api.anthropic.com, NOT a model; its answers are scripted by each test.
That makes these tests about our wiring, and they are labelled as such.
"""

import contextlib
import io
import json
import random
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from src.ai.fallback_policy import FallbackPolicy
from src.ai.provider import (AIProviderTimeout, AnthropicProvider,
                             NullProvider, get_provider, load_dotenv)
from src.ai.runtime import AIRuntime
from src.perception import KESKUSTORI_RSU_POSITION, PerceptionSystem
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
from src.v2x_bus import V2XMessageBus

MAP_PATH = Path(__file__).resolve().parents[1] / "data" / "maps" / "keskustori.json"
SECRET = "sk-ant-test-DO-NOT-LEAK-7f3a9c"
AI_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY",
          "OPENAI_BASE_URL", "KESKUSTORI_AI_PROVIDER", "KESKUSTORI_AI_MODEL",
          "MODEL", "ANTHROPIC_BASE_URL", "KESKUSTORI_AI_EFFORT")


@pytest.fixture
def clean_env(monkeypatch):
    """No AI variables; anything load_dotenv sets is removed afterwards."""
    for k in AI_ENV:
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    monkeypatch.setattr(AnthropicProvider, "_find_credential",
                        lambda self: "ANTHROPIC_API_KEY" if self._api_key else None)
    return monkeypatch


# ── a Messages-API-shaped HTTP endpoint on 127.0.0.1 ────────────────────
class StubMessagesAPI:
    """Speaks POST /v1/messages. `answer(user_prompt) -> dict` for 200s;
    `status`/`error_type` for error responses; `delay_s` before replying;
    `raw_text` to return a non-JSON body inside a valid Message."""

    def __init__(self, answer=None, status=200, error_type=None, delay_s=0.0,
                 raw_text=None, model="claude-opus-5"):
        self.answer, self.status, self.error_type = answer, status, error_type
        self.delay_s, self.raw_text, self.model = delay_s, raw_text, model
        self.requests = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                stub.requests.append({
                    "path": self.path, "body": body,
                    "has_api_key": bool(self.headers.get("x-api-key")),
                    "beta": self.headers.get("anthropic-beta")})
                n = len(stub.requests)
                if stub.delay_s:
                    time.sleep(stub.delay_s)
                if stub.status != 200:
                    payload = {"type": "error", "error": {
                        "type": stub.error_type, "message": "scripted error"},
                        "request_id": f"req_err_{n}"}
                else:
                    text = stub.raw_text if stub.raw_text is not None else json.dumps(
                        stub.answer(body["messages"][0]["content"]))
                    payload = {"id": f"msg_{n}", "type": "message", "role": "assistant",
                               "model": stub.model,
                               "content": [{"type": "text", "text": text}],
                               "stop_reason": "end_turn", "stop_sequence": None,
                               "usage": {"input_tokens": 1000 + n, "output_tokens": 50}}
                data = json.dumps(payload).encode()
                try:
                    self.send_response(stub.status)
                    self.send_header("content-type", "application/json")
                    self.send_header("request-id", f"req_stub_{n}")
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (ConnectionError, OSError):
                    pass                      # client gave up (timeout test)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def fallback_answer(user_prompt):
    """Scripted structured answer: what the deterministic rules would say,
    re-labelled. The stand-in server needs SOME schema-valid content."""
    ctx = json.loads(user_prompt.split("\n", 1)[1])
    d = FallbackPolicy().decide(ctx)
    d["explanation"] = "scripted by the test HTTP endpoint"
    return d


# ── simulation helpers (same as tests/test_ai_runtime.py) ───────────────
def stack(seed=7, vehicles=40, pedestrians=15):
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


def run(e, ps, bus, rt, ticks, dispatch_at=None):
    out = []
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(ticks):
            e.update(1 / 60)
            if dispatch_at is not None and i == dispatch_at:
                e.spawn_emergency_response("intersection_main")
            bus.step(e)
            ps.step(e)
            out += rt.step(e, ps, bus)
    return out


def assert_no_secret(*objs):
    for o in objs:
        assert SECRET not in json.dumps(o, default=str)
        assert "DO-NOT-LEAK" not in json.dumps(o, default=str)


# ── configuration ────────────────────────────────────────────────────────
def test_env_file_is_detected_and_selects_anthropic(clean_env, tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"# comment\nANTHROPIC_API_KEY={SECRET}\n"
                   "KESKUSTORI_AI_MODEL=claude-opus-5\n", encoding="utf-8")
    assert load_dotenv(env) == ["ANTHROPIC_API_KEY", "KESKUSTORI_AI_MODEL"]
    p = get_provider()
    assert isinstance(p, AnthropicProvider)
    d = p.describe()
    assert d["available"] is True and d["credential_source"] == "ANTHROPIC_API_KEY"
    assert d["model"] == "claude-opus-5" and d["mode"] == "live"
    assert d["calls"]["requests"] == 0          # configured is not called
    assert_no_secret(d)


def test_no_credential_says_why_and_decisions_are_fallback(clean_env):
    p = get_provider()
    assert isinstance(p, NullProvider)
    assert "ANTHROPIC_API_KEY" in p.unavailable_reason()
    e, ps, bus = stack(vehicles=20, pedestrians=5)
    rt = AIRuntime(e.road_network, provider=p)
    recs = run(e, ps, bus, rt, 60)
    st = rt.status()
    assert st["mode"] == "fallback" and st["provider_state"] == "not_configured"
    assert st["fallback_active"] is True and st["connected"] is None
    assert "ANTHROPIC_API_KEY" in st["unavailable_reason"]
    assert recs and all(r.decision_source == "fallback" for r in recs)
    assert all("ANTHROPIC_API_KEY" in r.fallback_reason for r in recs)
    assert st["decision_sources"] == {"fallback": len(recs)}


def test_configured_but_unavailable_is_not_reported_as_none(clean_env):
    clean_env.setenv("KESKUSTORI_AI_PROVIDER", "anthropic")
    p = get_provider()
    assert isinstance(p, AnthropicProvider) and not p.is_available()
    e, ps, bus = stack(vehicles=20, pedestrians=5)
    rt = AIRuntime(e.road_network, provider=p)
    run(e, ps, bus, rt, 40)
    st = rt.status()
    assert st["provider"] == "anthropic" and st["model"] == "claude-opus-5"
    assert st["provider_state"] == "configured_unavailable"
    assert st["connected"] is False and st["fallback_active"] is True
    assert "no Anthropic credential" in st["unavailable_reason"]
    assert st["provider_calls"]["requests"] == 0


# ── the live path through the real SDK ───────────────────────────────────
def test_configured_provider_is_really_called_and_decisions_are_llm(clean_env):
    """Fails if a provider is configured and available but the runtime
    never sends it a request (the 440-decisions-all-fallback symptom)."""
    stub = StubMessagesAPI(answer=fallback_answer)
    try:
        p = AnthropicProvider(api_key=SECRET, base_url=stub.url)
        e, ps, bus = stack()
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=5.0)
        recs = run(e, ps, bus, rt, 90)
    finally:
        stub.close()
    st = rt.status()
    assert st["counts"]["cycles"] > 0
    assert p.requests == len(stub.requests) == st["counts"]["llm_requests"] \
        == st["counts"]["cycles"], "configured provider was not called every cycle"
    assert st["provider_calls"]["successes"] == p.requests
    assert st["mode"] == "live" and st["provider_state"] == "connected"
    assert st["connected"] is True and st["fallback_active"] is False
    assert st["last_decision_source"] == "llm"
    assert st["decision_sources"] == {"llm": len(recs)}
    assert st["latency_ms"]["n"] == p.requests and st["latency_ms"]["p50"] > 0
    assert st["tokens"]["input_tokens"] > 0
    for i, r in enumerate(recs, start=1):
        assert r.decision_source == "llm" and r.source == "live"
        assert r.provider == "anthropic" and r.model == "claude-opus-5"
        assert r.request_id == f"req_stub_{i}"
        assert r.latency_ms > 0 and r.timestamp
        types = [ev["type"] for ev in r.events]
        assert "SAFETY_VALIDATION" in types            # validator ran
        dec = next(ev for ev in r.events if ev["type"] == "AI_DECISION")
        assert dec["decision_source"] == "llm"
    # the request carried the existing structured-output contract
    req = stub.requests[0]
    assert req["path"].startswith("/v1/messages")
    assert req["has_api_key"] and "server-side-fallback-2026-07-01" in req["beta"]
    body = req["body"]
    assert body["model"] == "claude-opus-5"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["output_config"]["effort"] == "low"
    ctx = json.loads(body["messages"][0]["content"].split("\n", 1)[1])
    for key in ("context_hash", "objects", "signals", "conflicts",
                "controllable_vehicles"):
        assert key in ctx
    assert_no_secret(st, [r.to_dict(full=True) for r in recs])


@pytest.mark.parametrize("status, error_type, category", [
    (401, "authentication_error", "authentication_error"),
    (403, "permission_error", "permission_error"),
    (404, "not_found_error", "invalid_model"),
    (429, "rate_limit_error", "rate_limited"),
    (500, "api_error", "server_error"),
])
def test_provider_errors_are_named_and_fallback_keeps_running(
        clean_env, status, error_type, category):
    stub = StubMessagesAPI(status=status, error_type=error_type)
    try:
        p = AnthropicProvider(api_key=SECRET, base_url=stub.url)
        e, ps, bus = stack(vehicles=20, pedestrians=5)
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=5.0)
        tick0 = e.tick
        recs = run(e, ps, bus, rt, 40)
    finally:
        stub.close()
    assert e.tick == tick0 + 40                        # the simulation went on
    st = rt.status()
    assert len(stub.requests) == p.requests > 0        # one attempt per cycle, no retries
    if category == "rate_limited":
        # after a 429 the runtime backs off instead of retrying every cycle
        assert p.requests == 1 and st["provider_state"] == "rate_limited"
    else:
        assert st["provider_state"] == "failed"
    assert st["mode"] == "fallback"
    assert st["connected"] is False and st["fallback_active"] is True
    assert st["provider_error"] == category
    assert st["provider"] == "anthropic" and st["model"] == "claude-opus-5"
    assert st["counts"][f"llm_error_{category}"] == p.requests
    assert all(r.decision_source == "fallback" and r.provider_error == category
               for r in recs)
    assert st["latency_ms"]["n"] == 0                  # failures are not latency samples
    assert_no_secret(st, p.request_stats(), [r.to_dict(full=True) for r in recs])


def test_timeout_and_connection_failure_are_named(clean_env):
    stub = StubMessagesAPI(answer=fallback_answer, delay_s=1.0)
    try:
        p = AnthropicProvider(api_key=SECRET, base_url=stub.url)
        e, ps, bus = stack(vehicles=15, pedestrians=5)
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=0.3)
        run(e, ps, bus, rt, 2)
    finally:
        stub.close()
    assert rt.status()["provider_error"] == "timeout"

    with socket.socket() as s:                      # a port nobody listens on
        s.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{s.getsockname()[1]}"
    p2 = AnthropicProvider(api_key=SECRET, base_url=dead)
    e, ps, bus = stack(vehicles=15, pedestrians=5)
    # Windows retries a refused localhost connect for ~2 s; give it room so
    # the refusal (not the budget) ends the attempt.
    rt2 = AIRuntime(e.road_network, provider=p2, mode="sync", timeout_s=15.0)
    recs = run(e, ps, bus, rt2, 2)
    assert rt2.status()["provider_error"] == "connection_error"
    assert recs[0].decision_source == "fallback"


def test_malformed_model_output_is_rejected_then_falls_back(clean_env):
    stub = StubMessagesAPI(raw_text="Sure! I would slow vehicle 3 down.")
    try:
        p = AnthropicProvider(api_key=SECRET, base_url=stub.url)
        e, ps, bus = stack(vehicles=15, pedestrians=5)
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=5.0)
        recs = run(e, ps, bus, rt, 2)
    finally:
        stub.close()
    # step() returns the fallback that replaced the rejected answer; the
    # model's own (rejected) record is in the ledger.
    llm, fb = rt.ledger.get("AI-00001"), recs[0]
    assert rt.ledger.get("AI-00002") is fb
    assert llm.decision_source == "llm" and llm.summary["malformed"] is True
    assert llm.summary["status"] == "REJECTED"
    assert fb.decision_source == "fallback" and fb.provider_error == "malformed_output"
    assert rt.status()["counts"]["malformed"] == len(stub.requests) == p.requests


# ── async worker ─────────────────────────────────────────────────────────
def test_async_worker_calls_the_provider_without_blocking_the_loop(clean_env):
    stub = StubMessagesAPI(answer=fallback_answer, delay_s=0.4)
    try:
        p = AnthropicProvider(api_key=SECRET, base_url=stub.url)
        e, ps, bus = stack(vehicles=30, pedestrians=10)
        rt = AIRuntime(e.road_network, provider=p, mode="async", timeout_s=3.0)
        step_ms, recs = [], []
        deadline = time.perf_counter() + 8.0
        with contextlib.redirect_stdout(io.StringIO()):
            while time.perf_counter() < deadline and not any(
                    r.decision_source == "llm" for r in recs):
                e.update(1 / 60)
                bus.step(e)
                ps.step(e)
                t0 = time.perf_counter()
                recs += rt.step(e, ps, bus)
                step_ms.append((time.perf_counter() - t0) * 1e3)
                time.sleep(1 / 120)
        st = rt.status()
        rt.shutdown()
    finally:
        stub.close()
    llm = [r for r in recs if r.decision_source == "llm"]
    assert llm, f"no model answer collected: {st['worker']} {st['last_error']}"
    assert st["worker"]["started"] and st["worker"]["jobs_started"] >= 1
    assert st["worker"]["jobs_finished"] >= 1 and len(stub.requests) >= 1
    assert llm[0].call["queue_wait_ms"] >= 0 and llm[0].latency_ms >= 400
    # the 400 ms model call never held a simulation step for 400 ms
    assert max(step_ms) < 250, max(step_ms)
    # the answer was validated against the state when it ARRIVED
    assert e.time - llm[0].events[0]["sim_time"] > 0


def test_job_that_waited_past_the_timeout_is_not_sent(clean_env):
    stub = StubMessagesAPI(answer=fallback_answer)
    try:
        p = AnthropicProvider(api_key=SECRET, base_url=stub.url)
        e, ps, bus = stack(vehicles=10, pedestrians=2)
        rt = AIRuntime(e.road_network, provider=p, mode="async", timeout_s=0.2)
        with pytest.raises(AIProviderTimeout) as ei:
            rt._worker_call({"context_hash": "x"}, time.perf_counter() - 1.0)
    finally:
        stub.close()
    assert ei.value.category == "queue_expired"
    assert p.requests == 0 and stub.requests == []
    assert rt.status()["worker"]["queue_expired"] == 1
