"""
OpenRouter provider: configuration -> REAL openai SDK request -> answer
extraction -> DecisionSchema -> safety validator -> executor -> ledger, and
every failure category.

No real credential and no network: the far end is a local HTTP server that
speaks OpenRouter's Chat Completions wire format (including its HTTP-200
error bodies). It is a stand-in for openrouter.ai, NOT a model; each test
scripts its answers. What IS real: the openai SDK (client, serialisation,
HTTP, status -> exception mapping), our provider, runtime and validator.
The genuine live check is tools/ai_live_controlled.py --require-live.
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
from src.ai.provider import (DEFAULT_OPENROUTER_BASE_URL,
                             DEFAULT_OPENROUTER_MODEL, OpenAICompatibleProvider,
                             OpenRouterProvider, extract_json_object,
                             get_provider)
from src.ai.runtime import AIRuntime
from src.perception import KESKUSTORI_RSU_POSITION, PerceptionSystem
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
from src.v2x_bus import V2XMessageBus

MAP_PATH = Path(__file__).resolve().parents[1] / "data" / "maps" / "keskustori.json"
SECRET = "sk-or-v1-test-DO-NOT-LEAK-0123456789abcdef"
MODEL = DEFAULT_OPENROUTER_MODEL
AI_ENV = ("OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "OPENAI_API_KEY",
          "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
          "KESKUSTORI_AI_PROVIDER", "KESKUSTORI_AI_MODEL", "MODEL",
          "KESKUSTORI_AI_EFFORT", "KESKUSTORI_AI_STRUCTURED_OUTPUT")


@pytest.fixture
def clean_env(monkeypatch):
    for k in AI_ENV:
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    monkeypatch.setenv("KESKUSTORI_DOTENV", "off")
    from src.ai.provider import AnthropicProvider
    monkeypatch.setattr(AnthropicProvider, "_find_credential",
                        lambda self: "ANTHROPIC_API_KEY" if self._api_key else None)
    return monkeypatch


# ── an OpenRouter-shaped Chat Completions endpoint on 127.0.0.1 ──────────
class StubOpenRouter:
    """POST /api/v1/chat/completions. `answer(ctx_prompt) -> dict` for 200s;
    `raw_text` for a verbatim content string; `status` for an HTTP error
    (the error message ECHOES the bearer token, as real APIs sometimes do,
    so redaction is tested for real); `body_error` for an HTTP-200 error
    body with no choices; `delay_s` before replying."""

    def __init__(self, answer=None, raw_text=None, status=200, delay_s=0.0,
                 body_error=None, finish_reason="stop", retry_after=None,
                 wrap=False):
        self.answer, self.raw_text, self.status = answer, raw_text, status
        self.wrap = wrap
        self.delay_s, self.body_error = delay_s, body_error
        self.finish_reason, self.retry_after = finish_reason, retry_after
        self.requests = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                auth = self.headers.get("authorization") or ""
                stub.requests.append({
                    "path": self.path, "body": body,
                    "bearer_is_secret": auth == f"Bearer {SECRET}",
                    "has_auth": bool(auth),
                    "x_title": self.headers.get("x-title")})
                n = len(stub.requests)
                if stub.delay_s:
                    time.sleep(stub.delay_s)
                headers = {}
                if stub.status != 200:
                    payload = {"error": {"code": stub.status,
                                         "message": f"scripted error; got {auth}"}}
                    if stub.retry_after is not None:
                        headers["retry-after"] = str(stub.retry_after)
                elif stub.body_error is not None:
                    payload = {"error": stub.body_error}
                else:
                    if stub.raw_text is not None:
                        text = stub.raw_text
                    else:
                        user = next(m["content"] for m in body["messages"]
                                    if m["role"] == "user")
                        text = json.dumps(stub.answer(user))
                        if stub.wrap:            # prose + a ```json fence
                            text = ("Here is the decision:\n```json\n" + text
                                    + "\n```\nDone.")
                    payload = {"id": f"gen-stub-{n}", "object": "chat.completion",
                               "created": int(time.time()), "model": MODEL,
                               "provider": "StubUpstream",
                               "choices": [{"index": 0, "finish_reason": stub.finish_reason,
                                            "message": {"role": "assistant",
                                                        "content": text}}],
                               "usage": {"prompt_tokens": 5000 + n,
                                         "completion_tokens": 120,
                                         "total_tokens": 5120 + n}}
                data = json.dumps(payload).encode()
                try:
                    self.send_response(stub.status)
                    self.send_header("content-type", "application/json")
                    for k, v in headers.items():
                        self.send_header(k, v)
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (ConnectionError, OSError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/api/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def ctx_of(user_prompt):
    return json.loads(user_prompt.split("\n", 1)[1])


def fallback_answer(user_prompt):
    """A schema-valid answer for the context (the deterministic rules'
    answer, re-labelled): the stand-in server needs SOME valid content."""
    d = FallbackPolicy().decide(ctx_of(user_prompt))
    d["explanation"] = "scripted by the test HTTP endpoint"
    return d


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


def run(e, ps, bus, rt, ticks):
    out = []
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(ticks):
            e.update(1 / 60)
            bus.step(e)
            ps.step(e)
            out += rt.step(e, ps, bus)
    return out


def provider_for(stub, **kw):
    return OpenRouterProvider(api_key=SECRET, base_url=stub.url, **kw)


def assert_no_secret(*objs):
    for o in objs:
        text = json.dumps(o, default=str)
        assert SECRET not in text
        assert "DO-NOT-LEAK" not in text


# ── 1-6: configuration and detection ─────────────────────────────────────
def test_openrouter_key_is_detected_and_selects_openrouter(clean_env):
    clean_env.setenv("OPENROUTER_API_KEY", SECRET)
    p = get_provider()
    assert isinstance(p, OpenRouterProvider)
    d = p.describe()
    assert d["provider"] == "openrouter" and d["available"] is True
    assert d["mode"] == "live" and d["credential_source"] == "OPENROUTER_API_KEY"
    assert d["base_url"] == DEFAULT_OPENROUTER_BASE_URL == "https://openrouter.ai/api/v1"
    assert d["model"] == MODEL == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert d["structured_output"] is False          # not assumed for this endpoint
    assert d["calls"]["requests"] == 0
    assert_no_secret(d)


def test_explicit_and_legacy_configuration_resolve_to_openrouter(clean_env):
    clean_env.setenv("KESKUSTORI_AI_PROVIDER", "openrouter")
    clean_env.setenv("OPENROUTER_API_KEY", SECRET)
    clean_env.setenv("KESKUSTORI_AI_MODEL", "some/other-model:free")
    p = get_provider()
    assert isinstance(p, OpenRouterProvider) and p.model_name() == "some/other-model:free"
    # the older style: OPENAI_BASE_URL at openrouter.ai + OPENAI_API_KEY
    for k in ("KESKUSTORI_AI_PROVIDER", "OPENROUTER_API_KEY", "KESKUSTORI_AI_MODEL"):
        clean_env.delenv(k)
    clean_env.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    clean_env.setenv("OPENAI_API_KEY", SECRET)
    p = get_provider()
    assert isinstance(p, OpenRouterProvider)
    assert p.describe()["credential_source"] == "OPENAI_API_KEY"
    assert p.model_name() == MODEL


def test_openai_key_is_never_sent_to_openrouter(clean_env):
    """An OpenAI key with a NON-OpenRouter base URL must not be picked up by
    an explicitly chosen OpenRouter provider."""
    clean_env.setenv("OPENAI_API_KEY", SECRET)
    clean_env.setenv("KESKUSTORI_AI_PROVIDER", "openrouter")
    p = get_provider()
    assert isinstance(p, OpenRouterProvider) and not p.is_available()
    assert p._api_key is None
    # and plain "openai" still means the generic OpenAI-compatible backend
    clean_env.setenv("KESKUSTORI_AI_PROVIDER", "openai")
    assert type(get_provider()) is OpenAICompatibleProvider


def test_missing_key_is_unavailable_and_runtime_falls_back(clean_env):
    clean_env.setenv("KESKUSTORI_AI_PROVIDER", "openrouter")
    p = get_provider()
    assert isinstance(p, OpenRouterProvider) and not p.is_available()
    assert "OpenRouter credentials unavailable" in p.unavailable_reason()
    e, ps, bus = stack(vehicles=20, pedestrians=5)
    rt = AIRuntime(e.road_network, provider=p)
    recs = run(e, ps, bus, rt, 40)
    st = rt.status()
    assert st["provider"] == "openrouter" and st["model"] == MODEL
    assert st["provider_state"] == "configured_unavailable"
    assert st["mode"] == "fallback" and st["fallback_active"] is True
    assert "OpenRouter credentials unavailable" in st["unavailable_reason"]
    assert st["provider_calls"]["requests"] == 0
    assert recs and all(r.decision_source == "fallback" for r in recs)


# ── 4, 7, 19: request construction and a successful answer ───────────────
def test_request_is_openrouter_shaped_and_success_is_llm(clean_env):
    stub = StubOpenRouter(answer=fallback_answer)
    try:
        p = provider_for(stub)
        e, ps, bus = stack()
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=5.0)
        recs = run(e, ps, bus, rt, 40)
    finally:
        stub.close()
    st = rt.status()
    assert recs and p.requests == len(stub.requests) == st["counts"]["llm_requests"]
    req = stub.requests[0]
    assert req["path"] == "/api/v1/chat/completions"
    assert req["bearer_is_secret"] and req["x_title"] == "Keskustori V2X"
    body = req["body"]
    assert body["model"] == MODEL
    assert "response_format" not in body                 # not enforced -> not sent
    assert body["reasoning"] == {"effort": "low", "exclude": True}
    system = next(m["content"] for m in body["messages"] if m["role"] == "system")
    assert "OUTPUT FORMAT (mandatory)" in system and '"context_hash"' in system
    ctx = ctx_of(next(m["content"] for m in body["messages"] if m["role"] == "user"))
    for key in ("context_hash", "objects", "signals", "conflicts",
                "controllable_vehicles"):
        assert key in ctx

    assert st["mode"] == "live" and st["provider_state"] == "connected"
    assert st["decision_sources"] == {"llm": len(recs)}
    for i, r in enumerate(recs, start=1):
        assert r.decision_source == "llm" and r.source == "live"
        assert r.provider == "openrouter" and r.model == MODEL
        assert r.request_id == f"gen-stub-{i}" and r.latency_ms > 0
        assert r.call["upstream_provider"] == "StubUpstream"
        assert r.call["response_wrapping"] == "none"
        types = [ev["type"] for ev in r.events]
        assert types[:4] == ["AI_PERCEPTION", "AI_PREDICTION", "AI_DECISION",
                             "SAFETY_VALIDATION"]
        assert r.summary["status"] != "REJECTED" and r.superseded_by is None
    assert_no_secret(st, [r.to_dict(full=True) for r in recs])


def test_fenced_answer_is_extracted_then_validated(clean_env):
    stub = StubOpenRouter(answer=fallback_answer, wrap=True)
    try:
        p, rt, recs = _one_cycle(stub)
    finally:
        stub.close()
    assert recs and recs[0].decision_source == "llm"
    assert recs[0].call["response_wrapping"] == "code_fence"
    assert recs[0].summary["status"] != "REJECTED"


def test_extract_json_object_cases():
    assert extract_json_object('{"a":1}') == ('{"a":1}', "none")
    assert extract_json_object('<think>{x}</think>{"a":1}') == ('{"a":1}', "think_block")
    assert extract_json_object('```json\n{"a":1}\n```')[1] == "code_fence"
    assert extract_json_object('ok: {"a":1} bye') == ('{"a":1}', "surrounding_text")
    assert extract_json_object("no object here")[1] == "no_object"


# ── 8-10: malformed, schema-invalid, safety-invalid -> fallback ──────────
def _one_cycle(stub, vehicles=15):
    p = provider_for(stub)
    e, ps, bus = stack(vehicles=vehicles, pedestrians=5)
    rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=5.0)
    recs = run(e, ps, bus, rt, 1)
    return p, rt, recs


def test_malformed_answer_is_rejected_and_falls_back(clean_env):
    stub = StubOpenRouter(raw_text="Sure! I would slow vehicle 3 down a bit.")
    try:
        p, rt, recs = _one_cycle(stub)
    finally:
        stub.close()
    model_rec, fb = rt.ledger.get("AI-00001"), recs[0]
    assert model_rec.decision_source == "llm" and model_rec.summary["malformed"] is True
    assert model_rec.superseded_by == fb.decision_id
    assert fb.decision_source == "fallback" and fb.provider_error == "malformed_output"
    st = rt.status()
    assert st["decision_sources"] == {"fallback": len(recs)}   # model NOT credited
    assert st["counts"]["rejected_llm"] == len(recs) == p.requests
    assert st["last_decision_source"] == "fallback"


def test_schema_invalid_answer_is_rejected_and_falls_back(clean_env):
    def bad(user):
        d = fallback_answer(user)
        d["actions"] = [{"type": "REDUCE_SPEED", "vehicle_id": "v1",
                         "target_speed_mps": 3.0, "duration_s": 99.0,   # > 4 s
                         "confidence": 0.9, "target_object": None,
                         "reason": "x", "evidence": []}]
        d["teleport_to"] = [0, 0]                                       # unknown field
        return d
    stub = StubOpenRouter(answer=bad)
    try:
        p, rt, recs = _one_cycle(stub)
    finally:
        stub.close()
    assert recs[0].decision_source == "fallback"
    assert recs[0].provider_error == "malformed_output"
    assert "schema error" in recs[0].fallback_reason
    assert rt.status()["decision_sources"] == {"fallback": len(recs)}


def test_safety_invalid_answer_is_rejected_and_falls_back(clean_env):
    def unsafe(user):
        ctx = ctx_of(user)
        return {"context_hash": ctx["context_hash"],
                "actions": [{"type": "REDUCE_SPEED", "vehicle_id": "ghost_999",
                             "target_speed_mps": 0.0, "duration_s": 4.0,
                             "confidence": 1.0, "target_object": None,
                             "reason": "invented vehicle", "evidence": ["ghost_999"]}],
                "route_preferences": [], "priority_requests": [], "hazards": [],
                "explanation": "unsafe on purpose"}
    stub = StubOpenRouter(answer=unsafe)
    try:
        p, rt, recs = _one_cycle(stub)
    finally:
        stub.close()
    model_rec, fb = rt.ledger.get("AI-00001"), recs[0]
    assert model_rec.decision_source == "llm"
    assert model_rec.summary["status"] == "REJECTED"
    assert model_rec.superseded_by == fb.decision_id
    assert not any(ev["type"] == "ACTION_APPLIED" for ev in model_rec.events)
    assert fb.decision_source == "fallback" and fb.provider_error == "safety_rejected"
    assert "safety validator rejected" in fb.fallback_reason
    assert any(ev["type"] == "SAFETY_VALIDATION" for ev in fb.events)
    assert rt.status()["decision_sources"] == {"fallback": len(recs)}


# ── 11-15 (+408/502/503/402): HTTP errors -> named category + fallback ───
@pytest.mark.parametrize("status, category", [
    (401, "authentication_error"),
    (402, "payment_required"),
    (403, "permission_error"),
    (404, "invalid_model"),
    (408, "upstream_timeout"),
    (500, "server_error"),
    (502, "server_error"),
    (503, "server_error"),
])
def test_http_errors_are_named_and_fallback_keeps_running(clean_env, status, category):
    stub = StubOpenRouter(status=status)
    try:
        p = provider_for(stub)
        e, ps, bus = stack(vehicles=20, pedestrians=5)
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=5.0)
        tick0 = e.tick
        recs = run(e, ps, bus, rt, 40)
    finally:
        stub.close()
    assert e.tick == tick0 + 40                          # simulation went on
    st = rt.status()
    assert len(stub.requests) == p.requests > 0          # no SDK retries
    assert st["provider_state"] == "failed" and st["mode"] == "fallback"
    assert st["provider_error"] == category
    assert st["counts"][f"llm_error_{category}"] == p.requests
    assert recs and all(r.decision_source == "fallback" and r.provider_error == category
                        for r in recs)
    assert st["decision_sources"] == {"fallback": len(recs)}
    # the stub echoed the bearer token into its error message
    assert_no_secret(st, p.request_stats(), p.last_call,
                     [r.to_dict(full=True) for r in recs])


def test_429_backs_off_instead_of_hammering(clean_env):
    stub = StubOpenRouter(status=429, retry_after=30)
    try:
        p = provider_for(stub)
        e, ps, bus = stack(vehicles=20, pedestrians=5)
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=5.0)
        recs = run(e, ps, bus, rt, 90)                   # 3 cadence cycles
    finally:
        stub.close()
    st = rt.status()
    assert len(stub.requests) == p.requests == 1         # one request, then cool-down
    assert p.last_call["retry_after_s"] == 30.0
    assert st["provider_state"] == "rate_limited" and st["mode"] == "fallback"
    assert st["provider_error"] == "rate_limited"
    assert 0 < st["rate_limit_cooldown_s"] <= 30
    assert st["counts"]["llm_skipped_rate_limit_cooldown"] >= 1
    assert all(r.decision_source == "fallback" and r.provider_error == "rate_limited"
               for r in recs)
    assert_no_secret(st, [r.to_dict(full=True) for r in recs])


def test_http_200_error_body_is_a_named_failure(clean_env):
    stub = StubOpenRouter(body_error={"code": 429, "message": "upstream rate limit"})
    try:
        p, rt, recs = _one_cycle(stub)
    finally:
        stub.close()
    assert recs[0].decision_source == "fallback"
    assert recs[0].provider_error == "rate_limited"
    assert p.last_call["error"] == "error_body"


# ── 16-17: timeout, connection failure ───────────────────────────────────
def test_timeout_is_named_and_falls_back(clean_env):
    stub = StubOpenRouter(answer=fallback_answer, delay_s=1.0)
    try:
        p = provider_for(stub)
        e, ps, bus = stack(vehicles=15, pedestrians=5)
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=0.3)
        recs = run(e, ps, bus, rt, 1)
    finally:
        stub.close()
    assert rt.status()["provider_error"] == "timeout"
    assert recs[0].decision_source == "fallback" and recs[0].provider_error == "timeout"


def test_connection_failure_is_named_and_falls_back(clean_env):
    with socket.socket() as s:                       # a port nobody listens on
        s.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{s.getsockname()[1]}/api/v1"
    p = OpenRouterProvider(api_key=SECRET, base_url=dead)
    e, ps, bus = stack(vehicles=15, pedestrians=5)
    rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=15.0)
    recs = run(e, ps, bus, rt, 1)
    assert rt.status()["provider_error"] == "connection_error"
    assert recs[0].decision_source == "fallback"
    assert_no_secret(rt.status(), [r.to_dict(full=True) for r in recs])


# ── budget / gate: a controlled number of real requests ──────────────────
def test_request_budget_caps_requests_and_is_reported(clean_env):
    stub = StubOpenRouter(answer=fallback_answer)
    try:
        p = provider_for(stub)
        e, ps, bus = stack(vehicles=20, pedestrians=5)
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=5.0,
                       max_llm_requests=2)
        recs = run(e, ps, bus, rt, 150)
    finally:
        stub.close()
    st = rt.status()
    assert len(stub.requests) == p.requests == 2
    assert st["llm_budget"] == {"max_requests": 2, "used": 2, "remaining": 0}
    assert st["provider_state"] == "budget_exhausted" and st["mode"] == "fallback"
    src = st["decision_sources"]
    assert src["llm"] == 2 and src["fallback"] == len(recs) - 2
    assert all("budget used up" in r.fallback_reason
               for r in recs if r.decision_source == "fallback")


def test_gate_sends_only_selected_scopes(clean_env):
    stub = StubOpenRouter(answer=fallback_answer)
    try:
        p = provider_for(stub)
        e, ps, bus = stack(vehicles=20, pedestrians=5)
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=5.0,
                       llm_gate=lambda scope, ctx: False)
        recs = run(e, ps, bus, rt, 40)
    finally:
        stub.close()
    assert stub.requests == [] and p.requests == 0
    assert recs and all(r.decision_source == "fallback" for r in recs)
    assert rt.status()["counts"]["llm_skipped_gated"] == len(recs)


# ── 20: fallback stays safe ──────────────────────────────────────────────
def test_fallback_decisions_are_validated_and_simulation_is_safe(clean_env):
    stub = StubOpenRouter(status=503)
    try:
        p = provider_for(stub)
        e, ps, bus = stack(vehicles=30, pedestrians=10)
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=5.0)
        recs = run(e, ps, bus, rt, 300)
    finally:
        stub.close()
    assert recs and all(r.decision_source == "fallback" for r in recs)
    for r in recs:
        assert any(ev["type"] == "SAFETY_VALIDATION" for ev in r.events)
    m = e.get_metrics()["safety"]
    assert m["vehicle_vehicle_collisions"] == 0
    assert m["vehicle_pedestrian_collisions"] == 0
    assert m["signal_compliance"]["red_light_violations"] == 0


# ── 18: no credential anywhere in what the server exposes ────────────────
def test_status_endpoint_config_never_contains_the_key(clean_env):
    clean_env.setenv("OPENROUTER_API_KEY", SECRET)
    import server
    cfg = server._safe_ai_config()
    assert cfg["OPENROUTER_API_KEY"] == "PRESENT"
    p = get_provider()
    assert_no_secret(cfg, p.describe(), p.request_stats())


def test_suite_never_loads_the_projects_real_dotenv():
    """conftest.py guard: even with a real key in keskustori-v2x/.env, the
    test process neither loads it nor resolves a live provider from it."""
    import os
    from src.ai.provider import load_dotenv
    assert os.environ.get("KESKUSTORI_DOTENV") == "off"
    assert load_dotenv() == []
    assert "OPENROUTER_API_KEY" not in os.environ or \
        os.environ["OPENROUTER_API_KEY"] != _project_dotenv_value("OPENROUTER_API_KEY")


def _project_dotenv_value(key):
    path = Path(__file__).resolve().parents[1] / ".env"
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith(key + "="):
            return line.split("=", 1)[1].strip() or None
    return None


def test_async_late_model_answer_is_stale_rejected_and_not_credited(clean_env):
    """What the live server showed with the real model: the 60 Hz loop keeps
    running while the request is in flight; the answer arrives seconds of
    simulation later, the validator rejects it as stale, the fallback
    answers that cycle, and the model is not credited with a decision."""
    def one_advisory(user):
        ctx = ctx_of(user)
        vid = (ctx.get("controllable_vehicles") or ["vehicle_0001"])[0]
        return {"context_hash": ctx["context_hash"],
                "actions": [{"type": "CAUTION", "vehicle_id": vid,
                             "target_speed_mps": 5.0, "duration_s": 2.0,
                             "confidence": 0.8, "target_object": None,
                             "reason": "test", "evidence": [vid]}],
                "route_preferences": [], "priority_requests": [], "hazards": [],
                "explanation": "late advisory"}
    stub = StubOpenRouter(answer=one_advisory, delay_s=1.5)
    try:
        p = provider_for(stub)
        e, ps, bus = stack(vehicles=20, pedestrians=5)
        rt = AIRuntime(e.road_network, provider=p, mode="async", timeout_s=10.0,
                       max_llm_requests=1)
        step_ms, recs = [], []
        deadline = time.perf_counter() + 10.0
        with contextlib.redirect_stdout(io.StringIO()):
            while time.perf_counter() < deadline and not p.successes:
                for _ in range(30):                  # sim runs ~fast-forward
                    e.update(1 / 60)
                    bus.step(e)
                    ps.step(e)
                    t0 = time.perf_counter()
                    recs += rt.step(e, ps, bus)
                    step_ms.append((time.perf_counter() - t0) * 1e3)
            recs += run(e, ps, bus, rt, 2)           # collect the finished job
        rt.shutdown()
    finally:
        stub.close()
    assert p.requests == 1 and p.successes == 1
    model = [r for r in rt.ledger._records.values() if r.decision_source == "llm"]
    assert len(model) == 1
    m = model[0]
    assert m.summary["status"] == "REJECTED" and m.superseded_by
    fb = rt.ledger.get(m.superseded_by)
    assert fb.decision_source == "fallback" and fb.provider_error == "safety_rejected"
    assert "stale" in fb.fallback_reason
    st = rt.status()
    assert st["counts"]["stale_llm"] == 1 and st["counts"]["rejected_llm"] == 1
    assert "llm" not in st["decision_sources"]
    assert max(step_ms) < 250                       # never waited on the model
