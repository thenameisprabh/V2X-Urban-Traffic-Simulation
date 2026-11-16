import json
from types import SimpleNamespace

from src.ai.provider import (DEFAULT_OPENAI_MODEL, OpenAICompatibleProvider,
                              get_provider)


class FakeOpenAIClient:
    def __init__(self):
        self.calls = []
        self.options = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(
            create=self.create))

    def with_options(self, **kwargs):
        self.options.append(kwargs)
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            id="chatcmpl_test",
            model=DEFAULT_OPENAI_MODEL,
            choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content='{"ok":true}'))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
        )


def test_native_openai_request_uses_model_effort_and_priority_tier(monkeypatch):
    monkeypatch.setenv("OPENAI_SERVICE_TIER", "priority")
    monkeypatch.setenv("KESKUSTORI_AI_EFFORT", "low")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    provider = OpenAICompatibleProvider(api_key="test-key")
    provider._client = FakeOpenAIClient()

    assert provider.is_available()
    assert provider.model_name() == DEFAULT_OPENAI_MODEL
    assert provider.complete_json("system", "user", {"type": "object"},
                                  timeout_s=1.5) == '{"ok":true}'

    request = provider._client.calls[0]
    assert request["model"] == "gpt-6-luna"
    assert request["max_completion_tokens"] == 8192
    assert request["reasoning_effort"] == "low"
    assert request["service_tier"] == "priority"
    assert "max_tokens" not in request
    assert provider.last_call["input_tokens"] == 10


def test_openrouter_compatible_request_does_not_send_native_openai_options(
        monkeypatch):
    monkeypatch.delenv("OPENAI_SERVICE_TIER", raising=False)
    monkeypatch.delenv("KESKUSTORI_OPENAI_SERVICE_TIER", raising=False)
    monkeypatch.setenv("KESKUSTORI_AI_STRUCTURED_OUTPUT", "off")
    provider = OpenAICompatibleProvider(
        api_key="test-key", model="compatible-model",
        base_url="https://gateway.example/v1")
    provider._client = FakeOpenAIClient()

    provider.complete_json("system", "user", {"type": "object"})
    request = provider._client.calls[0]
    assert request["max_tokens"] == 8192
    assert "max_completion_tokens" not in request
    assert "service_tier" not in request
    assert "reasoning_effort" not in request


def test_explicit_openai_selection_keeps_openrouter_separate(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("KESKUSTORI_AI_PROVIDER", "openai")

    provider = get_provider()
    assert type(provider) is OpenAICompatibleProvider
    assert provider.name == "openai"
    assert provider.describe()["native_openai"] is True
    assert "test-key" not in json.dumps(provider.describe())


def test_invalid_service_tier_is_reported_without_startup_failure(monkeypatch):
    monkeypatch.setenv("OPENAI_SERVICE_TIER", "turbo")
    provider = OpenAICompatibleProvider(api_key="test-key")

    assert provider.is_available() is False
    assert "must be auto" in provider.unavailable_reason()


# ── 2026-11-02 audit: effort default, served tier, explicit selection, and
# the full pipeline through the REAL openai SDK (localhost stub, no key) ──
import openai  # noqa: E402
import pytest  # noqa: E402

from src.ai.runtime import AIRuntime  # noqa: E402
from test_ai_openrouter import (SECRET, StubOpenRouter, assert_no_secret,  # noqa: E402
                                ctx_of, run, stack)

NATIVE_ENV = ("OPENAI_SERVICE_TIER", "KESKUSTORI_OPENAI_SERVICE_TIER",
              "KESKUSTORI_AI_EFFORT", "OPENAI_BASE_URL", "OPENAI_API_KEY",
              "OPENROUTER_API_KEY", "KESKUSTORI_AI_PROVIDER",
              "KESKUSTORI_AI_MODEL", "MODEL", "KESKUSTORI_AI_STRUCTURED_OUTPUT")


@pytest.fixture
def native_env(monkeypatch):
    for k in NATIVE_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KESKUSTORI_DOTENV", "off")
    from src.ai.provider import AnthropicProvider
    monkeypatch.setattr(AnthropicProvider, "_find_credential",
                        lambda self: "ANTHROPIC_API_KEY" if self._api_key else None)
    return monkeypatch


def test_default_effort_is_none_and_is_sent_not_omitted(native_env):
    """gpt-6-luna's levels are none|low|medium|high|xhigh|max (medium is
    its default); "minimal" is not one of them. The lowest, "none", must
    be SENT: leaving the field out would mean medium."""
    provider = OpenAICompatibleProvider(api_key="test-key")
    provider._client = FakeOpenAIClient()
    provider.complete_json("system", "user", {"type": "object"})
    assert provider._client.calls[0]["reasoning_effort"] == "none"
    native_env.setenv("KESKUSTORI_AI_EFFORT", "off")
    provider = OpenAICompatibleProvider(api_key="test-key")
    provider._client = FakeOpenAIClient()
    provider.complete_json("system", "user", {"type": "object"})
    assert "reasoning_effort" not in provider._client.calls[0]


def test_served_service_tier_is_recorded_not_assumed(native_env):
    """OPENAI_SERVICE_TIER=fast is requested as "priority"; what is reported
    is the tier the response names."""
    native_env.setenv("OPENAI_SERVICE_TIER", "fast")
    provider = OpenAICompatibleProvider(api_key="test-key")
    client = FakeOpenAIClient()
    create = client.create

    def create_with_tier(**kwargs):
        response = create(**kwargs)
        response.service_tier = "default"         # account not on priority
        return response
    client.chat.completions.create = create_with_tier
    provider._client = client
    provider.complete_json("system", "user", {"type": "object"})
    assert client.calls[0]["service_tier"] == "priority"
    assert provider.last_call["service_tier"] == "default"


def test_explicit_openai_never_resolves_to_openrouter(native_env):
    """The project's .env keeps OPENAI_BASE_URL at openrouter.ai. Adding
    KESKUSTORI_AI_PROVIDER=openai must not quietly serve OpenRouter (or send
    that key to api.openai.com): it reports the conflict and sends nothing."""
    native_env.setenv("KESKUSTORI_AI_PROVIDER", "openai")
    native_env.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    native_env.setenv("OPENAI_API_KEY", SECRET)
    native_env.setenv("OPENROUTER_API_KEY", SECRET)
    p = get_provider()
    assert type(p) is OpenAICompatibleProvider and p.name == "openai"
    assert p.model_name() == "gpt-6-luna"
    assert not p.is_available()
    assert "OPENAI_BASE_URL points at openrouter.ai" in p.unavailable_reason()
    with pytest.raises(Exception):
        p.complete_json("s", "u", {"type": "object"})
    assert p.request_stats()["requests"] == 0
    assert_no_secret(p.describe())


def test_missing_key_starts_cleanly_and_status_is_truthful(native_env):
    native_env.setenv("KESKUSTORI_AI_PROVIDER", "openai")
    p = get_provider()
    assert type(p) is OpenAICompatibleProvider and not p.is_available()
    assert "no OPENAI_API_KEY" in p.unavailable_reason()
    e, ps, bus = stack(vehicles=20, pedestrians=5)
    rt = AIRuntime(e.road_network, provider=p)
    recs = run(e, ps, bus, rt, 40)
    st = rt.status()
    assert (st["provider"], st["model"]) == ("openai", "gpt-6-luna")
    assert st["provider_state"] == "configured_unavailable"
    assert st["provider_detail"]["credential_present"] is False
    assert st["provider_detail"]["native_openai"] is True
    assert st["llm_executing"] is False and st["last_cycle_outcome"] == "fallback"
    assert recs and all(r.decision_source == "fallback" for r in recs)


def _caution(user):
    ctx = ctx_of(user)
    vid = (ctx.get("controllable_vehicles") or ["vehicle_0001"])[0]
    return {"context_hash": ctx["context_hash"],
            "actions": [{"type": "CAUTION", "vehicle_id": vid,
                         "target_speed_mps": 5.0, "duration_s": 2.0,
                         "confidence": 0.8, "target_object": None,
                         "reason": "test", "evidence": [vid]}],
            "route_preferences": [], "priority_requests": [], "hazards": [],
            "explanation": "native openai stub advisory"}


def _native_through_sdk(stub):
    """A native-OpenAI provider whose real openai SDK client talks to the
    localhost stub: the request carries the native fields, over real HTTP."""
    p = OpenAICompatibleProvider(api_key=SECRET)
    assert p.describe()["native_openai"] is True
    p._client = openai.OpenAI(api_key=SECRET, base_url=stub.url)
    return p


def test_native_request_through_real_sdk_is_executed_and_reported(native_env):
    stub = StubOpenRouter(answer=_caution)
    try:
        p = _native_through_sdk(stub)
        e, ps, bus = stack(vehicles=20, pedestrians=5)
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=5.0)
        recs = run(e, ps, bus, rt, 1)
    finally:
        stub.close()
    body = stub.requests[0]["body"]
    assert body["model"] == "gpt-6-luna" and body["reasoning_effort"] == "none"
    assert body["max_completion_tokens"] == 8192 and "max_tokens" not in body
    assert "service_tier" not in body                       # standard tier
    # one tick asks every scope; the junction scope's answer names a vehicle
    # outside that scope and is refused by the safety validator, the route
    # scopes' answers pass and are executed
    model = [r for r in rt.ledger._records.values() if r.decision_source == "llm"]
    refused = [r for r in model if r.superseded_by]
    assert refused and all(r.summary["status"] == "REJECTED" for r in refused)
    assert any(r.decision_source == "llm" for r in recs)
    st = rt.status()
    assert st["last_cycle_outcome"] == "executed" and st["llm_executing"] is True
    call = st["provider_detail"]["last_call"]
    assert call["request_id"] and call["latency_ms"] is not None
    assert call["model_requested"] == "gpt-6-luna"
    assert_no_secret(st, p.describe(), rt.ledger.recent(limit=10))


def test_native_malformed_answer_is_rejected_not_live(native_env):
    native_env.setenv("KESKUSTORI_AI_STRUCTURED_OUTPUT", "off")
    stub = StubOpenRouter(raw_text="Sure! I would slow vehicle 3 down.")
    try:
        p = _native_through_sdk(stub)
        e, ps, bus = stack(vehicles=15, pedestrians=5)
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=5.0)
        recs = run(e, ps, bus, rt, 1)
    finally:
        stub.close()
    st = rt.status()
    assert recs[0].decision_source == "fallback"
    assert st["last_cycle_outcome"] == "rejected" and st["llm_executing"] is False
    assert "llm" not in st["decision_sources"]


def test_stale_native_answer_is_stale_not_live(native_env):
    """Freshness is not relaxed for OpenAI: an answer that takes 3 s of
    simulated time (speed advice expires after 1 s) is rejected as stale and
    the fallback answers. The stub advances the engine clock while it
    answers, which is what a slow model does to a running simulation."""
    holder = {}

    def slow(user):
        answer = _caution(user)
        holder["engine"].time += 3.0
        return answer
    stub = StubOpenRouter(answer=slow)
    try:
        p = _native_through_sdk(stub)
        e, ps, bus = stack(vehicles=20, pedestrians=5)
        holder["engine"] = e
        rt = AIRuntime(e.road_network, provider=p, mode="sync", timeout_s=5.0)
        recs = run(e, ps, bus, rt, 1)
    finally:
        stub.close()
    st = rt.status()
    assert recs and all(r.decision_source == "fallback" for r in recs)
    assert st["counts"]["stale_llm"] == p.requests >= 1     # every answer
    assert "llm" not in st["decision_sources"]
    assert st["last_cycle_outcome"] == "stale" and st["llm_executing"] is False


def test_status_never_contains_an_openai_key(native_env):
    native_env.setenv("OPENAI_API_KEY", SECRET)
    native_env.setenv("KESKUSTORI_AI_PROVIDER", "openai")
    import server
    cfg = server._safe_ai_config()
    assert cfg["OPENAI_API_KEY"] == "PRESENT"
    p = get_provider()
    e, ps, bus = stack(vehicles=10, pedestrians=2)
    rt = AIRuntime(e.road_network, provider=p, max_llm_requests=0)
    run(e, ps, bus, rt, 5)
    assert_no_secret(cfg, p.describe(), rt.status())
    assert p.request_stats()["requests"] == 0
