"""
Phase 3B: the real provider integration, tested WITHOUT a network.

The Anthropic / OpenAI-compatible request construction is exercised
against a stand-in SDK client that records the request and returns a
response object of the documented shape. That tests our wiring (model,
structured-output schema, timeout, retries, fallbacks, usage and stop
reason handling) -- it is NOT a claim that a live model was called. No
live credential exists on the development machine; live validation is
reported separately as not performed.
"""

import json
from types import SimpleNamespace

import pytest

from src.ai.decision_schema import decision_json_schema
from src.ai.llm_policy import SYSTEM_PROMPT, LLMPolicy
from src.ai.provider import (AIProviderError, AIProviderTimeout,
                             AnthropicProvider, MockProvider, NullProvider,
                             OpenAICompatibleProvider, get_provider,
                             provider_schema)


class FakeAnthropicClient:
    """Records calls; returns a documented-shape Message."""

    def __init__(self, text='{"ok": true}', stop_reason="end_turn",
                 raise_exc=None, model="claude-opus-5"):
        self.calls = []
        self.options = []
        self._text, self._stop, self._exc, self._model = text, stop_reason, raise_exc, model
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._beta_create))

    def with_options(self, **kw):
        self.options.append(kw)
        return self

    def _reply(self, **kw):
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self._text)],
            stop_reason=self._stop, model=self._model,
            usage=SimpleNamespace(input_tokens=1234, output_tokens=56),
            _request_id="req_test")

    def _create(self, **kw):
        self.calls.append(("stable", kw))
        return self._reply(**kw)

    def _beta_create(self, **kw):
        self.calls.append(("beta", kw))
        return self._reply(**kw)


def anthropic_with(fake, monkeypatch, fallbacks="on"):
    monkeypatch.setenv("KESKUSTORI_AI_FALLBACKS", fallbacks)
    p = AnthropicProvider(api_key="test-key")
    p._client = fake
    return p


def test_provider_schema_strips_what_structured_outputs_reject():
    s = json.dumps(provider_schema(decision_json_schema()))
    for kw in ("minimum", "maximum", "maxLength", "maxItems", "pattern",
               "exclusiveMinimum"):
        assert f'"{kw}"' not in s
    assert '"additionalProperties": false' in s


def test_anthropic_request_is_built_as_documented(monkeypatch):
    fake = FakeAnthropicClient()
    p = anthropic_with(fake, monkeypatch)
    out = p.complete_json("sys", "user", decision_json_schema(), timeout_s=1.5)
    assert out == '{"ok": true}'
    kind, kw = fake.calls[0]
    assert kind == "beta"
    assert kw["model"] == "claude-opus-5"
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["fallbacks"] == "default"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert "maximum" not in json.dumps(kw["output_config"]["format"]["schema"])
    assert kw["output_config"]["effort"] == "low"
    assert fake.options == [{"timeout": 1.5, "max_retries": 0}]
    assert p.last_call["input_tokens"] == 1234
    assert p.last_call["output_tokens"] == 56
    assert p.last_call["model_served"] == "claude-opus-5"
    assert p.last_call["latency_ms"] >= 0


def test_fallbacks_can_be_switched_off(monkeypatch):
    fake = FakeAnthropicClient()
    p = anthropic_with(fake, monkeypatch, fallbacks="off")
    p.complete_json("s", "u", {"type": "object", "properties": {}})
    assert fake.calls[0][0] == "stable"
    assert "fallbacks" not in fake.calls[0][1]


def test_served_model_is_recorded_when_a_fallback_answered(monkeypatch):
    fake = FakeAnthropicClient(model="claude-opus-4-8")
    p = anthropic_with(fake, monkeypatch)
    p.complete_json("s", "u", {"type": "object", "properties": {}})
    assert p.last_call["model_requested"] == "claude-opus-5"
    assert p.last_call["model_served"] == "claude-opus-4-8"


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_refusal_and_truncation_are_failures(monkeypatch, stop):
    p = anthropic_with(FakeAnthropicClient(stop_reason=stop), monkeypatch)
    with pytest.raises(AIProviderError):
        p.complete_json("s", "u", {"type": "object", "properties": {}})


def test_sdk_timeout_becomes_a_named_timeout(monkeypatch):
    import anthropic
    import httpx2
    exc = anthropic.APITimeoutError(request=httpx2.Request("POST", "https://x"))
    p = anthropic_with(FakeAnthropicClient(raise_exc=exc), monkeypatch)
    with pytest.raises(AIProviderTimeout):
        p.complete_json("s", "u", {"type": "object", "properties": {}}, timeout_s=0.5)
    assert p.last_call["error"] == "APITimeoutError"


def test_any_other_sdk_error_is_contained(monkeypatch):
    p = anthropic_with(FakeAnthropicClient(raise_exc=RuntimeError("boom")),
                       monkeypatch)
    with pytest.raises(AIProviderError):
        p.complete_json("s", "u", {"type": "object", "properties": {}})


def test_status_is_truthful_without_credentials(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY",
                "OPENAI_BASE_URL", "KESKUSTORI_AI_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(AnthropicProvider, "_find_credential", lambda self: None)
    p = get_provider()
    d = p.describe()
    assert d["available"] is False
    assert d["mode"] == "fallback"


def test_local_openai_compatible_server_is_reported_local(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    p = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="llama3.1")
    assert p.is_available()
    assert p.describe()["mode"] == "local"
    hosted = OpenAICompatibleProvider(api_key="k", base_url="https://api.example.com/v1")
    assert hosted.describe()["mode"] == "live"


def test_llm_policy_round_trip_through_a_test_provider():
    ctx_hash = "b" * 64
    answer = {"context_hash": ctx_hash, "actions": [], "route_preferences": [],
              "priority_requests": [], "hazards": [], "explanation": "nothing"}
    mock = MockProvider(response=answer)
    pol = LLMPolicy(mock, timeout_s=1.0)
    decision, raw, record = pol.decide({"context_hash": ctx_hash, "objects": []})
    assert decision.context_hash == ctx_hash
    assert mock.calls[0]["system"] == SYSTEM_PROMPT
    assert mock.calls[0]["timeout_s"] == 1.0
    assert json.loads(mock.calls[0]["user"].split("\n", 1)[1])["context_hash"] == ctx_hash
    assert record["model_served"] == "mock"
    assert MockProvider.mode == "test"          # never reported as live


def test_null_provider_is_never_live():
    assert NullProvider().describe()["mode"] == "fallback"
    with pytest.raises(AIProviderError):
        NullProvider().complete_json("s", "u", {})
