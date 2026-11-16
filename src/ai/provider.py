"""
AI provider abstraction.

The simulation must never depend on a particular model vendor, and must
remain fully usable with no AI at all. That gives three requirements, which
this module exists to satisfy:

  * one narrow interface (`AIProvider.complete_json`) that every backend
    implements;
  * a concrete Claude backend built on the official Anthropic SDK;
  * honest availability reporting, so the application can fall back to the
    deterministic parser instead of failing.

A provider's only job is: given a system prompt, a user prompt and a JSON
schema, return a JSON string. It never sees engine state, never executes
anything, and its output is validated before it reaches the simulation
(see src/ai/schemas.py).
"""

import json
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

# JSON-Schema keywords that structured-output endpoints reject (Anthropic's
# output_config.format: no numeric bounds, no string-length bounds, no
# complex array constraints). They are stripped from the schema SENT to a
# provider; the full constraint set is still enforced locally by pydantic
# on the answer, which is the actual security boundary.
UNSUPPORTED_SCHEMA_KEYWORDS = frozenset({
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "multipleOf", "minLength", "maxLength", "pattern", "minItems",
    "maxItems", "uniqueItems", "default", "title"})


def provider_schema(schema):
    """A copy of `schema` without keywords structured outputs reject."""
    if isinstance(schema, dict):
        return {k: provider_schema(v) for k, v in schema.items()
                if not (k in UNSUPPORTED_SCHEMA_KEYWORDS
                        and not isinstance(v, dict))}
    if isinstance(schema, list):
        return [provider_schema(v) for v in schema]
    return schema


# Default model. Claude Opus 5 is the current flagship; override with
# KESKUSTORI_AI_MODEL if a different one is wanted.
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5"

# Default model for the native OpenAI backend. Overridable with
# KESKUSTORI_AI_MODEL, the same variable the other backends use.
DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_EFFORT = "none"

# OpenRouter: an OpenAI-compatible gateway. The default model is the free
# NVIDIA Nemotron 3 Ultra endpoint, whose OpenRouter listing does NOT
# include response_format / structured_outputs -- so for OpenRouter the
# schema travels in the prompt and the answer is validated locally (as it
# always is). Overridable with KESKUSTORI_AI_MODEL.
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"

# Scenario interpretation is a short, well-constrained extraction task. The
# JSON itself is a few hundred tokens -- but on models where thinking is on
# by default (Claude Opus 5 among them) the thinking tokens are drawn from
# THIS budget too, and a budget sized only for the JSON gets spent thinking
# and returns a truncated object. 8192 leaves room for both; the request
# also asks for low effort (see AnthropicProvider.complete_json), which is
# what actually keeps an interactive prompt box responsive.
DEFAULT_MAX_TOKENS = 8192

# Effort level for the interpretation call. Filling in ten enumerated fields
# from one sentence does not reward deep reasoning, and the prompt box is
# interactive, so the cheapest/fastest level is the right trade. Overridable
# with KESKUSTORI_AI_EFFORT for anyone who wants to test otherwise.
DEFAULT_EFFORT = "low"


def load_dotenv(path=None):
    """
    Read KEY=VALUE lines from a .env file into os.environ, without
    overwriting anything already set.

    Deliberately tiny and dependency-free: the point is only that dropping a
    credential into `.env` is enough to turn the AI path on, with no code
    change and no extra package. Missing or malformed files are ignored --
    configuration must never be able to break start-up.
    """
    default = Path(__file__).resolve().parents[2] / ".env"
    if path is None:
        path = default
    path = Path(path)
    loaded = []
    # KESKUSTORI_DOTENV=off keeps the project's own .env (which may hold a
    # real credential) out of a process -- the test suite sets it, so no
    # automated test can ever pick up a live key. Explicit other paths
    # still load.
    if os.environ.get("KESKUSTORI_DOTENV", "").strip().lower() in (
            "off", "0", "false", "no"):
        try:
            if path.resolve() == default:
                return loaded
        except OSError:
            return loaded
    try:
        if not path.is_file():
            return loaded
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
                loaded.append(key)
    except OSError:
        return loaded
    return loaded


class AIProviderError(RuntimeError):
    """Raised when a provider is configured but the call fails.

    `category` is a short, secret-free label for the status endpoint and
    the UI (authentication_error, invalid_model, timeout, ...)."""

    def __init__(self, message, category="provider_error"):
        super().__init__(message)
        self.category = category


class AIProviderTimeout(AIProviderError):
    """The provider did not answer within the caller's time budget."""

    def __init__(self, message, category="timeout"):
        super().__init__(message, category)


# SDK exception class name -> safe category. The Anthropic and OpenAI SDKs
# share these class names; the most specific classes come first because
# several derive from APIStatusError / APIConnectionError.
_ERROR_CATEGORIES = (
    ("APITimeoutError", "timeout"),
    ("AuthenticationError", "authentication_error"),
    ("PermissionDeniedError", "permission_error"),
    ("NotFoundError", "invalid_model"),
    ("RateLimitError", "rate_limited"),
    ("BadRequestError", "bad_request"),
    ("UnprocessableEntityError", "bad_request"),
    ("RequestTooLargeError", "bad_request"),
    ("OverloadedError", "overloaded"),
    ("InternalServerError", "server_error"),
    ("ServiceUnavailableError", "server_error"),
    ("APIConnectionError", "connection_error"),
    ("CredentialsError", "authentication_error"),
    ("APIStatusError", "api_error"),
)

_TOKEN_LIKE = re.compile(r"(sk-[A-Za-z0-9_\-]{4,}|Bearer\s+\S+)")

# HTTP statuses the SDKs raise only as a generic APIStatusError, plus the
# codes OpenRouter reports inside an error BODY (which can arrive with
# HTTP 200, so no SDK exception exists for it at all).
_STATUS_CATEGORIES = {
    400: "bad_request", 401: "authentication_error", 402: "payment_required",
    403: "permission_error", 404: "invalid_model", 408: "upstream_timeout",
    413: "bad_request", 422: "bad_request", 429: "rate_limited",
}


def category_for_status(code):
    """Safe category for an HTTP status code (or None for 'unknown')."""
    try:
        code = int(code)
    except (TypeError, ValueError):
        return None
    if code in _STATUS_CATEGORIES:
        return _STATUS_CATEGORIES[code]
    if code >= 500:
        return "server_error"
    return None


def classify_error(exc):
    """Safe category for an exception raised by a provider SDK."""
    if getattr(exc, "status_code", None) in (402, 408):
        return _STATUS_CATEGORIES[exc.status_code]
    names = {c.__name__ for c in type(exc).__mro__}
    for cls_name, category in _ERROR_CATEGORIES:
        if cls_name in names:
            return category
    return "provider_error"


def safe_error_text(exc, secrets=(), limit=240):
    """Exception text with anything credential-shaped removed."""
    text = f"{type(exc).__name__}: {exc}"
    for s in secrets:
        if s:
            text = text.replace(s, "[redacted]")
    return _TOKEN_LIKE.sub("[redacted]", text)[:limit]


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCED_OBJECT = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.S | re.I)


def extract_json_object(text):
    """
    The JSON object inside a model answer that was NOT schema-constrained.

    Returns (candidate_text, wrapping) where wrapping says what had to be
    removed: "none", "think_block", "code_fence", "surrounding_text", or
    "no_object" (candidate_text is then the original, and parsing it will
    fail). This only SELECTS a substring -- whether it is a valid decision
    is still decided by the full schema validation downstream.
    """
    if not isinstance(text, str):
        return text, "none"
    s = text.strip()
    if s.startswith("{") and s.endswith("}"):
        return s, "none"
    wrapping = []
    if _THINK_BLOCK.search(s):
        s = _THINK_BLOCK.sub("", s).strip()
        wrapping.append("think_block")
        if s.startswith("{") and s.endswith("}"):
            return s, "+".join(wrapping)
    m = _FENCED_OBJECT.search(s)
    if m:
        return m.group(1), "+".join(wrapping + ["code_fence"])
    i, j = s.find("{"), s.rfind("}")
    if 0 <= i < j:
        return s[i:j + 1], "+".join(wrapping + ["surrounding_text"])
    return text, "no_object"


def schema_instruction(json_schema):
    """System-prompt suffix for endpoints that do not enforce a schema."""
    return ("\n\nOUTPUT FORMAT (mandatory): reply with exactly ONE JSON object "
            "and nothing else -- no prose, no markdown, no code fences. Every "
            "property listed in the schema must be present; use null for an "
            "optional value and [] for an empty list. The object must conform "
            "to this JSON Schema:\n"
            + json.dumps(json_schema, separators=(",", ":")))


class AIProvider(ABC):
    """Minimal interface every backend implements."""

    #: Short identifier reported to the UI ("anthropic", "mock", "none").
    name = "abstract"
    #: "live" (a hosted model), "local" (a model server on this machine),
    #: "test" (MockProvider) or "none".
    mode = "none"
    #: Measured record of the most recent call: latency, tokens, the model
    #: that actually served it, stop reason. Never synthesised.
    last_call = None
    #: Whether answers come from a real model API (Anthropic, an
    #: OpenAI-compatible server). MockProvider is not one.
    real_model = False

    # Request accounting, counted where the request is actually sent: a
    # provider that is configured but never called shows requests == 0.
    requests = 0
    successes = 0
    last_error_category = None
    last_error_text = None

    def _count_request(self):
        self.requests += 1

    def _count_success(self):
        self.successes += 1
        self.last_error_category = None
        self.last_error_text = None

    def _count_failure(self, category, text):
        self.failures = dict(getattr(self, "failures", None) or {})
        self.failures[category] = self.failures.get(category, 0) + 1
        self.last_error_category = category
        self.last_error_text = text

    def request_stats(self):
        return {"requests": self.requests, "successes": self.successes,
                "failures": dict(getattr(self, "failures", None) or {}),
                "last_error_category": self.last_error_category,
                "last_error": self.last_error_text}

    def unavailable_reason(self):
        """Why is_available() is False, in words; None when available."""
        return None if self.is_available() else "provider unavailable"

    @abstractmethod
    def is_available(self):
        """Whether this provider can actually service a request right now."""

    @abstractmethod
    def complete_json(self, system_prompt, user_prompt, json_schema,
                      timeout_s=None):
        """
        Return a JSON string conforming to `json_schema`.

        Raises AIProviderError on any failure. Callers are expected to fall
        back to the deterministic parser rather than surfacing the error.
        """

    def describe(self):
        return {"provider": self.name, "available": self.is_available(),
                "mode": self.mode if self.is_available() else "fallback"}

    def model_name(self):
        return getattr(self, "_model", None)


class NullProvider(AIProvider):
    """
    The provider used when no AI backend is configured.

    Reports itself unavailable so the interpreter goes straight to the
    deterministic parser. This is the default: the application works out of
    the box with no API key, and AI is an enhancement rather than a
    dependency.
    """

    name = "none"

    def __init__(self, reason=None):
        self._reason = reason or "no AI provider is configured"

    def is_available(self):
        return False

    def unavailable_reason(self):
        return self._reason

    def describe(self):
        return {"provider": self.name, "available": False, "mode": "fallback",
                "unavailable_reason": self._reason}

    def complete_json(self, system_prompt, user_prompt, json_schema,
                      timeout_s=None):
        raise AIProviderError("No AI provider is configured", "no_provider")


class MockProvider(AIProvider):
    """
    A deterministic stand-in used by tests.

    It runs the real interpreter code path — prompt in, JSON string out,
    schema validation after — without a network call, so the AI pipeline can
    be tested for real rather than mocked away at the seam that matters.
    """

    name = "mock"
    mode = "test"

    def __init__(self, response=None, fail=False, delay_s=0.0, error=None):
        """fail=True: reports itself unavailable (no provider).
        error="...": available, but every call raises (disconnected)."""
        self._response = response
        self._fail = fail
        self._error = error
        self._delay_s = delay_s
        self.calls = []
        self._model = "mock"

    def is_available(self):
        return not self._fail

    def unavailable_reason(self):
        return "mock provider configured to fail" if self._fail else None

    def complete_json(self, system_prompt, user_prompt, json_schema,
                      timeout_s=None):
        self.calls.append({"system": system_prompt, "user": user_prompt,
                           "schema": json_schema, "timeout_s": timeout_s})
        self._count_request()
        started = time.perf_counter()
        if self._delay_s:
            if timeout_s is not None and self._delay_s > timeout_s:
                time.sleep(timeout_s)
                self._count_failure("timeout", "mock timeout")
                raise AIProviderTimeout(f"mock exceeded {timeout_s} s")
            time.sleep(self._delay_s)
        if self._fail:
            self._count_failure("no_provider", "mock configured to fail")
            raise AIProviderError("Mock provider configured to fail", "no_provider")
        if self._error:
            self._count_failure("provider_error", self._error)
            raise AIProviderError(self._error)
        response = self._response(user_prompt) if callable(self._response)             else self._response
        if response is None:
            self._count_failure("empty_response", "no canned response")
            raise AIProviderError("Mock provider has no canned response",
                                  "empty_response")
        self._count_success()
        self.last_call = {"latency_ms": round((time.perf_counter() - started) * 1e3, 2),
                          "model_served": "mock", "input_tokens": None,
                          "output_tokens": None, "stop_reason": "end_turn"}
        return response if isinstance(response, str) else json.dumps(response)


class AnthropicProvider(AIProvider):
    """
    Claude backend, using the official `anthropic` Python SDK.

    Structured output is requested through `output_config.format` with the
    schema generated from ScenarioRequest, so the model is constrained to
    the exact shape the simulation accepts. The result is STILL validated
    locally afterwards — the schema constraint is an optimisation, not the
    security boundary (see src/ai/schemas.py).

    Availability requires both the SDK being installed and a credential
    being present; neither is assumed.
    """

    name = "anthropic"
    mode = "live"
    real_model = True

    def __init__(self, api_key=None, model=None, max_tokens=DEFAULT_MAX_TOKENS,
                 base_url=None):
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        # None -> the SDK default (api.anthropic.com, or ANTHROPIC_BASE_URL,
        # which the SDK reads itself).
        self._base_url = base_url or os.environ.get("ANTHROPIC_BASE_URL") or None
        self._model = model or os.environ.get("KESKUSTORI_AI_MODEL",
                                              os.environ.get("MODEL",
                                                             DEFAULT_ANTHROPIC_MODEL))
        self._effort = os.environ.get("KESKUSTORI_AI_EFFORT", DEFAULT_EFFORT)
        self._max_tokens = max_tokens
        self._fallbacks = os.environ.get("KESKUSTORI_AI_FALLBACKS",
                                         "on").strip().lower() not in (
            "off", "0", "false", "no")
        self._client: Any = None
        self._import_error = None
        self._credential_source = self._find_credential()

        try:
            import anthropic  # noqa: F401  (probe only)
            self._sdk: Any = anthropic
        except ImportError as exc:
            self._sdk = None
            self._import_error = str(exc)

    # -- availability --------------------------------------------------- #

    def _find_credential(self):
        """
        Which credential the SDK would actually use, or None.

        An unset ANTHROPIC_API_KEY does NOT mean there is no credential.
        The SDK resolves, in order: ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN,
        the profile written by `ant auth login`, then workload-identity
        federation. Checking only the first of those is why a machine that
        had signed in with the CLI would still have been told "no AI
        provider configured", and every prompt would have gone silently to
        the keyword parser with a working credential sitting on disk.

        Returns a short source name for the status endpoint, so the UI can
        say WHICH credential is in play rather than just "yes".
        """
        if self._api_key:
            return "ANTHROPIC_API_KEY"
        if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            return "ANTHROPIC_AUTH_TOKEN"
        federation_ids = ("ANTHROPIC_FEDERATION_RULE_ID",
                          "ANTHROPIC_ORGANIZATION_ID",
                          "ANTHROPIC_SERVICE_ACCOUNT_ID")
        if all(os.environ.get(v) for v in federation_ids) and (
                os.environ.get("ANTHROPIC_IDENTITY_TOKEN_FILE")
                or os.environ.get("ANTHROPIC_IDENTITY_TOKEN")):
            return "workload identity federation"
        for base in (os.environ.get("XDG_CONFIG_HOME"),
                     os.path.join(os.path.expanduser("~"), ".config")):
            if base and os.path.isdir(os.path.join(base, "anthropic")):
                return "ant auth login profile"
        return None

    def is_available(self):
        return self._sdk is not None and self._credential_source is not None

    def unavailable_reason(self):
        if self._sdk is None:
            return f"anthropic SDK not installed ({self._import_error})"
        if self._credential_source is None:
            return ("no Anthropic credential: ANTHROPIC_API_KEY is not set in "
                    "keskustori-v2x/.env or the environment (nor "
                    "ANTHROPIC_AUTH_TOKEN, an `ant auth login` profile, or "
                    "workload-identity variables)")
        return None

    def describe(self):
        info = {
            "provider": self.name,
            "available": self.is_available(),
            "model": self._model,
            "effort": self._effort,
            "max_tokens": self._max_tokens,
            "sdk_installed": self._sdk is not None,
            "sdk_version": getattr(self._sdk, "__version__", None),
            "credential_present": self._credential_source is not None,
            "credential_source": self._credential_source,
            "base_url": self._base_url,
            "mode": "live" if self.is_available() else "fallback",
            "refusal_fallbacks": self._fallbacks,
            "unavailable_reason": self.unavailable_reason(),
            "calls": self.request_stats(),
        }
        if self._import_error:
            info["import_error"] = self._import_error
        return info

    # -- request -------------------------------------------------------- #

    def _get_client(self):
        if self._client is None:
            if self._sdk is None:
                raise AIProviderError(
                    f"anthropic SDK not installed: {self._import_error}")
            # Only pass api_key when there actually is one. A bare
            # Anthropic() lets the SDK run its own resolution chain (auth
            # token, `ant auth login` profile, federation); passing
            # api_key=None explicitly is not equivalent -- it pins the
            # client to the one source we do not have.
            kwargs: dict[str, Any] = {}
            if self._api_key:
                kwargs["api_key"] = self._api_key
            if self._base_url:
                kwargs["base_url"] = self._base_url
            self._client = self._sdk.Anthropic(**kwargs)
        return self._client

    def _raise_failure(self, category, text, exc_type=AIProviderError, cause=None):
        self._count_failure(category, text)
        err = exc_type(text, category)
        if cause is not None:
            raise err from cause
        raise err

    def complete_json(self, system_prompt, user_prompt, json_schema,
                      timeout_s=None):
        if not self.is_available():
            raise AIProviderError(
                "Anthropic provider unavailable: " + (
                    self.unavailable_reason() or "unknown error"),
                "no_credential" if self._sdk is not None else "sdk_missing")

        client = self._get_client()
        if timeout_s is not None:
            # A caller with a latency budget gets exactly one attempt inside
            # it: SDK retries would multiply the wall-clock time, and the
            # caller (src/ai/runtime.py) owns what happens on failure.
            client = client.with_options(timeout=timeout_s, max_retries=0)

        kwargs: dict[str, Any] = dict(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            output_config={
                "format": {"type": "json_schema",
                           "schema": provider_schema(json_schema)},
                # Short, well-constrained structured output: low effort is
                # what keeps latency inside an interactive / 1 Hz budget.
                "effort": self._effort,
            },
        )
        started = time.perf_counter()
        self._count_request()
        try:
            if self._fallbacks:
                # Server-side refusal fallback: on a policy decline the API
                # re-runs the request on a fallback model inside the same
                # call. The model that actually served it is recorded.
                response = client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default", **kwargs)
            else:
                response = client.messages.create(**kwargs)
        except Exception as exc:                      # SDK/network/API errors
            # Deliberately broad: every failure mode here has the same
            # remedy -- fall back -- and a vendor exception must never reach
            # the request path. The category is kept so the status endpoint
            # can say WHY (authentication_error, invalid_model, ...).
            latency = round((time.perf_counter() - started) * 1e3, 2)
            category = classify_error(exc)
            self.last_call = {"latency_ms": latency, "error": type(exc).__name__,
                              "error_category": category,
                              "status_code": getattr(exc, "status_code", None),
                              "request_id": getattr(exc, "request_id", None)}
            if category == "timeout":
                self._raise_failure(category, f"no answer within {timeout_s} s",
                           AIProviderTimeout, exc)
            self._raise_failure(category, safe_error_text(exc, (self._api_key,)),
                       cause=exc)

        usage = getattr(response, "usage", None)
        stop_reason = getattr(response, "stop_reason", None)
        self.last_call = {
            "latency_ms": round((time.perf_counter() - started) * 1e3, 2),
            "model_requested": self._model,
            "model_served": getattr(response, "model", None),
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "stop_reason": stop_reason,
            "request_id": getattr(response, "_request_id", None),
        }
        # A refusal is a successful HTTP call with no usable content; treat
        # it as a provider failure so the fallback runs.
        if stop_reason == "refusal":
            self._raise_failure("refusal", "Model declined to answer the request")
        # So is a truncated one: hitting the output cap returns valid HTTP
        # and HALF an object.
        if stop_reason == "max_tokens":
            self._raise_failure("truncated",
                       f"Model hit the {self._max_tokens}-token output cap "
                       "before completing the object")

        text = next(
            (block.text for block in getattr(response, "content", [])
             if getattr(block, "type", None) == "text"),
            None,
        )
        if not text:
            self._raise_failure("empty_response", "Model returned no text content")
        self._count_success()
        return text


class OpenAICompatibleProvider(AIProvider):
    """
    Backend for the OpenAI Chat Completions API and anything that speaks it
    (Azure OpenAI, vLLM, LM Studio, Ollama's compatibility endpoint, ...).

    Included so "configure a provider later" is a real, tested path for more
    than one vendor: point OPENAI_BASE_URL at any compatible server, set
    OPENAI_API_KEY, and nothing else in the application changes.

    Structured output is requested via `response_format: json_schema` with
    the schema generated from ScenarioRequest. As with the Anthropic
    backend, that is an optimisation -- the result is still validated
    locally, which is the actual boundary (see src/ai/schemas.py).
    """

    name = "openai"
    real_model = True

    def __init__(self, api_key=None, model=None, base_url=None,
                 max_tokens=DEFAULT_MAX_TOKENS):
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        configured_base = base_url or os.environ.get("OPENAI_BASE_URL")
        self._native_openai = not configured_base or configured_base.rstrip(
            "/") == DEFAULT_OPENAI_BASE_URL
        self._model_configured = bool(model or os.environ.get("KESKUSTORI_AI_MODEL")
                                      or os.environ.get("MODEL"))
        self._model = model or os.environ.get("KESKUSTORI_AI_MODEL",
                                              os.environ.get("MODEL",
                                                             DEFAULT_OPENAI_MODEL))
        self._base_url = configured_base
        self._max_tokens = max_tokens
        self._service_tier = None
        self._service_tier_error = None
        if self._native_openai:
            tier = (os.environ.get("OPENAI_SERVICE_TIER")
                    or os.environ.get("KESKUSTORI_OPENAI_SERVICE_TIER")
                    or "").strip().lower()
            if tier in ("", "auto", "default"):
                self._service_tier = tier or None
            elif tier in ("priority", "fast", "flex"):
                self._service_tier = "priority" if tier == "fast" else tier
            else:
                self._service_tier_error = (
                    "OPENAI_SERVICE_TIER must be auto, default, fast, "
                    "priority, or flex")
        # gpt-6-luna documents reasoning_effort none | low | medium (its
        # default) | high | xhigh | max -- NOT "minimal" (that was GPT-5's).
        # "none" is the lowest documented level and is SENT as "none": left
        # out, the model would reason at medium. "" / "off" / "default"
        # leave the field out. Other values are passed through untouched for
        # other models; a value the model rejects fails the request, which
        # falls back like any other provider error.
        self._reasoning_effort = (
            os.environ.get("KESKUSTORI_AI_EFFORT", DEFAULT_OPENAI_EFFORT).strip().lower()
            if self._native_openai else None)
        # set by get_provider when the configuration contradicts itself; no
        # request is ever sent while it is set
        self._config_error: str | None = None
        # response_format=json_schema is sent unless switched off. Servers
        # that do not enforce it get the schema in the system prompt
        # instead; the answer is validated locally either way.
        self.structured_output = os.environ.get(
            "KESKUSTORI_AI_STRUCTURED_OUTPUT", "on").strip().lower() not in (
            "off", "0", "false", "no")
        self._client: Any = None
        self._import_error = None
        try:
            import openai  # noqa: F401  (probe only)
            self._sdk: Any = openai
        except ImportError as exc:
            self._sdk = None
            self._import_error = str(exc)

    # Request hooks for subclasses (OpenRouter): extra JSON body fields and
    # extra HTTP headers. Neither may carry a credential.
    def _extra_body(self):
        return None

    def _default_headers(self):
        return None

    @property
    def mode(self):
        """'local' for a model server on this machine, else 'live'."""
        base = (self._base_url or "").lower()
        return "local" if any(h in base for h in ("localhost", "127.0.0.1",
                                                   "0.0.0.0", "[::1]")) else "live"

    def is_available(self):
        return self.unavailable_reason() is None

    def unavailable_reason(self):
        if self._config_error:
            return self._config_error
        if self._service_tier_error:
            return self._service_tier_error
        if self._sdk is None:
            return f"openai SDK not installed ({self._import_error})"
        if self.mode == "local":
            # A local server (Ollama, LM Studio, vLLM) needs no real key, but
            # the default hosted model name means nothing to it.
            if not self._model_configured:
                return ("OPENAI_BASE_URL points at a local server but "
                        "KESKUSTORI_AI_MODEL does not name a model it serves")
            return None
        if not self._api_key:
            return ("no OPENAI_API_KEY for the hosted endpoint "
                    f"{self._base_url or 'api.openai.com'}")
        return None

    def describe(self):
        info = {
            "provider": self.name,
            "available": self.is_available(),
            "model": self._model,
            "sdk_installed": self._sdk is not None,
            "credential_present": bool(self._api_key),
            "mode": self.mode if self.is_available() else "fallback",
            "structured_output": self.structured_output,
            "native_openai": self._native_openai,
            "service_tier": self._service_tier,
            "reasoning_effort": self._reasoning_effort,
            "unavailable_reason": self.unavailable_reason(),
            "calls": self.request_stats(),
        }
        if self._base_url:
            info["base_url"] = self._base_url
        if self._import_error:
            info["import_error"] = self._import_error
        return info

    def _request_options(self):
        """Native OpenAI-only request fields; compatibility gateways opt out."""
        if not self._native_openai:
            return {}
        options: dict[str, Any] = {
            "max_completion_tokens": self._max_tokens}
        if self._service_tier not in (None, "auto", "default"):
            options["service_tier"] = self._service_tier
        if self._reasoning_effort not in (None, "", "off", "default"):
            options["reasoning_effort"] = self._reasoning_effort
        return options

    def _get_client(self):
        if self._client is None:
            if self._sdk is None:
                raise AIProviderError(
                    f"openai SDK not installed: {self._import_error}", "sdk_missing")
            kwargs: dict[str, Any] = {
                "api_key": self._api_key or "not-needed-for-local"}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            headers = self._default_headers()
            if headers:
                kwargs["default_headers"] = headers
            self._client = self._sdk.OpenAI(**kwargs)
        return self._client

    def _raise_failure(self, category, text, exc_type=AIProviderError, cause=None):
        self._count_failure(category, text)
        err = exc_type(text, category)
        if cause is not None:
            raise err from cause
        raise err

    def complete_json(self, system_prompt, user_prompt, json_schema,
                      timeout_s=None):
        if not self.is_available():
            raise AIProviderError(
                "OpenAI-compatible provider unavailable: " + (
                    self.unavailable_reason() or "unknown error"),
                "no_credential")

        client = self._get_client()
        if timeout_s is not None:
            client = client.with_options(timeout=timeout_s, max_retries=0)
        kwargs: dict[str, Any] = dict(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[
                {"role": "system", "content": system_prompt if self.structured_output
                 # in the prompt the FULL schema, bounds included: nothing
                 # is enforcing it server-side, so the model should see them
                 else system_prompt + schema_instruction(json_schema)},
                {"role": "user", "content": user_prompt},
            ],
        )
        if self._native_openai:
            kwargs.pop("max_tokens")
            kwargs.update(self._request_options())
        if self.structured_output:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "schema": provider_schema(json_schema),
                    "strict": False,
                },
            }
        extra = self._extra_body()
        if extra:
            kwargs["extra_body"] = extra
        started = time.perf_counter()
        self._count_request()
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Same rationale as the Anthropic backend: one remedy (fall
            # back), and a vendor exception must never reach the caller.
            category = classify_error(exc)
            headers = getattr(getattr(exc, "response", None), "headers", None) or {}
            self.last_call = {"latency_ms": round((time.perf_counter() - started) * 1e3, 2),
                              "error": type(exc).__name__, "error_category": category,
                              "status_code": getattr(exc, "status_code", None),
                              "request_id": getattr(exc, "request_id", None),
                              "retry_after_s": _retry_after(headers)}
            if category == "timeout":
                self._raise_failure(category, f"no answer within {timeout_s} s",
                                    AIProviderTimeout, exc)
            self._raise_failure(category, safe_error_text(exc, (self._api_key,)),
                                cause=exc)

        latency = round((time.perf_counter() - started) * 1e3, 2)
        usage = getattr(response, "usage", None)
        extra_fields = getattr(response, "model_extra", None) or {}
        self.last_call = {
            "latency_ms": latency,
            "model_requested": self._model,
            "model_served": getattr(response, "model", None),
            "input_tokens": getattr(usage, "prompt_tokens", None),
            "output_tokens": getattr(usage, "completion_tokens", None),
            "stop_reason": None,
            # the transport request id when the server sends one, else the
            # completion's own id (OpenRouter: the "gen-..." generation id)
            "request_id": (getattr(response, "_request_id", None)
                           or getattr(response, "id", None)),
            "response_id": getattr(response, "id", None),
            "upstream_provider": extra_fields.get("provider"),
            # the tier the server says it USED, which need not be the one
            # requested (OPENAI_SERVICE_TIER=fast is sent as "priority")
            "service_tier": getattr(response, "service_tier", None),
        }
        # OpenRouter can report an upstream failure as an error BODY with
        # HTTP 200 (no choices); the SDK raises nothing for that.
        body_error = extra_fields.get("error")
        choices = getattr(response, "choices", None)
        if body_error or not choices:
            err = body_error if isinstance(body_error, dict) else {}
            category = category_for_status(err.get("code")) or "malformed_response"
            self.last_call.update(error="error_body" if body_error else "no_choices",
                                  error_category=category, status_code=err.get("code"))
            self._raise_failure(category, safe_error_text(
                RuntimeError(f"provider returned no choices: {err.get('message', '')}"),
                (self._api_key,)))
        try:
            choice = choices[0]
            text = choice.message.content
            finish = getattr(choice, "finish_reason", None)
        except (AttributeError, IndexError, TypeError) as exc:
            self._raise_failure("malformed_response",
                                f"Malformed provider response: {exc}", cause=exc)
        self.last_call["stop_reason"] = finish
        if finish == "error":
            err = (getattr(choice, "model_extra", None) or {}).get("error") or {}
            category = category_for_status(err.get("code")) or "provider_error"
            self.last_call.update(error_category=category, status_code=err.get("code"))
            self._raise_failure(category, "upstream model error during generation")
        if finish == "length":
            self._raise_failure("truncated", "Model hit the output cap before completing")
        if not text:
            self._raise_failure("empty_response", "Model returned no text content")
        if not self.structured_output:
            text, wrapping = extract_json_object(text)
            self.last_call["response_wrapping"] = wrapping
        self._count_success()
        return text


def _retry_after(headers):
    """Retry-After in seconds from a response's headers, or None."""
    try:
        value = headers.get("retry-after")
        return float(value) if value is not None else None
    except (TypeError, ValueError, AttributeError):
        return None


class OpenRouterProvider(OpenAICompatibleProvider):
    """
    OpenRouter (https://openrouter.ai/api/v1) through its OpenAI-compatible
    Chat Completions API, using the same OpenAI SDK path as above.

    Credential: OPENROUTER_API_KEY (or OPENAI_API_KEY when OPENAI_BASE_URL
    already points at openrouter.ai -- the older way of configuring it).
    It is read from the environment only and never reported back: describe()
    says which variable supplied it, not its value.

    Structured output: OFF by default (KESKUSTORI_AI_STRUCTURED_OUTPUT=on
    turns it on for models whose OpenRouter listing supports it). The free
    Nemotron endpoint does not list response_format, so the schema goes in
    the system prompt and the answer is extracted and then validated by
    parse_decision -> AIDecisionValidator exactly like any other source.
    """

    name = "openrouter"
    real_model = True

    def __init__(self, api_key=None, model=None, base_url=None,
                 max_tokens=DEFAULT_MAX_TOKENS):
        env_base = os.environ.get("OPENAI_BASE_URL") or ""
        legacy = "openrouter.ai" in env_base.lower()
        base = (base_url or os.environ.get("OPENROUTER_BASE_URL")
                or (env_base if legacy else None) or DEFAULT_OPENROUTER_BASE_URL)
        if api_key:
            key, source = api_key, "argument"
        elif os.environ.get("OPENROUTER_API_KEY"):
            key, source = os.environ["OPENROUTER_API_KEY"], "OPENROUTER_API_KEY"
        elif legacy and os.environ.get("OPENAI_API_KEY"):
            key, source = os.environ["OPENAI_API_KEY"], "OPENAI_API_KEY"
        else:
            key, source = None, None
        model = (model or os.environ.get("KESKUSTORI_AI_MODEL")
                 or os.environ.get("MODEL") or DEFAULT_OPENROUTER_MODEL)
        super().__init__(api_key=key, model=model, base_url=base,
                         max_tokens=max_tokens)
        # the base class falls back to OPENAI_API_KEY; an OpenAI key must
        # never be sent to OpenRouter, so pin what was resolved above
        self._api_key = key
        self._credential_source = source
        self._model_configured = True
        self.structured_output = os.environ.get(
            "KESKUSTORI_AI_STRUCTURED_OUTPUT", "off").strip().lower() in (
            "on", "1", "true", "yes")
        self._effort = os.environ.get("KESKUSTORI_AI_EFFORT", DEFAULT_EFFORT).strip().lower()
        self._native_openai = False

    @property
    def mode(self):
        return "live"                       # a hosted gateway, always

    def unavailable_reason(self):
        if self._sdk is None:
            return f"openai SDK not installed ({self._import_error})"
        if not self._api_key:
            return ("OpenRouter credentials unavailable: OPENROUTER_API_KEY is not "
                    "set in keskustori-v2x/.env or the environment")
        return None

    def _extra_body(self):
        # Reasoning models: keep the reasoning budget low (an interactive /
        # sub-Hz decision loop) and do not ship the reasoning text back.
        if self._effort in ("", "none", "off"):
            return None
        return {"reasoning": {"effort": self._effort, "exclude": True}}

    def _default_headers(self):
        return {"X-Title": "Keskustori V2X"}     # OpenRouter app attribution

    def describe(self):
        info = super().describe()
        info.update(provider=self.name, base_url=self._base_url,
                    credential_source=self._credential_source,
                    reasoning_effort=self._effort)
        return info


def get_provider(name=None):
    """
    Build the configured provider.

    Selection order:
      1. explicit `name` argument
      2. the KESKUSTORI_AI_PROVIDER environment variable
      3. "anthropic" if ANY Anthropic credential the SDK would accept is
         present -- an API key, an auth token, a signed-in `ant auth login`
         profile, or federation variables (see
         AnthropicProvider._find_credential). Checking only
         ANTHROPIC_API_KEY here meant a machine with a working CLI login
         still resolved to NullProvider.
      4. "openrouter" if OPENROUTER_API_KEY is present or OPENAI_BASE_URL
         points at openrouter.ai
      5. "openai" if OPENAI_API_KEY is present
      6. otherwise "none"

    An inferred "openai" (step 5) with OPENAI_BASE_URL at openrouter.ai
    resolves to the OpenRouter backend (same API, but OpenRouter's key and
    request shape). An EXPLICIT "openai" never does: with that base URL it
    returns an OpenAI provider that reports the conflict and sends nothing.

    A `.env` file beside the project root is read first (without overriding
    anything already exported), so enabling AI later is a matter of adding
    one line to it and restarting — no code change.

    Always returns a provider object — never raises — so start-up cannot be
    broken by AI configuration.
    """
    load_dotenv()

    anthropic_probe = AnthropicProvider()
    explicit = name or os.environ.get("KESKUSTORI_AI_PROVIDER")
    openrouter_base = "openrouter.ai" in (os.environ.get("OPENAI_BASE_URL") or "").lower()
    choice = (explicit
              or ("anthropic" if anthropic_probe.is_available() else None)
              or ("openrouter" if (os.environ.get("OPENROUTER_API_KEY")
                                   or openrouter_base) else None)
              or ("openai" if (os.environ.get("OPENAI_API_KEY")
                               or os.environ.get("OPENAI_BASE_URL")) else None)
              or "none")
    choice = choice.strip().lower()

    if choice == "anthropic":
        return anthropic_probe
    if choice == "openai" and explicit and openrouter_base:
        # Explicitly asked for OpenAI, but OPENAI_BASE_URL still points at
        # OpenRouter (the older OpenRouter configuration). Do not quietly
        # serve OpenRouter under the name "openai", and do not send
        # OPENAI_API_KEY -- which in that configuration may be an
        # OpenRouter key -- to api.openai.com: report it and send nothing.
        provider = OpenAICompatibleProvider(base_url=DEFAULT_OPENAI_BASE_URL)
        provider._config_error = (
            "KESKUSTORI_AI_PROVIDER=openai but OPENAI_BASE_URL points at "
            "openrouter.ai: remove OPENAI_BASE_URL for native OpenAI, or set "
            "KESKUSTORI_AI_PROVIDER=openrouter")
        return provider
    if choice == "openrouter" or (choice == "openai" and openrouter_base):
        return OpenRouterProvider()
    if choice in ("openai", "openai-compatible", "azure", "local"):
        return OpenAICompatibleProvider()
    if choice == "mock":
        return MockProvider()
    if explicit:
        return NullProvider(f"KESKUSTORI_AI_PROVIDER / name set to {choice!r}")
    # Nothing configured: say exactly what was looked for.
    return NullProvider("no provider credential found -- "
                        + (anthropic_probe.unavailable_reason() or "")
                        + "; no OPENROUTER_API_KEY, OPENAI_API_KEY or "
                        "OPENAI_BASE_URL either")
