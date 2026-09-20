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
from abc import ABC, abstractmethod
from pathlib import Path


# Default model. Claude Opus 5 is the current flagship; override with
# KESKUSTORI_AI_MODEL if a different one is wanted.
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5"

# Default model for the OpenAI-compatible backend. Overridable with
# KESKUSTORI_AI_MODEL, the same variable the Anthropic backend uses.
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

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
    if path is None:
        path = Path(__file__).resolve().parents[2] / ".env"
    path = Path(path)
    loaded = []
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
    """Raised when a provider is configured but the call fails."""


class AIProvider(ABC):
    """Minimal interface every backend implements."""

    #: Short identifier reported to the UI ("anthropic", "mock", "none").
    name = "abstract"

    @abstractmethod
    def is_available(self):
        """Whether this provider can actually service a request right now."""

    @abstractmethod
    def complete_json(self, system_prompt, user_prompt, json_schema):
        """
        Return a JSON string conforming to `json_schema`.

        Raises AIProviderError on any failure. Callers are expected to fall
        back to the deterministic parser rather than surfacing the error.
        """

    def describe(self):
        return {"provider": self.name, "available": self.is_available()}


class NullProvider(AIProvider):
    """
    The provider used when no AI backend is configured.

    Reports itself unavailable so the interpreter goes straight to the
    deterministic parser. This is the default: the application works out of
    the box with no API key, and AI is an enhancement rather than a
    dependency.
    """

    name = "none"

    def is_available(self):
        return False

    def complete_json(self, system_prompt, user_prompt, json_schema):
        raise AIProviderError("No AI provider is configured")


class MockProvider(AIProvider):
    """
    A deterministic stand-in used by tests.

    It runs the real interpreter code path — prompt in, JSON string out,
    schema validation after — without a network call, so the AI pipeline can
    be tested for real rather than mocked away at the seam that matters.
    """

    name = "mock"

    def __init__(self, response=None, fail=False):
        self._response = response
        self._fail = fail
        self.calls = []

    def is_available(self):
        return not self._fail

    def complete_json(self, system_prompt, user_prompt, json_schema):
        self.calls.append({"system": system_prompt, "user": user_prompt})
        if self._fail:
            raise AIProviderError("Mock provider configured to fail")
        if self._response is None:
            raise AIProviderError("Mock provider has no canned response")
        if isinstance(self._response, str):
            return self._response
        return json.dumps(self._response)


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

    def __init__(self, api_key=None, model=None, max_tokens=DEFAULT_MAX_TOKENS):
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._model = model or os.environ.get("KESKUSTORI_AI_MODEL",
                                              DEFAULT_ANTHROPIC_MODEL)
        self._effort = os.environ.get("KESKUSTORI_AI_EFFORT", DEFAULT_EFFORT)
        self._max_tokens = max_tokens
        self._client = None
        self._import_error = None
        self._credential_source = self._find_credential()

        try:
            import anthropic  # noqa: F401  (probe only)
            self._sdk = anthropic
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

    def describe(self):
        info = {
            "provider": self.name,
            "available": self.is_available(),
            "model": self._model,
            "effort": self._effort,
            "max_tokens": self._max_tokens,
            "sdk_installed": self._sdk is not None,
            "credential_present": self._credential_source is not None,
            "credential_source": self._credential_source,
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
            self._client = (self._sdk.Anthropic(api_key=self._api_key)
                            if self._api_key else self._sdk.Anthropic())
        return self._client

    def complete_json(self, system_prompt, user_prompt, json_schema):
        if not self.is_available():
            raise AIProviderError(
                "Anthropic provider unavailable: "
                f"sdk_installed={self._sdk is not None}, "
                f"credential_present={self._credential_source is not None}")

        client = self._get_client()

        try:
            response = client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                output_config={
                    "format": {
                        "type": "json_schema",
                        "schema": json_schema,
                    },
                    # Ten enumerated fields from one sentence is extraction,
                    # not reasoning. Low effort is what keeps an interactive
                    # prompt box interactive.
                    "effort": self._effort,
                },
            )
        except Exception as exc:                      # SDK/network/API errors
            # Deliberately broad: every failure mode here has the same
            # remedy — fall back to the deterministic parser — and the
            # interpreter must never propagate a vendor exception into the
            # request path. The message is preserved for the UI.
            raise AIProviderError(f"{type(exc).__name__}: {exc}") from exc

        # A refusal is a successful HTTP call with no usable content; treat
        # it as a provider failure so the fallback runs.
        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason == "refusal":
            raise AIProviderError("Model declined to answer the request")
        # So is a truncated one. Hitting the output cap returns valid HTTP
        # and a text block holding HALF an object, which would surface a
        # layer up as a confusing JSON parse error instead of the real
        # cause. Named here so the status panel can report what happened.
        if stop_reason == "max_tokens":
            raise AIProviderError(
                f"Model hit the {self._max_tokens}-token output cap before "
                "completing the scenario object")

        text = next(
            (block.text for block in getattr(response, "content", [])
             if getattr(block, "type", None) == "text"),
            None,
        )
        if not text:
            raise AIProviderError("Model returned no text content")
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

    def __init__(self, api_key=None, model=None, base_url=None,
                 max_tokens=DEFAULT_MAX_TOKENS):
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._model = model or os.environ.get("KESKUSTORI_AI_MODEL",
                                              DEFAULT_OPENAI_MODEL)
        self._base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self._max_tokens = max_tokens
        self._client = None
        self._import_error = None
        try:
            import openai  # noqa: F401  (probe only)
            self._sdk = openai
        except ImportError as exc:
            self._sdk = None
            self._import_error = str(exc)

    def is_available(self):
        return self._sdk is not None and bool(self._api_key)

    def describe(self):
        info = {
            "provider": self.name,
            "available": self.is_available(),
            "model": self._model,
            "sdk_installed": self._sdk is not None,
            "credential_present": bool(self._api_key),
        }
        if self._base_url:
            info["base_url"] = self._base_url
        if self._import_error:
            info["import_error"] = self._import_error
        return info

    def _get_client(self):
        if self._client is None:
            if self._sdk is None:
                raise AIProviderError(
                    f"openai SDK not installed: {self._import_error}")
            kwargs = {"api_key": self._api_key}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            self._client = self._sdk.OpenAI(**kwargs)
        return self._client

    def complete_json(self, system_prompt, user_prompt, json_schema):
        if not self.is_available():
            raise AIProviderError(
                "OpenAI-compatible provider unavailable: "
                f"sdk_installed={self._sdk is not None}, "
                f"credential_present={bool(self._api_key)}")

        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self._model,
                max_tokens=self._max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "scenario_request",
                        "schema": json_schema,
                        "strict": False,
                    },
                },
            )
        except Exception as exc:
            # Same rationale as the Anthropic backend: every failure here
            # has one remedy (fall back to the deterministic parser), and a
            # vendor exception must never reach the request path.
            raise AIProviderError(f"{type(exc).__name__}: {exc}") from exc

        try:
            text = response.choices[0].message.content
        except (AttributeError, IndexError) as exc:
            raise AIProviderError(f"Malformed provider response: {exc}") from exc
        if not text:
            raise AIProviderError("Model returned no text content")
        return text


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
      4. "openai" if OPENAI_API_KEY is present
      5. otherwise "none"

    A `.env` file beside the project root is read first (without overriding
    anything already exported), so enabling AI later is a matter of adding
    one line to it and restarting — no code change.

    Always returns a provider object — never raises — so start-up cannot be
    broken by AI configuration.
    """
    load_dotenv()

    choice = (name
              or os.environ.get("KESKUSTORI_AI_PROVIDER")
              or ("anthropic" if AnthropicProvider().is_available() else None)
              or ("openai" if os.environ.get("OPENAI_API_KEY") else None)
              or "none")
    choice = choice.strip().lower()

    if choice == "anthropic":
        return AnthropicProvider()
    if choice in ("openai", "openai-compatible", "azure", "local"):
        return OpenAICompatibleProvider()
    if choice == "mock":
        return MockProvider()
    return NullProvider()
