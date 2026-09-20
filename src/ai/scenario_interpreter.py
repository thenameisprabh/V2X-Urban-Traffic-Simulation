"""
Natural language -> validated ScenarioRequest.

    user prompt
        -> AI provider (JSON only, schema-constrained)
        -> local schema validation
        -> ScenarioRequest
        -> [ScenarioManager -> SimulationEngine]

If the AI provider is unavailable, its output fails validation, or the call
errors, the same prompt goes to a deterministic keyword parser
(src/prompt_parser.py) which produces a ScenarioRequest through the SAME
validation. The application therefore behaves identically in structure with
or without AI — only the quality of the interpretation changes.

Nothing in this module executes anything. It returns data.
"""

import json

from pydantic import ValidationError

from .provider import AIProviderError, get_provider
from .schemas import ScenarioRequest, scenario_json_schema


SYSTEM_PROMPT = """\
You convert a person's description of a city traffic situation into a \
structured scenario for a V2X traffic simulator.

Return ONLY the scenario object. Do not explain, do not add commentary.

Guidance for choosing values:
- vehicle_count / pedestrian_count: pick numbers that match the wording. \
"a few" is roughly 5-10, "normal"/"some" 15-25, "heavy"/"busy"/"rush hour" \
40-70, "gridlock"/"extreme" 80-110. Pedestrians are usually fewer than \
vehicles unless the request is specifically about people on foot.
- emergency_vehicle: true whenever the request mentions an ambulance, fire \
engine, police response, emergency, or vehicles yielding to one.
- location: use a place name the person actually mentioned. If they say \
"the central intersection", "downtown" or similar, use "central intersection". \
Leave it null if no place is mentioned.
- requested_events: list what the person wants to SEE happen. Include \
vehicle_yielding when they ask for cars to give way, signal_priority when \
they mention traffic lights changing for an emergency vehicle, and \
pedestrian_crossing when they ask about people crossing the road.
- clear_existing: true only if the request implies starting over \
("clear the map", "reset and ...", "only an ambulance").

Available locations on this map:
{locations}
"""


class InterpretationResult:
    """
    What the interpreter produced, and how.

    `source` is the honest record of which path ran:
      "ai"       — the provider returned JSON that validated
      "fallback" — the deterministic parser produced it
    `notes` explains why, when the AI path was not used.
    """

    __slots__ = ("scenario", "source", "provider", "notes", "raw_response")

    def __init__(self, scenario, source, provider, notes=None, raw_response=None):
        self.scenario = scenario
        self.source = source
        self.provider = provider
        self.notes = notes or []
        self.raw_response = raw_response

    def to_dict(self):
        return {
            "scenario": self.scenario.model_dump(mode="json"),
            "summary":  self.scenario.summary(),
            "source":   self.source,
            "provider": self.provider,
            "notes":    self.notes,
        }


class ScenarioInterpreter:
    """
    Turns a prompt into a validated ScenarioRequest.

    Args:
        provider:        an AIProvider. Defaults to whatever get_provider()
                         resolves from the environment.
        fallback_parser: object with `.to_scenario_request(prompt)`.
                         Defaults to src.prompt_parser.PromptParser.
        road_network:    optional RoadNetwork, used only to tell the model
                         which place names exist on this map.
    """

    def __init__(self, provider=None, fallback_parser=None, road_network=None):
        self.provider = provider if provider is not None else get_provider()
        if fallback_parser is None:
            from ..prompt_parser import PromptParser
            fallback_parser = PromptParser()
        self.fallback_parser = fallback_parser
        self.road_network = road_network

    # ------------------------------------------------------------------ #

    def describe(self):
        """
        Honest, complete account of the AI layer's current state.

        Includes what would have to change to turn a real provider on, so
        the status endpoint answers "is AI running?" and "how do I run it?"
        in one place rather than leaving the second to documentation.
        """
        info = dict(self.provider.describe())
        info["fallback"] = "deterministic keyword parser"
        info["fallback_active"] = not self.provider.is_available()
        info["supported_providers"] = ["anthropic", "openai", "none"]
        info["configuration"] = {
            "env_file": ".env (read at start-up, never overrides the shell)",
            "anthropic": ("ANTHROPIC_API_KEY=... , or ANTHROPIC_AUTH_TOKEN, or "
                          "a signed-in `ant auth login` profile -- any of the "
                          "credential sources the Anthropic SDK resolves. "
                          "Optionally KESKUSTORI_AI_MODEL and "
                          "KESKUSTORI_AI_EFFORT"),
            "openai": ("OPENAI_API_KEY=... , optionally OPENAI_BASE_URL for any "
                       "OpenAI-compatible server, and KESKUSTORI_AI_MODEL"),
            "force": "KESKUSTORI_AI_PROVIDER=anthropic|openai|none",
        }
        return info

    def interpret(self, prompt):
        """
        Interpret `prompt`. Never raises for AI-side problems — an
        unavailable or misbehaving provider produces a fallback result with
        the reason recorded in `notes`.
        """
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("Prompt must not be empty")

        notes = []

        if self.provider.is_available():
            try:
                raw = self.provider.complete_json(
                    self._system_prompt(), prompt, scenario_json_schema())
                scenario = self._validate(raw)
                return InterpretationResult(
                    scenario, "ai", self.provider.name, notes, raw)
            except AIProviderError as exc:
                notes.append(f"AI provider failed ({exc}); used deterministic parser")
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                # The model answered but produced something the schema
                # rejects. This is exactly the case the validation boundary
                # exists for: the invalid object is discarded, never
                # executed, and the deterministic parser takes over.
                notes.append(f"AI response failed schema validation ({exc}); "
                             "used deterministic parser")
        else:
            notes.append(f"AI provider '{self.provider.name}' unavailable; "
                         "used deterministic parser")

        scenario = self.fallback_parser.to_scenario_request(prompt)
        return InterpretationResult(scenario, "fallback", self.provider.name, notes)

    # ------------------------------------------------------------------ #

    def _system_prompt(self):
        if self.road_network is not None:
            locations = "\n".join(
                f"- {loc['name']} (id: {loc['id']})"
                for loc in self.road_network.list_locations()
            )
        else:
            locations = "- central intersection"
        return SYSTEM_PROMPT.format(locations=locations)

    @staticmethod
    def _validate(raw):
        """
        Parse and validate a provider's JSON response.

        `extra="forbid"` on ScenarioRequest means an unexpected key is a hard
        failure rather than being silently ignored — a model that invents a
        field is treated as a failed interpretation, not a partial success.
        """
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", errors="replace")
        data = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object, got {type(data).__name__}")
        return ScenarioRequest.model_validate(data)
