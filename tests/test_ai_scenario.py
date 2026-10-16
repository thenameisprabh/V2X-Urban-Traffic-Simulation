"""
The prompt -> scenario -> simulation pipeline.

Covers the whole chain and, importantly, its FAILURE modes: the value of
this design is that a model can only ever produce validated data, and that
the application keeps working when the model is absent or wrong.

    natural language
        -> ScenarioInterpreter (AI provider, or deterministic parser)
        -> ScenarioRequest (schema-validated)
        -> ScenarioManager.execute
        -> real engine state
"""

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ai import (
    MockProvider,
    NullProvider,
    ScenarioInterpreter,
    ScenarioRequest,
    ScenarioType,
    get_provider,
    scenario_json_schema,
)
from src.prompt_parser import PromptParser
from src.road_network import RoadNetwork
from src.scenario_manager import ScenarioManager
from src.simulation_engine import SimulationEngine

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"


@pytest.fixture
def road_network():
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    return rn


@pytest.fixture
def engine(road_network):
    return SimulationEngine(road_network)


VALID_AI_RESPONSE = {
    "scenario_type": "emergency_response",
    "traffic_density": "heavy",
    "vehicle_count": 35,
    "pedestrian_count": 15,
    "emergency_vehicle": True,
    "emergency_type": "ambulance",
    "location": "central intersection",
    "duration": 90,
    "weather": "clear",
    "requested_events": ["emergency_dispatch", "vehicle_yielding", "signal_priority"],
    "clear_existing": True,
}


# ------------------------------------------------------------------ #
# The schema is the security boundary                                #
# ------------------------------------------------------------------ #

def test_unknown_fields_are_rejected_not_ignored():
    """A model that invents a field is a failed interpretation. Silently
    dropping the extra key would let a malformed response through as a
    partial success."""
    payload = dict(VALID_AI_RESPONSE, command="rm -rf /", eval="__import__('os')")
    with pytest.raises(ValidationError):
        ScenarioRequest.model_validate(payload)


def test_out_of_range_values_are_rejected():
    for field, value in [("vehicle_count", 100000), ("pedestrian_count", -3),
                         ("duration", 999999)]:
        with pytest.raises(ValidationError):
            ScenarioRequest.model_validate(dict(VALID_AI_RESPONSE, **{field: value}))


def test_enum_fields_reject_free_text():
    for field in ("scenario_type", "traffic_density", "emergency_type", "weather"):
        with pytest.raises(ValidationError):
            ScenarioRequest.model_validate(
                dict(VALID_AI_RESPONSE, **{field: "anything_else"}))


def test_location_is_stripped_to_a_plain_place_name():
    """`location` is the one open string field. It is reduced to letters,
    digits and simple separators, then resolved against the map's own list
    of junctions before use."""
    scenario = ScenarioRequest.model_validate(
        dict(VALID_AI_RESPONSE, location="../../etc/passwd; DROP TABLE roads"))
    assert "/" not in scenario.location
    assert ";" not in scenario.location


def test_schema_is_generated_from_the_model():
    """The schema the model is constrained by and the schema the response
    is validated against must be the same object, or they can drift."""
    schema = scenario_json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(ScenarioRequest.model_fields)
    assert "$defs" not in schema
    json.dumps(schema)   # must be serialisable for the API call


# ------------------------------------------------------------------ #
# The AI path                                                        #
# ------------------------------------------------------------------ #

def test_ai_response_is_used_when_it_validates(road_network):
    interp = ScenarioInterpreter(provider=MockProvider(VALID_AI_RESPONSE),
                                 road_network=road_network)
    result = interp.interpret("send an ambulance downtown through heavy traffic")

    assert result.source == "ai"
    assert result.scenario.vehicle_count == 35
    assert result.scenario.emergency_vehicle is True
    assert result.notes == []


def test_the_model_is_told_which_places_exist(road_network):
    """The prompt lists the map's own junctions, so the model cannot invent
    a destination the simulation does not have."""
    provider = MockProvider(VALID_AI_RESPONSE)
    interp = ScenarioInterpreter(provider=provider, road_network=road_network)
    interp.interpret("anything")

    system_prompt = provider.calls[0]["system"]
    assert "Keskustori Square" in system_prompt
    assert "intersection_main" in system_prompt


# ------------------------------------------------------------------ #
# Fallback — the feature must never be a single point of failure     #
# ------------------------------------------------------------------ #

def test_unavailable_provider_falls_back_and_says_so(road_network):
    interp = ScenarioInterpreter(provider=NullProvider(), road_network=road_network)
    result = interp.interpret("create heavy traffic downtown")

    assert result.source == "fallback"
    assert isinstance(result.scenario, ScenarioRequest)
    assert result.notes and "unavailable" in result.notes[0]


def test_provider_error_falls_back(road_network):
    interp = ScenarioInterpreter(provider=MockProvider(fail=True),
                                 road_network=road_network)
    result = interp.interpret("create heavy traffic downtown")
    assert result.source == "fallback"


def test_invalid_ai_output_is_discarded_and_never_executed(road_network, engine):
    """The whole point of the validation boundary: a malformed model
    response must not reach the simulation at all."""
    interp = ScenarioInterpreter(
        provider=MockProvider({"vehicle_count": 10 ** 9, "shell": "rm -rf /"}),
        road_network=road_network)
    result = interp.interpret("spawn some traffic")

    assert result.source == "fallback"
    assert "schema validation" in result.notes[0]
    assert result.scenario.vehicle_count <= 120

    outcome = ScenarioManager().execute(result.scenario, engine)
    assert outcome["status"] == "ok"
    assert len(engine.vehicles) <= 120


def test_non_json_ai_output_falls_back(road_network):
    interp = ScenarioInterpreter(provider=MockProvider("I'm sorry, I can't help."),
                                 road_network=road_network)
    assert interp.interpret("spawn traffic").source == "fallback"


def test_empty_prompt_is_rejected(road_network):
    interp = ScenarioInterpreter(road_network=road_network)
    with pytest.raises(ValueError):
        interp.interpret("   ")


# ------------------------------------------------------------------ #
# The deterministic parser must produce usable scenarios on its own  #
# ------------------------------------------------------------------ #

@pytest.mark.parametrize("prompt,check", [
    ("Spawn an emergency vehicle near the main intersection.",
     lambda s: s.emergency_vehicle and s.location is not None),
    ("Create heavy traffic and add pedestrians crossing the main road.",
     lambda s: s.traffic_density.value == "heavy" and s.pedestrian_count > 0),
    ("Make traffic congested around the central intersection.",
     lambda s: s.location == "central intersection" and s.vehicle_count >= 30),
    ("An ambulance is approaching the intersection. Make nearby vehicles yield.",
     lambda s: s.emergency_vehicle and s.emergency_type.value == "ambulance"),
    ("A quiet street with 4 cars and 20 pedestrians",
     lambda s: s.vehicle_count == 4 and s.pedestrian_count == 20),
    ("send a fire engine to Keskustori Square",
     lambda s: s.emergency_type.value == "fire"),
])
def test_deterministic_parser_handles_the_documented_prompts(prompt, check):
    scenario = PromptParser().to_scenario_request(prompt)
    assert isinstance(scenario, ScenarioRequest)
    assert check(scenario), f"parsed badly: {scenario.summary()}"


# ------------------------------------------------------------------ #
# Execution                                                          #
# ------------------------------------------------------------------ #

def test_execute_applies_the_scenario_and_reports_only_real_actions(engine):
    scenario = ScenarioRequest.model_validate(VALID_AI_RESPONSE)
    result = ScenarioManager().execute(scenario, engine)

    assert result["status"] == "ok"
    assert result["spawned"]["vehicles"] == 35
    assert result["spawned"]["pedestrians"] == 15
    assert len(engine.vehicles) == 36        # 35 + the dispatched ambulance
    assert len(engine.pedestrians) == 15
    assert engine.emergency_missions, "emergency_vehicle=True dispatched nothing"

    # Every reported action corresponds to something that happened.
    joined = " | ".join(result["actions"])
    # Wording deliberately changed with the semantics: applying a scenario
    # now SETS the population rather than adding to it (see
    # SimulationEngine.set_population), so the action reports the resulting
    # scene, not an increment. The count itself is asserted above.
    assert "Set traffic to 35 vehicles" in joined
    assert "dispatched" in joined


def test_execute_refuses_an_unknown_location_rather_than_guessing(engine):
    scenario = ScenarioRequest.model_validate(
        dict(VALID_AI_RESPONSE, location="Helsinki Airport"))
    result = ScenarioManager().execute(scenario, engine)

    assert result["status"] == "error"
    assert result["known_locations"]
    assert not engine.vehicles


def test_requested_weather_is_applied_and_its_limits_are_reported(engine):
    """Weather used to be accepted and warned about as "recorded but NOT
    simulated". It is applied now (src/conditions/weather.py), so the
    assertion changes from "says it does nothing" to "does what it says,
    and still names what it does not model".

    The honesty requirement is unchanged and is what this test actually
    guards: a scenario must never accept a setting and leave the caller to
    guess which parts of it are real."""
    scenario = ScenarioRequest.model_validate(dict(VALID_AI_RESPONSE, weather="snow"))
    result = ScenarioManager().execute(scenario, engine)

    assert result["status"] == "ok"
    # It really was applied to the engine.
    assert engine.weather.condition.value == "snow"
    assert engine.weather.desired_speed_factor < 1.0

    # The report names what changed...
    assert any("Weather set to 'snow'" in action for action in result["actions"]), \
        result["actions"]
    # ...and what is still not modelled.
    assert any("does NOT" in warning or "NOT" in warning
               for warning in result["warnings"]), (
        "applying weather without naming its limits would imply a fuller "
        "model than exists")


def test_clear_weather_scenario_leaves_the_engine_clear(engine):
    engine.set_weather("fog")
    scenario = ScenarioRequest.model_validate(dict(VALID_AI_RESPONSE, weather="clear"))
    ScenarioManager().execute(scenario, engine)
    assert engine.weather.is_clear


def test_clear_existing_replaces_rather_than_adds(engine):
    engine.spawn_agents({"vehicles": 10, "pedestrians": 5})
    scenario = ScenarioRequest.model_validate(
        dict(VALID_AI_RESPONSE, clear_existing=True, vehicle_count=6,
             pedestrian_count=3, emergency_vehicle=False))

    ScenarioManager().execute(scenario, engine)
    assert len(engine.vehicles) == 6
    assert len(engine.pedestrians) == 3


def test_heavy_density_produces_a_mixed_vehicle_fleet(engine):
    scenario = ScenarioRequest.model_validate(
        dict(VALID_AI_RESPONSE, emergency_vehicle=False, vehicle_count=40,
             traffic_density="heavy"))
    ScenarioManager().execute(scenario, engine)

    types = {v.type for v in engine.vehicles}
    assert {"car", "truck", "bus"} <= types, (
        f"heavy traffic should include larger vehicles, got {types}")


# ------------------------------------------------------------------ #
# Provider selection                                                 #
# ------------------------------------------------------------------ #

def test_provider_selection_defaults_to_none_without_a_credential(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("KESKUSTORI_AI_PROVIDER", raising=False)
    provider = get_provider()
    assert provider.name == "none"
    assert provider.is_available() is False


def test_anthropic_provider_reports_why_it_is_unavailable(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("KESKUSTORI_AI_PROVIDER", "anthropic")
    provider = get_provider()

    assert provider.name == "anthropic"
    info = provider.describe()
    assert info["available"] is False
    # Honest diagnostics: the UI shows why, rather than just "unavailable".
    assert "sdk_installed" in info and "credential_present" in info
    assert info["credential_present"] is False
