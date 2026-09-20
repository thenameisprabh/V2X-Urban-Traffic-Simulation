"""
AI scenario control for the Keskustori V2X simulation.

Scope, deliberately narrow: the AI layer's ONLY job is to turn a person's
description of a traffic situation into a validated `ScenarioRequest`. It
does not drive vehicles, plan routes, or decide anything the deterministic
engine decides. That keeps every behaviour in the simulation testable and
reproducible, and confines the model to a role it is genuinely good at.

    prompt -> ScenarioInterpreter -> ScenarioRequest (validated)
           -> ScenarioManager     -> SimulationEngine

The simulation is fully usable with no AI configured; the interpreter falls
back to a deterministic keyword parser through the same schema.
"""

from .provider import (
    AIProvider,
    AIProviderError,
    AnthropicProvider,
    MockProvider,
    NullProvider,
    get_provider,
)
from .scenario_interpreter import InterpretationResult, ScenarioInterpreter
from .schemas import (
    EmergencyType,
    RequestedEvent,
    ScenarioRequest,
    ScenarioType,
    TrafficDensity,
    Weather,
    scenario_json_schema,
)

__all__ = [
    "AIProvider",
    "AIProviderError",
    "AnthropicProvider",
    "MockProvider",
    "NullProvider",
    "get_provider",
    "ScenarioInterpreter",
    "InterpretationResult",
    "ScenarioRequest",
    "ScenarioType",
    "TrafficDensity",
    "EmergencyType",
    "Weather",
    "RequestedEvent",
    "scenario_json_schema",
]
