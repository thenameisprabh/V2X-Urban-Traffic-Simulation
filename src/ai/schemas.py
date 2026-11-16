"""
The contract between natural language and the simulation.

This module defines the ONLY thing an AI model is ever allowed to produce.
A language model in this system does not call functions, does not touch
engine state, and does not emit code — it fills in the fields of
`ScenarioRequest`, which is then validated here and executed by the
deterministic engine.

Security model
--------------
1. The model returns JSON, nothing else.
2. That JSON is validated against `ScenarioRequest`, which forbids unknown
   fields, constrains every numeric range and closes every string field to
   an enum — except `location`, which is checked against the loaded map's
   own list of junctions before use (see ScenarioManager.execute).
3. Only after validation does anything reach the simulation, and then only
   through ScenarioManager, which maps validated fields onto existing
   engine calls.

There is deliberately no field that can carry an expression, a path, a
command, or an arbitrary key/value blob. A malicious or malfunctioning
model can, at worst, ask for a traffic scenario the simulation already
supports.
"""

from enum import Enum
from typing import Any, List, Optional, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ScenarioType(str, Enum):
    """What kind of situation the user is asking for."""
    NORMAL_TRAFFIC     = "normal_traffic"
    HEAVY_TRAFFIC      = "heavy_traffic"
    EMERGENCY_RESPONSE = "emergency_response"
    PEDESTRIAN_HEAVY   = "pedestrian_heavy"
    CONGESTION         = "congestion"
    CLEAR              = "clear"


class TrafficDensity(str, Enum):
    LIGHT    = "light"
    MODERATE = "moderate"
    HEAVY    = "heavy"
    EXTREME  = "extreme"


class EmergencyType(str, Enum):
    AMBULANCE = "ambulance"
    FIRE      = "fire"
    POLICE    = "police"


class Weather(str, Enum):
    """
    Accepted so a natural-language request mentioning weather is not
    rejected, and reported back in the scenario summary — but NOT simulated.
    Nothing in the engine models grip, visibility or braking distance, so
    claiming otherwise would be a fabricated feature. ScenarioManager
    records it and says so in its result.
    """
    CLEAR = "clear"
    RAIN  = "rain"
    SNOW  = "snow"
    FOG   = "fog"


class RequestedEvent(str, Enum):
    """Discrete things the scenario should make happen."""
    EMERGENCY_DISPATCH   = "emergency_dispatch"
    SIGNAL_PRIORITY      = "signal_priority"
    PEDESTRIAN_CROSSING  = "pedestrian_crossing"
    VEHICLE_YIELDING     = "vehicle_yielding"


# Population caps. These are the hard ceilings the simulation is known to
# run at 60 Hz with (the map has 23 vehicle spawn points and 32 sidewalks);
# a request above them is clamped rather than rejected, so an enthusiastic
# prompt still produces a working scenario.
MAX_VEHICLES = 120
MAX_PEDESTRIANS = 80
MAX_DURATION_S = 600


class ScenarioRequest(BaseModel):
    """
    A validated, executable description of a traffic scenario.

    Produced either by the AI interpreter or by the deterministic fallback
    parser; both go through this same validation, so the execution path is
    identical whether or not an AI provider is available.
    """

    model_config = ConfigDict(extra="forbid", use_enum_values=False)

    scenario_type: ScenarioType = Field(
        default=ScenarioType.NORMAL_TRAFFIC,
        description="The overall kind of situation to create.",
    )
    traffic_density: TrafficDensity = Field(
        default=TrafficDensity.MODERATE,
        description="How busy the road network should be.",
    )
    vehicle_count: int = Field(
        default=20, ge=0, le=MAX_VEHICLES,
        description="Number of vehicles to spawn.",
    )
    pedestrian_count: int = Field(
        default=12, ge=0, le=MAX_PEDESTRIANS,
        description="Number of pedestrians to spawn.",
    )
    emergency_vehicle: bool = Field(
        default=False,
        description="Whether to dispatch an emergency vehicle.",
    )
    emergency_type: EmergencyType = Field(
        default=EmergencyType.AMBULANCE,
        description="Which kind of emergency vehicle, if one is dispatched.",
    )
    location: Optional[str] = Field(
        default=None, max_length=80,
        description=("Where the scenario is centred. Must name a junction or "
                     "street that exists on the loaded map; validated against "
                     "the map before execution."),
    )
    duration: int = Field(
        default=120, ge=10, le=MAX_DURATION_S,
        description="Intended length of the scenario in seconds. Advisory: "
                    "the simulation keeps running afterwards.",
    )
    weather: Weather = Field(
        default=Weather.CLEAR,
        description="Weather condition. Recorded but NOT simulated.",
    )
    requested_events: List[RequestedEvent] = Field(
        default_factory=list, max_length=8,
        description="Specific things the scenario should make observable.",
    )
    clear_existing: bool = Field(
        default=False,
        description="Whether to remove current traffic before applying this "
                    "scenario, rather than adding to it.",
    )

    @field_validator("location")
    @classmethod
    def _clean_location(cls, value):
        """
        Reduce the location to a plain place name.

        Anything that is not letters, digits, spaces or simple separators is
        stripped, so this field cannot smuggle punctuation-bearing content
        into anything downstream even if a future consumer were careless
        with it. Resolution against the real map happens in
        ScenarioManager.execute.
        """
        if value is None:
            return None
        cleaned = "".join(
            ch for ch in value if ch.isalnum() or ch in " -_'äöåÄÖÅ"
        ).strip()
        return cleaned or None

    @field_validator("requested_events")
    @classmethod
    def _dedupe_events(cls, value):
        seen, out = set(), []
        for event in value:
            if event not in seen:
                seen.add(event)
                out.append(event)
        return out

    def summary(self):
        """One-line human description, used in the UI response."""
        parts = [f"{self.scenario_type.value.replace('_', ' ')}"]
        parts.append(f"{self.vehicle_count} vehicles")
        parts.append(f"{self.pedestrian_count} pedestrians")
        if self.emergency_vehicle:
            parts.append(f"{self.emergency_type.value} dispatched")
        if self.location:
            parts.append(f"at {self.location}")
        return ", ".join(parts)


def scenario_json_schema():
    """
    JSON Schema for ScenarioRequest, in the shape an LLM structured-output
    call expects: no unevaluated extras, every property required.

    Derived from the pydantic model rather than hand-written, so the schema
    the model is constrained by and the schema the result is validated
    against can never drift apart.
    """
    schema: dict[str, Any] = ScenarioRequest.model_json_schema()
    schema = cast(dict[str, Any], _inline_defs(schema))
    schema["additionalProperties"] = False
    schema["required"] = sorted(schema.get("properties", {}).keys())
    return schema


def _inline_defs(schema):
    """
    Resolve `$ref`/`$defs` into inline enums.

    Structured-output schemas are simpler to accept across providers when
    they carry no internal references, and every reference in this model is
    a small string enum, so inlining costs nothing.
    """
    defs = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            ref = node.get("$ref")
            if ref and ref.startswith("#/$defs/"):
                target = dict(defs.get(ref.split("/")[-1], {}))
                target.pop("title", None)
                merged = {k: v for k, v in node.items() if k != "$ref"}
                target.update(merged)
                return resolve(target)
            # `anyOf: [X, null]` is how pydantic expresses Optional; flatten
            # it to the non-null branch plus a nullable type list, which is
            # what JSON Schema consumers handle most consistently.
            if "anyOf" in node:
                branches = [resolve(b) for b in node["anyOf"]]
                non_null = [b for b in branches if b.get("type") != "null"]
                if len(non_null) == 1 and len(branches) == 2:
                    flat = dict(non_null[0])
                    flat["type"] = [flat.get("type", "string"), "null"]
                    for key, value in node.items():
                        if key != "anyOf":
                            flat.setdefault(key, value)
                    return flat
                node = dict(node)
                node["anyOf"] = branches
                return node
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)
