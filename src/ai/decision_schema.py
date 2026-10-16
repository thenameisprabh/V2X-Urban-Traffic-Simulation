"""
The AI decision contract: the ONLY thing a decision policy may produce.

Every policy -- a live LLM, the deterministic fallback, a replayed record
-- returns an `AIDecision`. It is data: no code, no free-form control
text. Natural language appears only in `reason` / `explanation`, which
are displayed and never interpreted.

Three kinds of proposal, each bounded by design:

  actions            speed advisories. A target speed and a duration.
                     They can only ever make a vehicle SLOWER than the
                     deterministic engine allows (the executor enters them
                     into the engine's min() of speed factors); they
                     expire; they never stop a vehicle outright.
  route_preferences  a preferred movement at a named junction, chosen
                     from the movements the engine already considers
                     legal there.
  priority_requests  a request that the signal controller serve an
                     emergency vehicle's approach, through the existing
                     preemption interface. The controller keeps its own
                     minimum-green, yellow and all-red constraints.

Local validation here is structural (types, ranges, lengths). Whether a
proposal is SAFE and LEGAL right now is decided by
src/safety/ai_validator.py against live engine state.
"""

import re
from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .schemas import _inline_defs

MAX_ACTION_DURATION_S = 4.0
MAX_TARGET_SPEED_MPS = 40.0
MAX_TEXT = 300
ID_PATTERN = re.compile(r"^[A-Za-z0-9_:\-\.]{1,64}$")


class SpeedActionType(str, Enum):
    REDUCE_SPEED = "REDUCE_SPEED"
    YIELD_TO_PEDESTRIAN = "YIELD_TO_PEDESTRIAN"
    YIELD_TO_VEHICLE = "YIELD_TO_VEHICLE"
    YIELD_TO_EMERGENCY = "YIELD_TO_EMERGENCY"
    WAIT_FOR_GAP = "WAIT_FOR_GAP"
    PREPARE_FOR_RED = "PREPARE_FOR_RED"
    CAUTION = "CAUTION"
    MAINTAIN_SPEED = "MAINTAIN_SPEED"


class HazardType(str, Enum):
    PEDESTRIAN_CONFLICT = "pedestrian_conflict"
    VEHICLE_CONFLICT = "vehicle_conflict"
    EMERGENCY_APPROACH = "emergency_approach"
    RED_LIGHT_RISK = "red_light_risk"
    CONGESTION = "congestion"
    OCCLUDED_OBJECT = "occluded_object"
    SENSOR_DISAGREEMENT = "sensor_disagreement"


def _check_id(value):
    if value is None:
        return value
    if not ID_PATTERN.match(value):
        raise ValueError(f"not a valid simulation id: {value!r}")
    return value


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=False)


class SpeedAction(_Strict):
    type: SpeedActionType
    vehicle_id: str = Field(description="Vehicle the advisory is for.")
    target_speed_mps: float = Field(ge=0.0, le=MAX_TARGET_SPEED_MPS,
                                    description="Advised speed, m/s. Can only "
                                    "lower the vehicle's speed.")
    duration_s: float = Field(gt=0.0, le=MAX_ACTION_DURATION_S,
                              description="How long the advisory holds.")
    confidence: float = Field(ge=0.0, le=1.0)
    target_object: Optional[str] = Field(
        default=None, description="The object the advisory responds to.")
    reason: str = Field(max_length=MAX_TEXT)
    evidence: List[str] = Field(default_factory=list, max_length=10,
                                description="Ids from the context (objects, "
                                "conflicts, messages) this rests on.")

    _v = field_validator("vehicle_id", "target_object")(classmethod(
        lambda cls, v: _check_id(v)))


class RoutePreference(_Strict):
    vehicle_id: str
    intersection_id: str
    movement: Literal["straight", "left", "right"]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(max_length=MAX_TEXT)
    evidence: List[str] = Field(default_factory=list, max_length=10)

    _v = field_validator("vehicle_id", "intersection_id")(classmethod(
        lambda cls, v: _check_id(v)))


class PriorityRequest(_Strict):
    emergency_vehicle_id: str
    intersection_id: str
    duration_s: float = Field(gt=0.0, le=MAX_ACTION_DURATION_S)
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(max_length=MAX_TEXT)
    evidence: List[str] = Field(default_factory=list, max_length=10)

    _v = field_validator("emergency_vehicle_id", "intersection_id")(classmethod(
        lambda cls, v: _check_id(v)))


class Hazard(_Strict):
    type: HazardType
    object_ids: List[str] = Field(default_factory=list, max_length=6)
    vehicle_id: Optional[str] = None
    time_to_conflict_s: Optional[float] = Field(default=None, ge=0.0, le=30.0)
    confidence: float = Field(ge=0.0, le=1.0)
    description: str = Field(max_length=MAX_TEXT)


class AIDecision(_Strict):
    """What a policy returns for one context."""
    context_hash: str = Field(description="The context_hash this decision "
                              "answers. Must match exactly.")
    actions: List[SpeedAction] = Field(default_factory=list, max_length=20)
    route_preferences: List[RoutePreference] = Field(default_factory=list,
                                                     max_length=10)
    priority_requests: List[PriorityRequest] = Field(default_factory=list,
                                                     max_length=4)
    hazards: List[Hazard] = Field(default_factory=list, max_length=20)
    explanation: str = Field(max_length=1000)

    @field_validator("context_hash")
    @classmethod
    def _hash(cls, v):
        if not re.fullmatch(r"[0-9a-f]{64}", v):
            raise ValueError("context_hash must be 64 lowercase hex chars")
        return v


def _strict_objects(node):
    """Every object: additionalProperties false, every property required
    (structured-output providers expect closed, fully-required objects;
    optional fields are expressed as nullable instead)."""
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            node["additionalProperties"] = False
            node["required"] = sorted(node["properties"].keys())
        for v in node.values():
            _strict_objects(v)
    elif isinstance(node, list):
        for v in node:
            _strict_objects(v)
    return node


def decision_json_schema():
    """JSON Schema for AIDecision, derived from the model (never hand
    written, so the constraint given to a model and the validation applied
    to its answer cannot drift apart)."""
    schema = _inline_defs(AIDecision.model_json_schema())
    return _strict_objects(schema)


class DecisionParseError(ValueError):
    """Malformed or schema-violating policy output."""


def parse_decision(raw):
    """
    Parse a policy's raw output (JSON text or dict) into an AIDecision.
    Raises DecisionParseError with a readable reason; never returns a
    partially valid decision.
    """
    try:
        if isinstance(raw, (bytes, str)):
            return AIDecision.model_validate_json(raw)
        return AIDecision.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", ()))
        raise DecisionParseError(
            f"{len(exc.errors())} schema error(s); first at '{where}': "
            f"{first.get('msg', exc)}") from exc
    except (TypeError, ValueError) as exc:
        raise DecisionParseError(f"unparseable decision: {exc}") from exc
