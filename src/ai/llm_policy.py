"""
LIVE decision policy: a language model over the AIContext.

Same input (AIContext) and same output (AIDecision) as the deterministic
FallbackPolicy, so the two are interchangeable and comparable. The model
is constrained to the AIDecision JSON schema (structured outputs) and its
answer is re-validated locally (parse_decision) and then by the safety
validator. Nothing the model writes is executed as code or free text.

The system prompt states the same limits the validator enforces. Stating
them is for decision QUALITY (fewer rejected proposals); the validator is
what makes them true.
"""

import json
import time

from .decision_schema import decision_json_schema, parse_decision

SYSTEM_PROMPT = """\
You are the decision layer of a V2X traffic simulation of Keskustori, \
Tampere. You receive one AIContext (JSON): what a roadside unit or a vehicle \
currently perceives (simulated LiDAR tracks), what it has received over V2X \
(BSM, EVA, SPaT, MAP, PVM, ICA), short-horizon kinematic predictions, \
predicted conflicts, queues and signal states. You return one AIDecision.

What you may propose:
- actions: speed advisories (target_speed_mps, duration_s <= 4) for vehicles \
listed in controllable_vehicles (or the ego vehicle). They can ONLY slow a \
vehicle; a deterministic safety layer keeps every red-light, pedestrian and \
collision rule and will enforce min(its speed, your target). Prefer early, \
gentle slowing (about 2 m/s^2) over late hard braking, and propose nothing \
when a vehicle can already stop comfortably.
- priority_requests: signal priority for an emergency vehicle (from the EVA \
list) at its intended_intersection, when its approach is not green.
- route_preferences: movement straight/left/right at a vehicle's next \
junction, only when it is listed in map.legal_movements for that vehicle's \
lane; leave empty if unsure.
- hazards: what you consider dangerous, with the object ids involved.

Hard rules (proposals breaking them are rejected):
- Echo context_hash exactly.
- Every action must cite evidence: ids that appear in the context (object \
ids, lidar_track_id, v2x_sender_id, conflict "a|b", "spat_<intersection>").
- Never advise a vehicle that is an emergency vehicle (unless it is the ego), \
and never slow vehicles AHEAD of an emergency vehicle in its own lane.
- Do not invent vehicles, pedestrians, lanes or junctions.
- Keep reasons short and factual; explanation <= 3 sentences.
If nothing needs doing, return empty lists and say why in explanation."""


class LLMPolicy:
    kind = "live"

    def __init__(self, provider, timeout_s=2.0):
        self.provider = provider
        self.timeout_s = timeout_s
        self._schema = decision_json_schema()

    @property
    def name(self):
        return f"llm:{self.provider.name}:{self.provider.model_name()}"

    def user_prompt(self, ctx):
        return ("AIContext:\n" + json.dumps(ctx, sort_keys=True,
                                            separators=(",", ":"), default=str))

    def decide_raw(self, ctx):
        """Call the model. Returns (raw_text, call_record). Raises
        AIProviderError / AIProviderTimeout on failure."""
        started = time.perf_counter()
        text = self.provider.complete_json(SYSTEM_PROMPT, self.user_prompt(ctx),
                                           self._schema,
                                           timeout_s=self.timeout_s)
        record = dict(self.provider.last_call or {})
        record.setdefault("latency_ms",
                          round((time.perf_counter() - started) * 1e3, 2))
        return text, record

    def decide(self, ctx):
        """Parsed decision (AIDecision) plus the call record.
        Raises DecisionParseError on malformed output."""
        text, record = self.decide_raw(ctx)
        return parse_decision(text), text, record
