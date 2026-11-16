"""
The AI causal ledger.

One entry per AI decision cycle, with the causal chain as structured
events, every one stamped with SIMULATION time:

    AI_PERCEPTION      what the scope perceived (counts, sources)
    AI_PREDICTION      the predicted conflicts the decision could rest on
    AI_DECISION        what the policy proposed, and which policy it was
    SAFETY_VALIDATION  per item: ACCEPTED / MODIFIED / REJECTED + reasons
    ACTION_APPLIED     an accepted item actually taking effect in the
                       engine (written by the executor from the tick it
                       bound, with the measured speed before/after)
    ACTION_RESULT      what happened afterwards (written from measurement
                       when the action expires: min distance to the target
                       object, final speed, whether the vehicle stopped)

Nothing here is inferred: an ACTION_APPLIED exists only if the engine
applied the advisory as the binding constraint on some tick, and an
ACTION_RESULT only from engine state observed at the time.
"""

from collections import OrderedDict, deque
from typing import Any, Optional

EVENT_TYPES = ("AI_PERCEPTION", "AI_PREDICTION", "AI_DECISION",
               "SAFETY_VALIDATION", "ACTION_APPLIED", "ACTION_RESULT")


class AIDecisionRecord:
    __slots__ = ("decision_id", "scope", "source", "policy", "tick",
                 "sim_time", "context_hash", "events", "summary",
                 "validation", "raw_response", "call", "decision_source",
                 "provider", "model", "request_id", "latency_ms", "timestamp",
                 "provider_error", "fallback_reason", "superseded_by")

    def __init__(self, decision_id, scope, source, policy, tick, sim_time,
                 context_hash):
        self.decision_id = decision_id
        self.scope = scope
        self.source = source            # live | local | test | fallback | replay:*
        self.policy = policy
        self.tick = tick
        self.sim_time = sim_time
        self.context_hash = context_hash
        self.events = []
        self.summary = {}
        self.validation: Optional[dict[str, Any]] = None
        self.raw_response: Optional[str] = None
        self.call: Optional[dict[str, Any]] = None
        # Where the decision text actually came from: "llm" only when a
        # real model API returned it on this cycle; "fallback", "replay",
        # or "test" (MockProvider) otherwise. Set by the runtime from the
        # code path taken, never from provider availability.
        self.decision_source: Optional[str] = None
        self.provider: Optional[str] = None
        self.model: Optional[str] = None  # model that served the answer
        self.request_id: Optional[str] = None
        self.latency_ms: Optional[float] = None
        self.timestamp: Optional[str] = None  # wall clock, ISO-8601 UTC
        self.provider_error: Optional[str] = None  # safe category
        self.fallback_reason: Optional[str] = None
        # set when this (model) decision was rejected and a fallback
        # decision answered the cycle instead
        self.superseded_by: Optional[str] = None

    def add(self, event_type, sim_time, tick, **detail):
        assert event_type in EVENT_TYPES, event_type
        self.events.append({"type": event_type, "sim_time": round(sim_time, 3),
                            "tick": tick, **detail})

    def to_dict(self, full=False):
        out = {"decision_id": self.decision_id, "scope": self.scope,
               "source": self.source, "policy": self.policy,
               "tick": self.tick, "sim_time": round(self.sim_time, 3),
               "context_hash": self.context_hash, "summary": self.summary,
               "events": self.events, "call": self.call,
               "decision_source": self.decision_source,
               "provider": self.provider, "model": self.model,
               "request_id": self.request_id, "latency_ms": self.latency_ms,
               "timestamp": self.timestamp, "simulation_tick": self.tick,
               "provider_error": self.provider_error,
               "fallback_reason": self.fallback_reason,
               "superseded_by": self.superseded_by}
        if full:
            out["validation"] = self.validation
            out["raw_response"] = self.raw_response
        return out


class AILedger:

    def __init__(self, max_records=300):
        self._records = OrderedDict()
        self._max = max_records
        self._by_action = {}            # (decision_id, vehicle) -> record
        self.counts = {t: 0 for t in EVENT_TYPES}
        self.recent_events = deque(maxlen=400)

    def new(self, record):
        self._records[record.decision_id] = record
        while len(self._records) > self._max:
            self._records.popitem(last=False)
        return record

    def event(self, record, event_type, sim_time, tick, **detail):
        record.add(event_type, sim_time, tick, **detail)
        self.counts[event_type] += 1
        self.recent_events.append({"decision_id": record.decision_id,
                                   **record.events[-1]})

    def get(self, decision_id):
        return self._records.get(decision_id)

    def recent(self, limit=30, with_actions_only=False):
        out = []
        for rec in reversed(self._records.values()):
            if with_actions_only and not any(
                    e["type"] == "ACTION_APPLIED" for e in rec.events):
                continue
            out.append(rec.to_dict())
            if len(out) >= limit:
                break
        return out

    def clear(self):
        self._records.clear()
        self._by_action.clear()
        self.recent_events.clear()
        self.counts = {t: 0 for t in EVENT_TYPES}
