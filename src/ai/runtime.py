"""
AIRuntime: when AI decisions are made, by whom, and what happens to them.

    every AI cycle (cadence in simulation time, or an event trigger)
      for each scope (the Keskustori junction; each emergency vehicle)
        context  = ContextBuilder(...)            perception + V2X + map
        decision = replay log | live/local model | deterministic fallback
        report   = AIDecisionValidator(decision, context, live engine)
        executor.apply(accepted items)            bounded engine hooks
        ledger: AI_PERCEPTION -> AI_PREDICTION -> AI_DECISION
                -> SAFETY_VALIDATION (-> ACTION_APPLIED -> ACTION_RESULT,
                   written by the executor from measured engine state)

Modes
-----
  sync     the simulation waits for the policy. For deterministic
           evaluation: decision QUALITY measured independently of latency.
  async    the live server. A model call runs on a worker thread; the
           simulation never waits. The answer is validated against the
           state at the time it ARRIVES, so a slow model's advice goes stale
           and is rejected -- which is what latency really costs.
  replay   responses come from a recorded log, keyed by
           (scope, context_hash). Makes a run that used a real model
           reproducible tick for tick. A context that was never recorded
           is a replay MISS and goes to the fallback, counted.

Sources are labelled honestly on every decision: "live" (hosted model),
"local" (model server on this machine), "test" (MockProvider -- tests
only), "fallback" (deterministic rules), "replay:<original source>".

Failure handling: timeout, provider error, refusal, malformed output --
each is counted, the cycle falls back to the deterministic policy, and the
simulation continues. Nothing here can raise into the engine loop.
"""

import json
import os
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, cast

from src.safety.ai_validator import AIDecisionValidator

from .context_builder import ContextBuilder
from .decision_schema import DecisionParseError, parse_decision
from .fallback_policy import FallbackPolicy
from .ledger import AIDecisionRecord, AILedger
from .llm_policy import LLMPolicy
from .predictor import Predictor
from .provider import AIProviderError, AIProviderTimeout, NullProvider


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

def _safe_provider_detail(provider):
    """Non-secret facts about the configured provider for /api/ai/status:
    allowlisted keys from describe() plus the last call's metadata. A
    credential is reported only as present / absent."""
    describe = getattr(provider, "describe", None)
    info: dict[str, Any] = (cast(dict[str, Any], describe())
                            if callable(describe) else {})
    out = {k: info.get(k) for k in ("credential_present", "credential_source",
                                     "native_openai", "service_tier",
                                     "reasoning_effort", "base_url")
           if k in info}
    call: dict[str, Any] = getattr(provider, "last_call", None) or {}
    out["last_call"] = {k: call.get(k) for k in (
        "model_requested", "model_served", "request_id", "service_tier",
        "latency_ms", "input_tokens", "output_tokens", "stop_reason",
        "error_category", "status_code") if k in call} or None
    return out


DEFAULT_JUNCTIONS = (("intersection_main", "rsu_keskustori", "rsu_keskustori"),)
# UC1 congestion routing: junctions whose approaching vehicles get one
# route decision each, inside this window of distance to the stop line.
DEFAULT_ROUTE_JUNCTIONS = ("intersection_main",)
ROUTE_DECISION_WINDOW_M = (75.0, 120.0)
ROUTE_SUBSCRIBE_M = 220.0
MIN_TRIGGER_INTERVAL_S = 0.25
# After HTTP 429 the model is not asked again until Retry-After (or this
# default) has passed; those cycles use the fallback, labelled as such.
RATE_LIMIT_COOLDOWN_S = 60.0
MAX_RATE_LIMIT_COOLDOWN_S = 600.0


class ReplayLog:
    """JSONL log of policy responses keyed by (scope, context_hash)."""

    def __init__(self, path=None, mode=None):
        self.path = path
        self.mode = mode                    # "record" | "replay" | None
        self.entries = {}
        if mode == "replay" and path:
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        e = json.loads(line)
                        self.entries[(e["scope"], e["context_hash"])] = e
        if mode == "record" and path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            open(path, "w", encoding="utf-8").close()

    def lookup(self, scope, context_hash):
        return self.entries.get((scope, context_hash))

    def record(self, entry):
        self.entries[(entry["scope"], entry["context_hash"])] = entry
        if self.mode == "record" and self.path:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, sort_keys=True, default=str) + "\n")


class DryRunExecutor:
    """Applies nothing; records what would have been applied."""
    route_locks = frozenset()

    def __init__(self):
        self.would_apply = []

    def apply(self, record, items, engine, runtime):
        self.would_apply.extend(i.to_dict() for i in items)
        return []

    def observe(self, engine, runtime):
        pass


class AIRuntime:

    def __init__(self, road_network, provider=None, mode="sync",
                 cadence_hz=2.0, timeout_s=2.0, junctions=DEFAULT_JUNCTIONS,
                 ego_emergency=True, executor=None, replay=None,
                 enabled=True, force_fallback=False,
                 route_junctions=DEFAULT_ROUTE_JUNCTIONS,
                 max_llm_requests=None, llm_gate=None):
        """
        max_llm_requests: hard cap on model requests this runtime may send
            (None = no cap). Once used up, every cycle uses the fallback,
            labelled "budget_exhausted" -- a free/metered endpoint cannot
            be drained by a long-running server.
        llm_gate: optional callable (scope, ctx) -> bool; False sends that
            cycle to the fallback without a request (used by the controlled
            live test to spend its one request on the decision under test).
        """
        if mode not in ("sync", "async", "replay"):
            raise ValueError(f"unknown AI runtime mode {mode!r}")
        self.mode = mode
        self.enabled = enabled
        self.force_fallback = force_fallback
        self.cadence_hz = float(cadence_hz)
        self.timeout_s = float(timeout_s)
        self.junctions = tuple(junctions)
        self.ego_emergency = ego_emergency
        self.route_junctions = tuple(route_junctions or ())
        self._route_decided = set()
        self.predictor = Predictor(road_network)
        self.builder = ContextBuilder(road_network, self.predictor)
        self.fallback = FallbackPolicy()
        self.provider: Any = provider
        self.llm: Any = (LLMPolicy(provider, timeout_s=timeout_s)
                    if provider is not None and provider.is_available() else None)
        self.validator = AIDecisionValidator()
        self.ledger = AILedger()
        self.executor = executor or DryRunExecutor()
        self.replay: Any = replay
        if mode == "replay" and (replay is None or replay.mode != "replay"):
            raise ValueError("replay mode needs a ReplayLog opened for replay")
        self.metrics = Counter()
        self.latencies_ms = deque(maxlen=500)
        self.tokens = Counter()
        self._next_due: float | None = None
        self._last_cycle = {}
        self._seen_eva = {}
        self._seen_ica = {}
        self._inflight = {}
        self._pool: ThreadPoolExecutor | None = None
        self._seq = 0
        self.last_request_sim: float | None = None
        self.last_decision_sim: float | None = None
        self.last_error: str | None = None
        self.last_live_ok_wall: float | None = None
        self.first_sim_time: float | None = None
        self.last_sim_time: float | None = None
        self.last_request_at: str | None = None
        self.last_decision_source: str | None = None
        # What the cycle that answered last actually did -- the UI's only
        # grounds for "LIVE LLM":
        #   executed   a non-fallback decision passed schema, safety and
        #              freshness validation and >= 1 item went to the executor
        #   no_action  as executed, but it proposed nothing to execute
        #   stale      the model answer was rejected for arriving too late
        #   rejected   the model answer was malformed or refused as unsafe
        #   fallback   the deterministic fallback answered the cycle
        # (stale / rejected are set AFTER the fallback that replaced them.)
        self.last_cycle_outcome: str | None = None
        self.last_latency_ms: float | None = None
        self.last_provider_error: str | None = None
        self._worker_lock = threading.Lock()
        self.worker = Counter()              # jobs_started / jobs_finished / queue_expired
        self.max_llm_requests = (None if max_llm_requests is None
                                 else max(0, int(max_llm_requests)))
        self.llm_gate = llm_gate
        self._cooldown_until = 0.0           # wall clock; 429 back-off
        self.last_llm_block: str | None = None

    # ── status ──────────────────────────────────────────────────────────
    @property
    def provider_state(self):
        """
        What the configured provider is doing, never inferred from mere
        availability:
          not_configured          no provider at all (NullProvider / None)
          configured_unavailable  a provider was chosen but cannot run
                                  (no credential, SDK missing, no model)
          forced_fallback         operator forced the fallback (A/B)
          budget_exhausted        max_llm_requests used up; fallback only
          rate_limited            provider answered 429; cooling down
          pending                 available; no model answer yet
          connected               the most recent model call succeeded
          failed                  the most recent model call failed
        """
        if self.mode == "replay":
            return "replay"
        p = self.provider
        if p is None or isinstance(p, NullProvider):
            return "not_configured"
        if self.llm is None:
            return "configured_unavailable"
        if self.force_fallback:
            return "forced_fallback"
        if self._budget_used_up():
            return "budget_exhausted"
        if self._cooldown_remaining() > 0:
            return "rate_limited"
        if self.metrics["llm_consecutive_errors"] > 0:
            return "failed"
        if self.last_live_ok_wall is None:
            return "pending"
        return "connected"

    @property
    def ai_mode(self):
        if not self.enabled:
            return "off"
        if self.mode == "replay":
            return "replay"
        if self.provider_state in ("pending", "connected"):
            return self.provider.mode         # live | local | test
        return "fallback"

    def _budget_used_up(self):
        return (self.max_llm_requests is not None
                and self.metrics["llm_requests"] >= self.max_llm_requests)

    def _cooldown_remaining(self):
        return max(0.0, self._cooldown_until - time.time())

    def _llm_block(self, scope, ctx):
        """(category, reason) when this cycle must not ask the model, else
        None. No request is sent for a blocked cycle."""
        if self.llm_gate is not None and not self.llm_gate(scope, ctx):
            return "gated", "this scope/context is not sent to the model (llm_gate)"
        if self._budget_used_up():
            return ("budget_exhausted", f"model request budget used up "
                    f"({self.metrics['llm_requests']} of {self.max_llm_requests})")
        left = self._cooldown_remaining()
        if left > 0:
            return ("rate_limit_cooldown", f"provider rate-limited (HTTP 429); "
                    f"next model request in {left:.0f} s")
        return None

    def unavailable_reason(self):
        p = self.provider
        if p is None:
            return "no AI provider object was given to the runtime"
        reason = getattr(p, "unavailable_reason", None)
        return reason() if callable(reason) else None

    def status(self):
        lat = sorted(self.latencies_ms)

        def pct(p):
            return round(lat[min(len(lat) - 1, int(p * len(lat)))], 1) if lat else None
        span = ((self.last_sim_time - self.first_sim_time)
                if self.last_sim_time is not None and
                self.first_sim_time is not None else 0.0)
        state = self.provider_state
        # True only after a real successful model call with no failure
        # since; False when a configured provider cannot run or just failed.
        connected = {"connected": True, "failed": False, "rate_limited": False,
                     "configured_unavailable": False}.get(state)
        if (state == "connected" and self.last_live_ok_wall is not None
                and time.time() - self.last_live_ok_wall >= 30.0):
            connected = None                  # nothing heard for 30 s: unknown
        p = self.provider
        configured = p is not None and not isinstance(p, NullProvider)
        with self._worker_lock:
            worker = dict(self.worker)
        return {
            "enabled": self.enabled,
            "decisions_enabled": self.enabled,
            "mode": self.ai_mode,
            "runtime_mode": self.mode,
            "provider": (p.name if p else None),
            "provider_state": state,
            "provider_configured": configured,
            "model": (p.model_name() if configured and p is not None else None),
            "provider_available": bool(self.llm),
            "unavailable_reason": (self.unavailable_reason()
                                   if state in ("not_configured",
                                                "configured_unavailable") else None),
            "connected": connected,
            "fallback_active": self.enabled and self.ai_mode == "fallback",
            "provider_error": (self.last_provider_error
                               if state in ("failed", "rate_limited") else None),
            "last_provider_error": self.last_provider_error,
            "provider_calls": (p.request_stats() if configured and p is not None
                               and hasattr(p, "request_stats") else None),
            "fallback_policy": self.fallback.name,
            "cadence_hz": self.cadence_hz,
            "timeout_s": self.timeout_s,
            "last_request_at": self.last_request_at,
            "last_request_sim_time": self.last_request_sim,
            "last_decision_sim_time": self.last_decision_sim,
            "last_decision_source": self.last_decision_source,
            "last_cycle_outcome": self.last_cycle_outcome,
            # the one condition for "LIVE LLM": a real model's decision
            # answered the last cycle and something of it was executed
            "llm_executing": (self.last_decision_source == "llm"
                              and self.last_cycle_outcome == "executed"),
            "provider_detail": _safe_provider_detail(p) if configured else None,
            "last_latency_ms": self.last_latency_ms,
            "last_error": self.last_error,
            "llm_budget": {"max_requests": self.max_llm_requests,
                           "used": self.metrics["llm_requests"],
                           "remaining": (None if self.max_llm_requests is None else
                                         max(0, self.max_llm_requests
                                             - self.metrics["llm_requests"]))},
            "rate_limit_cooldown_s": round(self._cooldown_remaining(), 1),
            "last_llm_block": self.last_llm_block,
            "latency_ms": {"last": lat and self.latencies_ms[-1] or None,
                           "p50": pct(0.5), "p95": pct(0.95), "n": len(lat)},
            "decisions_per_sim_s": (round(self.metrics["cycles"] / span, 3)
                                    if span > 0 else None),
            "tokens": dict(self.tokens),
            "queue_depth": len(self._inflight),
            "worker": {"started": self._pool is not None, **worker},
            "decision_sources": {k[len("source_"):]: v for k, v in self.metrics.items()
                                 if k.startswith("source_")},
            "counts": {k: v for k, v in sorted(self.metrics.items())
                       if k != "llm_consecutive_errors"},
            "ledger_events": dict(self.ledger.counts),
        }

    # ── main entry ──────────────────────────────────────────────────────
    def step(self, engine, perception, bus):
        """Call once per engine tick, after perception and V2X stepped."""
        if not self.enabled:
            return []
        now = float(engine.time)
        if self.first_sim_time is None:
            self.first_sim_time = now
        self.last_sim_time = now
        out = []
        try:
            out += self._collect_async(engine)
            scopes = self._scopes(engine, bus)
            due = self._next_due is None or now + 1e-9 >= self._next_due
            if due:
                period = 1.0 / self.cadence_hz
                nxt = now if self._next_due is None else self._next_due
                while nxt <= now + 1e-9:
                    nxt += period
                self._next_due = nxt
            for scope in scopes:
                trigger = self._trigger(scope, bus, now)
                if not (due or trigger):
                    continue
                if not due and now - self._last_cycle.get(scope["id"], -1e9) \
                        < MIN_TRIGGER_INTERVAL_S:
                    continue
                if trigger and not due:
                    self.metrics["event_triggered_cycles"] += 1
                ctx = self._context(scope, engine, perception, bus)
                if ctx is None:
                    continue
                self._last_cycle[scope["id"]] = now
                rec = self._cycle(scope, ctx, engine, trigger)
                if rec is not None:
                    out.append(rec)
            self.executor.observe(engine, self)
        except Exception as exc:              # never into the engine loop
            self.metrics["runtime_errors"] += 1
            self.last_error = f"runtime: {type(exc).__name__}: {exc}"
        return out

    # ── scopes, triggers, contexts ──────────────────────────────────────
    def _scopes(self, engine, bus):
        scopes = [{"id": f"junction:{j}", "kind": "junction", "junction": j,
                   "sensor": s, "receiver": r} for j, s, r in self.junctions]
        if self.route_junctions:
            live = set()
            for v in engine.vehicles:
                if getattr(v, "type", None) == "emergency" or                         getattr(v, "turn_arc", None) is not None:
                    continue
                up = engine._get_upcoming_signal(v)
                if up is None or up[0] not in self.route_junctions:
                    continue
                if up[2] <= ROUTE_SUBSCRIBE_M:
                    live.add(v.id)
                    if v.id not in bus.inboxes:
                        bus.subscribe_vehicle(v.id)
                lo, hi = ROUTE_DECISION_WINDOW_M
                key = (v.id, up[0])
                if lo <= up[2] <= hi and key not in self._route_decided:
                    scopes.append({"id": f"route:{v.id}:{up[0]}", "kind": "route",
                                   "vehicle": v.id, "junction": up[0],
                                   "receiver": v.id, "key": key})
            # inboxes of vehicles no longer approaching are released
            for vid in list(bus.subscribed_vehicles):
                if vid not in live and not any(
                        v.id == vid and getattr(v, "type", None) == "emergency"
                        for v in engine.vehicles):
                    bus.unsubscribe_vehicle(vid)
        if self.ego_emergency:
            for v in engine.vehicles:
                if getattr(v, "type", None) == "emergency":
                    if v.id not in bus.inboxes:
                        bus.subscribe_vehicle(v.id)
                    scopes.append({"id": f"ego:{v.id}", "kind": "ego",
                                   "vehicle": v.id, "receiver": v.id})
        return scopes

    def _trigger(self, scope, bus, now):
        """Event triggers: a new emergency vehicle or a new ICA heard by
        this scope's receiver since its last cycle."""
        rid = scope["receiver"]
        eva = set(bus.latest_by_sender(rid, "EVA", max_age_s=0.5, now=now))
        ica = set(bus.latest_by_sender(rid, "ICA", max_age_s=0.5, now=now))
        new = bool(eva - self._seen_eva.get(scope["id"], set())
                   or ica - self._seen_ica.get(scope["id"], set()))
        self._seen_eva[scope["id"]] = eva
        self._seen_ica[scope["id"]] = ica
        return new

    def _context(self, scope, engine, perception, bus):
        t0 = time.perf_counter()
        if scope["kind"] == "route":
            self._route_decided.add(scope["key"])
            ctx = self.builder.route_context(engine, bus, scope["vehicle"],
                                             scope["junction"])
            if ctx is not None:
                self.metrics["route_decisions"] += 1
                planned = next((o for o in ctx["route_options"] if o["is_planned"]), None)
                if planned is not None:
                    self.metrics["route_max_planned_queue"] = max(
                        self.metrics["route_max_planned_queue"], planned["stopped_count"])
                    if planned["stopped_count"] >= 1:
                        self.metrics["route_planned_lane_queued"] += 1
        elif scope["kind"] == "junction":
            ctx = self.builder.junction_context(engine, perception, bus,
                                                scope["junction"], scope["sensor"],
                                                scope["receiver"])
        else:
            ctx = self.builder.ego_context(engine, perception, bus, scope["vehicle"])
        self.metrics["context_ms_total"] += int((time.perf_counter() - t0) * 1000)
        return ctx

    # ── one decision cycle ──────────────────────────────────────────────
    def _cycle(self, scope, ctx, engine, trigger):
        self.metrics["cycles"] += 1
        self.last_request_sim = round(engine.time, 3)
        if self.mode == "replay":
            entry = self.replay.lookup(scope["id"], ctx["context_hash"])
            if entry is not None:
                self.metrics["replay_hits"] += 1
                return self._process(scope, ctx, engine, entry["response_text"],
                                     f"replay:{entry['source']}", entry.get("policy"),
                                     entry.get("call"), trigger)
            self.metrics["replay_misses"] += 1
            return self._fallback(scope, ctx, engine, "replay miss", trigger)
        if self.llm is None or self.force_fallback:
            why = ("forced by operator" if self.llm is not None
                   else self.unavailable_reason() or "no AI provider")
            return self._fallback(scope, ctx, engine, why, trigger)
        block = self._llm_block(scope, ctx)
        self.last_llm_block = block[0] if block else None
        if block:
            self.metrics[f"llm_skipped_{block[0]}"] += 1
            return self._fallback(scope, ctx, engine, block[1], trigger,
                                  provider_error=("rate_limited"
                                                  if block[0] == "rate_limit_cooldown"
                                                  else None))
        self.last_request_at = _utc_now_iso()
        if self.mode == "sync":
            try:
                self.metrics["llm_requests"] += 1
                text, call = self.llm.decide_raw(ctx)
            except AIProviderTimeout as exc:
                return self._llm_failed(scope, ctx, engine, "timeout", exc, trigger)
            except AIProviderError as exc:
                return self._llm_failed(scope, ctx, engine, "provider_error",
                                        exc, trigger)
            self._llm_ok(call)
            return self._process(scope, ctx, engine, text, self.provider.mode,
                                 self.llm.name, call, trigger)
        # async
        if scope["id"] in self._inflight:
            self.metrics["skipped_busy"] += 1
            return None
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1,
                                            thread_name_prefix="ai-policy")
        self.metrics["llm_requests"] += 1
        fut = self._pool.submit(self._worker_call, ctx, time.perf_counter())
        self._inflight[scope["id"]] = (fut, scope, ctx, trigger)
        return None

    def _worker_call(self, ctx, submitted):
        """Runs on the worker thread. A job that waited in the queue longer
        than the timeout is not sent: its answer could only arrive stale."""
        waited = time.perf_counter() - submitted
        with self._worker_lock:
            self.worker["jobs_started"] += 1
        try:
            if waited > self.timeout_s:
                with self._worker_lock:
                    self.worker["queue_expired"] += 1
                raise AIProviderTimeout(
                    f"waited {waited:.2f} s in the worker queue (> {self.timeout_s} s); "
                    "not sent", "queue_expired")
            text, call = self.llm.decide_raw(ctx)
            call = dict(call or {})
            call["queue_wait_ms"] = round(waited * 1e3, 2)
            return text, call
        finally:
            with self._worker_lock:
                self.worker["jobs_finished"] += 1

    def _collect_async(self, engine):
        out = []
        for sid in list(self._inflight):
            fut, scope, ctx, trigger = self._inflight[sid]
            if not fut.done():
                continue
            del self._inflight[sid]
            try:
                text, call = fut.result()
            except AIProviderTimeout as exc:
                out.append(self._llm_failed(scope, ctx, engine, "timeout", exc,
                                            trigger))
                continue
            except Exception as exc:
                out.append(self._llm_failed(scope, ctx, engine, "provider_error",
                                            exc, trigger))
                continue
            self._llm_ok(call)
            out.append(self._process(scope, ctx, engine, text, self.provider.mode,
                                     self.llm.name, call, trigger))
        return [r for r in out if r is not None]

    def _llm_ok(self, call):
        self.metrics["llm_success"] += 1
        self.metrics["llm_consecutive_errors"] = 0
        self.last_live_ok_wall = time.time()
        if call:
            if call.get("latency_ms") is not None:
                self.latencies_ms.append(call["latency_ms"])
                self.last_latency_ms = call["latency_ms"]
            for k in ("input_tokens", "output_tokens"):
                if call.get(k):
                    self.tokens[k] += call[k]

    def _llm_failed(self, scope, ctx, engine, kind, exc, trigger):
        # An async failure arrives late: the fallback answers the context
        # that was asked about, and the validator rejects it if stale.
        category = getattr(exc, "category", None) or kind
        self.metrics[f"llm_{kind}"] += 1
        self.metrics[f"llm_error_{category}"] += 1
        self.metrics["llm_consecutive_errors"] += 1
        self.last_provider_error = category
        self.last_error = f"{category}: {exc}"[:300]
        if category == "rate_limited":
            hint = (getattr(self.provider, "last_call", None) or {}).get("retry_after_s")
            wait = RATE_LIMIT_COOLDOWN_S if not hint else min(
                MAX_RATE_LIMIT_COOLDOWN_S, max(1.0, float(hint)))
            self._cooldown_until = time.time() + wait
        return self._fallback(scope, ctx, engine, f"LLM {category}: {exc}"[:300],
                              trigger, provider_error=category)

    def _fallback(self, scope, ctx, engine, why, trigger, provider_error=None):
        self.metrics["fallback_decisions"] += 1
        raw = self.fallback.decide(ctx)
        return self._process(scope, ctx, engine, raw, "fallback",
                             self.fallback.name, {"reason_for_fallback": why},
                             trigger, provider_error=provider_error)

    def _decision_source(self, source):
        if source == "fallback":
            return "fallback"
        if source.startswith("replay"):
            return "replay"
        return "llm" if getattr(self.provider, "real_model", False) else "test"

    def _process(self, scope, ctx, engine, raw, source, policy, call, trigger,
                 provider_error=None):
        now = float(engine.time)
        self._seq += 1
        rec = AIDecisionRecord(f"AI-{self._seq:05d}", scope["id"], source,
                               policy, engine.tick, now, ctx["context_hash"])
        rec.call = call
        rec.raw_response = raw if isinstance(raw, str) else json.dumps(raw)
        rec.decision_source = self._decision_source(source)
        rec.timestamp = _utc_now_iso()
        call_d = call or {}
        if rec.decision_source == "fallback":
            rec.fallback_reason = call_d.get("reason_for_fallback")
            rec.provider_error = provider_error
        else:
            if rec.decision_source == "replay":
                # llm:<provider>:<model>; the model id may itself contain ':'
                parts = (policy or "").split(":", 2)
                rec.provider = parts[1] if len(parts) > 2 and parts[0] == "llm" else None
                rec.model = call_d.get("model_served") or (
                    parts[2] if len(parts) > 2 else None)
            else:
                rec.provider = self.provider.name
                rec.model = (call_d.get("model_served") or call_d.get("model_requested")
                             or self.provider.model_name())
            rec.request_id = call_d.get("request_id")
            rec.latency_ms = call_d.get("latency_ms")
        ctx_t = ctx["time"]["sim_time_s"]
        self.ledger.new(rec)
        objs = ctx.get("objects", [])
        self.ledger.event(rec, "AI_PERCEPTION", ctx_t, ctx["time"]["tick"],
                          objects=len(objs),
                          by_fusion=dict(Counter(o["fusion"] for o in objs)),
                          by_class=dict(Counter(o["class"] for o in objs)),
                          emergency=[e["vehicle_id"] for e in ctx.get("emergency", [])],
                          signals=[{k: s[k] for k in ("intersection_id", "ns", "ew")}
                                   for s in ctx.get("signals", [])],
                          perception_age_s=ctx["time"].get("perception_age_s"),
                          v2x_received=ctx.get("v2x", {}).get("received"),
                          trigger="event" if trigger else "cadence")
        self.ledger.event(rec, "AI_PREDICTION", ctx_t, ctx["time"]["tick"],
                          conflicts=[{k: c[k] for k in ("a", "b", "kind",
                                                        "time_to_conflict_s",
                                                        "min_distance_m",
                                                        "probability")}
                                     for c in ctx.get("conflicts", [])[:5]],
                          model="deterministic_kinematic")
        try:
            decision = parse_decision(raw)
        except DecisionParseError as exc:
            self.metrics["malformed"] += 1
            self.ledger.event(rec, "AI_DECISION", now, engine.tick,
                              source=source, policy=policy, malformed=True,
                              decision_source=rec.decision_source,
                              error=str(exc)[:300])
            self.ledger.event(rec, "SAFETY_VALIDATION", now, engine.tick,
                              decision_status="REJECTED",
                              reasons=["malformed output: " + str(exc)[:200]])
            rec.summary = {"status": "REJECTED", "malformed": True}
            if source != "fallback":
                return self._supersede(rec, scope, ctx, engine, trigger,
                                       f"malformed {source} output: {str(exc)[:160]}",
                                       "malformed_output")
            self._count_source(rec)
            self.last_cycle_outcome = "fallback"
            return rec
        self.metrics[f"decisions_{source.split(':')[0]}"] += 1
        self.last_decision_sim = round(now, 3)
        self.ledger.event(rec, "AI_DECISION", now, engine.tick, source=source,
                          policy=policy, decision_source=rec.decision_source,
                          provider=rec.provider, model=rec.model,
                          request_id=rec.request_id,
                          actions=len(decision.actions),
                          priority_requests=len(decision.priority_requests),
                          route_preferences=len(decision.route_preferences),
                          hazards=len(decision.hazards),
                          explanation=decision.explanation[:400],
                          latency_ms=(call or {}).get("latency_ms"))
        report = self.validator.validate(
            decision, ctx, engine, now,
            route_locks=getattr(self.executor, "route_locks", set()))
        rec.validation = report.to_dict()
        counts = report.counts()
        for k, v in counts.items():
            self.metrics[f"items_{k.lower()}"] += v
        self.metrics["items_stale"] += sum(
            1 for i in report.items if i.checks.get("fresh") is False)
        if any(r.startswith("stale") for r in report.reasons):
            # whole decisions answered too late (also those with no items)
            self.metrics[f"stale_{rec.decision_source}"] += 1
        self.ledger.event(rec, "SAFETY_VALIDATION", now, engine.tick,
                          decision_status=report.decision_status,
                          reasons=report.reasons, counts=counts,
                          items=[{"kind": i.kind, "status": i.status,
                                  "target": (i.proposal.get("vehicle_id")
                                             or i.proposal.get("emergency_vehicle_id")
                                             or i.proposal.get("type")),
                                  "reasons": i.reasons[:3]}
                                 for i in report.items])
        rec.summary = {"status": report.decision_status, **counts,
                       "explanation": decision.explanation[:200]}
        if source != "fallback" and report.decision_status == "REJECTED":
            # The safety validator refused the model's decision as a whole:
            # nothing of it is executed, and this cycle is answered by the
            # deterministic fallback instead (itself validated). The model's
            # record stays in the ledger, marked superseded.
            return self._supersede(rec, scope, ctx, engine, trigger,
                                   "safety validator rejected the model decision: "
                                   + "; ".join(report.reasons or [
                                       r for i in report.items for r in i.reasons[:1]])[:200],
                                   "safety_rejected")
        self._count_source(rec)
        accepted = report.accepted()
        self.last_cycle_outcome = ("fallback" if source == "fallback"
                                   else "executed" if accepted else "no_action")
        if self.replay is not None and self.replay.mode == "record":
            self.replay.record({
                "scope": scope["id"], "context_hash": ctx["context_hash"],
                "tick": engine.tick, "sim_time": round(now, 3),
                "source": source, "policy": policy, "call": call,
                "response_text": rec.raw_response, "context": ctx,
                "validation": {"status": report.decision_status, **counts}})
        self.executor.apply(rec, accepted, engine, self)
        return rec

    def _count_source(self, rec):
        """Count a decision under its source -- only the decision that
        actually answered the cycle. A model answer that was rejected and
        replaced is counted as rejected_<source>, never as <source>."""
        self.metrics[f"source_{rec.decision_source}"] += 1
        self.last_decision_source = rec.decision_source

    def _supersede(self, rec, scope, ctx, engine, trigger, why, category):
        self.metrics[f"rejected_{rec.decision_source}"] += 1
        self.metrics[f"rejected_{category}"] += 1
        fb = self._fallback(scope, ctx, engine, why, trigger, provider_error=category)
        rec.superseded_by = fb.decision_id
        rec.summary["superseded_by"] = fb.decision_id
        stale = any(r.startswith("stale")
                    for r in (rec.validation or {}).get("reasons", []))
        self.last_cycle_outcome = "stale" if stale else "rejected"
        return fb

    def reset_clock(self):
        """The engine restarted its clock and vehicle ids (engine.clear()).
        Forget everything keyed to the old simulation time; without this the
        cadence stays due at the OLD time (no cycles until the new clock
        catches up), and an answer still in flight would be judged against
        a context "from the future" (negative age) in a different world.
        Requests in flight are discarded unseen; counters are kept."""
        self.metrics["discarded_on_reset"] += len(self._inflight)
        self._inflight.clear()
        self._next_due = None
        self._last_cycle.clear()
        self._seen_eva.clear()
        self._seen_ica.clear()
        self._route_decided.clear()
        self.validator.budget.clear()
        self.first_sim_time = None

    def shutdown(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
