"""
ONE controlled AI decision through the configured provider, end to end:

    simulation -> AI context -> provider (real LLM when configured)
      -> structured decision -> validator -> executor -> ledger -> result

    python tools/ai_live_controlled.py [--seed 7] [--dispatch-at 10]
        [--require-live] [--max-llm-requests 1] [--llm-scope ego-not-green]
        [--timeout 120] [--auth-probe] [--out path.json]

Scenario: 20 vehicles, 10 pedestrians; an ambulance is dispatched to
Keskustori (intersection_main) at --dispatch-at seconds. The AI stack runs
in SYNC mode (the simulation waits for each answer, so the one decision
under test is never lost to staleness) at 2 Hz. The decision reported is
the ambulance's own (ego) decision at the first cycle whose context shows
its approach NOT green -- the moment REQUEST_SIGNAL_PRIORITY is a legal
option -- or, if its approach was green throughout, its first ego decision.

The provider is whatever get_provider() resolves from keskustori-v2x/.env
and the environment. With no credential this tool says so in its first
line and runs the same scenario on the deterministic fallback, labelled
"fallback" -- it never presents that as a model decision.
--require-live exits with status 2 unless the decision came from a model
AND was not rejected (malformed / safety) AND the provider recorded a
successful response.

Request budget: --max-llm-requests (default 1) caps how many requests reach
the provider, and --llm-scope decides which cycles may use them:
  ego-not-green  (default) only the ambulance's ego cycle whose approach is
                 not green -- exactly the decision under test
  ego            any ambulance ego cycle
  any            every cycle (each junction/route/ego scope; costly)
Every other cycle runs on the deterministic fallback, labelled "fallback".

--auth-probe additionally sends ONE request to api.anthropic.com with a
deliberately invalid key. It proves the network path and the error
classification (expect authentication_error); it is not inference.
"""

import argparse
import contextlib
import io
import json
import os
import random
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from src.ai.provider import (AIProviderError, AnthropicProvider,  # noqa: E402
                             get_provider, load_dotenv)
from src.ai.runtime import ReplayLog                            # noqa: E402
from src.ai.stack import AIStack                                # noqa: E402
from src.road_network import RoadNetwork                        # noqa: E402
from src.simulation_engine import SimulationEngine              # noqa: E402

DT = 1.0 / 60.0


def auth_probe():
    p = AnthropicProvider(api_key="sk-ant-invalid-probe-key", base_url=None)
    p._base_url = None
    t0 = time.perf_counter()
    try:
        p.complete_json("Reply with {}.", "{}", {"type": "object", "properties": {}},
                        timeout_s=15.0)
        outcome = {"unexpected": "request succeeded with an invalid key"}
    except AIProviderError as exc:
        outcome = {"error_category": exc.category,
                   "status_code": (p.last_call or {}).get("status_code"),
                   "request_id": (p.last_call or {}).get("request_id")}
    outcome["wall_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
    outcome["endpoint"] = "https://api.anthropic.com/v1/messages"
    outcome["note"] = ("deliberately invalid credential: proves network reachability "
                       "and error classification only -- NOT a model call")
    return outcome


def main(argv):
    load_dotenv()                     # so .env values are the CLI defaults too
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dispatch-at", type=float, default=10.0)
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--require-live", action="store_true")
    ap.add_argument("--auth-probe", action="store_true")
    ap.add_argument("--max-llm-requests", type=int, default=1)
    ap.add_argument("--llm-scope", choices=("ego-not-green", "ego", "any"),
                    default="ego-not-green")
    ap.add_argument("--timeout", type=float,
                    default=float(os.environ.get("KESKUSTORI_AI_TIMEOUT_S") or 120))
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    provider = get_provider()
    live = provider.is_available()
    report = {"provider_resolved": provider.describe()}
    if live:
        print(f"PROVIDER: {provider.name} / {provider.model_name()} "
              f"(mode {provider.mode}) -- a real model will be called")
    else:
        print("REAL LLM NOT EXECUTED -- NO PROVIDER CREDENTIAL: "
              + (provider.unavailable_reason() or "provider unavailable"))
        print("Running the same scenario on the deterministic FALLBACK (labelled fallback).")
    if a.auth_probe:
        report["auth_probe"] = auth_probe()
        print("AUTH PROBE:", json.dumps(report["auth_probe"]))

    random.seed(a.seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = SimulationEngine(rn)
        e.spawn_agents({"vehicles": 20, "pedestrians": 10})
    log_path = os.path.join(tempfile.mkdtemp(prefix="ai_ctrl_"), "decisions.jsonl")

    def approach_state(ctx):
        ego = ctx.get("ego") or {}
        sigs = {s["intersection_id"]: s for s in ctx.get("signals", [])}
        grp = (ego.get("approach_group") or "").lower()
        return (sigs.get(ego.get("next_intersection_id")) or {}).get(grp)

    def gate(scope, ctx):
        if a.llm_scope == "any":
            return True
        if scope["kind"] != "ego":
            return False
        if a.llm_scope == "ego":
            return True
        state = approach_state(ctx)
        return bool(state) and state != "GREEN"

    stack = AIStack(e, seed=a.seed, provider=provider,
                    mode="sync", timeout_s=a.timeout,
                    replay=ReplayLog(log_path, "record"),
                    max_llm_requests=a.max_llm_requests, llm_gate=gate)
    report["request_budget"] = {"max_llm_requests": a.max_llm_requests,
                                "llm_scope": a.llm_scope, "timeout_s": a.timeout}
    e.ai_stack = stack
    rt = stack.runtime

    amb = None
    chosen = None
    arrival = None
    wall0 = time.perf_counter()
    for _ in range(int(a.seconds / DT)):
        with contextlib.redirect_stdout(io.StringIO()):
            if amb is None and e.time >= a.dispatch_at:
                e.spawn_emergency_response("intersection_main")
                amb = next(v.id for v in e.vehicles if getattr(v, "type", "") == "emergency")
            e.update(DT)
        for rec in stack.last_records:
            if chosen is None and amb and rec.scope == f"ego:{amb}":
                entry = rt.replay.lookup(rec.scope, rec.context_hash)
                state = approach_state((entry or {}).get("context", {}))
                if state and state != "GREEN":
                    chosen = (rec, entry, state)
        if amb:
            m = e.emergency_missions.get(amb) or next(
                (x for x in e._emergency_log if x.vehicle_id == amb), None)
            if m is not None and m.to_dict().get("arrived") and arrival is None:
                arrival = m.to_dict().get("dispatch_to_arrival_s")
        if arrival is not None and chosen is not None:
            break
    if chosen is None and amb:
        first = next((r for r in rt.ledger.recent(limit=300)[::-1]
                      if r["scope"] == f"ego:{amb}"), None)
        if first:
            rec = rt.ledger.get(first["decision_id"])
            chosen = (rec, rt.replay.lookup(rec.scope, rec.context_hash), "GREEN throughout")

    st = rt.status()
    report["runtime_status"] = {k: st[k] for k in (
        "mode", "provider", "model", "provider_state", "connected",
        "unavailable_reason", "provider_error", "provider_calls", "latency_ms",
        "decision_sources", "tokens", "llm_budget", "last_llm_block")}
    # the provider's own record of its most recent request (status code,
    # latency, request/generation id, served model) -- secret-free
    report["provider_last_call"] = provider.last_call
    report["runtime_counts"] = {k: v for k, v in st["counts"].items()
                                if k.startswith(("llm_", "rejected_", "source_",
                                                 "malformed", "fallback"))}
    # every model answer this run produced, including rejected ones
    report["model_records"] = [
        {k: r.get(k) for k in ("decision_id", "scope", "decision_source", "model",
                               "request_id", "latency_ms", "superseded_by",
                               "provider_error")} | {"status": r["summary"].get("status")}
        for r in rt.ledger.recent(limit=300) if r["decision_source"] == "llm"]
    report["wall_s"] = round(time.perf_counter() - wall0, 1)
    if chosen is None:
        report["decision"] = None
        print("No ego decision for the ambulance was made in the window.")
    else:
        rec, entry, state = chosen
        d = rec.to_dict(full=True)
        try:
            parsed = json.loads(d["raw_response"])
        except (TypeError, ValueError):
            parsed = None
        evidence = sorted({ev for grp in ("actions", "priority_requests", "route_preferences")
                           for item in (parsed or {}).get(grp, []) or []
                           for ev in item.get("evidence", [])})
        applied = [ev for ev in d["events"] if ev["type"] == "ACTION_APPLIED"]
        results = [ev for ev in d["events"] if ev["type"] == "ACTION_RESULT"]
        ctx = (entry or {}).get("context", {})
        report["decision"] = {
            "decision_id": d["decision_id"], "scope": d["scope"],
            "decision_source": d["decision_source"], "provider": d["provider"],
            "model": d["model"], "request_id": d["request_id"],
            "latency_ms": d["latency_ms"], "timestamp": d["timestamp"],
            "simulation_tick": d["simulation_tick"], "sim_time_s": d["sim_time"],
            "context_hash": d["context_hash"],
            "fallback_reason": d["fallback_reason"], "provider_error": d["provider_error"],
            "superseded_by": d.get("superseded_by"),
            "call": {k: (d["call"] or {}).get(k) for k in (
                "model_requested", "model_served", "upstream_provider", "request_id",
                "response_id", "latency_ms", "input_tokens", "output_tokens",
                "stop_reason", "response_wrapping")},
            "raw_response_chars": len(d["raw_response"] or ""),
            "ledger_chain": [ev["type"] for ev in d["events"]],
            "context_seen": {"ego": ctx.get("ego"), "approach_signal": state,
                             "signals": ctx.get("signals"),
                             "emergency": ctx.get("emergency"),
                             "context_keys": sorted(ctx),
                             "allowed_actions_and_hard_rules": "system prompt "
                             "(src/ai/llm_policy.py SYSTEM_PROMPT) + JSON schema"},
            "proposed": {"priority_requests": (parsed or {}).get("priority_requests"),
                         "actions": (parsed or {}).get("actions"),
                         "explanation": (parsed or {}).get("explanation")},
            "evidence": evidence,
            "validation": {"status": d["summary"].get("status"),
                           "items": [{"kind": i["kind"], "status": i["status"],
                                      "reasons": i["reasons"][:3]}
                                     for i in (d["validation"] or {}).get("items", [])]},
            "action_applied": applied, "action_result": results,
        }
    mets = e.get_metrics()["safety"]
    report["result"] = {
        "ambulance": amb, "dispatch_to_arrival_s": arrival,
        "priority_applied_total": (stack.executor.stats or {}).get("priority_applied"),
        "collisions_vv": mets["vehicle_vehicle_collisions"],
        "collisions_vp": mets["vehicle_pedestrian_collisions"],
        "red_light_violations": mets["signal_compliance"]["red_light_violations"],
        "sim_time_s": round(e.time, 2)}
    print(json.dumps(report, indent=2, default=str))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
    rt.shutdown()
    if a.require_live:
        dec = report.get("decision") or {}
        calls = (report["runtime_status"].get("provider_calls") or {})
        problems = []
        if dec.get("decision_source") != "llm":
            problems.append(f"decision_source is {dec.get('decision_source')!r}, not 'llm'"
                            + (f" (fallback reason: {dec.get('fallback_reason')})"
                               if dec.get("fallback_reason") else ""))
        if (dec.get("validation") or {}).get("status") in (None, "REJECTED"):
            problems.append("the decision was not accepted by the safety validator")
        if not calls.get("successes"):
            problems.append("the provider recorded no successful response")
        if not (dec.get("call") or {}).get("model_served"):
            problems.append("no served-model name in the response")
        if problems:
            print("REQUIRE-LIVE FAILED: " + "; ".join(problems))
            return 2
        print(f"REQUIRE-LIVE PASSED: decision {dec['decision_id']} from "
              f"{dec['provider']} / {dec['call']['model_served']}, request id "
              f"{dec['request_id']}, {dec['latency_ms']} ms, validation "
              f"{dec['validation']['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
