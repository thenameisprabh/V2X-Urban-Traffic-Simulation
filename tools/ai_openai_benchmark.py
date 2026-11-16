"""Benchmark native OpenAI decision latency through the complete AI pipeline.

The default runs 5 requests for each requested service tier (--requests 1
for a single controlled call). It never prints credentials and does not
alter the simulation controller. Without OPENAI_API_KEY every tier reports
"BLOCKED: OPENAI_API_KEY NOT CONFIGURED" and nothing is sent.
"""

import argparse
import contextlib
import io
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from src.ai.provider import (DEFAULT_OPENAI_BASE_URL, DEFAULT_OPENAI_MODEL,
                             OpenAICompatibleProvider, load_dotenv)
from src.ai.runtime import AIRuntime
from src.perception import PerceptionSystem
from src.safety.ai_validator import MAX_AGE_S
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
from src.v2x_bus import V2XMessageBus


def setup():
    with contextlib.redirect_stdout(io.StringIO()):
        road_network = RoadNetwork()
        road_network.load_from_json("data/maps/keskustori.json")
        engine = SimulationEngine(road_network)
        engine.spawn_agents({"vehicles": 20, "pedestrians": 10})
        engine.spawn_emergency_response("intersection_main")
        perception = PerceptionSystem(seed=7, road_network=road_network)
        bus = V2XMessageBus(seed=7)
        engine.update(1 / 60)
        bus.step(engine)
        perception.step(engine)
    return road_network, engine, perception, bus


def one_tier(tier, requests, model, timeout):
    if tier == "standard":
        os.environ.pop("OPENAI_SERVICE_TIER", None)
        os.environ.pop("KESKUSTORI_OPENAI_SERVICE_TIER", None)
    else:
        os.environ["OPENAI_SERVICE_TIER"] = "priority"
    provider = OpenAICompatibleProvider(model=model)
    result = {"tier": tier, "requests_tested": 0, "latencies_ms": [],
              "answered": 0, "schema_valid": 0, "safety_accepted": 0,
              "fresh_for": {k: 0 for k in MAX_AGE_S if k != "hazard"},
              "input_tokens": 0, "output_tokens": 0, "calls": []}
    if not provider.is_available():
        result["unavailable_reason"] = provider.unavailable_reason()
        if not provider.describe()["credential_present"]:
            result["status"] = "BLOCKED: OPENAI_API_KEY NOT CONFIGURED"
        return result

    road_network, engine, perception, bus = setup()
    runtime = AIRuntime(road_network, provider=provider, mode="sync",
                        timeout_s=timeout, junctions=(), route_junctions=(),
                        ego_emergency=True, max_llm_requests=requests)
    scope = next(s for s in runtime._scopes(engine, bus) if s["kind"] == "ego")
    context = runtime._context(scope, engine, perception, bus)
    for _ in range(requests):
        started = time.perf_counter()
        successes_before = provider.successes
        malformed_before = runtime.metrics["malformed"]
        runtime._cycle(scope, context, engine, "benchmark")
        elapsed = (time.perf_counter() - started) * 1000
        result["requests_tested"] += 1
        result["latencies_ms"].append(round(elapsed, 2))
        call = dict(provider.last_call or {})
        result["calls"].append({k: call.get(k) for k in (
            "request_id", "model_served", "service_tier", "latency_ms",
            "input_tokens", "output_tokens", "stop_reason", "error_category",
            "status_code")})
        result["input_tokens"] += call.get("input_tokens") or 0
        result["output_tokens"] += call.get("output_tokens") or 0
        if provider.successes == successes_before:
            continue                    # no answer: not schema-valid, not fresh
        result["answered"] += 1
        if runtime.metrics["malformed"] == malformed_before:
            result["schema_valid"] += 1
        # the model's own record (a rejected one is superseded by a fallback)
        record = next((r for r in reversed(list(runtime.ledger._records.values()))
                       if r.decision_source == "llm"), None)
        if (record is not None and record.validation
                and record.validation.get("decision_status") in ("ACCEPTED", "PARTIAL")):
            result["safety_accepted"] += 1
        # Freshness: this loop does not advance the simulation while the
        # model answers, so the validator always sees a 0 s age here. On the
        # live server the simulation runs in real time, so an answer is only
        # usable for a kind of advice if it arrives within that kind's limit.
        for kind in result["fresh_for"]:
            result["fresh_for"][kind] += elapsed / 1000.0 <= MAX_AGE_S[kind]
    latencies = sorted(result["latencies_ms"])
    if latencies:
        result["p50_ms"] = round(statistics.median(latencies), 2)
        result["p95_ms"] = round(latencies[min(len(latencies) - 1,
                                               int(len(latencies) * 0.95))], 2)
        result["min_ms"] = latencies[0]
        result["max_ms"] = latencies[-1]
        result["within_1s"] = sum(x <= 1000 for x in latencies)
        result["within_2s"] = sum(x <= 2000 for x in latencies)
        result["within_5s"] = sum(x <= 5000 for x in latencies)
    return result


def main(argv):
    load_dotenv()
    parser = argparse.ArgumentParser()
    # one controlled request first (--requests 1), then a handful, and only
    # then a large run
    parser.add_argument("--requests", type=int, default=5)
    parser.add_argument("--model", default=DEFAULT_OPENAI_MODEL)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--tiers", nargs="+", choices=("standard", "fast"),
                        default=("standard", "fast"))
    args = parser.parse_args(argv)
    # Benchmark the native OpenAI endpoint even when a project .env retains
    # an OpenRouter-compatible OPENAI_BASE_URL for other tools.
    os.environ["OPENAI_BASE_URL"] = DEFAULT_OPENAI_BASE_URL
    report = {"provider": "openai", "model": args.model,
              "requests_per_tier": args.requests,
              "tiers": [one_tier(t, args.requests, args.model, args.timeout)
                        for t in args.tiers]}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
