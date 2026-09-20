"""
Prove what the natural-language path actually does, end to end.

This exists because "the AI integration works" is a claim that is very easy
to make and very easy to fake. The tool refuses to make it on your behalf:
it reports which credential source (if any) the Anthropic SDK would resolve,
runs the real pipeline, and records exactly which interpretation path
produced each scenario.

Three sections are always produced:

  1. STATUS      — resolved provider, model, credential source, honestly.
  2. PIPELINE    — the full chain run with a MockProvider standing in for
                   the network hop only. Everything else is the real thing:
                   the real ScenarioInterpreter, the real ScenarioRequest
                   validation, the real ScenarioManager, and a real
                   SimulationEngine whose agent counts are read back
                   afterwards. This proves the plumbing regardless of
                   whether a credential exists.
  3. FALLBACK    — the same prompts through the deterministic parser, which
                   is what actually runs when no provider is configured.

A fourth section, LIVE, is produced ONLY if a real credential is present.
It makes one real API call per prompt and records the model's raw JSON. If
no credential exists the section says so and the tool exits 0 — an absent
credential is a configuration fact, not a failure.

    python tools/prove_ai_provider.py [output.json]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ai import (                                   # noqa: E402
    MockProvider, ScenarioInterpreter, get_provider, scenario_json_schema,
)
from src.prompt_parser import PromptParser             # noqa: E402
from src.road_network import RoadNetwork               # noqa: E402
from src.scenario_manager import ScenarioManager       # noqa: E402
from src.simulation_engine import SimulationEngine     # noqa: E402

MAP = Path(__file__).resolve().parents[1] / "data" / "maps" / "keskustori.json"

# The prompts the demonstration is expected to handle.
PROMPTS = [
    "Spawn an ambulance near the central intersection and make nearby traffic yield.",
    "Create heavy traffic around Keskustori with pedestrians.",
    ("Create a rainy rush hour in the city centre with heavy traffic, "
     "many pedestrians and an ambulance responding to an emergency."),
]

# What a correct interpretation of each prompt looks like, used as the
# canned MockProvider response. These are written by hand on purpose: the
# point of the PIPELINE section is to prove that a well-formed model
# response survives validation and reaches the engine, not to test the
# model.
MOCK_RESPONSES = [
    {
        "scenario_type": "emergency_response", "traffic_density": "moderate",
        "vehicle_count": 25, "pedestrian_count": 12, "emergency_vehicle": True,
        "emergency_type": "ambulance", "location": "central intersection",
        "duration": 120, "weather": "clear",
        "requested_events": ["emergency_dispatch", "vehicle_yielding"],
        "clear_existing": False,
    },
    {
        "scenario_type": "heavy_traffic", "traffic_density": "heavy",
        "vehicle_count": 60, "pedestrian_count": 30, "emergency_vehicle": False,
        "emergency_type": "ambulance", "location": "Keskustori",
        "duration": 120, "weather": "clear",
        "requested_events": ["pedestrian_crossing"], "clear_existing": False,
    },
    {
        "scenario_type": "emergency_response", "traffic_density": "heavy",
        "vehicle_count": 70, "pedestrian_count": 40, "emergency_vehicle": True,
        "emergency_type": "ambulance", "location": "central intersection",
        "duration": 180, "weather": "rain",
        "requested_events": ["emergency_dispatch", "vehicle_yielding",
                             "pedestrian_crossing"],
        "clear_existing": True,
    },
]


def _fresh_engine():
    network = RoadNetwork()
    network.load_from_json(str(MAP))
    return network, SimulationEngine(network)


def _agent_counts(engine):
    return {
        "vehicles": len(engine.vehicles),
        "pedestrians": len(engine.pedestrians),
        "emergency": sum(1 for v in engine.vehicles
                         if getattr(v, "type", "") == "emergency"),
    }


def _run(interpreter, prompt, engine, manager):
    """One prompt, all the way to a measured change in engine state."""
    before = _agent_counts(engine)
    interpretation = interpreter.interpret(prompt)
    result = manager.execute(interpretation.scenario, engine)
    after = _agent_counts(engine)
    return {
        "prompt": prompt,
        "interpreted_by": interpretation.source,
        "provider": interpretation.provider,
        "notes": interpretation.notes,
        "scenario": interpretation.scenario.model_dump(mode="json"),
        "summary": interpretation.scenario.summary(),
        "execution_status": result.get("status"),
        "actions": result.get("actions"),
        "warnings": result.get("warnings"),
        "engine_before": before,
        "engine_after": after,
        "engine_delta": {k: after[k] - before[k] for k in after},
        "raw_model_response": interpretation.raw_response,
    }


def main():
    out_path = Path(sys.argv[1] if len(sys.argv) > 1
                    else "artifacts/final/ai_provider_proof.json")

    resolved = get_provider()
    report = {
        "status": {
            "resolved_provider": resolved.name,
            "available": resolved.is_available(),
            "details": resolved.describe(),
            "schema_fields": sorted(
                scenario_json_schema().get("properties", {}).keys()),
        },
        "pipeline": [],
        "fallback": [],
        "live": None,
    }

    print("== STATUS ==")
    print(json.dumps(report["status"]["details"], indent=1))

    # -- 2. PIPELINE: real chain, mocked network hop --------------------- #
    print("\n== PIPELINE (MockProvider stands in for the network hop only) ==")
    network, engine = _fresh_engine()
    manager = ScenarioManager()
    for prompt, canned in zip(PROMPTS, MOCK_RESPONSES):
        interpreter = ScenarioInterpreter(
            provider=MockProvider(response=canned),
            fallback_parser=PromptParser(), road_network=network)
        entry = _run(interpreter, prompt, engine, manager)
        report["pipeline"].append(entry)
        print(f"  [{entry['interpreted_by']}] {prompt[:58]}...")
        print(f"      -> {entry['summary']}")
        print(f"      -> engine delta {entry['engine_delta']}, "
              f"status {entry['execution_status']}")

    # -- 3. FALLBACK: what really runs with no credential ---------------- #
    print("\n== FALLBACK (deterministic parser — the live path today) ==")
    network, engine = _fresh_engine()
    manager = ScenarioManager()
    for prompt in PROMPTS:
        interpreter = ScenarioInterpreter(
            provider=get_provider("none"),
            fallback_parser=PromptParser(), road_network=network)
        entry = _run(interpreter, prompt, engine, manager)
        report["fallback"].append(entry)
        print(f"  [{entry['interpreted_by']}] {prompt[:58]}...")
        print(f"      -> {entry['summary']}")
        print(f"      -> engine delta {entry['engine_delta']}, "
              f"status {entry['execution_status']}")

    # -- 4. LIVE: only when a credential actually exists ----------------- #
    print("\n== LIVE ==")
    if not resolved.is_available():
        reason = ("No AI credential is configured on this machine, so no "
                  "request was sent to any model. This section is empty "
                  "because nothing ran — not because anything failed.")
        report["live"] = {"attempted": False, "reason": reason,
                          "results": []}
        print(f"  SKIPPED — {reason}")
    else:
        network, engine = _fresh_engine()
        manager = ScenarioManager()
        results = []
        for prompt in PROMPTS:
            interpreter = ScenarioInterpreter(
                provider=resolved, fallback_parser=PromptParser(),
                road_network=network)
            entry = _run(interpreter, prompt, engine, manager)
            results.append(entry)
            print(f"  [{entry['interpreted_by']}] {prompt[:58]}...")
            print(f"      -> {entry['summary']}")
            if entry["notes"]:
                print(f"      -> notes: {entry['notes']}")
        report["live"] = {
            "attempted": True,
            "provider": resolved.name,
            "model": resolved.describe().get("model"),
            "credential_source": resolved.describe().get("credential_source"),
            # The honest headline: how many prompts the MODEL actually
            # interpreted, as opposed to falling through to the parser.
            "interpreted_by_ai": sum(1 for r in results
                                     if r["interpreted_by"] == "ai"),
            "total_prompts": len(results),
            "results": results,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWritten: {out_path}")

    # The pipeline section is the only part that must hold regardless of
    # configuration: a well-formed model response has to validate and reach
    # the engine. Anything else is a real failure worth a non-zero exit.
    ok = all(e["interpreted_by"] == "ai" and e["execution_status"] == "ok"
             for e in report["pipeline"])
    print("PIPELINE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
