"""
Runtime proof of the emergency causal chain:

  prompt -> ScenarioRequest -> ambulance spawn -> emergency mission
        -> EVA broadcast -> receivers in range -> vehicles yield
        -> ambulance proceeds -> traffic resumes

Everything printed is measured from engine state at the tick it happened.
The yield table's before/after speeds are the same numbers the engine used
when it set vehicle.speed that tick (see _record_v2x_responses).
"""
import json, math, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine, EVA_RANGE_M
from src.prompt_parser import PromptParser
from src.scenario_manager import ScenarioManager
from src.ai import ScenarioInterpreter

PROMPT = (sys.argv[1] if len(sys.argv) > 1 else
          "Spawn an ambulance near the central intersection and make nearby traffic yield.")
OUT = sys.argv[2] if len(sys.argv) > 2 else None
DT = 1 / 60
random.seed(7)

rn = RoadNetwork(); rn.load_from_json(str(ROOT / "data/maps/keskustori.json"))
engine = SimulationEngine(rn)
engine.spawn_agents({"vehicles": 40, "pedestrians": 20})
for _ in range(int(30 / DT)):        # settle into steady traffic first
    engine.update(DT)

interp = ScenarioInterpreter(fallback_parser=PromptParser(), road_network=rn)
print("PROMPT:", PROMPT)
print("AI provider:", json.dumps(interp.describe()))
result = interp.interpret(PROMPT)
print("\nSTRUCTURED REQUEST (validated ScenarioRequest):")
print(json.dumps(result.scenario.model_dump(mode="json"), indent=2))
print("interpretation source:", result.source, "| notes:", result.notes)

exec_result = ScenarioManager().execute(result.scenario, engine)
print("\nSCENARIO EXECUTION:")
print(json.dumps({k: exec_result[k] for k in ("status", "actions", "warnings", "emergency")
                  if k in exec_result}, indent=2))

ev_id = (exec_result.get("emergency") or {}).get("vehicle_id")
if not ev_id:
    print("no emergency vehicle dispatched"); sys.exit(1)

print(f"\nEMERGENCY VEHICLE: {ev_id}  (EVA broadcast range {EVA_RANGE_M:.0f} m)")

first_yield = {}
timeline = []
for tick in range(int(120 / DT)):
    engine.update(DT)
    ev = next((v for v in engine.vehicles if v.id == ev_id), None)
    if ev is None:
        timeline.append({"t": round(engine.time, 2), "note": "mission complete, EV left the network"})
        break
    ev_pos = engine._get_vehicle_world_pos(ev)
    for v in engine.vehicles:
        if v.id == ev_id or engine._yield_reasons.get(v.id) != 'EVA':
            continue
        if v.id in first_yield:
            continue
        vp = engine._get_vehicle_world_pos(v)
        first_yield[v.id] = {
            "t": round(engine.time, 2), "tick": engine.tick,
            "distance_m": round(math.hypot(vp[0]-ev_pos[0], vp[1]-ev_pos[1]), 2),
        }
    if tick % 300 == 0:
        yielding = [v.id for v in engine.vehicles if engine._yield_reasons.get(v.id) == 'EVA']
        timeline.append({
            "t": round(engine.time, 2),
            "ev_pos": [round(ev_pos[0], 1), round(ev_pos[1], 1)],
            "ev_speed_mps": round(engine._vehicle_speed_mps(ev), 2),
            "vehicles_yielding_to_eva": len(yielding),
            "network_avg_mps": engine.get_metrics()["vehicles"]["average_speed_mps"],
        })

# The ledger's own record of the same episode.
eva_events = [e for e in engine.v2x_events.recent(60) if e["type"] == "EVA" and e["trigger_id"] == ev_id]

print("\nEVA EVENT (from the causal ledger — same numbers the engine applied):")
for ev_entry in eva_events[:1]:
    print(f"  message type : {ev_entry['type']} — {ev_entry['description']}")
    print(f"  sender       : {ev_entry['trigger_id']} ({ev_entry['trigger_label']})")
    print(f"  reached      : {ev_entry['receivers']} vehicles in range")
    print(f"  responded    : {len(ev_entry['responders'])}")
    print(f"\n  {'receiver':<16}{'action':<9}{'before':>9}{'after':>9}{'first seen at':>15}{'distance':>10}")
    for r in ev_entry["responders"]:
        fy = first_yield.get(r["id"], {})
        print(f"  {r['id']:<16}{r['response']:<9}{r['speed_before_mps']:>7.2f} m/s"
              f"{r['speed_after_mps']:>7.2f} m/s{fy.get('t', '—'):>13} s"
              f"{fy.get('distance_m', '—'):>9} m")

print("\nMISSION TIMELINE (traffic recovery):")
for row in timeline:
    print("  " + json.dumps(row))

print("\nSAFETY DURING EPISODE:",
      json.dumps(engine.get_metrics()["safety"]))

if OUT:
    Path(OUT).write_text(json.dumps({
        "prompt": PROMPT,
        "ai": interp.describe(),
        "interpretation": result.to_dict(),
        "execution": exec_result,
        "eva_events": eva_events[:2],
        "first_yield": first_yield,
        "timeline": timeline,
        "safety": engine.get_metrics()["safety"],
    }, indent=2, default=str))
    print(f"\nwritten: {OUT}")
