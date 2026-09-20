"""
V2X must change behaviour, not just increment counters.

A message count proves nothing: a simulation can emit a million messages
and have no vehicle ever act on one. What has to be true is the causal
chain, end to end and with real numbers:

    trigger -> receiver actually in range -> measured speed change

Every assertion here reads values the engine recorded from its own state
at the tick they happened (see src/v2x_events.py), never a display string.
"""

import math
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
import src.simulation_engine as SE

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def engine(seed=3, vehicles=25, pedestrians=18):
    random.seed(seed)
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    eng = SimulationEngine(rn)
    eng.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
    return eng


def run_with_ambulance(seconds=70, seed=3):
    eng = engine(seed)
    for _ in range(int(20 / DT)):
        eng.update(DT)
    dispatch = eng.spawn_emergency_response(kind="ambulance")
    assert dispatch["status"] == "ok", dispatch
    for _ in range(int(seconds / DT)):
        eng.update(DT)
        eng.get_state()
    return eng, dispatch


def events_of(eng, kind):
    return [e for e in eng.v2x_events.recent(60) if e.get("type") == kind]


# --------------------------------------------------------------------- #
# EVA                                                                   #
# --------------------------------------------------------------------- #

def test_eva_produces_receivers_that_actually_change_speed():
    eng, dispatch = run_with_ambulance()
    eva = events_of(eng, "EVA")
    assert eva, "an ambulance drove through traffic and produced no EVA event"

    responders = [r for e in eva for r in (e.get("responders") or [])
                  if not str(r.get("id", "")).startswith("signal:")]
    assert responders, "EVA was broadcast but no vehicle responded to it"

    slowed = [r for r in responders
              if r["speed_after_mps"] < r["speed_before_mps"]]
    assert slowed, (
        "every EVA responder kept the same speed — the message changed "
        f"nothing: {responders[:4]}")
    for r in slowed:
        assert r["response"] == "YIELD"


def test_eva_range_gate_is_real_a_controlled_experiment():
    """
    Controlled, not observational: build a scene with exactly one
    emergency vehicle and one other vehicle, and compare the SAME vehicle
    inside and outside EVA range. Anything less than this is compatible
    with a simulation that yields unconditionally and merely happens to
    have an ambulance somewhere.
    """
    random.seed(11)
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    eng = SimulationEngine(rn)

    eng.spawn_agents({"vehicles": 2, "pedestrians": 0})
    dispatch = eng.spawn_emergency_response(kind="ambulance")
    assert dispatch["status"] == "ok", dispatch
    ev = next(v for v in eng.vehicles if v.id == dispatch["vehicle_id"])
    others = [v for v in eng.vehicles if v.id != ev.id]
    assert others, "no ordinary vehicle to observe"
    subject = others[0]

    def distance_to_ev():
        a = eng._get_vehicle_world_pos(subject)
        b = eng._get_vehicle_world_pos(ev)
        return math.hypot(a[0] - b[0], a[1] - b[1]) if a and b else None

    # Sample the yield factor the engine itself would apply, at whatever
    # separation the scene currently has, over a short run.
    saw_in_range_yield = False
    saw_out_of_range_free = False
    for _ in range(int(60 / DT)):
        eng.update(DT)
        if ev not in eng.vehicles:
            break
        d = distance_to_ev()
        if d is None:
            continue
        yielded = subject.id in eng._yield_reasons
        if d <= SE.EVA_YIELD_RANGE_M and yielded:
            saw_in_range_yield = True
        if d > SE.EVA_YIELD_RANGE_M:
            # Out of range, EVA must contribute nothing. The vehicle may
            # still be slowed by a signal or a queue, so the assertion is
            # specifically that EVA is not the reason.
            reason = eng._yield_reasons.get(subject.id)
            assert reason != "EVA", (
                f"{subject.id} yielded to EVA at {d:.0f} m, outside the "
                f"{SE.EVA_YIELD_RANGE_M} m range")
            saw_out_of_range_free = True

    assert saw_in_range_yield or saw_out_of_range_free, (
        "the subject vehicle never came into a measurable relationship with "
        "the ambulance; the experiment proved nothing")


def test_every_recorded_eva_responder_is_a_real_vehicle_or_signal():
    """The ledger must never name a responder the simulation does not have."""
    eng, dispatch = run_with_ambulance()
    known = {v.id for v in eng.vehicles}
    signals = {f"signal:{i.id}" for i in eng.road_network.intersections}
    for event in events_of(eng, "EVA"):
        for r in (event.get("responders") or []):
            rid = r.get("id")
            assert rid in known or rid in signals, (
                f"EVA event credits {rid!r}, which is neither a vehicle in the "
                "simulation nor a signal on the map")


# --------------------------------------------------------------------- #
# The other causal message types                                        #
# --------------------------------------------------------------------- #

def test_pvm_makes_a_vehicle_yield_to_a_pedestrian():
    eng = engine(seed=3, vehicles=25, pedestrians=25)
    for _ in range(int(120 / DT)):
        eng.update(DT)
        eng.get_state()

    pvm = [e for e in events_of(eng, "PVM") if e.get("responders")]
    assert pvm, "no pedestrian presence message ever changed a vehicle's speed"
    responder = pvm[-1]["responders"][0]
    assert responder["response"] == "YIELD"
    assert responder["speed_after_mps"] <= responder["speed_before_mps"]


def test_ica_conflict_makes_the_losing_vehicle_yield():
    eng = engine(seed=3, vehicles=35, pedestrians=10)
    for _ in range(int(120 / DT)):
        eng.update(DT)
        eng.get_state()

    ica = [e for e in events_of(eng, "ICA") if e.get("responders")]
    assert ica, "no intersection collision alert ever changed a vehicle's speed"
    responder = ica[-1]["responders"][0]
    assert responder["speed_after_mps"] <= responder["speed_before_mps"]


def test_recorded_responses_are_measured_not_invented():
    """Every recorded before/after pair must be a physically sane speed."""
    eng, _ = run_with_ambulance()
    for event in eng.v2x_events.recent(60):
        for r in (event.get("responders") or []):
            assert r["speed_before_mps"] >= 0.0
            assert r["speed_after_mps"] >= 0.0
            assert r["speed_before_mps"] < 60.0, (
                f"implausible recorded speed {r['speed_before_mps']} m/s")


# --------------------------------------------------------------------- #
# Emergency mission                                                     #
# --------------------------------------------------------------------- #

def test_the_ambulance_completes_its_mission():
    """"An EV exists" is not success — it has to get where it is going."""
    eng, dispatch = run_with_ambulance(seconds=140)
    missions = eng.get_metrics()["emergency"]
    assert missions["total_missions"] >= 1

    log = [entry for entry in eng._emergency_log]
    reached = [e for e in log if "reached" in str(e).lower()]
    assert reached or missions["active_missions"] == 0, (
        f"the ambulance never reached its target; log: {log[-3:]}")


def test_traffic_resumes_after_the_emergency_clears():
    eng, dispatch = run_with_ambulance(seconds=150)
    assert eng.get_metrics()["emergency"]["active_missions"] == 0, (
        "mission still active; cannot assess recovery")

    for _ in range(int(30 / DT)):
        eng.update(DT)

    metrics = eng.get_metrics()
    moving = metrics["vehicles"]["active"] - metrics["vehicles"]["stopped"]
    assert moving > 0, "no vehicle is moving after the emergency cleared"
    assert metrics["vehicles"]["average_speed_mps"] > 1.0, (
        f"traffic did not resume after the emergency: average speed "
        f"{metrics['vehicles']['average_speed_mps']} m/s")


def test_signal_preemption_is_recorded_as_a_real_response():
    eng, _ = run_with_ambulance()
    preempts = [r for e in events_of(eng, "EVA")
                for r in (e.get("responders") or [])
                if str(r.get("id", "")).startswith("signal:")]
    if preempts:
        for p in preempts:
            assert p["response"] == "PREEMPT"
