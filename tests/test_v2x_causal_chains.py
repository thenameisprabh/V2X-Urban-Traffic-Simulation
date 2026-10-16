"""
Every V2X chain the brief names ends in a measured behaviour change.

    EVA   ambulance -> EVA -> receiver -> yields -> speed change
    PVM   pedestrian crossing -> PVM -> vehicle -> yields
    SPAT  signal state -> SPaT -> vehicle -> stops/slows

EVA and PVM were already recorded in the causal ledger. SPaT was broadcast
every tick and never linked to anything a vehicle did; it is now. Each
assertion reads the ledger AND the vehicle, so a ledger entry that did not
correspond to a real speed change would fail.
"""

import contextlib
import io
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for extra in (PROJECT_ROOT, PROJECT_ROOT / "tests"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from src.road_network import RoadNetwork                            # noqa: E402
from src.simulation_engine import SPAT_RANGE_M, SimulationEngine    # noqa: E402
from test_signal_compliance_hard import Approach                    # noqa: E402

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"


def events_of(engine, kind):
    return [e for e in engine.v2x_events.recent(500) if e["type"] == kind]


def test_spat_red_produces_a_recorded_stop_with_real_speeds():
    approach = Approach(speed_mps=12.0, gap_m=45.0)
    approach.run(600)
    spat = events_of(approach.engine, "SPAT")
    assert spat, "a vehicle stopped for a red without a SPaT link"
    event = spat[0]
    assert event["trigger_id"] == f"signal:{approach.intersection_id}"
    record = {r["id"]: r for r in event["responders"]}["subject"]
    assert record["speed_after_mps"] < record["speed_before_mps"]
    assert event["detail"]["signal_state"] == "RED"
    assert "visible without V2X" in event["detail"]["awareness"]
    # And the vehicle really did stop.
    assert approach.engine._vehicle_speed_mps(approach.vehicle) < 0.5


def test_green_produces_no_spat_response():
    """No fake events: a vehicle the signal did not slow is not recorded."""
    approach = Approach(speed_mps=12.0, gap_m=45.0)
    approach.run(120, state="GREEN")
    for event in events_of(approach.engine, "SPAT"):
        assert "subject" not in {r["id"] for r in event["responders"]}


def test_spat_is_only_credited_inside_spat_range():
    approach = Approach(speed_mps=12.0, gap_m=45.0)
    approach.run(600)
    for event in events_of(approach.engine, "SPAT"):
        for responder in event["responders"]:
            assert responder["distance_m"] <= SPAT_RANGE_M + 1e-6


@pytest.fixture(scope="module")
def live_with_ambulance():
    random.seed(1234)
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        engine = SimulationEngine(network)
        engine.spawn_agents({"vehicles": 40, "pedestrians": 30})
        for _ in range(60 * 15):
            engine.update(1 / 60)
        engine.spawn_emergency_response()
        for _ in range(60 * 30):
            engine.update(1 / 60)
    return engine


@pytest.mark.parametrize("kind", ["EVA", "PVM", "SPAT"])
def test_each_chain_occurs_in_live_traffic_with_a_real_slowdown(
        live_with_ambulance, kind):
    events = events_of(live_with_ambulance, kind)
    assert events, f"no {kind} episode in 45 s of live traffic"
    slowed = [r for e in events for r in e["responders"]
              if r["speed_after_mps"] < r["speed_before_mps"]]
    assert slowed, f"{kind} episodes recorded no actual slowdown"
