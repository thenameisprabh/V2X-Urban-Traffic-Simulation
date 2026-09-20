"""
Traffic must keep flowing.

This suite exists because of a defect these tests would have caught: the
network deadlocked at around 25 vehicles — average speed decaying to
0.28 m/s with 24 of 25 vehicles stopped — and it did so on a green signal
with clear road ahead, so nothing in the safety metrics registered it. It
was not congestion; it was two clearance checks holding each other still
(see _turning_self_clearance_factor and _cross_traffic_clearance_factor).

A simulation that quietly grinds to a halt looks fine in a screenshot and
is useless in every other respect, so "still moving after several minutes"
is asserted here as a first-class property, at the densities the scenario
presets actually use.

These runs are deliberately long — the deadlock they guard against only
became visible after roughly two minutes of simulated time, so a short run
would pass while the defect was present. They are the slowest tests in the
suite; deselect them with `-m "not soak"` when iterating.
"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0

# Below this average speed (m/s) the network is not flowing — it is walking
# pace for a whole city of vehicles, which on this map's 30-50 km/h streets
# means something is holding traffic still rather than metering it.
FLOWING_MIN_AVERAGE_MPS = 1.0

pytestmark = pytest.mark.soak


def run(vehicles, pedestrians, seconds, seed=1234):
    import random
    random.seed(seed)
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    engine = SimulationEngine(rn)
    engine.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})

    samples = []
    for tick in range(int(60 * seconds)):
        engine.update(DT)
        if tick % 600 == 0:          # every 10 s of simulated time
            samples.append(engine.get_metrics()["vehicles"]["average_speed_mps"])
    return engine, samples


@pytest.mark.parametrize("vehicles,pedestrians", [
    (12, 12),    # "light" preset
    (25, 10),    # "heavy" preset
    (25, 25),    # heavy traffic AND heavy foot traffic
])
def test_network_keeps_flowing(vehicles, pedestrians):
    engine, samples = run(vehicles, pedestrians, seconds=180)
    final = samples[-1]
    assert final >= FLOWING_MIN_AVERAGE_MPS, (
        f"network stalled at {final:.2f} m/s with {vehicles} vehicles / "
        f"{pedestrians} pedestrians; speed trace: "
        f"{[round(s, 2) for s in samples]}")


@pytest.mark.parametrize("vehicles,pedestrians", [
    (12, 12), (25, 25), (40, 25),
])
def test_no_collisions_at_any_density(vehicles, pedestrians):
    engine, _samples = run(vehicles, pedestrians, seconds=120)
    safety = engine.get_metrics()["safety"]
    assert safety["collisions"] == 0, (
        f"{safety['collisions']} real footprint collisions at {vehicles} "
        f"vehicles / {pedestrians} pedestrians "
        f"(min separation {safety['min_separation_m']} m)")


def test_vehicles_are_not_all_stopped_at_the_end_of_a_long_run():
    engine, _ = run(25, 20, seconds=150)
    metrics = engine.get_metrics()
    stopped = metrics["vehicles"]["stopped"]
    active = metrics["vehicles"]["active"]
    assert stopped < active, (
        f"every one of {active} vehicles is stationary — the network is "
        "deadlocked, not congested")


def test_signal_compliance_holds_while_flowing():
    """Throughput must not have been bought by letting vehicles run reds."""
    engine, _ = run(25, 20, seconds=120)
    assert engine.get_metrics()["safety"]["signal_violations"] == 0


def test_dense_traffic_still_produces_v2x_activity():
    """A stalled network generates no interesting V2X either; a flowing one
    should show real conflicts and yields."""
    engine, _ = run(30, 25, seconds=120)
    for _ in range(10):
        engine.update(DT)
        engine.get_state()

    metrics = engine.get_metrics()
    assert metrics["v2x"]["messages_total"] > 0
    assert metrics["v2x"]["events"]["total_responses"] > 0, (
        "no vehicle responded to any V2X message in two minutes of dense "
        "traffic — communication is not affecting behaviour")
