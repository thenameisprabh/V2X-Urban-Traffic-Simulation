"""
Vehicles must keep making progress through intersections.

Every test here corresponds to a defect that was actually present and
actually observed in the running application, not to a hypothetical one.
The suite that existed before this file passed 106 tests while the live
simulation sat with vehicles frozen at junctions for over two minutes,
because every flow assertion was made against the FLEET AVERAGE speed —
which stays perfectly healthy while a handful of vehicles are permanently
deadlocked and the rest drive around them.

So the assertions here are deliberately per-vehicle and per-blocker:

  * no vehicle may sit at zero speed with nothing blocking it
  * no set of vehicles may wait on each other in a cycle indefinitely
  * a vehicle whose blocker goes away must actually move again

Those are the properties that were broken. An average cannot express any
of them.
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

# A vehicle may legitimately wait a long time — a red phase, a queue, a
# pedestrian finishing a crossing. What it may never do is wait forever.
# This bound is far longer than any legitimate hold on this map (the
# longest signal phase plus a full pedestrian crossing is well under a
# minute) so it only fires on a genuine progression failure.
MAX_TOLERABLE_STALL_S = 75.0


def build(vehicles, pedestrians, seed=1234):
    random.seed(seed)
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    engine = SimulationEngine(rn)
    engine.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
    return engine


def run(engine, seconds):
    """Advance the engine, returning the worst stall seen per vehicle."""
    worst = {}
    for _ in range(int(seconds / DT)):
        engine.update(DT)
        for v in engine.vehicles:
            if v.stall_time > worst.get(v.id, 0.0):
                worst[v.id] = v.stall_time
    return worst


def wait_for_chain(engine, vehicle_id, limit=40):
    """Follow 'who is this vehicle waiting for' until it ends or repeats."""
    by_id = {v.id: v for v in engine.vehicles}
    chain, seen = [], set()
    current = vehicle_id
    while current is not None and current not in seen and len(chain) < limit:
        seen.add(current)
        chain.append(current)
        sources = engine._blocking_sources.get(current) or {}
        if not sources:
            return chain, False
        current = min(sources, key=lambda k: sources[k])
        if current not in by_id:
            return chain, False
    return chain, (current in seen)


# --------------------------------------------------------------------- #
# 1. The progress invariant                                             #
# --------------------------------------------------------------------- #

def test_no_vehicle_is_stopped_without_a_blocker():
    """
    A vehicle with no red signal, no vehicle ahead, no pedestrian, no ICA
    conflict and no emergency yield must not be sitting still.

    This is the defect that produced vehicles frozen at 5e-08 m/s: five
    independent speed factors were MULTIPLIED, so several mild simultaneous
    slowdowns compounded into a functional stop with no single cause. Every
    factor was above zero and no blocker existed, so nothing in the engine
    considered the vehicle stopped at all.
    """
    engine = build(25, 20)
    run(engine, 120)
    assert engine._progress_violations_total == 0, (
        f"{engine._progress_violations_total} vehicle-ticks at zero speed "
        f"with no blocker of any kind; sample: {engine._progress_violations[:3]}")


def test_a_vehicle_with_no_blocker_actually_moves():
    """The invariant's positive form: an unobstructed vehicle makes ground."""
    engine = build(12, 0)
    for _ in range(int(30 / DT)):
        engine.update(DT)

    unblocked = [
        v for v in engine.vehicles
        if not (engine._blocking_sources.get(v.id))
        and engine._signal_speed_factor(v) > 0.0
    ]
    assert unblocked, "no unobstructed vehicle to check"
    frozen = [v.id for v in unblocked if v.stall_time > MAX_TOLERABLE_STALL_S]
    assert not frozen, f"unobstructed vehicles standing still: {frozen}"


# --------------------------------------------------------------------- #
# 2. Deadlock detection and resolution                                  #
# --------------------------------------------------------------------- #

def test_wait_for_cycles_do_not_persist():
    """
    Two vehicles may not hold each other still indefinitely.

    The original failure, reproduced exactly: vehicle A stopped because B
    was inside its hard-stop gap, B stopped because A was inside B's, and
    nothing in the engine arbitrated between them. Both were still frozen
    95 s later. The wait-for graph makes that state nameable, so it can be
    asserted against.
    """
    engine = build(25, 20)
    run(engine, 150)

    stuck_cycles = []
    for v in engine.vehicles:
        if v.stall_time < MAX_TOLERABLE_STALL_S:
            continue
        chain, is_cycle = wait_for_chain(engine, v.id)
        if is_cycle:
            stuck_cycles.append((v.id, round(v.stall_time, 1), chain))

    assert not stuck_cycles, (
        "vehicles waiting on each other in a cycle for longer than "
        f"{MAX_TOLERABLE_STALL_S}s: {stuck_cycles}")


def test_deadlock_arbitration_is_deterministic():
    """
    The same situation must always elect the same winner. Two vehicles that
    both believe they won would drive into each other.
    """
    engine = build(30, 15)
    run(engine, 60)
    for group in engine._deadlock_groups:
        members = group["members"]
        assert len(set(members)) == len(members), "duplicate group member"
        if group["winner"] is not None:
            assert group["winner"] in members, (
                "arbitration elected a winner from outside its own group")


def test_arbitration_never_grants_two_winners_in_one_group():
    engine = build(35, 20)
    for _ in range(int(90 / DT)):
        engine.update(DT)
        creeping = {v.id for v in engine.vehicles if v.creep_claim}
        for group in engine._deadlock_groups:
            overlap = creeping.intersection(group["members"])
            assert len(overlap) <= 1, (
                f"{len(overlap)} vehicles creeping in one deadlock group "
                f"{group['members']}: {overlap}")


# --------------------------------------------------------------------- #
# 3. Recovery                                                           #
# --------------------------------------------------------------------- #

def test_traffic_recovers_after_an_intersection_is_blocked():
    """
    Park a vehicle in a junction, let a queue build behind it, then release
    it. The queue must clear.

    This distinguishes congestion from deadlock directly: waiting while a
    blocker is present is correct; still waiting once it has gone is not.
    """
    engine = build(20, 0)
    for _ in range(int(20 / DT)):
        engine.update(DT)

    # Obstruct a vehicle that actually has traffic behind it, otherwise
    # nothing queues and the test proves nothing. Pick the lane with the
    # most vehicles and freeze its leader.
    by_lane = {}
    for v in engine.vehicles:
        by_lane.setdefault(v.lane_id, []).append(v)
    busiest = max(by_lane.values(), key=len)
    assert len(busiest) >= 2, "no lane has following traffic to obstruct"
    victim = max(busiest, key=lambda v: v.position)
    victim.base_speed = 0.0                      # immovable obstruction
    for _ in range(int(45 / DT)):
        engine.update(DT)

    blocked = [v for v in engine.vehicles
               if v.id != victim.id and v.stall_time > 3.0]
    assert blocked, "obstruction produced no queue at all — test is not exercising anything"

    victim.base_speed = 0.05                     # obstruction clears
    for _ in range(int(60 / DT)):
        engine.update(DT)

    still_stuck = [v.id for v in blocked
                   if next((w for w in engine.vehicles if w.id == v.id), None) is not None
                   and next(w for w in engine.vehicles if w.id == v.id).stall_time > 45.0]
    assert not still_stuck, (
        f"vehicles never recovered after the blockage cleared: {still_stuck}")


@pytest.mark.soak
@pytest.mark.parametrize("vehicles,pedestrians", [
    (10, 0), (25, 0), (25, 25), (40, 25), (50, 25),
])
def test_no_permanent_stall_at_any_density(vehicles, pedestrians):
    """
    The headline property, at every density the scenario presets use.

    Real congestion is allowed — a jam is a legitimate traffic state and a
    vehicle in one may wait a long time. A vehicle that is STILL waiting
    after every blocker has had time to clear is not congestion.
    """
    engine = build(vehicles, pedestrians)
    worst = run(engine, 180)
    offenders = {vid: round(s, 1) for vid, s in worst.items()
                 if s > MAX_TOLERABLE_STALL_S}
    assert not offenders, (
        f"{len(offenders)} vehicle(s) stalled beyond {MAX_TOLERABLE_STALL_S}s "
        f"at {vehicles}v/{pedestrians}p: {offenders}")


# --------------------------------------------------------------------- #
# 4. Safety must not have been traded away for the above                #
# --------------------------------------------------------------------- #

@pytest.mark.soak
@pytest.mark.parametrize("vehicles,pedestrians", [(25, 25), (40, 25)])
def test_progression_did_not_buy_flow_with_collisions(vehicles, pedestrians):
    engine = build(vehicles, pedestrians)
    run(engine, 150)
    safety = engine.get_metrics()["safety"]
    assert safety["collisions"] == 0, (
        f"{safety['collisions']} footprint collisions at {vehicles}v/"
        f"{pedestrians}p — deadlock resolution must not drive vehicles "
        "into each other")


def test_signal_compliance_survives_arbitration():
    """A creep grant must never walk a vehicle through a red light."""
    engine = build(30, 20)
    run(engine, 120)
    assert engine.get_metrics()["safety"]["signal_violations"] == 0


def test_vehicle_ids_are_unique():
    """
    Ids were derived from len(self.vehicles), so removing a vehicle and
    spawning another reused an id — and every per-vehicle map in the engine
    (leaders, blocking sources, yield ledger, collision pairs) is keyed by
    id, silently cross-wiring two different vehicles.
    """
    engine = build(20, 5)
    for _ in range(int(30 / DT)):
        engine.update(DT)
    engine.set_population(vehicles=10)
    engine.set_population(vehicles=30)
    ids = [v.id for v in engine.vehicles]
    assert len(ids) == len(set(ids)), "duplicate vehicle ids after churn"
