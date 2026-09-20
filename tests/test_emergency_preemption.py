"""
Regression test for IntersectionManager emergency signal preemption
(src/intersection_manager.py, _update_intersection).

Bug this guards against: the "force rapid transition through a non-target
phase" deadline used to be recomputed every tick as
`phase_timers + 0.5` -- but phase_timers had already been incremented by dt
that same tick, so the deadline was always ~0.5s ahead of the current
elapsed time on every tick, a moving target the "phase_timers >=
effective_duration" check could never catch. Confirmed via a real
before/after run: an emergency vehicle waiting on a RED approach had zero
effect on when that approach reached GREEN. Fixed by computing the deadline
once per phase and reusing it.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork
from src.intersection_manager import DEFAULT_SIGNAL_TIMING_POLICY
from src.simulation_engine import SimulationEngine, Vehicle

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0
MIN_GREEN_S = DEFAULT_SIGNAL_TIMING_POLICY.minimum_green_s


def make_engine():
    road_network = RoadNetwork()
    road_network.load_from_json(str(MAP_PATH))
    return SimulationEngine(road_network)


def _time_to_ew_green(with_emergency, max_ticks=3000):
    engine = make_engine()
    if with_emergency:
        v = Vehicle(id="ev_test", lane_id="lane_main_ew_1", position=0.35,
                    speed=0.0, vehicle_type="emergency")
        engine.vehicles.append(v)
    t = 0.0
    for _ in range(max_ticks):
        engine.update(DT)
        t += DT
        if engine.intersection_manager.get_signal_state("intersection_main", "EW") == "GREEN":
            return t
    return None


def _phase_durations(intersection):
    return {(p.state, p.direction): p.duration for p in intersection.phases}


def test_emergency_vehicle_shortens_wait_for_its_own_green():
    """intersection_main starts NS-GREEN/EW-RED. An emergency vehicle
    waiting on the EW approach must reach EW-GREEN meaningfully sooner than
    the ordinary NS-green + yellow + clearance sequence would otherwise take.

    Bound: the conflicting NS green is served for its MINIMUM GREEN
    (SignalTimingPolicy.minimum_green_s) plus the truncation grace, then the
    NS yellow and the all-red clearance run in full.

    This bound was previously `0.5 + clearance`, which encoded the
    controller's then-behaviour of cutting a conflicting green to 0.5 s
    regardless of how briefly it had been running. That was measured to
    serve a 26 s NS green for 0.80 s — releasing a standing queue and
    arresting it again before the first vehicle cleared the stop line. The
    minimum-green floor added in the P1 signal-safety pass replaces it. The
    floor makes the system slower and safer; the assertions that matter
    (preemption genuinely helps, and clearance is never skipped) are
    unchanged."""
    t_without = _time_to_ew_green(with_emergency=False)
    t_with = _time_to_ew_green(with_emergency=True)

    main = next(ix for ix in make_engine().road_network.intersections
                if ix.id == "intersection_main")
    d = _phase_durations(main)
    clearance = d[("YELLOW", "NS")] + d[("RED", "ALLRED")]

    assert t_without is not None and t_with is not None
    assert t_with < t_without
    # genuinely fast-tracked, but never below the minimum green
    assert t_with <= MIN_GREEN_S + 0.5 + clearance + 0.25
    assert t_with >= clearance                    # ...without skipping clearance


def test_preemption_never_serves_a_green_below_its_minimum():
    """Safety invariant for the P1 signal pass: with a preemption request
    standing at every junction for the whole run, no GREEN phase that
    *completes* may have been served for less than its minimum green.

    Measured from served phase durations, not from the controller's own
    claim: the loop times each phase itself and compares against
    SignalTimingPolicy.minimum_green_s (bounded by the phase's own planned
    duration, since a plan asking for a shorter green gets that)."""
    engine = make_engine()
    im = engine.intersection_manager
    phases = {ix.id: ix.phases for ix in engine.road_network.intersections}
    planned = {ix.id: [p.duration for p in ix.phases]
               for ix in engine.road_network.intersections}

    running = {}
    greens_completed = 0
    shortest = {}
    for _ in range(int(240 / DT)):
        im.clear_traffic_state()
        for iid in phases:
            im.set_emergency_active(iid, "EW")
        im.update(DT)
        for iid in phases:
            idx = im.get_current_phase(iid)
            prev = running.get(iid)
            if prev is not None and prev[0] != idx:
                phase = phases[iid][prev[0]]
                if (phase.state or "").upper() == "GREEN":
                    floor = min(MIN_GREEN_S, planned[iid][prev[0]])
                    assert prev[1] >= floor - 2 * DT, (
                        f"{iid} {phase.name} served {prev[1]:.2f} s, "
                        f"below its {floor:.2f} s minimum green")
                    greens_completed += 1
                    key = (iid, phase.name)
                    shortest[key] = min(shortest.get(key, prev[1]), prev[1])
                running[iid] = (idx, DT)
            else:
                running[iid] = (idx, (prev[1] + DT) if prev else DT)

    assert greens_completed > 0, "no green phase completed during the run"


def test_preemption_state_machine_validates_and_reports():
    """The controller exposes a REQUEST -> VALIDATE -> TRANSITION -> ACTIVE
    machine, rejects a request for a movement it cannot serve, and reports a
    measured request-to-green transition time."""
    engine = make_engine()
    im = engine.intersection_manager
    iid = "intersection_main"

    assert im.preemption_info(iid)["state"] == "NONE"

    # A group this junction has no green for must be rejected, not invented.
    im.clear_traffic_state()
    im.set_emergency_active(iid, "TRAM")
    im.update(DT)
    rejected = im.preemption_info(iid)
    assert rejected["state"] == "REJECTED"
    assert "TRAM" in (rejected["reject_reason"] or "")

    # A real group is validated and eventually granted.
    engine = make_engine()
    im = engine.intersection_manager
    granted = None
    for _ in range(int(120 / DT)):
        im.clear_traffic_state()
        im.set_emergency_active(iid, "EW")
        im.update(DT)
        info = im.preemption_info(iid)
        if info["state"] == "ACTIVE":
            granted = info
            break
    assert granted is not None, "preemption never reached ACTIVE"
    assert granted["group"] == "EW"
    assert granted["transition_time_s"] is not None
    assert granted["transition_time_s"] > 0


def test_preemption_never_shortens_yellow_clearance_or_pedestrian_phases():
    """With an emergency vehicle requesting every junction's EW group,
    every YELLOW, all-red and pedestrian phase that runs must last its full
    planned duration. Only a conflicting GREEN may end early."""
    engine = make_engine()
    im = engine.intersection_manager
    planned = {ix.id: [p.duration for p in ix.phases]
               for ix in engine.road_network.intersections}
    phases = {ix.id: ix.phases for ix in engine.road_network.intersections}

    running = {}          # intersection id -> (phase index, elapsed)
    checked = 0
    for _ in range(int(120 / DT)):
        im.clear_traffic_state()
        for iid in planned:
            im.set_emergency_active(iid, "EW")
        im.update(DT)
        for iid in planned:
            idx = im.get_current_phase(iid)
            prev = running.get(iid)
            if prev is not None and prev[0] != idx:
                phase = phases[iid][prev[0]]
                if (phase.state or "").upper() != "GREEN":
                    assert prev[1] >= planned[iid][prev[0]] - 2 * DT, (
                        f"{iid} {phase.name} ({phase.state}/{phase.direction}) "
                        f"ran {prev[1]:.2f} s of {planned[iid][prev[0]]} s under preemption")
                    checked += 1
                running[iid] = (idx, DT)
            else:
                running[iid] = (idx, (prev[1] + DT) if prev else DT)
    assert checked > 0, "no non-green phase completed during the run"
