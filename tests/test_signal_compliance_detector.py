"""
Tests for the independent traffic-signal compliance detector
(src/safety/signal_compliance.py) and the minimum-green floor it exists to
help police (src/intersection_manager.py).

The detector's value depends entirely on it being able to report a
violation. A detector that always returns 0 is the hard-coded 0 it
replaced, wearing a class. So these tests drive it with traffic that
complies AND with traffic that does not, and check it can tell them apart.
"""

import contextlib
import io
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork
from src.intersection_manager import (IntersectionManager,          # noqa: E402
                                      SignalTimingPolicy,
                                      DEFAULT_SIGNAL_TIMING_POLICY)
from src.safety import SignalComplianceDetector                     # noqa: E402
from src.simulation_engine import SimulationEngine                  # noqa: E402

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def make_engine():
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json(str(MAP_PATH))
        return SimulationEngine(rn)


class FakeVehicle:
    """Minimal vehicle-shaped object; the detector only reads attributes."""

    def __init__(self, vid, lane_id, position, speed=0.01, vtype="car",
                 committed=None):
        self.id = vid
        self.lane_id = lane_id
        self.position = position
        self.speed = speed
        self.type = vtype
        self.committed_intersection_id = committed
        self.last_transition_tick = None
        self.last_transition_intersection_id = None


def _a_signalised_stop(rn):
    """(lane_id, intersection_id, stop_t, group) for some mid-lane stop line."""
    for lane_id, stops in rn.lane_stops.items():
        for intersection_id, stop_t in stops:
            if 0.05 < stop_t < 0.95:
                group = rn.get_lane_group(lane_id, intersection_id)
                if group:
                    return lane_id, intersection_id, stop_t, group
    raise AssertionError("map has no usable signalised stop line")


def _force_group_red(im, rn, intersection_id, group):
    intersection = rn.get_intersection(intersection_id)
    for idx, phase in enumerate(intersection.phases):
        im.current_phases[intersection_id] = idx
        im.phase_timers[intersection_id] = 0.0
        if im.get_signal_state(intersection_id, group) == "RED":
            return idx
    raise AssertionError(f"{intersection_id} never shows RED to {group}")


def _force_group_green(im, rn, intersection_id, group):
    intersection = rn.get_intersection(intersection_id)
    for idx, phase in enumerate(intersection.phases):
        im.current_phases[intersection_id] = idx
        im.phase_timers[intersection_id] = 0.0
        if im.get_signal_state(intersection_id, group) == "GREEN":
            return idx
    raise AssertionError(f"{intersection_id} never shows GREEN to {group}")


# ── the detector can detect ─────────────────────────────────────────────

def test_detector_flags_a_red_line_crossing():
    engine = make_engine()
    rn, im = engine.road_network, engine.intersection_manager
    lane_id, iid, stop_t, group = _a_signalised_stop(rn)
    _force_group_red(im, rn, iid, group)

    detector = SignalComplianceDetector(rn, im)
    v = FakeVehicle("runner", lane_id, stop_t - 0.01)
    detector.observe_before([v])
    v.position = stop_t + 0.01
    detector.observe_after([v], time=1.0, tick=1)

    assert detector.red_light_violations == 1
    assert detector.stop_line_crossings == 1
    record = detector.violations[-1].to_dict()
    assert record["intersection_id"] == iid
    assert record["group"] == group
    assert record["vehicle_id"] == "runner"


def test_detector_does_not_flag_a_green_crossing():
    engine = make_engine()
    rn, im = engine.road_network, engine.intersection_manager
    lane_id, iid, stop_t, group = _a_signalised_stop(rn)
    _force_group_green(im, rn, iid, group)

    detector = SignalComplianceDetector(rn, im)
    v = FakeVehicle("runner", lane_id, stop_t - 0.01)
    detector.observe_before([v])
    v.position = stop_t + 0.01
    detector.observe_after([v], time=1.0, tick=1)

    assert detector.red_light_violations == 0
    assert detector.green_crossings == 1


def test_detector_separates_a_committed_yellow_crossing_from_a_violation():
    """A vehicle that committed during YELLOW and is caught by RED before it
    reaches the line is doing what the engine's documented rule permits and
    what the all-red clearance exists to cover. It must be counted
    separately, not silently excused and not called a violation."""
    engine = make_engine()
    rn, im = engine.road_network, engine.intersection_manager
    lane_id, iid, stop_t, group = _a_signalised_stop(rn)
    _force_group_red(im, rn, iid, group)

    detector = SignalComplianceDetector(rn, im)
    v = FakeVehicle("committed", lane_id, stop_t - 0.01, committed=iid)
    detector.observe_before([v])
    v.position = stop_t + 0.01
    detector.observe_after([v], time=1.0, tick=1)

    assert detector.red_light_violations == 0
    assert detector.committed_yellow_crossings == 1


def test_detector_counts_a_crossing_made_by_an_intersection_transition():
    """Crossing a stop line usually moves the vehicle onto an outgoing lane,
    which rewrites its position into another lane's frame. The detector must
    still see the crossing -- otherwise every turning vehicle would be
    invisible to it and a 0 would mean nothing."""
    engine = make_engine()
    rn, im = engine.road_network, engine.intersection_manager
    lane_id, iid, stop_t, group = _a_signalised_stop(rn)
    _force_group_red(im, rn, iid, group)

    detector = SignalComplianceDetector(rn, im)
    v = FakeVehicle("turner", lane_id, stop_t - 0.01)
    detector.observe_before([v])
    # The engine's transition: new lane, new position frame, marker set.
    v.lane_id = "some_other_lane"
    v.position = 0.2
    v.last_transition_tick = 7
    v.last_transition_intersection_id = iid
    detector.observe_after([v], time=1.0, tick=7)

    assert detector.red_light_violations == 1


def test_detector_ignores_a_dead_end_turnaround():
    """_recycle_vehicle also changes lane, but clears the transition marker.
    That must not be read as a stop-line crossing."""
    engine = make_engine()
    rn, im = engine.road_network, engine.intersection_manager
    lane_id, iid, stop_t, group = _a_signalised_stop(rn)
    _force_group_red(im, rn, iid, group)

    detector = SignalComplianceDetector(rn, im)
    v = FakeVehicle("recycled", lane_id, stop_t - 0.01)
    detector.observe_before([v])
    v.lane_id = "opposite_lane"
    v.position = 0.05
    v.last_transition_tick = None          # cleared by _recycle_vehicle
    detector.observe_after([v], time=1.0, tick=7)

    assert detector.red_light_violations == 0
    assert detector.stop_line_crossings == 0


def test_detector_records_valid_stops_and_green_releases():
    engine = make_engine()
    rn, im = engine.road_network, engine.intersection_manager
    lane_id, iid, stop_t, group = _a_signalised_stop(rn)
    _force_group_red(im, rn, iid, group)

    detector = SignalComplianceDetector(rn, im)
    v = FakeVehicle("waiter", lane_id, stop_t - 0.02, speed=0.0)
    detector.observe_before([v])              # stationary at a red line
    detector.observe_after([v], time=1.0, tick=1)
    assert detector.valid_stops == 1
    assert detector.green_releases == 0

    _force_group_green(im, rn, iid, group)
    detector.observe_before([v])              # now green, still short of line
    v.speed = 0.01                            # moving off
    detector.observe_after([v], time=2.0, tick=2)
    assert detector.green_releases == 1


# ── live engine: measured compliance ────────────────────────────────────

def test_live_engine_reports_zero_violations_with_real_traffic():
    """A short live run must produce genuine stop-line crossings (so the
    detector is actually exercised) and zero red-light violations."""
    random.seed(4321)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json(str(MAP_PATH))
        engine = SimulationEngine(rn)
        engine.spawn_agents({"vehicles": 25, "pedestrians": 15})
        for _ in range(int(90 / DT)):
            engine.update(DT)

    summary = engine.get_metrics()["safety"]["signal_compliance"]
    assert summary["stop_line_crossings"] > 0, (
        "no vehicle reached a stop line -- the detector proved nothing")
    assert summary["green_crossings"] > 0
    assert summary["red_light_violations"] == 0, summary["recent_violations"]
    assert summary["emergency_exceptions"] == 0
    assert engine.get_metrics()["safety"]["signal_violations"] == \
        summary["red_light_violations"]


# ── minimum green ───────────────────────────────────────────────────────

def test_policy_minimum_green_is_enforced_against_preemption():
    """The controller-level regression for the defect this pass fixed: an
    emergency request arriving 0.3 s into a green used to serve that green
    for a measured 0.80 s."""
    from src.road_network import SignalPhase, Intersection

    def build():
        ix = Intersection("ix", "Test", [0, 0])
        for name, dur, state, group in [
                ("G NS", 26.0, "GREEN", "NS"), ("Y NS", 4.0, "YELLOW", "NS"),
                ("AR", 2.5, "RED", "ALLRED"),
                ("G EW", 26.0, "GREEN", "EW"), ("Y EW", 4.0, "YELLOW", "EW"),
                ("AR", 2.5, "RED", "ALLRED")]:
            ix.add_phase(SignalPhase(name, dur, state, group))
        return ix

    ix = build()
    with contextlib.redirect_stdout(io.StringIO()):
        im = IntersectionManager([ix])
    served = []
    prev_idx, elapsed = im.get_current_phase("ix"), 0.0
    t = 0.0
    while t < 30.0:
        im.clear_traffic_state()
        if t >= 0.3:
            im.set_emergency_active("ix", "EW")
        im.update(DT)
        t += DT
        idx = im.get_current_phase("ix")
        if idx != prev_idx:
            served.append((ix.phases[prev_idx].state, round(elapsed, 3)))
            prev_idx, elapsed = idx, DT
        else:
            elapsed += DT

    green_served = next(d for s, d in served if s == "GREEN")
    assert green_served >= DEFAULT_SIGNAL_TIMING_POLICY.minimum_green_s - 2 * DT, (
        f"conflicting green truncated to {green_served:.2f} s, below the "
        f"{DEFAULT_SIGNAL_TIMING_POLICY.minimum_green_s} s minimum")
    # Yellow and all-red still run in full.
    yellow_served = next(d for s, d in served if s == "YELLOW")
    assert yellow_served >= 4.0 - 2 * DT


def test_minimum_green_never_exceeds_a_phases_own_plan():
    """A plan asking for a 5 s green gets a 5 s minimum, not a 7 s green --
    the policy floor must never lengthen a phase beyond its plan."""
    from src.road_network import SignalPhase, Intersection

    ix = Intersection("ix", "Test", [0, 0])
    for name, dur, state, group in [
            ("G NS", 5.0, "GREEN", "NS"), ("Y NS", 4.0, "YELLOW", "NS"),
            ("AR", 2.5, "RED", "ALLRED"),
            ("G EW", 5.0, "GREEN", "EW"), ("Y EW", 4.0, "YELLOW", "EW"),
            ("AR", 2.5, "RED", "ALLRED")]:
        ix.add_phase(SignalPhase(name, dur, state, group))
    with contextlib.redirect_stdout(io.StringIO()):
        im = IntersectionManager([ix], policy=SignalTimingPolicy(minimum_green_s=7.0))

    assert im._minimum_green_for("ix", 0) == 5.0
    served, prev_idx, elapsed, t = [], im.get_current_phase("ix"), 0.0, 0.0
    while t < 20.0:
        im.clear_traffic_state()
        im.update(DT)
        t += DT
        idx = im.get_current_phase("ix")
        if idx != prev_idx:
            served.append((ix.phases[prev_idx].state, round(elapsed, 3)))
            prev_idx, elapsed = idx, DT
        else:
            elapsed += DT
    green_served = next(d for s, d in served if s == "GREEN")
    assert abs(green_served - 5.0) < 0.05, green_served


def test_per_phase_min_green_override_is_honoured():
    from src.road_network import SignalPhase, Intersection

    ix = Intersection("ix", "Test", [0, 0])
    ix.add_phase(SignalPhase("G NS", 26.0, "GREEN", "NS", min_green=12.0))
    ix.add_phase(SignalPhase("Y NS", 4.0, "YELLOW", "NS"))
    ix.add_phase(SignalPhase("AR", 2.5, "RED", "ALLRED"))
    ix.add_phase(SignalPhase("G EW", 26.0, "GREEN", "EW"))
    ix.add_phase(SignalPhase("Y EW", 4.0, "YELLOW", "EW"))
    ix.add_phase(SignalPhase("AR", 2.5, "RED", "ALLRED"))
    with contextlib.redirect_stdout(io.StringIO()):
        im = IntersectionManager([ix])

    assert im._minimum_green_for("ix", 0) == 12.0      # override
    assert im._minimum_green_for("ix", 3) == \
        DEFAULT_SIGNAL_TIMING_POLICY.minimum_green_s   # policy default
