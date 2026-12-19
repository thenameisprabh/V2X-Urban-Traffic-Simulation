"""
Braking profile, car-following and queue discharge (2026-11-16 pass).

Every scene here is one of tools/brake_profile.py's -- the same code that
produced the before/after table in docs/PASS_2026_11_16.md -- so the numbers
asserted are the numbers reported. Each assertion states the value measured
on the engine BEFORE the pass (attic/pre_pass_2026_11_16), which is what it
guards against.

What is deliberately NOT asserted: that no vehicle ever brakes harder than a
tyre allows. A stop the vehicle has no room for is still commanded at once
(the engine never softens a stop it needs); those are counted
(engine.brake_overrides) and reported, not hidden.
"""
import contextlib
import io
import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.road_network as rn                      # noqa: E402
import src.simulation_engine as se                 # noqa: E402
import tools.brake_profile as bp                   # noqa: E402
from src.simulation_engine import (                # noqa: E402
    FOLLOWING_TIME_HEADWAY_S, FULL_BRAKE_DECEL_MPS2, ICA_YIELD_DECEL_MPS2,
    QUEUE_STANDSTILL_GAP_M, SERVICE_BRAKE_DECEL_MPS2,
    SIGNAL_FRONT_BUMPER_GAP_M, STOP_ROOM_GUARD_M)

DT = 1.0 / 60.0
# Speed left when the stopping envelope reaches its guard distance; dropped
# in the last tick. Anything above this in one tick is a step, not braking.
FINAL_SNAP_MPS = math.sqrt(2.0 * FULL_BRAKE_DECEL_MPS2 * STOP_ROOM_GUARD_M) + 0.05


@pytest.fixture(scope="module")
def scenes():
    return bp.scenes(se, rn)


def test_red_light_stop_is_a_service_stop_not_a_crawl(scenes):
    r = scenes["red_light"]
    # Before: 7.47 s between 1.0 and 0.05 m/s; at rest 18.7 s after the start.
    assert r["crawl_s"] is not None and r["crawl_s"] < 1.0
    assert r["at_rest_s"] < 12.0
    assert r["largest_one_tick_drop_mps"] <= FINAL_SNAP_MPS
    # The resting point is the one the signal rule always used.
    assert r["front_bumper_to_stop_line_m"] == pytest.approx(
        SIGNAL_FRONT_BUMPER_GAP_M, abs=0.05)
    assert r["red_light_violations"] == 0


def test_a_queued_car_keeps_its_standstill_gap(scenes):
    """Before: stopped at 5.0 m, then granted a deadlock creep 4 s later and
    rolled to 0.56 m from the bumper ahead (the leader was only waiting at a
    red light). The scene runs 25 s -- well past the 4 s trigger."""
    r = scenes["queue"]
    assert r["gap_to_leader_m"] == pytest.approx(QUEUE_STANDSTILL_GAP_M, abs=0.1)
    assert r["final_speed_mps"] == 0.0
    assert r["crawl_s"] < 1.0
    assert r["collisions"] == 0


def test_yellow_with_room_to_stop_is_a_smooth_stop(scenes):
    """Before: 11.0 -> 6.96 m/s in ONE tick (242 m/s^2) when the light turned
    yellow 20 m out. Now a constant ~3.5 m/s^2 stop -- and the decision to
    stop is kept (the first version of this pass braked to 4.9 m/s, then
    'committed' and accelerated through)."""
    r = scenes["yellow_20m"]
    assert r["largest_one_tick_drop_mps"] <= FINAL_SNAP_MPS
    assert r["final_speed_mps"] == 0.0
    assert r["front_bumper_to_stop_line_m"] == pytest.approx(
        SIGNAL_FRONT_BUMPER_GAP_M, abs=0.05)
    assert r["red_light_violations"] == 0


def test_yellow_inside_the_dilemma_zone_goes_through_without_braking(scenes):
    """14 m out at 11 m/s the stopping model needs 17.0 m: the car cannot
    stop safely and continues. Before: ordered to stop, 11.0 -> 4.54 m/s in
    one tick."""
    r = scenes["yellow_14m"]
    assert r["peak_decel_mps2"] == 0.0
    assert r["final_speed_mps"] == pytest.approx(11.0, abs=0.01)
    assert r["red_light_violations"] == 0
    assert r["collisions"] == 0


def test_platoon_on_green_keeps_a_time_headway_without_steps(scenes):
    """Four cars 9.5 m apart at 11 m/s. Before: the second car lost 9.0 m/s
    in one tick. Now they open the gap gradually towards standstill gap +
    headway x speed."""
    r = scenes["green_platoon"]
    assert r["largest_one_tick_drop_mps"] < 0.1
    want = QUEUE_STANDSTILL_GAP_M + FOLLOWING_TIME_HEADWAY_S * 11.0
    for gap in r["bumper_gaps_m_after_12s"]:
        assert 9.5 < gap <= want + 1.0


def test_occupied_junction_is_approached_with_a_service_stop(scenes):
    """Green light, a vehicle standing in the box. Before: 11.0 -> 0 m/s in
    one tick at the entry gate (660 m/s^2)."""
    r = scenes["junction_held"]
    assert r["largest_one_tick_drop_mps"] <= FINAL_SNAP_MPS
    assert r["crawl_s"] is not None and r["crawl_s"] < 1.0
    assert r["collisions"] == 0


def test_queue_discharge_is_not_one_vehicle_per_box_transit(scenes):
    """Six cars at a red line, then green. Before: the sixth crossed the line
    27.8 s after green (one every 5.3 s) because the entry gate admitted one
    vehicle to the box at a time, even behind its own leader."""
    r = scenes["discharge"]
    times = r["front_crosses_line_s_after_green"]
    assert all(t is not None for t in times)
    assert times[-1] < 20.0
    assert r["collisions"] == 0
    assert r["red_light_violations"] == 0
    assert r["largest_one_tick_drop_mps"] < 1.1   # a refused-turn hold at <= 1 m/s


# ── the helper's contract, without a scene ───────────────────────────────

def _one_car(speed_mps, free_mps=11.0):
    eng, L, stop = bp.setup(se, rn)
    v = bp.add(se, eng, "probe", 80.0, stop, speed_mps, free_mps=free_mps)
    return eng, v


def test_stop_room_factor_never_commands_more_than_the_room_allows():
    """Whatever the regime, the commanded speed can be shed at
    FULL_BRAKE_DECEL_MPS2 within the room: a stop is never softened."""
    for speed in (0.0, 2.0, 6.0, 11.0):
        for room in (0.001, 0.05, 0.5, 2.0, 8.0, 30.0):
            eng, v = _one_car(speed)
            cmd = eng._stop_room_factor(v, room) * eng._free_speed_mps(v)
            limit = math.sqrt(2.0 * FULL_BRAKE_DECEL_MPS2 * max(0.0, room))
            assert cmd <= max(limit, speed) + 1e-9
            if speed > limit:
                assert cmd <= limit + 1e-9, (speed, room, cmd)


def test_stop_room_factor_is_exactly_zero_with_no_room():
    eng, v = _one_car(5.0)
    assert eng._stop_room_factor(v, 0.0) == 0.0
    assert eng._stop_room_factor(v, -3.0) == 0.0
    assert eng._stop_room_factor(v, STOP_ROOM_GUARD_M) == 0.0


def test_stop_room_factor_service_envelope_and_constant_rate_regimes():
    eng, v = _one_car(4.0)
    # 4 m/s with 20 m: under the envelope sqrt(2 * 2.5 * 20) = 10 m/s.
    assert eng._stop_room_factor(v, 20.0) * 11.0 == pytest.approx(
        math.sqrt(2.0 * SERVICE_BRAKE_DECEL_MPS2 * (20.0 - STOP_ROOM_GUARD_M)), abs=1e-6)
    eng, v = _one_car(10.0)
    # 10 m/s with 10 m: 5 m/s^2 needed -> one tick of exactly that.
    needed = 100.0 / (2.0 * (10.0 - STOP_ROOM_GUARD_M))
    assert eng._stop_room_factor(v, 10.0) * 11.0 == pytest.approx(
        10.0 - needed * DT, abs=1e-6)
    # 10 m/s with 2 m: 25 m/s^2 needed -> not physical; applied at once and counted.
    before = eng.brake_overrides
    assert eng._stop_room_factor(v, 2.0) * 11.0 == pytest.approx(
        math.sqrt(2.0 * FULL_BRAKE_DECEL_MPS2 * (2.0 - STOP_ROOM_GUARD_M)), abs=1e-6)
    assert eng.brake_overrides == before + 1


def test_slow_to_factor_reaches_a_yield_speed_at_a_braking_rate():
    """An ICA / emergency / advisory slow-down is a speed, not a stop point:
    reached at a braking rate. Before: 10.8 -> 8.2 m/s in one tick."""
    eng, v = _one_car(11.0)
    f = eng._slow_to_factor(v, 0.25, ICA_YIELD_DECEL_MPS2)
    assert f * 11.0 == pytest.approx(11.0 - ICA_YIELD_DECEL_MPS2 * DT, abs=1e-9)
    # Already at or below the target: the rule's own factor, untouched.
    eng, v = _one_car(2.0)
    assert eng._slow_to_factor(v, 0.25, ICA_YIELD_DECEL_MPS2) == 0.25
    assert eng._slow_to_factor(v, 1.0, ICA_YIELD_DECEL_MPS2) == 1.0


def test_a_queue_behind_a_red_light_is_not_a_deadlock_group():
    """Three cars standing at a red light for 12 s: none is granted a
    deadlock creep and no deadlock group is reported."""
    eng, L, stop = bp.setup(se, rn)
    cars = []
    centre = SIGNAL_FRONT_BUMPER_GAP_M + 2.25
    for i in range(3):
        cars.append(bp.add(se, eng, f"q{i}", centre, stop, 0.0))
        centre += 4.5 + QUEUE_STANDSTILL_GAP_M
    grants = 0
    t = 0.0
    while t < 12.0:
        bp.force(eng, bp.LANE, "RED")
        with contextlib.redirect_stdout(io.StringIO()):
            eng.update(DT)
        t += DT
        grants += len(eng._deadlock_groups)
        assert all(c.creep_claim is None for c in cars)
    assert grants == 0
    gaps = [(a.position - b.position) * L - 4.5 for a, b in zip(cars, cars[1:])]
    assert all(g == pytest.approx(QUEUE_STANDSTILL_GAP_M, abs=0.05) for g in gaps)


def test_a_car_behind_a_turner_from_its_own_lane_is_not_a_deadlock_member():
    """The car ahead has committed its turn out of this lane and stalled on
    the arc (seed 42: stopped there by a pedestrian, then rolled back). The
    follower is queued behind it, not deadlocked with it: no creep grant
    (measured before: crept from 5.0 m to 0.45 m). A car held by a turner
    from ANOTHER lane is still arbitrated as before."""
    eng, L, stop = bp.setup(se, rn)
    lead = bp.add(se, eng, "lead", SIGNAL_FRONT_BUMPER_GAP_M + 2.25, stop, 0.0)
    back = bp.add(se, eng, "back", SIGNAL_FRONT_BUMPER_GAP_M + 2.25 + 4.5
                  + QUEUE_STANDSTILL_GAP_M, stop, 0.0)
    for v in (lead, back):
        v.stall_time = 60.0
    eng._blocking_sources = {"back": {"lead": 0.45}, "lead": {"back": 0.45}}
    factors = {"back": 0.0, "lead": 0.0}
    # The arc below is a marker, not geometry: keep the leader drawn where
    # it stands (an unstarted arc is drawn there anyway).
    lead_pose = eng._resolve_vehicle_pose(lead)
    real_pose = eng._resolve_vehicle_pose
    eng._resolve_vehicle_pose = lambda v: lead_pose if v is lead else real_pose(v)

    def members(from_lane):
        lead.turn_arc = {"from_lane": from_lane, "start_t": lead.position,
                         "end_t": lead.position + 0.01}
        lead.creep_claim = back.creep_claim = None
        eng._resolve_deadlocks(DT, factors, {})
        return {m for g in eng._deadlock_groups for m in g["members"]}

    assert "back" not in members(bp.LANE)
    assert "back" in members("some_other_lane")
