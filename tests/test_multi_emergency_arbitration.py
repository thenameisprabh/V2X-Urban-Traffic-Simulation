"""
Several emergency vehicles at one junction (2026-11-10 pass).

The failure, measured before the fix (tools/multi_ev_census.py, the
pre-change engine): with an ambulance on each of the four approaches to
intersection_main behind short queues, 1 of 4 got through in 180 s; the
longest wait was 165 s. Root causes, each covered below:

  * last-writer-wins signal requests -- every EV wrote the junction's one
    preemption slot, so the EV that came last in engine.vehicles won and the
    others' requests were dropped (test_controller_request_does_not_depend_
    on_vehicle_order);
  * no ordering between EVs on crossing paths -- two entered the box together
    (test_opposing_left_turn_and_straight_never_share_the_box);
  * EVs blocking each other's escape paths -- each one's queue head was held
    by the OTHER ambulance beside its exit, a circular wait no rule broke
    (test_ambulances_on_every_approach_behind_queues_all_get_through).

Scenes are the census's own (tools/multi_ev_census.py), so what is asserted
here is what the before/after table measures. Deterministic: fixed seeds,
fixed placements, no AI.
"""

import contextlib
import importlib.util
import io
import math
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.emergency_arbiter import (EV_ARB_HOLD_MAX_S,  # noqa: E402
                                   EV_ARB_SERVE_MAX_GREEN_S, EmergencyArbiter)

_spec = importlib.util.spec_from_file_location(
    "multi_ev_census", PROJECT_ROOT / "tools" / "multi_ev_census.py")
census = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(census)

DT = census.DT
_RESULTS = {}


def scene(name, seed=42):
    """Run a census scene once per test session."""
    key = (name, seed)
    if key not in _RESULTS:
        _RESULTS[key] = census.run_scene(name, seed)
    return _RESULTS[key]


def assert_safe(res):
    """The invariants every multi-EV scene must keep."""
    assert res["collisions_vv"] == 0, res
    assert res["collisions_vp"] == 0, res
    assert res["conflicts"] == 0, res["conflict_pairs"]
    assert res["red_entries"] == 0, res["red_entries"]
    assert res["ped_under_yields"] == 0
    assert res["deadlocks_outside"] == 0


def assert_all_through(res):
    assert res["evs"] >= 2
    assert res["passed"] == res["evs"], res["records"]
    assert res["clear_s"] is not None


# ── scenes ──────────────────────────────────────────────────────────────

def test_two_perpendicular_ambulances():
    res = scene("perpendicular")
    assert_safe(res)
    assert_all_through(res)
    # The one on the current green is not made to wait for the other.
    first = min(res["records"], key=lambda r: r["entered"])
    assert first["wait_s"] == 0.0
    assert res["clear_s"] <= 20.0


def test_three_ambulances_one_junction():
    res = scene("three")
    assert_safe(res)
    assert_all_through(res)
    assert res["wait_max_s"] <= 10.0


def test_four_ambulances_arriving_together():
    res = scene("four")
    assert_safe(res)
    assert_all_through(res)
    assert res["clear_s"] <= 25.0


def test_four_ambulances_with_turns():
    res = scene("four_turning")
    assert_safe(res)
    assert_all_through(res)


def test_opposing_straight_ambulances_go_together():
    """Compatible movements are not serialised."""
    res = scene("opposing_straight")
    assert_safe(res)
    assert_all_through(res)
    a, b = res["records"]
    assert abs(a["entered"] - b["entered"]) < 1.0


def test_opposing_left_turn_and_straight_never_share_the_box():
    """Before the fix both entered at 16.133 s, on crossing paths."""
    res = scene("opposing_left")
    assert_safe(res)
    assert_all_through(res)
    a, b = sorted(res["records"], key=lambda r: r["entered"])
    assert b["entered"] >= a["exited"] - 0.5


def test_two_ambulances_on_the_same_approach():
    res = scene("same_approach")
    assert_safe(res)
    assert_all_through(res)


def test_ambulances_on_every_approach_behind_queues_all_get_through():
    """The measured failure: 1/4 through, 165 s wait, before the fix."""
    res = scene("mixed_queues")
    assert_safe(res)
    assert_all_through(res)
    assert res["wait_max_s"] <= 30.0
    assert res["clear_s"] <= 90.0
    # Ordinary traffic gets the junction back afterwards.
    assert res["resume_s"] is not None
    assert res["normal_resume_s"] is not None


def test_ambulances_with_pedestrians_on_the_crossings():
    res = scene("pedestrians")
    assert_safe(res)
    assert_all_through(res)


def test_repeated_requests_do_not_oscillate():
    """Three perpendicular pairs: the served group changes only when the
    served vehicle has entered the box (or was passed over), never back and
    forth while it is on its way."""
    res = scene("waves")
    assert_safe(res)
    assert_all_through(res)
    # NS -> EW -> NS at most, plus one per EV that was passed over.
    assert res["group_flips"] <= 3


def test_ambulances_clearing_one_after_another():
    res = scene("sequential")
    assert_safe(res)
    assert_all_through(res)
    recs = sorted(res["records"], key=lambda r: r["entered"])
    for prev, nxt in zip(recs, recs[1:]):
        # The next one is not kept waiting long after the previous is out.
        assert nxt["entered"] - prev["exited"] <= 15.0


@pytest.mark.soak
@pytest.mark.parametrize("seed", [42, 7, 1234])
def test_four_dispatches_through_live_traffic(seed):
    res = scene("dispatch_traffic", seed)
    assert_safe(res)
    assert_all_through(res)


# ── the root causes, one at a time ──────────────────────────────────────

def _engine_with(placements):
    lab = census.Lab(42)
    for lane, want, dist, tag in placements:
        lab.ev(lane, want, dist, tag)
    return lab


def test_controller_request_does_not_depend_on_vehicle_order():
    """Last-writer-wins: before the fix, reversing engine.vehicles changed
    which group the junction was asked for."""
    groups = []
    for reverse in (False, True):
        lab = _engine_with([(census.EW1, "STRAIGHT", 100.0, "a"),
                            (census.NS1, "STRAIGHT", 100.0, "b")])
        if reverse:
            lab.e.vehicles.reverse()
        seen = []
        for _ in range(int(3.0 / DT)):
            with contextlib.redirect_stdout(io.StringIO()):
                lab.e.update(DT)
            seen.append(lab.e.intersection_manager.is_emergency_active(census.JUNCTION))
        assert len(set(seen)) == 1, seen      # stable while both approach
        groups.append(seen[-1])
    assert groups[0] == groups[1]


def test_ai_priority_request_cannot_override_the_arbiter():
    lab = _engine_with([(census.EW1, "STRAIGHT", 100.0, "a"),
                        (census.NS1, "STRAIGHT", 100.0, "b")])
    e = lab.e
    with contextlib.redirect_stdout(io.StringIO()):
        e.update(DT)
    served = e.ev_arbiter.requested_group(census.JUNCTION)
    other = "EW" if served == "NS" else "NS"
    ev_other = next(v for v in e.vehicles
                    if e.road_network.get_lane_group(v.lane_id, census.JUNCTION) == other)
    e.ai_priority_requests[ev_other.id] = {
        "intersection_id": census.JUNCTION, "group": other,
        "expires": e.time + 10.0, "key": "test"}
    with contextlib.redirect_stdout(io.StringIO()):
        e.update(DT)
    assert e.intersection_manager.is_emergency_active(census.JUNCTION) == served


def test_dispatches_never_spawn_on_top_of_each_other():
    """Before the fix the fourth of four dispatches to one junction was
    placed 0.05-0.27 m from the first (seeds 7, 1234, 2024)."""
    for seed in (7, 1234):
        random.seed(seed)
        lab = census.Lab(seed)
        e = lab.e
        with contextlib.redirect_stdout(io.StringIO()):
            e.spawn_agents({"vehicles": 40, "pedestrians": 0})
            for _ in range(5):
                e.spawn_emergency_response(census.JUNCTION)
        evs = [v for v in e.vehicles if v.type == "emergency"]
        assert len(evs) >= 4
        for i, a in enumerate(e.vehicles):
            pa, ha = e._resolve_vehicle_pose(a)
            la, wa = e._vehicle_dimensions(a)
            for b in e.vehicles[i + 1:]:
                if a.type != "emergency" and b.type != "emergency":
                    continue
                pb, hb = e._resolve_vehicle_pose(b)
                lb, wb = e._vehicle_dimensions(b)
                assert e._rect_rect_gap(pa, ha, la, wa, pb, hb, lb, wb) > 0.0, (a.id, b.id)


def test_conflict_geometry_matches_the_road():
    lab = census.Lab(42)
    e = lab.e
    ix = census.JUNCTION
    sel = lambda lane, want, tag: (lane, e._select_outgoing_lane(  # noqa: E731
        lab.ix, lane, lab.route_id(lane, want, tag)))
    ew_straight = sel(census.EW1, "STRAIGHT", "x")
    we_straight = sel(census.EW2, "STRAIGHT", "y")
    ns_straight = sel(census.NS1, "STRAIGHT", "z")
    ew_left = sel(census.EW1, "LEFT", "w")
    assert not e._ev_movements_conflict(ix, ew_straight, we_straight)   # opposing
    assert e._ev_movements_conflict(ix, ew_straight, ns_straight)       # crossing
    assert e._ev_movements_conflict(ix, ew_left, we_straight)           # left across
    assert not e._ev_movements_conflict(ix, ew_straight, ew_straight)   # follower


# ── the arbiter on its own ──────────────────────────────────────────────

CROSS = {("A", "B")}


def _conflicts(_jid, a, b):
    return (a[0], b[0]) in CROSS or (b[0], a[0]) in CROSS


def _ob(vid, lane, dist, group, green, inside=False, requesting=True, speed=10.0,
        can_enter=True, signal_wait=0.0):
    return {"vid": vid, "junction": "J", "inside": inside, "group": group,
            "movement": (lane, lane), "dist_m": 0.0 if inside else dist,
            "eta_s": dist / max(speed, 1.0), "requesting": requesting and not inside,
            "signal_green": green, "committed": False, "must_go": False,
            "grant_range_m": 30.0, "speed_mps": speed, "can_enter": can_enter,
            "signal_wait_s": signal_wait, "priority": 0}


def test_rank_is_frozen_once_enqueued():
    arb = EmergencyArbiter()
    arb.step(0.0, DT, [_ob("x", "A", 100, "EW", True), _ob("y", "B", 101, "NS", False,
                                                          signal_wait=13.5)], _conflicts)
    first = arb.summary()["junctions"]["J"]["order"]
    # y suddenly looks much closer, x stalls: the order does not change.
    for k in range(1, 200):
        arb.step(k * DT, DT, [_ob("x", "A", 90, "EW", True, speed=0.0),
                              _ob("y", "B", 20, "NS", False, signal_wait=10.0)], _conflicts)
        assert arb.summary()["junctions"]["J"]["order"] == first


def test_conflicting_vehicle_holds_until_the_reservation_clears():
    arb = EmergencyArbiter()
    arb.step(0.0, DT, [_ob("x", "A", 20, "EW", True), _ob("y", "B", 25, "NS", True)],
             _conflicts)
    assert arb.is_granted("x")
    assert arb.hold_for("y") is not None and arb.hold_for("y")["blocker"] == "x"
    # x enters the box: still reserved, y still held.
    arb.step(1.0, DT, [_ob("x", "A", 0, "EW", True, inside=True),
                       _ob("y", "B", 10, "NS", True)], _conflicts)
    assert arb.is_granted("x") and arb.hold_for("y") is not None
    # x has cleared (no longer observed at J): y is granted the same tick.
    arb.step(2.0, DT, [_ob("y", "B", 8, "NS", True)], _conflicts)
    assert arb.hold_for("y") is None and arb.is_granted("y")


def test_compatible_vehicles_are_granted_together():
    arb = EmergencyArbiter()
    arb.step(0.0, DT, [_ob("x", "A", 20, "EW", True), _ob("z", "C", 22, "EW", True)],
             _conflicts)
    assert arb.is_granted("x") and arb.is_granted("z")


def test_served_group_is_held_until_the_served_vehicle_is_in():
    arb = EmergencyArbiter()
    obs = lambda t: [_ob("x", "A", 100 - t, "EW", True),  # noqa: E731
                     _ob("y", "B", 60, "NS", False, signal_wait=13.5)]
    for k in range(300):
        arb.step(k * DT, DT, obs(k * DT), _conflicts)
        assert arb.requested_group("J") == "EW"


def test_a_stuck_served_vehicle_does_not_starve_the_junction():
    arb = EmergencyArbiter()
    t, groups = 0.0, []
    while t < EV_ARB_SERVE_MAX_GREEN_S + 2.0:
        arb.step(t, DT, [_ob("x", "A", 50, "EW", True, speed=0.0, can_enter=False),
                         _ob("y", "B", 50, "NS", False, speed=0.0)], _conflicts)
        groups.append(arb.requested_group("J"))
        t += DT
    assert groups[0] == "EW" and groups[-1] == "NS"
    assert arb.stats["service_rotations"] == 1


def test_higher_rank_hold_is_bounded():
    arb = EmergencyArbiter()
    t = 0.0
    held_until = None
    while t < EV_ARB_HOLD_MAX_S + 2.0:
        # x (higher rank, on its way in) keeps not reaching its grant range.
        arb.step(t, DT, [_ob("x", "A", 35, "EW", True), _ob("y", "B", 36, "EW", True)],
                 _conflicts)
        if arb.hold_for("y") is not None:
            held_until = t
        t += DT
    assert held_until is not None and held_until < EV_ARB_HOLD_MAX_S + DT
    assert arb.stats["hold_backstop_releases"] == 1


def test_single_emergency_vehicle_is_unaffected():
    """With one EV the arbiter serves it and never holds it."""
    arb = EmergencyArbiter()
    for k in range(200):
        arb.step(k * DT, DT, [_ob("x", "A", 100 - k * 0.2, "EW", k > 50)], _conflicts)
        assert arb.hold_for("x") is None
        assert arb.requested_group("J") == "EW"


def test_one_ambulance_scene_matches_single_ev_behaviour():
    """The waiting-its-turn corridor clamp is inert with one emergency
    vehicle on the map."""
    lab = _engine_with([(census.EW1, "STRAIGHT", 100.0, "a")])
    e = lab.e
    for _ in range(int(5.0 / DT)):
        with contextlib.redirect_stdout(io.StringIO()):
            e.update(DT)
        ev = e.vehicles[0]
        assert not e._ev_waiting_its_turn(ev)
        assert e.ev_arbiter.hold_for(ev.id) is None
    assert math.isclose(e.ev_arbiter.stats["holds"], 0)
