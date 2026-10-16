"""
A turn is not committed across the remaining path of a vehicle already
turning through the same junction.

Traced on seed 1234, 70 v / 40 p (tests/test_stress_invariants.py):
vehicle_0013 (satama_2 -> aleks_1, a left turn) and vehicle_0041
(puisto_2 -> satama_1, the opposing movement) were released by the same
green at intersection_mid_n and committed their arcs on the same tick. Each
arc was clear of where the other vehicle stood, and each crossed the other's
path. They met mid-junction, no forward creep was safe for either, the arc
release was refused because each landing held the other, and both -- with
seven vehicles queued behind -- were still there at 180 s.

These tests rebuild that pair on the real map, committing A first, and check
that B's commit is refused while A's arc still crosses B's path, and that
the same two paths committed in isolation are each still allowed (the check
must not simply block turns).
"""

import contextlib
import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork                  # noqa: E402
from src.simulation_engine import SimulationEngine, Vehicle  # noqa: E402

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
JUNCTION = "intersection_mid_n"
ROUTES = {"A": ("lane_puisto_2", "lane_satama_1"),
          "B": ("lane_satama_2", "lane_aleks_1")}


def make_engine():
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json(str(MAP_PATH))
        e = SimulationEngine(rn)
    e.vehicles, e.pedestrians = [], []
    routes = {"veh_" + k: v for k, v in ROUTES.items()}
    # Route choice is not what is under test: pin it.
    e._select_outgoing_lane = lambda ix, incoming, vid: routes[vid][1]
    return e


def at_stop_line(e, key):
    incoming, _out = ROUTES[key]
    stop_t = next(t for i, t in e.road_network.lane_stops[incoming] if i == JUNCTION)
    rn = e.road_network
    length = rn.get_road_length(rn.get_road(rn.get_lane(incoming).road_id))
    v = Vehicle("veh_" + key, incoming, position=stop_t - 0.2 / length,
                speed=5.0 / length)
    e.vehicles.append(v)
    return v, stop_t, length


def commit(e, v, stop_t, length):
    """Step `v` just over its stop line and try the transition."""
    old = v.position
    v.position = stop_t + 0.3 / length
    return e._try_intersection_transition(v, old)


def test_each_turn_commits_on_its_own():
    for key in ("A", "B"):
        e = make_engine()
        v, stop_t, length = at_stop_line(e, key)
        assert commit(e, v, stop_t, length), f"{key} alone was refused"
        assert v.turn_arc is not None and v.turn_arc["intersection_id"] == JUNCTION


def test_a_crossing_turn_waits_for_the_one_already_in_the_junction():
    e = make_engine()
    a, a_stop, a_len = at_stop_line(e, "A")
    b, b_stop, b_len = at_stop_line(e, "B")

    assert commit(e, a, a_stop, a_len)
    assert a.turn_arc is not None

    # B's arc crosses A's remaining arc: refused, held at its stop line.
    b_before_lane = b.lane_id
    assert not commit(e, b, b_stop, b_len)
    assert b.lane_id == b_before_lane and b.turn_arc is None
    assert b.position <= b_stop + 1e-12

    # A is unaffected: still on its arc through the junction.
    assert a.turn_arc is not None and a.turn_arc["intersection_id"] == JUNCTION
    # What B does next is the engine's existing fallback for every refused
    # turn (landing occupied, arc not clear): it is clamped to its stop line
    # on its own lane, which get_upcoming_stop then treats as passed, so it
    # carries on along that lane instead of turning. The live outcome -- no
    # interlock, no stall, no collision -- is what
    # tests/test_stress_invariants.py measures on the traced seed.


# ── turn across straight-through traffic (2026-09-26) ──────────────────

def _left_turn_scene(with_opposing):
    import contextlib as _cl
    import io as _io
    from src.road_network import RoadNetwork as _RN
    from src.simulation_engine import SimulationEngine as _SE, Vehicle as _V
    with _cl.redirect_stdout(_io.StringIO()):
        rn = _RN()
        rn.load_from_json(str(Path(__file__).resolve().parents[1] / "data" / "maps" / "keskustori.json"))
        e = _SE(rn)
    e.vehicles, e.pedestrians = [], []
    ix = rn.get_intersection("intersection_north")

    def lane_len(lid):
        return rn.get_road_length(rn.get_road(rn.get_lane(lid).road_id))

    def vid_for(lane, target):
        return next(f"vehicle_{k:04d}" for k in range(9000, 9400)
                    if e._select_outgoing_lane(ix, lane, f"vehicle_{k:04d}") == target)
    turn_lane, opp_lane = "lane_aleks_2", "lane_aleks_1"
    stop_t = next(t for i, t in rn.lane_stops[turn_lane] if i == ix.id)
    Lt = lane_len(turn_lane)
    turner = _V(vid_for(turn_lane, "lane_main_ns_1"), turn_lane,
                position=stop_t + 0.05 / Lt, speed=6.55 / Lt)
    turner.base_speed = turner.speed
    turner.smoothed_speed_mps = 6.55
    e.vehicles.append(turner)
    if with_opposing:
        Lo = lane_len(opp_lane)
        lane = rn.get_lane(opp_lane)
        base = rn.lane_frame_t(lane, rn.get_road(lane.road_id), ix.position)
        opp = _V(vid_for(opp_lane, opp_lane), opp_lane, position=base - 13.0 / Lo,
                 speed=6.6 / Lo)
        opp.base_speed = opp.speed
        opp.smoothed_speed_mps = 6.6
        e.vehicles.append(opp)
    return e, turner, stop_t, Lt


def test_left_turn_waits_for_opposing_through_traffic():
    """Measured seed 7 (70 v / 40 p): vehicle_0061 turned left across
    vehicle_0054 driving straight through on the same green; they met
    mid-junction and stayed interlocked 424 s. The commit is now refused."""
    e, turner, stop_t, Lt = _left_turn_scene(with_opposing=True)
    assert e._try_intersection_transition(turner, stop_t - 0.05 / Lt) is False
    assert turner.lane_id == "lane_aleks_2"


def test_left_turn_commits_when_no_through_traffic():
    e, turner, stop_t, Lt = _left_turn_scene(with_opposing=False)
    assert e._try_intersection_transition(turner, stop_t - 0.05 / Lt) is True
    assert turner.lane_id == "lane_main_ns_1"
