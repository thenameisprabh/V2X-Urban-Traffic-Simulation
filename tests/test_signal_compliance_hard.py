"""
Hard traffic-signal compliance: a normal vehicle cannot cross a red line.

These tests exist because the previous guarantee was conditional on the
tick rate and nobody had noticed. `_signal_speed_factor` ramps a vehicle to
a stop before a red line, but the ramp only engages inside the approach
distance -- so a vehicle that began a tick outside that distance travelled
the whole tick unbraked. At 60 Hz that is harmless. At a coarse tick it is
not, and it was measured crossing a red line 5.00 m past the stop line with
the independent detector recording a violation.

Two changes answer it, and both are asserted here:

  * the approach onset is now the larger of the fixed 30 m and the
    vehicle's own reaction + braking + margin distance, so braking begins
    early enough at any speed (see SIGNAL_REACTION_TIME_S);
  * `_enforce_signal_stop_line` rejects any movement whose SWEPT interval
    crosses a red stop line, whatever the vehicle's final position (see
    that method).

Every assertion below is on observed geometry -- where the vehicle actually
ended up relative to the line -- or on the independent detector's count.
Nothing here asks the control layer whether it thinks it complied.
"""

import contextlib
import io
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from src.road_network import RoadNetwork                            # noqa: E402
from src.simulation_engine import (SIGNAL_APPROACH_DISTANCE_M,      # noqa: E402
                                   SIGNAL_BRAKING_DECEL_MPS2,
                                   SIGNAL_REACTION_TIME_S,
                                   SIGNAL_STOPPING_MARGIN_M,
                                   SimulationEngine, Vehicle)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def make_engine():
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        return SimulationEngine(network)


def a_signalised_stop(network):
    """(lane_id, intersection_id, stop_t, group) for a mid-lane stop line."""
    for lane_id, stops in network.lane_stops.items():
        for intersection_id, stop_t in stops:
            if 0.20 < stop_t < 0.90:
                group = network.get_lane_group(lane_id, intersection_id)
                if group:
                    return lane_id, intersection_id, stop_t, group
    raise AssertionError("map has no usable signalised stop line")


def force_state(manager, network, intersection_id, group, state):
    """Drive the controller to a phase showing `state` to `group`."""
    intersection = network.get_intersection(intersection_id)
    for index in range(len(intersection.phases)):
        manager.current_phases[intersection_id] = index
        manager.phase_timers[intersection_id] = 0.0
        if manager.get_signal_state(intersection_id, group) == state:
            return index
    raise AssertionError(f"{intersection_id} never shows {state} to {group}")


class Approach:
    """
    One vehicle approaching one signalised stop line, with the metres-per-
    lane-fraction conversion done once so every assertion can be in metres.
    """

    def __init__(self, speed_mps=12.0, gap_m=40.0, vehicle_type="car",
                 vehicle_id="subject"):
        self.engine = make_engine()
        self.network = self.engine.road_network
        self.manager = self.engine.intersection_manager
        (self.lane_id, self.intersection_id,
         self.stop_t, self.group) = a_signalised_stop(self.network)
        lane = self.network.get_lane(self.lane_id)
        self.road_length = self.network.get_road_length(
            self.network.get_road(lane.road_id))
        self.vehicle = Vehicle(vehicle_id, self.lane_id,
                               position=self.stop_t - gap_m / self.road_length,
                               speed=speed_mps / self.road_length,
                               vehicle_type=vehicle_type)
        self.engine.vehicles = [self.vehicle]

    def add(self, vehicle_id, gap_m, speed_mps=12.0, vehicle_type="car"):
        follower = Vehicle(vehicle_id, self.lane_id,
                           position=self.stop_t - gap_m / self.road_length,
                           speed=speed_mps / self.road_length,
                           vehicle_type=vehicle_type)
        self.engine.vehicles.append(follower)
        return follower

    def hold(self, state):
        force_state(self.manager, self.network, self.intersection_id,
                    self.group, state)

    def run(self, ticks, dt=DT, state="RED"):
        """Advance, re-forcing `state` every tick so the phase cannot roll."""
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(ticks):
                if state is not None:
                    self.hold(state)
                self.engine.update(dt)

    def gap_m(self, vehicle=None):
        """Metres from the vehicle's centre BACK to the stop line."""
        vehicle = vehicle or self.vehicle
        if vehicle.lane_id != self.lane_id:
            return -999.0        # transitioned: it is past the line
        return (self.stop_t - vehicle.position) * self.road_length

    def crossed(self, vehicle=None):
        return self.gap_m(vehicle) <= 0.0

    @property
    def violations(self):
        return self.engine.signal_compliance.red_light_violations


# ── the core invariant ──────────────────────────────────────────────────

def test_a_normal_vehicle_cannot_cross_a_red_stop_line():
    approach = Approach(speed_mps=12.0, gap_m=40.0)
    approach.run(600)
    assert not approach.crossed()
    assert approach.gap_m() > 0.0
    assert approach.violations == 0


def test_a_low_speed_vehicle_cannot_creep_across_a_red_line():
    """
    The slow case is not automatically safe: the ramp scales speed by the
    remaining gap, so a crawling vehicle gets a small factor of a small
    speed and could in principle inch over the line across many ticks.
    Ten sim-seconds of crawling must not.
    """
    approach = Approach(speed_mps=1.0, gap_m=4.0)
    approach.run(600)
    assert not approach.crossed()
    assert approach.violations == 0


@pytest.mark.parametrize("speed_mps", [20.0, 33.0, 45.0, 60.0])
def test_a_high_speed_vehicle_cannot_cross_a_red_line(speed_mps):
    approach = Approach(speed_mps=speed_mps, gap_m=60.0)
    approach.run(900)
    assert not approach.crossed(), (
        f"{speed_mps} m/s crossed: gap {approach.gap_m():.2f} m")
    assert approach.violations == 0


@pytest.mark.parametrize("dt,speed_mps", [
    (0.25, 40.0),
    (0.5, 45.0),
    (1.0, 45.0),          # the exact case measured crossing before the fix
    (1.0, 90.0),
    (2.0, 120.0),
])
def test_a_vehicle_cannot_tunnel_across_a_red_line_at_a_coarse_tick(
        dt, speed_mps):
    """
    The regression proper. dt=1.0 / 45 m/s / 40 m out is the configuration
    that was measured landing 5.00 m PAST the stop line on its very first
    tick, unbraked, with the independent detector recording one red-light
    violation. The rest bracket it on either side.
    """
    approach = Approach(speed_mps=speed_mps, gap_m=40.0)
    approach.run(60, dt=dt)
    assert not approach.crossed(), (
        f"tunnelled at dt={dt}, {speed_mps} m/s: "
        f"gap {approach.gap_m():.2f} m")
    assert approach.violations == 0


def test_enforcement_does_not_depend_on_the_ramp_alone():
    """
    Proves the swept guard is load-bearing rather than decorative, by
    driving a speed so extreme the onset cannot save it: the guard must
    fire, and the vehicle must still be short of the line.

    If this ever starts passing with `holds == 0`, the guard has stopped
    being reachable and this test is no longer testing what it claims.

    2026-11-16: the speed model is taken out of the picture explicitly. The
    braking profile that replaced the proportional ramp brings even this
    vehicle (90 m/s, one-second ticks) to rest short of the line by itself,
    so "a speed so extreme the onset cannot save it" no longer exists and
    the guard was not reached (holds == 0 -- exactly the condition the
    paragraph above warns about). With the signal rule switched off the
    guard is the ONLY thing between the vehicle and the line, which is the
    claim this test makes.
    """
    approach = Approach(speed_mps=90.0, gap_m=60.0)
    approach.engine._signal_speed_factor = lambda vehicle: 1.0
    approach.run(30, dt=1.0)
    assert approach.engine.stop_line_guard_holds >= 1
    assert not approach.crossed()
    assert approach.violations == 0


def test_a_held_vehicle_is_never_moved_backwards():
    """
    The guard places a vehicle at its stop point, and a naive clamp would
    reverse a vehicle that had legitimately inched past that point. No tick
    may ever decrease a vehicle's position on the same lane.
    """
    approach = Approach(speed_mps=60.0, gap_m=45.0)
    positions = []
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(40):
            approach.hold("RED")
            before = (approach.vehicle.lane_id, approach.vehicle.position)
            approach.engine.update(0.5)
            after = (approach.vehicle.lane_id, approach.vehicle.position)
            if before[0] == after[0]:
                positions.append((before[1], after[1]))
    assert positions
    for before, after in positions:
        assert after >= before - 1e-12, "vehicle moved backwards"


# ── approaching, and the phases in between ──────────────────────────────

def test_a_vehicle_approaching_a_red_slows_before_it_arrives():
    """
    Compliance is a deceleration, not a wall at the line.

    The measured profile from 45 m at 12.0 m/s, holding RED:

        t =  1 s   12.0000 m/s   gap 33.000 m
        t =  2 s    8.0175 m/s   gap 22.990 m
        t =  5 s    2.1549 m/s   gap  9.652 m
        t = 10 s    0.2412 m/s   gap  5.299 m
        t = 20 s    0.0000 m/s   gap  4.777 m   (and unchanged thereafter)

    The ramp is proportional to the gap remaining, so it converges rather
    than braking at a constant rate -- which is why this asserts the
    settled state at 20 s and not an arbitrary earlier threshold. The
    resting gap of 4.777 m centre-to-line puts the front bumper 2.53 m
    short, which is SIGNAL_FRONT_BUMPER_GAP_M.
    """
    approach = Approach(speed_mps=12.0, gap_m=45.0)
    start = approach.engine._vehicle_speed_mps(approach.vehicle)
    speeds = []
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(1200):
            approach.hold("RED")
            approach.engine.update(DT)
            speeds.append(approach.engine._vehicle_speed_mps(approach.vehicle))

    assert speeds[-1] < start
    # Slowing began well before the line, not at it.
    assert speeds[120] < start
    # Speed decreases monotonically all the way down.
    assert all(later <= earlier + 1e-9
               for earlier, later in zip(speeds, speeds[1:]))
    # Fully stopped, short of the line.
    assert speeds[-1] == 0.0
    assert not approach.crossed()
    assert approach.gap_m() == pytest.approx(4.777, abs=0.05)


def test_a_vehicle_far_from_a_red_is_not_slowed_by_it():
    """
    The mirror of the test above: the rule must not simply stop everything
    that shares a road with a red light.
    """
    approach = Approach(speed_mps=12.0, gap_m=200.0)
    before = approach.engine._vehicle_speed_mps(approach.vehicle)
    approach.run(30)
    after = approach.engine._vehicle_speed_mps(approach.vehicle)
    assert after >= before * 0.99


def test_a_vehicle_proceeds_on_green():
    approach = Approach(speed_mps=12.0, gap_m=40.0)
    before = approach.vehicle.position
    approach.run(120, state="GREEN")
    assert approach.vehicle.position > before
    assert approach.violations == 0


def test_a_vehicle_stopped_at_red_moves_off_when_the_signal_turns_green():
    """The full red-then-green cycle: stop, hold, release."""
    approach = Approach(speed_mps=12.0, gap_m=35.0)
    approach.run(600)
    held_at = approach.vehicle.position
    assert not approach.crossed()
    assert approach.engine._vehicle_speed_mps(approach.vehicle) < 0.5

    approach.run(120, state="GREEN")
    assert approach.vehicle.position > held_at
    assert approach.engine._vehicle_speed_mps(approach.vehicle) > 1.0
    assert approach.violations == 0


def test_a_vehicle_far_out_on_yellow_stops_rather_than_racing_the_light():
    approach = Approach(speed_mps=12.0, gap_m=28.0)
    approach.run(400, state="YELLOW")
    assert not approach.crossed()


def test_a_vehicle_committed_on_yellow_continues_and_is_counted_as_such():
    """
    The documented exception, which the guard must not override: a vehicle
    too close to stop safely when the light turns yellow continues, and the
    independent detector records it as a committed-yellow crossing, never
    as a violation.
    """
    approach = Approach(speed_mps=12.0, gap_m=6.0)
    approach.run(5, state="YELLOW")
    assert approach.vehicle.committed_intersection_id == approach.intersection_id
    # Now the phase expires to RED while it is still short of the line --
    # the "yellow trap". It must still be allowed through.
    approach.run(120, state="RED")
    assert approach.crossed()
    assert approach.violations == 0
    summary = approach.engine.signal_compliance.summary()
    assert summary["committed_yellow_crossings"] >= 1


def test_green_to_yellow_at_distance_produces_a_stop_not_a_commitment():
    approach = Approach(speed_mps=12.0, gap_m=40.0)
    approach.run(30, state="GREEN")
    assert approach.vehicle.committed_intersection_id is None
    approach.run(500, state="YELLOW")
    assert not approach.crossed()


def test_a_vehicle_already_inside_the_intersection_is_not_frozen_in_the_box():
    """
    A vehicle that crossed the line on an earlier tick must keep going when
    the light turns red behind it. Stopping it would park it in the middle
    of the junction, which is worse than the crossing the guard prevents.
    """
    approach = Approach(speed_mps=12.0, gap_m=18.0)
    approach.run(240, state="GREEN")
    assert approach.crossed(), "setup: vehicle should be past the line"
    position_on_entry = (approach.vehicle.lane_id, approach.vehicle.position)

    approach.run(60, state="RED")
    moved = (approach.vehicle.lane_id != position_on_entry[0]
             or approach.vehicle.position > position_on_entry[1])
    assert moved, "a vehicle inside the junction was frozen there"


# ── queues and multiple vehicles ────────────────────────────────────────

def test_a_queue_forms_at_a_red_and_no_member_of_it_crosses():
    approach = Approach(speed_mps=12.0, gap_m=30.0, vehicle_id="lead")
    followers = [approach.add(f"follow_{i}", gap_m=30.0 + 12.0 * (i + 1))
                 for i in range(4)]
    approach.run(900)

    for vehicle in [approach.vehicle] + followers:
        assert not approach.crossed(vehicle), f"{vehicle.id} crossed"
    assert approach.violations == 0
    # A queue, not a heap: every vehicle still ordered behind the one ahead.
    positions = [v.position for v in [approach.vehicle] + followers]
    assert positions == sorted(positions, reverse=True)


def test_a_queue_releases_in_order_on_green():
    approach = Approach(speed_mps=12.0, gap_m=30.0, vehicle_id="lead")
    followers = [approach.add(f"follow_{i}", gap_m=30.0 + 12.0 * (i + 1))
                 for i in range(3)]
    approach.run(600)
    before = {v.id: v.position for v in approach.engine.vehicles}

    approach.run(300, state="GREEN")
    assert approach.vehicle.position > before["lead"] or \
        approach.vehicle.lane_id != approach.lane_id
    for follower in followers:
        assert follower.position >= before[follower.id]
    assert approach.violations == 0


def test_many_vehicles_at_a_red_produce_no_violations_and_no_overlap():
    approach = Approach(speed_mps=14.0, gap_m=25.0, vehicle_id="lead")
    for i in range(9):
        approach.add(f"follow_{i}", gap_m=25.0 + 10.0 * (i + 1), speed_mps=14.0)
    approach.run(900)

    for vehicle in approach.engine.vehicles:
        assert not approach.crossed(vehicle), f"{vehicle.id} crossed"
    assert approach.violations == 0
    assert approach.engine.collision_count_vehicle_vehicle == 0


# ── emergency vehicles ──────────────────────────────────────────────────

def test_an_emergency_vehicle_facing_a_genuine_red_is_held_like_anyone_else():
    """
    Emergency priority in this engine is signal PREEMPTION -- the light
    changes. It is never a licence to cross a red, and the guard grants no
    exemption. The independent detector's `emergency_exceptions` counter
    exists to make a regression here visible.
    """
    approach = Approach(speed_mps=16.0, gap_m=40.0, vehicle_type="emergency")
    approach.run(600)
    assert not approach.crossed()
    assert approach.violations == 0
    assert approach.engine.signal_compliance.emergency_exceptions == 0


def test_an_emergency_vehicle_proceeds_once_preemption_gives_it_green():
    """
    The other half: priority must actually deliver. Held at red, then
    released when its own group goes green.
    """
    approach = Approach(speed_mps=16.0, gap_m=40.0, vehicle_type="emergency")
    approach.run(300)
    held = approach.vehicle.position
    assert not approach.crossed()

    approach.run(240, state="GREEN")
    assert approach.vehicle.position > held or \
        approach.vehicle.lane_id != approach.lane_id
    assert approach.violations == 0


# ── the stopping-distance onset itself ──────────────────────────────────

def test_the_onset_never_shortens_the_fixed_approach_distance():
    engine = make_engine()
    lane_id, _iid, stop_t, _group = a_signalised_stop(engine.road_network)
    for speed_mps in (0.0, 1.0, 5.0, 12.0, 15.0, 25.0, 60.0):
        lane = engine.road_network.get_lane(lane_id)
        length = engine.road_network.get_road_length(
            engine.road_network.get_road(lane.road_id))
        vehicle = Vehicle("v", lane_id, position=stop_t - 0.1,
                          speed=speed_mps / length)
        assert (engine._wx_signal_approach_distance_m(vehicle)
                >= SIGNAL_APPROACH_DISTANCE_M)


def test_the_onset_matches_reaction_plus_braking_plus_margin_when_it_binds():
    engine = make_engine()
    lane_id, _iid, stop_t, _group = a_signalised_stop(engine.road_network)
    lane = engine.road_network.get_lane(lane_id)
    length = engine.road_network.get_road_length(
        engine.road_network.get_road(lane.road_id))
    speed_mps = 40.0
    vehicle = Vehicle("v", lane_id, position=stop_t - 0.1,
                      speed=speed_mps / length)

    expected = (speed_mps * SIGNAL_REACTION_TIME_S
                + speed_mps ** 2 / (2.0 * SIGNAL_BRAKING_DECEL_MPS2)
                + SIGNAL_STOPPING_MARGIN_M)
    assert expected > SIGNAL_APPROACH_DISTANCE_M      # it binds at 40 m/s
    assert engine._wx_signal_approach_distance_m(vehicle) == pytest.approx(
        expected, rel=1e-9)


def test_the_onset_is_the_identity_at_this_maps_measured_top_speed():
    """
    The claim that makes this change safe to add to a frozen model: at the
    fastest speed measured in live traffic on this map (13.67 m/s over 40
    vehicles / 60 s), the stopping-distance term does not bind and the
    onset is exactly the 30 m it has always been.
    """
    engine = make_engine()
    lane_id, _iid, stop_t, _group = a_signalised_stop(engine.road_network)
    lane = engine.road_network.get_lane(lane_id)
    length = engine.road_network.get_road_length(
        engine.road_network.get_road(lane.road_id))
    vehicle = Vehicle("v", lane_id, position=stop_t - 0.1,
                      speed=13.67 / length)
    assert engine._wx_signal_approach_distance_m(vehicle) == pytest.approx(
        SIGNAL_APPROACH_DISTANCE_M, rel=1e-9)


# ── live traffic ────────────────────────────────────────────────────────

@pytest.mark.parametrize("seed", [1234, 4242])
def test_live_traffic_produces_no_violations_and_never_needs_the_guard(seed):
    """
    The guard must remain unreachable in normal operation. If real traffic
    starts tripping it, the speed model has regressed -- which is exactly
    what the counter is for.
    """
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        engine = SimulationEngine(network)
        engine.spawn_agents({"vehicles": 30, "pedestrians": 15})
        for _ in range(60 * 60):
            engine.update(DT)

    assert engine.signal_compliance.red_light_violations == 0
    assert engine.stop_line_guard_holds == 0
    assert engine.signal_compliance.stop_line_crossings > 0
    assert engine.collision_count == 0
