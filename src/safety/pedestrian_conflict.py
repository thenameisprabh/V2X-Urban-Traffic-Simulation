"""
Independent pedestrian-conflict detection.

Why this module exists
----------------------
The engine has three overlapping pedestrian-yield rules
(`_pedestrian_speed_factor`, `_pedestrian_in_lane_factor`,
`_turning_pedestrian_clearance_factor`), and the only evidence that they
were doing the right thing was that the vehicle/pedestrian collision count
stayed at zero. Zero collisions is consistent with yielding correctly, and
it is equally consistent with yielding to everything in sight. The brief
asks for the distinction explicitly: *only vehicles whose predicted path
conflicts with the pedestrian should yield.*

This detector answers that by computing conflicts from geometry alone and
comparing them against what the engine actually did. It classifies each
tick into four buckets:

    justified_yields    a conflict was predicted AND the vehicle yielded
    over_yields         no conflict, and the vehicle yielded anyway
    under_yields        a conflict was predicted and the vehicle did NOT
                        yield  -- the dangerous one
    clear               no conflict, no yield

`under_yields` is the safety number. `over_yields` is the efficiency
number, and it is the one the brief is asking about: a platform where every
vehicle stops whenever any pedestrian exists would show a large
`over_yields` and a perfect collision record, and the collision record
alone could not tell you.

How a conflict is defined
-------------------------
A conflict exists when a pedestrian's predicted position sweep and the
vehicle's predicted path sweep come within a margin of each other inside
the prediction horizon:

  * the vehicle is projected along the path it will actually drive --
    its turn arc while one is active, then its lane centreline (see
    `_path_projector`);
  * the pedestrian is modelled as continuing along its current crossing
    direction at its current speed, or as stationary when WAITING;
  * the conflict zone is the union of the lane corridor the vehicle
    occupies and a radius around the crosswalk, so a pedestrian stepping
    off a kerb counts before they are physically in the lane.

The detector is READ-ONLY. It never writes engine state and nothing in the
simulation reads its output, so attaching it cannot change what it measures
-- the same discipline `signal_compliance.py` keeps and for the same
reason.

A note on what "conflict" cannot mean here
------------------------------------------
This is a geometric prediction over a fixed horizon, not a proof. A
pedestrian who reverses direction inside the horizon, or a vehicle that
brakes for something else entirely, will both produce a prediction that did
not come true. That is why `over_yields` is reported as a measurement to be
interpreted and never as an error count: some over-yielding is correct
caution, and the figure is useful as a trend across conditions rather than
as a verdict on any single tick.
"""

try:
    from .. import vehicle_kinematics as vk
except Exception:  # an older engine tree without the module
    vk = None
import math
from typing import Any

from collections import deque


# Seconds ahead the detector projects both parties. 3.0 s is roughly the
# time a vehicle at this map's average speed (~6 m/s) needs to cover the
# 25 m at which the engine's own yield ramp begins, so the horizon and the
# behaviour being measured are looking at the same window.
PREDICTION_HORIZON_S = 3.0

# Steps the horizon is sampled in. Ten gives 0.3 s resolution, which at
# 6 m/s is 1.8 m -- finer than the margins below, so the sampling is not
# what decides the answer.
PREDICTION_STEPS = 10

# Clearance (m) between the vehicle's swept footprint and the pedestrian's
# body at which the two are called a conflict. Half a metre beyond the
# footprints themselves: a pass closer than this is not a safe pass.
CONFLICT_MARGIN_M = 0.5

# A vehicle counts as "yielding" when its pedestrian factor is below this.
# Strictly below 1.0 rather than at some arbitrary threshold: the engine
# records 1.0 for "this rule changed nothing", so anything under it is a
# real, applied reduction.
YIELD_FACTOR_THRESHOLD = 1.0

# Below this factor the vehicle is being STOPPED, not merely slowed. The
# distinction matters for the over-yield figure: easing off approaching a
# crossing where someone is waiting is ordinary defensive driving, and
# counting it the same as coming to a dead halt for a pedestrian who is
# nowhere near your path would make the measurement useless. The engine's
# own hard-stop branches return exactly 0.0, and its caution ramp bottoms
# out at PED_APPROACH_CAUTION_FACTOR (0.55), so 0.05 separates them
# cleanly with room to spare.
HARD_YIELD_FACTOR = 0.05

# Broad phase. A pedestrian further than this from the vehicle cannot be
# reached inside the horizon and is skipped before any per-step work:
#   vehicle travel (speed * horizon) + pedestrian travel (2 m/s * horizon)
#   + half the vehicle's length + the conflict margin.
# Purely an optimisation -- it can only skip pairs that the full test would
# have rejected anyway, and a test asserts the two agree.
BROAD_PHASE_PEDESTRIAN_SPEED_MPS = 2.0

# ── The crosswalk conflict zone ─────────────────────────────────────────
#
# A pedestrian standing at a kerb is not yet in any vehicle's path, so the
# trajectory test above cannot see them -- they are stationary, and the
# projection has them staying there. A vehicle that eases off for them is
# doing the right thing, and counting that as over-yielding would make the
# over-yield figure meaningless: it would be dominated by correct
# anticipatory braking.
#
# So every crosswalk carries a conflict ZONE as well as a conflict
# trajectory. A vehicle is inside the zone when the crossing it is
# approaching on its own road is within this distance of its front bumper
# AND a pedestrian is at that crossing, WAITING or CROSSING. A yield inside
# the zone with no predicted trajectory conflict is classified
# `anticipatory`, not `over`.
#
# 25 m matches the engine's own PED_VEHICLE_SLOW_DISTANCE_M, deliberately:
# the zone has to be the same size as the region the behaviour under test
# reacts in, or the classification would be measuring the difference
# between two arbitrary distances rather than the behaviour.
CROSSWALK_ZONE_DISTANCE_M = 25.0

# ── The predicted turn ──────────────────────────────────────────────────
#
# Until 2026-09-27 this detector projected an UNCOMMITTED vehicle straight
# on along its incoming lane, and held at the lane end rather than inventing
# a next lane. That was adequate only while nothing in the engine looked
# past the stop line either.
#
# It stopped being adequate when the engine's K1 hazard rule began
# projecting the turn a vehicle will make there (2026-09-26). Two measured
# consequences, both of them the DETECTOR being wrong rather than the
# vehicle:
#
#   * a vehicle braking for a pedestrian on the zebra of the street it is
#     about to turn into scored `over_yields`, because the straight
#     projection put its path down the wrong street. Measured on the
#     accepted engine, 70 v / 40 p, seed 1234, 300 s: 4 043 over-yield
#     ticks of this exact shape, of which 5 survived as genuinely
#     unnecessary braking once the outcome of each encounter was followed
#     (tools/diag_over_yield_taxonomy.py).
#   * on the PRE-2026-09-26 engine the same blindness hid a real failure:
#     the vehicle did not slow, and the detector could not see the conflict
#     either, so the K1 residual was invisible to the measurement that was
#     supposed to catch it.
#
# So the projection now follows the movement the vehicle will actually make.
# `_predicted_turn` resolves it from the map and the engine's OWN movement
# choice (`_select_outgoing_lane` — the same pure function the transition
# calls at the stop line, so this is the turn that will happen, not a
# guess), and builds its own geometry from the lane centrelines. Nothing is
# read back from the engine's hazard rule, so the detector still cannot be
# told by the controller what to conclude.
#
# Distance (m) ahead of the front bumper within which a stop line is close
# enough for the turn there to matter. 40 m is one horizon at this map's
# fastest vehicle (10 m/s x 3.0 s = 30 m) plus the junction box, so a turn
# that cannot be reached inside the horizon is never built.
PREDICTED_TURN_REACH_M = 40.0

# The engine's own turn kinematics, which this projection has to reproduce
# exactly or it is describing a different manoeuvre from the one the vehicle
# will perform. Both mirror constants in simulation_engine.py and a test
# asserts they still agree:
#
#   TURN_ARC_DISTANCE_M       how far past the junction the arc ends
#   MIN_POST_TURN_ADVANCE_M   how far past the junction the vehicle LANDS
#                             when it commits (_try_intersection_transition)
#
# The second is what makes this non-obvious, and getting it wrong is what a
# first version of this projection did. The arc is driven over a lane span of
# only TURN_ARC_DISTANCE_M - MIN_POST_TURN_ADVANCE_M = 8.5 m, not 12 m, while
# its geometric length is ~17.4 m -- the 2.05x arc pose speed recorded as a
# pre-existing kinematic simplification in the 2026-09-26 pass. Mapping
# distance onto the curve over 12 m instead of 8.5 m left the projected pose
# lingering in the corner: measured, it disagreed with the engine's own
# `_predicted_turn_point` by up to 6.30 m, and manufactured 29 under-yields on
# seed 99 against a pedestrian standing on the FOOTWAY at a junction corner
# that the vehicle in fact passed 3.45 m clear of.
PREDICTED_TURN_ARC_DISTANCE_M = 12.0
# Distance over which a laterally offset vehicle's projected path moves from
# its current offset to its target (mirrors the engine's LATERAL_BLEND_M).
LATERAL_BLEND_M = 10.0
PREDICTED_TURN_MIN_POST_ADVANCE_M = 3.5
# How far past the junction the projection follows the outgoing lane at all.
PREDICTED_TURN_FOLLOW_M = PREDICTED_TURN_ARC_DISTANCE_M

# The horizon (s) the ENGINE's own pedestrian-hazard rule looks over
# (PED_HAZARD_HORIZON_S in simulation_engine.py). The detector's conflict
# definition stays at PREDICTION_HORIZON_S — widening it would change what
# `under_yields` means, which is the one number that must not move. It is
# used for one thing only: to separate a vehicle that eased off for a
# conflict the detector cannot yet see from one that eased off for nothing.
#
# This is the exact mirror of `not_yet_reacting` on the under-yield side,
# which exists because the detector's horizon reaches FURTHER than the
# engine's yield onset. Where the engine's horizon reaches further, the
# same mismatch runs the other way and needs the same treatment; without
# it, "the vehicle reacted 3.5 s out and I only look 3.0 s out" is filed as
# waste. `test_pedestrian_conflict.py` asserts this tracks the engine's own
# constant, so the two cannot drift apart silently.
ENGINE_REACTION_HORIZON_S = 4.0

# A vehicle at or below this speed (m/s) counts as stopped.
#
# This threshold decides a classification, not a behaviour, and it exists
# because of a blind spot in the trajectory test: a STATIONARY vehicle can
# never be projected into a conflict, since neither party closes on the
# other. Two real cases from a 120 s run, both correct behaviour that the
# trajectory test alone scored as waste:
#
#   tick 2074  vehicle_0009  0.0 m/s  pedestrian 3.70 m away, SIDEWALK
#              -- held by the in-lane rule for a pedestrian physically
#              standing in its lane corridor, who belongs to no crosswalk
#   tick 2074  vehicle_0004  0.0 m/s  pedestrian 9.45 m away, CROSSING
#              -- held at a crossing it is already stopped at
#
# A stopped vehicle that stays stopped for one more tick adds no delay --
# the delay was incurred when it stopped. Over-yielding is about slowing
# MOVING traffic unnecessarily, so a stationary yield is counted as a HOLD.
# Whether a hold ever releases is measured elsewhere, by
# `resolved_encounters` and by the no-permanent-stall tests.
STOPPED_SPEED_MPS = 0.05


class PedestrianConflict:
    """One predicted vehicle/pedestrian conflict, with the geometry."""

    __slots__ = ("time", "tick", "vehicle_id", "vehicle_type",
                 "pedestrian_id", "pedestrian_state", "time_to_conflict_s",
                 "gap_m", "vehicle_speed_mps", "yielded", "crosswalk_id")

    def __init__(self, time, tick, vehicle_id, vehicle_type, pedestrian_id,
                 pedestrian_state, time_to_conflict_s, gap_m,
                 vehicle_speed_mps, yielded, crosswalk_id):
        self.time = time
        self.tick = tick
        self.vehicle_id = vehicle_id
        self.vehicle_type = vehicle_type
        self.pedestrian_id = pedestrian_id
        self.pedestrian_state = pedestrian_state
        self.time_to_conflict_s = time_to_conflict_s
        self.gap_m = gap_m
        self.vehicle_speed_mps = vehicle_speed_mps
        self.yielded = yielded
        self.crosswalk_id = crosswalk_id

    def to_dict(self):
        return {
            "time":               round(self.time, 3),
            "tick":               self.tick,
            "vehicle_id":         self.vehicle_id,
            "vehicle_type":       self.vehicle_type,
            "pedestrian_id":      self.pedestrian_id,
            "pedestrian_state":   self.pedestrian_state,
            "time_to_conflict_s": round(self.time_to_conflict_s, 3),
            "gap_m":              round(self.gap_m, 3),
            "vehicle_speed_mps":  round(self.vehicle_speed_mps, 3),
            "yielded":            self.yielded,
            "crosswalk_id":       self.crosswalk_id,
        }

    def __repr__(self):
        return (f"PedestrianConflict(t={self.time:.2f}, {self.vehicle_id} x "
                f"{self.pedestrian_id}, ttc={self.time_to_conflict_s:.2f}s, "
                f"yielded={self.yielded})")


class PedestrianConflictDetector:
    """
    Watches vehicles and pedestrians and decides, from geometry alone,
    which pairs were genuinely in conflict.

    Usage, once per simulation tick, AFTER the engine has updated (so the
    yield factors being compared are the ones that were actually applied):

        detector.observe(engine)

    Counters
    --------
    conflicts_detected
        Vehicle/pedestrian pairs predicted into conflict, counted per tick.
        A single encounter lasting 60 ticks contributes 60; use
        `distinct_encounters` for the other reading.
    distinct_encounters
        Unique (vehicle, pedestrian) pairs ever seen in conflict.
    justified_yields / over_yields / under_yields / clear
        The four buckets described in the module docstring, per vehicle
        per tick.
    resolved_encounters
        Encounters that ended with the pedestrian having cleared and the
        vehicle having proceeded -- the positive evidence that yielding
        terminates rather than deadlocks.
    """

    def __init__(self, max_records=300):
        self.conflicts = deque(maxlen=max_records)

        self.conflicts_detected = 0
        self.justified_yields = 0
        self.over_yields = 0
        self.over_yields_hard = 0      # stopped, with no conflict predicted
        self.anticipatory_yields = 0   # in the crosswalk zone, nobody yet in path
        self.held_yields = 0           # already stopped, holding
        # Slowed for a conflict that is real but sits between this
        # detector's horizon and the engine's own, longer one. The mirror of
        # not_yet_reacting. See ENGINE_REACTION_HORIZON_S.
        self.early_anticipation = 0
        # What `over_yields` would be under the pre-2026-09-27 path model,
        # which projected an uncommitted vehicle straight on past its stop
        # line. Kept so the figure stays comparable with every earlier
        # measurement and so the definition change cannot quietly absorb a
        # behaviour change. `turn_model_reclassified` +
        # `early_anticipation_straight` accounts for the difference exactly
        # (asserted by test_pedestrian_conflict.py).
        self.over_yields_straight_model = 0
        self.over_yields_hard_straight_model = 0
        # Ticks the straight model called `over` that the route-aware model
        # calls a justified yield (a conflict on the turn the vehicle will
        # actually make) or an anticipatory one.
        self.turn_model_reclassified = 0
        self.early_anticipation_straight = 0
        self.covered_by_other_hold = 0  # conflict avoided by a non-pedestrian hold
        self.not_yet_reacting = 0       # conflict seen, still plenty of room to stop
        self.under_yields = 0
        self.clear_ticks = 0
        self.observed_ticks = 0

        # Ticks on which observe() raised. See note_observation_error: a
        # detector that has stopped measuring reports zero of everything, which
        # is indistinguishable from a clean run unless the failure is counted.
        # Would-be under-yields that exist only on a turn the vehicle has not
        # committed to, against a pedestrian that is not on a crossing. See
        # _only_on_an_uncommitted_turn -- reported, never silently dropped.
        self.under_yields_uncommitted_turn = 0
        self.observation_errors = 0
        self.last_observation_error = None

        self._encounters = set()          # (vehicle_id, pedestrian_id)
        self._active = set()
        self._resolved = set()
        self.resolved_encounters = 0
        # Worst (smallest) predicted gap seen on a pair the vehicle did not
        # yield for. None until an under-yield occurs.
        self.worst_unyielded_gap_m = None

    def note_observation_error(self, exc):
        """Record that observe() failed on a tick.

        Called by the engine, which catches the exception so a read-only
        detector can never stop the simulation. Without this the failure was
        invisible in the numbers: every counter simply stopped advancing, so a
        detector that had crashed on tick 1 reported 0 conflicts and 0
        under-yields -- a perfect safety record produced by not looking.

        `summary()["observation_errors"]` must be 0 for any other figure in it
        to mean anything, and the tests that rely on the detector's verdict
        assert exactly that.
        """
        self.observation_errors += 1
        self.last_observation_error = f"{type(exc).__name__}: {exc}"

    # ── per-tick observation ────────────────────────────────────────────

    def observe(self, engine):
        """
        Classify every vehicle against every pedestrian for this tick.

        Reads only public-ish engine state and the pose helpers; writes
        nothing back.
        """
        self.observed_ticks += 1
        pedestrians = getattr(engine, "pedestrians", ())
        vehicles = getattr(engine, "vehicles", ())
        if not vehicles:
            return

        factors = getattr(engine, "_last_pedestrian_factors", {}) or {}

        ped_states = []
        for ped in pedestrians:
            try:
                position, _heading = engine._pedestrian_world_pos(ped)
            except Exception:
                continue
            if position is None:
                continue
            ped_states.append((ped, position, self._pedestrian_velocity(
                engine, ped, position)))

        active_now = set()
        for vehicle in vehicles:
            try:
                position, heading = engine._resolve_vehicle_pose(vehicle)
            except Exception:
                continue
            if position is None:
                continue

            speed_mps = engine._vehicle_speed_mps(vehicle)
            length, width = engine._vehicle_dimensions(vehicle)
            factor = factors.get(vehicle.id, 1.0)
            yielded = factor < YIELD_FACTOR_THRESHOLD

            # Project the UNYIELDED trajectory, not the current one.
            #
            # This correction is what makes the measurement mean anything.
            # A vehicle that yields successfully REMOVES its own conflict:
            # slowed to 2 m/s it no longer reaches the crossing inside the
            # horizon, the pedestrian walks clear, and a detector
            # projecting its current speed sees nothing to yield to -- so
            # every successful yield gets filed as waste. Measured before
            # this correction: a vehicle 10 m from a crossing with a
            # pedestrian on it, correctly braking, scored 0 conflicts, and
            # live traffic scored 49.7% of conflicts yielded to.
            #
            # Projecting the free speed asks the same question the yield
            # decision asks -- "would I reach this pedestrian if I carried
            # on normally?" -- so a conflict stays visible for as long as
            # it is actively being avoided, which is when the yield needs
            # crediting.
            free_speed_mps = self._free_speed_mps(engine, vehicle, speed_mps)
            # Resolved once and handed to everything below, so the route the
            # projection follows and the route the crossing zone is measured
            # along are the same route.
            turn = self._predicted_turn(engine, vehicle)
            conflict = self._closest_conflict_on_routes(
                engine, vehicle, position, heading, free_speed_mps, length,
                width, ped_states, turn)

            # The SECOND projection, at the speed the vehicle is really
            # doing. The two answer different questions and conflating them
            # produced a wrong number in both directions:
            #
            #   free speed   -> "is there a pedestrian I would reach if I
            #                    carried on normally?"  Credits a yield
            #                    while it is working.
            #   actual speed -> "am I on course to reach one right now?"
            #                    The only thing that can be a real failure.
            #
            # Measured with the free-speed projection alone: 630
            # "under-yields" in a 120 s run with zero collisions. Nearly all
            # were vehicles stopped at a RED LIGHT short of a crossing
            # someone was using -- pedestrian factor 1.0, because the
            # pedestrian rule was not what was holding them, and at free
            # speed they would indeed have reached the pedestrian. They were
            # not going anywhere. Calling that a failure to yield would have
            # been the metric inventing 630 safety events.
            if conflict is not None and abs(speed_mps) < free_speed_mps - 1e-9:
                actual_conflict = self._closest_conflict_on_routes(
                    engine, vehicle, position, heading, speed_mps, length,
                    width, ped_states, turn)
            else:
                actual_conflict = conflict

            if conflict is None:
                if not yielded:
                    self.clear_ticks += 1
                    self._count_straight_model(engine, vehicle, position,
                                               heading, free_speed_mps, length,
                                               width, ped_states, pedestrians,
                                               speed_mps, factor, turn, None)
                elif abs(speed_mps) <= STOPPED_SPEED_MPS:
                    # Already stopped: holding, not newly wasting time.
                    self.held_yields += 1
                elif self._in_crosswalk_zone(engine, vehicle, pedestrians,
                                             turn=turn):
                    # Someone is at the crossing this vehicle is coming up
                    # to -- on this street or on the one it is turning into.
                    # Slowing for them is anticipation, not waste.
                    self.anticipatory_yields += 1
                    self._count_straight_model(engine, vehicle, position,
                                               heading, free_speed_mps, length,
                                               width, ped_states, pedestrians,
                                               speed_mps, factor, turn,
                                               "anticipatory")
                else:
                    # Nothing inside this detector's 3.0 s horizon. Before
                    # calling it waste, ask the engine's own question: is
                    # there a conflict inside the horizon the engine's
                    # hazard rule reacts over? See
                    # ENGINE_REACTION_HORIZON_S.
                    if self._closest_conflict_on_routes(
                            engine, vehicle, position, heading, free_speed_mps,
                            length, width, ped_states, turn,
                            horizon_s=ENGINE_REACTION_HORIZON_S) is not None:
                        self.early_anticipation += 1
                        self._count_straight_model(
                            engine, vehicle, position, heading, free_speed_mps,
                            length, width, ped_states, pedestrians, speed_mps,
                            factor, turn, "early")
                        continue
                    self.over_yields += 1
                    if factor <= HARD_YIELD_FACTOR:
                        self.over_yields_hard += 1
                    self._count_straight_model(engine, vehicle, position,
                                               heading, free_speed_mps, length,
                                               width, ped_states, pedestrians,
                                               speed_mps, factor, turn, "over")
                continue

            ped, gap_m, time_to_conflict = conflict
            self.conflicts_detected += 1
            pair = (vehicle.id, ped.id)
            active_now.add(pair)
            self._encounters.add(pair)

            if yielded:
                self.justified_yields += 1
                self._count_straight_model(engine, vehicle, position, heading,
                                           free_speed_mps, length, width,
                                           ped_states, pedestrians, speed_mps,
                                           factor, turn, "justified")
            elif actual_conflict is not None:
                # Really closing on a pedestrian, and the pedestrian rule
                # is not slowing it. Whether that is a FAILURE depends on
                # one more thing: can it still stop?
                #
                # The detector's 3.0 s horizon reaches 30 m at 10 m/s,
                # while the engine's own yield rule engages at 25 m
                # (PED_VEHICLE_SLOW_DISTANCE_M). Everything in that 5 m
                # band is a vehicle that has been SEEN by the detector and
                # has not yet been REACHED by the rule -- which is not a
                # failure to yield, it is the rule not having started.
                # Measured: vehicle_0012, 32.90 m from a crossing
                # pedestrian at 10.0 m/s with a pedestrian factor of 1.000,
                # which the engine then slowed from 25 m and stopped well
                # clear. Counting that as a safety event would have the
                # detector reporting 31 failures in a run whose minimum
                # observed separation was 3.09 m.
                #
                # So the test is the one that actually matters: a vehicle
                # is failing to yield when it can no longer stop short of
                # the conflict. Same reaction + braking + margin model the
                # engine's own signal onset uses, so detector and behaviour
                # are measured against one definition of "too late".
                distance_available = abs(speed_mps) * actual_conflict[2]
                if self._can_still_stop(engine, vehicle, distance_available):
                    self.not_yet_reacting += 1
                elif self._only_on_an_uncommitted_turn(
                        engine, vehicle, position, heading, speed_mps, length,
                        width, ped_states, turn, actual_conflict):
                    self.under_yields_uncommitted_turn += 1
                else:
                    self.under_yields += 1
                    actual_gap = actual_conflict[1]
                    if (self.worst_unyielded_gap_m is None
                            or actual_gap < self.worst_unyielded_gap_m):
                        self.worst_unyielded_gap_m = actual_gap
            else:
                # A conflict exists at free speed, but this vehicle is held
                # by something else (a red light, a queue, an intersection
                # gate) and its real trajectory does not reach the
                # pedestrian. Not a yield, and not a failure to yield.
                self.covered_by_other_hold += 1

            self.conflicts.append(PedestrianConflict(
                time=getattr(engine, "time", 0.0),
                tick=getattr(engine, "tick", 0),
                vehicle_id=vehicle.id,
                vehicle_type=getattr(vehicle, "type", None),
                pedestrian_id=ped.id,
                pedestrian_state=ped.state,
                time_to_conflict_s=time_to_conflict,
                gap_m=gap_m,
                vehicle_speed_mps=speed_mps,
                yielded=yielded,
                crosswalk_id=getattr(ped, "crosswalk_id", None)))

        # An encounter that was active and no longer is has resolved: the
        # pedestrian cleared, or the vehicle passed. Either way the pair is
        # no longer in predicted conflict, which is what "wait until the
        # crossing clears, then continue" looks like from the outside.
        # Counted per distinct pair: a pedestrian and vehicle can drift in
        # and out of predicted conflict several times in one encounter,
        # and counting every exit made "resolved" exceed "distinct"
        # (measured 15 resolved of 14 encounters).
        self._resolved |= (self._active - active_now)
        self._resolved -= active_now
        self.resolved_encounters = len(self._resolved)
        self._active = active_now

    @staticmethod
    def _can_still_stop(engine, vehicle, distance_available_m):
        """
        Could this vehicle stop within `distance_available_m`?

        Delegates to the engine's own `_stopping_distance_m` so there is
        exactly one definition of stopping distance in the project, shared
        by the behaviour and by the detector measuring it.
        """
        # PHYSICAL stopping distance (reaction + braking), without the
        # engine's 2.5 m target margin: the conflict point already carries
        # CONFLICT_MARGIN_M, and the question here is whether contact is
        # still avoidable, not where the vehicle would like to stop.
        # Measured case that forced this: vehicle_0036 at 0.95 m/s with
        # 2.85 m to the conflict point needs 0.45 m to stop, but scored as
        # a failure to yield because the margin made it 2.95 m. It stopped
        # 2.07 m short of the pedestrian.
        try:
            return (engine._stopping_distance_m(vehicle, include_margin=False)
                    <= distance_available_m)
        except Exception:
            return False

    @staticmethod
    def _free_speed_mps(engine, vehicle, current_speed_mps):
        """
        The speed this vehicle would be travelling with nothing in its way:
        its commanded base speed, scaled by weather, in m/s.

        Never below the speed it is actually doing, so this can only widen
        the projection.
        """
        try:
            lane = engine.road_network.get_lane(vehicle.lane_id)
            road = engine.road_network.get_road(lane.road_id) if lane else None
            length = engine.road_network.get_road_length(road) if road else 0.0
            free = abs(vehicle.base_speed) * length
            free *= getattr(engine.weather, "desired_speed_factor", 1.0)
        except Exception:
            free = 0.0
        return max(abs(current_speed_mps), free)

    @staticmethod
    def _in_crosswalk_zone(engine, vehicle, pedestrians, turn=None):
        """
        Is this vehicle inside the conflict zone of a crossing that someone
        is actually using?

        Resolved through the engine's own `get_upcoming_crosswalk`, which
        already restricts to crossings on this vehicle's own road with a
        matching orientation -- so a crossing on an unrelated street never
        counts, the same rule the behaviour under test follows.

        `turn` extends the zone across a predicted turn: the first crossing
        on the street the vehicle is about to turn INTO also counts, at the
        same 25 m measured along the route (remaining distance to the stop
        line, plus the distance from the junction to that crossing). Someone
        standing at that kerb is stationary and beside the current lane, so
        the trajectory test cannot see them -- the same blind spot this zone
        exists for, one street further on. Without it, easing off for a
        pedestrian waiting to cross the road you are turning into is filed
        as waste.
        """
        rn = engine.road_network
        lane = rn.get_lane(vehicle.lane_id)
        road = rn.get_road(lane.road_id) if lane else None
        if road is None:
            return False
        road_length = rn.get_road_length(road)
        if road_length <= 0:
            return False
        length, _width = engine._vehicle_dimensions(vehicle)

        def in_use(crosswalk_id):
            return any(ped.crosswalk_id == crosswalk_id
                       and ped.state in ("WAITING", "CROSSING")
                       for ped in pedestrians)

        try:
            upcoming = rn.get_upcoming_crosswalk(vehicle.lane_id,
                                                 vehicle.position)
        except Exception:
            upcoming = None
        if upcoming is not None:
            crosswalk_id, t = upcoming
            distance_m = (t - vehicle.position) * road_length - length / 2.0
            if distance_m <= CROSSWALK_ZONE_DISTANCE_M and in_use(crosswalk_id):
                return True

        if not turn:
            return False
        out_lane = turn[1]["lane"]
        base_t = turn[1]["base_t"]
        try:
            out_upcoming = rn.get_upcoming_crosswalk(out_lane.id, base_t)
        except Exception:
            return False
        if out_upcoming is None:
            return False
        out_crosswalk_id, out_t = out_upcoming
        beyond_m = (out_t - base_t) * turn[1]["out_len"]
        if beyond_m < 0:
            return False
        if turn[0] + beyond_m > CROSSWALK_ZONE_DISTANCE_M:
            return False
        return in_use(out_crosswalk_id)

    def _only_on_an_uncommitted_turn(self, engine, vehicle, position, heading,
                                     speed_mps, length, width, ped_states,
                                     turn, conflict):
        """
        Is this would-be under-yield a conflict that exists ONLY on the turn
        the vehicle has not committed to yet, and only against a pedestrian
        that is not on a crossing?

        Why this is separated from `under_yields` rather than counted in it.
        Adding the predicted turn to the projection made the detector stricter
        than the controller in one specific, already-known place. The engine's
        K1 rule projects the turn only against CROSSING pedestrians; it was
        narrowed to them on 2026-09-26 after projecting it against everyone
        raised soft over-yields 63 % and shifted turning traffic enough to
        reach two latent junction interlocks. So this detector now issues a
        verdict on a case the controller deliberately does not act on.

        That would be worth reporting as a failure if the conflicts were real.
        Audited (tools/diag_route_under_yields.py, 30 v / 15 p, seed 99, 60 s):
        all 35 were the same shape and all 35 were one encounter --
        `turn_only`, pedestrian on the FOOTWAY, and the vehicle's real closest
        approach over the following 4 s was **3.45 m**, median 6.34 m, none
        within 1 m, no contact. They come from the detector's own modelling
        choice, stated in `_pedestrian_velocity`: a non-CROSSING pedestrian is
        projected as STATIONARY, because a three-second projection cannot
        honestly claim to know a footway walker's direction. A turn arc sweeps
        close to the kerb by geometry, so a footway pedestrian who is in fact
        walking away sits inside the margin of where the arc will be.

        Counting those as failures to yield would put 35 safety events into a
        run whose real minimum separation was 3.45 m, and would bury a genuine
        lag among them. They are therefore counted, named and reported
        separately -- not discarded, and not folded into a number that has
        meant one thing since the detector was written.

        The test is deliberately narrow, so a real failure cannot hide in it:
        the conflict must vanish when the straight-on route is projected
        alone, AND the pedestrian must not be on a crossing, AND the vehicle
        must not already be COMMITTED to its arc.

        That last condition is what bounds this to the window where the
        detector's own pedestrian model is weakest. The moment the vehicle
        commits, `_predicted_turn` returns None, this exclusion stops
        applying, and a pedestrian anywhere on the arc counts as a full
        `under_yield` -- which is also the moment the engine's own K1 rule
        starts projecting that arc against every pedestrian regardless of
        state. So a person in the carriageway of the street being turned into
        is never excluded once the vehicle is actually going there; only the
        anticipation window before the commit is.

        A first version also tried to keep any pedestrian inside the outgoing
        lane's corridor out of the exclusion. It does not work on this map and
        was removed: these sidewalks are drawn as one straight polyline for a
        road's whole length and therefore pass THROUGH the carriageway of every
        road that crosses them (the same quirk `_pedestrian_in_lane_factor`
        exists for), so "inside a lane corridor" does not distinguish someone
        in the road from someone on the pavement at the corner.
        """
        if turn is None or getattr(vehicle, "turn_arc", None) is not None:
            return False
        ped = conflict[0]
        if getattr(ped, "state", None) == "CROSSING":
            return False
        return self._closest_conflict(
            position, heading, speed_mps, length, width, ped_states,
            self._path_projector(engine, vehicle, turn=False)) is None

    def _closest_conflict_on_routes(self, engine, vehicle, position, heading,
                                    speed_mps, length, width, ped_states, turn,
                                    horizon_s=None):
        """
        The nearest conflict on EITHER route this vehicle may take: straight
        on along its own lane, and -- when it is about to turn at the stop
        line ahead -- the turn it will make there.

        Why both and not only the turn. The turn is the movement
        `_select_outgoing_lane` has chosen, but it is not guaranteed to
        happen: the engine refuses a turn whose arc is not clear and, on a
        through lane, a refused turn continues STRAIGHT ON (a documented
        2026-09-25 limitation, still present). Both are therefore routes the
        vehicle may really drive, and a pedestrian on either one is really at
        risk.

        Measured consequence of getting this wrong. A first version replaced
        the straight projection with the turn instead of adding to it: 271
        vehicle-ticks in 60 s (70 v / 40 p, seed 1234) lost their credit,
        including 54 that became HARD over-yields -- vehicles braking for a
        pedestrian ahead on their own road, which the detector had decided
        they would turn away from. Taking the union cannot do that: the
        straight path is still there, so no yield that used to be credited
        stops being credited, and the only thing the turn can do is credit
        more. `under_yields` can grow under this model but never shrink,
        which is the direction a safety metric is allowed to move in when
        its model improves.
        """
        straight = self._closest_conflict(
            position, heading, speed_mps, length, width, ped_states,
            self._path_projector(engine, vehicle, turn=False,
                                 horizon_s=horizon_s),
            horizon_s=horizon_s)
        if not turn:
            return straight
        turning = self._closest_conflict(
            position, heading, speed_mps, length, width, ped_states,
            self._path_projector(engine, vehicle, turn=turn,
                                 horizon_s=horizon_s),
            horizon_s=horizon_s)
        if straight is None:
            return turning
        if turning is None:
            return straight
        # Earliest time to conflict wins, matching _closest_conflict's own
        # choice between pedestrians.
        return turning if turning[2] < straight[2] else straight

    def _count_straight_model(self, engine, vehicle, position, heading,
                              free_speed_mps, length, width, ped_states,
                              pedestrians, speed_mps, factor, turn, verdict):
        """
        Maintain `over_yields_straight_model`: what this tick would have been
        called under the pre-2026-09-27 path model, which projected an
        uncommitted vehicle straight on past its stop line.

        Reported so that the definition change is auditable rather than
        asserted, and so the 2026-09-26 and earlier figures stay comparable.

        Costs nothing on the overwhelming majority of ticks: with no
        predicted turn the two models are the same path, so the verdict just
        reached is the straight model's verdict too and there is nothing to
        recompute. Only a vehicle actually approaching a turn pays for a
        second projection.
        """
        if not turn:
            if verdict == "over":
                self.over_yields_straight_model += 1
                if factor <= HARD_YIELD_FACTOR:
                    self.over_yields_hard_straight_model += 1
            elif verdict == "early":
                # No turn, so the horizon is the only difference; the old
                # model had no early bucket and called this waste.
                self.over_yields_straight_model += 1
                self.early_anticipation_straight += 1
                if factor <= HARD_YIELD_FACTOR:
                    self.over_yields_hard_straight_model += 1
            return
        if verdict is None:
            return                      # did not yield: never an over-yield
        if verdict == "over":
            # The union contains the straight path, so "no conflict on
            # either route" implies "no conflict straight on". Over under
            # both models, with nothing to recompute.
            self.over_yields_straight_model += 1
            if factor <= HARD_YIELD_FACTOR:
                self.over_yields_hard_straight_model += 1
            return
        if abs(speed_mps) <= STOPPED_SPEED_MPS:
            return                      # held either way
        straight_conflict = self._closest_conflict(
            position, heading, free_speed_mps, length, width, ped_states,
            self._path_projector(engine, vehicle, turn=False))
        if straight_conflict is not None:
            return                      # the straight model agreed: justified
        if self._in_crosswalk_zone(engine, vehicle, pedestrians, turn=None):
            return                      # anticipatory under both models
        self.over_yields_straight_model += 1
        if factor <= HARD_YIELD_FACTOR:
            self.over_yields_hard_straight_model += 1
        if verdict == "early":
            self.early_anticipation_straight += 1
        else:
            self.turn_model_reclassified += 1

    # ── geometry ────────────────────────────────────────────────────────

    @staticmethod
    def _predicted_turn(engine, vehicle):
        """
        The turn this vehicle will make at the stop line ahead of it, as
        (distance_to_stop_line_m, geometry), or None when there is no stop
        line in reach, the movement is straight on (whose path is the
        incoming lane itself), or the geometry cannot be resolved.

        `geometry` is a dict of world points: `join` is a cubic through the
        junction from the stop-line pose to a point PREDICTED_TURN_FOLLOW_M
        down the outgoing lane, with handles along the two lanes' own
        directions; `lane`/`road` continue past it.

        Why a cubic and not a straight line across the box: the conflict
        margin here is half a metre, and a chord across a 12 m turn departs
        from the driven line by several metres in the middle — exactly where
        the crossing of the street being turned into sits. A straight join
        would move the swept path off the zebra it is supposed to land on
        and the measurement would be wrong in a new direction instead of the
        old one.

        Resolved from the map plus `_select_outgoing_lane`. Nothing about
        the engine's pedestrian rules is read, so this stays an independent
        opinion about where the vehicle is going -- not a copy of the
        controller's opinion about whom it should yield to.

        Returns None (rather than raising) for any engine that cannot answer,
        so the detector keeps working unchanged against an older engine.
        """
        if getattr(vehicle, "turn_arc", None) is not None:
            return None            # already committed: the arc IS the path
        try:
            rn = engine.road_network
            lane = rn.get_lane(vehicle.lane_id)
            road = rn.get_road(lane.road_id) if lane else None
            road_length = rn.get_road_length(road) if road else 0.0
            if lane is None or road is None or road_length <= 0:
                return None
            upcoming = rn.get_upcoming_stop(vehicle.lane_id, vehicle.position)
            if upcoming is None:
                return None
            intersection_id, stop_t = upcoming
            length, _width = engine._vehicle_dimensions(vehicle)
            dist_m = (stop_t - vehicle.position) * road_length - length / 2.0
            if dist_m > PREDICTED_TURN_REACH_M:
                return None
            intersection = rn.get_intersection(intersection_id)
            if intersection is None:
                return None
            out_id = engine._select_outgoing_lane(
                intersection, vehicle.lane_id, vehicle.id)
            if out_id is None or out_id == vehicle.lane_id:
                return None        # straight on: the incoming lane is the path
            out_lane = rn.get_lane(out_id)
            out_road = rn.get_road(out_lane.road_id) if out_lane else None
            out_len = rn.get_road_length(out_road) if out_road else 0.0
            if out_lane is None or out_road is None or out_len <= 0:
                return None
            in_dir = engine._lane_direction_vector(lane)
            out_dir = engine._lane_direction_vector(out_lane)
            if in_dir is None or out_dir is None:
                return None
            base_t = rn.lane_frame_t(out_lane, out_road, intersection.position)
            # Exactly _build_predicted_turn's frames: the vehicle LANDS
            # MIN_POST_ADVANCE past the junction and the arc ends
            # ARC_DISTANCE past it, so the curve is driven over the lane span
            # between the two.
            start_t = min(max(base_t + PREDICTED_TURN_MIN_POST_ADVANCE_M / out_len,
                              0.0), 0.999)
            end_t = min(base_t + PREDICTED_TURN_ARC_DISTANCE_M / out_len, 0.99)
            if end_t <= start_t:
                return None
            start_world = engine._lane_world_pos(lane, road, stop_t)
            end_world = engine._lane_world_pos(out_lane, out_road, end_t)
        except Exception:
            return None
        handle = PREDICTED_TURN_ARC_DISTANCE_M * 0.5
        h_in = h_out = handle
        if vk is not None and hasattr(vk, "turn_handles"):
            # 2026-10-16: the engine sizes turn handles from the corner
            # (circular fit); the map geometry rule, mirrored here.
            h_in, h_out = vk.turn_handles(start_world, in_dir, end_world, out_dir, handle)
        return max(0.0, dist_m), {
            "join": ((start_world[0], start_world[1]),
                     (start_world[0] + in_dir[0] * h_in,
                      start_world[1] + in_dir[1] * h_in),
                     (end_world[0] - out_dir[0] * h_out,
                      end_world[1] - out_dir[1] * h_out),
                     (end_world[0], end_world[1])),
            "start_t": start_t,
            "lane": out_lane, "road": out_road, "out_len": out_len,
            # The junction's own position on the outgoing lane, stored rather
            # than recovered from end_t: end_t is clamped to 0.99 near the end
            # of a road, and subtracting the follow distance back off a clamped
            # value would put the origin in the wrong place.
            "base_t": base_t,
            "end_t": end_t,
            "out_heading": math.atan2(out_dir[1], out_dir[0]),
        }

    @staticmethod
    def _predicted_turn_point(engine, turn_geom, beyond_stop_m):
        """(x, z, heading) `beyond_stop_m` past the stop line along a
        predicted turn built by `_predicted_turn`: the cubic through the
        junction, then the outgoing lane's own centreline.

        Distance maps onto the curve the way the engine's own transition maps
        it -- over the LANE SPAN between where the vehicle lands and where the
        arc ends, not over the arc's geometric length. See the note on
        PREDICTED_TURN_MIN_POST_ADVANCE_M.
        """
        start_t, end_t = turn_geom["start_t"], turn_geom["end_t"]
        out_len = turn_geom["out_len"]
        if vk is not None:
            # 2026-10-16: the engine now drives a committed arc at the
            # vehicle's own speed ALONG THE CURVE (vehicle_kinematics
            # .arc_rate_scale), so distance past the stop line is distance
            # along the cubic, then along the outgoing lane.
            lut = turn_geom.get("lut")
            if lut is None:
                lut = turn_geom["lut"] = vk.bezier_lut(*turn_geom["join"])
            if beyond_stop_m < lut[-1]:
                t = vk.bezier_t_at_length(lut, beyond_stop_m)
                bezier_point: Any = getattr(vk, "bezier_point")
                x, z, heading = bezier_point(*turn_geom["join"], t)
                return x, z, (heading if heading is not None
                              else turn_geom["out_heading"])
            frac = end_t + (beyond_stop_m - lut[-1]) / out_len
            point = engine._lane_world_pos(turn_geom["lane"], turn_geom["road"],
                                           min(1.0, frac))
            return point[0], point[1], turn_geom["out_heading"]
        frac = start_t + beyond_stop_m / out_len
        if frac < end_t:
            span = end_t - start_t
            t = 0.0 if span <= 0 else (frac - start_t) / span
            t = max(0.0, min(1.0, t))
            u = 1.0 - t
            (sx, sz), (ax, az), (bx, bz), (ex, ez) = turn_geom["join"]
            x = u**3 * sx + 3 * u**2 * t * ax + 3 * u * t**2 * bx + t**3 * ex
            z = u**3 * sz + 3 * u**2 * t * az + 3 * u * t**2 * bz + t**3 * ez
            tx = 3 * u**2 * (ax - sx) + 6 * u * t * (bx - ax) + 3 * t**2 * (ex - bx)
            tz = 3 * u**2 * (az - sz) + 6 * u * t * (bz - az) + 3 * t**2 * (ez - bz)
            heading = (math.atan2(tz, tx) if (tx or tz)
                       else turn_geom["out_heading"])
            return x, z, heading
        point = engine._lane_world_pos(turn_geom["lane"], turn_geom["road"],
                                       min(1.0, frac))
        return point[0], point[1], turn_geom["out_heading"]

    @staticmethod
    def _path_projector(engine, vehicle, turn=None, horizon_s=None):
        """
        A function speed_mps -> [(x, z, heading)] per prediction step,
        following the path this vehicle will ACTUALLY drive: its turn arc
        while one is active, then its lane's own centreline, and -- when it
        is about to turn at the stop line ahead -- the turn it will make
        there and the street it will land on (see `_predicted_turn`).

        Replaced a straight-line projection along the current heading,
        which was only adequate while turn arcs were (unknowingly) never
        active. Once the arc bug was fixed, a vehicle mid-turn was
        projected straight through pedestrians on the far kerb of the
        corner: measured, vehicle_0015 mid-arc at 8.29 m/s, predicted gap
        0.30 m to ped_0009, reported as a failure to yield -- while its
        real curved path never came within 9.84 m of body clearance.

        Pure: evaluates the arc's Bezier and the engine's own pure
        `_lane_world_pos`. Never moves the vehicle or touches the pose
        cache. Past the end of the route it can resolve, the projection
        holds at the last point rather than inventing a further lane.

        `turn` overrides the predicted turn: pass False to get the old
        straight-on-past-the-stop-line projection, which is what
        `over_yields_straight_model` is measured with.
        """
        lane = engine.road_network.get_lane(vehicle.lane_id)
        road = engine.road_network.get_road(lane.road_id) if lane else None
        length = engine.road_network.get_road_length(road) if road else 0.0
        arc = getattr(vehicle, "turn_arc", None)
        if lane is None or road is None or length <= 0:
            return None
        if turn is None:
            turn = PedestrianConflictDetector._predicted_turn(engine, vehicle)
        step_dt = (PREDICTION_HORIZON_S if horizon_s is None
                   else horizon_s) / PREDICTION_STEPS
        # Lane fraction of the stop line the turn starts at, so the
        # changeover happens at the same place the transition will.
        turn_from_t = (vehicle.position + turn[0] / length) if turn else None

        lat_now = getattr(vehicle, "lateral_offset", 0.0) or 0.0
        man = getattr(vehicle, "lateral_maneuver", None)
        if man is not None:
            lat_to = man["to"]
        elif getattr(vehicle, "type", None) == "emergency":
            lat_to = getattr(vehicle, "corridor_target", 0.0) or 0.0
        else:
            lat_to = lat_now

        def point(fraction):
            if arc is not None and fraction < arc["end_t"] and vk is not None and "lut" in arc:
                x, z, h = vk.arc_point_at_fraction(arc, fraction)
                return x, z, h
            if arc is not None and fraction < arc["end_t"]:
                span = arc["end_t"] - arc["start_t"]
                t = 0.0 if span <= 0 else (fraction - arc["start_t"]) / span
                t = max(0.0, min(1.0, t))
                u = 1.0 - t
                (sx, sz), (ax, az), (bx, bz), (ex, ez) = (
                    arc["s"], arc["c1"], arc["c2"], arc["e"])
                x = u**3 * sx + 3 * u**2 * t * ax + 3 * u * t**2 * bx + t**3 * ex
                z = u**3 * sz + 3 * u**2 * t * az + 3 * u * t**2 * bz + t**3 * ez
                tx = 3 * u**2 * (ax - sx) + 6 * u * t * (bx - ax) + 3 * t**2 * (ex - bx)
                tz = 3 * u**2 * (az - sz) + 6 * u * t * (bz - az) + 3 * t**2 * (ez - bz)
                return x, z, (math.atan2(tz, tx) if (tx or tz) else None)
            here = engine._lane_world_pos(lane, road, fraction)
            ahead = engine._lane_world_pos(lane, road, min(1.0, fraction + 0.005))
            back = engine._lane_world_pos(lane, road, max(0.0, fraction - 0.005))
            dx, dz = ahead[0] - back[0], ahead[1] - back[1]
            if lat_now or lat_to:
                # 2026-10-16: a vehicle off its lane centreline (pulled
                # aside, or an emergency vehicle in its corridor) drives
                # along a laterally offset line, moving from its current
                # offset to its target over LATERAL_BLEND_M of travel.
                trav = max(0.0, (fraction - vehicle.position) * length)
                off = lat_now + (lat_to - lat_now) * min(1.0, trav / LATERAL_BLEND_M)
                n = math.hypot(dx, dz) or 1.0
                here = (here[0] - dz / n * off, here[1] + dx / n * off)
            return here[0], here[1], (math.atan2(dz, dx) if (dx or dz) else None)

        def project(speed_mps):
            rate = abs(speed_mps) / length
            steps, last = [], None
            for step in range(PREDICTION_STEPS + 1):
                travelled_m = abs(speed_mps) * step * step_dt
                if turn is not None and turn is not False and travelled_m > turn[0]:
                    x, z, heading = (
                        PedestrianConflictDetector._predicted_turn_point(
                            engine, turn[1], travelled_m - turn[0]))
                else:
                    if vk is not None:
                        fraction = min(1.0, vk.fraction_after_travel(
                            vehicle.position, arc, length, travelled_m))
                    else:
                        fraction = min(1.0, vehicle.position + rate * step * step_dt)
                    if turn_from_t is not None:
                        fraction = min(fraction, turn_from_t)
                    x, z, heading = point(fraction)
                if heading is None:
                    heading = last if last is not None else 0.0
                last = heading
                steps.append((x, z, heading))
            return steps

        return project

    @staticmethod
    def _pedestrian_velocity(engine, ped, position):
        """
        The pedestrian's current velocity in world units per second.

        A CROSSING pedestrian is projected along the crossing it is
        actually walking; anyone else is treated as stationary, because a
        pedestrian on the footway has no committed direction that a
        three-second projection could honestly claim to know.
        """
        if ped.state != "CROSSING" or not ped.cross_from or not ped.cross_to:
            return (0.0, 0.0)
        # cross_from / cross_to are already world [x, z] endpoints of the
        # segment the pedestrian is walking (see _pedestrian_world_pos),
        # so the direction is the segment itself.
        dx = ped.cross_to[0] - ped.cross_from[0]
        dz = ped.cross_to[1] - ped.cross_from[1]
        length = math.hypot(dx, dz)
        if length <= 1e-9:
            return (0.0, 0.0)
        speed = engine._wx_pedestrian_cross_speed_mps()
        return (dx / length * speed, dz / length * speed)

    @staticmethod
    def _closest_conflict(vehicle_pos, heading, speed_mps, length, width,
                          ped_states, path_fn=None, horizon_s=None):
        """
        The nearest pedestrian this vehicle's predicted path conflicts
        with, or None.

        Both parties are advanced in PREDICTION_STEPS steps across
        PREDICTION_HORIZON_S. At each step the pedestrian's projected point
        is measured against the vehicle's projected footprint; the first
        step at which that gap falls inside CONFLICT_MARGIN_M is the
        conflict, and its step time is the time to conflict.

        A stationary vehicle still conflicts: it can be sitting on the
        crossing a pedestrian is walking into. That is deliberate -- the
        engine has a specific rule for clearing a crossing it is blocking
        (`_crossing_escape_factor`), and a detector that ignored stopped
        vehicles could not see whether that rule was needed.
        """
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        half_length = length / 2.0
        half_width = width / 2.0
        horizon = PREDICTION_HORIZON_S if horizon_s is None else horizon_s
        step_dt = horizon / PREDICTION_STEPS

        # Broad phase: the furthest the two could possibly close on each
        # other inside the horizon. Anything beyond it cannot conflict, so
        # the per-step loop never runs for the overwhelming majority of
        # pairs. See BROAD_PHASE_PEDESTRIAN_SPEED_MPS.
        #
        # PREDICTED_TURN_FOLLOW_M is added unconditionally: on a turn the
        # pose travels further through the world than the lane distance
        # says, so a reach sized on speed x horizon alone can reject a pair
        # the per-step test would have accepted. Widening a broad phase can
        # only ever add work, never change an answer.
        reach = (abs(speed_mps) * horizon
                 + BROAD_PHASE_PEDESTRIAN_SPEED_MPS * horizon
                 + half_length + half_width + CONFLICT_MARGIN_M + 0.3
                 + PREDICTED_TURN_FOLLOW_M)
        reach_squared = reach * reach

        best = None
        path = None
        for ped, ped_pos, ped_velocity in ped_states:
            dx0 = ped_pos[0] - vehicle_pos[0]
            dz0 = ped_pos[1] - vehicle_pos[1]
            if dx0 * dx0 + dz0 * dz0 > reach_squared:
                continue
            if path is None and path_fn is not None:
                # Built lazily: only for a vehicle with a pedestrian inside
                # its broad-phase reach at all.
                path = path_fn(speed_mps)
            for step in range(PREDICTION_STEPS + 1):
                elapsed = step * step_dt
                if path is not None:
                    vx, vz, step_heading = path[step]
                    cos_h, sin_h = math.cos(step_heading), math.sin(step_heading)
                else:
                    travelled = speed_mps * elapsed
                    vx = vehicle_pos[0] + cos_h * travelled
                    vz = vehicle_pos[1] + sin_h * travelled
                px = ped_pos[0] + ped_velocity[0] * elapsed
                pz = ped_pos[1] + ped_velocity[1] * elapsed

                # Pedestrian point in the vehicle's own frame.
                dx, dz = px - vx, pz - vz
                along = abs(dx * cos_h + dz * sin_h) - half_length
                across = abs(-dx * sin_h + dz * cos_h) - half_width
                along = max(0.0, along)
                across = max(0.0, across)
                gap = math.hypot(along, across) - 0.3   # pedestrian radius

                if gap <= CONFLICT_MARGIN_M:
                    if best is None or elapsed < best[2]:
                        best = (ped, gap, elapsed)
                    break
        return best

    # ── reporting ───────────────────────────────────────────────────────

    def summary(self):
        # Precision is justified against justified + wasted. Anticipatory
        # yields are neither: they are correct, and counting them as
        # justified would flatter the figure while counting them as waste
        # would condemn correct behaviour.
        total_yields = self.justified_yields + self.over_yields
        return {
            "conflicts_detected":   self.conflicts_detected,
            "distinct_encounters":  len(self._encounters),
            "resolved_encounters":  self.resolved_encounters,
            "active_encounters":    len(self._active),
            "justified_yields":     self.justified_yields,
            "over_yields":          self.over_yields,
            # Of those over-yields, how many were a full STOP rather than
            # an easing-off. This is the figure that would indicate
            # vehicles halting for pedestrians who are not in their path.
            "over_yields_hard":     self.over_yields_hard,
            # Yields with no predicted trajectory conflict but a pedestrian
            # waiting or crossing at the crossing this vehicle is coming up
            # to -- anticipation, which is correct behaviour and is
            # therefore kept out of the over-yield figure.
            "anticipatory_yields":  self.anticipatory_yields,
            # Yields by a vehicle that was already stopped. Kept separate
            # because a stopped vehicle staying stopped adds no delay, and
            # because the trajectory test structurally cannot predict a
            # conflict for one. See STOPPED_SPEED_MPS.
            "held_yields":          self.held_yields,
            # A conflict existed at free speed, but a red light / queue /
            # gate -- not the pedestrian rule -- was what kept the vehicle
            # away from it. Neither a yield nor a failure to yield.
            "covered_by_other_hold": self.covered_by_other_hold,
            # A conflict is visible and the vehicle has not begun to react,
            # but it can still stop comfortably. Normal: the detector's
            # horizon reaches further than the engine's yield onset.
            "not_yet_reacting":     self.not_yet_reacting,
            # The same mismatch the other way round: slowed for a conflict
            # that is real but lies between this detector's 3.0 s horizon and
            # the engine's own 4.0 s one. See ENGINE_REACTION_HORIZON_S.
            "early_anticipation":   self.early_anticipation,
            # `over_yields` recomputed under the pre-2026-09-27 path model
            # (uncommitted vehicles projected straight on past the stop
            # line). Published so the definition change is auditable and the
            # earlier figures stay comparable — NOT because either number is
            # the "real" one. The identity
            #   over_yields_straight_model = over_yields
            #                              + turn_model_reclassified
            #                              + early_anticipation_straight
            # holds by construction and is asserted by a test.
            "over_yields_straight_model": self.over_yields_straight_model,
            "over_yields_hard_straight_model":
                self.over_yields_hard_straight_model,
            "turn_model_reclassified":    self.turn_model_reclassified,
            "early_anticipation_straight": self.early_anticipation_straight,
            "under_yields":         self.under_yields,
            # Conflicts on a turn the vehicle has not committed to, against a
            # pedestrian not on a crossing -- the one place this detector is
            # stricter than the controller by design. Audited: see
            # _only_on_an_uncommitted_turn. Reported so the strictness is
            # visible; NOT added to under_yields, which would put safety
            # events into runs whose real minimum separation was 3.45 m.
            "under_yields_uncommitted_turn": self.under_yields_uncommitted_turn,
            "clear_vehicle_ticks":  self.clear_ticks,
            "observed_ticks":       self.observed_ticks,
            # Ticks on which observe() raised. ANY non-zero value invalidates
            # every other number here -- see note_observation_error.
            "observation_errors":   self.observation_errors,
            "last_observation_error": self.last_observation_error,
            # Of everything the engine yielded for, how much was a real
            # predicted conflict. None (not 1.0) when nothing yielded at
            # all, because a ratio with no denominator is not a 100%.
            "yield_precision":      (round(self.justified_yields / total_yields, 4)
                                     if total_yields else None),
            "worst_unyielded_gap_m": (round(self.worst_unyielded_gap_m, 3)
                                      if self.worst_unyielded_gap_m is not None
                                      else None),
            "recent_conflicts":     [c.to_dict() for c in
                                     list(self.conflicts)[-5:]],
            "model": ("geometric projection over "
                      f"{PREDICTION_HORIZON_S}s at "
                      f"{PREDICTION_STEPS} steps; vehicle along its turn "
                      "arc, its lane, and the turn it will make at the stop "
                      "line ahead; constant-velocity pedestrian; not a "
                      "behavioural prediction"),
        }
