"""
Core simulation engine.
Manages vehicles, intersections, and simulation state.
Phase 10: Intelligent V2V Routing — receiver-aware messaging, EVA, ICA.
Phase 11: Emergency Vehicle Priority & Speed Multipliers.
"""

import math
import os
import random
import zlib
from collections import deque
from typing import Any
from .intersection_manager import IntersectionManager
from .emergency_arbiter import EmergencyArbiter
from .safety import (EmergencyObserver, PedestrianConflictDetector,
                     SignalComplianceDetector)
from .conditions import WeatherCondition, WeatherModel
from .v2x_channel import ChannelConfig, V2XChannel
from .road_network import polyline_point_at_fraction, polyline_length, SpawnPoint
from .v2x_events import V2XEventLog
from . import vehicle_kinematics as vk


# ============================================================
# V2V CONFIGURATION
# ============================================================

# BSM — Basic Safety Message (vehicle → nearby vehicles)
BSM_RANGE_M    = 80.0
BSM_TTL_TICKS  = 3

# SPAT — Signal Phase and Timing (infrastructure → nearby vehicles)
SPAT_RANGE_M   = 120.0

# MAP — Map data message (infrastructure → broadcast)
MAP_RANGE_M        = 150.0
MAP_INTERVAL_TICKS = 30
MAP_TTL_TICKS      = 90

# EVA — Emergency Vehicle Alert (emergency vehicle → nearby vehicles)
EVA_RANGE_M    = 200.0

# ICA — Intersection Collision Alert (vehicle → conflicting vehicle)
ICA_RANGE_M    = 60.0
ICA_TTL_TICKS  = 6

# ── Real conflict detection (Phase 12) ──────────────────────────────────
# Vehicles only become ICA "approaching" candidates for an intersection
# within this distance (m) of its stop line. Wider than ICA_RANGE_M above
# (which is now purely the visualization ring radius): at this map's
# spawn speed range (see SPAWN_SPEED_LIMIT_FRACTION_RANGE — up to ~15
# m/s on this map's 30-50 km/h posted lanes), 60 m would give as little
# as ~4 s of lead time; 100 m keeps a comfortable margin ahead of it,
# in line with the existing SIGNAL_APPROACH_DISTANCE_M ramp starting
# well before the stop line.
ICA_CONFLICT_RANGE_M = 100.0

# Length (m) of the predicted post-turn leg used only for the crossing-
# geometry test below — NOT rendering (see TURN_ARC_DISTANCE_M for the
# actual rendered arc). Roughly double TURN_ARC_DISTANCE_M so a predicted
# path spans at least as far as the vehicle's real turn sweep, enough for
# two genuinely crossing predicted paths to actually overlap at this
# map's single-point intersection geometry (see _build_lane_stops).
ICA_PATH_LOOKAHEAD_M = 20.0

# Below this speed (m/s, ~walking pace) a vehicle is treated as
# effectively stopped and excluded from conflict detection entirely —
# this is what keeps two vehicles queued at a red light from ever
# tripping a false alert (and avoids dividing by a near-zero speed when
# estimating time-to-conflict).
ICA_MIN_SPEED_MPS = 1.0

# Only a conflict whose sooner vehicle would reach the crossing point
# within this many seconds is "close enough in time" to alert on. Paired
# with ICA_CONFLICT_RANGE_M above so the alert has room to act before the
# conflict point is reached, without firing on trajectories many seconds
# out where speeds/signals will obviously change first.
ICA_MAX_TTC_S = 6.0

# Two vehicles predicted to reach the same crossing point within this
# many seconds of each other are genuinely converging at the same time.
# Wider than this and the first vehicle has already cleared the point
# before the second arrives — not a dangerous conflict.
ICA_MAX_TIME_DIFFERENCE_S = 2.0

# Strongest multiplier ICA alone will ever apply to a yielding vehicle's
# speed. Mirrors EVA_YIELD_FACTOR's "conservative, visible, never a hard
# stop" pattern below; ICA is the more time-critical of the two alerts,
# so its floor sits a little lower, but a moving vehicle is never
# multiplied all the way to a standstill by ICA alone.
ICA_YIELD_FACTOR_FLOOR = 0.25

# Speed multiplier applied to non-emergency vehicles that are
# within EVA_RANGE_M of an active emergency vehicle for that tick.
# 0.35 = vehicle moves at 35% of its base speed while yielding.
# This is intentionally conservative — visible but not a full stop.
EVA_YIELD_FACTOR = 0.35

# ── Distance-graded emergency yielding (Phase 5) ────────────────────────
#
# EVA_YIELD_FACTOR used to be applied flat across the whole 200 m alert
# range: a vehicle 195 m away on an unrelated street dropped to 35% of its
# speed exactly as hard as one about to meet the ambulance at a junction.
# That is the "vehicles simply stop far away" behaviour, and it is
# measurable. Over a 60 s window with one ambulance (seed 1234, 40
# vehicles) the yielding broke down as:
#
#   relation          0-50 m   50-100   100-150   150-200   (vehicle-ticks)
#   CROSSING            2,214    5,931     2,848     2,503
#   BEHIND                612      478       876     1,498
#   OPPOSING              431      200        36       626
#   SAME-DIR-AHEAD          0        1         0       432
#   TOTAL 18,686
#
# Inside EVA_YIELD_FULL_RANGE_M the yield is unchanged at the full
# EVA_YIELD_FACTOR -- this is the band where a vehicle can actually be in
# the ambulance's way, and it covers the intersection-clearance case the
# brief singles out for opposing traffic. Beyond it the factor eases back
# to 1.0 at the edge of the alert range, so a vehicle at the far edge is
# barely affected instead of being braked as hard as one at the junction.
#
# 100 m is not arbitrary: it keeps every yield the existing causality tests
# assert (the nearest of which is at 80 m) at exactly EVA_YIELD_FACTOR, so
# the graded band is strictly the region beyond what any current test
# describes.
EVA_YIELD_FULL_RANGE_M = 100.0

# Opposing traffic beyond the full-yield band does not yield at all.
#
# "OPPOSING TRAFFIC: continue normally unless intersection clearance
# requires action" -- a vehicle heading the other way, more than 100 m off,
# is separating from the ambulance at the sum of both speeds and cannot
# help it by slowing. Inside 100 m it still yields, which is where
# intersection clearance actually matters.
#
# The test is the heading dot product: below this, the two are travelling
# in meaningfully opposite directions. -0.5 is 120 degrees apart, so a
# merely crossing movement (90 degrees, dot 0) is NOT treated as opposing
# and keeps yielding -- crossing traffic is the case emergency yielding
# exists for.
EVA_OPPOSING_DOT = -0.5

# Range within which a vehicle yields to an emergency vehicle.
#
# This MUST equal EVA_RANGE_M, the range the EVA message itself reaches.
# It used to be 300 m against a 200 m broadcast range, which meant vehicles
# between 200 m and 300 m away slowed down for an emergency vehicle whose
# alert they had never received — the behaviour was real, but its stated
# cause was not, and the causal V2X ledger (src/v2x_events.py) exposed the
# discrepancy directly: it reported more vehicles yielding to an EVA than
# the same EVA had receivers. Tying the two together means every recorded
# yield is genuinely attributable to a message that reached that vehicle.
EVA_YIELD_RANGE_M = EVA_RANGE_M

# ============================================================
# TRAFFIC LIGHT COMPLIANCE CONFIGURATION
# ============================================================

# Vehicles begin reacting to a non-green signal within this distance (m)
# of the stop line, ramping speed down linearly to a full stop.
SIGNAL_APPROACH_DISTANCE_M = 30.0

# Vehicles hold this far back from the stop line when stopped (m).
SIGNAL_STOP_BUFFER_M = 4.0

# On YELLOW, a vehicle already this close (m) to the stop line is
# considered committed and continues through rather than braking.
YELLOW_COMMIT_DISTANCE_M = 10.0

# Gap (m) between a vehicle's FRONT BUMPER and the stop line once it is
# fully stopped, replacing SIGNAL_STOP_BUFFER_M's old centre-to-line
# reading (see _signal_speed_factor). The old centre-based buffer (4.0)
# reproduced for a car (half-length 2.25) would be 1.75, but a stress soak
# with this map's actual intersection-box geometry (perpendicular stop
# lines/lane widths, not just this vehicle's own approach) measured a real
# footprint graze at exactly that distance: an emergency vehicle correctly
# stopped 1.75 m short of its own line still had its body clipped by
# ~0.16 m by cross-traffic passing through the intersection on green.
# 2.5 m clears that measured overlap with margin to spare, still well
# inside realistic real-world stopping distance from a line.
SIGNAL_FRONT_BUMPER_GAP_M = 2.5

# ── Stopping-distance-aware approach onset (Phase 6) ────────────────────
#
# SIGNAL_APPROACH_DISTANCE_M above is a fixed 30 m, which is where a
# vehicle BEGINS to slow for a non-green signal. A fixed onset distance is
# only defensible while it is comfortably longer than the distance the
# fastest vehicle on the map actually needs, and nothing in the engine
# checked that it was. These three terms make the onset a function of the
# vehicle's own speed:
#
#   reaction distance  the ground covered before any braking begins
#   braking distance   v^2 / (2a), the constant-deceleration stop
#   safety margin      the gap the vehicle is aiming to stop inside
#
# The onset is the LARGER of the fixed distance and this sum, so the term
# can only ever make a vehicle start slowing EARLIER, never later. That
# direction is what makes it safe to add to a frozen safety model: every
# stop the previous model achieved is still achieved, from at least as far
# back.
#
# It is a guard band, not a re-derivation of the braking model. This
# engine's signal ramp is proportional (speed scales with remaining gap),
# not constant-deceleration, so these constants do not describe how the
# vehicle brakes — they describe the speed above which the fixed 30 m
# stops being a defensible onset.
#
# 0.4 s: this engine has no driver reaction latency at all, so this is a
# deliberately small allowance rather than the 1.0-2.5 s used for human
# drivers in stopping-sight-distance guidance.
#
# 6.0 m/s^2: firm braking on dry asphalt, well inside the ~8 m/s^2 tyre
# limit. Note this is FIRMER than AASHTO's 3.4 m/s^2 comfort figure for
# stopping sight distance, and deliberately so: a comfort figure here would
# push the onset out past 30 m for ordinary urban speeds and change the
# behaviour of traffic the fixed distance already handles correctly.
#
# Where the crossover lands: solving 0.4v + v^2/12 + 2.5 = 30 gives
# v = 15.9 m/s (57 km/h). MEASURED on this map, 40 vehicles, 60 s at 60 Hz:
# the fastest vehicle reached 13.67 m/s (49.2 km/h) and the highest
# commanded base speed was the same 13.67 m/s. So on this map, at its
# posted limits, this term never binds and the onset is exactly the 30 m it
# has always been — which is why adding it leaves every existing baseline
# valid. It exists for a faster road, a raised speed limit, or a coarser
# tick, where 30 m genuinely is not enough.
SIGNAL_REACTION_TIME_S = 0.4
SIGNAL_BRAKING_DECEL_MPS2 = 6.0
SIGNAL_STOPPING_MARGIN_M = 2.5

# Minimum physical gap (m) required on the OUTGOING lane, ahead of where a
# turning vehicle would land, before that turn is allowed to complete this
# tick (see _try_intersection_transition's landing-clear check). Guards
# against two vehicles arriving at the same intersection from different
# incoming lanes in the same tick and both turning onto the same outgoing
# lane: `leaders` (same-lane following) is computed once at the top of the
# tick from each vehicle's PRE-transition lane_id, so it never sees these
# two as sharing a lane until after both have already landed -- a real
# footprint overlap with no tick in between to brake for it. When blocked,
# the vehicle holds at the stop line (mirrors a real driver yielding before
# completing a turn) instead of forcing the turn.
MIN_TURN_LANDING_GAP_M = 6.0

# Minimum distance (m) a vehicle is placed past the intersection's own
# anchor point on its new lane immediately after completing a turn (see
# _try_intersection_transition). Without this, a vehicle that turns with
# near-zero overshoot lands with its centre pinned almost exactly on the
# intersection's coordinate — fine at a clean 4-way crossing, but at this
# map's several 3-way/T local-street junctions (where a short street's own
# road.start coincides with the junction centre) that point sits only a
# couple of metres from a perpendicular street's own queued-vehicle
# position, so two vehicles from different approaches can end up with
# overlapping footprints. A small forward clearance moves the freshly
# turned vehicle's centre off that shared pivot point.
MIN_POST_TURN_ADVANCE_M = 3.5

# Emergency vehicles within this distance (m) of a stop line request
# signal preemption (handled by IntersectionManager's existing
# emergency-priority logic) instead of ignoring the light outright.
EMERGENCY_PREEMPT_RANGE_M = 60.0

# Distances (m) past a junction at which each candidate outgoing lane is
# sampled when routing an emergency vehicle towards its target (see
# _emergency_guided_movement). Spread over a whole short block so a lane
# that PASSES the target scores better than one that merely ends closer to
# it; the last sample is beyond this map's longest block.
EMERGENCY_ROUTE_SAMPLE_M = (5.0, 20.0, 45.0, 80.0, 130.0, 200.0)

# How long (s) an emergency vehicle may make no ROUTE progress -- no new
# closest approach to its target -- before the watchdog records it.
#
# This is a diagnostic and nothing else. It does not teleport the vehicle,
# reroute it, relax a safety rule or declare the mission successful; it makes
# "the ambulance is not getting anywhere" a number on /api/metrics and in the
# mission record, so the condition that produced the 2026-09-26 non-arrival
# is visible while it is happening instead of being inferred afterwards from
# a cleared mission that never arrived.
#
# 20 s: longer than any signal cycle on this map (the longest planned green
# is 26 s but a vehicle in a queue still closes on the junction during it) and
# longer than the 6.0 s emergency gate backstop, so an ordinary wait at a red
# behind a queue does not trip it.
EMERGENCY_NO_PROGRESS_WARN_S = 20.0

# Metres of closing that count as progress. Without a floor, numerical drift
# in a stationary vehicle's pose would reset the timer forever.
EMERGENCY_PROGRESS_EPSILON_M = 0.5

# ── Preemption beyond the stop line ─────────────────────────────────────
#
# EMERGENCY_PREEMPT_RANGE_M alone asks for priority only once the ambulance
# is within 60 m of a stop line. Measured cost of that, on the deterministic
# exit scenario of the 2026-09-26 pass: the queue ahead of the ambulance was
# stopped at the next junction's red 117 m away, so no request was made, and
# the ambulance followed a standing queue for ~40 s at ordinary speed before
# coming close enough to ask. Priority that only arrives once you are already
# at the line is not priority.
#
# The fix keeps ONE request at a time -- the next signalised junction on the
# route, exactly as before, so no extra conflicting traffic is ever held --
# and only widens the distance at which that request may be made, and only
# when the ambulance is actually being held up:
#
#   * it is moving materially slower than it wants to
#     (EMERGENCY_IMPEDED_SPEED_FRACTION of its free speed), and
#   * its own approach at that junction is NOT already green -- so the
#     junction is a plausible cause rather than an innocent bystander.
#
# Both conditions are measured from live state each tick, so the request is
# dropped the moment either stops holding. This deliberately does not make
# distant signals green for a clear run: an ambulance travelling freely asks
# for nothing outside the ordinary 60 m.
EMERGENCY_PREEMPT_ROUTE_RANGE_M = 160.0
EMERGENCY_IMPEDED_SPEED_FRACTION = 0.6

# ── Self-defeating preemption ───────────────────────────────────────────
#
# How long (s) an emergency vehicle may sit held at a junction it is
# preempting, by traffic that its own preemption is holding at a red,
# before the request is withdrawn so normal phasing can clear the path.
#
# THE DEFECT, measured end to end on this map (seed 1234, 40 vehicles,
# 25 pedestrians, ambulance dispatched at t=15 s):
#
#   t+45 s  ambulance reaches the scene junction, intersection_main
#   t+50 s  its signal GREEN, preemption ACTIVE, signal factor 1.000,
#           following 1.000, pedestrian 1.000 -- and entry gate 0.000
#   the blocker is vehicle_0016, stationary on lane_main_ew_1, which is
#   the lane the ambulance is TURNING ONTO. vehicle_0016 is stopped at the
#   EW stop line because EW is RED -- the red the ambulance's own
#   preemption imposed.
#
#   The ambulance cannot enter because its landing spot is occupied. The
#   occupant cannot leave because the ambulance's preemption is holding it
#   at a red. Measured cost: the ambulance stationary 4.0 m from its own
#   green stop line for 47.8 s, resolved only when the preemption's ACTIVE
#   phase expired at t+90 s and EW was served again.
#
# The `blocked_exit` branch of _intersection_entry_factor has no backstop,
# deliberately and correctly: entering a junction whose far side is
# occupied makes the vehicle the next arm of a wait-for cycle. So the
# deadlock cannot be broken at the vehicle layer, and it must not be broken
# by letting anyone cross a red -- that would trade this defect for the one
# Phase 2 exists to prevent.
#
# It is broken at the SIGNAL layer instead, which is where it was created:
# the request is withdrawn, the controller returns to normal phasing under
# all its usual constraints (minimum green, yellow, all-red -- none of them
# is skipped), the blocking movement is served, the blocker clears, and the
# emergency vehicle re-requests as soon as it is moving again.
#
# 4.0 s: longer than any transient gate hold (INTERSECTION_GATE_MAX_HOLD_S
# is 6.0 s but does not apply on this branch) and short enough that the
# withdrawal happens while the emergency vehicle is still approaching
# rather than after it has been parked for a minute.
EMERGENCY_PREEMPT_YIELD_BACK_S = 4.0

# ============================================================
# VEHICLE-FOLLOWING / QUEUEING CONFIGURATION
# ============================================================

# Reference gap (m) a vehicle tries to settle into behind the vehicle
# ahead on the same lane. Informational — the ramp below is what
# actually drives the speed factor.
FOLLOWING_DESIRED_GAP_M = 15.0

# Gap (m) at/above which a vehicle ahead has no effect on speed.
FOLLOWING_SLOWDOWN_ZONE_M = 30.0

# Gap (m) at/below which a vehicle comes to a full stop behind the
# vehicle ahead (queueing distance).
FOLLOWING_HARD_STOP_GAP_M = 5.0

# Below this, a clearance factor is a STOP, not a crawl.
#
# The ramps in the clearance checks approach zero continuously, so a
# vehicle can land on a factor like 2e-06 -- which is 2.1e-10 m/s,
# motionless by any measure, but not the literal 0.0 the blocker
# attribution keyed on. The result was a vehicle frozen for 25 s that the
# engine did not consider blocked by anything, so neither the deadlock
# arbitration nor the progress diagnostics could see it: 1031 unexplained
# stopped-vehicle ticks in a two-minute run. Treating anything under this
# as a real stop makes "stopped" and "blocked by X" agree.
CLEARANCE_STOP_EPSILON = 1e-3

# Minimum gap (m) _pick_spawn_point insists on before it will place a
# vehicle right at a shared spawn point's fixed position. Bigger than any
# single vehicle's length (see VEHICLE_DIMENSIONS_M, max 12 m for 'bus')
# plus a margin, since spawning is instantaneous (no time passes between
# vehicles placed in the same spawn_agents() call) — a spawn point that
# already has an occupant still shows 0 clearance for every later vehicle
# routed to it otherwise, which is what let a scenario requesting more
# vehicles than the map has spawn points (this map has 23; scenarios go
# up to 50 — see scenario_manager.py) spawn two vehicles on top of each
# other at t=0.
SPAWN_SAFE_GAP_M = 15.0

# Candidate spawn points tried before a vehicle spawn is refused. Every
# candidate is validated against the real footprints already on the map —
# see spawn_agents for why lane-fraction clearance alone is not enough.
VEHICLE_SPAWN_MAX_ATTEMPTS = 12

# ── Cross-traffic clearance (see _cross_traffic_clearance_factor) ───────
# That check is a LAST-RESORT footprint backstop against a vehicle sitting
# physically in this one's path from a lane it is not following — it is NOT
# a car-following model, and must not be sized like one.
#
# It originally reused FOLLOWING_HARD_STOP_GAP_M (5 m) and
# FOLLOWING_SLOWDOWN_ZONE_M (30 m). At an intersection, a vehicle correctly
# stopped behind its own stop line on the crossing street sits well inside
# a 30 m forward cone of a vehicle approaching on the perpendicular street,
# so that vehicle braked to a stop ON GREEN for traffic that was not in its
# way and had no right of way. Each newly stopped vehicle then became the
# same obstacle for the next approach, and the block spread: a measured
# 25-vehicle run (no pedestrians, on the ORIGINAL map — this predates every
# change in this pass) decayed from 8.6 m/s to 0.28 m/s with 24 of 25
# vehicles stopped and 21 reporting a hard following stop, almost all of
# them on a green signal with a clear lane ahead.
#
# Sized here as what it actually is: engage only when another vehicle's
# footprint is genuinely close to this one's, leaving normal spacing to
# _following_speed_factor (same lane) and _turn_clearance_factor (vehicles
# mid-turn). The condition it was added to fix was a few centimetres of
# real overlap, which 1 m still catches with margin.
# ── Crossing conflicts ─────────────────────────────────────────────────
# A fully predictive swept-path check between every pair of vehicles was
# implemented here and then removed: it was correct in principle but made
# the network measurably worse (collisions 2 -> 6, average speed 5.19 ->
# 3.60 m/s, deadlock arbitrations 6 -> 67 over the same 180 s run),
# because braking for every predicted closest approach created far more
# mutual holds than it prevented conflicts. Crossing conflicts are handled
# instead by keeping vehicles out of an occupied junction in the first
# place — see _intersection_entry_factor, which is where the two real
# collisions it was written for actually originated.
# Radius (m) within which another vehicle is close enough to matter to a
# creep-safety prediction. Beyond it a creep of a few centimetres per tick
# provably cannot reach.
PREDICTIVE_RANGE_M      = 30.0

CROSS_TRAFFIC_HARD_STOP_GAP_M  = 1.0
CROSS_TRAFFIC_SLOWDOWN_ZONE_M  = 6.0

# ── Turning self-clearance (see _turning_self_clearance_factor) ─────────
# The mirror of the above, for a vehicle mid-turn checking its OWN swept
# footprint against everything nearby, in every direction. It too reused
# the same-lane following distances, which is far more damaging here
# because there is no forward-cone gate: while turning, ANY vehicle within
# 30 m in ANY direction ramped the turning vehicle down, and any footprint
# within 5 m stopped it dead. Inside a junction with queues on the other
# arms that condition is essentially always true, so turns did not
# complete — and a vehicle stuck mid-arc keeps its turn_arc set, which in
# turn hard-stops everything behind it through _turn_clearance_factor. The
# two checks then hold each other still: measured on the ORIGINAL map with
# 25 vehicles and no pedestrians, 9 vehicles stopped by this factor and 11
# by the other, average speed decaying to 0.28 m/s with 24 of 25 stopped.
#
# Sized as the near-contact backstop it is meant to be. A turning vehicle
# still stops well before touching anything (the collision threshold is a
# 0 m footprint gap), it simply no longer refuses to move because another
# vehicle is queued 4 m away in a lane it is not entering.
TURN_SELF_HARD_STOP_GAP_M = 1.5
TURN_SELF_SLOWDOWN_ZONE_M = 8.0

# Real-footprint clearance a vehicle MID-TURN-ARC must keep from a
# pedestrian, and the zone over which it eases off.
#
# The vehicle-vs-vehicle version of this check (TURN_SELF_* above) exists
# because a turn arc is a fixed geometric curve that sweeps SIDEWAYS
# relative to the turning vehicle's own swinging heading, so no
# forward-cone test describes where that vehicle is about to be. Every
# word of that applies just as much to a pedestrian standing at the
# corner, and nothing was checking it: _pedestrian_in_lane_factor is a
# forward-cone test against the vehicle's own LANE corridor, which is
# precisely the shape a turning vehicle is leaving.
#
# This is the guard for AFTER a turn is committed: a pedestrian who walks
# into the arc while the vehicle is already on it. It is NOT what closes a
# vehicle committing a turn on top of someone -- a committed turn moves
# the vehicle onto its curve in one step, so no speed factor can act in
# time; that case is refused at commit by _turn_arc_is_clear (see
# TURN_ARC_PEDESTRIAN_CLEARANCE_M). This factor alone was measured to
# leave that traced collision unchanged. Kept because the post-commit gap
# it covers is real and the matrix shows it costs no stalls.
#
# Held slightly tighter than TURN_SELF_HARD_STOP_GAP_M's 1.5 m because a
# pedestrian is a point-plus-radius rather than a 4.5 m body, and a
# junction corner is somewhere pedestrians legitimately stand: braking a
# turn to a full stop for anyone within 1.5 m of the corner would hold
# turning traffic far more often than safety requires.
TURN_PEDESTRIAN_HARD_STOP_GAP_M = 0.8
TURN_PEDESTRIAN_SLOWDOWN_ZONE_M = 4.0

# ── Intersection progression / deadlock arbitration ────────────────────
# The clearance checks above (following, turn, turn-self, cross-traffic)
# are all SYMMETRIC pure-geometry holds: each answers "is someone too
# close to me right now", and none of them answers "and which of us has
# the right of way". When two vehicles are each inside the other's
# hard-stop gap, both correctly return 0.0 -- and then neither ever moves,
# because the only thing that would clear either one's blocker is the
# other one moving first. That is a genuine deadlock, not congestion, and
# no amount of retuning the gap magnitudes removes it (two prior passes
# tried; see the sizing notes above). It needs arbitration.
#
# Measured on the real boot configuration (22 vehicles / 20 pedestrians,
# unseeded) before this layer existed: vehicle_0001 <-> vehicle_0013 held
# each other via cross-traffic clearance at a 1.0 m gap each way, and
# vehicle_0002 <-> vehicle_0010 held each other mid-turn-arc at 5.0 m,
# both permanently -- 95 s and still frozen at end of run, with four more
# vehicles queued behind them. Fleet-average speed stayed above 4 m/s the
# whole time, which is why the average-based soak assertions never saw it.

# Seconds a vehicle may sit at ~zero speed before the progression layer
# considers its hold a deadlock candidate rather than ordinary queueing.
# Comfortably longer than a normal red phase's worth of queue-shuffling,
# so genuine traffic-light waiting is never arbitrated.
DEADLOCK_STALL_TRIGGER_S = 4.0

# Speed factor granted to the ONE vehicle per deadlock group that wins
# arbitration. A creep, not a release: it is enough to separate two
# footprints over a second or two, and slow enough that the loser of the
# arbitration (which keeps holding at 0.0) is never driven into.
DEADLOCK_CREEP_FACTOR = 0.18

# Arbitration offers this LADDER of creep speeds, largest first, and grants
# the largest one _creep_is_safe accepts.
#
# A single take-it-or-leave-it speed is what left the tightest wedges
# unresolved. Measured at 50 vehicles / seed 1234: four vehicles met inside
# intersection_mid_n on conflicting paths --
#
#     vehicle_0045 -> vehicle_0037 -> vehicle_0009 -> vehicle_0023 -> vehicle_0045
#
# -- a genuine four-vehicle wait-for cycle, gaps about 1.0 m all round.
# Arbitration found the group every tick for 117 s and reported
# "winner: null" every time, because 0.18 of base speed carries a vehicle
# roughly 3.8 m over the DEADLOCK_CREEP_HORIZON_S lookahead and that
# closes a 1.0 m gap, so every candidate was correctly refused.
#
# The ladder does not relax the safety test in any way -- every rung is
# validated by the same _creep_is_safe against real footprints over the
# same horizon. It only stops the engine from insisting that a vehicle
# which can safely move 40 cm must instead move nothing at all. Inching
# out of a blocked junction is what actually happens on a road, and at the
# bottom rung a vehicle covers about 0.4 m/s, which unwinds a junction
# wedge over ten to twenty seconds.
DEADLOCK_CREEP_LADDER = (0.18, 0.09, 0.045, 0.025)

# Contact margin (m) the creep check protects. A grant is refused if
# creeping would bring the winner's real footprint closer than this to the
# blocker it is creeping past AND would reduce the gap -- i.e. arbitration
# breaks ties in right of way, but never drives a vehicle into another.
#
# This is deliberately NOT a static "only creep if already this far apart"
# threshold. That was tried first and it fails on exactly the case that
# matters: two vehicles wedged mutually at a 0.348 m gap were refused a
# grant by a 0.35 m floor and stayed deadlocked for the entire run. The
# whole point of arbitration is to resolve vehicles that are ALREADY too
# close, so the question can only be "does moving make it worse?", which
# is answered by predicting the pose one tick ahead (see _creep_is_safe).
DEADLOCK_CONTACT_MARGIN_M = 0.15

# Maximum seconds a single arbitration claim may stay held (see
# Vehicle.creep_claim). A claim normally releases as soon as the conflict
# that caused it clears; this is only a backstop so a claim can never
# become a permanent free pass through the junction.
DEADLOCK_CLAIM_MAX_S = 12.0

# Seconds of creep motion _creep_is_safe simulates ahead before allowing a
# grant. A ONE-TICK lookahead is not enough and gets the answer backwards
# for the case that matters most: two vehicles wedged on crossing paths
# inside a junction are resolved by one of them driving THROUGH and away,
# and the first few centimetres of that manoeuvre reduce the gap slightly
# before it opens up. Judged one tick at a time, the only safe-looking
# action is never to move, which is precisely the deadlock. Judged over
# the whole manoeuvre, driving through is both safe and correct.
DEADLOCK_CREEP_HORIZON_S = 1.5
DEADLOCK_CREEP_HORIZON_STEPS = 12

# ── Intersection occupancy ("do not block the box") ────────────────────
# Arbitration alone is not enough. It unwedges vehicles that are ALREADY
# geometrically interlocked inside a junction, and at 22 vehicles that
# still left twelve of them in wait-for cycles after three minutes,
# because a creep of a few cm/s cannot separate two vehicles that entered
# a junction on conflicting paths and met in the middle. The interlock has
# to be prevented rather than repaired: a vehicle does not enter the
# junction box until the box is actually clear for it.
#
# Radius (m) around an intersection's own position treated as its junction
# box. Sized to this map's crossing geometry: large enough to contain the
# whole conflict area two crossing lanes share, small enough that a
# straight-through vehicle at 8-11 m/s is inside it for well under a
# second and the gate costs nothing in throughput.
INTERSECTION_ZONE_RADIUS_M = 10.0

# Distance (m) before its stop line at which a vehicle starts consulting
# the gate. This MUST be comfortably larger than
# INTERSECTION_ZONE_RADIUS_M: a vehicle is exempt from the gate once it is
# itself inside the box (it has to be able to leave), so if the gating
# window did not start outside the box, every vehicle would already be an
# occupant by the time it first consulted the gate and the gate would
# never fire for anyone. Measured with lookahead 10 m against a 12 m
# radius: the gate held nobody at all. The window is the band between the
# two, so keep several metres of it.
INTERSECTION_ENTRY_LOOKAHEAD_M = 18.0

# Backstop: if the box's current occupant has itself been stalled this
# long, the gate stops holding traffic out. Without this a single stuck
# occupant would become a new, permanent blocker for every approach --
# trading one deadlock for a worse one. Releasing the gate does NOT make
# entry unsafe: every geometric clearance check still applies to the
# entering vehicle, this only stops the gate itself from being the thing
# that holds it.
#
# It is, however, how a jam becomes a CYCLE: with the backstop firing on
# every approach at once, all four arms of a junction release into a box
# that is already blocked and meet in the middle. That is why the exit-room
# rule below exists -- a vehicle that has nowhere to go on the far side is
# held whatever the backstop says, so releasing the occupancy hold can no
# longer fill the box.
INTERSECTION_GATE_MAX_HOLD_S = 6.0

# Room (m) that must exist on the far side of a junction, beyond the box
# itself and beyond this vehicle's own length, before it may enter.
#
# This is the standard yellow-box rule -- do not enter a junction unless
# you can clear it -- and it is the same rule _crossing_entry_factor
# applies to pedestrian crossings, for the same reason. Without it the
# occupancy gate alone cannot prevent gridlock: occupancy says "is anyone
# in the box", which stops being useful the moment the backstop releases,
# whereas this asks "will I still be in the box afterwards", which is the
# question that actually determines whether a wedge forms.
INTERSECTION_EXIT_CLEARANCE_M = 3.0

# EMERGENCY VEHICLES ONLY: the exit-room rule above counts a stationary
# vehicle as an exit blocker only if its footprint is actually IN the exit
# corridor -- within the emergency vehicle's half-width plus
# TURN_ARC_SWEEP_CLEARANCE_M of the outgoing lane's centreline at the
# landing pose.
#
# Measured (2026-09-26, tools/ev_exit_block_trace.py, seeds 7 / 11 / 1234,
# 40 v / 20 p): the ambulance was held 6.02 s at intersection_main on all
# three seeds by a car standing at its OWN red stop line on lane_main_ns_1,
# the opposing lane of the exit road -- 5.0 m to the side of the landing
# pose, in its own lane, and red BECAUSE of the ambulance's preemption. The
# rectangle gap was 2.95 m against the 3.0 m clearance: lane centrelines
# are 5.0 m apart, so two 1.9 m cars sit 3.1 m apart (never a blocker) but
# the 2.2 m ambulance sits 2.95 m from the car beside its landing point.
# The hold always ran to the 6.0 s emergency backstop, and the ambulance
# then turned past the same, unmoved car -- the real commit checks never
# considered it an obstacle. Filtering by corridor removes exactly that
# case; a vehicle genuinely in the exit lane still holds the ambulance, and
# the backstop, occupancy branch, signal and commit checks are unchanged.
EMERGENCY_EXIT_CORRIDOR_ONLY = True

# EVA extension to the emergency vehicle's EXIT lane: vehicles standing or
# driving on the lane an emergency vehicle is about to turn onto, downstream
# of the junction, are treated like vehicles in front of it on its own lane
# -- not slowed by EVA -- so they clear the corridor at their normal pace
# instead of at EVA_YIELD_FACTOR. Only while the emergency vehicle is within
# EMERGENCY_PREEMPT_RANGE_M of that junction's stop line. See the eva_factor
# note in update() for why vehicles in front are not slowed at all.
EVA_EXIT_CORRIDOR_EXEMPT = True

# NOTE ON HOW SPEED FACTORS COMBINE.
#
# Each factor answers "how fast may this vehicle go, given this one
# constraint" -- a red light ahead, a vehicle in the way, a pedestrian on
# the crossing. Constraints like that combine by MINIMUM: the binding one
# wins. They were combined by PRODUCT instead, which is wrong in both
# directions and caused two separate defects.
#
# Too slow: several mild simultaneous slowdowns compounded into a
# functional freeze with no single cause. Measured 0.0107 (signal) alone
# driving a vehicle to 9.6e-05 m/s, and a four-way combination reaching
# 5e-08 m/s -- stopped in every observable sense, yet no factor was 0.0
# and no blocker existed to clear.
#
# Too fast: patching that with a floor on the product then overrode
# genuine near-stops. A vehicle on the shallow end of the cross-traffic
# ramp (factor ~0.02, i.e. "creep, you are nearly touching") was floored
# back up to 0.05 of free-flow and kept closing the gap -- it drove into a
# stationary vehicle crossing its path at 7.09 m/s. Both collisions in a
# 22-vehicle run came from exactly that.
#
# Taking the minimum fixes both without a magic number: a hard 0.0 still
# means stop, a shallow ramp value is respected exactly as the check that
# produced it intended, and independent mild slowdowns no longer multiply
# into a stop that nothing asked for.

# Progress invariant (see _record_progress_diagnostics). A vehicle at
# ~zero speed for longer than this WITHOUT any legitimate blocker --
# no red signal, no vehicle ahead, no pedestrian, no ICA conflict, no
# cross traffic, no emergency yield -- is a simulation defect, not a
# traffic condition. Surfaced in metrics so it is testable.
PROGRESS_INVARIANT_MAX_STALL_S = 12.0

# ============================================================
# SPAWN SPEED (Phase 14)
# ============================================================
# Free-flow spawn speed is now derived from the lane/road's own posted
# speed_limit (km/h, already loaded from data/maps/keskustori.json but
# previously never read anywhere) instead of a flat, road-length-blind
# 0.015-0.045 fraction/s range. On this map's longest through-roads
# (~900-1100 m) that old range put ordinary spawned cars at up to ~50 m/s
# (180 km/h) on 40-50 km/h posted streets — a genuine realism/safety
# defect, not a detection false positive: several confirmed footprint
# collisions in a 300s/24-vehicle soak trace turned out to be an
# unrealistically fast vehicle (car or emergency, both drew from the same
# range) arriving at an intersection faster than ICA's TTC window or a
# turning vehicle's clearance time could react to.
#
# Ordinary traffic free-flows at a fraction of the posted limit (real
# drivers rarely sit exactly on the limit); emergency vehicles run
# responding get a modest allowance above it, reflecting real
# lights-and-siren priority driving.
SPAWN_SPEED_LIMIT_FRACTION_RANGE            = (0.75, 1.0)
SPAWN_SPEED_LIMIT_FRACTION_RANGE_EMERGENCY  = (0.9, 1.2)
DEFAULT_SPEED_LIMIT_KMH = 40.0

# ============================================================
# TURN GEOMETRY CONFIGURATION
# ============================================================

# Length (m), measured along the outgoing lane, over which a left/right
# turn's rendered position sweeps through a curved arc instead of
# snapping onto the new road's straight line. Purely a rendered/broadcast
# world-position overlay — see Vehicle.turn_arc and
# SimulationEngine._resolve_vehicle_pose.
# Sharpest turn (degrees away from straight on) that counts as a real
# left/right movement at a junction. Anything beyond this is a U-turn and
# is never offered as a movement.
#
# Turn classification used the CROSS product alone to label a candidate
# outgoing lane 'left' or 'right'. Cross product is a sine: it cannot tell
# a 10-degree turn from a 170-degree one, and for a lane running almost
# exactly back the way the vehicle came it is small but POSITIVE -- so a
# U-turn was classified as a perfectly ordinary left turn and offered as a
# movement. The existing U-turn guard only excluded the incoming lane's own
# road, which misses the case that actually occurs on this map: two
# COLLINEAR but separately-named roads (Kauppakatu and Eteläkaari) meeting
# at a junction, where the oncoming lane belongs to a different road id.
#
# The result was vehicles routed head-on into oncoming traffic. Measured:
# vehicle_0016 on lane_kauppa_1 and vehicle_0020 on lane_etelakaari_1,
# 5.6 m apart, headings 170 degrees opposed, lateral offset 0.20 m -- nose
# to nose on the same line. Neither could move, because every forward
# manoeuvre closes a head-on gap to zero; the deadlock arbitration
# correctly refused to creep either of them into the other, and they and
# the queue behind them stayed frozen for the rest of the run. This is
# the root cause of the long intersection stalls, and it is a ROUTING
# defect -- no amount of intersection or following logic can drive two
# vehicles out of a head-on standoff that should never have been created.
MAX_TURN_ANGLE_DEG = 100.0


TURN_ARC_DISTANCE_M = 12.0

# How far short of its stop line a vehicle whose turn was refused, on a lane
# with no straight-on movement, is held (see _hold_refused_turn). Small:
# it only has to put the line back AHEAD of the vehicle so the next tick
# retries the turn rather than driving on.
REFUSED_TURN_HOLD_M = 0.05

# ... but for at most this long (continuous refusal on the same lane). A
# turn that stays refused -- its landing or arc permanently occupied -- must
# not become a permanent hold of its own: measured on seed 2024 (70 v /
# 40 p) with an unbounded hold, vehicle_0029 was refused ~5 times a second
# for 20+ s at intersection_mid_n and its queue stalled 431 s. After this
# the pre-existing fallback applies again (the vehicle carries on along its
# lane), exactly as the gate backstops bound every other hold.
REFUSED_TURN_MAX_HOLD_S = 10.0

# Rendered length (m, along the new lane) of a dead-end U-turn's arc. A
# 180-degree turn across a 5 m lane offset needs a little more room than a
# 90-degree one to read as a turn rather than a slide.
UTURN_ARC_DISTANCE_M = 10.0
# Lane distance a dead-end U-turn's arc spans on the new lane (see
# _assign_uturn_arc, 2026-10-16).
UTURN_ARC_LANE_SPAN_M = 2.0

# How long (s) a vehicle may sit STATIONARY part-way through a turn arc
# before the arc is dropped.
#
# A turn arc normally clears itself when the vehicle reaches its end. A
# vehicle that stops mid-arc therefore keeps it indefinitely -- a state
# that could not occur before the arc-sampling bug was fixed, because
# validating an arc used to delete it immediately. With arcs live, a
# vehicle halted mid-turn has a footprint lying diagonally across the
# junction and keeps THREE clearance rules engaged (_turn_clearance_factor
# for everyone behind it, _turning_self_clearance_factor for itself,
# _turning_pedestrian_clearance_factor), which can lock a group of
# vehicles against each other.
#
# Measured at 120 vehicles / 60 pedestrians / 180 s, seed 1234: a
# four-vehicle cycle (vehicle_0008 <-> vehicle_0096 <-> vehicle_0094, plus
# vehicle_0091 queued behind) stalled 94.0 s and was still stalled at the
# end of the run, two of them stopped mid-arc. Deadlock arbitration had
# already granted each of them creep and could not resolve it. Reverting
# EITHER this pass's arc fix or its yellow-commit fix removed the stall
# (31.3 s and 37.8 s respectively, nothing stuck), so it is an interaction
# between the two.
#
# Dropping the arc returns that one vehicle to exactly the pre-fix
# behaviour -- straight-line rendering from its lane, no turn-clearance
# gating -- so this cannot be worse than the state the engine was in
# before. 8 s is longer than any ordinary hold at a junction (the longest
# signal-caused stop measured on this map is under 30 s, but those are not
# mid-arc) and short enough to clear a lock well inside a phase cycle.
TURN_ARC_STALL_RELEASE_S = 8.0

# Arc-stall recovery without teleports (2026-10-22). Dropping a started arc
# moved the body from its arc pose to its lane pose in one tick: 5.9-17.3 m,
# 15-16 times per seed per 620 s (docs/PASS_2026_10_16.md open item 2), and
# for 23 of 32 releases measured (seeds 1234 / 42, tools/arc_release_census.py)
# the vehicle was waiting for a PEDESTRIAN, so the jump carried it past that
# pedestrian. Now (_arc_stall_recover): a pedestrian hold is waited out on
# the arc (it clears by itself; _pedestrian_yield_recovery_factor and the
# pedestrian's own stalemate escape apply as before); the arc is dropped only
# when the body would move at most TURN_ARC_RELEASE_MAX_JUMP_M; otherwise
# the vehicle may creep on ALONG ITS OWN ARC past a stationary vehicle that
# every pose over its next ARC_OPENING_STEPS_M keeps at least
# ARC_STALL_CREEP_MIN_GAP_M from (the emergency vehicle's existing turn-creep
# rule, see EMERGENCY_TURN_CREEP_MIN_GAP_M), at no more than
# ARC_STALL_CREEP_FACTOR of free speed; failing that it holds.
TURN_ARC_RELEASE_MAX_JUMP_M = 1.9
ARC_STALL_CREEP_MIN_GAP_M = 0.4
ARC_STALL_CREEP_FACTOR = 0.18
ARC_OPENING_STEPS_M = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
# When it cannot creep on -- typically a mutual lock in the box: its arc
# swings towards a straight-through vehicle 0.3-0.5 m away, and that vehicle
# is held by it (seeds 7 / 1234, 2026-10-22: 265-272 s, everything behind
# them queued, once the teleport was gone) -- it backs up ALONG ITS ARC at
# ARC_STALL_REVERSE_MPS while that opens the gap to the vehicle holding it,
# until the gap is ARC_STALL_REVERSE_TARGET_GAP_M (clear of
# TURN_SELF_HARD_STOP_GAP_M, so the other can move). Each step is checked
# over the next ARC_STALL_REVERSE_PROBE_M of the reverse path: no other
# vehicle closer than ARC_STALL_REVERSE_MIN_GAP_M (or its current gap, if
# already closer -- never closing), no pedestrian closer than
# ARC_STALL_REVERSE_PED_GAP_M, and nothing moving within
# ARC_STALL_REVERSE_MOVING_ZONE_M. Back at the start of its arc it is
# rolled back onto its incoming lane (_rollback_unstarted_turn), as before.
ARC_STALL_REVERSE_MPS = 0.8
ARC_STALL_REVERSE_TARGET_GAP_M = 2.5
ARC_STALL_REVERSE_MIN_GAP_M = 1.0
ARC_STALL_REVERSE_PED_GAP_M = 1.5
ARC_STALL_REVERSE_MOVING_ZONE_M = 6.0
ARC_STALL_REVERSE_PROBE_M = (0.5, 1.0)
# A pedestrian hold mid-arc is waited out, but not indefinitely: a turning
# body lying across a crowded corner can be what keeps the pedestrians from
# moving on (seed 2024, 2026-10-22: 115 s on the arc with pedestrians 0.29 m
# away, Aleksanterinkatu gridlocked behind it). After this long it backs up
# along its arc the same way, here while that opens the gap to the
# pedestrians holding it.
ARC_STALL_PED_REVERSE_AFTER_S = 20.0
# Last resort, kept because the engine has no continuous way out of one
# arrangement: a committed turn whose body lies across a footway corner, and
# a SIDEWALK pedestrian whose next step that body blocks. The pedestrian
# never walks round a vehicle (only CROSSING pedestrians have a stalemate
# escape), backing up along the arc opens the gap too slowly to free them,
# and a vehicle cannot reverse along its incoming lane (tests/
# test_intersection_progression.py, 25 v / 25 p seed 1234: vehicle_0007 held
# 113.9 s by ped_0017 at 0.30 m). After this long stuck on a started arc the
# pre-existing release (drop the arc, landing checked against every vehicle
# and pedestrian) applies -- a counted jump, 3.75x later than the 8 s it
# used to fire at.
TURN_ARC_LAST_RESORT_RELEASE_S = 30.0

# ============================================================
# DRIVING REALISM (2026-10-16): turn speed, indicators, lateral manoeuvres,
# emergency corridor. See src/vehicle_kinematics.py and docs/PASS_2026_10_16.md
# ============================================================

# ── Turn speed ───────────────────────────────────────────────────────────────
# Speed through a turn is set by the arc's own curvature: v = sqrt(a_lat/k_max)
# (k_max sampled along the Bezier), bounded below so a vehicle never crawls a
# wide turn and above so it never takes a corner at straight-line speed. Right
# turns (the tight, kerb-side corner under right-hand traffic) come out
# slower than left turns by geometry, not by a per-direction constant.
TURN_LATERAL_ACCEL_MPS2 = 2.0          # comfortable urban cornering
EMERGENCY_TURN_LATERAL_ACCEL_MPS2 = 3.0
TURN_MIN_SPEED_MPS = 3.0
TURN_MAX_SPEED_MPS = 9.0
UTURN_SPEED_MPS = 2.5
# Deceleration used to plan the slow-down before a turn / a dead-end U-turn.
TURN_APPROACH_DECEL_MPS2 = 1.8

# ── Indicators ───────────────────────────────────────────────────────────────
# Turn signal is switched on this far (the larger of a distance and a time at
# the current speed) before the stop line of a junction the vehicle will turn
# at, held through the arc and cancelled the tick the arc completes.
INDICATOR_TURN_LEAD_M = 30.0
INDICATOR_TURN_LEAD_S = 4.0
# Before a lateral manoeuvre the indicator runs this long with NO lateral
# movement (signal, then move), and stays on until the vehicle is settled.
INDICATOR_PRE_MANEUVER_S = 1.0
EMERGENCY_INDICATOR_PRE_MANEUVER_S = 0.4
# Blink cadence the renderer uses (UN R48: 90 +/- 30 flashes per minute).
INDICATOR_BLINK_HZ = 1.5

# ── Lateral manoeuvres ───────────────────────────────────────────────────────
# Offsets are metres to the RIGHT of the direction of travel (canvas frame,
# z down: right normal = (-sin h, cos h)); right-hand traffic, so + is
# towards the near-side kerb and - towards the centre line.
#
# Carriageway: every lane of the authoritative map is 3.5 m wide with its
# centreline 2.5 m from the road centreline (data/maps/keskustori.json), so a
# lane spans 0.75-4.25 m from the centre and the kerb is 1.75 m right of the
# lane centreline.
LANE_KERB_MARGIN_M = 0.15              # body-to-kerb clearance when pulled over
# The path never turns more than this away from the lane direction during a
# lateral move -- a car cannot move sideways without moving forwards.
LATERAL_MAX_YAW_DEG = 18.0
LATERAL_MAX_YAW_RAD = math.radians(LATERAL_MAX_YAW_DEG)
LATERAL_MIN_DURATION_S = 2.0
LATERAL_MAX_DURATION_S = 4.0
# Minimum lateral body-to-body clearance for an emergency vehicle to pass a
# vehicle in its own lane, and for any lateral manoeuvre's target strip.
PASS_LATERAL_CLEARANCE_M = 0.5
# Nothing is ever pulled aside inside this distance of a junction centre
# (the box and its turning paths) -- beyond INTERSECTION_ZONE_RADIUS_M.
PULL_ASIDE_JUNCTION_CLEARANCE_M = 12.0
# Path predictions (pedestrian rules, entry gate) move a laterally offset
# vehicle's projected path from its current offset to its target over this
# distance -- the lateral move happens over a few metres of travel.
LATERAL_BLEND_M = 10.0

# ── Emergency corridor ───────────────────────────────────────────────────────
# A vehicle on the emergency vehicle's own lane, ahead of it, starts clearing
# a corridor when the emergency vehicle is this close behind (centre to
# centre along the lane). 120 m is ~8.5 s at 50 km/h: early enough to be
# seen and useful, not so early that a whole avenue stops.
EMERGENCY_CORRIDOR_RANGE_M = 120.0
# Oncoming traffic on the same road pulls towards its own kerb inside this
# distance of an approaching emergency vehicle.
EMERGENCY_ONCOMING_PULL_RANGE_M = 80.0
# While pulling aside a yielding vehicle drives no faster than this, and once
# pulled over it brakes to a stop at this rate.
YIELD_PULL_SPEED_MPS = 6.0
YIELD_STOP_DECEL_MPS2 = 2.5
# A yielding vehicle in a stationary queue may creep this close to the
# vehicle ahead (bumper to bumper) to make the forward room its lateral move
# needs -- instead of the ordinary FOLLOWING_HARD_STOP_GAP_M -- and this close
# to its stop line instead of SIGNAL_FRONT_BUMPER_GAP_M.
YIELD_CREEP_SPEED_MPS = 1.5
YIELD_CREEP_MIN_GAP_M = 1.8
YIELD_CREEP_STOP_LINE_GAP_M = 1.0
# How far ahead (along its lane) the emergency vehicle plans its corridor
# offset, and how far beyond that it projects oncoming traffic per second of
# lookahead.
EMERGENCY_CORRIDOR_LOOKAHEAD_M = 45.0
EMERGENCY_CORRIDOR_ONCOMING_S = 3.0
# Furthest the emergency vehicle's centre moves towards the centre line
# (lane-centre offset). 2.6 m puts its centre 0.1 m over the road centreline:
# straddling the line, the way a real ambulance threads a two-lane corridor.
EMERGENCY_CORRIDOR_MAX_INWARD_M = 2.6
# Lateral dynamics of the emergency vehicle's corridor offset (a smooth
# second-order tracker, so a re-plan never steps the lateral velocity).
EMERGENCY_LATERAL_ACCEL_MPS2 = 1.2
EMERGENCY_LATERAL_SPEED_MPS = 1.4
# Stationary corridor preparation (2026-10-22). The corridor shift is a path
# over forward distance, so an emergency vehicle that is HELD (a crossing
# gate, a queue) cannot shift at all -- and while it has not shifted, the
# car pulled over for it is not passable, which is what holds it (seed 2024:
# 12.17 s before a zebra, docs/PASS_2026_10_16.md open item 1). Below this
# speed, and only into a corridor target the planner has bounded, with the
# whole swept strip clear and the body off every crossing band and out of
# every junction, the shift progresses with time instead: at most this
# lateral speed, ramped at EMERGENCY_LATERAL_ACCEL_MPS2, while any yaw the
# body has is straightened at EMERGENCY_STATIONARY_YAW_RATE_DPS.
EMERGENCY_STATIONARY_PREP_SPEED_MPS = 0.5
EMERGENCY_STATIONARY_LATERAL_MPS = 0.8
EMERGENCY_STATIONARY_YAW_RATE_DPS = 20.0
# The vehicle passed counts as cleared once the emergency vehicle's rear is
# this far ahead of its front.
EMERGENCY_PASSED_MARGIN_M = 6.0
# Yield state ends at the latest after this long (bounded hold -- a yield
# must never become a permanent blocker) or when no EVA has been held for
# EMERGENCY_YIELD_LOSS_S.
EMERGENCY_YIELD_MAX_S = 45.0
EMERGENCY_YIELD_LOSS_S = 1.0
# Emergency preemption is requested once the vehicle's free-speed ETA to the
# stop line is inside this lead -- long enough for minimum green (7 s) +
# yellow (4 s) + all-red (2.5 s) to run out before it arrives -- capped at
# EMERGENCY_PREEMPT_ROUTE_RANGE_M.
EMERGENCY_PREEMPT_LEAD_S = 13.5
# An emergency vehicle part-way into a turn from the corridor may creep on
# past a car beside it if its own swept path keeps at least this much
# body-to-body clearance (see _turning_self_clearance_factor).
EMERGENCY_TURN_CREEP_MIN_GAP_M = 0.4
# A turning vehicle approaching its stop line holds short of it while another
# vehicle's committed arc at the same junction crosses its own turn (see
# _turn_entry_yield_factor): looked for this far ahead, held at most this long.
TURN_ENTRY_YIELD_LOOKAHEAD_M = 25.0
TURN_ENTRY_YIELD_MAX_HOLD_S = 8.0
EMERGENCY_TURN_PASS_FACTOR = 0.25
# Furthest out the ETA rule may ask for preemption: the EVA broadcast range,
# i.e. the junction hears the ambulance.
EMERGENCY_PREEMPT_ETA_MAX_RANGE_M = EVA_RANGE_M

# ── Multiple emergency vehicles (2026-11-10) ─────────────────────────────
# Arbitration constants live in src/emergency_arbiter.py; these are the
# engine-side geometry it asks about.
from .emergency_arbiter import (EV_ARB_GRANT_M, EV_ARB_GRANT_MARGIN_M,  # noqa: E402
                                EV_ARB_ZONE_M)
# Points sampled along a movement through a junction, and the centre-path
# separation below which two emergency movements need the same space: two
# ambulance half-widths (2 x 1.1 m) plus TURN_ARC_SWEEP_CLEARANCE_M. Opposing
# straight lanes are 5.0 m apart on this map, so they never conflict; a left
# turn across the opposing straight, or two movements onto one lane, do.
EV_ARB_PATH_SAMPLES = 24
EV_ARB_CONFLICT_CLEARANCE_M = 2.8
# An ordinary vehicle's exit-room hold no longer names a STATIONARY emergency
# vehicle that stands beside, not in, its exit corridor (the same lateral
# test EMERGENCY_EXIT_CORRIDOR_ONLY applies the other way round). Measured
# before: a 2.2 m ambulance waiting at the opposite approach stands 2.95 m
# from a car's landing pose -- inside INTERSECTION_EXIT_CLEARANCE_M (3.0 m)
# without being in its way -- so with an ambulance on each of two opposite
# approaches each one's queue head was held by the OTHER ambulance: a circular
# wait the gate (excluded from deadlock arbitration) never broke. 165 s,
# `mixed_queues`, tools/multi_ev_census.py.
EMERGENCY_BLOCKER_BESIDE_EXIT_IGNORED = True
# A vehicle that has pulled over for an emergency vehicle behind it, at the
# head of a GREEN approach within this distance of its stop line, drives on
# through the junction when the emergency vehicle cannot get past it -- it
# was stopping on a green to let through a vehicle that had no room to pass,
# and both waited on each other (measured: `mixed_queues`, the NS2 ambulance
# behind a car pulled over at its green stop line, 140 s).
EMERGENCY_YIELD_ADVANCE_M = 25.0
# An emergency vehicle's sideways motion (its corridor offset, and the body
# angle that comes with it) is held for the tick when it would bring its body
# within this distance of another vehicle and close the gap further. The
# planner's bounds were the only lateral protection while MOVING, and they do
# not see the rear swing of a yawed body or a deadlock creep: measured,
# `mixed_queues`, an ambulance under a creep grant swept its rear 0.6 m into a
# car pulled over beside it, and another cut back to its lane centre into the
# car stopped behind it (2 collisions; the baseline had the first kind too).
EMERGENCY_LATERAL_CONTACT_MARGIN_M = 0.3

# ============================================================
# METRICS CONFIGURATION (see SimulationEngine.get_metrics)
# ============================================================

# A vehicle at or below this speed (m/s) counts as "stopped" for the
# vehicles.stopped metric. Reuses ICA_MIN_SPEED_MPS, the same walking-pace
# threshold conflict detection already treats as "effectively stopped",
# so the two concepts stay consistent instead of introducing a second,
# slightly different magic number.
STOPPED_SPEED_THRESHOLD_MPS = ICA_MIN_SPEED_MPS

# Rolling window (seconds of SIMULATION time, not wall-clock) used to
# compute v2x.messages_per_second in get_metrics(). Messages are recorded
# once per get_state() call — the single place in this codebase where
# BSM/SPAT/MAP/EVA/ICA messages actually get generated (see get_state()'s
# bookkeeping at the end of that method).
MSG_METRICS_WINDOW_S = 5.0

# No transmission-delay or packet-loss model exists in this simulation:
# get_state() builds every message and hands it back synchronously in the
# same call that generates it (see the Phase 12 class docstring note on
# ICA for the same point). average_latency_ms is reported as this
# documented assumption rather than a fabricated/random value.
ASSUMED_LATENCY_MS = 0.0

# ============================================================
# PEDESTRIAN CONFIGURATION (Phase 13)
# ============================================================

# Average adult walking pace (m/s) on a sidewalk, and while inside a
# crosswalk (slightly brisker — real pedestrians hurry a little crossing
# live traffic).
PEDESTRIAN_WALK_SPEED_MPS  = 1.35
PEDESTRIAN_CROSS_SPEED_MPS = 1.15

# A pedestrian only evaluates whether to use an upcoming crosswalk once it
# is this close (m) to it — avoids re-deciding every tick while still
# metres away, and avoids ever deciding a crossing "behind" it. A few
# strides out, which is where a real person decides, rather than the single
# step the previous 2.5 m allowed.
PEDESTRIAN_APPROACH_TOL_M = 5.0

# Having decided to cross, a pedestrian walks on to the crossing's own kerb
# point and only then waits. It used to switch to WAITING on the spot, up
# to PEDESTRIAN_APPROACH_TOL_M short of the kerb, and later jump the rest
# of the way when CROSSING began. Where a junction corner puts the side
# street's mouth inside those 5 m that meant WAITING inside a live lane:
# measured at 40 vehicles / seed 1234, a pedestrian stood at (755.0, 193.5)
# in lane_puutarha_2, 5 m short of crosswalk_far_east_ew's kerb at x=750,
# for ~45 s of a 180 s run (and likewise in lane_torikatu_2 at
# crosswalk_mid_e_ns). Arrival within this distance of the kerb counts.
PEDESTRIAN_KERB_ARRIVAL_TOL_M = 0.5

# Chance a pedestrian, upon reaching a crosswalk on its route, actually
# commits to crossing rather than continuing along the same sidewalk.
#
# Raised from 0.55: at that value, with crossings only at junctions, a
# measured 12-pedestrian population spent almost all of its time in the
# SIDEWALK state (live /api/metrics read 0 crossing, 0 waiting), so the
# whole crossing sequence — the thing this simulation is meant to
# demonstrate — was rarely visible. Someone walking a city block toward a
# marked crossing usually uses it; 0.8 reflects that while still leaving
# some pedestrians continuing along the pavement.
PEDESTRIAN_CROSS_PROBABILITY = 0.8

# ── Where pedestrians appear ────────────────────────────────────────────
# Spawning is biased in two ways, both to make the pedestrian network's
# real behaviour observable rather than theoretical:
#
#   1. Toward crossings — a pedestrian is placed on the approach to a real
#      crossing, walking toward it, instead of at a uniformly random point
#      on a random sidewalk (from which it might walk away from every
#      crossing for a minute before reaching one).
#   2. Toward the town centre — foot traffic in a real downtown clusters
#      around the main square, and it is also where the default camera
#      looks, so the crossing behaviour is visible without hunting for it.
#
# Neither bias changes what pedestrians DO once placed; both only change
# where they start.
PEDESTRIAN_SPAWN_APPROACH_RANGE_M = (8.0, 40.0)
PEDESTRIAN_SPAWN_CENTRE_BIAS_M = 260.0
# Fraction of pedestrians placed on a crossing approach; the rest are
# scattered along the sidewalk network as before, so the pavements are not
# populated exclusively by people about to cross.
PEDESTRIAN_SPAWN_AT_CROSSING_FRACTION = 0.75

# Clearance (m) a candidate pedestrian spawn point must have from the edge
# of every vehicle lane corridor before it is accepted.
#
# The spawn guard used to check only "is a vehicle standing here right
# now", which is not the same question at all: with no car happening to
# occupy that stretch, a pedestrian was placed in the middle of a live
# traffic lane and stayed there. Confirmed as the mechanism behind
# pedestrians appearing on roads in AI-generated scenarios -- the AI never
# supplied a coordinate (it cannot; see src/ai/schemas.py), the geometry
# was chosen here and never validated against the lane network.
PEDESTRIAN_SPAWN_LANE_CLEARANCE_M = 1.0

# How many candidate points to try before giving up on a spawn. A rejected
# candidate is retried elsewhere; exhausting every retry is REPORTED (see
# SimulationEngine.spawn_rejections) rather than resolved by placing the
# pedestrian somewhere invalid anyway.
PEDESTRIAN_SPAWN_MAX_ATTEMPTS = 24

# Sampling step (m) used to precompute, per sidewalk, which stretches of
# it lie inside a vehicle lane corridor (see _sidewalk_road_mask). Built
# once and cached, because the test is needed per pedestrian per tick and
# a live point-vs-every-lane scan at 60 Hz is far too slow for that.
SIDEWALK_MASK_SAMPLE_M = 1.0

# Distance (m) from a real crossing point or a junction centre within
# which a sidewalk stretch is EXEMPT from the "this stretch is
# carriageway" mask.
#
# A crosswalk is by definition where a footway meets the road, and a
# junction corner is where a footway crosses the side street, so the raw
# mask flags both. Without an exemption the rule that keeps pedestrians
# out of the carriageway also turned them around just short of every
# crossing and no pedestrian ever reached WAITING at all — the lifecycle
# test caught exactly that. Measured on this map, four of the five masked
# stretches on sidewalk_main_ns_a sit within 6.7 m of an intersection
# centre (junction corners, legitimate kerb) and one is 90 m from any
# junction (a genuine mid-block run through a carriageway, where turning
# around IS the right behaviour). The exemption is keyed to that real
# geometry rather than to a blanket distance.
SIDEWALK_MASK_CROSSING_EXEMPTION_M = 14.0

# Real footprint clearance (m) a vehicle must have from EVERY other
# vehicle at the point it lands after a turn, regardless of which lane
# that other vehicle is on.
#
# The pre-existing landing check compared lane FRACTIONS on the outgoing
# lane only, so it was blind to a vehicle sitting on a physically adjacent
# but different lane. Traced as the origin of the last remaining permanent
# deadlock: a vehicle turned onto lane_etelakaari_1 and landed 0.988 m
# from a vehicle already stopped on lane_kauppa_1, just inside the 1.0 m
# cross-traffic hard-stop gap. From there each held the other, no forward
# creep could separate them (every candidate manoeuvre closed the gap
# further), and a four-vehicle queue built up behind -- 163 s and still
# frozen. Landing clear of everything physically nearby stops that wedge
# from ever forming.
MIN_TURN_LANDING_FOOTPRINT_GAP_M = 2.5

# How many points along a candidate turn arc are checked against other
# vehicles before the turn is committed, and the footprint clearance each
# must have.
#
# Checking only the LANDING point is not enough, and checking it was the
# cause of the last remaining collision. A turning vehicle does not jump to
# its landing point: it sweeps the Bezier arc between the stop line and
# that point (see the turn-arc geometry below), and _resolve_vehicle_pose
# puts it on that curve for the whole traversal. Traced tick by tick, a
# vehicle passed a stationary vehicle at a safe 0.89 m lateral clearance,
# committed a turn, and in the next single tick its resolved position moved
# 2.5 m and its footprint gap went 0.89 -> 0.00: the arc swept through a
# vehicle the landing check never looked at, because the landing point
# itself was clear.
TURN_ARC_SWEEP_SAMPLES = 6

# Gap acceptance for a turn across straight-through traffic (see
# _through_traffic_paths): a through vehicle's path is projected for the
# turning vehicle's arc time plus this margin; vehicles slower than
# THROUGH_TRAFFIC_MIN_SPEED_MPS are treated as standing (tested where they
# are), and the turning vehicle's arc time uses at least
# THROUGH_TRAFFIC_MIN_TURN_SPEED_MPS.
THROUGH_TRAFFIC_MARGIN_S = 1.0
THROUGH_TRAFFIC_MIN_SPEED_MPS = 0.5
THROUGH_TRAFFIC_MIN_TURN_SPEED_MPS = 3.0
TURN_ARC_SWEEP_CLEARANCE_M = 0.6

# The same swept-arc clearance, measured against a PEDESTRIAN's body
# (its centre gap less PEDESTRIAN_RADIUS_M), so the rule is the same
# body-to-body distance the vehicle case uses.
#
# The sweep check above was validating the arc against other vehicles and
# nothing else, which left the turn commit blind to anybody standing at
# the corner it swings through. A committed turn does not ease into its
# arc: _try_intersection_transition moves the vehicle onto the curve in
# one step, so the vehicle's resolved position can jump several metres in
# a single tick, and no amount of slowing down afterwards can undo
# arriving on top of someone.
#
# Measured, before this existed (seed 20240917, 50 vehicles / 30
# pedestrians, dt=0.05): vehicle_0017 committed a turn from lane_aleks_2
# onto lane_satama_1 and its resolved position moved 11.6 m in one tick,
# from (343.3, 477.5) to (331.8, 476.1), landing 0.188 m from ped_0004 --
# which was standing on the footway at (332.3, 473.5), on
# sidewalk_aleksanterinkatu_b, crossing the mouth of Satamakatu exactly as
# the junction exemption in _sidewalk_step_blocked permits it to. The
# vehicle-only landing check (MIN_TURN_LANDING_FOOTPRINT_GAP_M) and the
# vehicle-only arc sweep both passed, because neither was looking at
# pedestrians.
#
# A driver who cannot complete a turn without hitting someone waits at the
# line, which is what the surrounding rollback already does -- this just
# tells it that pedestrians count as someone.
TURN_ARC_PEDESTRIAN_CLEARANCE_M = 0.6

# ── Network capacity ───────────────────────────────────────────────────
# Metres of lane the network must provide per vehicle before it is
# considered saturated. Below this the map physically cannot hold the
# traffic and gridlock is arithmetic, not a bug in the driving model.
#
# This ceiling exists because nothing previously enforced one. Scenario
# application ADDED to the existing population instead of setting it, and
# the preset-scenario endpoint never cleared at all, so repeatedly using
# the scenario controls (exactly what an evaluator does) walked the
# simulation up to 106 vehicles on a 16-road map and left every one of
# them stationary. That state is unrecoverable by any amount of
# intersection logic, and it is what "traffic never recovers" actually
# looked like.
LANE_METRES_PER_VEHICLE = 55.0
MIN_NETWORK_VEHICLE_CAPACITY = 8

# Radius (m) around a named location within which "near <place>" spawning
# is concentrated. A scenario that names a junction should visibly happen
# AT that junction -- `location` was previously resolved against the map
# and then used only to aim the emergency vehicle, so "spawn 10
# pedestrians near the central intersection" scattered all ten across the
# whole 1100 x 1180 m network and looked like nothing had happened.
LOCATION_FOCUS_RADIUS_M = 160.0

# An unsignalized crosswalk (no traffic_signal_id) has no phase to wait
# for — a pedestrian just pauses this long (a quick look both ways) before
# stepping out.
PEDESTRIAN_UNSIGNALIZED_WAIT_S = 1.5

# Safety cap: a pedestrian waiting at a signalized crossing this long
# crosses regardless of phase, so a pedestrian can never be stuck forever
# if signal timing/geometry ever puts its crossing group in an unusual
# state. Comfortably longer than any phase cycle on this map (<=45s).
PEDESTRIAN_MAX_WAIT_S = 60.0

# ── Pedestrian crossing-entry safety gate ─────────────────────────────
# A pedestrian never steps off the kerb on a signal colour alone. Before
# entering, it projects every vehicle forward along its own heading at its
# own current speed, walks its own footprint out along the crossing line at
# PEDESTRIAN_CROSS_SPEED_MPS, and refuses to start if the two come within
# PEDESTRIAN_ENTRY_SAFETY_GAP_M of each other at any point inside the
# lookahead -- i.e. a predicted time-to-conflict, not a snapshot.
#
# This is what makes a PERMISSIVE crossing safe. The static
# "is a vehicle standing on the kerb point right now" check it supplements
# cannot see a car that is 20 m away and arriving at 8 m/s, which is the
# only interesting case: at 1.15 m/s a pedestrian is inside the traffic
# lane for several seconds after it commits, and every one of those
# seconds has to be clear at the moment it decides, not just the first.
#
# Sized from the geometry it has to cover: the widest crossing on this map
# is ~13 m, which takes ~11 s at PEDESTRIAN_CROSS_SPEED_MPS, but a
# vehicle's own yield logic takes over well before that (a vehicle brakes
# for a pedestrian already in its lane/crossing). What this must rule out
# is entering in FRONT of something that cannot stop in time, so the
# lookahead covers the approach of a vehicle at the map's 50 km/h limit
# over the first, most exposed part of the crossing.
PEDESTRIAN_ENTRY_LOOKAHEAD_S = 4.0
PEDESTRIAN_ENTRY_SAMPLES = 8
PEDESTRIAN_ENTRY_SAFETY_GAP_M = 1.0

# A CROSSING pedestrian has no equivalent phase to wait out -- it's
# already committed, mid-road. If its next step is blocked by a vehicle
# footprint (_point_blocked_by_vehicle) for this long, cross_progress has
# stalled well beyond any ordinary "a car is still finishing driving
# through" wait (a full crosswalk width normally clears in ~2-4s at
# PEDESTRIAN_CROSS_SPEED_MPS), which only happens when the blocking
# vehicle is itself sitting fully stopped, yielding to THIS pedestrian's
# own presence in its lane/crosswalk (_pedestrian_in_lane_factor /
# _pedestrian_speed_factor) -- a mutual stalemate where both sides are
# individually "correct" and neither has an independent reason to move.
# See _point_blocked_by_vehicle_relaxed for the safe way out.
PEDESTRIAN_CROSS_STALL_S = 8.0





# Recovery-mode clearance (m, footprint edge to pedestrian CENTER, same
# convention as NEAR_MISS_GAP_M/_point_blocked_by_vehicle) used only once
# PEDESTRIAN_CROSS_STALL_S has elapsed, and only against a vehicle
# confirmed stationary (speed == 0 as of the pre-tick snapshot) rather
# than NEAR_MISS_GAP_M's full 1.0 m caution buffer. Real people do inch
# past a fully stopped, already-yielding car rather than wait forever
# beside it. Kept comfortably above PEDESTRIAN_RADIUS_M (0.3 m) -- the
# actual collision test in _update_collision_metrics is a raw footprint
# gap of PEDESTRIAN_RADIUS_M, i.e. 0.3 m -- so this can never itself
# register as a collision, only ever a "near miss" (expected: the
# pedestrian is deliberately passing close to a car).
PEDESTRIAN_CROSS_RECOVERY_GAP_M = 0.5

# A vehicle at/below this fractional (position-per-second) speed is
# treated as fully stationary for CROSSING-recovery purposes. Exactly
# 0.0 whenever any hard-stop factor (following/signal/ICA/pedestrian) is
# active -- see update()'s vehicle.speed = base_speed * factor product --
# so this only exists to avoid a brittle exact-float-equality test.
VEHICLE_STATIONARY_SPEED_EPS = 1e-6

# ── Acceleration smoothing (visual realism, one-directional) ────────────
#
# The safety model decides a target speed every tick as
# `base_speed * combined_factor`, and that target was previously assigned
# to the vehicle directly. Correct, but it makes every speed change a step:
# a vehicle released by a green light reaches full speed in one 16.7 ms
# tick, which looks like teleporting rather than pulling away.
#
# This limits how fast a vehicle may GAIN speed. It deliberately does NOT
# limit how fast it may LOSE speed, and that asymmetry is the whole safety
# argument:
#
#   * Every braking decision the frozen safety model makes still takes
#     effect in full, on the same tick it was made. Nothing that stops a
#     vehicle is softened, delayed or averaged.
#   * The smoothed speed is always <= the commanded speed, so a vehicle
#     covers no more ground in a tick than the unsmoothed model allowed.
#     Every gap, stop line, crossing clearance and footprint separation the
#     verified model guarantees is therefore still guaranteed — the vehicle
#     is, at worst, further back than the safety model required.
#   * Safety decisions themselves are unaffected: they are taken from
#     `base_speed * factor` (the command), not from the smoothed result —
#     see the deadlock/stall predicates, which test the commanded factor.
#
# 2.6 m/s^2 is ordinary urban pull-away (0 -> 50 km/h in ~5.3 s). At 60 Hz
# a standing vehicle exceeds VEHICLE_STATIONARY_SPEED_EPS on its first
# smoothed tick, so stall and deadlock detection see it start moving at
# exactly the tick it was released, as before.
VEHICLE_MAX_ACCEL_MPS2 = 2.6

# ── Braking profile (2026-11-16) ─────────────────────────────────────────
#
# MEASURED before this block existed (tools/kinematics_census.py, seed 7,
# 70 vehicles / 40 pedestrians, 120 s): 21 % of braking episodes peaked above
# 9 m/s^2 (beyond what a road tyre can do), the single worst tick was
# 747 m/s^2 (12.5 m/s to rest in one 16.7 ms tick), and the median stop
# spent 6.0 s crawling below 1 m/s on its way down.
#
# Both come from the SHAPE of the old speed ramps, not from when they stop
# a vehicle. Every rule that brings a vehicle to rest at a point -- a red
# light, the car in front, a pedestrian on the zebra, a held junction --
# commanded `free speed x (gap - stop_gap) / zone`: proportional to the
# distance left. A proportional ramp brakes hardest at its onset (v0^2/zone:
# 4.4 m/s^2 at 11 m/s for the 27.5 m signal ramp, more for the short ones)
# and then approaches its stop point exponentially, never arriving. And
# because it scales FREE speed, a vehicle already slow sees no ramp at all
# until the last metre or two.
#
# _stop_room_factor replaces that shape, and only the shape:
#
#   * with enough room, the allowed speed is the constant-deceleration
#     envelope sqrt(2 a room) at SERVICE_BRAKE_DECEL_MPS2 -- an ordinary
#     service stop that ends when the room does;
#   * a vehicle already above that envelope (the light has just changed, a
#     pedestrian has just stepped out) brakes at exactly the constant rate
#     that brings it to rest in the room it has, v^2 / (2 room), instead of
#     dropping onto the envelope in one tick;
#   * if that rate would exceed FULL_BRAKE_DECEL_MPS2 the vehicle cannot
#     physically stop in the room. The command is then the envelope at
#     FULL_BRAKE_DECEL_MPS2, applied at once, exactly as every braking
#     command always has been -- the one remaining unphysical case, kept
#     because the alternative is to let the vehicle travel into the thing it
#     is stopping for. It is counted (brake_overrides).
#
# What does NOT change: where each rule brings a vehicle to rest (the same
# stop gap, to STOP_ROOM_GUARD_M), that a decrease in the commanded speed is
# applied in full on the tick it is made (_accel_limited_speed still only
# limits increases), and every hard stop-line / landing / footprint check.
# The command is never softer than the room requires.
#
# 2.5 m/s^2: comfortable service braking (AASHTO's 3.4 m/s^2 is the design
# value for an unexpected stop; drivers approaching a signal they can see
# use 2-3). 8.0 m/s^2: full braking on dry asphalt.
SERVICE_BRAKE_DECEL_MPS2 = 2.5
FULL_BRAKE_DECEL_MPS2 = 8.0
# The envelope is aimed this far short of the stop point, so that the last
# envelope's last float-sized step cannot carry the vehicle past it. The
# command is also capped at room / tick, so the final tick lands the vehicle
# on its stop point at under 0.09 m/s (60 Hz) rather than snapping it there.
STOP_ROOM_GUARD_M = 0.0005
# Time headway kept behind a MOVING leader, on top of the standstill gap
# (FOLLOWING_HARD_STOP_GAP_M): desired gap = standstill gap + headway x own
# speed. 1.7 s is inside the 1.5-2.0 s observed in urban car-following, and
# is the headway at which a follower at this map's free speeds reaches a
# junction's entry gate just as its leader leaves the box (28 m centre to
# centre at 11 m/s), so a platoon on green is not stopped at every junction.
FOLLOWING_TIME_HEADWAY_S = 1.7
# A vehicle looks this much further than its own service-stop distance for a
# junction it would be held at (_gate_approach_factor).
GATE_APPROACH_MARGIN_M = 3.0
# The vehicle that entered a junction from this vehicle's own lane just ahead
# of it does not hold it at the entry gate while moving at least this fast
# (_gate_occupants).
GATE_PLATOON_MIN_SPEED_MPS = 2.0
# A vehicle about to turn looks for straight-through traffic it must give
# way to from this far short of its line (front bumper): a service stop from
# the fastest corner speed (TURN_MAX_SPEED_MPS) with room to spare.
TURN_ENTRY_THROUGH_LOOKAHEAD_M = 18.0
# Speed at which a vehicle whose turn was just refused rolls back up to its
# line to try again.
REFUSED_TURN_RETRY_MPS = 0.15
# Below this speed, with its front bumper still short of the line, a vehicle
# meeting a yellow is standing, not approaching: it does not commit.
YELLOW_STANDING_SPEED_MPS = 0.5
# A vehicle that must give way with its nose already past its waiting point
# comes to rest with its centre at least this far short of the line.
TURN_YIELD_LATE_MARGIN_M = 0.3
# Bumper-to-bumper gap a vehicle stops at behind a stationary leader on its
# own lane: FOLLOWING_HARD_STOP_GAP_M, as it always nominally was.
#
# But no queue ever actually stood at it. MEASURED (tools/brake_profile.py
# `queue`, before this pass): a car stopped 5.0 m behind one waiting at a red
# light, and 4 s later the deadlock arbitration, which counted any stationary
# leader as a stalled blocker, granted it a creep; it rolled forward in four
# steps to 0.56 m from the bumper ahead. Every red-light queue ended that
# way, inside the engine's own near-miss distance (1.0 m), which is where the
# "normal following" near-misses of the 2026-10-23 census came from. The
# arbitration no longer treats a queue as a deadlock (_resolve_deadlocks), so
# the gap a queue is told to keep is now the gap it keeps.
#
# 5 m is roomier than a real queue (2-2.5 m). A 2.5 m gap was tried in this
# pass and withdrawn: a queued car pulling aside for an ambulance needs
# forward room to move sideways (_plan_pull_aside: 3.75 m of travel for
# 0.65 m at LATERAL_MAX_YAW_DEG), and at 2.5 m it had 0.7 m. Measured
# (multi_ev_census `dispatch_traffic`, seed 42): a car reached only 0.38 m
# aside and the fourth ambulance stood beside it for the rest of the run.
# Tried a second time with partial pull-asides refused outright: the same
# scene still lost its fourth ambulance, and the tighter queues bought
# nothing (stress run, 120 vehicles: 85 standstills over 30 s against 81).
QUEUE_STANDSTILL_GAP_M = FOLLOWING_HARD_STOP_GAP_M
# Front bumper to the near edge of a crossing's band when held by the
# crossing entry gate: the resting point of a vehicle yielding to a pedestrian
# there (PED_VEHICLE_STOP_DISTANCE_M to the crossing's centreline, less the
# band's half depth), so both stop in the same place.
CROSSING_GATE_STOP_GAP_M = 4.0
# Braking rate at which a vehicle comes down to an ICA yield speed. Firmer
# than a service stop: the conflict it answers is at most ICA_MAX_TTC_S away.
ICA_YIELD_DECEL_MPS2 = 3.5

# The vehicle-side mirror of PEDESTRIAN_CROSS_STALL_S: how long (s) the
# pedestrian-yield factor (_pedestrian_speed_factor /
# _pedestrian_in_lane_factor) must hold a vehicle at a hard 0.0,
# continuously, before _pedestrian_yield_recovery_factor allows a slow
# creep. PED_VEHICLE_STOP_DISTANCE_M (6 m) is sized for a vehicle that's
# still MOVING and needs real stopping distance -- a vehicle that has
# already come to a complete stop needs none of that margin to stay
# safely stopped, only a much smaller real clearance to creep forward
# from rest. At sustained rush_hour pedestrian density a busy crosswalk
# can keep the hard-stop factor at 0.0 nearly continuously (a new
# pedestrian arrives before the last one clears), which without this
# holds the vehicle -- and everything queued behind it on the same lane
# -- stopped indefinitely: confirmed via soak trace as genuine
# network-wide gridlock (average speed monotonically to 0.0 m/s), not
# just one local queue. Comfortably longer than PEDESTRIAN_CROSS_STALL_S
# so an ordinary crossing (even one that needed its own stall recovery)
# still resolves first, on the pedestrian side, before this ever engages.
VEHICLE_PEDESTRIAN_STALL_S = 15.0

# Once VEHICLE_PEDESTRIAN_STALL_S is reached, the creep speed allowed:
# a small fraction of the vehicle's own base speed, re-verified safe
# every tick (see _pedestrian_yield_recovery_factor) -- never a jump to
# normal speed.
VEHICLE_PEDESTRIAN_CREEP_FACTOR = 0.1

# Required real clearance (m, raw footprint-edge-to-pedestrian-CENTER gap,
# same convention as NEAR_MISS_GAP_M) to every pedestrian, in any state,
# before a stalled vehicle is allowed to creep. Slightly more generous
# than PEDESTRIAN_CROSS_RECOVERY_GAP_M's 0.5 m (the pedestrian-side fix
# already guarantees a stalled pedestrian never gets closer than that to
# the very vehicle blocking it -- see its docstring -- so this only ever
# needs a small margin above that, not several metres: a vehicle stalled
# this way is jammed right at a busy crosswalk, where pedestrians are, by
# definition, nearby almost continuously -- a multi-metre requirement
# would simply never be satisfied and this would never engage). Still
# comfortably above the actual collision boundary (PEDESTRIAN_RADIUS_M,
# 0.3 m real gap after accounting for the pedestrian's own radius).
# Re-evaluated fresh every tick against every real pedestrian position,
# so it can never approve creeping toward one that's actually close, and
# drops back to a hard 0.0 the instant one is.
VEHICLE_PEDESTRIAN_CREEP_GAP_M = 0.6

# Clearance (m) a vehicle must have from a pedestrian who is ACTIVELY
# CROSSING before the stall-recovery creep above may engage.
#
# VEHICLE_PEDESTRIAN_CREEP_GAP_M (0.6 m) is a contact-avoidance bound, not
# a socially or physically sensible distance to start rolling toward
# someone who is in the road in front of you. Measured: a vehicle that had
# been held 15 s began creeping at 1.01 m/s while a pedestrian stood 0.68 m
# ahead of it, 84% of the way across the crossing -- the pedestrian could
# then neither continue (a moving vehicle just ahead) nor retreat (the same
# vehicle behind it), and the pair held each other for the rest of the run.
#
# A pedestrian already on the crossing needs about a second to finish it,
# so waiting that second costs nothing. The creep still engages normally
# for pedestrians merely WAITING at the kerb, which is the sustained
# gridlock it was actually written for.
VEHICLE_CROSSING_PEDESTRIAN_CREEP_GAP_M = 3.0

# ============================================================
# CROSSING CLEARANCE  ("do not enter a crossing you cannot clear")
# ============================================================
# The failure this exists to prevent, reproduced at 50 vehicles /
# 25 pedestrians / seed 1234 and traced to exact geometry:
#
#   crosswalk_midblock_07 spans (400, 473.5)-(400, 486.5) across
#   Aleksanterinkatu. vehicle_0003 (westbound, lane_aleks_2) came to rest
#   at x = 402.46 -- front bumper at x = 400.21, i.e. standing ON the
#   painted band. ped_0004 stepped onto the crossing, reached z = 475.57
#   and found a 0.21 m gap to that vehicle's body: impassable. It stalled,
#   retreated to the kerb, waited, re-entered, stalled again -- forever.
#   The vehicle could not move either: _pedestrian_in_lane_factor and
#   _pedestrian_speed_factor both held it at 0.0 for the pedestrian, and
#   _pedestrian_yield_recovery_factor's creep is (correctly) withheld while
#   a CROSSING pedestrian is within VEHICLE_CROSSING_PEDESTRIAN_CREEP_GAP_M.
#   vehicle_0042 and vehicle_0033 on the opposite lane were in turn held by
#   the pedestrian, and vehicle_0009 was queued behind vehicle_0003.
#   Measured: 254 s of unbroken vehicle stall, 296 s of unbroken pedestrian
#   stall, in a 300 s run.
#
# Two rules, matching the two sides of that geometry:
#
#   PREVENTION (_crossing_entry_factor) -- a vehicle approaching a crossing
#   it has not yet entered is held at the near edge unless the road beyond
#   the far edge has room for its whole body. This is the standard
#   "do not block the box" rule applied to pedestrian crossings.
#
#   CURE (_crossing_escape_factor) -- a vehicle whose footprint is
#   nevertheless standing on the band clears it, at a creep, once its own
#   swept path is verified free of pedestrians. Standing on a zebra is
#   never the correct resting state, so this is the natural behaviour, not
#   an override of one.

# Half-depth (m) of the painted crossing band, measured along the road from
# the crossing's centreline. Matches CROSSING_DEPTH_M / 2 in
# static/js/rendering/layers/crosswalk-renderer.js, so the band a vehicle
# is required to keep clear is exactly the band drawn on the road.
CROSSING_BAND_HALF_DEPTH_M = 2.0

# How far ahead (m, front bumper to the band's near edge) the entry gate
# looks. Beyond this the vehicle has room to stop normally anyway.
CROSSING_ENTRY_LOOKAHEAD_M = 20.0

# Longitudinal room (m) required BEYOND the far edge of the band, on top of
# the vehicle's own length, before it may enter. One car length of slack:
# enough that the vehicle ends up genuinely clear rather than resting with
# its bumper on the paint.
CROSSING_EXIT_CLEARANCE_M = 2.5

# How far down the return lane a vehicle turning round at a dead end may
# look for a clear slot, and at what resolution. A vehicle that reaches the
# end of one of this map's spur streets must turn round onto the opposite
# lane; if only the single point at the start of that lane is ever tried, it
# waits for exactly that point to empty and can be held indefinitely (with
# everything behind it queued). The range is about four car lengths, i.e.
# the stretch a driver can actually see and reach after the manoeuvre.
UTURN_SLOT_SEARCH_RANGE_M = 24.0
UTURN_SLOT_SEARCH_STEP_M = 3.0

# Backstop (s) on an entry hold, mirroring INTERSECTION_GATE_MAX_HOLD_S:
# a gate that could hold forever would simply relocate the deadlock to the
# approach. Longer than the intersection gate's because a crossing can
# legitimately stay blocked for a whole pedestrian phase.
CROSSING_GATE_MAX_HOLD_S = 12.0

# How long (s) a vehicle's footprint may rest on the band before the escape
# creep engages. Short: unlike VEHICLE_PEDESTRIAN_STALL_S (which arbitrates
# an ordinary, legitimate yield) there is no correct reason to sit here.
CROSSING_ESCAPE_DWELL_S = 2.0

# Creep speed (fraction of base speed) granted to clear the band.
CROSSING_ESCAPE_CREEP_FACTOR = 0.12

# Required clearance (m) from every pedestrian to the vehicle's own
# forward-SWEPT footprint -- the rectangle it will occupy between here and
# fully clear of the band -- before that creep is granted. This is a real
# body-edge-to-pedestrian-centre gap (_point_rect_gap, the same math
# _update_collision_metrics uses), not a lane-corridor test: in the traced
# case the pedestrian was 1.93 m off the lane centreline, inside the 2.05 m
# lane corridor that _pedestrian_in_lane_factor tests, but 0.98 m clear of
# the vehicle's actual 1.9 m-wide body -- so driving forward genuinely
# could not touch it. Re-checked against live positions every tick, so a
# pedestrian that steps into the swept path drops this back to a hard stop.
CROSSING_ESCAPE_SWEPT_GAP_M = 0.6

# How strongly vehicle spawning is drawn toward the downtown core the map
# nominates in metadata.default_view (the view the application opens on).
#
# This map is 1110 x 1180 m with 10.8 lane-km of road, and the default view
# frames a 460 m-wide block around Keskustori. Spawning uniformly over 23
# spawn points that are mostly 300-660 m out from that square put, measured
# on the live server, ZERO vehicles inside the opening viewport -- the
# application opened on an empty city and the honest reading of "I have to
# zoom too far to see the vehicles" was that there were none there to see.
#
# A real downtown is denser at its centre and thins toward the edges, so the
# weighting reproduces something true rather than crowding the camera: a
# spawn point's odds fall off as 1 / (1 + d / BIAS). Outlying streets still
# get traffic -- every point keeps a nonzero weight -- and the existing
# clearance scoring in _pick_spawn_point still spills outward whenever the
# central lanes are full. Same shape and rationale as
# PEDESTRIAN_SPAWN_CENTRE_BIAS_M, which already did this for pedestrians.
VEHICLE_SPAWN_CENTRE_BIAS_M = 260.0

# How often (s) the engine tops the population back up to the count the
# active scenario asked for.
#
# Spawning legitimately refuses when no point on the map is clear of every
# other vehicle (see spawn_agents / _spawn_one_pedestrian, which record the
# refusal rather than stacking agents). Nothing retried those refusals, so
# the population only ever ratcheted DOWN: measured on the live server as
# 22 vehicles / 20 pedestrians requested at boot decaying to 19 / 12, a city
# that quietly empties the longer it is left running. The target is the
# scenario's, so honouring it later is finishing the request, not inventing
# traffic; and each retry goes through exactly the same clearance checks, so
# a genuinely full map simply stays short and keeps reporting the shortfall.
POPULATION_TOPUP_INTERVAL_S = 2.0

# Most agents added per top-up pass, so a large shortfall (e.g. right after
# a 50-vehicle scenario starts against a briefly saturated network) refills
# over a few seconds instead of in one burst.
POPULATION_TOPUP_MAX_PER_PASS = 4

# Clearance (m) a pedestrian must keep from a CONFIRMED-STATIONARY vehicle
# while stepping OUT of a carriageway it is standing in.
#
# The escape rule was "the step must not reduce the gap to any vehicle",
# which is safe but, at some geometry, refuses the only way out. Measured at
# 50 vehicles / seed 1234: ped_0009 stood at fraction 0.0 of
# sidewalk_kauppakatu_b -- whose first 5 m lie inside Keskuskatu's
# carriageway -- 0.589 m from a stopped car's front corner. Walking on (the
# only direction, since 0.0 is the end of the polyline) took it briefly to
# 0.573 m as it rounded that corner, so the rule refused it; the vehicle in
# turn would not drive at a pedestrian in its lane. Neither could move for
# 107.6 s, and everything queued behind the vehicle stopped with it.
#
# Walking round the front of a STOPPED car at half a metre is what a person
# actually does, and it is safe here in a way a general relaxation would not
# be: the vehicle is confirmed stationary this tick, and the only reason it
# is stationary is this pedestrian -- it cannot start moving while the
# pedestrian is still in front of it. Against a MOVING vehicle the original
# never-reduce-the-gap rule still applies unchanged.
PEDESTRIAN_ROAD_ESCAPE_MIN_GAP_M = 0.45

# Pedestrian lifetime (s) before it despawns (only while safely on a
# sidewalk, never mid-crossing) and a fresh pedestrian spawns elsewhere —
# keeps population roughly steady while still exercising the full
# spawn/despawn lifecycle rather than a fixed, never-changing agent set.
PEDESTRIAN_MIN_LIFETIME_S = 90.0
PEDESTRIAN_MAX_LIFETIME_S = 220.0

# PVM — Pedestrian V2X Message (pedestrian -> nearby vehicles). Only
# generated for pedestrians actually relevant to traffic right now
# (WAITING to cross / CROSSING), mirroring EVA's "only emergency vehicles"
# scoping rather than every pedestrian broadcasting constantly.
PVM_RANGE_M = 60.0

# Vehicle response to a pedestrian at the next crosswalk on its own lane's
# road (see RoadNetwork.get_upcoming_crosswalk / _pedestrian_speed_factor).
PED_VEHICLE_SLOW_DISTANCE_M = 25.0   # start easing off this far from the crossing
PED_VEHICLE_STOP_DISTANCE_M = 6.0    # fully stopped by this distance
PED_APPROACH_CAUTION_FACTOR = 0.55   # speed while a pedestrian is waiting to cross (not yet in the road)

# ── Pedestrian hazard on the predicted path (K1, 2026-09-25) ────────────
#
# The three rules above answer "is someone where the MAP says pedestrians
# go?" (_pedestrian_speed_factor), "is someone straight ahead of my CURRENT
# heading?" (_pedestrian_in_lane_factor) and "is someone touching-close
# while I turn?" (_turning_pedestrian_clearance_factor). None of them asks
# "will the path I am about to drive run into someone?", and a turning
# vehicle is exactly where those differ. Measured before this rule
# (tools/diag_k1_underyields.py, 70 v / 40 p, 620 s, seeds 1234 and 7):
# every one of the 28 detector under-yields was a car mid-turn-arc at
# 6-11 m/s closing on a SIDEWALK pedestrian standing in the carriageway on
# the arc's continuation, with all three rules at 1.0 -- the in-lane
# corridor was pointing down the lane the car was leaving (pedestrian at a
# lateral offset of 7.5 m), and the turning rule only engages inside a 4 m
# body gap (the gap was 5.4-7.6 m).
#
# _pedestrian_hazard_factor projects the vehicle's footprint along the path
# it will actually drive (turn arc, then lane centreline -- the same path
# model the independent detector uses) and each pedestrian along its own
# motion, finds the first point where the footprint would come within
# PED_HAZARD_MARGIN_M of the pedestrian, and caps the vehicle's speed at
# what still lets it stop PED_HAZARD_STOP_BUFFER_M short of that point.
# Only vehicles whose predicted path conflicts are affected; a pedestrian
# beside the path, behind the vehicle, or walking clear of it changes
# nothing.
PED_HAZARD_HORIZON_S = 4.0         # >= the detector's 3.0 s, so the rule sees what it is judged on
PED_HAZARD_SAMPLE_M = 1.0          # path sample spacing (finer than the margin + buffer)
PED_HAZARD_MIN_LOOKAHEAD_M = 12.0  # a crawling vehicle still looks a car-length or two ahead
PED_HAZARD_MARGIN_M = 0.6          # footprint-to-body clearance counted as a conflict (detector: 0.5)
PED_HAZARD_CLOSING_EPS_M = 0.05    # the move must CLOSE on the pedestrian to count (see method)
PED_HAZARD_STOP_BUFFER_M = 1.5     # ordinary vehicle comes to rest this far short of the conflict
PED_HAZARD_DECEL_MPS2 = 3.0        # comfortable deceleration: slowing starts well before it must
PED_HAZARD_REACTION_S = SIGNAL_REACTION_TIME_S   # one reaction-time model for the project
PED_TRAJ_STEP_S = 0.25             # pedestrian trajectory resolution (0.35 m at walking pace)

# Emergency vehicles use the same geometry with a different policy -- see
# _emergency_pedestrian_factor. Priority is kept for as long as braking at
# the physical limit would still stop short; the vehicle slows only when
# that limit is about to be reached, and stops only when the pedestrian is
# on the immediate path.
EMERGENCY_PED_DECEL_MPS2 = SIGNAL_BRAKING_DECEL_MPS2   # the physical braking model
EMERGENCY_PED_STOP_BUFFER_M = 1.0

# Hazard kinds reported on /api/state and in the event ledger.
PED_HAZARD_CROSSING = 'PEDESTRIAN_CROSSING'
PED_HAZARD_CARRIAGEWAY = 'PEDESTRIAN_IN_CARRIAGEWAY'

# Emergency driving states (see _emergency_pedestrian_factor and update()).
EMERGENCY_PRIORITY = 'EMERGENCY_PRIORITY'   # nothing binding: full emergency speed
EMERGENCY_CAUTION = 'EMERGENCY_CAUTION'     # slowed by a genuine constraint
EMERGENCY_BLOCKED = 'EMERGENCY_BLOCKED'     # held (effectively) stationary by a hard constraint
# Commanded speed at or below which an emergency vehicle counts as BLOCKED.
# Not an exact 0.0: the signal and following ramps approach their stop
# points asymptotically (measured: 0.017 m/s after 8 s waiting at a red),
# and a vehicle standing at a red light is blocked in every sense that
# matters to the reader of this state.
EMERGENCY_BLOCKED_SPEED_MPS = 0.1

# ============================================================
# COLLISION / NEAR-MISS DETECTION (Phase 13; footprint-based, Phase 14)
# ============================================================
# Oriented-footprint based, debounced per ordered entity pair so a queue of
# vehicles sitting a few metres apart at a red light doesn't re-trigger a
# "near miss" every tick — see SimulationEngine._update_collision_metrics.
#
# Phase 14 fix: this used to be a flat centre-to-centre circle (5.0 m
# "near miss" radius for every vehicle pair). On this map EVERY road's two
# opposing-direction lane centrelines sit exactly 5.0 m apart (see
# data/maps/keskustori.json — 3.5 m lane width, 2.5 m centreline offset
# either side of the road's shared centreline), so any two vehicles simply
# passing each other in opposite lanes on ANY straight road sat exactly at
# that threshold and were flagged as a "near miss" on every single pass —
# a systemic false positive, not a real safety signal (confirmed via
# tests/test_pedestrians.py / manual soak trace: near-miss count scaled
# directly with opposite-lane traffic volume, not with actual close calls).
# A circle also can't distinguish "5 m ahead in the same lane" (normal
# following gap) from "5 m to the side in the opposite lane" (two full
# lanes' worth of clearance) — both used to count the same.
#
# Fix: model each vehicle as an oriented rectangle (length x width, real
# heading from _resolve_vehicle_pose/turn_arc) and each pedestrian as a
# small circle, then measure the gap between actual footprints (see
# _rect_rect_gap / _point_rect_gap) instead of between centre points. A
# vehicle passing in the adjacent opposite lane now measures its real
# ~3 m shoulder-to-shoulder clearance, not the stale 5.0 m centre gap.
VEHICLE_DIMENSIONS_M = {
    # type -> (length_m, width_m). Bracketed by this map's own lane width
    # (3.5 m) so a single lane-width vehicle still leaves plausible
    # shoulder clearance to the lane markings.
    'car':       (4.5, 1.9),
    'truck':     (8.0, 2.4),
    'bus':       (12.0, 2.6),
    'emergency': (6.0, 2.2),
}
DEFAULT_VEHICLE_DIMENSIONS_M = VEHICLE_DIMENSIONS_M['car']
PEDESTRIAN_RADIUS_M = 0.3

# Clearance (m) measured between footprint edges, not centres.
COLLISION_GAP_M  = 0.0   # footprints touching/overlapping
NEAR_MISS_GAP_M  = 1.0   # <1 m real clearance between footprints


class Pedestrian:
    """
    A single pedestrian agent walking the sidewalk/crosswalk network.

    Lifecycle: SIDEWALK -> (WAITING -> CROSSING -> SIDEWALK)* -> despawn.
    Position while SIDEWALK is a fraction 0..1 along `sidewalk_id`'s
    polyline (see RoadNetwork.get_sidewalk); while CROSSING it is
    cross_progress, a fraction 0..1 from cross_from to cross_to.
    """

    def __init__(self, id, sidewalk_id, position=0.0, walk_dir=1):
        self.id           = id
        self.sidewalk_id  = sidewalk_id
        self.position     = position
        self.walk_dir     = walk_dir       # +1 (toward t=1) or -1 (toward t=0)
        self.state        = 'SIDEWALK'     # SIDEWALK, WAITING, CROSSING
        self.crosswalk_id: str | None = None
        self.cross_from: list[float] | None = None
        self.cross_to: list[float] | None = None
        self.cross_progress = 0.0
        self.cross_stall_time = 0.0
        self.cross_squeezing = False
        self.cross_retreating = False
        self.wait_time    = 0.0
        self.age          = 0.0
        self.lifetime     = random.uniform(PEDESTRIAN_MIN_LIFETIME_S, PEDESTRIAN_MAX_LIFETIME_S)
        self._last_checked_crosswalk: str | None = None
        # The crossing this pedestrian has decided to use and the fraction
        # along its sidewalk where that crossing's kerb is. Set when the
        # decision is made (PEDESTRIAN_APPROACH_TOL_M out); the pedestrian
        # keeps walking and only becomes WAITING on arriving at the kerb.
        self.approach_crosswalk: str | None = None
        self.approach_kerb_t: float | None = None
        # Which way this pedestrian committed to walking to get out of a
        # carriageway it is standing in, and the stretch that decision
        # belongs to. Both cleared the moment it is back on footway.
        # See _update_pedestrians' road-escape branch for the two-tick
        # oscillation this exists to stop.
        self.road_escape_dir: float | None = None
        self.road_escape_interval: tuple[float, float] | None = None

    def __repr__(self):
        return f"Pedestrian({self.id}, sw={self.sidewalk_id}, pos={self.position:.2f}, state={self.state})"


# ============================================================
# EMERGENCY RESPONSE (mission model)
# ============================================================

# How far upstream of the target junction's stop line a dispatched emergency
# vehicle is placed. Far enough that an evaluator sees the whole sequence —
# approach, EVA broadcast, surrounding traffic yielding, signal preemption,
# pass-through — rather than the vehicle materialising on top of the
# junction. Comfortably beyond EVA_YIELD_RANGE_M is deliberately NOT the
# goal: it starts inside broadcast range so nearby vehicles react at once.
EMERGENCY_SPAWN_UPSTREAM_M = 240.0

# Radius (m) around the target junction inside which the emergency vehicle
# counts as having reached the scene.
EMERGENCY_ARRIVAL_RADIUS_M = 25.0

# Once it has arrived and then moved this far beyond the junction, the call
# is complete: the vehicle leaves the simulation and traffic returns to
# normal. Without an explicit end the EV would keep circulating and every
# vehicle it passed would keep yielding forever, so "normal traffic
# resumes" would never be observable.
EMERGENCY_CLEAR_DISTANCE_M = 130.0

# Hard ceiling (s of simulation time) on a single call, so a mission whose
# vehicle gets stuck in gridlock still ends rather than yielding the city
# indefinitely.
EMERGENCY_MAX_MISSION_S = 240.0

# Below this speed an ETA (distance / speed) is not reported: a vehicle
# held at a light for a few seconds would otherwise show an ETA of hours.
ETA_MIN_SPEED_MPS = 0.5

EMERGENCY_KIND_LABELS = {
    'ambulance': 'Ambulance',
    'fire':      'Fire engine',
    'police':    'Police unit',
}


class EmergencyMission:
    """
    One dispatched emergency call.

    Gives an emergency vehicle a REASON to be where it is: a target junction
    it is driving to, a lifecycle (RESPONDING -> AT_SCENE -> CLEARED) and a
    record of what actually happened, which is what makes the emergency
    behaviour demonstrable rather than "an ambulance drives around".
    """

    __slots__ = ("vehicle_id", "label", "kind", "target_id", "target_pos",
                 "dispatched_time", "state", "arrived_time", "cleared_time",
                 "closest_distance_m", "preempted_intersections",
                 "current_distance_m", "current_speed_mps", "eta_s",
                 "vehicles_yielding", "outcome", "last_progress_time",
                 "no_progress_s", "max_no_progress_s", "watchdog_trips",
                 "progress_ref_m")

    def __init__(self, vehicle_id, label, kind, target_id, target_pos, time):
        self.vehicle_id = vehicle_id
        self.label = label
        self.kind = kind
        self.target_id = target_id
        self.target_pos = list(target_pos)
        self.dispatched_time = time
        self.state = 'RESPONDING'
        self.arrived_time: float | None = None
        self.cleared_time: float | None = None
        self.closest_distance_m = float('inf')
        self.preempted_intersections = set()
        self.current_distance_m: float | None = None
        self.current_speed_mps: float | None = None
        self.eta_s: float | None = None
        self.vehicles_yielding = 0
        # How the mission ENDED, kept separate from `state` so that "the
        # mission is over" and "the mission succeeded" can never be read as
        # the same fact again.
        #
        # Before 2026-09-27 a mission that ran to the EMERGENCY_MAX_MISSION_S
        # ceiling without ever reaching its target was set to state
        # 'CLEARED', identical to one that arrived and left. The browser
        # acceptance check for the emergency response asserted "mission
        # cleared", so a non-arrival PASSED it -- which is how limitation 8
        # of the 2026-09-26 pass ("one unexplained live-server ambulance
        # non-arrival") came to be recorded as an unexplained oddity instead
        # of a reproducible routing defect.
        #
        #   'arrived'   reached the target, then cleared. The success case.
        #   'timeout'   the mission ceiling was hit having never arrived.
        #   'lost'      the vehicle left the simulation before arriving.
        self.outcome: str | None = None
        # Route-progress watchdog (see EMERGENCY_NO_PROGRESS_WARN_S). Progress
        # is measured as a NEW closest approach to the target, so creeping
        # forward in a queue that is not getting nearer does not count.
        self.last_progress_time = time
        self.no_progress_s = 0.0
        self.max_no_progress_s = 0.0
        self.watchdog_trips = 0
        # Distance to the target at the last recorded progress. See the
        # watchdog block in _update_emergency_missions for why this is not
        # the same thing as closest_distance_m.
        self.progress_ref_m = float('inf')

    def to_dict(self):
        return {
            "vehicle_id":       self.vehicle_id,
            "label":            self.label,
            "kind":             self.kind,
            "target_id":        self.target_id,
            "target_pos":       self.target_pos,
            "state":            self.state,
            "dispatched_time":  round(self.dispatched_time, 2),
            "arrived_time":     (round(self.arrived_time, 2)
                                 if self.arrived_time is not None else None),
            "cleared_time":     (round(self.cleared_time, 2)
                                 if self.cleared_time is not None else None),
            "closest_distance_m": (round(self.closest_distance_m, 1)
                                   if self.closest_distance_m != float('inf') else None),
            "preempted_intersections": sorted(self.preempted_intersections),
            # Live, measured this tick (see _update_emergency_missions).
            "current_distance_m": (round(self.current_distance_m, 1)
                                   if self.current_distance_m is not None else None),
            "current_speed_mps":  (round(self.current_speed_mps, 2)
                                   if self.current_speed_mps is not None else None),
            # An ESTIMATE, labelled as one on the wire: straight-line
            # distance to the target / current speed. Ignores route,
            # signals and traffic. None at scene or below
            # ETA_MIN_SPEED_MPS, where the division is meaningless.
            "eta_s":              (round(self.eta_s, 1)
                                   if self.eta_s is not None else None),
            "eta_method":         "straight-line distance / current speed (estimate)",
            # Vehicles whose EVA yield was attributed to THIS emergency
            # vehicle on the last tick -- from the causal ledger's own
            # attribution, not a range count.
            "vehicles_yielding":  self.vehicles_yielding,
            # See the `outcome` note in __init__: a finished mission is not
            # the same thing as a successful one.
            "outcome":            self.outcome,
            "arrived":            self.arrived_time is not None,
            "dispatch_to_arrival_s": (
                round(self.arrived_time - self.dispatched_time, 2)
                if self.arrived_time is not None else None),
            # Route-progress watchdog, in seconds since the last new closest
            # approach to the target. A diagnostic: nothing acts on it.
            "no_progress_s":      round(self.no_progress_s, 2),
            "max_no_progress_s":  round(self.max_no_progress_s, 2),
            "watchdog_trips":     self.watchdog_trips,
            "no_progress":        (self.no_progress_s
                                   >= EMERGENCY_NO_PROGRESS_WARN_S),
        }


class Vehicle:
    """Represents a single vehicle in simulation."""

    def __init__(self, id, lane_id, position=0.0, speed=5.0, vehicle_type="car"):
        self.id           = id
        self.lane_id      = lane_id
        self.position     = position
        self.speed        = speed
        self.base_speed   = speed
        self.type         = vehicle_type
        self.acceleration = 0.0
        # Short-lived turn-arc descriptor, set by
        # SimulationEngine._try_intersection_transition when this vehicle
        # takes a left/right turn, and cleared once traversed. None means
        # "render from lane/road interpolation as normal" (straight-through
        # vehicles never get one).
        self.turn_arc: Any = None
        # Emergency vehicles only: the driving state this tick
        # (EMERGENCY_PRIORITY / EMERGENCY_CAUTION / EMERGENCY_BLOCKED) and
        # which applied factor was binding. Written by
        # SimulationEngine._set_emergency_state from the factors actually
        # used to set the speed; None for every other vehicle.
        self.emergency_state: str | None = None
        self.emergency_cause: str | None = None
        # False once a turn arc has been held so long that it is no longer
        # allowed to gate traffic (see TURN_ARC_STALL_RELEASE_S). The arc
        # is still DRAWN -- only the clearance rules that key off it stop
        # applying. Reset to True whenever a new arc is assigned.
        self.turn_arc_gating = True
        # The turn arc (the dict itself) this vehicle is in arc-stall
        # recovery on -- see SimulationEngine._arc_stall_recover. Stale, and
        # so ignored, as soon as the vehicle is on any other arc or none.
        self.arc_stall_recovery: Any = None
        # id of the intersection this vehicle most recently turned at (see
        # _try_intersection_transition), kept until it's clearly no longer
        # relevant. Lets ICA conflict detection recognise "I already
        # decided/executed my move here" and skip re-predicting a second
        # turn at the very same intersection — see _detect_ica_conflicts
        # Phase 14 fix note (this only matters on maps where an outgoing
        # road's own stop-line projection lands right at its end, i.e. an
        # intersection sitting at a road's endpoint, such as this map's
        # intersection_corner_ne on road_aleksanterinkatu).
        self.last_transition_intersection_id: str | None = None
        # Tick number of the most recent intersection transition, or None.
        # Pure observational bookkeeping: nothing in the simulation reads
        # it, so it cannot change behaviour. The independent signal
        # compliance detector (src/safety/signal_compliance.py) needs it to
        # tell "this vehicle changed lane because it crossed a stop line
        # this tick" apart from "this vehicle changed lane for some other
        # reason" -- a transition rewrites position onto a new lane, so the
        # before/after position comparison stops being meaningful.
        self.last_transition_tick: int | None = None
        # Set when _signal_speed_factor lets this vehicle through on a
        # committed YELLOW (see YELLOW_COMMIT_DISTANCE_M). Kept until the
        # vehicle actually reaches/crosses that intersection's stop line,
        # so a short yellow phase expiring (-> RED) while it's still en
        # route can't yank it to a dead stop mid-approach -- the "yellow
        # trap". None means "not currently committed to any intersection".
        self.committed_intersection_id: str | None = None
        # How long (s) the pedestrian-yield factor
        # (_pedestrian_speed_factor / _pedestrian_in_lane_factor, combined)
        # has held this vehicle at a hard 0.0 speed, continuously -- see
        # _pedestrian_yield_recovery_factor. Reset to 0.0 the instant that
        # combined factor is no longer the reason this vehicle is stopped.
        self.pedestrian_stall_time = 0.0
        # Continuous seconds this vehicle has been at ~zero speed, reset
        # the instant it actually moves. Drives both deadlock arbitration
        # and the progress invariant (see DEADLOCK_STALL_TRIGGER_S).
        self.stall_time = 0.0
        # Number of times the progression layer has had to grant this
        # vehicle creep to break a deadlock it was part of. Non-zero is
        # normal at high density; it is reported, not hidden.
        self.deadlock_grants = 0
        # Active arbitration claim: {'blockers': set[str], 'age': float}
        # while this vehicle is creeping out of a deadlock it won, else
        # None. The claim is HELD until the conflict releases rather than
        # re-decided per tick -- see _resolve_deadlocks for why a one-tick
        # grant cannot work.
        self.creep_claim: dict[str, Any] | None = None
        # Continuous seconds this vehicle's footprint has been at rest ON a
        # pedestrian crossing's painted band -- see _crossing_escape_factor.
        self.crossing_dwell_time = 0.0
        # True while this vehicle has reached the end of a dead-end lane and
        # is waiting for the opposite lane to clear before turning round --
        # see _recycle_vehicle. Previously this state was encoded implicitly
        # as "position > 1.0", which is what put a stopped vehicle's CENTRE
        # on the last point of its lane and left the rest of its body
        # hanging past the end of the street.
        self.awaiting_uturn = False
        # Last speed actually applied, in m/s, used by
        # SimulationEngine._accel_limited_speed to rate-limit how fast this
        # vehicle may GAIN speed. None until the first tick. Never used by
        # any safety decision -- those read the commanded
        # base_speed * factor, not this.
        self.smoothed_speed_mps: float | None = None
        # ── Driving realism (2026-10-16) ─────────────────────────────────
        # Lateral offset from the lane centreline, metres to the RIGHT of
        # the direction of travel (see LANE_KERB_MARGIN_M), and its rate.
        # Part of the pose, so every footprint check sees it.
        self.lateral_offset = 0.0
        self.lateral_velocity = 0.0
        # d(lateral offset)/d(distance driven): the body's angle to its lane
        # is atan(lateral_slope). Kept while stopped, like a real car's.
        self.lateral_slope = 0.0
        # Active lateral manoeuvre (pull-aside / return / corridor), or None.
        # See SimulationEngine._start_lateral_maneuver for the fields.
        self.lateral_maneuver: dict[str, Any] | None = None
        # Emergency vehicles only: the corridor offset being tracked.
        self.corridor_target = 0.0
        # Turn signal: None (off), 'LEFT', 'RIGHT' or 'HAZARD', with the
        # simulation time it last changed (the blink phase reference) and why.
        self.indicator: str | None = None
        self.indicator_since = 0.0
        self.indicator_reason: str | None = None
        # Emergency-yield state while responding to an EVA, else None:
        # {'ev_id', 'relation', 'strategy', 'since', 'last_seen', 'passed'}.
        self.emergency_yield: dict[str, Any] | None = None

    def update(self, dt):
        self.position += self.speed * dt

    def __repr__(self):
        return f"Vehicle({self.id}, lane={self.lane_id}, pos={self.position:.2f})"


class SimulationEngine:
    """
    Main simulation engine.
    Orchestrates vehicle updates, intersection logic, and V2V message generation.

    Message ownership:
        BSM  — generated once per vehicle per get_state() call,
               targeted to vehicles within BSM_RANGE_M
        SPAT — generated once per intersection per get_state() call,
               targeted to vehicles within SPAT_RANGE_M
        MAP  — generated once per intersection every MAP_INTERVAL_TICKS ticks,
               broadcast (receiver_uid = None)
        EVA  — generated once per emergency vehicle per get_state() call,
               targeted to vehicles within EVA_RANGE_M
        ICA  — generated once per dangerous conflict detected this tick,
               point-to-point (receiver_uid = the yielding vehicle's uid)

    Phase 12 — causally effective ICA:
        Conflict detection (_detect_ica_conflicts) runs once per tick inside
        update(), using real path-crossing + time-to-conflict geometry (see
        that method's docstring). Its result does double duty: the same
        dict of per-vehicle yield factors is multiplied into vehicle.speed
        right there in update(), and the same list of conflict records is
        turned into ICA messages by get_state(). So vehicle behavior is
        caused by the same detector that generates the ICA message, not by
        a literal message-bus consumption step — this is a single-process,
        synchronous engine where get_state() can be called independently
        of/less often than update(), so a vehicle "receiving" its own
        already-computed conflict record is the smallest architecturally
        honest way to make ICA real rather than decorative, without
        inventing a fake async message bus.
    """

    def __init__(self, road_network):
        self.road_network         = road_network
        self.vehicles             = []
        self.tick                 = 0
        self.time                 = 0.0
        self._msg_counter         = 0
        self._map_cache           = {}
        self._map_emit_tick       = {}
        # Conflict records from the most recent update() tick — see
        # _detect_ica_conflicts and the Phase 12 class docstring note.
        self._active_ica          = []
        # ── Intersection progression bookkeeping ─────────────────────────
        # Per-tick map vehicle_id -> {blocker_vehicle_id, ...}, populated
        # by the four clearance checks whenever one of them contributes a
        # HARD stop (factor 0.0). This is the wait-for graph the deadlock
        # arbitration reads; see _resolve_deadlocks.
        self._blocking_sources    = {}
        # Deadlock groups found on the most recent tick, and the running
        # count of arbitrations performed. Both surface in get_metrics().
        self._deadlock_groups     = []
        self._deadlocks_resolved  = 0
        # Vehicles that violated the progress invariant (stopped too long
        # with no legitimate blocker) — see _record_progress_diagnostics.
        self._progress_violations = []
        self._progress_violations_total = 0
        # intersection_id -> set of vehicle ids physically inside its
        # junction box this tick (see _update_intersection_occupancy).
        self._intersection_occupants = {}
        # Vehicles currently held OUT of a box by the gate, and how long
        # each has been held -- reported, and used to expire the hold.
        self._gate_holds = {}
        # The same, for the pedestrian-crossing entry gate
        # (_crossing_entry_factor).
        self._crossing_gate_holds = {}
        # Within-tick memos for _resolve_vehicle_pose /
        # _pedestrian_world_pos (see their docstrings).
        self._pose_cache = {}
        self._ped_pose_cache = {}
        # Population the active scenario asked for, and where it asked for
        # it -- see _maintain_population.
        self._target_vehicles = 0
        self._target_pedestrians = 0
        self._population_focus = None
        self._last_topup_time = 0.0
        # {type: weight} measured from a LiDAR traffic-flow report (see
        # src/traffic_flow.py and set_vehicle_mix). When set, every spawn
        # that does not name its own type -- including the population
        # top-up -- draws from it instead of defaulting to 'car'.
        self._vehicle_mix = None
        # {'straight'|'left'|'right': weight} measured from LiDAR turning-
        # movement counts (src/traffic_bins.py). None = the original uniform
        # hash pick in _select_outgoing_lane.
        self._turn_weights = None
        # Movements actually taken at junction stop lines since the last
        # clear() -- what measured turning shares are compared against.
        self._reset_turn_counters()
        # Blocking relationships discovered AFTER this tick's factor pass
        # (currently only the recycle/U-turn hold, which happens during the
        # movement pass). _blocking_sources is rebuilt from scratch every
        # factor pass, so anything recorded later would be wiped before
        # anything could read it -- these are carried into the next tick's
        # graph instead, where the diagnostics and the arbitration can both
        # see them.
        self._carry_blockers = {}
        # Spawns that were refused because no valid position could be
        # found. Surfaced through get_metrics()/scenario results so a
        # shortfall is visible rather than silently absorbed.
        self.spawn_rejections = []
        # Sidewalks found to have NO footway to retreat to at one end
        # (every point from that terminus inward is carriageway). A map
        # defect, surfaced rather than absorbed -- see
        # _sidewalk_turnaround_position and tools/audit_sidewalks.py.
        self.sidewalk_geometry_faults = set()
        # sidewalk_id -> [(start_t, end_t), ...] stretches that lie inside
        # a vehicle lane corridor. Lazily built, see _sidewalk_road_mask.
        self._sidewalk_road_masks = {}
        # Subset of the above: the stretches that run to a polyline
        # terminus, which are never walkable. See
        # _sidewalk_terminus_road_stretches.
        self._sidewalk_terminus_masks = {}
        # vehicle id -> m/s, rebuilt each tick from the same pre-move pass
        # that builds all_vehicles_snapshot. See _crossing_entry_conflict.
        self._vehicle_speed_index = {}
        # vehicle id -> Vehicle, and vehicle id -> projected entry-gate poses,
        # both rebuilt in that same pass. See _entry_path_poses.
        self._vehicle_by_id = {}
        self._entry_path_cache = {}

        # ── Metrics bookkeeping (see get_metrics()) ───────────────────────
        # One entry per get_state() call: (sim_time, generated, delivered).
        # Bounded ring buffer, cheap to scan — see MSG_METRICS_WINDOW_S.
        self._msg_log             = deque(maxlen=2000)
        self._msg_total_generated = 0
        self._msg_total_delivered = 0
        # Cumulative count of every ICA conflict ever detected (lifetime),
        # as opposed to self._active_ica which is only this tick's list.
        self._ica_conflicts_total = 0
        # vehicle_id -> this tick's following speed factor (0.0 = hard-
        # stopped behind a leader). Set once per update() tick, read by
        # get_metrics() for vehicles.queue_length — see update().
        self._last_following_factors = {}

        self.intersection_manager = IntersectionManager(road_network.intersections)

        # ── Independent safety detection ──────────────────────────────────
        # Measures traffic-signal compliance by watching where vehicles
        # actually end up relative to stop lines, NOT by reading back the
        # control logic that keeps them compliant. See
        # src/safety/signal_compliance.py for why that distinction is the
        # whole point. Read-only: nothing in the simulation consumes its
        # output, so attaching it cannot change what it measures.
        self.signal_compliance = SignalComplianceDetector(
            road_network, self.intersection_manager)

        # Hard swept-geometry stop-line enforcement (see
        # _enforce_signal_stop_line). These two are the guard's own record
        # of every movement it had to reject. Expected to stay at 0 at this
        # engine's 60 Hz tick: a non-zero value means the speed model let a
        # vehicle reach a red line, which is a finding, so it is reported in
        # get_metrics()["safety"]["stop_line_guard"] rather than absorbed.
        self.stop_line_guard_holds = 0
        self._stop_line_guard_log = deque(maxlen=200)

        # Independent pedestrian-conflict detection. Answers the question
        # a zero collision count cannot: of the vehicles that yielded to a
        # pedestrian, how many were actually in conflict with one, and was
        # any vehicle in conflict that did NOT yield. Read-only, like the
        # signal detector beside it. See src/safety/pedestrian_conflict.py.
        self.pedestrian_conflict = PedestrianConflictDetector()
        # Independent emergency-progress observer: classifies every
        # emergency-vehicle stop as necessary or unnecessary from geometry
        # and signal state, never from the engine's own cause. Read-only,
        # and a no-op while no emergency vehicle exists.
        self.emergency_observer = EmergencyObserver()

        # vehicle_id -> (intersection_id, seconds_held, blocker_id) while a
        # vehicle is held by the exit-blocked branch of the intersection
        # entry gate. Written only by that gate, read only by the emergency
        # preemption layer (see EMERGENCY_PREEMPT_YIELD_BACK_S). No vehicle
        # behaviour reads it, so it cannot change how anything drives.
        self._exit_block_holds = {}
        # Preemption requests withheld because the request was what was
        # blocking the emergency vehicle. Reported, never silent.
        self.preempt_withdrawals = deque(maxlen=50)
        # {emergency vehicle id: "in_range" | "impeded_on_route"} — why the
        # live preemption request was made this tick. Observational only
        # (see _emergency_requests_preemption).
        self._emergency_preempt_reasons = {}
        # Times the emergency backstop in _intersection_entry_factor had to
        # release an emergency vehicle from a mutual exit-block. Reported,
        # because each one is a junction that deadlocked against the
        # vehicle it was supposed to be helping.
        self.emergency_gate_releases = 0
        # Refused turn commits held short of the stop line on a lane with no
        # straight-on movement (_hold_refused_turn).
        self.refused_turn_holds = 0
        self.refused_turn_hold_expiries = 0
        # Ticks on which an emergency vehicle's exit-block hold was dropped
        # because the named blocker stood beside, not in, its exit corridor
        # (EMERGENCY_EXIT_CORRIDOR_ONLY), and the last such case.
        self.emergency_exit_beside_ignored = 0
        self.emergency_exit_beside_last = None
        # The single authority for emergency priority at junctions (which
        # group the controller is asked for, who may enter the box). See
        # src/emergency_arbiter.py.
        self.ev_arbiter = EmergencyArbiter()
        self._ev_path_cache = {}
        # Ordinary vehicles whose exit-room hold was dropped because the
        # stationary vehicle named was an emergency vehicle beside, not in,
        # their exit corridor (EMERGENCY_BLOCKER_BESIDE_EXIT_IGNORED).
        self.exit_beside_emergency_ignored = 0
        # Yielding vehicles that drove on through a green junction ahead of an
        # emergency vehicle that could not pass them (EMERGENCY_YIELD_ADVANCE_M).
        self.emergency_yield_advances = 0
        # Ticks an emergency vehicle's lateral motion was held because it
        # would have closed a near-contact gap (_lateral_step_is_safe).
        self.emergency_lateral_holds = 0
        # Crossing-gate holds on an emergency vehicle dropped because the
        # stationary vehicle was on another lane, beside its path.
        self.emergency_crossing_beside_releases = 0
        # Turn arcs dropped because the vehicle was stuck on one (see
        # TURN_ARC_STALL_RELEASE_S). Reported: each one is a vehicle that
        # could not complete a turn it had committed to.
        self.turn_arc_stall_releases = 0
        self.turn_arc_stall_release_blocked_ticks = 0
        # Arc-stall recovery (_arc_stall_recover): ticks a stuck arc waited
        # for a pedestrian, and episodes put into creep-along-the-arc.
        self.turn_arc_stall_pedestrian_wait_ticks = 0
        self.turn_arc_stall_recoveries = 0
        self.turn_arc_stall_reverse_ticks = 0
        self.turn_arc_last_resort_releases = 0
        self._init_realism_state()

        # ── Environmental conditions ──────────────────────────────────────
        # CLEAR by default, which is the identity: every weather factor is
        # exactly 1.0, so an engine carrying this behaves bit-for-bit as it
        # did before weather existed. See src/conditions/weather.py for
        # what each condition changes and what it deliberately does not.
        self.weather = WeatherModel(WeatherCondition.CLEAR)

        # ── V2X channel ──────────────────────────────────────────────────
        # Ideal by default (full range, no loss, no latency, every
        # message type enabled), which is exactly the behaviour that
        # existed before the channel was configurable. Turning V2X off
        # does not delete yielding: it falls back to a PERCEPTION range,
        # because a driver without V2X still sees the ambulance in front
        # of them. See src/v2x_channel.py.
        self.v2x_channel = V2XChannel(ChannelConfig(), weather=self.weather)

        # ── Pedestrians (Phase 13) ────────────────────────────────────────
        self.pedestrians              = []
        self._next_pedestrian_seq     = 0
        # Monotonic vehicle id counter. Ids were previously derived from
        # len(self.vehicles), which repeats an id as soon as any vehicle is
        # removed and another spawned -- and every per-vehicle map in this
        # engine (leaders, blocking sources, yield ledger, collision
        # pairs) is keyed by id, so a duplicate silently cross-wires two
        # different vehicles' state.
        self._next_vehicle_seq        = 0
        # vehicle_id -> this tick's pedestrian speed factor, mirrors
        # _last_following_factors — read by get_metrics() for the
        # "yielding to pedestrian" count.
        self._last_pedestrian_factors = {}
        # vehicle_id -> the predicted-path pedestrian hazard it is reacting
        # to this tick (see _pedestrian_hazard_factor). Rebuilt every tick.
        self._ped_hazards = {}
        # id(ped) -> (tick, trajectory); see _pedestrian_trajectory.
        self._ped_traj_cache = {}
        # vehicle_id -> {factor name: value} for emergency vehicles only,
        # so the driving state (EMERGENCY_PRIORITY / CAUTION / BLOCKED)
        # and its binding cause are read from the factors actually applied.
        self._emergency_factor_breakdown = {}

        # Wall-clock ticks per second actually achieved, written by whoever
        # is driving update() (server.py's simulation_loop). None when the
        # engine is being stepped by a test or a headless tool, where the
        # figure would be meaningless -- reported as null rather than as a
        # made-up number.
        self.measured_tick_rate_hz: float | None = None

        # ── Collision / near-miss detection (Phase 13) ───────────────────
        self.collision_count          = 0
        # Split by pair kind: a vehicle/vehicle contact is a right-of-way
        # or following defect, a vehicle/pedestrian contact is a yielding
        # one, and they are reported (and asserted on) separately.
        self.collision_count_vehicle_vehicle    = 0
        self.collision_count_vehicle_pedestrian = 0
        self.near_miss_count          = 0
        self.min_separation_observed: float | None = None
        # (entity_key_a, entity_key_b) -> 'collision'|'near_miss' for the
        # CURRENT episode — cleared once the pair separates past
        # NEAR_MISS_*_M, so each real approach/near-miss/collision episode
        # is counted once, not once per tick it persists.
        self._pair_severity           = {}

        # ── Causal V2X ledger ─────────────────────────────────────────────
        # Records which message caused which vehicle to change speed, with
        # the real before/after speeds. See src/v2x_events.py; consumed by
        # GET /api/v2x/events and the live event panel.
        self.v2x_events = V2XEventLog()
        # vehicle_id -> the message type currently holding it back this tick
        # ('EVA' / 'ICA' / 'PVM'), or absent. Published on /api/state so the
        # map can mark the same vehicles the event panel names.
        self._yield_reasons = {}
        self._eva_yielders_by_source = {}

        # ── Emergency missions (Phase: emergency response) ────────────────
        # vehicle_id -> EmergencyMission for every emergency vehicle
        # currently responding to a call. See spawn_emergency_response().
        self.emergency_missions = {}
        self._emergency_log = deque(maxlen=50)

        # ── V2X message bus + AI integration (2026-09-28) ─────────────────
        # The bus generates V2X messages from engine state every tick (see
        # src/v2x_bus.py): headless runs produce them, and get_state() only
        # reads them. It runs its own channel copy, so it cannot change what
        # the engine does.
        #
        # The ai_* registries are written ONLY by src/ai/executor.py with
        # validated, expiring items, and read by three hooks below (speed
        # factor, preemption, outgoing-lane choice). Each hook is inert
        # while its registry is empty, so without an AI stack the engine
        # behaves exactly as before.
        from src.v2x_bus import V2XMessageBus
        self.v2x_bus = V2XMessageBus(seed=0)
        self.ai_stack = None
        self.ai_stack_errors = 0
        self.ai_stack_last_error = None
        self.ai_advisories = {}
        self.ai_priority_requests = {}
        self.ai_route_preferences = {}
        self._ai_bound = {}
        self._ai_priority_applied = {}

        print(f"🎮 SimulationEngine initialized")
        print(f"   📍 Road Network: {len(road_network.roads)} roads, {len(road_network.lanes)} lanes")
        print(f"   🚦 Intersections: {len(road_network.intersections)}")
        print(f"   📍 Spawn Points: {len(road_network.spawn_points)}")

    # ------------------------------------------------------------------ #
    # SIMULATION LOOP                                                    #
    # ------------------------------------------------------------------ #

    def update(self, dt):
        """Advance simulation by one tick."""
        self.tick += 1
        self.time += dt
        self._tick_dt = dt
        # Drop last tick's pose memos -- see _resolve_vehicle_pose /
        # _pedestrian_world_pos. Entries are keyed by the full input set, so
        # this is a memory bound, not a correctness requirement.
        self._pose_cache = {}
        self._ped_pose_cache = {}
        self._ped_hazards = {}
        self._ped_traj_cache = {}
        self._emergency_factor_breakdown = {}

        # Open the causal V2X ledger's tick window. Everything recorded into
        # it below is measured from real engine state within this same tick.
        self.v2x_events.begin_tick(self.tick, self.time)
        self._ai_bound = {}
        self._ai_priority_applied = {}
        self._yield_reasons = {}
        self._eva_yielders_by_source = {}

        # Snapshot every vehicle's relationship to the stop line ahead,
        # BEFORE any of this tick's movement. Paired with the
        # observe_after() call at the end of update().
        try:
            self.signal_compliance.observe_before(self.vehicles)
        except Exception as e:
            print(f"   ❌ Signal compliance (before) error: {e}")

        # ── Emergency signal preemption ───────────────────────────────────
        # Reuses IntersectionManager's existing (previously unwired)
        # emergency-priority hook: an emergency vehicle approaching a stop
        # line requests preemption so its own light reaches/holds GREEN
        # sooner. This does not let it skip a still-red light.
        #
        # 2026-11-10: with several emergency vehicles this loop used to call
        # set_emergency_active once PER VEHICLE, and the controller holds one
        # group per junction -- so the last vehicle in self.vehicles won,
        # every tick, whatever anyone else needed (see
        # src/emergency_arbiter.py for the measured failure). The loop now
        # only OBSERVES: whether each vehicle asks, and why. The arbiter
        # decides, and the controller is written once per junction below.
        try:
            self.intersection_manager.clear_traffic_state()
            requesting = {}
            for v in self.vehicles:
                if getattr(v, 'type', None) != 'emergency':
                    continue
                upcoming = self._get_upcoming_signal(v)
                if upcoming is None:
                    continue
                intersection_id, _t, dist_m = upcoming
                if self._emergency_requests_preemption(v, intersection_id,
                                                       dist_m):
                    # Withdraw a request that is blocking its own vehicle.
                    #
                    # If this emergency vehicle has been held at THIS
                    # junction's entry gate because its landing spot is
                    # occupied, and it has been held longer than
                    # EMERGENCY_PREEMPT_YIELD_BACK_S, then holding the
                    # conflicting movement at red is what is keeping the
                    # occupant there. Withdrawing the request lets the
                    # controller serve that movement under all its normal
                    # constraints -- minimum green, yellow and all-red are
                    # untouched -- so the occupant can clear. The request is
                    # made again as soon as this vehicle is moving.
                    held = self._exit_block_holds.get(v.id)
                    if (held and held[0] == intersection_id
                            and held[1] >= EMERGENCY_PREEMPT_YIELD_BACK_S):
                        if (not self.preempt_withdrawals
                                or self.preempt_withdrawals[-1]["vehicle_id"] != v.id
                                or self.preempt_withdrawals[-1]["intersection_id"]
                                != intersection_id
                                or self.tick - self.preempt_withdrawals[-1]["tick"] > 60):
                            self.preempt_withdrawals.append({
                                "tick":            self.tick,
                                "time":            round(self.time, 3),
                                "vehicle_id":      v.id,
                                "intersection_id": intersection_id,
                                "blocker_id":      held[2],
                                "held_s":          round(held[1], 2),
                                "reason": ("preemption was holding the vehicle "
                                           "blocking this emergency vehicle's "
                                           "exit"),
                            })
                        continue

                    # Group resolved AT this junction: which movement this
                    # approach belongs to here, not which world axis its
                    # road leans towards. See get_lane_group.
                    group = self.road_network.get_lane_group(
                        v.lane_id, intersection_id)
                    if group:
                        requesting[v.id] = (intersection_id, group)

            # One authority: rank, serve one group, reserve the box.
            self.ev_arbiter.step(self.time, dt,
                                 self._ev_arbiter_observations(requesting),
                                 self._ev_movements_conflict)
            for intersection_id in sorted(self.ev_arbiter.active_junctions()):
                group = self.ev_arbiter.requested_group(intersection_id)
                served = self.ev_arbiter.served_vehicle(intersection_id)
                # Written while the served vehicle is asking, and while it is
                # still in the box finishing its movement on that green.
                if not group or not (
                        requesting.get(served, (None,))[0] == intersection_id
                        or self.ev_arbiter.served_inside(intersection_id)):
                    continue
                self.intersection_manager.set_emergency_active(intersection_id, group)
                # The signal itself is a responder: the emergency vehicle's
                # request changed what the junction does. Recorded with
                # speed 0 -> 0 because a signal has no speed; the response
                # label is what carries meaning. Credited to the vehicle the
                # junction is actually serving, not to every vehicle asking.
                self.v2x_events.record_response(
                    "EVA", served, self._emergency_label(served),
                    responder_id=f"signal:{intersection_id}",
                    speed_before_mps=0.0, speed_after_mps=0.0,
                    response="PREEMPT",
                    detail={"intersection_id": intersection_id,
                            "approach_group": group},
                )
        except Exception as e:
            print(f"   ❌ Emergency preemption error: {e}")

        # ── AI signal-priority requests (src/ai/executor.py) ──────────────
        # Renewed each tick while valid, through the SAME per-tick flag the
        # engine's own requests use, so the controller's REQUEST -> VALIDATE
        # -> TRANSITION machine, minimum green, yellow and all-red all apply.
        # Never overrides a request the engine already made this tick for a
        # different approach, and honours the engine's own yield-back rule
        # (withdraw while the vehicle is held at its exit gate).
        if self.ai_priority_requests:
            try:
                by_id = {v.id: v for v in self.vehicles}
                for vid, req in list(self.ai_priority_requests.items()):
                    v = by_id.get(vid)
                    if v is None or req["expires"] <= self.time:
                        continue
                    upcoming = self._get_upcoming_signal(v)
                    ix = req["intersection_id"]
                    if upcoming is None or upcoming[0] != ix:
                        continue
                    held = self._exit_block_holds.get(vid)
                    if (held and held[0] == ix
                            and held[1] >= EMERGENCY_PREEMPT_YIELD_BACK_S):
                        continue
                    current = self.intersection_manager.is_emergency_active(ix)
                    if current and current != req["group"]:
                        continue
                    # The arbiter is the authority while it has emergency
                    # vehicles queued at this junction: an AI request may
                    # agree with its decision but never replace it.
                    arb_group = self.ev_arbiter.requested_group(ix)
                    if arb_group and arb_group != req["group"]:
                        continue
                    self.intersection_manager.set_emergency_active(ix, req["group"])
                    self._ai_priority_applied[vid] = {
                        "tick": self.tick, "time": self.time, "key": req["key"],
                        "engine_already": current == req["group"],
                        "preemption_state": (self.intersection_manager.preemption_info(ix)
                                             or {}).get("state")}
            except Exception as e:
                print(f"   ❌ AI priority error: {e}")

        try:
            self.intersection_manager.update(dt)
        except Exception as e:
            print(f"   ❌ Intersection update error: {e}")

        # ── Phase 11: build emergency vehicle position snapshot ──────────
        # Collect world [x, z] for every emergency vehicle BEFORE advancing any
        # position. Non-emergency vehicles that are within EVA_RANGE_M of
        # at least one emergency vehicle will be yielded this tick.
        # Carries the emergency vehicle's own id alongside its position, so a
        # yield can be attributed to the specific EV that caused it in the
        # causal ledger (see self.v2x_events).
        emergency_positions = []
        # lane_id -> (ev_id, along-lane position) for every EV, so the yield
        # rule below can tell "this vehicle is IN FRONT of the ambulance on
        # its own lane" from "this vehicle is anywhere else within 200 m".
        # See the note beside eva_factor for why that distinction matters.
        emergency_lane_ahead = {}
        for v in self.vehicles:
            if getattr(v, 'type', None) == 'emergency':
                pos = self._get_vehicle_world_pos(v)
                if pos:
                    emergency_positions.append((v.id, pos))
                    emergency_lane_ahead.setdefault(v.lane_id, []).append(
                        (v.id, v.position))
                    if EVA_EXIT_CORRIDOR_EXEMPT:
                        exit_entry = self._emergency_exit_lane_ahead(v)
                        if exit_entry is not None:
                            emergency_lane_ahead.setdefault(exit_entry[0], []).append(
                                (v.id, exit_entry[1]))
        # ── end Phase 11 snapshot ────────────────────────────────────────

        # Reach counts for the causal ledger ("broadcast reached N vehicles,
        # M of them yielded"). Measured HERE, in the tick, rather than in
        # get_state(): computing it during serialisation made the number a
        # function of whether a client happened to be polling the API, so a
        # ledger entry could honestly record three vehicles slowing down
        # while claiming the broadcast reached nobody. Same range constants
        # the yield logic itself uses, so "reached" and "responded" are
        # measured against one radius, not two.
        try:
            if emergency_positions or self.pedestrians:
                reach_positions = {}
                for v in self.vehicles:
                    vpos = self._get_vehicle_world_pos(v)
                    if vpos:
                        reach_positions[v.id] = vpos
                for ev_id, ev_pos in emergency_positions:
                    in_range = self._vehicles_within_range(
                        ev_pos, EVA_RANGE_M, reach_positions, exclude_uid=ev_id)
                    self.v2x_events.note_receivers(
                        "EVA", ev_id, self._emergency_label(ev_id),
                        receivers=len(in_range or []),
                    )
                for ped in self.pedestrians:
                    if ped.state not in ('WAITING', 'CROSSING'):
                        continue
                    ppos, _h = self._pedestrian_world_pos(ped)
                    in_range = self._vehicles_within_range(
                        ppos, PVM_RANGE_M, reach_positions)
                    self.v2x_events.note_receivers(
                        "PVM", ped.id, f"Pedestrian {ped.id}",
                        receivers=len(in_range or []),
                    )
        except Exception as e:
            print(f"   ❌ V2X reach accounting error: {e}")


        # ── Vehicle-following: resolve nearest leader per vehicle ─────────
        # Built once from pre-tick positions (same snapshot pattern as the
        # emergency-vehicle pass above) so following order within a lane is
        # stable for the whole tick.
        leaders = self._compute_following_leaders()
        # ── end following snapshot ──────────────────────────────────────

        # ── Turning-vehicle clearance: world-space snapshot ───────────────
        # _compute_following_leaders (above) only pairs vehicles sharing the
        # same lane_id. The instant a leader commits to a turn its lane_id
        # becomes the OUTGOING lane, so a follower still on the incoming
        # lane loses it as a leader entirely -- even though the leader's
        # real/rendered footprint is still physically sweeping through the
        # space just ahead for the ~TURN_ARC_DISTANCE_M/speed duration of
        # the arc. Confirmed via soak trace: a trailing vehicle (in one
        # case an emergency vehicle, which EVA/ICA never slow by design)
        # free-accelerated the instant the vehicle ahead started turning
        # and drove straight into its still-turning footprint for several
        # seconds. This snapshot feeds _turn_clearance_factor, a real-
        # world-distance/bearing check that keeps applying regardless of
        # lane_id for exactly this window.
        turning_vehicles_snapshot = []
        for v in self.vehicles:
            if v.turn_arc is None or not v.turn_arc_gating:
                continue
            pos, heading = self._resolve_vehicle_pose(v)
            if pos is None:
                continue
            length, width = self._vehicle_dimensions(v)
            # The `moving` flag distinguishes a vehicle actually sweeping
            # through its arc (a following relationship — full headway)
            # from one stopped mid-arc (a stationary obstacle — footprint
            # clearance only). See _turn_clearance_factor.
            moving = v.speed > VEHICLE_STATIONARY_SPEED_EPS
            turning_vehicles_snapshot.append((v.id, pos, heading, length, width, moving))

        # All-vehicle snapshot, same pre-tick pattern, for the mirror image
        # of the check above: a vehicle itself mid-turn-arc checking its
        # OWN swept footprint against everyone nearby (moving or fully
        # stopped), not just what's ahead of it in a forward-facing cone --
        # a turn sweeps sideways, so "ahead of my current heading" isn't a
        # meaningful gate for the vehicle doing the turning. See
        # _turning_self_clearance_factor.
        # Ids of vehicles at/below VEHICLE_STATIONARY_SPEED_EPS as of last
        # tick's speed computation -- used only by the CROSSING-pedestrian
        # stall recovery below (_point_blocked_by_vehicle_relaxed); a
        # vehicle still actually moving always keeps the full NEAR_MISS_GAP_M
        # buffer, never the relaxed one.
        all_vehicles_snapshot = []
        stationary_vehicle_ids = set()
        self._vehicle_speed_index = {}
        self._vehicle_by_id = {}
        self._entry_path_cache = {}
        for v in self.vehicles:
            pos, heading = self._resolve_vehicle_pose(v)
            if pos is None:
                continue
            length, width = self._vehicle_dimensions(v)
            all_vehicles_snapshot.append((v.id, pos, heading, length, width))
            # Speed kept alongside, keyed by id rather than widened into the
            # snapshot tuple, so every existing unpacking of that tuple
            # stays as it is. Read only by the pedestrian crossing-entry
            # gate (_crossing_entry_conflict), which needs to project a
            # vehicle forward, not just locate it.
            self._vehicle_speed_index[v.id] = self._vehicle_speed_mps(v)
            # Same reasoning, for the turn a vehicle is on or about to make:
            # the entry gate needs the vehicle OBJECT to project a curved
            # path, and the snapshot tuple carries only a pose. Kept beside
            # it rather than widening the tuple, and rebuilt every tick.
            self._vehicle_by_id[v.id] = v
            if v.speed <= VEHICLE_STATIONARY_SPEED_EPS:
                stationary_vehicle_ids.add(v.id)
        # ── end turning-vehicle snapshot ──────────────────────────────────

        # ── Phase 12: real intersection-conflict detection ────────────────
        # Built once from the same pre-tick snapshot pattern as above. See
        # _detect_ica_conflicts for the algorithm; ica_yield_factors is
        # consumed immediately below, and self._active_ica (the same
        # detection result) is turned into ICA messages by get_state().
        # Junction-box occupancy for this tick's entry gate. Derived from
        # geometry before any vehicle moves, same pre-tick snapshot
        # discipline as every other cross-vehicle input above.
        try:
            self._update_intersection_occupancy()
        except Exception as e:
            print(f"   ❌ Intersection occupancy error: {e}")

        ica_yield_factors, self._active_ica = self._detect_ica_conflicts()
        self._ica_conflicts_total += len(self._active_ica)
        # ── end Phase 12 snapshot ──────────────────────────────────────

        # ── Phase 13: advance pedestrians before vehicles react to them ──
        # this tick — same ordering rationale as the emergency-vehicle
        # snapshot above (build the state vehicles will read, then let
        # vehicles react to it within the same tick).
        try:
            self._update_pedestrians(
                dt, all_vehicles_snapshot, frozenset(stationary_vehicle_ids))
        except Exception as e:
            print(f"   ❌ Pedestrian update error: {e}")
        # ── end Phase 13 pedestrian update ────────────────────────────

        # ── Two-pass vehicle update ───────────────────────────────────────
        # PASS 1 computes every vehicle's speed factors without moving
        # anything; the deadlock arbitration in between needs the whole
        # fleet's blocking state before any vehicle acts on it. PASS 2
        # applies the (possibly arbitrated) speed and moves. Splitting
        # them is what makes "who is waiting for whom, and can that
        # vehicle move?" answerable at all — in a single fused pass, a
        # vehicle's decision is made before the vehicles blocking it have
        # even been evaluated this tick.
        # Seeded with holds recorded during the previous tick's movement
        # pass (see _carry_blockers) so they are visible to the deadlock
        # arbitration and the progress invariant.
        # Last tick's complete record, for decisions taken before this
        # tick's factors exist (_arc_stall_reverse).
        self._prev_blocking_sources = self._blocking_sources
        self._blocking_sources = {k: dict(v) for k, v in self._carry_blockers.items()}
        self._carry_blockers = {}
        pending = {}
        new_following_factors = {}
        new_pedestrian_factors = {}
        clearance_factors = {}
        other_factors = {}
        ai_other_before = {}    # vid -> other_factors before the AI term
        # Per-tick cache of pedestrian world positions and predicted
        # trajectories for _pedestrian_path_conflict, live ONLY for this
        # factor pass: pedestrians moved in _update_pedestrians above and
        # do not move again until next tick, so every vehicle reads the
        # same values it would compute itself. Profiled (2026-09-26, 70 v /
        # 40 p): recomputing them per vehicle was ~16 % of the K1 rule's
        # cost. Direct calls outside update() (tests) see no cache.
        #
        # Built EAGERLY (2026-09-27) rather than lazily, and paired with a flat
        # list, because the K1 rule was not the only thing paying for these
        # positions. `_pedestrian_in_lane_factor` -- a pre-existing rule --
        # asks every pedestrian's position for every vehicle, every tick:
        # 70 x 40 x 900 = 2.52 M lookups per 900 ticks, measured in the
        # 2026-09-26 profile and named there as the next exact saving
        # available. Each one was a `_pedestrian_world_pos` call whose own memo
        # key is a six-field tuple, so the cost was building and hashing 2.52 M
        # tuples to obtain 40 distinct answers.
        #
        # Resolving them once per tick into a flat list is exact rather than an
        # approximation: pedestrians moved in _update_pedestrians above and do
        # not move again until the next tick, so every reader gets the value it
        # would have computed for itself. A test compares the two forms tick by
        # tick over real traffic.
        self._hazard_ped_cache = {}
        self._ped_pos_list = []
        for ped in self.pedestrians:
            _pos = self._pedestrian_world_pos(ped)[0]
            self._hazard_ped_cache[id(ped)] = [_pos, None]
            self._ped_pos_list.append((ped, _pos[0], _pos[1]))
        for vehicle in self.vehicles:
            try:
                # Drop a turn arc the vehicle has been stuck on -- see
                # TURN_ARC_STALL_RELEASE_S. Done before any factor is
                # computed so this tick's decisions already see the
                # released state.
                if (vehicle.turn_arc is not None
                        and vehicle.turn_arc_gating
                        and vehicle.stall_time >= TURN_ARC_STALL_RELEASE_S
                        and self._rollback_unstarted_turn(vehicle)):
                    # Stuck before it had moved along the arc at all: put it
                    # back on its incoming lane at the stop line -- where it
                    # is actually drawn -- instead of dropping the arc, which
                    # jumped the body 10-17 m onto the outgoing lane (seen as
                    # a 90-degree heading snap, 2026-10-16 audit).
                    self.turn_arc_stall_rollbacks += 1
                elif (vehicle.turn_arc is not None
                        and vehicle.turn_arc_gating
                        and vehicle.stall_time >= TURN_ARC_STALL_RELEASE_S):
                    # Started arc, stuck: continuous recovery only (see
                    # _arc_stall_recover) -- never a jump to the lane pose.
                    self._arc_stall_recover(vehicle, dt)

                lane_, road_, lane_len = self._lane_and_length(vehicle)
                if getattr(vehicle, 'type', None) == 'emergency':
                    # Corridor offset for this tick, from what is around it
                    # BEFORE anyone moves (see _plan_corridor).
                    self._plan_corridor(vehicle)

                # ── Phase 11: compute yield multiplier ──────────────────────
                # Non-emergency vehicles reduce speed when an emergency vehicle
                # is within EVA_RANGE_M. Emergency vehicles are never slowed.
                eva_factor = 1.0
                eva_source = None
                yield_relation = None
                if getattr(vehicle, 'type', None) != 'emergency' and emergency_positions:
                    v_pos = self._get_vehicle_world_pos(vehicle)
                    if v_pos:
                        vx, vz = v_pos[0], v_pos[1]
                        # Nearest emergency vehicle in range is the one
                        # credited with the yield, so the ledger names the
                        # EV a human watching would say caused it.
                        best = None
                        # Awareness range, not a fixed constant: with V2X
                        # this is the EVA broadcast range; without it, the
                        # distance at which this vehicle could actually
                        # SEE the emergency vehicle. Under the default
                        # ideal channel it is exactly EVA_YIELD_RANGE_M.
                        eva_reach = self.v2x_channel.awareness_range_m(
                            "EVA", EVA_YIELD_RANGE_M)
                        eva_reach_sq = eva_reach ** 2
                        for ev_id, (ex, ez) in emergency_positions:
                            d_sq = (vx - ex) ** 2 + (vz - ez) ** 2
                            if d_sq > eva_reach_sq:
                                continue
                            # Does this vehicle actually HOLD a current EVA
                            # from that emergency vehicle? On the default
                            # lossless channel this is always true inside
                            # range, so behaviour is unchanged; with packet
                            # loss configured, a vehicle that has missed
                            # several consecutive broadcasts does not yield,
                            # which is what makes loss causal rather than
                            # merely counted. See V2XChannel
                            # .has_current_message.
                            if not self.v2x_channel.has_current_message(
                                    "EVA", ev_id, vehicle.id,
                                    math.sqrt(d_sq), EVA_YIELD_RANGE_M,
                                    self.time):
                                continue
                            if best is None or d_sq < best[0]:
                                best = (d_sq, ev_id)
                        if best is not None:
                            # A vehicle DIRECTLY IN FRONT of the emergency
                            # vehicle, on the emergency vehicle's own lane,
                            # is not slowed.
                            #
                            # This is not a courtesy exemption, it is the
                            # fix for a measured failure. EVA multiplies
                            # every non-emergency vehicle inside 200 m by
                            # EVA_YIELD_FACTOR (0.35) -- including the ones
                            # ahead of the ambulance on its own carriageway.
                            # The ambulance, which is never slowed, then
                            # drives into that 35 % wall and its own
                            # vehicle-following factor brakes it. Slower
                            # ambulance -> EVA stays live longer -> more of
                            # the network at 35 % -> slower still. Measured
                            # on the live server at 70 vehicles / 40
                            # pedestrians: the ambulance sat between 0.05
                            # and 0.45 m/s for over 60 s, 78 m short of its
                            # target, with 24-37 vehicles held on EVA and
                            # the tick rate falling from 19.8 Hz to 12.0 Hz.
                            # An earlier run left it at exactly 0.00 m/s for
                            # 124 s. The alert was working perfectly; what
                            # it did was jam the road it was clearing.
                            #
                            # Excluding the vehicles in front removes the
                            # feedback term and nothing else. Every other
                            # constraint on those vehicles is untouched --
                            # following distance, signals, ICA, pedestrian
                            # yielding, intersection entry, clearance -- and
                            # none of them is ever driven ABOVE its normal
                            # base speed, so this cannot create a conflict
                            # the unyielded case does not already handle.
                            # Cross traffic, oncoming traffic and everything
                            # behind still yields, which is the part an
                            # evaluator watches.
                            ahead = emergency_lane_ahead.get(vehicle.lane_id)
                            in_front = ahead is not None and any(
                                ev_id == best[1] and vehicle.position > ev_pos
                                for ev_id, ev_pos in ahead)
                            # 2026-10-16: a vehicle that BLOCKS the emergency
                            # vehicle's path (in front of it on its lane,
                            # inside EMERGENCY_CORRIDOR_RANGE_M) or is
                            # oncoming on the same road now actively clears
                            # a corridor -- pull aside, advance or hold, see
                            # _emergency_yield_factor_for. Deterministic; no
                            # AI/LLM involvement. Beyond the corridor range
                            # the in-front exemption above is unchanged.
                            ev_obj = self._vehicle_by_id.get(best[1])
                            if ev_obj is not None:
                                yield_relation = self._emergency_relation(
                                    vehicle, ev_obj, math.sqrt(best[0]))
                            if yield_relation is not None:
                                rel_factor = self._emergency_yield_factor_for(
                                    vehicle, ev_obj, yield_relation, dt)
                                if yield_relation == 'ONCOMING':
                                    rel_factor = min(rel_factor, self._emergency_yield_factor(
                                        vehicle, best[1], math.sqrt(best[0])))
                                if rel_factor < 1.0:
                                    eva_factor = rel_factor
                                    eva_source = best[1]
                            elif not in_front:
                                # Distance-graded, and not applied to far
                                # opposing traffic — see
                                # EVA_YIELD_FULL_RANGE_M / EVA_OPPOSING_DOT.
                                graded = self._emergency_yield_factor(
                                    vehicle, best[1], math.sqrt(best[0]))
                                if graded < 1.0:
                                    eva_factor = graded
                                    eva_source = best[1]
                if getattr(vehicle, 'type', None) != 'emergency':
                    self._update_emergency_yield_expiry(vehicle, yield_relation is not None)
                # ── end Phase 11 yield ───────────────────────────────────────

                # ── Traffic light compliance ─────────────────────────────
                # Every vehicle (including emergency — preemption above is
                # the intended emergency behavior, not a red-light skip)
                # slows and stops at a RED/committed-YELLOW signal ahead.
                signal_factor = self._signal_speed_factor(vehicle)

                # ── Vehicle-following ────────────────────────────────────
                # Slows for / stops behind the nearest vehicle ahead on the
                # same lane, so queues form at red lights and behind slower
                # traffic without any collision or lane-change logic. Also
                # takes the real-world turn-clearance factor (see
                # _turn_clearance_factor) so a leader that just committed
                # to a turn — and so dropped out of the same-lane lookup
                # above — still gets braked for while its footprint is
                # physically still swinging through the space ahead.
                leader_ = leaders.get(vehicle.id)
                if getattr(vehicle, 'type', None) == 'emergency':
                    # Lane-mates it can pass laterally (pulled aside, enough
                    # clearance) are not its leader -- see
                    # _emergency_following_leader.
                    leader_ = self._emergency_following_leader(vehicle, leader_)
                following_factor = self._following_speed_factor(vehicle, leader_)
                v_pos, v_heading = self._resolve_vehicle_pose(vehicle)
                if v_pos is not None and turning_vehicles_snapshot:
                    following_factor = min(
                        following_factor,
                        self._turn_clearance_factor(vehicle, v_pos, v_heading, turning_vehicles_snapshot),
                    )
                if (v_pos is not None and vehicle.turn_arc is not None
                        and vehicle.turn_arc_gating):
                    following_factor = min(
                        following_factor,
                        self._turning_self_clearance_factor(vehicle, v_pos, v_heading, all_vehicles_snapshot),
                    )
                if v_pos is not None and all_vehicles_snapshot:
                    following_factor = min(
                        following_factor,
                        self._cross_traffic_clearance_factor(vehicle, v_pos, v_heading, all_vehicles_snapshot),
                    )
                new_following_factors[vehicle.id] = following_factor

                # ── Phase 12: ICA yield response ─────────────────────────
                # Multiplier < 1.0 only for the losing side of a genuine,
                # imminent conflict this tick (see _detect_ica_conflicts).
                # Absent from the dict = no conflict = 1.0, same pattern as
                # eva_factor/signal_factor/following_factor above.
                ica_factor = ica_yield_factors.get(vehicle.id, 1.0)
                # Both are "slow to this fraction of free speed", not "stop
                # before that point": reached at a braking rate rather than
                # in one tick (see _slow_to_factor).
                ica_factor = self._slow_to_factor(
                    vehicle, ica_factor, ICA_YIELD_DECEL_MPS2)
                eva_factor = self._slow_to_factor(
                    vehicle, eva_factor, SERVICE_BRAKE_DECEL_MPS2)

                # ── Phase 13: pedestrian yield response ──────────────────
                # Slows/stops for a pedestrian waiting at or crossing the
                # next crosswalk on this vehicle's own road (see
                # _pedestrian_speed_factor for the distance/state logic).
                is_emergency = getattr(vehicle, 'type', None) == 'emergency'
                if is_emergency and v_pos is not None:
                    # Emergency priority: the predicted-path rule with the
                    # emergency policy REPLACES the crosswalk ramp and the
                    # in-lane ramp -- see _emergency_pedestrian_factor. The
                    # turn-arc proximity guard below still applies.
                    pedestrian_factor = self._emergency_pedestrian_factor(
                        vehicle, v_pos, v_heading)
                else:
                    pedestrian_factor = self._pedestrian_speed_factor(vehicle)
                if v_pos is not None:
                    on_uturn = (vehicle.turn_arc is not None
                                and vehicle.turn_arc.get('turn') == 'UTURN')
                    if not is_emergency and not on_uturn:
                        # Not on a U-turn arc (2026-10-16): this rule looks
                        # down a corridor along the INSTANTANEOUS heading,
                        # which sweeps through 180 degrees during a U-turn.
                        # Once U-turns were driven at their real speed (~3 s
                        # instead of ~1 s) it stopped vehicles mid-turn for
                        # pedestrians on the footway the heading happened to
                        # point at, never on the path (seed 4242: 94 ticks
                        # of hard over-yield, detector: no conflict). The
                        # path-based rules below still cover the arc: the
                        # K1 hazard rule samples the arc itself and
                        # _turning_pedestrian_clearance_factor guards the
                        # swept footprint.
                        pedestrian_factor = min(
                            pedestrian_factor,
                            self._pedestrian_in_lane_factor(vehicle, v_pos, v_heading),
                        )
                        # K1: a pedestrian anywhere on the path this vehicle
                        # will actually drive -- crosswalk or not, straight
                        # or mid-turn. See PED_HAZARD_HORIZON_S.
                        pedestrian_factor = min(
                            pedestrian_factor,
                            self._pedestrian_hazard_factor(vehicle, v_pos, v_heading),
                        )
                    if vehicle.turn_arc is not None and vehicle.turn_arc_gating:
                        # Mid-turn the check above is looking down the wrong
                        # corridor -- see _turning_pedestrian_clearance_factor.
                        pedestrian_factor = min(
                            pedestrian_factor,
                            self._turning_pedestrian_clearance_factor(
                                vehicle, v_pos, v_heading),
                        )
                    # Stall recovery: at sustained high pedestrian density a
                    # busy crosswalk can keep the above at a hard 0.0 nearly
                    # continuously (see _pedestrian_yield_recovery_factor) --
                    # this only ever kicks in after a genuinely abnormal,
                    # sustained stall, never for an ordinary brief yield.
                    pedestrian_factor = self._pedestrian_yield_recovery_factor(
                        vehicle, v_pos, v_heading, pedestrian_factor, dt
                    )
                    # A vehicle standing ON a crossing's painted band is
                    # the one arrangement no amount of yielding can
                    # resolve: it is what makes the crossing impassable,
                    # and the pedestrian it traps is the pedestrian
                    # holding it. Clearing the band is the completion of
                    # the yield, not an exception to it -- and it is
                    # granted only when the swept path is verified free.
                    pedestrian_factor = self._crossing_escape_factor(
                        vehicle, v_pos, v_heading, pedestrian_factor,
                        signal_factor, dt
                    )
                new_pedestrian_factors[vehicle.id] = pedestrian_factor

                # Speed BEFORE this tick's factors are applied — the real
                # value the vehicle was travelling at, not a nominal one.
                speed_before_mps = self._vehicle_speed_mps(vehicle)

                # ── Intersection entry gate ──────────────────────────────
                # Held OUT of the clearance group deliberately: a gate hold
                # is guaranteed to release (the box empties, and the hold
                # expires regardless), so it is not a deadlock and must not
                # be arbitrated away — arbitrating it would grant a creep
                # straight into the box the gate exists to keep clear.
                gate_factor = self._intersection_entry_factor(vehicle, dt)

                # ── Crossing entry gate ──────────────────────────────────
                # The same rule applied to pedestrian crossings: do not
                # roll onto the zebra unless the road beyond it has room
                # for the whole vehicle. Grouped with the intersection
                # gate for the same reason -- it releases on its own when
                # the space downstream clears, so it is congestion, not a
                # deadlock, and must not be arbitrated away.
                gate_factor = min(gate_factor,
                                  self._crossing_entry_factor(vehicle, dt))
                # Wait before the line while another vehicle's committed
                # turn arc at the same junction crosses the turn this one is
                # about to make (see _turn_entry_yield_factor). Same group:
                # it releases on its own (the arc moves on, and the hold is
                # time-bounded), so it is not arbitrated.
                gate_factor = min(gate_factor,
                                  self._turn_entry_yield_factor(vehicle, lane_len, dt))
                # Emergency vehicle not (yet) given the box by the arbiter:
                # hold short of the line while a conflicting emergency
                # movement has it. Same group: it releases when that vehicle
                # clears the box, and is bounded (EV_ARB_HOLD_MAX_S).
                if getattr(vehicle, 'type', None) == 'emergency':
                    gate_factor = min(gate_factor,
                                      self._ev_arbiter_entry_factor(vehicle))
                # A turn refused at the line is retried when the vehicle next
                # reaches the line, REFUSED_TURN_HOLD_M away. Left to pull
                # away freely it reached 0.5 m/s in that 5 cm and was stopped
                # dead again, five times a second (measured: 230 ticks above
                # 3.5 m/s^2 in 120 s). It now rolls back up at a crawl
                # instead.
                refused = getattr(vehicle, 'refused_turn_hold', None)
                if (refused is not None and vehicle.turn_arc is None
                        and refused[0] == vehicle.lane_id
                        and self.time - refused[3] <= 1.0):
                    free_ = self._free_speed_mps(vehicle)
                    if free_ > 1e-6:
                        gate_factor = min(gate_factor,
                                          REFUSED_TURN_RETRY_MPS / free_)

                # The vehicle-clearance group is one physical question
                # ("is my path physically occupied?") answered by four
                # overlapping checks, so they combine by MINIMUM, not by
                # product — following_factor already holds that minimum.
                # Cornering speed (never 0, so never a hold).
                turn_factor = self._turn_speed_factor(vehicle, lane_len)

                clearance_factors[vehicle.id] = following_factor
                other_factors[vehicle.id] = min(
                    eva_factor, signal_factor, ica_factor, pedestrian_factor,
                    gate_factor, turn_factor,
                )
                # AI speed advisory: one more NON-vehicle factor in the same
                # min(). It can only lower the result; the validator floors
                # it above 0, so it never excludes a vehicle from deadlock
                # arbitration the way a hard hold would.
                if self.ai_advisories:
                    adv = self.ai_advisories.get(vehicle.id)
                    if adv is not None and adv["expires"] > self.time:
                        ai_other_before[vehicle.id] = other_factors[vehicle.id]
                        other_factors[vehicle.id] = min(
                            other_factors[vehicle.id], adv["factor"])
                pending[vehicle.id] = (
                    vehicle, speed_before_mps, eva_factor, eva_source,
                    ica_factor, pedestrian_factor, signal_factor,
                )
                if getattr(vehicle, 'type', None) == 'emergency':
                    self._emergency_factor_breakdown[vehicle.id] = {
                        "pedestrian": pedestrian_factor,
                        "signal": signal_factor,
                        "vehicle": following_factor,
                        "gate": gate_factor,
                        "ica": ica_factor,
                        "eva": eva_factor,
                        "turn": turn_factor,
                    }
            except Exception as e:
                print(f"   ❌ Vehicle factor error: {e}")

        self._hazard_ped_cache = None
        self._ped_pos_list = None

        # ── Deadlock arbitration (between the passes, by necessity) ──────
        creep_grants = {}
        try:
            creep_grants = self._resolve_deadlocks(dt, clearance_factors, other_factors)
        except Exception as e:
            print(f"   ❌ Deadlock arbitration error: {e}")

        try:
            self._record_progress_diagnostics(clearance_factors, other_factors)
        except Exception as e:
            print(f"   ❌ Progress diagnostics error: {e}")

        # ── PASS 2: apply speed and move ────────────────────────────────
        updated_vehicles = []
        for vehicle in self.vehicles:
            entry = pending.get(vehicle.id)
            if entry is None:
                updated_vehicles.append(vehicle)
                continue
            try:
                (_v, speed_before_mps, eva_factor, eva_source,
                 ica_factor, pedestrian_factor, signal_factor) = entry

                clearance = clearance_factors.get(vehicle.id, 1.0)
                other = other_factors.get(vehicle.id, 1.0)

                grant = creep_grants.get(vehicle.id)
                if grant is not None:
                    # Arbitration winner: creep past the vehicle it was
                    # deadlocked against. `other` is still applied, so a
                    # grant can never walk a vehicle through a red light
                    # or into a pedestrian — it only relaxes the
                    # vehicle-vs-vehicle hold that was mutual.
                    clearance = max(clearance, grant)

                # Binding constraint wins — see the note beside the speed
                # factor constants. Never a product: that both froze
                # vehicles nothing was blocking and, once floored to stop
                # it, overrode real near-contact braking.
                combined = min(clearance, other)
                if vehicle.id in ai_other_before:
                    without_ai = min(clearance, ai_other_before[vehicle.id])
                    if combined < without_ai - 1e-9:
                        lane_ = self.road_network.get_lane(vehicle.lane_id)
                        road_ = (self.road_network.get_road(lane_.road_id)
                                 if lane_ else None)
                        free_mps = (vehicle.base_speed
                                    * self.weather.desired_speed_factor
                                    * (self.road_network.get_road_length(road_)
                                       if road_ else 0.0))
                        self._ai_bound[vehicle.id] = {
                            "tick": self.tick, "time": self.time,
                            "key": self.ai_advisories[vehicle.id]["key"],
                            "speed_before_mps": round(speed_before_mps, 3),
                            "commanded_with_ai_mps": round(free_mps * combined, 3),
                            "commanded_without_ai_mps": round(free_mps * without_ai, 3)}
                if vehicle.id in self._emergency_factor_breakdown:
                    self._set_emergency_state(vehicle, combined, clearance)

                # Commanded speed from the (frozen) safety model. Applied
                # through an acceleration limit that can only ever make the
                # vehicle slower than commanded, never faster — see
                # VEHICLE_MAX_ACCEL_MPS2 for why that direction is safe.
                #
                # Weather scales the DESIRED speed only, and only downward
                # (every profile's desired_speed_factor is <= 1.0, and CLEAR
                # is exactly 1.0). It is applied outside `combined` on
                # purpose: the safety factors decide how much of the target
                # a vehicle may have, weather decides what the target is.
                # Folding weather into `combined` would let a min() pick it
                # as "the binding constraint" and mask a real safety hold.
                weather_speed = self.weather.desired_speed_factor
                vehicle.speed = self._accel_limited_speed(
                    vehicle, vehicle.base_speed * weather_speed * combined, dt)

                # ── Causal V2X ledger ────────────────────────────────────
                # Exactly the factors applied one line above are what gets
                # recorded, so the event panel can never claim a response
                # the simulation did not actually make. See v2x_events.py.
                self._record_v2x_responses(
                    vehicle, speed_before_mps,
                    eva_factor, eva_source, ica_factor, pedestrian_factor,
                    signal_factor,
                )

                old_position = vehicle.position
                old_lane_id = vehicle.lane_id
                arc_ = vehicle.turn_arc
                _l, _r, move_len = self._lane_and_length(vehicle)
                if arc_ is not None and vehicle.position < arc_['end_t'] and move_len > 0:
                    # On a turn arc the lane fraction advances by the arc's
                    # span/length ratio, so the vehicle covers its commanded
                    # distance ALONG THE CURVE (vk.arc_rate_scale).
                    vehicle.position = vk.fraction_after_travel(
                        vehicle.position, arc_, move_len,
                        vehicle.speed * move_len * dt)
                else:
                    vehicle.update(dt)

                # ── Hard stop-line enforcement ───────────────────────────
                # The speed model above decides how fast to go; this
                # decides whether the movement it produced was allowed to
                # happen at all. Applied to the swept interval
                # [old_position, vehicle.position] BEFORE the transition
                # below, because a rejected movement must not then be
                # rewarded with a lane change onto the far side of the
                # junction. See _enforce_signal_stop_line.
                self._enforce_signal_stop_line(vehicle, old_position)

                # ── Intersection lane transition ─────────────────────────
                # Reaching a stop line counts as "the end of the incoming
                # lane at an intersection" (see _try_intersection_transition
                # docstring for why this map's long through-lanes make that
                # the meaningful trigger, not the physical lane-array end).
                transitioned = self._try_intersection_transition(vehicle, old_position)
                if not transitioned and (vehicle.position > 1.0
                                         or vehicle.awaiting_uturn):
                    self._recycle_vehicle(vehicle)
                # Lateral motion after the longitudinal move, then the
                # indicator for the state just reached.
                moved_m = ((vehicle.position - old_position) * move_len
                           if vehicle.lane_id == old_lane_id else 0.0)
                self._advance_lateral(vehicle, dt, moved_m)
                _l, _r, ind_len = self._lane_and_length(vehicle)
                self._update_indicator(vehicle, ind_len)
                updated_vehicles.append(vehicle)
            except Exception as e:
                print(f"   ❌ Vehicle update error: {e}")

        self.vehicles = updated_vehicles
        self._last_following_factors = new_following_factors
        self._last_pedestrian_factors = new_pedestrian_factors

        # Independent compliance measurement for the movement just applied.
        try:
            self.signal_compliance.observe_after(self.vehicles, self.time, self.tick)
        except Exception as e:
            print(f"   ❌ Signal compliance (after) error: {e}")

        # Independent pedestrian-conflict measurement, taken AFTER the
        # movement so the yield factors it compares against are the ones
        # that were actually applied this tick.
        try:
            self.pedestrian_conflict.observe(self)
        except Exception as e:
            # A detector that throws stops counting, and a detector that has
            # stopped counting reports zero of everything -- including zero
            # under-yields, which is what every safety assertion in the repo
            # checks. Swallowing the exception here therefore turned a broken
            # measurement into a perfect score.
            #
            # Found 2026-09-27 by a test whose monkeypatch restore rebound a
            # staticmethod as an instance method: every observe() raised
            # TypeError, this printed a line nobody reads, and the run
            # finished with conflicts_detected = 0 and under_yields = 0.
            #
            # The exception is still not allowed to stop the simulation -- the
            # detector is read-only and must never be able to -- but it is now
            # counted, surfaced on /api/metrics, and asserted to be zero by the
            # tests that rely on the detector's verdict.
            self.pedestrian_conflict.note_observation_error(e)
            print(f"   ❌ Pedestrian conflict detection error: {e}")
        try:
            self.emergency_observer.observe(self)
        except Exception as e:
            print(f"   ❌ Emergency observer error: {e}")

        try:
            self._update_emergency_missions()
        except Exception as e:
            print(f"   ❌ Emergency mission error: {e}")

        # Close out any V2X episode that has gone quiet (see V2XEventLog).
        self.v2x_events.end_tick()

        try:
            self._update_collision_metrics()
        except Exception as e:
            print(f"   ❌ Collision metrics error: {e}")

        try:
            self._maintain_population()
        except Exception as e:
            print(f"   ❌ Population maintenance error: {e}")

        # ── Tick-driven V2X messages (src/v2x_bus.py) ────────────────────
        # Message metrics are counted per transmission round here, from the
        # messages the simulation generated -- no longer per /api/state poll,
        # which made the reported message rate depend on the browser.
        try:
            before = len(self.v2x_bus.rounds)
            self.v2x_bus.step(self)
            for (t, generated, delivered) in self.v2x_bus.rounds[before:]:
                self._msg_total_generated += generated
                self._msg_total_delivered += delivered
                self._msg_log.append((t, generated, delivered))
        except Exception as e:
            print(f"   ❌ V2X bus error: {e}")

        # ── Optional AI stack (src/ai/stack.py) ───────────────────────────
        # Perception -> context -> policy -> validator -> executor. Its
        # output takes effect through the ai_* registries on the NEXT tick.
        if self.ai_stack is not None:
            try:
                self.ai_stack.step(self)
            except Exception as e:
                self.ai_stack_errors += 1
                self.ai_stack_last_error = (f"t={self.time:.2f} "
                                            f"{type(e).__name__}: {e}")
                print(f"   ❌ AI stack error: {e}")

    def _set_emergency_state(self, vehicle, combined, clearance):
        """
        Record an emergency vehicle's driving state from the factors that
        were actually applied this tick (see _emergency_factor_breakdown):

          EMERGENCY_BLOCKED   combined factor 0 -- held by a hard constraint
          EMERGENCY_CAUTION   combined factor below 1 -- slowed by one
          EMERGENCY_PRIORITY  nothing binding -- full emergency speed

        The cause is the binding factor's name. `clearance` is passed in
        rather than read from the breakdown because a deadlock creep grant
        may have relaxed it after the breakdown was taken.
        """
        factors = dict(self._emergency_factor_breakdown.get(vehicle.id, {}))
        factors["vehicle"] = clearance
        cause = min(factors, key=lambda key: factors[key]) if factors else None
        lane = self.road_network.get_lane(vehicle.lane_id)
        road = self.road_network.get_road(lane.road_id) if lane else None
        road_length = self.road_network.get_road_length(road) if road else 0.0
        commanded_mps = (abs(vehicle.base_speed) * road_length * combined
                         * self.weather.desired_speed_factor)
        if combined <= 0.0 or commanded_mps <= EMERGENCY_BLOCKED_SPEED_MPS:
            vehicle.emergency_state = EMERGENCY_BLOCKED
        elif combined < 1.0 - 1e-9:
            vehicle.emergency_state = EMERGENCY_CAUTION
        else:
            vehicle.emergency_state = EMERGENCY_PRIORITY
            cause = None
        vehicle.emergency_cause = cause

    def _emergency_requests_preemption(self, emergency, intersection_id, dist_m):
        """
        Whether this emergency vehicle asks `intersection_id` for priority
        this tick, and why. See EMERGENCY_PREEMPT_ROUTE_RANGE_M.

        Inside EMERGENCY_PREEMPT_RANGE_M: always, unchanged.

        Between that and EMERGENCY_PREEMPT_ROUTE_RANGE_M: only when the
        vehicle is being held up (below EMERGENCY_IMPEDED_SPEED_FRACTION of
        its own free speed) AND its approach at that junction is not already
        green. Both are live conditions, so the request is withdrawn as soon
        as it stops being justified and the junction returns to its plan --
        the "should not hold conflicting traffic after the ambulance has
        passed" requirement is met by the request simply not being renewed.

        Records the reason on self._emergency_preempt_reasons for the metrics
        and the trace; nothing reads it back to decide anything.
        """
        if dist_m <= EMERGENCY_PREEMPT_RANGE_M:
            self._emergency_preempt_reasons[emergency.id] = "in_range"
            return True
        if dist_m > max(EMERGENCY_PREEMPT_ROUTE_RANGE_M, EMERGENCY_PREEMPT_ETA_MAX_RANGE_M):
            self._emergency_preempt_reasons.pop(emergency.id, None)
            return False
        lane = self.road_network.get_lane(emergency.lane_id)
        road = self.road_network.get_road(lane.road_id) if lane else None
        road_length = self.road_network.get_road_length(road) if road else 0.0
        if road_length <= 0:
            return False
        free_mps = abs(emergency.base_speed) * road_length
        if free_mps <= 1e-9:
            return False
        # ETA rule (2026-10-16): ask while the junction can still turn green
        # in time -- the free-speed ETA to the stop line inside
        # EMERGENCY_PREEMPT_LEAD_S (minimum green + yellow + all-red). At
        # 60 m an unimpeded ambulance arrived ~4 s after asking, against up
        # to ~13.5 s of protected intervals, and stopped at the red. The
        # controller's safety sequence is untouched; only the request is
        # earlier.
        # ETA from the speed it is actually doing (an ambulance crawling
        # behind a queue will not be there in 13.5 s -- that case is the
        # impeded rule's below), never above its free speed.
        eta_mps = min(free_mps, abs(self._vehicle_speed_mps(emergency)))
        if dist_m <= min(EMERGENCY_PREEMPT_ETA_MAX_RANGE_M,
                         eta_mps * EMERGENCY_PREEMPT_LEAD_S):
            self._emergency_preempt_reasons[emergency.id] = "eta"
            return True
        if dist_m > EMERGENCY_PREEMPT_ROUTE_RANGE_M:
            self._emergency_preempt_reasons.pop(emergency.id, None)
            return False
        if (abs(self._vehicle_speed_mps(emergency))
                > EMERGENCY_IMPEDED_SPEED_FRACTION * free_mps):
            self._emergency_preempt_reasons.pop(emergency.id, None)
            return False          # running freely: asks for nothing out here
        group = self.road_network.get_lane_group(emergency.lane_id,
                                                intersection_id)
        if not group:
            return False
        if self.intersection_manager.get_signal_state(intersection_id,
                                                      group) == "GREEN":
            self._emergency_preempt_reasons.pop(emergency.id, None)
            return False          # already green: nothing to ask for
        self._emergency_preempt_reasons[emergency.id] = "impeded_on_route"
        return True

    # ------------------------------------------------------------------ #
    # EMERGENCY PRIORITY ARBITRATION (2026-11-10, src/emergency_arbiter.py)
    # ------------------------------------------------------------------ #

    def _ev_inside_junction(self, ev):
        """Junction id whose box this emergency vehicle's body is in (or
        whose turn arc it is still on), else None. "In" starts at the stop
        line: the box radius plus the vehicle's half-length reaches it."""
        arc = getattr(ev, 'turn_arc', None)
        if arc is not None and ev.position < arc['end_t'] and arc.get('intersection_id'):
            return arc['intersection_id']
        last = self.road_network.get_last_stop(ev.lane_id, ev.position)
        if last is None:
            return None
        ix = self.road_network.get_intersection(last[0])
        ipos = getattr(ix, 'position', None) if ix else None
        pos = self._get_vehicle_world_pos(ev)
        if not ipos or not pos:
            return None
        reach = INTERSECTION_ZONE_RADIUS_M + self._vehicle_dimensions(ev)[0] / 2.0
        if math.hypot(pos[0] - ipos[0], pos[1] - ipos[1]) <= reach:
            return last[0]
        # Past its stop line but not yet at the box (a long setback): it has
        # still committed to this junction, not to the next one.
        _p, heading = self._resolve_vehicle_pose(ev)
        if ((ipos[0] - pos[0]) * math.cos(heading)
                + (ipos[1] - pos[1]) * math.sin(heading)) > 0:
            return last[0]
        return None

    def _ev_arbiter_observations(self, requesting):
        """What the arbiter is told about every emergency vehicle this tick:
        where it is relative to its junction, which movement it will make,
        whether its approach is green, and whether it is asking. Read from
        the same state every other rule reads; decides nothing."""
        observations = []
        for v in self.vehicles:
            if getattr(v, 'type', None) != 'emergency':
                continue
            inside = self._ev_inside_junction(v)
            if inside is not None:
                arc = getattr(v, 'turn_arc', None)
                movement = self.ev_arbiter.movement_of(v.id)
                if movement is None:
                    movement = ((arc.get('from_lane'), v.lane_id) if arc is not None
                                else (v.lane_id, v.lane_id))
                observations.append({
                    "vid": v.id, "junction": inside, "inside": True,
                    "group": None, "movement": movement, "dist_m": 0.0,
                    "eta_s": 0.0, "requesting": False, "signal_green": True,
                    "committed": True, "must_go": True,
                    "grant_range_m": 0.0, "speed_mps": abs(self._vehicle_speed_mps(v)),
                    "can_enter": True, "priority": 0})
                continue
            upcoming = self._get_upcoming_signal(v)
            if upcoming is None:
                continue
            ix_id, _t, dist_m = upcoming
            ix = self.road_network.get_intersection(ix_id)
            if ix is None:
                continue
            group = self.road_network.get_lane_group(v.lane_id, ix_id)
            out_id = self._select_outgoing_lane(ix, v.lane_id, v.id)
            speed = abs(self._vehicle_speed_mps(v))
            length = self._vehicle_dimensions(v)[0]
            front_gap = dist_m - length / 2.0
            stopping = self._stopping_distance_m(v, include_margin=False)
            green = (bool(group) and self.intersection_manager.get_signal_state(
                ix_id, group) == 'GREEN')
            # Only the first vehicle in line can be given the box: nothing on
            # its lane between it and the stop line that it cannot pass.
            first_in_line = not any(
                o is not v and v.position < o.position < _t
                and not self._passable_by_emergency(v, o)
                for o in self._lane_order.get(v.lane_id, ()))
            exit_clear = True
            if first_in_line and dist_m <= max(EV_ARB_GRANT_M, stopping + EV_ARB_GRANT_MARGIN_M):
                blocked = self._intersection_exit_blocked(v, ix)
                if blocked and EMERGENCY_EXIT_CORRIDOR_ONLY:
                    blocked = self._emergency_exit_corridor_blocker(v, ix, blocked)
                exit_clear = not blocked
            observations.append({
                "vid": v.id, "junction": ix_id, "inside": False,
                "group": group,
                "movement": (v.lane_id, out_id or v.lane_id),
                "dist_m": dist_m,
                "eta_s": dist_m / max(speed, 1.0),
                "requesting": requesting.get(v.id, (None,))[0] == ix_id,
                "signal_green": green,
                "committed": v.committed_intersection_id == ix_id,
                # Too close to stop before the line at the speed it is doing.
                "must_go": speed > 0.5 and front_gap < stopping,
                "grant_range_m": max(EV_ARB_GRANT_M, stopping + EV_ARB_GRANT_MARGIN_M),
                "speed_mps": speed,
                "can_enter": first_in_line and exit_clear,
                "signal_wait_s": (self.intersection_manager.earliest_green_s(ix_id, group)
                                  if group else None),
                "priority": 0,
            })
        return observations

    def _ev_waiting_its_turn(self, ev):
        """True while another emergency vehicle is the one being served at
        the junction ahead (within EV_ARB_ZONE_M) and this one has not been
        given the box. Always False with a single emergency vehicle.

        Not conditioned on its own light: an ambulance that overtook its
        queue on a green it was not being served on (the plan's own green)
        was stranded across the centre line when that green ended, beside
        the queue it had passed and unable to move back -- in the path of
        the next emergency movement (measured, `mixed_queues`, 25 s)."""
        upcoming = self._get_upcoming_signal(ev)
        if upcoming is None or upcoming[2] > EV_ARB_ZONE_M:
            return False
        served = self.ev_arbiter.served_vehicle(upcoming[0])
        if served is None or served == ev.id:
            return False
        return not self.ev_arbiter.is_granted(ev.id)

    def _ev_movement_path(self, ix, in_lane_id, out_lane_id):
        """World points along an emergency vehicle's movement through `ix`:
        the stop line to TURN_ARC_DISTANCE_M down the outgoing lane, along
        the same Bezier _try_intersection_transition builds for a turn and
        straight along the lane otherwise. Cached: map geometry only."""
        key = (ix.id, in_lane_id, out_lane_id)
        cached = self._ev_path_cache.get(key)
        if cached is not None:
            return cached
        rn = self.road_network
        in_lane, out_lane = rn.get_lane(in_lane_id), rn.get_lane(out_lane_id)
        pts = []
        if in_lane is not None and out_lane is not None:
            in_road, out_road = rn.get_road(in_lane.road_id), rn.get_road(out_lane.road_id)
            in_len, out_len = rn.get_road_length(in_road), rn.get_road_length(out_road)
            stop_t = next((t for i, t in rn.lane_stops.get(in_lane_id, []) if i == ix.id), None)
            if stop_t is not None and in_len > 0 and out_len > 0:
                start = self._lane_world_pos(in_lane, in_road, stop_t)
                end_t = min(0.999, rn.lane_frame_t(out_lane, out_road, ix.position)
                            + TURN_ARC_DISTANCE_M / out_len)
                end = self._lane_world_pos(out_lane, out_road, end_t)
                in_dir = self._lane_direction_vector(in_lane)
                out_dir = self._lane_direction_vector(out_lane)
                if in_lane_id == out_lane_id or in_dir is None or out_dir is None:
                    for i in range(EV_ARB_PATH_SAMPLES + 1):
                        u = i / EV_ARB_PATH_SAMPLES
                        pts.append((start[0] + (end[0] - start[0]) * u,
                                    start[1] + (end[1] - start[1]) * u))
                else:
                    h_in, h_out = vk.turn_handles(start, in_dir, end, out_dir,
                                                  TURN_ARC_DISTANCE_M * 0.5)
                    c1 = [start[0] + in_dir[0] * h_in, start[1] + in_dir[1] * h_in]
                    c2 = [end[0] - out_dir[0] * h_out, end[1] - out_dir[1] * h_out]
                    for i in range(EV_ARB_PATH_SAMPLES + 1):
                        x, z, _h = vk.bezier_point(start, c1, c2, end, i / EV_ARB_PATH_SAMPLES)
                        pts.append((x, z))
        self._ev_path_cache[key] = pts
        return pts

    def _ev_movements_conflict(self, ix_id, mv_a, mv_b):
        """Do two emergency movements through `ix_id` need the same space?
        Same approach lane: no -- that is following, which the following
        rule already orders. Otherwise yes when the two centre paths come
        within EV_ARB_CONFLICT_CLEARANCE_M (two ambulance half-widths plus
        the swept-arc margin) anywhere through the box."""
        if mv_a is None or mv_b is None or mv_a[0] == mv_b[0]:
            return False
        ix = self.road_network.get_intersection(ix_id)
        if ix is None:
            return False
        a = self._ev_movement_path(ix, *mv_a)
        b = self._ev_movement_path(ix, *mv_b)
        if not a or not b:
            return True     # geometry unknown: treat as conflicting
        lim = EV_ARB_CONFLICT_CLEARANCE_M ** 2
        return any((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < lim for p in a for q in b)

    def _ev_arbiter_entry_factor(self, vehicle):
        """Speed factor holding an emergency vehicle short of its stop line
        while the arbiter has not let it into the box (a conflicting
        emergency movement holds or is about to take it). Same ramp and
        resting point as a red light; 1.0 for everyone else."""
        hold = self.ev_arbiter.hold_for(vehicle.id)
        if hold is None:
            return 1.0
        upcoming = self._get_upcoming_signal(vehicle)
        if upcoming is None or upcoming[0] != hold["junction"]:
            return 1.0
        front_gap = upcoming[2] - self._vehicle_dimensions(vehicle)[0] / 2.0
        if front_gap <= SIGNAL_FRONT_BUMPER_GAP_M:
            return 0.0
        approach = max(self._wx_signal_approach_distance_m(vehicle),
                       self._stopping_distance_m(vehicle) + SIGNAL_FRONT_BUMPER_GAP_M)
        if front_gap >= approach:
            return 1.0
        return self._stop_room_factor(vehicle, front_gap - SIGNAL_FRONT_BUMPER_GAP_M)

    def _emergency_exit_lane_ahead(self, emergency):
        """
        (exit_lane_id, junction_t) when `emergency` is within
        EMERGENCY_PREEMPT_RANGE_M of its next junction's stop line and will
        TURN there onto exit_lane_id, else None. junction_t is the
        junction's own position on the exit lane, so "position > junction_t"
        selects exactly the vehicles downstream of the junction on the lane
        the emergency vehicle is about to drive into. See
        EVA_EXIT_CORRIDOR_EXEMPT.
        """
        if getattr(emergency, 'turn_arc', None) is not None:
            return None
        upcoming = self.road_network.get_upcoming_stop(emergency.lane_id, emergency.position)
        if upcoming is None:
            return None
        intersection_id, stop_t = upcoming
        lane = self.road_network.get_lane(emergency.lane_id)
        road = self.road_network.get_road(lane.road_id) if lane else None
        length = self.road_network.get_road_length(road) if road else 0.0
        if length <= 0 or (stop_t - emergency.position) * length > EMERGENCY_PREEMPT_RANGE_M:
            return None
        intersection = self.road_network.get_intersection(intersection_id)
        if intersection is None:
            return None
        out_id = self._select_outgoing_lane(intersection, emergency.lane_id, emergency.id)
        if out_id is None or out_id == emergency.lane_id:
            return None
        out_lane = self.road_network.get_lane(out_id)
        out_road = self.road_network.get_road(out_lane.road_id) if out_lane else None
        if out_road is None:
            return None
        return out_id, self.road_network.lane_frame_t(out_lane, out_road, intersection.position)

    def _emergency_yield_factor(self, vehicle, emergency_id, distance_m):
        """
        How hard `vehicle` yields to the emergency vehicle `emergency_id`,
        given how far away it is and which way each is pointing.

        Returns EVA_YIELD_FACTOR inside EVA_YIELD_FULL_RANGE_M, eases back
        to 1.0 at the edge of the alert range, and returns 1.0 for opposing
        traffic beyond the full-yield band. See EVA_YIELD_FULL_RANGE_M for
        the measured distribution this replaces.

        Grading only ever RAISES the factor (less braking), never lowers
        it, so no vehicle is slowed harder than the flat rule slowed it and
        every other constraint — following distance, signals, ICA,
        pedestrian yielding, intersection entry, clearance — is untouched
        and still applies in full.
        """
        reach = self.v2x_channel.awareness_range_m("EVA", EVA_YIELD_RANGE_M)
        if distance_m >= reach:
            return 1.0

        if distance_m > EVA_YIELD_FULL_RANGE_M:
            # Opposing traffic this far out cannot help by slowing: the two
            # are separating at the sum of their speeds.
            emergency = next((v for v in self.vehicles
                              if v.id == emergency_id), None)
            if emergency is not None:
                _epos, eheading = self._resolve_vehicle_pose(emergency)
                _vpos, vheading = self._resolve_vehicle_pose(vehicle)
                if (eheading is not None and vheading is not None
                        and math.cos(vheading - eheading) < EVA_OPPOSING_DOT):
                    return 1.0

            span = max(1e-6, reach - EVA_YIELD_FULL_RANGE_M)
            ramp = (distance_m - EVA_YIELD_FULL_RANGE_M) / span
            ramp = max(0.0, min(1.0, ramp))
            return EVA_YIELD_FACTOR + (1.0 - EVA_YIELD_FACTOR) * ramp

        return EVA_YIELD_FACTOR

    def _record_v2x_responses(self, vehicle, speed_before_mps,
                              eva_factor, eva_source, ica_factor,
                              pedestrian_factor, signal_factor=1.0):
        """
        Record this tick's message -> response links for one vehicle.

        Only factors strictly below 1.0 are recorded: a factor of 1.0 means
        the message reached the vehicle but changed nothing, which is not a
        response. `speed_after_mps` is read back from the vehicle AFTER
        update() has already assigned its new speed, so the pair of numbers
        in the ledger is the pair the simulation actually used.

        Also populates self._yield_reasons, which /api/state publishes so the
        map can highlight the same vehicles the event panel lists.
        """
        speed_after_mps = self._vehicle_speed_mps(vehicle)
        receiver_pos = self._resolve_vehicle_pose(vehicle)[0]

        if eva_factor < 1.0 and eva_source is not None:
            self._yield_reasons[vehicle.id] = 'EVA'
            self._eva_yielders_by_source[eva_source] = (
                self._eva_yielders_by_source.get(eva_source, 0) + 1)
            self.v2x_events.record_response(
                "EVA", eva_source, self._emergency_label(eva_source),
                responder_id=vehicle.id,
                speed_before_mps=speed_before_mps,
                speed_after_mps=speed_after_mps,
                distance_m=self._separation_m(
                    self._vehicle_pos_by_id(eva_source), receiver_pos),
            )

        if ica_factor < 1.0:
            # _detect_ica_conflicts already resolved who yields to whom this
            # tick; find the conflict this vehicle lost so the ledger names
            # the vehicle that had right of way.
            for conflict in self._active_ica:
                if conflict["receiver_uid"] == vehicle.id:
                    self._yield_reasons.setdefault(vehicle.id, 'ICA')
                    # ICA is addressed to exactly one vehicle (see
                    # _generate_ica: sender_uid -> receiver_uid), so its
                    # reach is 1 by construction rather than by a range
                    # sweep. Recording it keeps the panel from claiming an
                    # alert reached nobody while naming the vehicle that
                    # acted on it.
                    self.v2x_events.note_receivers(
                        "ICA", conflict["sender_uid"],
                        f"Vehicle {conflict['sender_uid']}", receivers=1,
                    )
                    self.v2x_events.record_response(
                        "ICA", conflict["sender_uid"],
                        f"Vehicle {conflict['sender_uid']}",
                        responder_id=vehicle.id,
                        speed_before_mps=speed_before_mps,
                        speed_after_mps=speed_after_mps,
                        distance_m=self._separation_m(
                            self._vehicle_pos_by_id(conflict["sender_uid"]),
                            receiver_pos),
                        detail={
                            "intersection_id": conflict["intersection_id"],
                            "ttc_s":           conflict["ttc_s"],
                            "severity":        conflict["severity"],
                        },
                    )
                    break

        # SPaT -> signal decision. The fourth causal chain, and until now
        # the only one missing from the ledger: SPaT was broadcast every
        # tick and a vehicle braking for its own red/yellow was never
        # linked to it. Recorded only when (a) the signal factor is what
        # actually reduced this vehicle's speed this tick and (b) the
        # vehicle is inside SPAT_RANGE_M of that junction, i.e. the SPaT
        # reached it. `awareness` states the caveat an evaluator needs: a
        # driver can also SEE the light, so this records that the
        # decision matched the delivered signal state, not that V2X was
        # the only way it could have been made.
        if signal_factor < 1.0:
            upcoming = self._get_upcoming_signal(vehicle)
            if upcoming is not None:
                iid, _t, dist_m = upcoming
                ix = self.road_network.get_intersection(iid)
                ipos = getattr(ix, 'position', None) if ix else None
                sep = self._separation_m(ipos, receiver_pos) if ipos else None
                if sep is not None and sep <= SPAT_RANGE_M:
                    group = self.road_network.get_lane_group(vehicle.lane_id, iid)
                    state = self.intersection_manager.get_signal_state(iid, group)
                    self._yield_reasons.setdefault(vehicle.id, 'SPAT')
                    self.v2x_events.record_response(
                        "SPAT", f"signal:{iid}", f"Signal {iid}",
                        responder_id=vehicle.id,
                        speed_before_mps=speed_before_mps,
                        speed_after_mps=speed_after_mps,
                        response=("STOP" if signal_factor <= 0.0 else "SLOW"),
                        distance_m=sep,
                        detail={
                            "intersection_id": iid,
                            "approach_group":  group,
                            "signal_state":    state,
                            "distance_to_stop_line_m": round(dist_m, 2),
                            "awareness": ("SPaT-delivered; the signal is "
                                          "also visible without V2X"),
                        },
                    )

        if pedestrian_factor < 1.0:
            ped = self._pedestrian_causing_yield(vehicle)
            if ped is not None:
                self._yield_reasons.setdefault(vehicle.id, 'PVM')
                self.v2x_events.record_response(
                    "PVM", ped.id, f"Pedestrian {ped.id}",
                    responder_id=vehicle.id,
                    speed_before_mps=speed_before_mps,
                    speed_after_mps=speed_after_mps,
                    distance_m=self._separation_m(
                        self._pedestrian_world_pos(ped)[0], receiver_pos),
                    detail={
                        "crossing_id": ped.crosswalk_id,
                        "ped_state":   ped.state,
                        "hazard": (self._ped_hazards.get(vehicle.id) or {}).get("kind"),
                    },
                )

    # ------------------------------------------------------------------ #
    # DRIVING REALISM: turns, indicators (2026-10-16)                     #
    # ------------------------------------------------------------------ #

    def _init_realism_state(self):
        """Counters and per-tick tables of the 2026-10-16 realism layer."""
        # Stall releases that rolled the turn back onto the incoming lane
        # (zero displacement) instead of dropping the arc (a jump).
        self.turn_arc_stall_rollbacks = 0
        self.turn_entry_yields = 0
        self.refused_turn_arc_holds = 0
        self.lateral_maneuvers_started = {}
        self.lateral_maneuvers_completed = {}
        self.lateral_maneuver_refusals = {}
        self.emergency_yield_episodes = 0
        self.emergency_yield_cleared = 0
        self.emergency_yield_expired = 0
        # Ticks of time-based corridor shift while held (_stationary_corridor_step),
        # and crossing-gate holds lifted because the stationary vehicle beyond
        # the zebra was already passable through the corridor
        # (_emergency_crossing_blocker).
        self.stationary_corridor_prep_ticks = 0
        self.emergency_crossing_passable_releases = 0
        # Braking commands applied at once because the vehicle could not stop
        # in the room it had at FULL_BRAKE_DECEL_MPS2 (_stop_room_factor).
        self.brake_overrides = 0
        self._tick_dt = 1.0 / 60.0
        self._lane_order = {}
        self._corridor_bounds = {}
        self._emergency_passing = {}

    def realism_metrics(self):
        """What the realism layer did, as counts (reported on /api/metrics)."""
        return {
            "lateral_maneuvers_started": dict(self.lateral_maneuvers_started),
            "lateral_maneuvers_completed": dict(self.lateral_maneuvers_completed),
            "lateral_maneuver_refusals": dict(self.lateral_maneuver_refusals),
            "emergency_yield_episodes": self.emergency_yield_episodes,
            "emergency_yield_cleared": self.emergency_yield_cleared,
            "emergency_yield_expired": self.emergency_yield_expired,
            "stationary_corridor_prep_ticks": self.stationary_corridor_prep_ticks,
            "emergency_crossing_passable_releases": self.emergency_crossing_passable_releases,
            "brake_overrides": self.brake_overrides,
            "turn_arc_stall_rollbacks": self.turn_arc_stall_rollbacks,
            "turn_entry_yields": self.turn_entry_yields,
            "refused_turn_arc_holds": self.refused_turn_arc_holds,
            "vehicles_pulled_aside_now": sum(
                1 for v in self.vehicles if v.lateral_offset > 0.15),
            "vehicles_in_emergency_yield_now": sum(
                1 for v in self.vehicles if v.emergency_yield is not None),
        }

    @staticmethod
    def _turn_direction(in_dir, out_dir):
        """'LEFT' / 'RIGHT' for a turn from travel direction `in_dir` to
        `out_dir`, from geometry in the canvas frame (x right, z DOWN): a
        positive cross product is a clockwise turn on screen, i.e. a RIGHT
        turn for the driver. Computed here rather than read from
        _legal_movements' movement names, which use the opposite (z-up)
        convention."""
        cross = in_dir[0] * out_dir[1] - in_dir[1] * out_dir[0]
        return 'RIGHT' if cross > 0 else 'LEFT'

    def _arc_turn_speed(self, vehicle, arc):
        """Bounded speed (m/s) for driving `arc`: curvature-limited at
        TURN_LATERAL_ACCEL_MPS2 (emergency vehicles
        EMERGENCY_TURN_LATERAL_ACCEL_MPS2); a U-turn is UTURN_SPEED_MPS."""
        if arc is None:
            return TURN_MAX_SPEED_MPS
        if arc.get('turn') == 'UTURN':
            return UTURN_SPEED_MPS
        k = vk.bezier_max_curvature(arc['s'], arc['c1'], arc['c2'], arc['e'])
        a_lat = (EMERGENCY_TURN_LATERAL_ACCEL_MPS2
                 if getattr(vehicle, 'type', None) == 'emergency'
                 else TURN_LATERAL_ACCEL_MPS2)
        return vk.curvature_speed(k, a_lat, TURN_MIN_SPEED_MPS, TURN_MAX_SPEED_MPS)

    def _turn_speed_factor(self, vehicle, road_length):
        """
        Speed factor (0-1] for cornering: plan a deceleration
        (TURN_APPROACH_DECEL_MPS2) down to the coming turn's curvature speed,
        hold it along the arc, and let the ordinary acceleration limit bring
        the vehicle back up afterwards. Also slows a vehicle running up to a
        dead end for its U-turn. Never 0, so it is never a hold and never
        takes a vehicle out of deadlock arbitration.
        """
        if road_length <= 0:
            return 1.0
        free_mps = abs(vehicle.base_speed) * road_length * self.weather.desired_speed_factor
        if free_mps <= 1e-6:
            return 1.0
        arc = getattr(vehicle, 'turn_arc', None)
        if arc is not None:
            v_turn = arc.get('v_turn')
            if v_turn is None:
                return 1.0
            return max(1e-3, min(1.0, v_turn / free_mps))
        reach = ((free_mps ** 2 - TURN_MIN_SPEED_MPS ** 2)
                 / (2.0 * TURN_APPROACH_DECEL_MPS2)) + 5.0
        best = 1.0
        turn = self._predicted_turn_path(vehicle, road_length, reach)
        if turn is not None:
            dist_m, geom = turn
            v_turn = geom.get('v_turn')
            if v_turn is not None:
                front = max(0.0, dist_m - self._vehicle_dimensions(vehicle)[0] / 2.0)
                # Down to the corner speed by the corner. A turn that only
                # becomes known close in (the route is chosen at the junction)
                # is braked for at the rate the distance left needs, not
                # dropped onto the approach curve in one tick.
                best = min(best, self._stop_room_factor(
                    vehicle, front, target_mps=v_turn,
                    decel=TURN_APPROACH_DECEL_MPS2))
        elif self.road_network.get_upcoming_stop(vehicle.lane_id, vehicle.position) is None:
            # Running to the end of the lane: _recycle_vehicle turns it round.
            to_end = (1.0 - vehicle.position) * road_length - self._vehicle_dimensions(vehicle)[0] / 2.0
            if to_end < reach:
                best = min(best, self._stop_room_factor(
                    vehicle, max(0.0, to_end), target_mps=UTURN_SPEED_MPS,
                    decel=TURN_APPROACH_DECEL_MPS2))
        return max(1e-3, min(1.0, best))

    def _turn_entry_yield_factor(self, vehicle, road_length, dt):
        """
        Speed factor (0-1) for a vehicle APPROACHING a junction it will turn
        at: hold short of the stop line while another vehicle's committed turn
        arc at the same junction would cross the turn this one is about to
        make. "A vehicle already in the junction has the right of way over one
        that has not entered" (_turn_arc_is_clear) -- applied before the line
        instead of at it.

        Why it is needed (2026-10-16, seed 5, 70 v / 40 p): two opposing
        left-turners reached intersection_main on the same green.
        vehicle_0015 committed first; vehicle_0037's turn was then refused at
        the line (its arc met 0015's) and, on a lane that continues straight,
        the long-standing fallback for a refused turn is to drive straight on
        -- across 0015's path, into the box. They met mid-junction and the box
        locked for the rest of the run (378 s). With turns driven at their
        real speed a turning vehicle is in the box ~2.5x longer than before,
        which is what made this reachable.

        Bounded: TURN_ENTRY_YIELD_MAX_HOLD_S per episode, after which the
        pre-existing behaviour applies again -- a hold that never ends would
        itself be a blocker.
        """
        if vehicle.turn_arc is not None or road_length <= 0:
            vehicle._turn_yield_since = None
            return 1.0
        turn = self._predicted_turn_path(vehicle, road_length, TURN_ENTRY_YIELD_LOOKAHEAD_M)
        if turn is None or turn[1].get("arc") is None or not turn[1].get("arc_len"):
            vehicle._turn_yield_since = None
            return 1.0
        dist_m, geom = turn
        upcoming = self.road_network.get_upcoming_stop(vehicle.lane_id, vehicle.position)
        if upcoming is None:
            return 1.0
        junction = upcoming[0]
        length, width = self._vehicle_dimensions(vehicle)
        my_speed = max(abs(self._vehicle_speed_mps(vehicle)), 1.0)
        my_eta = dist_m / my_speed

        def arc_samples(arc_pts, lut_, arc_len):
            out = []
            for i in range(TURN_ARC_SWEEP_SAMPLES + 1):
                t = vk.bezier_t_at_length(lut_, arc_len * i / TURN_ARC_SWEEP_SAMPLES)
                x, z, h = vk.bezier_point(arc_pts[0], arc_pts[1], arc_pts[2], arc_pts[3], t)
                out.append(([x, z], h if h is not None else 0.0))
            return out

        # The remaining swept path of everyone it must give way to:
        #   * vehicles already ON a committed arc through this junction;
        #   * vehicles APPROACHING this junction to make a turn that crosses
        #     this one and that get there first (smaller ETA to their own
        #     line; ties by id). Without the second, two turners reaching
        #     their lines on the same tick raced: one committed, the other was
        #     already at its line with its nose in the box -- which then held
        #     the first one's arc (seed 5, intersection_far_north, 394 s).
        paths = []
        for o in self.vehicles:
            if o is vehicle:
                continue
            o_arc = getattr(o, 'turn_arc', None)
            if o_arc is not None:
                if (not getattr(o, 'turn_arc_gating', True)
                        or o_arc.get('intersection_id') != junction
                        or o.position >= o_arc['end_t']):
                    continue
                o_start = max(o.position, o_arc['start_t'])
                pts = []
                for j in range(TURN_ARC_SWEEP_SAMPLES + 1):
                    f = o_start + (o_arc['end_t'] - o_start) * (j / TURN_ARC_SWEEP_SAMPLES)
                    ox, oz, oh = vk.arc_point_at_fraction(o_arc, f)
                    pts.append(([ox, oz], oh if oh is not None else 0.0))
                paths.append((o, pts))
                continue
            o_up = self.road_network.get_upcoming_stop(o.lane_id, o.position)
            if o_up is None or o_up[0] != junction:
                continue
            _ol, _or, o_len = self._lane_and_length(o)
            o_turn = self._predicted_turn_path(o, o_len, TURN_ENTRY_YIELD_LOOKAHEAD_M)
            if o_turn is None or o_turn[1].get("arc") is None or not o_turn[1].get("arc_len"):
                continue
            o_speed = abs(self._vehicle_speed_mps(o))
            # Only a vehicle that can actually go next: first in its queue
            # (nobody between it and its line) and either moving or on green.
            ahead_of_o = [m for m in self._lane_order.get(o.lane_id, ())
                          if m is not o and o.position < m.position < o_up[1]]
            if ahead_of_o:
                continue
            o_group = self.road_network.get_lane_group(o.lane_id, junction)
            if (o_speed < 0.5 and o_group
                    and self.intersection_manager.get_signal_state(junction, o_group) != 'GREEN'):
                continue
            o_eta = o_turn[0] / max(o_speed, 1.0)
            if (o_eta, o.id) >= (my_eta, vehicle.id):
                continue        # this one arrives first: the other gives way
            g = o_turn[1]
            paths.append((o, arc_samples(g["arc"], g["lut"], g["arc_len"])))
        # Gap acceptance, seen from the approach (2026-11-16): the vehicles
        # driving STRAIGHT through that the commit check
        # (_turn_arc_is_clear / _through_traffic_paths) would refuse this turn
        # for. Without this the refusal came only AT the line -- a car arrived
        # at corner speed and was stopped dead (8 of the 30 one-tick speed
        # steps left in a 60 s census). The same projection as the commit
        # check, taken from where everyone is now; it only matters inside this
        # vehicle's own braking distance, where "now" is all but "then".
        through = []
        if dist_m - length / 2.0 <= TURN_ENTRY_THROUGH_LOOKAHEAD_M:
            through = self._through_traffic_paths(
                vehicle, {'start_t': 0.0, 'end_t': 0.0,
                          'length_m': geom["arc_len"],
                          'from_lane': vehicle.lane_id}, junction)
        if not paths and not through:
            vehicle._turn_yield_since = None
            return 1.0
        mine = arc_samples(geom["arc"], geom["lut"], geom["arc_len"])
        conflict = False
        for op, oh, olen, owid in through:
            if any(self._rect_rect_gap(mp, mh, length, width, op, oh, olen, owid)
                   < TURN_ARC_SWEEP_CLEARANCE_M for mp, mh in mine):
                conflict = True
                break
        for o, pts in (() if conflict else paths):
            olen, owid = self._vehicle_dimensions(o)
            for op, oh in pts:
                for mp, mh in mine:
                    if self._rect_rect_gap(mp, mh, length, width, op, oh,
                                           olen, owid) < TURN_ARC_SWEEP_CLEARANCE_M:
                        conflict = True
                        break
                if conflict:
                    break
            if conflict:
                break
        if not conflict:
            vehicle._turn_yield_since = None
            return 1.0
        since = getattr(vehicle, '_turn_yield_since', None)
        if since is None:
            since = self.time
            vehicle._turn_yield_since = since
            self.turn_entry_yields += 1
        if self.time - since >= TURN_ENTRY_YIELD_MAX_HOLD_S:
            return 1.0
        front_gap = dist_m - length / 2.0
        if front_gap <= SIGNAL_FRONT_BUMPER_GAP_M:
            # Already past the point it would have waited at: brake to rest
            # before its centre reaches the line (where the turn would be
            # committed), rather than stop in one tick.
            return self._brake_to_rest_factor(vehicle, dist_m - TURN_YIELD_LATE_MARGIN_M)
        return self._stop_room_factor(vehicle, front_gap - SIGNAL_FRONT_BUMPER_GAP_M)

    def _planned_turn_indicator(self, vehicle, road_length):
        """'LEFT'/'RIGHT' if this vehicle is close enough to a junction it will
        turn at (INDICATOR_TURN_LEAD_M / _S) or on the arc itself, 'LEFT' when
        running up to a dead-end U-turn, else None."""
        arc = getattr(vehicle, 'turn_arc', None)
        if arc is not None and vehicle.position >= arc['end_t']:
            arc = None        # driven to its end; cleared at the next pose read
        if arc is not None:
            turn = arc.get('turn')
            return 'LEFT' if turn == 'UTURN' else turn
        if road_length <= 0:
            return None
        speed = abs(self._vehicle_speed_mps(vehicle))
        lead = max(INDICATOR_TURN_LEAD_M, speed * INDICATOR_TURN_LEAD_S)
        turn = self._predicted_turn_path(vehicle, road_length, lead)
        if turn is not None:
            return turn[1].get('turn')
        if (self.road_network.get_upcoming_stop(vehicle.lane_id, vehicle.position) is None
                and (1.0 - vehicle.position) * road_length < lead
                and getattr(vehicle, 'type', None) is not None):
            return 'LEFT'
        return None

    def _set_indicator(self, vehicle, state, reason):
        if state != vehicle.indicator:
            vehicle.indicator = state
            vehicle.indicator_since = self.time
        vehicle.indicator_reason = reason if state else None

    def _update_indicator(self, vehicle, road_length):
        """Lateral manoeuvres signal first (they are what is happening right
        now), then the planned turn; otherwise the indicator is off. Called
        after this tick's movement, so it describes the state drawn."""
        man = vehicle.lateral_maneuver
        if man is not None and man.get('indicator'):
            self._set_indicator(vehicle, man['indicator'], man['kind'])
            return
        turn = self._planned_turn_indicator(vehicle, road_length)
        self._set_indicator(vehicle, turn, 'turn' if turn else None)

    # ------------------------------------------------------------------ #
    # DRIVING REALISM: lateral manoeuvres & emergency corridor            #
    # ------------------------------------------------------------------ #

    def _lane_and_length(self, vehicle):
        lane = self.road_network.get_lane(vehicle.lane_id)
        road = self.road_network.get_road(lane.road_id) if lane else None
        length = self.road_network.get_road_length(road) if road else 0.0
        return lane, road, length

    def _reset_lateral_state(self, vehicle):
        """Centred on the lane, nothing in progress (after a turn commit or
        a U-turn: the arc carries the vehicle from wherever it was drawn)."""
        vehicle.lateral_offset = 0.0
        vehicle.lateral_velocity = 0.0
        vehicle.lateral_slope = 0.0
        vehicle.lateral_maneuver = None
        vehicle.corridor_target = 0.0

    def _yield_creeping(self, vehicle):
        """True while the vehicle is executing an emergency pull-aside past
        its signalling phase (it may then creep into the space it needs)."""
        man = getattr(vehicle, 'lateral_maneuver', None)
        return (man is not None and man.get('kind') == 'pull_aside'
                and self.time >= man.get('signal_until', 0.0)
                and getattr(vehicle, 'emergency_yield', None) is not None)

    def _kerb_pull_offset(self, vehicle, lane):
        """Furthest a vehicle can move towards its near-side kerb inside its
        own lane (body LANE_KERB_MARGIN_M short of the lane edge)."""
        width = self._vehicle_dimensions(vehicle)[1]
        lane_w = getattr(lane, 'width', None) or 3.5
        return max(0.0, lane_w / 2.0 - width / 2.0 - LANE_KERB_MARGIN_M)

    @staticmethod
    def _planned_offsets(vehicle):
        """(min, max) lateral offset this vehicle occupies now or is moving
        to: a manoeuvre in progress occupies everything between where the
        vehicle is now and its target (the source side it has already left
        is free again), and an emergency vehicle its corridor target."""
        cur = vehicle.lateral_offset
        lo = hi = cur
        man = vehicle.lateral_maneuver
        if man is not None:
            lo, hi = min(lo, man['to']), max(hi, man['to'])
        if getattr(vehicle, 'type', None) == 'emergency':
            tgt = vehicle.corridor_target
            lo, hi = min(lo, tgt), max(hi, tgt)
        return lo, hi

    @staticmethod
    def _lateral_target(vehicle):
        """Offset the vehicle is moving to (current one if none)."""
        man = getattr(vehicle, 'lateral_maneuver', None)
        if man is not None:
            return man['to']
        if getattr(vehicle, 'type', None) == 'emergency':
            return getattr(vehicle, 'corridor_target', 0.0) or 0.0
        return getattr(vehicle, 'lateral_offset', 0.0) or 0.0

    def _lateral_band(self, vehicle):
        lo, hi = self._planned_offsets(vehicle)
        half_w = self._vehicle_dimensions(vehicle)[1] / 2.0
        return lo - half_w, hi + half_w

    def _start_lateral_maneuver(self, vehicle, kind, target, indicator,
                                pre_signal_s, ev_id=None, length_m=None):
        """
        Plan a lateral move from the current offset to `target` as a PATH
        over forward distance, not a timed slide: offset y(s) for s the
        distance driven since the move began. From rest (no lateral slope)
        the path is the quintic smoothstep -- zero slope and curvature at
        both ends; a re-plan part-way through a move (the emergency vehicle's
        corridor) is a cubic Hermite that starts with the CURRENT slope, so
        the heading never steps. Heading = lane heading + atan(dy/ds): a
        vehicle that stops mid-move keeps its body angle, exactly as a car
        does, and a vehicle that is not moving forwards does not move
        sideways.

        Path length: what LATERAL_MAX_YAW allows at minimum, else the
        distance covered in the nominal 2-4 s at the current speed.

        The record carries what the brief asks a lane change to have:
        source/target lane (the same lane on this map -- no road has two
        lanes in one direction), source/target offset, progress 0 -> 1, start
        time, expected duration, the turn signal and why. Lateral movement
        only begins once the indicator has run for `pre_signal_s`.
        """
        delta = target - vehicle.lateral_offset
        nominal_s = max(LATERAL_MIN_DURATION_S,
                        min(LATERAL_MAX_DURATION_S, 1.6 + 1.6 * abs(delta)))
        speed = max(abs(self._vehicle_speed_mps(vehicle)), YIELD_CREEP_SPEED_MPS)
        min_len = max(2.0, vk.min_travel_for_lateral(delta, LATERAL_MAX_YAW_RAD))
        if length_m is None:
            length_m = max(min_len, speed * nominal_s)
        length_m = max(min_len * 0.999, length_m)
        slope0 = getattr(vehicle, 'lateral_slope', 0.0) or 0.0
        vehicle.lateral_maneuver = {
            'kind': kind,
            'from': vehicle.lateral_offset,
            'to': target,
            'slope0': slope0,
            'length_m': round(length_m, 3),
            'travelled_m': 0.0,
            'progress': 0.0,
            'start_time': round(self.time, 3),
            'signal_until': self.time + pre_signal_s,
            'duration_s': round(length_m / speed, 3),
            'indicator': indicator,
            'source_lane': vehicle.lane_id,
            'target_lane': vehicle.lane_id,
            'ev_id': ev_id,
        }
        self.lateral_maneuvers_started[kind] = self.lateral_maneuvers_started.get(kind, 0) + 1

    @staticmethod
    def _maneuver_offset_and_slope(man, p):
        """(offset, d offset / d s) at progress p of a lateral manoeuvre."""
        y0, y1, D = man['from'], man['to'], man['length_m']
        m0 = man.get('slope0', 0.0) or 0.0
        if abs(m0) < 1e-6:
            return (y0 + (y1 - y0) * vk.quintic(p),
                    (y1 - y0) * vk.quintic_rate(p) / D)
        p2, p3 = p * p, p * p * p
        h00, h10, h01 = 2 * p3 - 3 * p2 + 1, p3 - 2 * p2 + p, -2 * p3 + 3 * p2
        d00, d10, d01 = 6 * p2 - 6 * p, 3 * p2 - 4 * p + 1, -6 * p2 + 6 * p
        y = h00 * y0 + h10 * D * m0 + h01 * y1
        dy = (d00 * y0 + d10 * D * m0 + d01 * y1) / D
        return y, dy

    def _advance_lateral(self, vehicle, dt, travelled_m=None):
        """
        Lateral motion for this tick, AFTER the longitudinal move, along the
        manoeuvre's distance-parameterised path. `travelled_m` is how far the
        vehicle moved forwards this tick (0 if it did not move).
        """
        if travelled_m is None:
            _lane, _road, length = self._lane_and_length(vehicle)
            travelled_m = abs(vehicle.speed) * length * dt if length else 0.0
        old = vehicle.lateral_offset
        man = vehicle.lateral_maneuver
        if vehicle.turn_arc is not None:
            vehicle.lateral_velocity = 0.0
            vehicle.lateral_slope = 0.0
            return
        if getattr(vehicle, 'type', None) == 'emergency':
            self._replan_corridor_maneuver(vehicle)
            man = vehicle.lateral_maneuver
        if man is None:
            vehicle.lateral_velocity = 0.0
            return
        if self.time < man['signal_until']:
            vehicle.lateral_velocity = 0.0
            return
        if (getattr(vehicle, 'type', None) == 'emergency'
                and self._stationary_corridor_step(vehicle, man, dt)):
            return
        prev_travelled = man['travelled_m']
        man['travelled_m'] += max(0.0, travelled_m)
        p = min(1.0, man['travelled_m'] / max(1e-6, man['length_m']))
        new, slope = self._maneuver_offset_and_slope(man, p)
        if p >= 1.0:
            new, slope = man['to'], 0.0
        if (getattr(vehicle, 'type', None) == 'emergency'
                and not self._lateral_step_is_safe(vehicle, new, slope)):
            # The sideways part of this tick's motion would close an
            # already-tight gap to another vehicle: hold the lateral path
            # where it is (it resumes from here once clear). See
            # EMERGENCY_LATERAL_CONTACT_MARGIN_M.
            man['travelled_m'] = prev_travelled
            vehicle.lateral_velocity = 0.0
            self.emergency_lateral_holds += 1
            return
        man['progress'] = round(p, 4)
        if p >= 1.0:
            vehicle.lateral_maneuver = None
            self.lateral_maneuvers_completed[man['kind']] = (
                self.lateral_maneuvers_completed.get(man['kind'], 0) + 1)
        vehicle.lateral_offset = new
        vehicle.lateral_slope = slope
        vehicle.lateral_velocity = (new - old) / dt if dt > 0 else 0.0

    def _lateral_step_is_safe(self, vehicle, new_offset, new_slope):
        """Would moving this vehicle's body to (new_offset, new_slope) --
        offset AND body angle, so the rear swing of a yawed body counts --
        bring it within EMERGENCY_LATERAL_CONTACT_MARGIN_M of another vehicle
        while making that gap smaller than it already is? Same test as
        _creep_is_safe (an already-tight gap may open, never close)."""
        pos_now, h_now = self._resolve_vehicle_pose(vehicle)
        if pos_now is None:
            return True
        prev = (vehicle.lateral_offset, vehicle.lateral_slope)
        vehicle.lateral_offset, vehicle.lateral_slope = new_offset, new_slope
        try:
            pos_new, h_new = self._resolve_vehicle_pose(vehicle)
        finally:
            vehicle.lateral_offset, vehicle.lateral_slope = prev
        if pos_new is None:
            return True
        length, width = self._vehicle_dimensions(vehicle)
        reach = math.hypot(length / 2.0, width / 2.0) + 6.0
        for other in self.vehicles:
            if other is vehicle:
                continue
            opos, oh = self._resolve_vehicle_pose(other)
            if (opos is None or abs(opos[0] - pos_now[0]) > reach
                    or abs(opos[1] - pos_now[1]) > reach):
                continue
            ol, ow = self._vehicle_dimensions(other)
            gap_new = self._rect_rect_gap(pos_new, h_new, length, width, opos, oh, ol, ow)
            if gap_new >= EMERGENCY_LATERAL_CONTACT_MARGIN_M:
                continue
            gap_now = self._rect_rect_gap(pos_now, h_now, length, width, opos, oh, ol, ow)
            if gap_new < gap_now - 1e-6:
                return False
        return True

    def _stationary_corridor_step(self, ev, man, dt):
        """
        One tick of time-based corridor preparation for a held emergency
        vehicle (see EMERGENCY_STATIONARY_PREP_SPEED_MPS). Returns True if it
        handled this tick's lateral motion, False to leave the ordinary
        distance-based path in charge (which, stationary, does not move).

        Permitted only when ALL hold, re-checked every tick:
          * the vehicle is (nearly) stationary and the manoeuvre is a move
            INTO the corridor towards the planner's current target;
          * the corridor is active (something ahead or alongside needs it)
            and the target lies inside the planner's bounds this tick -- its
            kerb/centre-line limit and its projection of oncoming traffic;
          * the body is not on a pedestrian crossing band and not inside a
            junction's approach box;
          * the strip between the body and the target, plus
            PASS_LATERAL_CLEARANCE_M beyond it, is clear of every vehicle
            (lane-mates included) and every pedestrian.
        Anything failing stops lateral motion at once, where it is.
        """
        if abs(self._vehicle_speed_mps(ev)) >= EMERGENCY_STATIONARY_PREP_SPEED_MPS:
            return False
        if man.get('kind') != 'corridor' or abs(man['to'] - ev.corridor_target) > 1e-6:
            return False
        bounds = self._corridor_bounds.get(ev.id)
        if bounds is None:
            return False
        lo, hi, need, alongside = bounds
        target = man['to']
        if not (need or alongside) or not (lo - 1e-6 <= target <= hi + 1e-6):
            return False
        cur = ev.lateral_offset
        delta = target - cur
        if abs(delta) < 1e-3 and abs(getattr(ev, 'lateral_slope', 0.0) or 0.0) < 1e-4:
            return False
        band = self._crossing_band_state(ev)
        if band is not None and abs(band[2]) < CROSSING_BAND_HALF_DEPTH_M + band[3]:
            return False
        pos, _h = self._resolve_vehicle_pose(ev)
        if pos is None or self._near_junction(pos) is not None:
            return False
        frame = self._lane_frame(ev)
        if frame is None:
            return False
        ev_len, ev_w = self._vehicle_dimensions(ev)
        if delta < 0:
            lat_lo = target - ev_w / 2.0 - PASS_LATERAL_CLEARANCE_M
            lat_hi = cur - ev_w / 2.0
        else:
            lat_lo = cur + ev_w / 2.0
            lat_hi = target + ev_w / 2.0 + PASS_LATERAL_CLEARANCE_M
        if self._strip_blocker(ev, frame, -ev_len / 2.0 - 0.5, ev_len / 2.0 + 0.5,
                               lat_lo, lat_hi, skip_lane_mates=False) is not None:
            ev.lateral_velocity = 0.0
            return True
        # Lateral speed: ramped up and down at EMERGENCY_LATERAL_ACCEL_MPS2,
        # capped at EMERGENCY_STATIONARY_LATERAL_MPS.
        remaining = abs(delta)
        direction = 1.0 if delta > 0 else -1.0
        v_prev = ev.lateral_velocity * direction
        v = min(EMERGENCY_STATIONARY_LATERAL_MPS,
                max(0.0, v_prev) + EMERGENCY_LATERAL_ACCEL_MPS2 * dt,
                math.sqrt(2.0 * EMERGENCY_LATERAL_ACCEL_MPS2 * remaining))
        step = min(remaining, v * dt)
        new = cur + direction * step
        # Straighten any body angle left from a move that stopped part-way.
        yaw = math.atan(getattr(ev, 'lateral_slope', 0.0) or 0.0)
        max_dyaw = math.radians(EMERGENCY_STATIONARY_YAW_RATE_DPS) * dt
        yaw -= max(-max_dyaw, min(max_dyaw, yaw))
        slope = math.tan(yaw)
        ev.lateral_offset = new
        ev.lateral_slope = slope
        ev.lateral_velocity = (new - cur) / dt if dt > 0 else 0.0
        if abs(target - new) < 1e-3 and abs(slope) < 1e-4:
            ev.lateral_offset, ev.lateral_slope = target, 0.0
            ev.lateral_maneuver = None
            self.lateral_maneuvers_completed[man['kind']] = (
                self.lateral_maneuvers_completed.get(man['kind'], 0) + 1)
        else:
            # Re-based where the body now is, so the distance-based path
            # carries on from here, with the current slope, once it moves.
            man['from'] = new
            man['slope0'] = slope
            man['travelled_m'] = 0.0
            man['progress'] = 0.0
            man['length_m'] = round(max(
                vk.min_travel_for_lateral(target - new, LATERAL_MAX_YAW_RAD), 6.0), 3)
        self.stationary_corridor_prep_ticks += 1
        return True

    def _replan_corridor_maneuver(self, ev):
        """Start (or re-plan) the emergency vehicle's move to its corridor
        target when the target differs from where it is going."""
        target = ev.corridor_target
        man = ev.lateral_maneuver
        going_to = man['to'] if man is not None else ev.lateral_offset
        if abs(target - going_to) < (0.15 if man is not None else 0.05):
            return
        delta = target - ev.lateral_offset
        if abs(delta) < 0.02 and abs(getattr(ev, 'lateral_slope', 0.0)) < 1e-3:
            ev.lateral_offset = target
            ev.lateral_maneuver = None
            return
        speed = max(abs(self._vehicle_speed_mps(ev)), YIELD_CREEP_SPEED_MPS)
        moving = man is not None and self.time >= man['signal_until']
        # Signal real moves into / out of the corridor; a small re-plan of a
        # move already under way keeps the indicator it has (no flicker).
        if abs(delta) >= 0.6:
            indicator = 'LEFT' if delta < 0 else 'RIGHT'
        else:
            indicator = man.get('indicator') if man is not None else None
        self._start_lateral_maneuver(
            ev, 'corridor' if target < -0.05 else 'corridor_return', target,
            indicator,
            0.0 if (moving or indicator is None) else EMERGENCY_INDICATOR_PRE_MANEUVER_S,
            length_m=max(vk.min_travel_for_lateral(delta, LATERAL_MAX_YAW_RAD),
                         speed * 2.0, 6.0))

    # ── what is around a vehicle, in its own lane frame ──────────────────

    def _lane_frame(self, vehicle):
        """(origin xz, heading, right-normal) of the vehicle's lane
        centreline at its position, or None."""
        lane, road, length = self._lane_and_length(vehicle)
        if lane is None or road is None or length <= 0:
            return None
        c = self._lane_world_pos(lane, road, vehicle.position)
        ahead = self._lane_world_pos(lane, road, min(1.0, vehicle.position + 0.01))
        back = self._lane_world_pos(lane, road, max(0.0, vehicle.position - 0.01))
        h = math.atan2(ahead[1] - back[1], ahead[0] - back[0])
        return c, h, (-math.sin(h), math.cos(h))

    @staticmethod
    def _to_frame(frame, point):
        """(along, lateral) of a world point in a lane frame."""
        (cx, cz), h, (nx, nz) = frame
        dx, dz = point[0] - cx, point[1] - cz
        return dx * math.cos(h) + dz * math.sin(h), dx * nx + dz * nz

    def _footprint_in_frame(self, frame, pos, heading, length, width):
        """(along_min, along_max, lat_min, lat_max) of a footprint."""
        pts = [self._to_frame(frame, p)
               for p in self._rect_corners(pos, heading, length, width)]
        return (min(p[0] for p in pts), max(p[0] for p in pts),
                min(p[1] for p in pts), max(p[1] for p in pts))

    def _strip_blocker(self, vehicle, frame, along_lo, along_hi, lat_lo, lat_hi,
                       skip_lane_mates=True, lane_mate_along=None):
        """Id of the first other vehicle or pedestrian whose body enters the
        strip [along_lo, along_hi] x [lat_lo, lat_hi] of `frame`, else None.
        Same-lane vehicles are the longitudinal model's (following) unless
        `skip_lane_mates` is False; then `lane_mate_along` (if given) narrows
        the along-range they are checked over -- a lane-mate AHEAD is kept
        apart by following, only one ALONGSIDE is a lateral conflict."""
        reach = max(abs(along_lo), abs(along_hi)) + max(abs(lat_lo), abs(lat_hi)) + 8.0
        (cx, cz) = frame[0]
        for other in self.vehicles:
            if other is vehicle:
                continue
            lane_mate = other.lane_id == vehicle.lane_id and other.turn_arc is None
            if skip_lane_mates and lane_mate:
                continue
            opos, oh = self._resolve_vehicle_pose(other)
            if opos is None or abs(opos[0] - cx) > reach or abs(opos[1] - cz) > reach:
                continue
            ol, ow = self._vehicle_dimensions(other)
            a0, a1, l0, l1 = self._footprint_in_frame(frame, opos, oh, ol, ow)
            lo_a, hi_a = (lane_mate_along if (lane_mate and lane_mate_along) else (along_lo, along_hi))
            if a1 >= lo_a and a0 <= hi_a and l1 >= lat_lo and l0 <= lat_hi:
                return other.id
        for ped in self.pedestrians:
            ppos = self._pedestrian_world_pos(ped)[0]
            if ppos is None or abs(ppos[0] - cx) > reach or abs(ppos[1] - cz) > reach:
                continue
            a, l = self._to_frame(frame, ppos)
            r = PEDESTRIAN_RADIUS_M + 0.3
            if along_lo - r <= a <= along_hi + r and lat_lo - r <= l <= lat_hi + r:
                return ped.id
        return None

    def _near_junction(self, pos):
        for ix in self.road_network.intersections:
            p = ix.position
            if math.hypot(pos[0] - p[0], pos[1] - p[1]) < PULL_ASIDE_JUNCTION_CLEARANCE_M:
                return ix.id
        return None

    def _forward_room_m(self, vehicle, lane, length):
        """Forward distance this vehicle may still creep: to YIELD_CREEP_MIN_GAP_M
        behind a slow/stopped leader and YIELD_CREEP_STOP_LINE_GAP_M short of
        a non-green stop line. Large when nothing constrains it."""
        room = 1e9
        my_len = self._vehicle_dimensions(vehicle)[0]
        order = self._lane_order.get(vehicle.lane_id, ())
        for other in order:
            if other.position <= vehicle.position or other is vehicle:
                continue
            gap = ((other.position - vehicle.position) * length
                   - (my_len + self._vehicle_dimensions(other)[0]) / 2.0)
            room = gap - YIELD_CREEP_MIN_GAP_M
            break
        sig = self._get_upcoming_signal(vehicle)
        if sig is not None:
            iid, _t, dist_m = sig
            group = self.road_network.get_lane_group(vehicle.lane_id, iid)
            if self.intersection_manager.get_signal_state(iid, group) != 'GREEN':
                room = min(room, dist_m - my_len / 2.0 - YIELD_CREEP_STOP_LINE_GAP_M)
        return room

    def _plan_pull_aside(self, vehicle, ev_id, relation):
        """
        Gap acceptance for a pull towards the kerb. Returns (target_offset,
        None) if the move is accepted, else (None, reason). Checked: not on a
        turn arc / U-turn, not at a junction, forward room for the lateral
        move at LATERAL_MAX_YAW (target shortened to what the room allows),
        and the swept strip between the vehicle's body and the target clear
        of every pedestrian and of every other vehicle that is not its own
        lane-mate (lane-mates are separated longitudinally by following).
        """
        if vehicle.turn_arc is not None or vehicle.awaiting_uturn:
            return None, 'turning', None
        lane, road, length = self._lane_and_length(vehicle)
        if lane is None or length <= 0:
            return None, 'no_lane', None
        pos, _h = self._resolve_vehicle_pose(vehicle)
        if self._near_junction(pos) is not None:
            return None, 'junction', None
        target = self._kerb_pull_offset(vehicle, lane)
        delta = target - vehicle.lateral_offset
        if delta < 0.1:
            return None, 'already_aside', None
        speed = abs(self._vehicle_speed_mps(vehicle))
        needed = vk.min_travel_for_lateral(delta, LATERAL_MAX_YAW_RAD)
        path_len = None
        if speed < 2.0:
            room = self._forward_room_m(vehicle, lane, length)
            if room < needed:
                reach = vk.lateral_reach_for_travel(room, LATERAL_MAX_YAW_RAD)
                if reach < 0.15:
                    return None, 'no_forward_room', None
                target = vehicle.lateral_offset + reach
                delta = reach
                needed = max(0.0, room)
            # The whole move has to fit in the room it has.
            path_len = min(max(needed, YIELD_CREEP_SPEED_MPS * 2.6), max(needed, room))
        frame = self._lane_frame(vehicle)
        if frame is None:
            return None, 'no_lane', None
        my_len, my_w = self._vehicle_dimensions(vehicle)
        blocker = self._strip_blocker(
            vehicle, frame,
            -my_len / 2.0 - 1.0, needed + my_len / 2.0 + 2.0,
            vehicle.lateral_offset + my_w / 2.0 - 0.2,
            target + my_w / 2.0 + PASS_LATERAL_CLEARANCE_M * 0.6)
        if blocker is not None:
            return None, f'strip_occupied:{blocker}', None
        return target, None, path_len

    def _return_is_clear(self, vehicle):
        """A vehicle pulled aside may move back to its lane centre once the
        strip between its body and the centre is clear -- in particular of
        the emergency vehicle it pulled over for, and of anything else
        passing it -- including its own lane-mates (an emergency vehicle in
        the corridor IS a lane-mate)."""
        frame = self._lane_frame(vehicle)
        if frame is None:
            return True
        my_len, my_w = self._vehicle_dimensions(vehicle)
        needed = vk.min_travel_for_lateral(vehicle.lateral_offset, LATERAL_MAX_YAW_RAD)
        return self._strip_blocker(
            vehicle, frame,
            -my_len / 2.0 - 3.0, needed + my_len / 2.0 + 3.0,
            -my_w / 2.0 - PASS_LATERAL_CLEARANCE_M,
            vehicle.lateral_offset - my_w / 2.0 + 0.05,
            skip_lane_mates=False,
            lane_mate_along=(-my_len / 2.0 - 1.0, my_len / 2.0 + 1.0)) is None

    def _emergency_relation(self, vehicle, ev, dist_m):
        """How `vehicle` stands to emergency vehicle `ev`:
        'AHEAD_SAME_LANE'  -- on the ev's lane, in front of it, within
                              EMERGENCY_CORRIDOR_RANGE_M (it blocks the path);
        'ONCOMING'         -- on the other lane of the same road, still ahead
                              of the ev and closing, within
                              EMERGENCY_ONCOMING_PULL_RANGE_M;
        None               -- anything else (cross traffic, behind, ...)."""
        if ev.turn_arc is not None or vehicle.turn_arc is not None:
            return None
        if vehicle.lane_id == ev.lane_id:
            _l, _r, length = self._lane_and_length(vehicle)
            ahead_m = (vehicle.position - ev.position) * length
            if 0.0 < ahead_m <= EMERGENCY_CORRIDOR_RANGE_M:
                return 'AHEAD_SAME_LANE'
            return None
        lane = self.road_network.get_lane(vehicle.lane_id)
        ev_lane = self.road_network.get_lane(ev.lane_id)
        if (lane is None or ev_lane is None or lane.road_id != ev_lane.road_id
                or dist_m > EMERGENCY_ONCOMING_PULL_RANGE_M):
            return None
        frame = self._lane_frame(ev)
        if frame is None:
            return None
        vpos, _vh = self._resolve_vehicle_pose(vehicle)
        along, _lat = self._to_frame(frame, vpos)
        return 'ONCOMING' if along > 0 else None

    def _emergency_yield_factor_for(self, vehicle, ev, relation, dt):
        """
        Deterministic emergency yield for a vehicle that blocks (or is
        oncoming to) an emergency vehicle's path -- no LLM involved.

        Strategy, in the brief's priority order:
          PULL_ASIDE  move towards the kerb (gap-accepted, see
                      _plan_pull_aside), slowing to YIELD_PULL_SPEED_MPS
                      while moving, then stopping once aside (same lane:
                      the emergency vehicle passes; oncoming: keeps its
                      graded EVA slow-down instead of stopping);
          ADVANCE     cannot pull aside but moving: keep driving -- the
                      pre-existing "vehicles in front are not slowed" rule,
                      which keeps the road ahead of the ambulance moving;
          HOLD        cannot pull aside and stationary: stays where it is.
        Returns the speed factor this yield imposes (1.0 = none).
        """
        lane, road, length = self._lane_and_length(vehicle)
        free_mps = abs(vehicle.base_speed) * length * self.weather.desired_speed_factor
        state = vehicle.emergency_yield
        if state is None or state.get('ev_id') != ev.id or state.get('relation') != relation:
            state = {'ev_id': ev.id, 'relation': relation, 'strategy': None,
                     'since': round(self.time, 3), 'last_seen': self.time,
                     'refusal': None}
            vehicle.emergency_yield = state
            self.emergency_yield_episodes += 1
        state['last_seen'] = self.time
        man = vehicle.lateral_maneuver
        pulling = man is not None and man['kind'] == 'pull_aside'
        aside = (not pulling and vehicle.lateral_offset >= 0.15)
        if not pulling and not aside:
            target, refusal, path_len = self._plan_pull_aside(vehicle, ev.id, relation)
            if target is not None:
                self._start_lateral_maneuver(vehicle, 'pull_aside', target, 'RIGHT',
                                             INDICATOR_PRE_MANEUVER_S, ev.id,
                                             length_m=path_len)
                pulling = True
                state['refusal'] = None
            else:
                if refusal is not None and state.get('refusal') != refusal:
                    refusal_key = refusal.split(':')[0]
                    self.lateral_maneuver_refusals[refusal_key] = (
                        self.lateral_maneuver_refusals.get(refusal_key, 0) + 1)
                state['refusal'] = refusal
        speed = abs(self._vehicle_speed_mps(vehicle))
        if (pulling and relation == 'AHEAD_SAME_LANE'
                and (state.get('strategy') == 'ADVANCE_ON_GREEN'
                     or self._yield_should_advance_on_green(vehicle, ev))):
            # Same rule as the pulled-over case below, for a car still
            # moving aside: at the head of a green approach that the
            # emergency vehicle cannot pass, creeping aside at
            # YIELD_CREEP_SPEED_MPS through the whole junction (measured:
            # 1.5 m/s across the box, three cars in a row, the green spent
            # before the ambulance reached its line) only delays it. The
            # lateral move completes on its own path; speed is governed by
            # the ordinary rules.
            if state.get('strategy') != 'ADVANCE_ON_GREEN':
                self.emergency_yield_advances += 1
            state['strategy'] = 'ADVANCE_ON_GREEN'
            return 1.0
        if pulling:
            state['strategy'] = 'PULL_ASIDE'
            if free_mps <= 1e-6:
                return 1.0
            if self.time < vehicle.lateral_maneuver['signal_until']:
                # Signalling: keep the current speed (a stopped car stays
                # stopped until it actually starts to move aside).
                return max(0.0, min(1.0, speed / free_mps))
            # Ease down (YIELD_STOP_DECEL_MPS2) to at most YIELD_PULL_SPEED_MPS
            # while moving aside; a stopped car creeps at
            # YIELD_CREEP_SPEED_MPS -- it cannot move sideways otherwise.
            target_mps = max(min(speed, YIELD_PULL_SPEED_MPS),
                             speed - YIELD_STOP_DECEL_MPS2 * dt)
            target_mps = max(YIELD_CREEP_SPEED_MPS, target_mps)
            return max(0.0, min(1.0, target_mps / free_mps))
        if aside:
            # Sticky for the episode: once through the line its next stop is
            # the next junction, and it must not then pull up just past the
            # box it is clearing.
            if relation == 'AHEAD_SAME_LANE' and (
                    state.get('strategy') == 'ADVANCE_ON_GREEN'
                    or self._yield_should_advance_on_green(vehicle, ev)):
                # Pulled over at the head of a green approach, and the
                # emergency vehicle has no room to pass: stopping here only
                # keeps it waiting. Drive on through the junction like the
                # ADVANCE strategy below -- every signal, gate, clearance and
                # pedestrian rule still governs the movement. See
                # EMERGENCY_YIELD_ADVANCE_M.
                if state.get('strategy') != 'ADVANCE_ON_GREEN':
                    self.emergency_yield_advances += 1
                state['strategy'] = 'ADVANCE_ON_GREEN'
                return 1.0
            state['strategy'] = 'PULLED_OVER'
            if relation == 'ONCOMING' or free_mps <= 1e-6:
                return 1.0
            vpos, _vh = self._resolve_vehicle_pose(vehicle)
            if vpos is not None and self._near_junction(vpos) is not None:
                # In the junction box: drive on out of it -- the comment
                # below always said so, and the code stopped it anyway
                # (measured, `mixed_queues`: a car pulled over for the
                # ambulance behind it stood 7.7 m from the junction centre
                # for 27 s, holding the box against every approach).
                state['strategy'] = 'CLEARING_JUNCTION'
                return 1.0
            # Inside a junction's approach box or on a crossing the vehicle
            # does not stop; the crossing/junction gates govern it as usual.
            target_mps = max(0.0, speed - YIELD_STOP_DECEL_MPS2 * dt)
            return max(0.0, min(1.0, target_mps / free_mps))
        state['strategy'] = 'ADVANCE' if speed > 0.5 else 'HOLD'
        return 1.0

    def _yield_should_advance_on_green(self, vehicle, ev):
        """A vehicle pulled over in front of `ev` on its lane: is it at the
        head of a GREEN approach (nobody between it and its stop line, the
        line within EMERGENCY_YIELD_ADVANCE_M) while `ev` cannot pass it?"""
        if self._passable_by_emergency(ev, vehicle):
            return False
        upcoming = self._get_upcoming_signal(vehicle)
        if upcoming is None:
            return False
        ix_id, stop_t, dist_m = upcoming
        if dist_m - self._vehicle_dimensions(vehicle)[0] / 2.0 > EMERGENCY_YIELD_ADVANCE_M:
            return False
        group = self.road_network.get_lane_group(vehicle.lane_id, ix_id)
        if not group or self.intersection_manager.get_signal_state(ix_id, group) != 'GREEN':
            return False
        return not any(o is not vehicle and vehicle.position < o.position < stop_t
                       for o in self._lane_order.get(vehicle.lane_id, ()))

    def _update_emergency_yield_expiry(self, vehicle, held_relation):
        """End a yield whose emergency vehicle has passed, gone, or not been
        heard from for EMERGENCY_YIELD_LOSS_S, or that has lasted
        EMERGENCY_YIELD_MAX_S (bounded hold). Then move back to the lane
        centre when the strip is clear (indicator LEFT, quintic)."""
        state = vehicle.emergency_yield
        if state is not None and not held_relation:
            ev = self._vehicle_by_id.get(state['ev_id'])
            passed = False
            if ev is not None and ev.lane_id == vehicle.lane_id:
                _l, _r, length = self._lane_and_length(vehicle)
                lead_m = ((ev.position - vehicle.position) * length
                          - (self._vehicle_dimensions(ev)[0]
                             + self._vehicle_dimensions(vehicle)[0]) / 2.0)
                passed = lead_m > EMERGENCY_PASSED_MARGIN_M
            if (ev is None or passed
                    or self.time - state['last_seen'] > EMERGENCY_YIELD_LOSS_S):
                vehicle.emergency_yield = None
                self.emergency_yield_cleared += 1
        if state is not None and self.time - state['since'] > EMERGENCY_YIELD_MAX_S:
            vehicle.emergency_yield = None
            self.emergency_yield_expired += 1
        if (vehicle.emergency_yield is None and vehicle.lateral_maneuver is None
                and abs(vehicle.lateral_offset) > 0.02 and vehicle.turn_arc is None):
            if self._return_is_clear(vehicle):
                self._start_lateral_maneuver(vehicle, 'return', 0.0,
                                             'LEFT' if vehicle.lateral_offset > 0 else 'RIGHT',
                                             INDICATOR_PRE_MANEUVER_S)

    def _plan_corridor(self, ev):
        """
        Emergency vehicle's lateral target for this tick (lane-frame offset,
        + right). Constraints from what is around it:
          * every lane-mate alongside or up to EMERGENCY_CORRIDOR_LOOKAHEAD_M
            ahead: ambulance right edge <= its band's left edge - clearance;
          * every vehicle on the other lane of the same road whose projected
            position over EMERGENCY_CORRIDOR_ONCOMING_S reaches that stretch:
            ambulance left edge >= its band's right edge + clearance;
          * never more than EMERGENCY_CORRIDOR_MAX_INWARD_M towards the centre,
            never past its own kerb.
        Moves in only while something ahead is actually in the way; returns to
        the lane centre once nothing is alongside or ahead.
        """
        if ev.turn_arc is not None:
            ev.corridor_target = 0.0
            return
        lane, road, length = self._lane_and_length(ev)
        frame = self._lane_frame(ev)
        if lane is None or frame is None or length <= 0:
            return
        ev_len, ev_w = self._vehicle_dimensions(ev)
        # Planned with a margin over the pass check's own clearance, so a
        # corridor planned to the limit is not then refused by rounding.
        g = PASS_LATERAL_CLEARANCE_M + 0.1
        hi = self._kerb_pull_offset(ev, lane)
        lo = -EMERGENCY_CORRIDOR_MAX_INWARD_M
        need = False
        alongside = False
        ev_free = abs(ev.base_speed) * length
        for other in self._lane_order.get(ev.lane_id, ()):
            if other is ev:
                continue
            ahead_m = (other.position - ev.position) * length
            half = (ev_len + self._vehicle_dimensions(other)[0]) / 2.0
            if ahead_m < -half - 1.0 or ahead_m > EMERGENCY_CORRIDOR_LOOKAHEAD_M:
                continue
            band_lo, _band_hi = self._lateral_band(other)
            hi = min(hi, band_lo - g - ev_w / 2.0)
            if ahead_m <= half + 1.0:
                alongside = True
            elif (abs(self._vehicle_speed_mps(other)) < 0.8 * ev_free
                  or other.emergency_yield is not None):
                need = True
        other_lane = next((l for l in (road.lanes if road else ()) if l.id != ev.lane_id), None)
        if other_lane is not None:
            for other in self._lane_order.get(other_lane.id, ()):
                opos, oh = self._resolve_vehicle_pose(other)
                along, lat = self._to_frame(frame, opos)
                closing = abs(self._vehicle_speed_mps(other)) * EMERGENCY_CORRIDOR_ONCOMING_S
                if along < -ev_len - 10.0 or along - closing > EMERGENCY_CORRIDOR_LOOKAHEAD_M + ev_len:
                    continue
                ol, ow = self._vehicle_dimensions(other)
                _a0, _a1, _l0, l1 = self._footprint_in_frame(frame, opos, oh, ol, ow)
                # It may still move back towards its own lane centre (our
                # right) by however far it has pulled aside.
                # It may still move back towards its own lane centre -- our
                # right -- by however far its planned motion takes it.
                l1 += max(0.0, other.lateral_offset - self._planned_offsets(other)[0])
                lo = max(lo, l1 + g + ev_w / 2.0)
        if self._ev_waiting_its_turn(ev):
            # Another emergency vehicle is being served at the junction ahead
            # and this one's light is not green: it does not widen its
            # corridor across the centre line. Overtaking its queue to stand
            # at a red line on the wrong side of the road puts it in the
            # oncoming lane leaving the junction -- the served vehicle's own
            # exit (measured, `mixed_queues`: a car stopped beside such an
            # ambulance stood in the served one's landing, and that one
            # withdrew its request twice). It keeps whatever offset it
            # already has; it is never pushed sideways by this.
            own_half = -(EMERGENCY_CORRIDOR_MAX_INWARD_M - 0.1 - ev_w / 2.0)
            lo = max(lo, min(own_half, ev.lateral_offset))
        if need or alongside:
            # As far towards the centre line as oncoming traffic allows: the
            # most clearance to the vehicles being passed. If even that does
            # not clear them (lo > hi) they are not passable this tick and
            # the following rule keeps the ambulance behind them.
            target = lo
        else:
            target = 0.0
            if not (lo <= 0.0 <= hi):
                target = max(lo, min(hi, 0.0))
        ev.corridor_target = round(target, 3)
        self._corridor_bounds[ev.id] = (round(lo, 3), round(hi, 3), need, alongside)

    def _passable_by_emergency(self, ev, other):
        """True if `ev` can drive past `other` (same lane, ahead) without the
        two bodies coming within PASS_LATERAL_CLEARANCE_M laterally, counting
        the space each occupies NOW and is moving into (both ends of a
        manoeuvre, the corridor target)."""
        if other.turn_arc is not None or other.awaiting_uturn or ev.turn_arc is not None:
            return False
        if getattr(other, 'type', None) == 'emergency':
            return False
        e_lo, e_hi = self._lateral_band(ev)
        o_lo, o_hi = self._lateral_band(other)
        # ev passes on the LEFT (centre-line side) of other.
        return o_lo - e_hi >= PASS_LATERAL_CLEARANCE_M

    def _emergency_following_leader(self, ev, default_leader):
        """The first lane-mate ahead of `ev` it cannot pass laterally."""
        if default_leader is None:
            return None
        order = self._lane_order.get(ev.lane_id, ())
        started = False
        for other in order:
            if other is ev:
                started = True
                continue
            if not started:
                continue
            if self._passable_by_emergency(ev, other):
                self._emergency_passing[ev.id] = self._emergency_passing.get(ev.id, set()) | {other.id}
                continue
            return other
        return None

    def _accel_limited_speed(self, vehicle, commanded, dt):
        """
        Rate-limit INCREASES in a vehicle's speed; pass decreases straight
        through.

        Works in m/s and converts back, so that a lane change (which
        changes the road length `speed` is a fraction of, and can rescale
        base_speed — see _try_intersection_transition) cannot make the
        limiter see a phantom jump in either direction.

        Returns `commanded` unchanged whenever the conversion is
        unavailable (no lane, no road, zero length, non-positive dt), so a
        missing road length can never stall a vehicle.
        """
        if dt <= 0:
            return commanded

        lane = self.road_network.get_lane(vehicle.lane_id)
        road = self.road_network.get_road(lane.road_id) if lane else None
        length = self.road_network.get_road_length(road) if road else 0.0
        if not length or length <= 0:
            return commanded

        commanded_mps = commanded * length
        previous_mps = getattr(vehicle, 'smoothed_speed_mps', None)
        if previous_mps is None:
            previous_mps = commanded_mps

        if commanded_mps <= previous_mps:
            # Braking, or holding. Never softened.
            result_mps = commanded_mps
        else:
            result_mps = min(commanded_mps,
                             previous_mps + VEHICLE_MAX_ACCEL_MPS2 * dt)

        vehicle.smoothed_speed_mps = result_mps
        return result_mps / length

    def _free_speed_mps(self, vehicle):
        """The speed (m/s) this vehicle travels at with every factor at 1.0."""
        lane = self.road_network.get_lane(vehicle.lane_id)
        road = self.road_network.get_road(lane.road_id) if lane else None
        length = self.road_network.get_road_length(road) if road else 0.0
        return (abs(vehicle.base_speed) * (length or 0.0)
                * self.weather.desired_speed_factor)

    def _slow_to_factor(self, vehicle, factor, decel):
        """
        A rule that asks for a SPEED (a fraction of free speed), not for a
        stop before a point -- an emergency-vehicle yield, an ICA yield,
        caution near a waiting pedestrian -- reached at
        `decel` instead of in one tick. Measured before this existed: an ICA
        yield took a car from 10.8 to 8.2 m/s in a single tick (157 m/s^2).

        Nothing that stops a vehicle short of something is softened here:
        every such rule goes through _stop_room_factor, whose command is
        never gentler than the room requires. Returns `factor` unchanged
        when it is not below the vehicle's current speed.
        """
        if factor >= 1.0:
            return factor
        free = self._free_speed_mps(vehicle)
        if free <= 1e-6:
            return factor
        dt = getattr(self, '_tick_dt', 0.0) or (1.0 / 60.0)
        eased = (abs(self._vehicle_speed_mps(vehicle)) - decel * dt) / free
        return min(1.0, max(factor, eased))

    def _brake_to_rest_factor(self, vehicle, room_m):
        """
        For a hold that has just come into force on a vehicle already inside
        the place it would have stopped at: full braking to rest within
        `room_m`, NEVER speeding up -- a vehicle standing still stays still,
        which is what tells this apart from _stop_room_factor (whose envelope
        lets a slow vehicle roll forward to the stop point). If the vehicle
        cannot stop in the room at FULL_BRAKE_DECEL_MPS2, or there is none,
        the hold is applied at once, as every such hold always was.
        """
        speed = abs(self._vehicle_speed_mps(vehicle))
        free = self._free_speed_mps(vehicle)
        if (room_m <= 0.0 or free <= 1e-6 or speed <= 0.0
                or speed * speed / (2.0 * room_m) > FULL_BRAKE_DECEL_MPS2):
            return 0.0
        eased = (speed - FULL_BRAKE_DECEL_MPS2 * self._tick_dt) / free
        return eased if eased > CLEARANCE_STOP_EPSILON else 0.0

    def _stop_room_factor(self, vehicle, room_m, target_mps=0.0,
                          decel=SERVICE_BRAKE_DECEL_MPS2, comfort_room_m=None):
        """
        Speed factor (0.0-1.0) that brings this vehicle down to `target_mps`
        within `room_m` metres -- to rest, by default. See the BRAKING PROFILE
        block beside SERVICE_BRAKE_DECEL_MPS2 for the three regimes and for
        what this does and does not change.

        `room_m` is the PHYSICAL room: the distance to the point the rule has
        always stopped the vehicle at. `comfort_room_m`, when given, is a
        shorter room the vehicle would prefer to keep (a time headway behind
        a moving leader); the comfortable envelope is built on it, and it may
        be negative (too close: drop back). The physical room alone decides
        how hard the vehicle must brake.

        Returns exactly 0.0 when there is no room left, so the callers'
        "a hold is a factor of exactly 0.0" convention is kept.
        """
        if target_mps <= 0.0 and room_m <= STOP_ROOM_GUARD_M:
            return 0.0
        free = self._free_speed_mps(vehicle)
        if free <= 1e-6:
            return 1.0
        room = max(0.0, room_m - STOP_ROOM_GUARD_M)
        soft = room if comfort_room_m is None else min(
            room, comfort_room_m - STOP_ROOM_GUARD_M)
        target_sq = target_mps * target_mps
        allowed = math.sqrt(max(0.0, target_sq + 2.0 * decel * soft))
        speed = abs(self._vehicle_speed_mps(vehicle))
        if speed > allowed:
            dt = getattr(self, '_tick_dt', 0.0) or (1.0 / 60.0)
            needed = ((speed * speed - target_sq) / (2.0 * room)
                      if room > 1e-9 else float('inf'))
            if needed > FULL_BRAKE_DECEL_MPS2:
                # Cannot stop in the room it has at any real braking rate:
                # the command is applied at once (see the block comment).
                limit = math.sqrt(target_sq + 2.0 * FULL_BRAKE_DECEL_MPS2 * room)
                if speed - limit > FULL_BRAKE_DECEL_MPS2 * dt:
                    self.brake_overrides = getattr(self, 'brake_overrides', 0) + 1
                allowed = max(allowed, min(limit, speed))
            else:
                # Brake at the constant rate that uses the room it has, and
                # never more gently than a service stop.
                allowed = max(allowed, speed - max(needed, decel) * dt)
        if target_mps <= 0.0:
            # Whatever the tick length, one tick at the commanded speed must
            # not carry the vehicle past the point it is stopping at (at
            # 60 Hz this never binds above the guard distance; at the coarse
            # ticks the compliance tests use, it is what keeps the envelope
            # itself from overshooting).
            dt = getattr(self, '_tick_dt', 0.0) or (1.0 / 60.0)
            allowed = min(allowed, room / dt)
        factor = allowed / free
        if factor <= CLEARANCE_STOP_EPSILON:
            return 0.0
        return min(1.0, factor)

    def _vehicle_pos_by_id(self, vehicle_id):
        """
        World [x, z] of a vehicle by id, or None if it is no longer in the
        simulation. Resolved through _resolve_vehicle_pose — the same
        memoised pose the renderer and the range checks use — so a distance
        in the event ledger is measured between the two positions the
        evaluator can actually see on the map.
        """
        # id -> Vehicle map rebuilt once per tick rather than scanned per
        # responder: during an ambulance run a dozen vehicles can respond in
        # the same tick, and a linear scan each time is the kind of quiet
        # per-tick cost this engine's 16.7 ms budget cannot absorb.
        if getattr(self, '_veh_by_id_tick', None) != self.tick:
            self._veh_by_id = {v.id: v for v in self.vehicles}
            self._veh_by_id_tick = self.tick
        vehicle = self._veh_by_id.get(vehicle_id)
        if vehicle is None:
            return None
        return self._resolve_vehicle_pose(vehicle)[0]

    @staticmethod
    def _separation_m(a, b):
        """Straight-line distance between two world points, or None if
        either is unresolvable. Never guesses: a missing sender yields a
        missing distance, which the UI renders as an omitted field."""
        if a is None or b is None:
            return None
        try:
            return math.hypot(a[0] - b[0], a[1] - b[1])
        except (TypeError, IndexError):
            return None

    def _emergency_label(self, vehicle_id):
        """Human-readable name for an emergency vehicle in the event panel."""
        mission = self.emergency_missions.get(vehicle_id)
        if mission is not None:
            return mission.label
        return f"Emergency vehicle {vehicle_id}"

    def _pedestrian_causing_yield(self, vehicle):
        """
        The pedestrian a yielding vehicle is actually yielding TO.

        Resolved the same way _pedestrian_speed_factor decides to yield in
        the first place — the next crossing on this vehicle's own lane — so
        the ledger attributes the slowdown to a pedestrian that really is on
        that crossing, never to whichever one happens to be closest in a
        straight line.
        """
        # A predicted-path hazard names its pedestrian exactly (see
        # _pedestrian_hazard_factor); prefer it when it is what is binding.
        hazard = self._ped_hazards.get(vehicle.id)
        if hazard is not None and hazard["factor"] < 1.0:
            for ped in self.pedestrians:
                if ped.id == hazard["pedestrian_id"]:
                    return ped
        upcoming = self.road_network.get_upcoming_crosswalk(
            vehicle.lane_id, vehicle.position)
        if upcoming is None:
            return None
        crosswalk_id, _t = upcoming
        for ped in self.pedestrians:
            if ped.crosswalk_id == crosswalk_id and ped.state in ('WAITING', 'CROSSING'):
                return ped
        return None

    # ------------------------------------------------------------------ #
    # SPAWN / CLEAR                                                      #
    # ------------------------------------------------------------------ #

    def _pick_spawn_point(self, exclude_vehicle=None, near=None):
        """
        Choose a spawn point, preferring one that isn't already occupied by
        another vehicle sitting close by on the same lane — otherwise a
        newly (re)spawned vehicle can land within collision distance of one
        already there. Falls back to the least-occupied candidate if every
        spawn point on the map currently has traffic near it, and to a
        plain random choice if the map has no spawn points at all.
        """
        spawn_points = self.road_network.spawn_points
        if not spawn_points:
            return None

        candidates = list(spawn_points)
        # Ordered by a centre-weighted random draw rather than a flat
        # shuffle: see VEHICLE_SPAWN_CENTRE_BIAS_M. With no downtown centre
        # resolvable from the map this degenerates to a plain shuffle.
        candidates = self._centre_weighted_order(candidates)
        # `near` ORDERS the pool so spawn points close to a named place are
        # tried first, making a located scenario visibly happen where it
        # was asked for. Deliberately a preference and not a filter: this
        # map has 23 spawn points and only a handful within one location
        # radius, so restricting the pool outright forced a 20-vehicle
        # scenario onto ~5 points and spawned vehicles on top of each
        # other (measured: 76 footprint collisions in the first 20 s).
        # Ordering keeps the intent and lets the clearance scoring below
        # spill outward the moment the near points are full.
        if near is not None:
            def focus_key(spawn):
                pos = self._spawn_point_world_pos(spawn)
                if pos is None:
                    return float('inf')
                return math.hypot(pos[0] - near[0], pos[1] - near[1])
            candidates.sort(key=focus_key)
        scored = []  # [(clearance, spawn, road_length), ...]

        for spawn in candidates:
            lane = self.road_network.get_lane(spawn.lane_id)
            road = self.road_network.get_road(lane.road_id) if lane else None
            road_length = self.road_network.get_road_length(road) if road else 0.0
            clearance = float('inf')
            if road_length > 0:
                for v in self.vehicles:
                    if v is exclude_vehicle or v.lane_id != spawn.lane_id:
                        continue
                    d = abs(v.position - spawn.position) * road_length
                    if d < clearance:
                        clearance = d
            if clearance >= FOLLOWING_SLOWDOWN_ZONE_M:
                return spawn  # fully clear — good enough, stop looking
            scored.append((clearance, spawn, road_length))

        if not scored:
            return random.choice(spawn_points)

        # No spawn point is fully clear — every lane has traffic somewhere
        # near its entrance. Try candidates best-clearance-first, nudging
        # each into a genuinely clear slot on its own lane (see `walk`
        # below); only fall through to the next candidate LANE if this
        # one's own traffic is packed too tight in both directions to fit
        # another vehicle at all. This matters under a heavy simultaneous
        # spawn burst (e.g. a 40-vehicle scenario start against this map's
        # 23 spawn points): one saturated lane no longer forces a
        # same-tick collision when a different lane still has room.
        scored.sort(key=lambda item: item[0], reverse=True)

        def walk(spawn, road_length, start_pos, offset):
            """Anchor `offset` (signed) away from the nearest still-too-
            close vehicle on `spawn.lane_id`, repeating until clear or
            exhausted.

            Bug this replaces: nudging once, relative only to the vehicle
            nearest the spawn point's own fixed declared position, always
            anchors to the SAME reference vehicle (whichever permanently
            sits closest to that raw point) no matter how many vehicles
            have already been nudged behind it earlier in this same
            spawn_agents() call — each one recomputes the identical offset
            from that same still-there vehicle and lands exactly on top of
            the previous nudge. Confirmed via soak trace: two vehicles
            spawned back-to-back onto spawn_main_ew_back both resolved to
            lane_main_ew_2 position 0.025252525252525256 (a bit-for-bit
            duplicate), a same-tick footprint collision. Fixed by
            re-finding ANY still-too-close vehicle each pass, not just the
            original reference one, until none remain within
            SPAWN_SAFE_GAP_M (or every vehicle on the lane has been used
            as a reference once, a guaranteed-terminating bound).
            """
            lane_vehicles = [v for v in self.vehicles if v.lane_id == spawn.lane_id]
            pos = start_pos
            for _ in range(len(lane_vehicles) + 1):
                blocker = next(
                    (v for v in lane_vehicles
                     if abs(v.position - pos) * road_length < SPAWN_SAFE_GAP_M),
                    None,
                )
                if blocker is None:
                    return pos, True
                pos = max(0.0, min(0.99, blocker.position + offset))
            return pos, False

        fallback_spawn, fallback_position = None, None
        for clearance, spawn, road_length in scored:
            if clearance >= SPAWN_SAFE_GAP_M or road_length <= 0:
                return spawn  # not "fully" clear but already a safe gap

            offset_t = SPAWN_SAFE_GAP_M / road_length
            position, cleared = walk(spawn, road_length, spawn.position, -offset_t)
            if not cleared:
                # Walking backward ran out of room without ever finding a
                # clear slot (repeatedly clamped at the lane start, 0.0) --
                # more vehicles requested than this lane can safely space
                # out behind a single point. Try packing forward instead.
                position, cleared = walk(spawn, road_length, spawn.position, offset_t)
            if cleared:
                return SpawnPoint(spawn.id, spawn.lane_id, position)
            if fallback_spawn is None:
                fallback_spawn, fallback_position = spawn, position

        # Every candidate lane is saturated in both directions — genuinely
        # no safe slot exists anywhere on the network right now. Return the
        # least-bad attempt rather than crashing; this is the extreme-stress
        # case the caller (spawn_agents/_recycle_vehicle) has no better
        # option for.
        if fallback_spawn is None:
            raise RuntimeError("no spawn point is available")
        return SpawnPoint(fallback_spawn.id, fallback_spawn.lane_id, fallback_position)

    def _downtown_centre(self) -> list[float] | None:
        """
        World [x, z] of the downtown core, as the map itself nominates it
        (metadata.default_view.center -- the same point the renderer opens
        on, so "where the camera looks" and "where traffic is densest" are
        one value, not two that can drift apart).

        Falls back to the main signalised junction, then to None.
        """
        cached = getattr(self, '_downtown_centre_cache', 'unset')
        if cached != 'unset' and (cached is None or isinstance(cached, list)):
            return cached

        centre = None
        view = (getattr(self.road_network, 'metadata', None) or {}).get('default_view') or {}
        point = view.get('center')
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            centre = [float(point[0]), float(point[1])]
        else:
            for intersection in getattr(self.road_network, 'intersections', []):
                ipos = getattr(intersection, 'position', None)
                if ipos and len(ipos) >= 2:
                    centre = [float(ipos[0]), float(ipos[1])]
                    break
        self._downtown_centre_cache: list[float] | None = centre
        return centre

    def _centre_weighted_order(self, candidates):
        """
        Randomly order `candidates` with spawn points near the downtown
        centre drawn first more often -- weight 1 / (1 + d / BIAS).

        This is a weighted shuffle, not a sort: two runs give different
        orders, and every point retains a real chance of coming first, so
        outlying streets still receive traffic. See
        VEHICLE_SPAWN_CENTRE_BIAS_M.
        """
        centre = self._downtown_centre()
        if centre is None:
            ordered = list(candidates)
            random.shuffle(ordered)
            return ordered

        remaining = list(candidates)
        weights = []
        for spawn in remaining:
            pos = self._spawn_point_world_pos(spawn)
            if pos is None:
                weights.append(0.05)
                continue
            d = math.hypot(pos[0] - centre[0], pos[1] - centre[1])
            weights.append(1.0 / (1.0 + d / VEHICLE_SPAWN_CENTRE_BIAS_M))

        ordered = []
        while remaining:
            total = sum(weights)
            if total <= 0:
                random.shuffle(remaining)
                ordered.extend(remaining)
                break
            r = random.uniform(0.0, total)
            acc = 0.0
            for i, w in enumerate(weights):
                acc += w
                if acc >= r:
                    break
            ordered.append(remaining.pop(i))
            weights.pop(i)
        return ordered

    def _spawn_speed_fraction(self, lane_id, vehicle_type):
        """
        Free-flow speed (fraction of this lane's own road length per
        second — the native unit vehicle.speed/position use throughout)
        derived from the lane's posted speed_limit, not an arbitrary
        road-length-blind range (see SPAWN SPEED config block for why).
        """
        lane = self.road_network.get_lane(lane_id)
        road = self.road_network.get_road(lane.road_id) if lane else None
        road_length = self.road_network.get_road_length(road) if road else 0.0
        if road_length <= 0:
            return random.uniform(0.015, 0.045)

        limit_kmh = getattr(lane, 'speed_limit', 0) or getattr(road, 'speed_limit', 0) or DEFAULT_SPEED_LIMIT_KMH
        limit_mps = limit_kmh / 3.6
        lo, hi = (SPAWN_SPEED_LIMIT_FRACTION_RANGE_EMERGENCY if vehicle_type == 'emergency'
                   else SPAWN_SPEED_LIMIT_FRACTION_RANGE)
        free_flow_mps = limit_mps * random.uniform(lo, hi)
        return free_flow_mps / road_length

    def spawn_agents(self, config):
        """
        Spawn vehicles based on configuration.

        config['vehicle_types'] (a {type: count} dict, as produced by
        ScenarioManager — e.g. {"car": 12, "emergency": 3}) takes priority
        over the single config['vehicle_type'] string prompt_parser
        produces; without either, every vehicle spawns as 'car'. Previously
        vehicle_types was silently ignored and every scenario — including
        "emergency", whose entire point is 3 emergency vehicles among
        traffic — spawned 100% cars.
        """
        vehicle_count = config.get('vehicles', 5)
        vehicle_types = config.get('vehicle_types')
        # Optional [x, z] the scenario is centred on (see
        # LOCATION_FOCUS_RADIUS_M). None = spawn across the whole map.
        near = config.get('near')

        if vehicle_types:
            type_sequence = []
            for vtype, count in vehicle_types.items():
                type_sequence.extend([vtype] * int(count))
            random.shuffle(type_sequence)
            if len(type_sequence) < vehicle_count:
                type_sequence.extend(['car'] * (vehicle_count - len(type_sequence)))
            type_sequence = type_sequence[:vehicle_count]
        elif 'vehicle_type' not in config and self._vehicle_mix:
            kinds = list(self._vehicle_mix)
            type_sequence = random.choices(
                kinds, weights=[self._vehicle_mix[k] for k in kinds],
                k=vehicle_count)
        else:
            type_sequence = [config.get('vehicle_type', 'car')] * vehicle_count

        spawned = 0
        for vtype in type_sequence:
            try:
                # Try several spawn points and REJECT any whose real
                # footprint would overlap a vehicle already on the map.
                #
                # _pick_spawn_point scores candidates by clearance along
                # the spawn point's own lane, which says nothing about a
                # vehicle standing on a physically adjacent different lane
                # — the same blind spot that produced footprint overlaps at
                # turn landings and dead-end U-turns. It matters most
                # exactly when an evaluator is using the app: topping a
                # scenario up to 40 vehicles on an already-busy map is a
                # simultaneous burst with no time passing between
                # placements. One real collision was observed on the live
                # server after repeated scenario switching.
                vehicle = None
                for _ in range(VEHICLE_SPAWN_MAX_ATTEMPTS):
                    spawn_point = self._pick_spawn_point(near=near)
                    if spawn_point is None:
                        break
                    candidate = Vehicle(
                        id           = f"vehicle_{self._next_vehicle_seq:04d}",
                        lane_id      = spawn_point.lane_id,
                        position     = spawn_point.position,
                        speed        = self._spawn_speed_fraction(spawn_point.lane_id, vtype),
                        vehicle_type = vtype
                    )
                    if self._teleport_landing_blocker(
                            candidate, spawn_point.lane_id,
                            spawn_point.position) is None:
                        vehicle = candidate
                        break

                if vehicle is None:
                    # Refuse rather than stack two vehicles on one another,
                    # and report it instead of failing silently.
                    self.spawn_rejections.append({
                        "kind": "vehicle",
                        "reason": "no spawn point clear of every other vehicle",
                        "attempts": VEHICLE_SPAWN_MAX_ATTEMPTS,
                        "tick": self.tick,
                    })
                    continue

                self._next_vehicle_seq += 1
                self.vehicles.append(vehicle)
                spawned += 1
            except Exception as e:
                print(f"   ❌ Spawn error: {e}")

        pedestrian_count = config.get('pedestrians', 0)
        spawned_peds = 0
        for _ in range(pedestrian_count):
            if self._spawn_one_pedestrian(near=near) is not None:
                spawned_peds += 1

        # Remember what was actually ASKED for, so refusals get retried
        # rather than silently shrinking the city (see
        # POPULATION_TOPUP_INTERVAL_S). Additive, matching this method's
        # own semantics: spawn_agents ADDS to the current population.
        self._target_vehicles = len(self.vehicles) + max(
            0, vehicle_count - spawned)
        self._target_pedestrians = len(self.pedestrians) + max(
            0, pedestrian_count - spawned_peds)
        self._population_focus = near

        return {
            "total":       spawned + spawned_peds,
            "vehicles":    spawned,
            "pedestrians": spawned_peds,
        }

    def _sidewalk_road_mask(self, sidewalk_id, allow_crossings=False):
        """
        Stretches of a sidewalk that lie inside a vehicle lane corridor, as
        a list of (start_t, end_t) fractions along that sidewalk.

        This map draws each sidewalk as one continuous straight polyline
        for a road's whole length, so every sidewalk runs clean through the
        lane corridor of every road that crosses it. Those stretches are
        carriageway, not footway, and a pedestrian standing on one is
        standing in the road -- which is exactly what an evaluator sees.

        Computed once per sidewalk and cached: the test is needed for every
        pedestrian on every tick, and scanning a point against all 32 lane
        polylines at 60 Hz is far too expensive to do live.
        """
        cache_key = (sidewalk_id, bool(allow_crossings))
        cached = self._sidewalk_road_masks.get(cache_key)
        if cached is not None:
            return cached

        sw = self.road_network.get_sidewalk(sidewalk_id)
        geom = (sw or {}).get('geometry') or []
        if len(geom) < 2:
            self._sidewalk_road_masks[cache_key] = []
            return []

        total = polyline_length(geom)
        if total <= 0:
            self._sidewalk_road_masks[cache_key] = []
            return []

        # Fractions along THIS sidewalk where a real crossing attaches. The
        # mask deliberately does not cover their neighbourhood — see
        # SIDEWALK_MASK_CROSSING_EXEMPTION_M.
        # Exempt points measured in WORLD space, not along this sidewalk:
        # the stretch that blocks the approach to a crossing is usually the
        # PERPENDICULAR road's corridor at a junction corner, whose own
        # crosswalk attaches to a different sidewalk entirely, so a
        # same-sidewalk lookup never sees it.
        exempt_points = []
        for cw in self.road_network.crosswalk_geometry.values():
            for key in ('a', 'b'):
                pt = cw.get(key)
                if pt:
                    exempt_points.append(pt)
        for intersection in getattr(self.road_network, 'intersections', []):
            ipos = getattr(intersection, 'position', None)
            if ipos:
                exempt_points.append(ipos)

        def at_a_crossing(point):
            return any(
                math.hypot(point[0] - ex[0], point[1] - ex[1])
                <= SIDEWALK_MASK_CROSSING_EXEMPTION_M
                for ex in exempt_points
            )

        steps = max(2, int(total / SIDEWALK_MASK_SAMPLE_M))
        intervals = []
        run_start = None
        for i in range(steps + 1):
            t = i / steps
            point = polyline_point_at_fraction(geom, t)
            inside = (
                not (allow_crossings and at_a_crossing(point))
                and self.road_network.point_is_on_vehicle_lane(
                    point, margin=PEDESTRIAN_SPAWN_LANE_CLEARANCE_M)
            )
            if inside and run_start is None:
                run_start = t
            elif not inside and run_start is not None:
                intervals.append((run_start, t))
                run_start = None
        if run_start is not None:
            intervals.append((run_start, 1.0))

        self._sidewalk_road_masks[cache_key] = intervals
        return intervals

    def _sidewalk_point_in_road(self, sidewalk_id, position):
        """
        True if this point on this sidewalk is inside a lane corridor, by
        the STRICT rule: no exemptions at all.

        This is the placement question — "may a pedestrian be PUT here" —
        and it admits no exceptions, because a pedestrian dropped into a
        carriageway simply stands in it.
        """
        for start, end in self._sidewalk_road_mask(sidewalk_id, allow_crossings=False):
            if start <= position <= end:
                return True
        return False

    def _sidewalk_terminus_road_stretches(self, sidewalk_id):
        """
        Carriageway stretches on this sidewalk that run to one of its own
        polyline TERMINI, as (start_t, end_t) fractions.

        These are categorically different from the carriageway stretches
        in the middle of a footway, and the difference is what makes them
        unsafe. A mid-polyline stretch is a TRANSVERSAL: the footway
        crosses a side street's mouth and comes out on the far side, so
        walking into it is walking towards a kerb, and a pedestrian that
        keeps going reaches footway again. A stretch that runs to a
        terminus has no far side. Walking into it is walking into the
        road and stopping there, because the polyline ends -- the "end of
        the footway" the walker is heading for IS carriageway.

        This is the geometric form of the rule a pedestrian must never
        break: a carriageway point is never a valid destination on a
        sidewalk. Crossing a road is done in the CROSSING state, on a
        crosswalk, between two kerbs -- not by running out of polyline in
        a traffic lane.

        Measured, before this existed: on the unrepaired map
        sidewalk_kauppakatu_b's first 5 m lay inside Keskuskatu's
        northbound lane, and ped_0012 walked steadily down them
        (`_sidewalk_step_blocked` said False the whole way, because the
        junction-centre exemption below covers that stretch) until
        vehicle_0020 arrived at 8 m/s and struck it at t=77.90 s, footprint
        gap 0.24 m. The map's termini have since been trimmed back to the
        kerb (tools/fix_sidewalk_termini.py), which removes the defect at
        source; this keeps the rule true for ANY map, including one edited
        later, rather than resting on the data being right.

        Uses the STRICT mask: the crossing/junction exemption is exactly
        what must not apply here.
        """
        cached = self._sidewalk_terminus_masks.get(sidewalk_id)
        if cached is not None:
            return cached

        stretches = [
            (lo, hi)
            for lo, hi in self._sidewalk_road_mask(sidewalk_id, allow_crossings=False)
            if lo <= 1e-9 or hi >= 1.0 - 1e-9
        ]
        self._sidewalk_terminus_masks[sidewalk_id] = stretches
        return stretches

    def _sidewalk_step_blocked(self, sidewalk_id, position):
        """
        True if a WALKING pedestrian must not step onto this point.

        Deliberately more permissive than _sidewalk_point_in_road, because
        it answers a different question. A footway legitimately meets the
        carriageway at two places: a crossing, and the corner of a
        junction where it spans the side street. A pedestrian has to be
        able to walk through both — a crossing is unreachable otherwise,
        and forbidding it outright turned every pedestrian around a few
        metres short of the kerb so that none ever crossed at all.

        What stays blocked is the case this whole mechanism exists for: a
        sidewalk running straight down a carriageway MID-BLOCK, far from
        any crossing or junction, where there is no reason for a person to
        be in the road and no crossing for them to be heading to.

        ...and a carriageway stretch that runs to a polyline TERMINUS,
        which no exemption may ever unlock. The junction exemption is a
        blanket radius around a junction centre, and a junction centre is
        the middle of the carriageway: at a T-junction it covers the whole
        width of the main road, so it silently unlocked the side street's
        own footway where that footway dead-ends inside the main road.
        See _sidewalk_terminus_road_stretches for the collision that came
        of it.
        """
        for start, end in self._sidewalk_terminus_road_stretches(sidewalk_id):
            if start <= position <= end:
                return True
        for start, end in self._sidewalk_road_mask(sidewalk_id, allow_crossings=True):
            if start <= position <= end:
                return True
        return False

    def _spawn_point_world_pos(self, spawn):
        """World [x, z] of a spawn point, via its own lane geometry."""
        lane = self.road_network.get_lane(spawn.lane_id)
        if lane is None:
            return None
        road = self.road_network.get_road(lane.road_id)
        if road is None:
            return None
        return self._lane_world_pos(lane, road, spawn.position)

    def set_vehicle_mix(self, mix):
        """
        Set (or, with None/{}, clear) the background vehicle-type mix.

        `mix` is {type: weight} over the types this engine can draw
        (VEHICLE_DIMENSIONS_M, minus 'emergency', which is dispatched with a
        mission rather than spawned as traffic). Weights are normalised.
        Raises ValueError for an unknown type or no positive weight, rather
        than quietly spawning cars.
        """
        if not mix:
            self._vehicle_mix = None
            return None
        allowed = set(VEHICLE_DIMENSIONS_M) - {'emergency'}
        unknown = sorted(set(mix) - allowed)
        if unknown:
            raise ValueError(f"unknown vehicle type(s) {unknown}; "
                             f"allowed: {sorted(allowed)}")
        clean = {k: float(w) for k, w in mix.items() if float(w) > 0}
        total = sum(clean.values())
        if total <= 0:
            raise ValueError("vehicle mix has no positive weight")
        self._vehicle_mix = {k: w / total for k, w in clean.items()}
        return dict(self._vehicle_mix)

    def network_lane_km(self):
        """Total driveable lane length of the loaded network, in km (the
        same figure network_vehicle_capacity is derived from)."""
        total_m = 0.0
        for road in getattr(self.road_network, 'roads', []):
            length = self.road_network.get_road_length(road)
            lanes = len(getattr(road, 'lanes', [])) or 1
            total_m += max(0.0, length) * lanes
        return total_m / 1000.0

    def traffic_snapshot(self):
        """
        Live population by type with instantaneous speeds in km/h -- what a
        measured traffic-flow report is compared against. Read-only.
        """
        by_type = {}
        for v in self.vehicles:
            by_type.setdefault(v.type, []).append(
                self._vehicle_speed_mps(v) * 3.6)

        def stats(speeds):
            s = sorted(speeds)
            if not s:
                return {"n": 0}

            def pct(p):
                k = (len(s) - 1) * p
                lo, hi = int(math.floor(k)), int(math.ceil(k))
                return s[lo] + (s[hi] - s[lo]) * (k - lo)
            return {"n": len(s), "mean": round(sum(s) / len(s), 2),
                    "p15": round(pct(0.15), 2), "p50": round(pct(0.5), 2),
                    "p85": round(pct(0.85), 2), "max": round(s[-1], 2)}

        return {
            "time": self.time,
            "vehicles": len(self.vehicles),
            "pedestrians": len(self.pedestrians),
            "vehicles_by_type": {t: {"count": len(sp), "speed_kmh": stats(sp)}
                                 for t, sp in by_type.items()},
            "vehicle_mix": dict(self._vehicle_mix) if self._vehicle_mix else None,
            "turn_weights": dict(self._turn_weights) if self._turn_weights else None,
            "turn_movements": dict(self.turn_movements),
            "turn_movements_four_way": dict(self.turn_movements_four_way),
            "turn_crossings": dict(self.turn_crossings),
            "target_vehicles": self._target_vehicles,
            "target_pedestrians": self._target_pedestrians,
        }

    def network_vehicle_capacity(self):
        """
        How many vehicles this map can hold before it is saturated.

        Derived from the network's own total lane length (see
        LANE_METRES_PER_VEHICLE) rather than hardcoded, so it stays correct
        if the map changes.
        """
        total_m = 0.0
        for road in getattr(self.road_network, 'roads', []):
            length = self.road_network.get_road_length(road)
            lanes = len(getattr(road, 'lanes', [])) or 1
            total_m += max(0.0, length) * lanes
        return max(MIN_NETWORK_VEHICLE_CAPACITY,
                   int(total_m / LANE_METRES_PER_VEHICLE))

    def set_population(self, vehicles=None, pedestrians=None, vehicle_types=None,
                       near=None):
        """
        Make the live population MATCH the requested counts, trimming or
        topping up as needed, rather than adding to whatever is already
        there.

        This is what "create a scene with 25 vehicles" has to mean. The
        additive behaviour it replaces is why repeatedly using the scenario
        controls drove the map to 106 vehicles and total gridlock -- each
        scenario stacked on the last, and nothing ever removed anything.

        Trimming removes the vehicles furthest along their current lane
        (closest to being recycled anyway), so it never deletes a vehicle
        an evaluator is currently watching approach a junction, and never
        removes an emergency vehicle on an active mission.

        Returns a dict describing what actually changed, including any
        shortfall against the request -- a target above
        network_vehicle_capacity() is clamped and reported, not silently
        honoured into gridlock.
        """
        result = {"vehicles": 0, "pedestrians": 0, "total": 0,
                  "removed_vehicles": 0, "removed_pedestrians": 0,
                  "capacity": self.network_vehicle_capacity(), "clamped": False}

        if vehicles is not None:
            target = max(0, int(vehicles))
            capacity = result["capacity"]
            if target > capacity:
                target = capacity
                result["clamped"] = True

            protected = set(self.emergency_missions.keys())
            current = [v for v in self.vehicles if v.id not in protected]
            surplus = len(self.vehicles) - target
            if surplus > 0:
                # furthest along their lane first
                current.sort(key=lambda v: v.position, reverse=True)
                doomed = {v.id for v in current[:surplus]}
                self.vehicles = [v for v in self.vehicles if v.id not in doomed]
                result["removed_vehicles"] = len(doomed)
            elif surplus < 0:
                added = self.spawn_agents({
                    "vehicles": -surplus,
                    "pedestrians": 0,
                    "vehicle_types": vehicle_types,
                    "near": near,
                })
                result["vehicles"] = added["vehicles"]

        if pedestrians is not None:
            target = max(0, int(pedestrians))
            surplus = len(self.pedestrians) - target
            if surplus > 0:
                # Only ever remove pedestrians safely on a sidewalk; one
                # mid-crossing must be allowed to finish rather than
                # vanishing out of the road in front of an evaluator.
                safe = [p for p in self.pedestrians if p.state == 'SIDEWALK']
                doomed = {p.id for p in safe[:surplus]}
                self.pedestrians = [p for p in self.pedestrians if p.id not in doomed]
                result["removed_pedestrians"] = len(doomed)
            elif surplus < 0:
                for _ in range(-surplus):
                    if self._spawn_one_pedestrian(near=near) is not None:
                        result["pedestrians"] += 1

        # set_population states an absolute target, so it replaces the
        # maintenance target outright (spawn_agents, which adds, adjusts it
        # relatively instead).
        if vehicles is not None:
            self._target_vehicles = max(0, int(vehicles))
        if pedestrians is not None:
            self._target_pedestrians = max(0, int(pedestrians))
        self._population_focus = near

        result["total"] = result["vehicles"] + result["pedestrians"]
        result["active_vehicles"] = len(self.vehicles)
        result["active_pedestrians"] = len(self.pedestrians)
        result["target_vehicles"] = self._target_vehicles
        result["target_pedestrians"] = self._target_pedestrians
        return result

    def _maintain_population(self):
        """
        Top the population back up to the active scenario's target.

        Spawning refuses (rather than stacking two agents on one another)
        whenever no point on the map is momentarily clear; nothing retried
        those refusals, so every one permanently shrank the city. See
        POPULATION_TOPUP_INTERVAL_S for the measured decay.

        Adds only, never removes: a scenario that wants FEWER agents says so
        through set_population, which handles the removal side under its own
        safety rules (never deleting a pedestrian mid-crossing).
        """
        if self.time - self._last_topup_time < POPULATION_TOPUP_INTERVAL_S:
            return
        self._last_topup_time = self.time
        near = self._population_focus

        short = self._target_vehicles - len(self.vehicles)
        if short > 0:
            self.spawn_agents({
                "vehicles": min(short, POPULATION_TOPUP_MAX_PER_PASS),
                "pedestrians": 0,
                "near": near,
            })
            # spawn_agents recomputes the target from what it managed to
            # place; restore the scenario's own figure so a refusal here is
            # retried next pass instead of becoming the new normal.
            self._target_vehicles = max(self._target_vehicles,
                                        len(self.vehicles))

        short_peds = self._target_pedestrians - len(self.pedestrians)
        if short_peds > 0:
            target = self._target_pedestrians
            for _ in range(min(short_peds, POPULATION_TOPUP_MAX_PER_PASS)):
                self._spawn_one_pedestrian(near=near)
            self._target_pedestrians = target

    # ------------------------------------------------------------------ #
    # EMERGENCY RESPONSE                                                 #
    # ------------------------------------------------------------------ #

    def spawn_emergency_response(self, location=None, kind='ambulance'):
        """
        Dispatch an emergency vehicle to a named place on the map.

        Unlike spawn_agents(vehicle_type='emergency'), which drops an
        emergency vehicle at an arbitrary spawn point with nowhere to be,
        this places it on a lane that genuinely APPROACHES the target
        junction, EMERGENCY_SPAWN_UPSTREAM_M back from that junction's stop
        line, and gives it a mission with a start, an arrival and an end.

        Args:
            location: free-text place name (see RoadNetwork.resolve_location).
                None targets the map's primary junction.
            kind:     'ambulance' | 'fire' | 'police' (affects the label only —
                      all three drive identically, and pretending otherwise
                      would be a fabricated difference).

        Returns:
            dict describing the dispatch, including "status": "ok" | "error".
        """
        target = (self.road_network.resolve_location(location) if location
                  else self.road_network.primary_intersection())
        if target is None:
            return {
                "status": "error",
                "message": f"Unknown location: {location!r}",
                "known_locations": [loc["id"] for loc in self.road_network.list_locations()],
            }

        placement = self._pick_emergency_approach(target)
        if placement is None:
            return {"status": "error",
                    "message": f"No usable approach lane into {target.id}"}

        lane_id, position = placement

        # Same monotonic id sequence as every other spawn: len(self.vehicles)
        # repeats the id of a live vehicle once any vehicle has exited or the
        # population was reduced (release pass 2026-10-06: EV-01 and a car
        # were both vehicle_0060).
        vehicle = Vehicle(
            id           = f"vehicle_{self._next_vehicle_seq:04d}",
            lane_id      = lane_id,
            position     = position,
            speed        = self._spawn_speed_fraction(lane_id, 'emergency'),
            vehicle_type = 'emergency',
        )
        self._next_vehicle_seq += 1
        self.vehicles.append(vehicle)

        kind = kind if kind in EMERGENCY_KIND_LABELS else 'ambulance'
        unit_number = len(self.emergency_missions) + 1
        label = f"{EMERGENCY_KIND_LABELS[kind]} EV-{unit_number:02d}"

        mission = EmergencyMission(
            vehicle_id = vehicle.id,
            label      = label,
            kind       = kind,
            target_id  = target.id,
            target_pos = getattr(target, 'position', [0, 0]),
            time       = self.time,
        )
        self.emergency_missions[vehicle.id] = mission
        self._emergency_log.append(mission)

        print(f"🚑 [EMERGENCY] {label} dispatched to {target.id} "
              f"via {lane_id} @ t={position:.3f}")

        return {
            "status":       "ok",
            "vehicle_id":   vehicle.id,
            "label":        label,
            "kind":         kind,
            "target_id":    target.id,
            "target_name":  getattr(target, 'name', target.id),
            "target_pos":   list(getattr(target, 'position', [0, 0])),
            "lane_id":      lane_id,
            "spawn_position": round(position, 4),
        }

    def _pick_emergency_approach(self, intersection):
        """
        Choose (lane_id, position) for an emergency vehicle approaching
        `intersection`.

        Prefers an incoming lane with enough clear road behind its stop line
        to place the vehicle EMERGENCY_SPAWN_UPSTREAM_M back, and that is
        clear AT the spawn point itself, so the EV is never wedged into a
        stationary queue or dropped on top of another vehicle.

        Among the lanes that satisfy that, it then prefers the one carrying
        the MOST traffic between the spawn point and the junction.

        That second key is the difference between an emergency response that
        can be observed and one that cannot. Measured on the live server
        before it existed: the dispatcher picked lane_main_ew_1, the
        ambulance drove the whole 175 m approach at 14.7 m/s with ZERO
        vehicles within 60 m of it at any point, and the EVA broadcast
        therefore had nobody to make yield. The alert was working; there was
        simply no one on that street to receive it.

        This changes only WHICH approach is chosen. It does not touch the
        spawn-clearance rule (still the primary key, still ascending), the
        EVA range, the yielding decision, or anything a vehicle does once it
        receives the message.

        Returns None when the junction has no usable approach.
        """
        candidates = []
        for lane_id in getattr(intersection, 'incoming_lanes', []):
            lane = self.road_network.get_lane(lane_id)
            if lane is None:
                continue
            road = self.road_network.get_road(lane.road_id)
            if road is None:
                continue
            road_length = self.road_network.get_road_length(road)
            if road_length <= 0:
                continue

            stop = next((t for ix_id, t in self.road_network.lane_stops.get(lane_id, [])
                         if ix_id == intersection.id), None)
            if stop is None:
                continue

            position = stop - (EMERGENCY_SPAWN_UPSTREAM_M / road_length)
            if position < 0.01:
                # Not enough approach road on this lane — use whatever there
                # is rather than skipping the junction entirely.
                position = 0.01
            if position >= stop:
                continue

            def occupants_at(t):
                return sum(
                    1 for v in self.vehicles
                    if v.lane_id == lane_id and abs(v.position - t) * road_length < SPAWN_SAFE_GAP_M
                )
            occupants = occupants_at(position)
            # Occupied (2026-11-10): with several dispatches to one junction
            # every approach can already hold an emergency vehicle at the
            # spawn point, and the least-occupied one was then used anyway --
            # the fourth ambulance was placed 0.05-0.27 m from the first
            # (a footprint collision at t = 0 on seeds 7, 1234 and 2024,
            # tools/multi_ev_census.py `dispatch_traffic`). Step back along
            # the approach to the first clear spot instead.
            step = SPAWN_SAFE_GAP_M / road_length
            back = position
            while occupants and back - step >= 0.01:
                back -= step
                if occupants_at(back) == 0:
                    position, occupants = back, 0
            # Traffic between the spawn point and the junction: the vehicles
            # that will actually be in front of the EV and can be seen to
            # respond to it. Counted from `position` forward, so a vehicle
            # sitting behind the spawn point is not credited.
            ahead = sum(
                1 for v in self.vehicles
                if v.lane_id == lane_id and position < v.position <= stop
            )
            approach_m = (stop - position) * road_length
            # Ascending sort: clear spawn first (safety), then the MOST
            # traffic ahead (negated), then the longest run-up.
            candidates.append((occupants, -ahead, -approach_m, lane_id, position))

        if not candidates:
            return None

        candidates.sort()
        occ, _neg_ahead, _neg_len, lane_id, position = candidates[0]
        if occ:
            # Nowhere clear on any approach: refuse, rather than place an
            # emergency vehicle on top of another vehicle.
            return None
        return lane_id, position

    def _update_emergency_missions(self):
        """
        Advance every active emergency call, and retire finished ones.

        A mission goes RESPONDING -> AT_SCENE once the vehicle is within
        EMERGENCY_ARRIVAL_RADIUS_M of its target junction, then CLEARED once
        it has travelled EMERGENCY_CLEAR_DISTANCE_M beyond it (or the
        EMERGENCY_MAX_MISSION_S ceiling is hit). A cleared vehicle is removed
        from the simulation, which is what lets an evaluator see traffic
        return to normal instead of the whole city yielding indefinitely.
        """
        if not self.emergency_missions:
            return

        by_id = {v.id: v for v in self.vehicles}

        for vehicle_id, mission in list(self.emergency_missions.items()):
            vehicle = by_id.get(vehicle_id)
            if vehicle is None:
                # Vehicle already gone (recycled at the end of its lane).
                # Whether that counts as a completed response depends on
                # whether it ever got there — see EmergencyMission.outcome.
                mission.state = 'CLEARED'
                mission.outcome = ('arrived' if mission.arrived_time is not None
                                   else 'lost')
                mission.cleared_time = self.time
                del self.emergency_missions[vehicle_id]
                continue

            pos = self._get_vehicle_world_pos(vehicle)
            if pos is None:
                continue

            distance = math.hypot(pos[0] - mission.target_pos[0],
                                  pos[1] - mission.target_pos[1])
            # Route-progress watchdog. Progress means a NEW closest approach,
            # so a vehicle shuffling forward in a queue that is not getting
            # nearer the target is correctly counted as making none. Measured
            # only while RESPONDING: once at the scene there is nowhere left
            # to progress to.
            if mission.state == 'RESPONDING':
                # Measured against the distance at the last RECORDED progress,
                # not against the running minimum. Against the running minimum
                # the epsilon can never be cleared -- at 12 m/s a 60 Hz tick
                # closes 0.2 m, the minimum absorbs it, and the comparison
                # `distance < minimum - 0.5` stays false for a vehicle driving
                # straight at its target (measured: max_no_progress_s 26.3 s
                # on a mission that arrived in 26.3 s).
                if distance < mission.progress_ref_m - EMERGENCY_PROGRESS_EPSILON_M:
                    mission.progress_ref_m = distance
                    mission.last_progress_time = self.time
                    mission.no_progress_s = 0.0
                else:
                    was_tripped = (mission.no_progress_s
                                   >= EMERGENCY_NO_PROGRESS_WARN_S)
                    mission.no_progress_s = self.time - mission.last_progress_time
                    mission.max_no_progress_s = max(mission.max_no_progress_s,
                                                    mission.no_progress_s)
                    if (not was_tripped and mission.no_progress_s
                            >= EMERGENCY_NO_PROGRESS_WARN_S):
                        mission.watchdog_trips += 1
                        print(f"🚑 [EMERGENCY] WATCHDOG {mission.label}: no "
                              f"route progress for "
                              f"{mission.no_progress_s:.1f}s at "
                              f"{distance:.1f} m from {mission.target_id}")
            mission.closest_distance_m = min(mission.closest_distance_m, distance)
            speed = self._vehicle_speed_mps(vehicle)
            mission.current_distance_m = distance
            mission.current_speed_mps = speed
            mission.eta_s = (distance / speed
                             if mission.state == 'RESPONDING'
                             and speed >= ETA_MIN_SPEED_MPS else None)
            mission.vehicles_yielding = self._eva_yielders_by_source.get(
                vehicle_id, 0)

            # Which junctions this call actually preempted — read back from
            # the intersection manager rather than assumed.
            #
            # Attributed to THIS vehicle: the junction it is itself requesting
            # this tick, resolved the same way the request was made. Before
            # 2026-09-27 this credited every junction with any live emergency
            # request to every active mission, so with two ambulances out each
            # was recorded as having preempted the other's junctions.
            # Since 2026-11-10 a junction serves one emergency vehicle's group
            # at a time (src/emergency_arbiter.py), so the request is credited
            # only when it is this vehicle's own approach group being served.
            upcoming = self._get_upcoming_signal(vehicle)
            if upcoming is not None:
                ix_id = upcoming[0]
                active = self.intersection_manager.is_emergency_active(ix_id)
                if active and active == self.road_network.get_lane_group(
                        vehicle.lane_id, ix_id):
                    mission.preempted_intersections.add(ix_id)

            elapsed = self.time - mission.dispatched_time

            if mission.state == 'RESPONDING' and distance <= EMERGENCY_ARRIVAL_RADIUS_M:
                mission.state = 'AT_SCENE'
                mission.arrived_time = self.time
                print(f"🚑 [EMERGENCY] {mission.label} reached {mission.target_id} "
                      f"after {elapsed:.1f}s")

            served = (mission.state == 'AT_SCENE'
                      and distance >= EMERGENCY_CLEAR_DISTANCE_M)
            timed_out = elapsed >= EMERGENCY_MAX_MISSION_S
            if served or timed_out:
                mission.state = 'CLEARED'
                # A mission that hit the ceiling without arriving is NOT a
                # completed response, and is not recorded as one.
                mission.outcome = ('arrived' if mission.arrived_time is not None
                                   else 'timeout')
                mission.cleared_time = self.time
                del self.emergency_missions[vehicle_id]
                self.vehicles = [v for v in self.vehicles if v.id != vehicle_id]
                if mission.outcome == 'arrived':
                    print(f"🚑 [EMERGENCY] {mission.label} cleared after "
                          f"{elapsed:.1f}s — traffic resuming")
                else:
                    print(f"🚑 [EMERGENCY] {mission.label} ENDED WITHOUT "
                          f"ARRIVING after {elapsed:.1f}s "
                          f"(closest {mission.closest_distance_m:.1f} m of "
                          f"{EMERGENCY_ARRIVAL_RADIUS_M:.0f} m, longest stretch "
                          f"with no route progress "
                          f"{mission.max_no_progress_s:.1f}s)")

    def emergency_status(self):
        """Live view of every emergency call this session, newest last."""
        return {
            "active":  [m.to_dict() for m in self.emergency_missions.values()],
            "history": [m.to_dict() for m in self._emergency_log],
        }

    def _spawn_one_pedestrian(self, near=None):
        """
        Place a new pedestrian on the sidewalk network.

        Most pedestrians are placed on the APPROACH to a real crossing,
        walking toward it (see PEDESTRIAN_SPAWN_AT_CROSSING_FRACTION), with
        crossings nearer the town centre weighted more heavily. The rest are
        scattered along the sidewalks as before. This changes only where a
        pedestrian starts — the SIDEWALK -> WAITING -> CROSSING -> SIDEWALK
        behaviour that follows is untouched.

        This map's sidewalks are drawn as one continuous straight polyline
        for a road's whole length, so a fraction along one does sometimes
        land inside a crossing road's own lane corridor (e.g. where
        sidewalk_aleksanterinkatu_b, offset from Aleksanterinkatu, happens
        to pass straight through the Keskuskatu/road_main_ns lane corridor
        at intersection_north — see _pedestrian_in_lane_factor). Spawning
        is instantaneous, unlike a pedestrian who walks there over several
        seconds and gets braked for en route, so a candidate landing
        inside PED_VEHICLE_STOP_DISTANCE_M of any vehicle's current
        position is retried (a few random points, like _pick_spawn_point
        does for vehicles) instead of placed straight into it.
        """
        sidewalks = self.road_network.sidewalks
        if not sidewalks:
            return None

        vehicle_positions = [
            self._get_vehicle_world_pos(v) for v in self.vehicles
        ]
        vehicle_positions = [p for p in vehicle_positions if p]

        def too_close(sidewalk_id, position):
            sw = self.road_network.get_sidewalk(sidewalk_id)
            geom = (sw or {}).get('geometry') or []
            if len(geom) < 2 or not vehicle_positions:
                return False
            world = polyline_point_at_fraction(geom, position)
            return any(
                (world[0] - vx) ** 2 + (world[1] - vz) ** 2 <= PED_VEHICLE_STOP_DISTANCE_M ** 2
                for vx, vz in vehicle_positions
            )

        def on_the_road(sidewalk_id, position):
            """Would this candidate put the pedestrian in a traffic lane?"""
            sw = self.road_network.get_sidewalk(sidewalk_id)
            geom = (sw or {}).get('geometry') or []
            if len(geom) < 2:
                return True  # unusable geometry — never place here
            return self._sidewalk_point_in_road(sidewalk_id, position)

        def in_focus(sidewalk_id, position):
            """Is this candidate within the scenario's named location?"""
            if near is None:
                return True
            sw = self.road_network.get_sidewalk(sidewalk_id)
            geom = (sw or {}).get('geometry') or []
            if len(geom) < 2:
                return False
            world = polyline_point_at_fraction(geom, position)
            return math.hypot(world[0] - near[0],
                              world[1] - near[1]) <= LOCATION_FOCUS_RADIUS_M

        def acceptable(sidewalk_id, position):
            return (not on_the_road(sidewalk_id, position)
                    and not too_close(sidewalk_id, position)
                    and in_focus(sidewalk_id, position))

        candidate = None
        walk_dir = random.choice((1, -1))
        attempts = 0

        # Preferred placement: on the approach to a real crossing.
        if random.random() < PEDESTRIAN_SPAWN_AT_CROSSING_FRACTION:
            for _ in range(PEDESTRIAN_SPAWN_MAX_ATTEMPTS):
                attempts += 1
                placement = self._pick_crossing_approach()
                if placement is None:
                    break
                sidewalk_id, position, walk_dir = placement
                if acceptable(sidewalk_id, position):
                    candidate = (sidewalk_id, position)
                    break

        # Fallback: anywhere on the sidewalk network that is genuinely off
        # the carriageway.
        if candidate is None:
            for _ in range(PEDESTRIAN_SPAWN_MAX_ATTEMPTS):
                attempts += 1
                sw = random.choice(sidewalks)
                position = random.uniform(0.05, 0.95)
                if acceptable(sw['id'], position):
                    candidate = (sw['id'], position)
                    break

        # Last resort: relax the *vehicle proximity* rule (a car parked
        # near a sidewalk is a temporary condition) but NEVER the
        # in-the-lane rule, which is a hard geometric invariant.
        if candidate is None:
            for _ in range(PEDESTRIAN_SPAWN_MAX_ATTEMPTS):
                attempts += 1
                sw = random.choice(sidewalks)
                position = random.uniform(0.05, 0.95)
                # Location focus is a preference and is relaxed here;
                # on_the_road is a hard invariant and never is.
                if not on_the_road(sw['id'], position):
                    candidate = (sw['id'], position)
                    break

        if candidate is None:
            # Refuse rather than place a pedestrian in the road, and say so
            # instead of failing silently — a scenario that asked for more
            # pedestrians than the map has valid room for should report the
            # shortfall, not fake it.
            self.spawn_rejections.append({
                "kind": "pedestrian",
                "reason": "no valid sidewalk point clear of every vehicle lane",
                "attempts": attempts,
                "tick": self.tick,
            })
            return None

        sidewalk_id, position = candidate
        ped = Pedestrian(
            id          = f"ped_{self._next_pedestrian_seq:04d}",
            sidewalk_id = sidewalk_id,
            position    = position,
            walk_dir    = walk_dir,
        )
        self._next_pedestrian_seq += 1
        self.pedestrians.append(ped)
        return ped

    def _pick_crossing_approach(self):
        """
        Choose (sidewalk_id, position, walk_dir) on the approach to a real
        crossing, weighted toward the town centre.

        Returns None if the map has no crossings wired to sidewalks, in
        which case the caller falls back to uniform scattering.
        """
        rn = self.road_network
        entries = []
        for sidewalk_id, crossings in rn.sidewalk_crosswalks.items():
            sw = rn.get_sidewalk(sidewalk_id)
            geom = (sw or {}).get('geometry') or []
            if len(geom) < 2:
                continue
            length = polyline_length(geom)
            if length <= 0:
                continue
            for crosswalk_id, t, _key in crossings:
                cw_geom = rn.crosswalk_geometry.get(crosswalk_id)
                if cw_geom is None:
                    continue
                entries.append((sidewalk_id, length, t, cw_geom['a']))

        if not entries:
            return None

        centre = rn.primary_intersection()
        centre_pos = list(getattr(centre, 'position', [0.0, 0.0])) if centre else [0.0, 0.0]

        weights = []
        for _sw_id, _length, _t, world in entries:
            distance = math.hypot(world[0] - centre_pos[0], world[1] - centre_pos[1])
            weights.append(1.0 / (1.0 + distance / PEDESTRIAN_SPAWN_CENTRE_BIAS_M))

        sidewalk_id, length, t, _world = random.choices(entries, weights=weights, k=1)[0]

        back_m = random.uniform(*PEDESTRIAN_SPAWN_APPROACH_RANGE_M)
        back_t = back_m / length

        # Approach from whichever side leaves room on the sidewalk, so the
        # pedestrian is always genuinely walking TOWARD the crossing.
        if t - back_t >= 0.02:
            return sidewalk_id, t - back_t, 1
        if t + back_t <= 0.98:
            return sidewalk_id, t + back_t, -1
        return sidewalk_id, max(0.02, min(0.98, t)), (1 if t < 0.5 else -1)

    def clear(self):
        """Clear all vehicles and reset simulation."""
        self.vehicles = []
        self.tick = 0
        self.time = 0.0
        self._msg_counter = 0
        self._map_cache = {}
        self._map_emit_tick = {}
        self._active_ica = []
        self._msg_log.clear()
        self._msg_total_generated = 0
        self._msg_total_delivered = 0
        self._ica_conflicts_total = 0
        self._last_following_factors = {}
        self.pedestrians = []
        self._next_pedestrian_seq = 0
        self._next_vehicle_seq = 0
        self.spawn_rejections = []
        self._blocking_sources = {}
        self._deadlock_groups = []
        self._gate_holds = {}
        self._crossing_gate_holds = {}
        self._carry_blockers = {}
        self._target_vehicles = 0
        self._target_pedestrians = 0
        self._population_focus = None
        self._last_topup_time = 0.0
        self._reset_turn_counters()
        self._intersection_occupants = {}
        self._last_pedestrian_factors = {}
        # vehicle_id -> the predicted-path pedestrian hazard it is reacting
        # to this tick (see _pedestrian_hazard_factor). Rebuilt every tick.
        self._ped_hazards = {}
        # id(ped) -> (tick, trajectory); see _pedestrian_trajectory.
        self._ped_traj_cache = {}
        # vehicle_id -> {factor name: value} for emergency vehicles only,
        # so the driving state (EMERGENCY_PRIORITY / CAUTION / BLOCKED)
        # and its binding cause are read from the factors actually applied.
        self._emergency_factor_breakdown = {}
        self.v2x_events.clear()
        self._yield_reasons = {}
        self._eva_yielders_by_source = {}
        self.emergency_missions = {}
        self._emergency_log.clear()
        self.ai_advisories = {}
        self.ai_priority_requests = {}
        self.ai_route_preferences = {}
        self._ai_bound = {}
        self._ai_priority_applied = {}
        self.v2x_bus.reset()
        if self.ai_stack is not None:
            self.ai_stack.reset(self)
        self.emergency_observer = EmergencyObserver()
        self.ev_arbiter.reset()
        self.collision_count = 0
        self.collision_count_vehicle_vehicle = 0
        self.collision_count_vehicle_pedestrian = 0
        self.near_miss_count = 0
        self.min_separation_observed = None
        self._pair_severity = {}
        self.signal_compliance.reset()
        self.weather.set(WeatherCondition.CLEAR)
        self.v2x_channel.configure(ChannelConfig())
        self.v2x_channel.weather = self.weather
        self.v2x_channel.forget()


    # ------------------------------------------------------------------ #
    # WEATHER-SCALED DISTANCES AND SPEEDS                                #
    # ------------------------------------------------------------------ #
    #
    # Each accessor below is the module constant times a weather factor.
    # Under CLEAR weather every factor is exactly 1.0, so each returns its
    # constant unchanged and nothing about the simulation moves.
    #
    # They exist as methods rather than as recomputed locals so that the
    # PREDICTION sites and the MOVEMENT sites read the same number. A
    # pedestrian who walks at one speed while the vehicle-conflict check
    # projects them at another is how a yielding model produces a
    # vehicle/pedestrian collision, so both go through one accessor.

    def set_weather(self, condition, intensity=1.0):
        """Change conditions. Returns the model, for chaining/reporting."""
        applied = self.weather.set(condition, intensity)
        # The channel reads weather for radio and perception range, so it
        # must point at the same model instance, not a copy taken earlier.
        self.v2x_channel.weather = self.weather
        return applied

    def configure_v2x(self, config):
        """
        Replace the V2X channel configuration.

        Accepts a ChannelConfig or a plain dict. Returns the applied config
        so a caller reporting "V2X was set to X" is reporting what the
        engine actually holds.
        """
        if not isinstance(config, ChannelConfig):
            config = ChannelConfig.from_dict(config)
        self.v2x_channel.configure(config)
        self.v2x_channel.weather = self.weather
        return config

    def _wx_following_hard_stop_gap_m(self):
        """Gap at which a follower is hard-stopped behind its leader."""
        return FOLLOWING_HARD_STOP_GAP_M * self.weather.following_gap_factor

    def _wx_following_slowdown_zone_m(self):
        """Gap beyond which a follower is unaffected by its leader."""
        return FOLLOWING_SLOWDOWN_ZONE_M * self.weather.following_gap_factor

    def _wx_signal_approach_distance_m(self, vehicle=None):
        """
        How far ahead of a stop line a vehicle starts braking.

        Without a vehicle this is the fixed, weather-scaled distance, which
        is what every caller that is not making a per-vehicle decision
        wants. With one, the result is widened to that vehicle's own
        stopping distance when the fixed figure would be too short for the
        speed it is actually travelling -- see SIGNAL_REACTION_TIME_S for
        the derivation and for the measurement showing this never binds at
        this map's speeds.
        """
        fixed = (SIGNAL_APPROACH_DISTANCE_M
                 * self.weather.signal_approach_factor)
        if vehicle is None:
            return fixed
        return max(fixed, self._stopping_distance_m(vehicle))

    def _stopping_distance_m(self, vehicle, include_margin=True):
        """
        Reaction distance + braking distance + safety margin, in metres,
        for this vehicle at its CURRENT speed.

        Uses the speed the vehicle is actually travelling, not its
        base_speed: a vehicle already slowed by traffic ahead needs less
        room, and using the nominal speed would hold a crawling queue back
        from the line for no reason.

        Weather widens this the same way it widens the fixed distance --
        signal_approach_factor is >= 1.0 for every profile and exactly 1.0
        for clear (see src/conditions/weather.py), so this is the identity
        in clear conditions.
        """
        speed_mps = abs(self._vehicle_speed_mps(vehicle))
        reaction = speed_mps * SIGNAL_REACTION_TIME_S
        braking = (speed_mps * speed_mps) / (2.0 * SIGNAL_BRAKING_DECEL_MPS2)
        # include_margin=False gives the PHYSICAL distance: whether contact
        # can be avoided at all, as opposed to where the vehicle aims to
        # come to rest. The pedestrian-conflict detector asks the former.
        margin = SIGNAL_STOPPING_MARGIN_M if include_margin else 0.0
        return ((reaction + braking + margin)
                * self.weather.signal_approach_factor)

    def _wx_pedestrian_walk_speed_mps(self):
        """Footway walking speed."""
        return (PEDESTRIAN_WALK_SPEED_MPS
                * self.weather.pedestrian_speed_factor)

    def _wx_pedestrian_cross_speed_mps(self):
        """
        Carriageway crossing speed.

        Used by the movement step AND by every check that predicts where a
        crossing pedestrian will be (crossing-entry conflict, turn-arc
        clearance, vehicle path projection). One accessor keeps them
        consistent under weather.
        """
        return (PEDESTRIAN_CROSS_SPEED_MPS
                * self.weather.pedestrian_speed_factor)

    # ------------------------------------------------------------------ #
    # PRIVATE — POSITION & RANGE HELPERS                                 #
    # ------------------------------------------------------------------ #

    def _get_vehicle_world_pos(self, vehicle):
        """Helper to resolve a vehicle's world [x, z] position."""
        pos, _rotation = self._resolve_vehicle_pose(vehicle)
        return pos

    def _lane_world_pos(self, lane, road, position):
        """
        World [x, z] on `lane`'s own physically-offset centerline at
        this lane's own direction-of-travel fraction `position` (0 where
        a vehicle starts traversing this lane, 1 where it finishes).

        Map lane centerlines are laterally offset from the shared road
        centerline (one side per direction — see data/maps/keskustori.json)
        and, for 'backward' lanes, recorded in the OPPOSITE point order
        (centerline[0] ~ road.end, centerline[-1] ~ road.start) — i.e. the
        stored point order ALREADY encodes that a backward lane's own
        journey runs road.end -> road.start. Sampling straight at fraction
        `position` (no further flip) is what actually makes that lane's
        vehicles travel the opposite physical direction from a forward
        lane's; a previous version of this method also flipped `position`
        itself here, which composed with the reversed storage and
        canceled back out, leaving every lane — forward or backward —
        kinematically travelling road.start -> road.end. That made both
        lanes of every two-way road carry traffic the same physical
        direction (only laterally offset), the root cause of this map
        never showing real opposing traffic. See RoadNetwork.lane_frame_t
        for the matching fix on the stop-line/crosswalk/turn-anchoring
        side, and _lane_direction_vector below for the tangent-vector
        side — all three must agree on which frame `position` lives in.
        Falls back to the shared road line only if the lane has no
        centerline of its own.
        """
        centerline = lane.centerline if (lane and lane.centerline and len(lane.centerline) >= 2) else [road.start, road.end]
        t = max(0.0, min(1.0, position))
        return polyline_point_at_fraction(centerline, t)

    def _resolve_vehicle_pose(self, vehicle):
        """
        Resolve a vehicle's world [x, z] position and heading (radians).
        Single source of truth for rendered/broadcast position, shared by
        _get_vehicle_world_pos (emergency/EVA range checks) and
        get_state()'s vehicle serialization, so both stay consistent.

        Straight-through travel (no active turn_arc) interpolates along
        the current lane's OWN offset centerline (_lane_world_pos) — not
        the shared, unoffset road line — so opposite-direction lanes of
        the same road render at physically separate world coordinates
        instead of overlapping (this is what the map's per-lane centerline
        offsets in the JSON actually encode; previously nothing read
        them). Heading is the tangent of that same interpolation (a
        central difference a small step either side of `position`), which
        naturally points the way the lane is actually being traversed —
        no separate direction-tag flip needed.

        A vehicle that just changed lanes at an intersection via a
        left/right turn (see _try_intersection_transition) carries a
        short-lived turn_arc: a cubic Bezier from the point it left the
        incoming lane's own offset centerline to a point a short distance
        down the outgoing lane's own offset centerline, tangent-matched at
        both ends to each lane's own travel direction. This makes the
        *rendered* position sweep through the intersection instead of
        snapping onto the new lane's straight line. The arc self-clears
        once the vehicle's fractional `position` (the real kinematic state
        driving stop-line/following/preemption math, untouched by any of
        this) passes its end, after which this falls back to plain
        straight-line interpolation on the new lane.
        """
        # Memoised on (identity, lane, position, arc) -- the complete set
        # of inputs this function reads. A vehicle's pose is resolved
        # dozens of times per tick (following, clearance, ICA, collision,
        # crossing and V2X range checks all ask for it independently) and
        # recomputing the polyline interpolation each time was the single
        # largest cost in the profile at 50 vehicles. Because the key is
        # the full input set, a cache hit is by construction the value the
        # uncached function would have returned; the cache is dropped at
        # the top of every update() so it can never outlive a tick.
        arc = getattr(vehicle, 'turn_arc', None)
        lat = getattr(vehicle, 'lateral_offset', 0.0) or 0.0
        lat_slope = getattr(vehicle, 'lateral_slope', 0.0) or 0.0
        lat_v = lat_slope
        cache_key = (id(vehicle), vehicle.lane_id, vehicle.position,
                     None if arc is None else arc['start_t'], lat, lat_slope)
        cached = self._pose_cache.get(cache_key)
        if cached is not None:
            return cached

        lane = self.road_network.get_lane(vehicle.lane_id)
        if lane is None:
            return [0.0, 0.0], 0.0
        road = self.road_network.get_road(lane.road_id)
        if road is None or len(road.start) < 2 or len(road.end) < 2:
            return [0.0, 0.0], 0.0

        if arc is not None and vehicle.position >= arc['end_t']:
            vehicle.turn_arc = None
            arc = None

        if arc is not None:
            # Arc-length parameterised (vk.arc_point_at_fraction): equal lane
            # steps are equal distances along the curve, and PASS 2 advances
            # the lane fraction at vk.arc_rate_scale, so the drawn vehicle
            # moves along the curve at exactly its commanded speed.
            x, z, tangent = vk.arc_point_at_fraction(arc, vehicle.position)
            rotation = tangent if tangent is not None else 0.0
            result = ([round(x, 3), round(z, 3)], rotation)
            self._pose_cache[cache_key] = result
            return result

        pos_now = self._lane_world_pos(lane, road, vehicle.position)
        step = 0.01
        pos_ahead  = self._lane_world_pos(lane, road, min(1.0, vehicle.position + step))
        pos_behind = self._lane_world_pos(lane, road, max(0.0, vehicle.position - step))
        dx = pos_ahead[0] - pos_behind[0]
        dz = pos_ahead[1] - pos_behind[1]
        rotation = math.atan2(dz, dx) if (dx or dz) else 0.0
        if lat or lat_v:
            # Lateral offset along the right-hand normal (-sin h, cos h), and
            # the heading turned by the path angle the lateral motion makes
            # with the lane: tan(yaw) = lateral rate / forward speed. Forward
            # speed is the commanded m/s of this tick (speed is a fraction of
            # the road per second), floored so a vehicle that is stopped is
            # drawn along its lane -- a stopped car cannot move sideways, and
            # the manoeuvre code never moves one that is not moving forwards
            # (lateral rate <= forward speed x tan(LATERAL_MAX_YAW), so the
            # ratio below stays bounded all the way down to standstill).
            nx, nz = -math.sin(rotation), math.cos(rotation)
            pos_now = [pos_now[0] + nx * lat, pos_now[1] + nz * lat]
            if lat_slope:
                rotation += math.atan(lat_slope)
        result = ([round(pos_now[0], 3), round(pos_now[1], 3)], rotation)
        self._pose_cache[cache_key] = result
        return result

    def _get_upcoming_signal(self, vehicle):
        """
        Resolve the next signalled intersection ahead of a vehicle on its
        current lane.

        Returns:
            (intersection_id, stop_fraction, distance_m) or None if this
            lane has no upcoming signalled stop line this lap.
        """
        lane = self.road_network.get_lane(vehicle.lane_id)
        if lane is None:
            return None

        upcoming = self.road_network.get_upcoming_stop(vehicle.lane_id, vehicle.position)
        if upcoming is None:
            return None
        intersection_id, t = upcoming

        road = self.road_network.get_road(lane.road_id)
        if road is None:
            return None
        road_length = self.road_network.get_road_length(road)
        if road_length <= 0:
            return None

        dist_m = (t - vehicle.position) * road_length
        return (intersection_id, t, dist_m)

    def _signal_speed_factor(self, vehicle):
        """
        Speed multiplier (0.0-1.0) reflecting the traffic signal ahead, for
        THIS vehicle's own approach group (NS or EW) — not the intersection
        as a whole, so crossing traffic on the other group being green
        never lets this vehicle treat the signal as green too:
          GREEN            -> 1.0 always
          RED               -> ramps to 0.0 approaching the stop line
          YELLOW, far away  -> ramps to 0.0 (treated like RED)
          YELLOW, committed -> 1.0 (too close to stop safely, continue)
        Vehicles beyond SIGNAL_APPROACH_DISTANCE_M are unaffected.

        Bumper-aware: every distance below is measured from this vehicle's
        own FRONT BUMPER to the stop line (dist_m from _get_upcoming_signal
        is centre-to-line; front_gap_m subtracts this vehicle's own
        half-length), the same pattern already used for the pedestrian
        crosswalk stop (_pedestrian_speed_factor). Only the STOP/ramp
        target moves with vehicle length — the YELLOW commit test uses
        front_gap_m too, which only ever makes the commit window larger
        (front_gap_m <= dist_m always), so a vehicle that was committed
        under the old centre-based check is still committed here; none
        newly loses commitment and brakes because of this change.
        _get_upcoming_signal's own dist_m (centre-based) is left untouched
        for other callers (e.g. emergency preemption range, SPAT).

        "Yellow trap" fix: a vehicle that commits during YELLOW is not
        guaranteed to finish crossing before the phase timer expires and
        this group's signal reads RED -- YELLOW's own duration is fixed,
        independent of how far the vehicle still has to travel. RED has no
        commit exception, so without persisting the commitment, a vehicle
        already most of the way to (or, for a long bus/truck, already
        overlapping) the stop line got yanked to a dead stop the instant
        RED replaced YELLOW -- confirmed via a 300s/28-vehicle stress soak:
        a bus committed at a safe distance during YELLOW, the phase expired
        before it reached the line, and three separate cross-traffic
        vehicles then drove straight into its now-stationary, still mostly
        in-the-clear front end. Fix: remember the commitment
        (vehicle.committed_intersection_id) until the vehicle actually
        reaches/crosses that stop line, honouring it regardless of the
        signal state in between.
        """
        upcoming = self._get_upcoming_signal(vehicle)
        if upcoming is None:
            vehicle.committed_intersection_id = None
            return 1.0
        intersection_id, _t, dist_m = upcoming

        if vehicle.committed_intersection_id is not None and vehicle.committed_intersection_id != intersection_id:
            vehicle.committed_intersection_id = None  # that intersection is behind it now

        if vehicle.committed_intersection_id == intersection_id:
            return 1.0

        vehicle_length, _ = self._vehicle_dimensions(vehicle)
        front_gap_m = dist_m - (vehicle_length / 2.0)

        # Per-vehicle onset: the fixed distance, or this vehicle's own
        # stopping distance when that is longer (Phase 6). Only ever
        # widens, so a vehicle can begin slowing earlier than before but
        # never later.
        approach_distance = self._wx_signal_approach_distance_m(vehicle)
        if front_gap_m > approach_distance:
            return 1.0

        group = self.road_network.get_lane_group(vehicle.lane_id, intersection_id)
        signal_state = self.intersection_manager.get_signal_state(intersection_id, group)

        if signal_state == 'GREEN':
            vehicle.signal_stop_decision = None
            return 1.0
        # The stop-or-go decision is taken ONCE, when the vehicle first meets
        # this yellow inside its approach distance, and kept (2026-11-16).
        #
        # It used to be re-taken every tick. That was harmless while braking
        # was a proportional ramp, which shed speed far faster than the
        # stopping model assumes. With a constant-rate stop the vehicle is, by
        # construction, always just able to stop -- which the stopping model
        # (reaction time + margin on top of the braking distance) reads as
        # "cannot stop safely" a few metres from the line. Measured
        # (tools/brake_profile.py, yellow at 20 m): the car braked from 11 to
        # 4.9 m/s, was then declared committed 6 m out, and accelerated
        # through. A driver who has chosen to stop, and can, stops.
        #
        # The decision itself: go if it cannot stop safely from the speed it
        # is travelling -- the dilemma zone -- and stop otherwise. The zone
        # is the DRY stopping distance (17.0 m at 11 m/s, reached 1.5 s into
        # a 4 s yellow), no longer capped at YELLOW_COMMIT_DISTANCE_M: under
        # the cap a car 10-17 m out at 11 m/s was ordered to stop at up to
        # 8 m/s^2. Inside YELLOW_COMMIT_DISTANCE_M the rule is exactly what
        # it was, weather-scaled stopping distance included.
        if (signal_state == 'YELLOW'
                and getattr(vehicle, 'signal_stop_decision', None) != intersection_id):
            wet = self._stopping_distance_m(vehicle)
            dry = wet / max(self.weather.signal_approach_factor, 1e-9)
            # A vehicle STANDING short of the line has nothing to stop from:
            # it stays. The stopping distance carries a fixed 2.5 m margin,
            # so without this a car at rest with its bumper inside that
            # margin "could not stop safely", committed, and drove in when
            # whatever was holding it let go -- by then on red. Traced
            # (seed 2, 50 / 25, vehicle_0011): held at its line by the entry
            # gate through the whole yellow, released 0.2 s into the red,
            # entered, and stood on crosswalk_east_ew for 13.1 s in front of
            # a pedestrian who had the green. Pre-existing; it did not need
            # this pass's changes to happen, only their timing to be seen.
            standing = (abs(self._vehicle_speed_mps(vehicle)) < YELLOW_STANDING_SPEED_MPS
                        and front_gap_m > 0.0)
            if not standing and (
                    (front_gap_m <= YELLOW_COMMIT_DISTANCE_M and wet > front_gap_m)
                    or dry > front_gap_m):
                vehicle.committed_intersection_id = intersection_id
                return 1.0
        vehicle.signal_stop_decision = intersection_id

        # RED, or YELLOW-but-not-yet-committed: slow to a stop, front
        # bumper short of the line by SIGNAL_FRONT_BUMPER_GAP_M -- or, for a
        # vehicle creeping to pull aside for an emergency vehicle, by
        # YIELD_CREEP_STOP_LINE_GAP_M (still behind the line).
        stop_gap = (YIELD_CREEP_STOP_LINE_GAP_M if self._yield_creeping(vehicle)
                    else SIGNAL_FRONT_BUMPER_GAP_M)
        if front_gap_m <= stop_gap:
            return 0.0

        # A service stop that ends at the stop gap (see SERVICE_BRAKE_DECEL_
        # MPS2). The ramp this replaces was proportional to the gap it was
        # closing, so a vehicle approached its line exponentially and never
        # arrived (measured at intersection_main: vehicle_0022 14 micrometres
        # short of its stop point with a factor of 5.09e-07). A signal hold
        # is still a factor of exactly 0.0 -- the progress invariant and the
        # deadlock arbitration recognise nothing else as one.
        return self._stop_room_factor(vehicle, front_gap_m - stop_gap)

    def _can_stop_safely(self, vehicle, front_gap_m):
        """
        Can this vehicle stop before the line, from the speed it is
        actually travelling?

        This is the second half of the YELLOW rule, and it was missing.
        The commit test used to be distance ONLY: any vehicle inside
        YELLOW_COMMIT_DISTANCE_M continued, whatever its speed. The rule it
        was implementing is "stop when safely possible; continue only if
        stopping would be unsafe", and a distance threshold cannot express
        the second clause, because whether a stop is safe depends on how
        fast the vehicle is going.

        MEASURED consequence of the missing clause, on this map at
        intersection_main: a vehicle approaching a yellow from 28 m had
        already slowed to 3.27 m/s by the time its front bumper reached
        9.95 m from the line. It needed 4.70 m to stop and had 9.95 m --
        more than twice the room -- and committed anyway, accelerating back
        to 12.0 m/s and crossing. The independent detector then recorded
        that as a `committed_yellow_crossing`, which is a permitted
        category, so the behaviour was invisible in the compliance figures
        while being exactly the thing compliance is supposed to prevent.

        The same failure reaches ordinary traffic through a queue: a
        vehicle held short of the line by the car in front when the phase
        turns YELLOW is inside the commit distance at ~0 m/s, commits, and
        then proceeds into the junction against the RED that follows --
        still counted as a committed-yellow crossing.

        Stopping distance here is the same reaction + braking + margin
        model the approach onset uses (SIGNAL_REACTION_TIME_S), so a
        vehicle commits exactly when it is inside its own stopping
        distance -- the real dilemma zone -- and not merely when it is
        close.
        """
        return self._stopping_distance_m(vehicle) <= front_gap_m

    def _compute_following_leaders(self):
        """
        Resolve, for every vehicle, the nearest vehicle ahead of it on the
        same lane (by position, at the start of this tick).

        Returns:
            dict: vehicle.id -> Vehicle (the nearest leader ahead), for
                  every vehicle that has one. Vehicles with no leader ahead
                  in their lane this lap are simply absent from the dict.
        """
        lane_groups = {}
        for v in self.vehicles:
            lane_groups.setdefault(v.lane_id, []).append(v)

        leaders = {}
        for vlist in lane_groups.values():
            vlist.sort(key=lambda vv: vv.position)
            for i in range(len(vlist) - 1):
                leaders[vlist[i].id] = vlist[i + 1]
        # Same ordering kept per lane for the lateral-aware rules (emergency
        # passing, corridor planning, forward room for a pull-aside).
        self._lane_order = lane_groups
        return leaders

    def _following_speed_factor(self, vehicle, leader):
        """
        Speed multiplier (0.0-1.0) reflecting the bumper-to-bumper gap to
        the nearest vehicle ahead on the same lane:
          no leader                        -> 1.0
          gap >= FOLLOWING_SLOWDOWN_ZONE_M  -> 1.0 (open road)
          gap <= FOLLOWING_HARD_STOP_GAP_M  -> 0.0 (queued / stopped)
          otherwise                        -> linear ramp between the two
        A stopped leader naturally pulls the follower's gap down to the
        hard-stop threshold, so queues propagate back through a lane
        without any explicit "is the leader stopped" check.

        `leader.position - vehicle.position` (in metres) is centre-to-centre,
        not the real footprint clearance -- it ignores both vehicles' own
        length. FOLLOWING_HARD_STOP_GAP_M (5 m) is comfortably more than a
        car's length (4.5 m) but a bus (12 m) or truck (8 m) following
        anything, or anything following a bus/truck, reaches the "stop"
        trigger with footprints already overlapping (confirmed via soak
        trace: every queued-traffic footprint overlap involved a bus,
        truck, or the 6 m emergency type on at least one side). Subtracting
        each vehicle's own half-length converts this to the real
        bumper-to-bumper gap the threshold is meant to describe, so queueing
        behaviour for cars is unchanged and longer vehicles simply queue a
        little further back, matching COLLISION_GAP_M's own footprint-edge
        definition.
        """
        if leader is None:
            return 1.0

        lane = self.road_network.get_lane(vehicle.lane_id)
        if lane is None:
            return 1.0
        road = self.road_network.get_road(lane.road_id)
        if road is None:
            return 1.0
        road_length = self.road_network.get_road_length(road)
        if road_length <= 0:
            return 1.0

        leader_length, _ = self._vehicle_dimensions(leader)
        follower_length, _ = self._vehicle_dimensions(vehicle)
        center_gap_m = (leader.position - vehicle.position) * road_length
        gap_m = center_gap_m - (leader_length / 2.0) - (follower_length / 2.0)

        # Standstill gap behind a same-lane leader (QUEUE_STANDSTILL_GAP_M).
        # FOLLOWING_HARD_STOP_GAP_M still governs the footprint-gap rules
        # (_turn_clearance_factor), which measure something else.
        hard_stop_gap = (QUEUE_STANDSTILL_GAP_M
                         * self.weather.following_gap_factor)
        creeping = (self._yield_creeping(vehicle)
                    and abs(self._vehicle_speed_mps(leader)) < 2.0)
        if creeping:
            # Pulling aside for an emergency vehicle in a stopped queue: a car
            # cannot move sideways without rolling forwards, so it may close
            # up to YIELD_CREEP_MIN_GAP_M behind the stationary car ahead (its
            # speed is capped at YIELD_CREEP_SPEED_MPS by the yield factor).
            hard_stop_gap = min(hard_stop_gap, YIELD_CREEP_MIN_GAP_M)
        headway_s = FOLLOWING_TIME_HEADWAY_S * self.weather.following_gap_factor
        if creeping:
            headway_s = 0.0
        if gap_m <= hard_stop_gap:
            self._note_blocker(vehicle.id, leader.id, gap_m)
            return 0.0
        # Car-following (2026-11-16). The ramp this replaces scaled FREE speed
        # by the gap alone: at an 18 m gap a follower was held to half its
        # free speed whatever the leader was doing, so no vehicle could keep
        # up with the one in front, and behind a stopped one it crawled the
        # last metres (see SERVICE_BRAKE_DECEL_MPS2 for the measurements).
        # Now: the speed from which this vehicle can still come down to the
        # LEADER's speed, at a service rate, inside the gap it wants to keep
        # -- the standstill gap plus FOLLOWING_TIME_HEADWAY_S of its own
        # speed. Behind a stopped leader that is a service stop ending at the
        # same standstill gap as before. The leader's speed is credited only
        # in what the follower AIMS for: if the leader stops dead, the
        # physical room (gap minus standstill gap) decides the braking on the
        # next tick, and the command is still applied in full.
        #
        # The headway is taken on the SLOWER of the two speeds: behind a
        # stopped leader there is nothing to keep a time gap from, and a
        # headway on the follower's own speed there would bring the
        # exponential crawl straight back (speed proportional to the room
        # left, time constant = the headway).
        own_mps = abs(self._vehicle_speed_mps(vehicle))
        leader_mps = abs(self._vehicle_speed_mps(leader))
        factor = self._stop_room_factor(
            vehicle, gap_m - hard_stop_gap, target_mps=leader_mps,
            comfort_room_m=(gap_m - hard_stop_gap
                            - headway_s * min(own_mps, leader_mps)))
        if factor <= CLEARANCE_STOP_EPSILON:
            self._note_blocker(vehicle.id, leader.id, gap_m)
            return 0.0
        return factor

    # ------------------------------------------------------------------ #
    # INTERSECTION PROGRESSION / DEADLOCK ARBITRATION                    #
    # ------------------------------------------------------------------ #

    def _update_intersection_occupancy(self):
        """
        Recompute which vehicles are physically inside each intersection's
        junction box, from real world positions.

        Occupancy is derived from geometry every tick rather than tracked
        as a reservation that has to be explicitly released. A reservation
        can leak -- a vehicle recycled, despawned, or re-laned while
        holding one leaves the box permanently marked occupied, which is
        exactly the sort of silent, unrecoverable state this simulation
        already had too much of. Deriving it means the box is empty the
        moment nothing is standing in it, with no release step to miss.
        """
        occupants = {}
        for intersection in getattr(self.road_network, 'intersections', []):
            ipos = getattr(intersection, 'position', None)
            if not ipos:
                continue
            here = set()
            for v in self.vehicles:
                vpos = self._get_vehicle_world_pos(v)
                if not vpos:
                    continue
                if math.hypot(vpos[0] - ipos[0], vpos[1] - ipos[1]) <= INTERSECTION_ZONE_RADIUS_M:
                    here.add(v.id)
            if here:
                occupants[intersection.id] = here
        self._intersection_occupants = occupants

    def _vehicle_is_on_a_crossing(self, pos, tolerance_m=5.0):
        """True if world point `pos` is on/next to a pedestrian crossing."""
        for cw in self.road_network.crosswalk_geometry.values():
            a, b = cw.get('a'), cw.get('b')
            if not a or not b:
                continue
            if self._point_seg_dist(pos, a, b) <= tolerance_m:
                return True
        return False

    def _intersection_entry_factor(self, vehicle, dt):
        """
        Speed multiplier gating entry into an intersection's junction box:
        0.0 while another vehicle is still inside the box this vehicle is
        about to enter, 1.0 otherwise.

        This is the "do not block the box" rule. Two vehicles that both
        enter a junction on crossing paths meet in the middle at a
        sub-metre gap, and from there no speed factor can separate them --
        each is inside the other's hard-stop distance, and the only
        movement that would help (reversing) does not exist in this model.
        Holding the second vehicle outside for the fraction of a second the
        first needs to clear costs almost nothing in throughput and makes
        the interlock unreachable.

        Resolved GEOMETRICALLY -- from the vehicle's real position, heading
        and the junction's own position -- rather than from its lane's
        registered stop line. The stop-line version of this check missed
        every approach whose lane had no stop registered for the junction
        it was entering, which is how both remaining collisions happened:
        in each, a vehicle drove into a junction already occupied by a
        vehicle standing still in it, and was never gated at all.

        A vehicle already inside the box is never gated by it (it must be
        able to leave), and the hold expires via
        INTERSECTION_GATE_MAX_HOLD_S so a stuck occupant can never convert
        the gate into a permanent blockage of its own.
        """
        def release():
            # Only forget the accumulated hold once the vehicle is
            # genuinely MOVING again.
            #
            # Clearing it whenever the gate momentarily does not apply
            # makes INTERSECTION_GATE_MAX_HOLD_S unreachable: a stationary
            # vehicle drifts in and out of the gating band tick to tick, the
            # counter resets each time, and the backstop that guarantees the
            # gate always eventually releases never fires. Measured as a
            # vehicle held by the gate for 80+ s with every other factor at
            # 1.0 and no blocker recorded -- stopped for no reason anything
            # in the engine could name.
            if vehicle.speed > VEHICLE_STATIONARY_SPEED_EPS:
                self._gate_holds.pop(vehicle.id, None)

        pos, heading = self._resolve_vehicle_pose(vehicle)
        if pos is None:
            release()
            self._exit_block_holds.pop(vehicle.id, None)
            return 1.0

        cos_h, sin_h = math.cos(heading), math.sin(heading)
        # Approach band (2026-11-16): beyond the gate itself, a vehicle still
        # far enough out to make a service stop eases off for a junction that
        # it would be held at -- see _gate_approach_factor. Only for the
        # junction its own lane leads to; the gate proper stays geometric.
        approach_factor = 1.0
        own_mps = abs(self._vehicle_speed_mps(vehicle))
        approach_reach = 0.0
        ahead_id = None
        if True:
            ahead = self.road_network.get_upcoming_stop(vehicle.lane_id, vehicle.position)
            if ahead is not None:
                ahead_id = ahead[0]
                approach_reach = (own_mps * own_mps / (2.0 * SERVICE_BRAKE_DECEL_MPS2)
                                  + GATE_APPROACH_MARGIN_M)
        for intersection in getattr(self.road_network, 'intersections', []):
            ipos = getattr(intersection, 'position', None)
            if not ipos:
                continue
            dx, dz = ipos[0] - pos[0], ipos[1] - pos[1]
            dist = math.hypot(dx, dz)
            if dist > INTERSECTION_ENTRY_LOOKAHEAD_M:
                if (intersection.id == ahead_id
                        and dist <= INTERSECTION_ENTRY_LOOKAHEAD_M + approach_reach
                        and dx * cos_h + dz * sin_h > 0):
                    approach_factor = min(approach_factor, self._gate_approach_factor(
                        vehicle, intersection, dist, own_mps))
                continue
            if dist <= INTERSECTION_ZONE_RADIUS_M:
                continue  # already inside this box — must be free to leave
            # Only gate a junction this vehicle is actually driving INTO.
            if dx * cos_h + dz * sin_h <= 0:
                continue  # box is behind it; it is on its way out

            occupants = self._intersection_occupants.get(intersection.id) or set()
            others = self._gate_occupants(vehicle, intersection, occupants)

            # Exit-room rule: hold unless there is somewhere to BE on the
            # far side. Checked before the occupancy test and independently
            # of it, because it stays true after the occupancy backstop
            # releases -- see INTERSECTION_EXIT_CLEARANCE_M.
            blocked_exit = self._intersection_exit_blocked(vehicle, intersection)
            if (blocked_exit and EMERGENCY_EXIT_CORRIDOR_ONLY
                    and getattr(vehicle, 'type', None) == 'emergency'):
                blocked_exit = self._emergency_exit_corridor_blocker(
                    vehicle, intersection, blocked_exit)
            elif (blocked_exit and EMERGENCY_BLOCKER_BESIDE_EXIT_IGNORED
                    and getattr(self._vehicle_by_id.get(blocked_exit[0]), 'type', None)
                    == 'emergency'):
                # The stationary vehicle named is an emergency vehicle: keep
                # the hold only if it (or another stationary vehicle) is IN
                # this vehicle's exit corridor. See
                # EMERGENCY_BLOCKER_BESIDE_EXIT_IGNORED.
                ignored_before = self.emergency_exit_beside_ignored
                last_before = self.emergency_exit_beside_last
                blocked_exit = self._emergency_exit_corridor_blocker(
                    vehicle, intersection, blocked_exit)
                if self.emergency_exit_beside_ignored != ignored_before:
                    # Counted on its own, not as an emergency vehicle's
                    # beside-the-exit case.
                    self.emergency_exit_beside_ignored = ignored_before
                    self.emergency_exit_beside_last = last_before
                    self.exit_beside_emergency_ignored += 1
            if not others and not blocked_exit:
                continue

            # Never hold a vehicle where it is standing ON a pedestrian
            # crossing. The gate stops a vehicle wherever it happens to be,
            # and a vehicle parked across a crosswalk blocks the very
            # pedestrians the rest of this engine yields to -- measured as
            # a pedestrian frozen mid-crossing at 0.81 of the way over for
            # 11 s at 50 vehicles. Letting it roll clear of the crossing
            # first costs a fraction of a second and is what a driver told
            # to wait actually does.
            if self._vehicle_is_on_a_crossing(pos):
                continue

            held = self._gate_holds.get(vehicle.id, 0.0) + dt
            self._gate_holds[vehicle.id] = held
            if blocked_exit:
                # No backstop on this branch. A vehicle whose exit is
                # blocked by STATIONARY traffic gains nothing by entering
                # and, by entering, becomes the fourth arm of a wait-for
                # cycle. Waiting outside is ordinary congestion and clears
                # the moment the far side moves -- which is checked fresh
                # every tick, so this can only hold while it stays true.
                self._note_blocker(vehicle.id, blocked_exit[0], blocked_exit[1])
                previous = self._exit_block_holds.get(vehicle.id)
                elapsed = (previous[1] + dt
                           if previous and previous[0] == intersection.id
                           else dt)
                self._exit_block_holds[vehicle.id] = (
                    intersection.id, elapsed, blocked_exit[0])

                # EMERGENCY BACKSTOP on the one branch that has none.
                #
                # The no-backstop rule above is right for ordinary traffic:
                # entering a junction whose far side is occupied makes you
                # the next arm of a wait-for cycle. But it assumes the far
                # side will clear on its own, and against an emergency
                # vehicle that assumption fails in a specific, measured way.
                #
                # Traced on this map (seed 1234, 40 vehicles, ambulance at
                # t=15 s), at the moment of the stall:
                #   ambulance  lane_main_ns_1  world (197.5, 183.0)
                #              17.2 m south of intersection_main (200, 200)
                #              turning onto lane_main_ew_2
                #   blocker    vehicle_0016, lane_main_ew_1, (182.2, 202.5)
                #              stationary, 18.0 m from the centre
                # The blocker is in the ADJACENT OPPOSING lane beside the
                # ambulance's landing point -- this map's opposing lane
                # centrelines are 5.0 m apart, so a wide enough vehicle
                # there falls inside the 3.0 m landing clearance without
                # ever being in the ambulance's way. Each was recorded as
                # the other's blocker: a mutual hold neither could leave.
                # The ambulance stood 4.0 m from its own GREEN stop line,
                # with signal, following and pedestrian factors all 1.000,
                # for 47.8 s.
                #
                # The gate is deliberately excluded from deadlock
                # arbitration, so nothing else in the engine could break
                # this. Emergency vehicles therefore get the same
                # INTERSECTION_GATE_MAX_HOLD_S backstop the occupancy
                # branch already grants everyone.
                #
                # This is not a licence to drive into anything. Releasing
                # the gate only allows the vehicle to APPROACH: the
                # movement itself still has to pass _landing_is_clear,
                # _turn_arc_is_clear and the following/clearance factors in
                # _try_intersection_transition, every one of which is a
                # real footprint test. And the signal still applies -- an
                # emergency vehicle facing a red is held by
                # _signal_speed_factor and the stop-line guard regardless
                # of what this gate says.
                if (getattr(vehicle, 'type', None) == 'emergency'
                        and elapsed >= INTERSECTION_GATE_MAX_HOLD_S):
                    self.emergency_gate_releases += 1
                    return 1.0
                return 0.0
            self._exit_block_holds.pop(vehicle.id, None)
            if held >= INTERSECTION_GATE_MAX_HOLD_S:
                return 1.0  # backstop; geometric clearance still applies
            return 0.0

        release()
        self._exit_block_holds.pop(vehicle.id, None)
        return approach_factor

    def _gate_occupants(self, vehicle, intersection, occupants):
        """
        The vehicles in `intersection`'s box that hold `vehicle` at its entry
        gate: everyone in it but the vehicle itself -- and but the vehicle
        AHEAD OF IT FROM ITS OWN APPROACH while that one is moving on
        (2026-11-16).

        MEASURED before this exemption (tools/brake_profile.py `discharge`):
        six cars queued at a red line crossed it 1.4, 6.0, 12.0, 17.2, 21.8 and
        27.8 s after green -- one car every 5.3 s, about 680 vehicles an hour,
        where a real signalised lane discharges one every 2-2.5 s. The gate
        let one vehicle into the box at a time, so each car waited for the one
        ahead to drive the whole 20 m box before it could cross its own line.

        The gate exists for vehicles on CROSSING paths, which meet in the
        middle of the box where no speed factor can separate them. The
        vehicle that entered from this vehicle's own lane just ahead of it is
        not that: it came from where this one is, and it is the vehicle this
        one is already kept behind -- by _following_speed_factor while it
        drives straight on (it stays the same-lane leader through the
        junction), by _turn_clearance_factor while it turns. A turn this
        vehicle wants to make behind it is still refused until its own arc is
        clear of that vehicle (_turn_entry_yield_factor, _turn_arc_is_clear).
        So it is left out, on conditions that keep the rest of the rule:

          * it entered from this vehicle's lane, ahead of it (driving
            straight on that lane, or on a turn arc that began on it);
          * it is MOVING (GATE_PLATOON_MIN_SPEED_MPS). The moment it stops or
            crawls in the box it counts again, and this vehicle is held
            outside as before;
          * the exit-room rule is untouched: stationary traffic beyond the
            box still holds this vehicle at its line.
        """
        others = set(occupants) - {vehicle.id}
        if not others:
            return others
        # The lane this vehicle entered (or is entering) the junction from.
        # Once it has committed a turn its lane_id is already the outgoing
        # lane, and without this it lost the exemption on that tick: measured
        # in the `discharge` scene as a car stopped from 5.2 m/s in one tick,
        # 0.1 m into its arc, for the leader it had been following in.
        own_arc = vehicle.turn_arc
        if own_arc is None:
            origin = vehicle.lane_id
        elif own_arc.get('intersection_id') == intersection.id:
            origin = own_arc.get('from_lane')
        else:
            return others
        by_id = getattr(self, '_vehicle_by_id', None) or {}
        for oid in list(others):
            other = by_id.get(oid)
            if other is None:
                continue
            arc = other.turn_arc
            if arc is None:
                ahead = (other.lane_id == origin
                         and (own_arc is not None
                              or other.position > vehicle.position))
            else:
                # A turn through this junction that began on that lane, or a
                # U-turn off its end (the follower of a vehicle turning round
                # at a dead end was stopped from 4-5 m/s in one tick there).
                ahead = (arc.get('from_lane') == origin
                         and (arc.get('intersection_id') == intersection.id
                              or arc.get('turn') == 'UTURN'))
            if ahead and abs(self._vehicle_speed_mps(other)) >= GATE_PLATOON_MIN_SPEED_MPS:
                others.discard(oid)
        return others

    def _gate_approach_factor(self, vehicle, intersection, dist, own_mps):
        """
        Speed factor for a vehicle APPROACHING the entry gate of a junction
        that would hold it if it were there now. The gate itself
        (_intersection_entry_factor) is all-or-nothing and applies inside
        INTERSECTION_ENTRY_LOOKAHEAD_M: a vehicle arriving at speed while the
        box was occupied was stopped from that speed in one tick (the largest
        single cause of one-tick speed steps in the 2026-11-16 baseline). A
        driver sees the junction is not free from further back and eases off.

          * exit blocked by stationary traffic, or a stationary vehicle in the
            box: a service stop ending where the gate begins;
          * only MOVING vehicles in the box: hold the speed that arrives at
            the gate as the last of them leaves (each occupant's own heading
            and speed, with 10 % + 0.2 s of margin). Nothing if it would
            arrive later than that anyway.

        Read-only: no hold timer, blocker note or counter is touched here, so
        every backstop of the gate proper is exactly as it was. It can only
        slow a vehicle, and only while the gate condition is true.
        """
        room = dist - INTERSECTION_ENTRY_LOOKAHEAD_M
        ignored = self.emergency_exit_beside_ignored
        last = self.emergency_exit_beside_last
        blocked_exit = self._intersection_exit_blocked(vehicle, intersection)
        if blocked_exit:
            by_id = getattr(self, '_vehicle_by_id', None) or {}
            if (EMERGENCY_EXIT_CORRIDOR_ONLY
                    and getattr(vehicle, 'type', None) == 'emergency'):
                blocked_exit = self._emergency_exit_corridor_blocker(
                    vehicle, intersection, blocked_exit)
            elif (EMERGENCY_BLOCKER_BESIDE_EXIT_IGNORED
                    and getattr(by_id.get(blocked_exit[0]), 'type', None) == 'emergency'):
                blocked_exit = self._emergency_exit_corridor_blocker(
                    vehicle, intersection, blocked_exit)
            self.emergency_exit_beside_ignored = ignored
            self.emergency_exit_beside_last = last
        if blocked_exit:
            return self._stop_room_factor(vehicle, room)
        others = self._gate_occupants(
            vehicle, intersection,
            self._intersection_occupants.get(intersection.id) or set())
        if not others:
            return 1.0
        by_id = getattr(self, '_vehicle_by_id', None) or {}
        speeds = getattr(self, '_vehicle_speed_index', None) or {}
        ipos = intersection.position
        clear_s = 0.0
        for oid in others:
            other = by_id.get(oid)
            o_mps = abs(speeds.get(oid, 0.0))
            if other is None or o_mps < 1.0:
                return self._stop_room_factor(vehicle, room)
            opos, oheading = self._resolve_vehicle_pose(other)
            if opos is None:
                return self._stop_room_factor(vehicle, room)
            px, pz = opos[0] - ipos[0], opos[1] - ipos[1]
            along = px * math.cos(oheading) + pz * math.sin(oheading)
            disc = along * along - (px * px + pz * pz) + INTERSECTION_ZONE_RADIUS_M ** 2
            leave_m = max(0.0, -along + math.sqrt(max(0.0, disc)))
            clear_s = max(clear_s, leave_m / o_mps)
        clear_s = clear_s * 1.1 + 0.2
        free = self._free_speed_mps(vehicle)
        if free <= 1e-6:
            return 1.0
        # The steady speed that arrives exactly as the box clears. It is a
        # speed LIMIT, not a switch: below it the vehicle may speed up to it,
        # above it the vehicle sheds the excess at the constant rate that
        # gets it there on time (twice the excess over the time left), so
        # the command has no step at the boundary.
        cruise_mps = room / clear_s
        if own_mps <= cruise_mps:
            return min(1.0, cruise_mps / free)
        if cruise_mps < own_mps / 2.0:
            return self._stop_room_factor(vehicle, room)   # it must all but stop
        rate = 2.0 * (own_mps - cruise_mps) / clear_s
        if rate > FULL_BRAKE_DECEL_MPS2:
            return self._stop_room_factor(vehicle, room)
        return min(1.0, max(cruise_mps, own_mps - rate * self._tick_dt) / free)

    def _crossing_band_state(self, vehicle) -> Any:
        """
        Where this vehicle stands relative to the nearest pedestrian
        crossing on its OWN lane, in the lane's own direction-of-travel
        frame (RoadNetwork.lane_crosswalks -- the same precomputed lookup
        _pedestrian_speed_factor and the stop-line pull-back already use,
        so "which crossing is mine" can never diverge between them).

        Returns None when this lane has no crossing within reach, else:
            (crosswalk_id, cw_t, d_center_m, half_len_m, road_length_m)

        where d_center_m is the signed distance from the vehicle's CENTRE
        to the crossing's centreline, positive ahead. The vehicle's
        footprint overlaps the painted band exactly when
        abs(d_center_m) < CROSSING_BAND_HALF_DEPTH_M + half_len_m.
        """
        lane = self.road_network.get_lane(vehicle.lane_id)
        if lane is None:
            return None
        crossings = self.road_network.lane_crosswalks.get(vehicle.lane_id)
        if not crossings:
            return None
        road = self.road_network.get_road(lane.road_id)
        if road is None:
            return None
        road_length = self.road_network.get_road_length(road)
        if road_length <= 0:
            return None

        half_len = self._vehicle_dimensions(vehicle)[0] / 2.0
        band = CROSSING_BAND_HALF_DEPTH_M + half_len

        # Nearest crossing by absolute distance: the one the vehicle is
        # standing on if it is standing on any, otherwise the next one up
        # the road. Both callers want exactly that one.
        best = None
        for cw_id, cw_t in crossings:
            d_center = (cw_t - vehicle.position) * road_length
            # Behind and fully cleared -- irrelevant to both rules.
            if d_center < -band:
                continue
            if best is None or abs(d_center) < abs(best[2]):
                best = (cw_id, cw_t, d_center, half_len, road_length)
        return best

    def _crossing_entry_factor(self, vehicle, dt):
        """
        Speed multiplier gating ENTRY onto a pedestrian crossing: 0.0 while
        the road beyond the crossing has no room for this vehicle's whole
        body, 1.0 otherwise. See the CROSSING CLEARANCE constants block for
        the failure this prevents.

        This is the pedestrian-crossing analogue of _intersection_entry_
        factor's "do not block the box" rule, and follows it exactly:

        * A vehicle whose footprint is ALREADY on the band is never gated --
          it must be free to leave (that case belongs to
          _crossing_escape_factor).
        * The blocker must be genuinely stationary. A vehicle rolling
          through the space beyond the crossing will vacate it on its own;
          holding traffic back for it would just meter the road for no
          safety gain.
        * The hold expires after CROSSING_GATE_MAX_HOLD_S so this gate can
          never become a permanent blockage of its own -- the same backstop
          discipline, and for the same reason, as the intersection gate.
        """
        def release():
            if vehicle.speed > VEHICLE_STATIONARY_SPEED_EPS:
                self._crossing_gate_holds.pop(vehicle.id, None)

        state = self._crossing_band_state(vehicle)
        if state is None:
            release()
            return 1.0
        _cw_id, cw_t, d_center, half_len, road_length = state
        band = CROSSING_BAND_HALF_DEPTH_M + half_len

        if d_center <= band:
            # Already on the band (or past its near edge) -- never gated.
            release()
            return 1.0

        front_gap = d_center - band
        if front_gap > CROSSING_ENTRY_LOOKAHEAD_M:
            release()
            return 1.0

        # The lane position at which this vehicle's REAR bumper would be
        # clear of the band, plus a car length of slack.
        exit_t = cw_t + (band + CROSSING_EXIT_CLEARANCE_M) / road_length
        if exit_t >= 1.0:
            # The crossing sits at the very end of this lane; the space
            # beyond belongs to the next lane and is gated by the
            # intersection rules instead.
            release()
            return 1.0

        blocker = self._landing_blocker(vehicle, vehicle.lane_id, exit_t,
                                        clearance_m=CROSSING_EXIT_CLEARANCE_M)
        if blocker is not None and getattr(vehicle, 'type', None) == 'emergency':
            blocker = self._emergency_crossing_blocker(vehicle, exit_t, blocker)
        if blocker is None:
            release()
            return 1.0

        blocker_id, gap_m = blocker
        other = next((v for v in self.vehicles if v.id == blocker_id), None)
        if other is None or other.speed > VEHICLE_STATIONARY_SPEED_EPS:
            release()
            return 1.0   # it is moving out of the way by itself
        if self._crossing_gate_holds.get(vehicle.id, 0.0) >= CROSSING_GATE_MAX_HOLD_S:
            return 1.0   # backstop; every geometric clearance check still applies
        # Hold short of the band, where a vehicle yielding to a pedestrian on
        # this crossing also stops -- reached with a service stop
        # (2026-11-16). The gate used to return 0.0 wherever the vehicle was
        # when it first applied, up to CROSSING_ENTRY_LOOKAHEAD_M back: a
        # vehicle at speed stopped in one tick, 20 m short of the zebra.
        factor = self._stop_room_factor(vehicle, front_gap - CROSSING_GATE_STOP_GAP_M)
        if factor > 0.0:
            return factor   # still rolling up: the hold clock runs at rest
        self._crossing_gate_holds[vehicle.id] = (
            self._crossing_gate_holds.get(vehicle.id, 0.0) + dt)
        self._note_blocker(vehicle.id, blocker_id, gap_m)
        return 0.0

    def _emergency_crossing_blocker(self, ev, exit_t, blocker):
        """
        The crossing gate's landing blocker for an emergency vehicle, with
        every stationary lane-mate it can ALREADY pass through its corridor
        left out (seed 2024: the car that pulled over for the ambulance just
        beyond a zebra held the ambulance before it -- open item 1 of
        docs/PASS_2026_10_16.md).

        Left out only when the lane-mate is beside the landing in the same
        lane, off any turn arc, and _passable_by_emergency holds for it with
        the space both bodies occupy NOW and are moving into: the ambulance
        will drive past it, not stop behind it on the zebra. Anything else
        found at the landing -- an unpassable car, a car on another lane --
        still holds the gate. Pedestrian rules are not involved here: they
        apply on their own, unchanged.
        """
        ignore = set()
        while blocker is not None:
            other = self._vehicle_by_id.get(blocker[0])
            if (other is not None and other.lane_id != ev.lane_id
                    and other.turn_arc is None
                    and self._beside_emergency_path(ev, other)):
                # 2026-11-10: a stationary vehicle on ANOTHER lane, parallel
                # and laterally clear of the ambulance's own band by
                # PASS_LATERAL_CLEARANCE_M, is beside its path beyond the
                # zebra, not in it (measured, `mixed_queues`: an ambulance
                # straddling the centre line was held inside the junction box
                # for 10 s by the opposing queue head standing at its own
                # line 1.15 m away).
                ignore.add(other.id)
                self.emergency_crossing_beside_releases += 1
                blocker = self._landing_blocker(ev, ev.lane_id, exit_t,
                                                clearance_m=CROSSING_EXIT_CLEARANCE_M,
                                                ignore_ids=ignore)
                continue
            if (other is None or other.lane_id != ev.lane_id
                    or other.turn_arc is not None
                    or other.position <= ev.position
                    or not self._passable_by_emergency(ev, other)):
                return blocker
            ignore.add(other.id)
            blocker = self._landing_blocker(ev, ev.lane_id, exit_t,
                                            clearance_m=CROSSING_EXIT_CLEARANCE_M,
                                            ignore_ids=ignore)
        self.emergency_crossing_passable_releases += 1
        return None

    def _beside_emergency_path(self, ev, other):
        """True if `other` is parallel to `ev`'s lane (same or opposite way,
        within ~11 degrees) and its body stays PASS_LATERAL_CLEARANCE_M clear,
        sideways, of the band `ev` occupies now and is moving into -- the
        same parallel test _cross_traffic_clearance_factor applies to an
        emergency vehicle."""
        frame = self._lane_frame(ev)
        opos, oh = self._resolve_vehicle_pose(other)
        if frame is None or opos is None:
            return False
        if abs(math.sin(oh - frame[1])) >= 0.2:
            return False
        ol, ow = self._vehicle_dimensions(other)
        _a0, _a1, l0, l1 = self._footprint_in_frame(frame, opos, oh, ol, ow)
        e_lo, e_hi = self._lateral_band(ev)
        return l1 <= e_lo - PASS_LATERAL_CLEARANCE_M or l0 >= e_hi + PASS_LATERAL_CLEARANCE_M

    def _crossing_escape_factor(self, vehicle, vehicle_pos, vehicle_heading,
                                base_factor, signal_factor, dt):
        """
        Let a vehicle whose footprint has come to rest ON a pedestrian
        crossing roll off it, at CROSSING_ESCAPE_CREEP_FACTOR, once its own
        swept path is verified clear of every pedestrian.

        Returns the (possibly raised) pedestrian-group factor.

        Standing on a crossing is never a correct resting state: it is what
        makes the crossing impassable, and the pedestrian it blocks is
        exactly the pedestrian holding this vehicle at 0.0 -- a closed loop
        neither side can open (see the CROSSING CLEARANCE constants block
        for the measured 254 s / 296 s instance of it). Clearing the band is
        what a real driver caught out by a light change does, so this is
        not an override of yielding; it is the completion of it.

        Deliberately narrow:

        * Only when the vehicle is genuinely held (base_factor 0.0) and only
          after CROSSING_ESCAPE_DWELL_S, so an ordinary vehicle braking
          across the band on its way to a stop line is untouched.
        * Never against a red/committed-yellow signal (signal_factor 0.0):
          there the correct move is to stay put, and rolling forward would
          put the vehicle into a junction with cross traffic running.
        * Only when EVERY pedestrian is CROSSING_ESCAPE_SWEPT_GAP_M clear of
          the rectangle this vehicle would sweep on its way off the band --
          re-measured from live positions every tick against real footprint
          geometry, so a pedestrian stepping into that path stops it at once.
        """
        if base_factor > 0.0:
            vehicle.crossing_dwell_time = 0.0
            return base_factor
        if signal_factor <= 0.0:
            vehicle.crossing_dwell_time = 0.0
            return base_factor

        state = self._crossing_band_state(vehicle)
        if state is None:
            vehicle.crossing_dwell_time = 0.0
            return base_factor
        _cw_id, _cw_t, d_center, half_len, _road_length = state
        band = CROSSING_BAND_HALF_DEPTH_M + half_len
        if abs(d_center) >= band:
            vehicle.crossing_dwell_time = 0.0
            return base_factor   # not standing on the band

        vehicle.crossing_dwell_time += dt
        if vehicle.crossing_dwell_time < CROSSING_ESCAPE_DWELL_S:
            return base_factor

        # Distance still to travel before the REAR bumper is off the band.
        escape_m = d_center + band
        if escape_m <= 0:
            return base_factor

        # The footprint swept between here and there: this vehicle's own
        # rectangle lengthened by escape_m and re-centred half of that
        # ahead. Anything inside it is in the way; anything outside it
        # cannot be touched by this manoeuvre.
        length, width = self._vehicle_dimensions(vehicle)
        swept_len = length + escape_m
        swept_center = (
            vehicle_pos[0] + math.cos(vehicle_heading) * (escape_m / 2.0),
            vehicle_pos[1] + math.sin(vehicle_heading) * (escape_m / 2.0),
        )
        for ped in self.pedestrians:
            ped_pos, _heading = self._pedestrian_world_pos(ped)
            gap = self._point_rect_gap(ped_pos, swept_center, vehicle_heading,
                                       swept_len, width)
            if gap - PEDESTRIAN_RADIUS_M <= CROSSING_ESCAPE_SWEPT_GAP_M:
                return base_factor

        return max(base_factor, CROSSING_ESCAPE_CREEP_FACTOR)

    def _intersection_exit_blocked(self, vehicle, intersection):
        """
        (blocker_id, gap_m) if the road beyond `intersection` has no room
        for this vehicle to come to rest clear of the box, else None.

        Asks _select_outgoing_lane -- the same pure function
        _try_intersection_transition calls when the vehicle really arrives
        -- where this vehicle is actually going, and checks for room on
        THAT lane. There is no second routing system: straight-through
        returns the incoming lane itself and is handled by the same code.

        The earlier version of this check looked only at the vehicle's own
        lane continued past the junction. That silently did nothing at
        exactly the junctions that need it most: intersection_mid_n at
        (330, 480) is where road_puistokatu and road_satamakatu BEGIN, so a
        vehicle arriving on lane_satama_2 or lane_puisto_2 is at lane
        t ~= 0.99 with no own-lane road left past the box, the check
        returned None, and all four arms filed into the box unchecked.

        Only STATIONARY traffic counts. A queue that is still rolling will
        vacate the far side by itself, and holding for it would meter the
        junction for no safety gain -- the same rule
        _crossing_entry_factor applies.
        """
        outgoing_lane_id = self._select_outgoing_lane(
            intersection, vehicle.lane_id, vehicle.id)
        if outgoing_lane_id is None:
            # No valid movement at all: the vehicle will fall through to
            # _recycle_vehicle's U-turn, which runs its own landing check.
            return None
        lane = self.road_network.get_lane(outgoing_lane_id)
        if lane is None:
            return None
        road = self.road_network.get_road(lane.road_id)
        if road is None:
            return None
        road_length = self.road_network.get_road_length(road)
        if road_length <= 0:
            return None

        half_length = self._vehicle_dimensions(vehicle)[0] / 2.0
        base_t = self.road_network.lane_frame_t(lane, road, intersection.position)
        exit_t = base_t + (INTERSECTION_ZONE_RADIUS_M + half_length
                           + INTERSECTION_EXIT_CLEARANCE_M) / road_length
        if exit_t >= 1.0:
            # Not enough road past the junction to come to rest fully clear
            # of it. _select_outgoing_lane already refuses targets with
            # less than TURN_ARC_DISTANCE_M of room, so this is the
            # residual case of a short spur; test the furthest point that
            # actually exists on it.
            exit_t = 0.999
        if outgoing_lane_id == vehicle.lane_id and exit_t <= vehicle.position:
            return None  # straight-through, already past the point tested

        # A turn lands centred on the outgoing lane; straight on, the vehicle
        # keeps whatever offset it has (see _landing_pose).
        blocker = self._landing_blocker(vehicle, outgoing_lane_id, exit_t,
                                        clearance_m=INTERSECTION_EXIT_CLEARANCE_M,
                                        centred=outgoing_lane_id != vehicle.lane_id)
        if blocker is None:
            return None
        other = next((v for v in self.vehicles if v.id == blocker[0]), None)
        if other is None or other.speed > VEHICLE_STATIONARY_SPEED_EPS:
            return None
        return blocker

    def _emergency_exit_corridor_blocker(self, vehicle, intersection, blocker):
        """
        Emergency vehicles only. Given the (blocker_id, gap) that
        _intersection_exit_blocked reported, return it if that vehicle
        really stands IN the exit corridor, otherwise the closest
        stationary vehicle that does (within INTERSECTION_EXIT_CLEARANCE_M
        of the same landing pose), otherwise None.

        Never stricter than the rule it filters: it is only called when
        that rule has already found a blocker, and it can only keep it,
        swap it for another stationary in-corridor vehicle, or drop it.
        See EMERGENCY_EXIT_CORRIDOR_ONLY for the measured case.
        """
        outgoing_lane_id = self._select_outgoing_lane(
            intersection, vehicle.lane_id, vehicle.id)
        lane = self.road_network.get_lane(outgoing_lane_id) if outgoing_lane_id else None
        road = self.road_network.get_road(lane.road_id) if lane else None
        road_length = self.road_network.get_road_length(road) if road else 0.0
        if lane is None or road is None or road_length <= 0:
            return blocker
        length, width = self._vehicle_dimensions(vehicle)
        # Same landing point _intersection_exit_blocked tests.
        base_t = self.road_network.lane_frame_t(lane, road, intersection.position)
        exit_t = min(0.999, base_t + (INTERSECTION_ZONE_RADIUS_M + length / 2.0
                                      + INTERSECTION_EXIT_CLEARANCE_M) / road_length)
        landing_pos, landing_heading = self._landing_pose(
            vehicle, outgoing_lane_id, exit_t,
            centred=outgoing_lane_id != vehicle.lane_id)
        if landing_pos is None:
            return blocker
        cos_h, sin_h = math.cos(landing_heading), math.sin(landing_heading)
        strip = width / 2.0 + TURN_ARC_SWEEP_CLEARANCE_M

        def lateral_clearance(other, opos, oheading):
            # Smallest distance, across the landing heading, from the exit
            # lane's centreline to any part of `other`'s footprint (0 if
            # the footprint straddles the centreline).
            olen, owid = self._vehicle_dimensions(other)
            corners = self._rect_corners(opos, oheading, olen, owid)
            lats = [-(x - landing_pos[0]) * sin_h + (z - landing_pos[1]) * cos_h
                    for x, z in corners]
            if min(lats) <= 0.0 <= max(lats):
                return 0.0
            return min(abs(v) for v in lats)

        named = next((v for v in self.vehicles if v.id == blocker[0]), None)
        if named is not None:
            npos, nheading = self._resolve_vehicle_pose(named)
            if npos is None or lateral_clearance(named, npos, nheading) <= strip:
                return blocker

        reach = math.hypot(length / 2.0, width / 2.0)
        best = None
        for other in self.vehicles:
            if other is vehicle or other.speed > VEHICLE_STATIONARY_SPEED_EPS:
                continue
            opos, oheading = self._resolve_vehicle_pose(other)
            if opos is None:
                continue
            olen, owid = self._vehicle_dimensions(other)
            if (math.hypot(opos[0] - landing_pos[0], opos[1] - landing_pos[1])
                    - reach - math.hypot(olen / 2.0, owid / 2.0)
                    >= INTERSECTION_EXIT_CLEARANCE_M):
                continue
            gap = self._rect_rect_gap(landing_pos, landing_heading, length, width,
                                      opos, oheading, olen, owid)
            if gap >= INTERSECTION_EXIT_CLEARANCE_M:
                continue
            if lateral_clearance(other, opos, oheading) > strip:
                continue
            if best is None or gap < best[1]:
                best = (other.id, gap)
        if best is None:
            self.emergency_exit_beside_ignored += 1
            self.emergency_exit_beside_last = {
                "tick": self.tick, "time": round(self.time, 3),
                "vehicle_id": vehicle.id, "intersection_id": intersection.id,
                "ignored_blocker_id": blocker[0],
                "ignored_blocker_lane": named.lane_id if named else None,
                "exit_lane": outgoing_lane_id,
                "reason": "stationary vehicle beside, not in, the exit corridor"}
        return best

    def _note_blocker(self, vehicle_id, blocker_id, gap_m):
        """
        Record that `blocker_id` is holding `vehicle_id` at a HARD stop
        this tick, with the real footprint gap between them.

        Called only from the four vehicle-clearance checks, and only on
        the 0.0 branch. This is what turns four independent, anonymous
        "someone is too close" tests into an attributable wait-for graph --
        without it there is no way to ask the one question that separates
        a traffic jam from a deadlock: *who* is this vehicle waiting for,
        and can that vehicle itself still move?
        """
        sources = self._blocking_sources.setdefault(vehicle_id, {})
        prev = sources.get(blocker_id)
        if prev is None or gap_m < prev:
            sources[blocker_id] = gap_m

    def _resolve_deadlocks(self, dt, clearance_factors, other_factors):
        """
        Break mutual holds between vehicles that are each blocking the
        other, by granting exactly ONE vehicle per deadlock group a
        bounded creep.

        Args:
            clearance_factors: vehicle_id -> combined vehicle-clearance
                factor (following / turn / turn-self / cross traffic).
            other_factors: vehicle_id -> min of every NON-vehicle factor
                (signal, pedestrian, ICA, EVA). A vehicle held by one of
                those is waiting on something that clears on its own
                (a phase change, a pedestrian finishing a crossing), so it
                is never a deadlock member and is never arbitrated.

        Returns:
            dict: vehicle_id -> creep factor, for the arbitration winners.

        Why this is safe. The winner is granted DEADLOCK_CREEP_FACTOR, not
        a release: every other member of its group keeps holding at 0.0,
        so the pair separates instead of converging. The grant is also
        withheld whenever creeping would actually close an already-tight
        gap (see _creep_is_safe) -- arbitration breaks ties in right of
        way, it never overrides contact avoidance. And membership requires the vehicle's blockers to be
        stalled too: a vehicle queued behind moving traffic is ordinary
        congestion and is left alone to wait.
        """
        stalled = set()
        for v in self.vehicles:
            combined = min(clearance_factors.get(v.id, 1.0),
                           other_factors.get(v.id, 1.0))
            if v.base_speed * combined <= VEHICLE_STATIONARY_SPEED_EPS:
                v.stall_time += dt
            else:
                v.stall_time = 0.0
            if v.stall_time >= DEADLOCK_STALL_TRIGGER_S:
                stalled.add(v.id)

        self._deadlock_groups = []
        by_id = {v.id: v for v in self.vehicles}
        grants = {}

        # ── Hold / release existing claims ───────────────────────────────
        # A grant must persist until the conflict it was issued for
        # actually releases. Deciding it afresh each tick cannot work: the
        # instant the winner creeps it is no longer stalled, so it leaves
        # the deadlock group, so the grant is withdrawn, so it stops --
        # and the pair re-deadlocks. Measured as a ~1-tick-per-4-seconds
        # duty cycle that left a wedged pair at 126 s and still stuck.
        # Holding the claim until release is what converts arbitration
        # into actual progress through the junction.
        for v in self.vehicles:
            claim = v.creep_claim
            if not claim:
                continue
            claim['age'] += dt
            still_blocked = set(self._blocking_sources.get(v.id) or {}) & claim['blockers']
            if not still_blocked:
                v.creep_claim = None          # conflict released — done
                v.stall_time = 0.0
                continue
            if claim['age'] >= DEADLOCK_CLAIM_MAX_S:
                v.creep_claim = None          # backstop; re-arbitrate fresh
                continue
            granted = self._safe_creep_factor(v, still_blocked, dt)
            if granted is not None:
                grants[v.id] = granted

        if not stalled:
            return grants

        # Deadlock membership: stalled, held by a VEHICLE (not a signal or
        # a pedestrian), and every one of its blockers is itself stalled.
        # If even one blocker is still moving, this vehicle's own blocker
        # will clear on its own and there is nothing to arbitrate.
        # A QUEUE is not a deadlock (2026-11-16). A vehicle whose only
        # blockers are the vehicles ahead of it on its own lane is following
        # them, and creeping up to the bumper in front resolves nothing: the
        # wedge, if there is one, is at the head of the queue. Such a vehicle
        # used to qualify (its blocker is stalled too), was granted a creep,
        # and closed to 0.5 m on the vehicle ahead -- every red-light queue
        # did; see QUEUE_STANDSTILL_GAP_M. A first version of this exclusion
        # covered only queues whose head was held by a signal, pedestrian or
        # gate; the others still packed to 0.4 m and then could not move
        # until the vehicle ahead had opened the full standstill gap
        # (measured, stress run 70/40 seed 1234: five cars on lane_satama_2
        # stalled 54-78 s). Anything held across a junction, or on or by a
        # turn arc, is arbitrated exactly as before.
        #
        # One exception: an EMERGENCY vehicle behind a vehicle that has
        # pulled over FOR IT. That vehicle is waiting for the emergency
        # vehicle to pass, so the two do hold each other, and the emergency
        # vehicle's way out is sideways, past it (measured while writing
        # this: an ambulance stood beside a car that had got only 0.38 m
        # aside, each waiting for the other, for the rest of the run).
        def queued(vid):
            v = by_id.get(vid)
            sources = self._blocking_sources.get(vid) or {}
            if not sources or v is None or v.turn_arc is not None:
                return False
            emergency = getattr(v, 'type', None) == 'emergency'
            for b in sources:
                o = by_id.get(b)
                if o is None:
                    return False
                # The vehicle ahead that has started its turn OUT OF THIS
                # LANE is still the vehicle ahead (2026-11-25). It used to
                # count as "held by a turn arc", so its follower was
                # arbitrated and crept up to it: measured, seed 42 70/40,
                # vehicle_0041 committed its turn at intersection_mid_n, was
                # stopped on the arc by a pedestrian and rolled back, and
                # meanwhile vehicle_0005 behind it closed from 5.0 m to
                # 0.45 m -- then stood there 60 s while 0041's turn was
                # refused. Creeping resolves nothing and crowds the very
                # space the stalled turner's rollback and reverse need.
                arc = o.turn_arc
                if arc is not None:
                    if arc.get('from_lane') != v.lane_id:
                        return False
                elif o.lane_id != v.lane_id or o.position <= v.position:
                    return False
                # ... pulled over for it, that is -- it has actually moved
                # aside. A vehicle that could not (a bus filling the lane) is
                # simply in front, and the emergency vehicle waits behind it
                # like anyone else. Before this pass it did not: once its
                # asymptotic approach finally counted as a stall (about 18 s
                # in), the creep grant took it past the bus with 0.2 m to
                # spare, under PASS_LATERAL_CLEARANCE_M.
                yielding = getattr(o, 'emergency_yield', None) or {}
                if (emergency and yielding.get('ev_id') == vid
                        and getattr(o, 'lateral_offset', 0.0) >= 0.15):
                    return False
            return True

        members = {}
        for vid in stalled:
            if by_id.get(vid) is not None and by_id[vid].creep_claim:
                continue  # already creeping out under an active claim
            if other_factors.get(vid, 1.0) <= 0.0:
                continue  # waiting on a signal/pedestrian/ICA - not a deadlock
            sources = self._blocking_sources.get(vid) or {}
            if not sources:
                continue
            if any(b not in stalled for b in sources):
                continue
            if queued(vid):
                continue
            members[vid] = sources

        if not members:
            return grants

        # Group by connected component over the (symmetric) blocking
        # relation, so a mutual pair and anything transitively wedged
        # behind it are arbitrated as one unit rather than independently.
        adjacency = {vid: set() for vid in members}
        for vid, sources in members.items():
            for b in sources:
                if b in adjacency:
                    adjacency[vid].add(b)
                    adjacency[b].add(vid)

        seen = set()
        for vid in sorted(adjacency):
            if vid in seen:
                continue
            stack, component = [vid], []
            seen.add(vid)
            while stack:
                cur = stack.pop()
                component.append(cur)
                for nxt in adjacency[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)

            # Deterministic priority: an emergency vehicle on a mission
            # always wins, then whoever has been stuck longest, then the
            # lowest id purely as a stable tie-break. Determinism matters --
            # two vehicles must never both believe they won.
            def priority(v_id):
                v = by_id.get(v_id)
                is_emergency = 1 if (v is not None and getattr(v, 'type', None) == 'emergency') else 0
                stall = v.stall_time if v is not None else 0.0
                return (is_emergency, stall, tuple(-ord(c) for c in v_id))

            # Try candidates in priority order rather than only the single
            # highest. In a tight wedge the top-priority vehicle is often
            # the one with no safe way out (it is the one boxed in), while
            # another member of the same group can simply drive clear. One
            # candidate per group meant those groups never resolved at all.
            ordered = sorted(component, key=priority, reverse=True)
            winner_id, winner_factor = None, None
            for candidate_id in ordered:
                candidate = by_id.get(candidate_id)
                if candidate is None:
                    continue
                gaps = members.get(candidate_id) or {}
                granted = self._safe_creep_factor(candidate, gaps.keys(), dt)
                if granted is not None:
                    winner_id, winner_factor = candidate_id, granted
                    break

            top_id = ordered[0] if ordered else None
            top_gaps = members.get(top_id) or {}
            self._deadlock_groups.append({
                "members": sorted(component),
                "winner": winner_id,
                "winner_creep_factor": winner_factor,
                "closest_gap_m": round(min(top_gaps.values()), 3) if top_gaps else 0.0,
                "stall_s": round(by_id[top_id].stall_time, 2) if top_id in by_id else 0.0,
            })

            if winner_id is not None:
                winner = by_id[winner_id]
                grants[winner_id] = winner_factor
                winner.creep_claim = {
                    'blockers': set((members.get(winner_id) or {}).keys()),
                    'age': 0.0,
                }
                winner.deadlock_grants += 1
                self._deadlocks_resolved += 1

        return grants

    def _safe_creep_factor(self, vehicle, blockers, dt):
        """
        The largest creep speed from DEADLOCK_CREEP_LADDER that
        _creep_is_safe accepts for this vehicle right now, or None if even
        the smallest rung would close a gap that is already tight.

        See DEADLOCK_CREEP_LADDER for the four-vehicle cycle this exists to
        break. Every rung goes through the identical safety check, so this
        widens the set of resolvable wedges without widening what counts as
        safe.
        """
        for factor in DEADLOCK_CREEP_LADDER:
            if self._creep_is_safe(vehicle, blockers, dt, factor):
                return factor
        return None

    def _creep_is_safe(self, vehicle, blockers, dt, creep_factor):
        """
        True if letting `vehicle` creep one tick would not drive it into
        any of `blockers`.

        Predicts the vehicle's actual pose after one tick at the creep
        speed (using the same _resolve_vehicle_pose path the renderer and
        every clearance check use, so the prediction is in the same frame
        as the measurement) and compares the real footprint gap before and
        after. The creep is allowed when it either keeps a real contact
        margin or actively increases separation -- which is the normal
        case, because a deadlocked vehicle creeping FORWARD along its own
        lane or turn arc is moving out of the conflict, not into it.

        This is what makes arbitration safe on vehicles that are already
        inside each other's hard-stop gap: it asks the physical question
        ("does this movement reduce clearance below contact?") instead of
        a positional one ("are they far enough apart to be allowed to
        move?"), which is unanswerable for a wedged pair.
        """
        pos_before, heading_before = self._resolve_vehicle_pose(vehicle)
        if pos_before is None:
            return False
        length, width = self._vehicle_dimensions(vehicle)

        # Poses sampled along the whole creep manoeuvre, not just one tick
        # ahead (see DEADLOCK_CREEP_HORIZON_S). Every blocker is stationary
        # for the duration by construction — the losers of the arbitration
        # keep holding at 0.0 — so projecting this vehicle alone against
        # their current poses is a sound prediction, not an optimistic one.
        original_position = vehicle.position
        original_arc = vehicle.turn_arc
        step_dt = DEADLOCK_CREEP_HORIZON_S / DEADLOCK_CREEP_HORIZON_STEPS
        _l, _r, lane_len = self._lane_and_length(vehicle)
        poses = []
        try:
            for i in range(1, DEADLOCK_CREEP_HORIZON_STEPS + 1):
                # Along the arc at its true rate (vk.fraction_after_travel):
                # the plain lane step ran ahead of the drawn pose on an arc.
                travel_m = vehicle.base_speed * creep_factor * step_dt * i * lane_len
                vehicle.position = (vk.fraction_after_travel(
                    original_position, original_arc, lane_len, travel_m)
                    if lane_len > 0 else original_position)
                poses.append(self._resolve_vehicle_pose(vehicle))
        finally:
            vehicle.position = original_position
            # Restore the ARC too. A probe position at or past end_t makes
            # _resolve_vehicle_pose clear the arc, and only the position was
            # restored -- so testing whether a stalled vehicle could creep
            # silently deleted its turn arc and jumped its drawn body 2-16 m
            # onto the lane (found 2026-10-16: 4 of 6 "teleports" on seed 7,
            # none of them counted as stall releases). The same defect was
            # fixed in _turn_arc_is_clear long ago.
            vehicle.turn_arc = original_arc
        if not poses or any(pp is None for pp, _ in poses):
            return False

        # Checked against EVERY nearby vehicle, not only the blockers that
        # caused the deadlock. A creep grant relaxes the vehicle-clearance
        # hold, so if it were validated only against its own deadlock
        # group it would happily drive the winner into a bystander that
        # was never part of the deadlock -- measured directly: both
        # remaining collisions in a run had creep=True on the moving
        # vehicle and a stationary victim that was not in its claim.
        # `blockers` is still what decides when the CLAIM releases; safety
        # is a question about everything physically present.
        by_id = {v.id: v for v in self.vehicles}
        for other in self.vehicles:
            if other.id == vehicle.id:
                continue
            other_pos, other_heading = self._resolve_vehicle_pose(other)
            if other_pos is None:
                continue
            if math.hypot(other_pos[0] - pos_before[0],
                          other_pos[1] - pos_before[1]) > PREDICTIVE_RANGE_M:
                continue
            other_length, other_width = self._vehicle_dimensions(other)
            gap_now = self._rect_rect_gap(
                pos_before, heading_before, length, width,
                other_pos, other_heading, other_length, other_width)
            worst = min(
                self._rect_rect_gap(pp, ph, length, width,
                                    other_pos, other_heading,
                                    other_length, other_width)
                for pp, ph in poses
            )
            # Safe if the manoeuvre never brings the footprints closer than
            # the contact margin, or never makes an already-tighter-than-
            # margin gap any worse than it already is. The second clause is
            # what lets an ALREADY wedged pair separate at all: refusing
            # every motion below the margin is what left a 0.348 m wedge
            # deadlocked for an entire run.
            if worst < DEADLOCK_CONTACT_MARGIN_M and worst < gap_now:
                return False
        return True

    def _record_progress_diagnostics(self, clearance_factors, other_factors):
        """
        Progress invariant: a vehicle that is not blocked by a red signal,
        a vehicle ahead, a pedestrian, an ICA conflict, cross traffic or an
        emergency yield must not sit at zero speed indefinitely.

        A violation here is a simulation defect rather than a traffic
        condition, so it is collected and reported in get_metrics() instead
        of being silently absorbed. This is the instrumentation that made
        the multiplicative-underflow freeze visible: those vehicles had no
        blocker of any kind and every individual factor above zero, yet
        were travelling at 5e-08 m/s.
        """
        self._progress_violations = []
        for v in self.vehicles:
            if v.stall_time < PROGRESS_INVARIANT_MAX_STALL_S:
                continue
            has_vehicle_blocker = bool(self._blocking_sources.get(v.id))
            has_other_blocker = other_factors.get(v.id, 1.0) <= 0.0
            if has_vehicle_blocker or has_other_blocker:
                continue  # legitimately held - congestion, not a defect
            self._progress_violations.append({
                "vehicle_id": v.id,
                "lane_id": v.lane_id,
                "position": round(v.position, 4),
                "stall_s": round(v.stall_time, 2),
                "clearance_factor": round(clearance_factors.get(v.id, 1.0), 6),
                "other_factor": round(other_factors.get(v.id, 1.0), 6),
            })
        self._progress_violations_total += len(self._progress_violations)

    def _turn_clearance_factor(self, vehicle, vehicle_pos, vehicle_heading, turning_vehicles):
        """
        Speed multiplier (0.0-1.0) reflecting real-world clearance to any
        OTHER vehicle currently mid-turn-arc and roughly ahead of
        `vehicle`, independent of lane_id.

        Same ramp shape as _following_speed_factor (this IS a following
        relationship, just one lane_id-based leader lookup can't see — see
        the turning_vehicles_snapshot note in update()). "Roughly ahead"
        is a forward-facing half-plane test on `vehicle`'s own heading, so
        this only ever brakes for a turn happening in front of a vehicle,
        never beside or behind it in an unrelated lane.

        DEADLOCK NOTE. This check forms a mutual hold with
        _turning_self_clearance_factor (A is mid-turn and stopped because B
        is beside it; B is stopped because A is mid-turn; A's turn_arc only
        clears by moving). Earlier passes tried to remove that hold by
        weakening the check itself — excluding stopped mid-turn vehicles,
        and re-sizing the gap — and both regressed safety, producing real
        footprint collisions as traffic drove into vehicles sitting in the
        junction. The hold is NOT a sizing problem and must not be fixed by
        sizing: it is the absence of any right-of-way rule between two
        symmetric geometric checks. It is now resolved where it belongs, in
        _resolve_deadlocks, which grants exactly one vehicle per deadlock
        group a bounded creep while every other member keeps holding. This
        check therefore stays conservative on purpose; hard stops it issues
        are attributed via _note_blocker so arbitration can see them.
        """
        length, width = self._vehicle_dimensions(vehicle)
        half_width = width / 2.0
        cos_h, sin_h = math.cos(vehicle_heading), math.sin(vehicle_heading)
        best_factor = 1.0
        for entry in turning_vehicles:
            other_id, other_pos, other_heading, other_length, other_width = entry[:5]
            if other_id == vehicle.id:
                continue
            dx = other_pos[0] - vehicle_pos[0]
            dz = other_pos[1] - vehicle_pos[1]
            dist = math.hypot(dx, dz)
            if dist >= FOLLOWING_SLOWDOWN_ZONE_M:
                continue
            ahead = dx * cos_h + dz * sin_h
            if ahead <= 0:
                continue  # behind/beside this vehicle, not a following relationship

            # Lateral path-width gate. Without this the check was a bare
            # RADIAL proximity test over the entire forward HALF-PLANE, so
            # a vehicle turning on a different arm of the junction -- 89
            # degrees off to the side and never entering this vehicle's
            # path -- still hard-stopped it from 5 m away. That is the
            # single largest source of the frozen-at-intersection stalls:
            # a mid-arc vehicle keeps its turn_arc set for as long as it
            # is stopped, so it projected a permanent 5 m no-go half-disc.
            # _cross_traffic_clearance_factor already gates exactly this
            # way; the same reasoning applies here. Using the other
            # vehicle's half-DIAGONAL (not half-width) keeps a vehicle
            # presenting itself broadside inside the gate.
            other_reach = math.hypot(other_length / 2.0, other_width / 2.0)
            if abs(-dx * sin_h + dz * cos_h) > half_width + other_reach:
                continue  # not actually in this vehicle's own path-width

            # Real footprint gap rather than centre-distance-minus-half-
            # lengths: the latter ignores heading entirely and therefore
            # mis-measures by up to half a vehicle length against anything
            # turning (which is, by construction, everything here).
            gap_m = self._rect_rect_gap(
                vehicle_pos, vehicle_heading, length, width,
                other_pos, other_heading, other_length, other_width,
            )
            other_mps = abs((getattr(self, '_vehicle_speed_index', None) or {})
                            .get(other_id, 0.0))
            if gap_m <= QUEUE_STANDSTILL_GAP_M:
                factor = 0.0
            elif gap_m <= FOLLOWING_HARD_STOP_GAP_M:
                # Inside the hard-stop gap of a turning vehicle, but no
                # closer than a queue stands: hold if it is standing (as
                # always), otherwise go no faster than it is going. A car
                # queued QUEUE_STANDSTILL_GAP_M behind a leader is inside
                # this gap the moment that leader commits its turn; ordering
                # it to a dead stop then (measured: 1.3 m/s to 0 in one
                # tick, every turning leader) kept nothing apart that
                # matching the leader's speed does not -- the gap cannot
                # close while this vehicle is no faster than the one ahead.
                free_mps = self._free_speed_mps(vehicle)
                factor = (min(1.0, other_mps / free_mps) if free_mps > 1e-6 else 0.0)
            elif gap_m >= FOLLOWING_SLOWDOWN_ZONE_M:
                factor = 1.0
            else:
                # A following relationship: come down to the turning
                # vehicle's own speed inside the gap, keeping the same time
                # headway as behind a same-lane leader. Measured before this
                # (2026-11-16): the moment a leader 5.3 m ahead committed its
                # turn at 3 m/s, the follower -- matched to it until then by
                # the same-lane rule -- was ordered from 3.0 to 1.2 m/s in one
                # tick, because this rule aimed at a standstill.
                room = gap_m - FOLLOWING_HARD_STOP_GAP_M
                own_mps = abs(self._vehicle_speed_mps(vehicle))
                factor = self._stop_room_factor(
                    vehicle, room, target_mps=other_mps,
                    comfort_room_m=room - (FOLLOWING_TIME_HEADWAY_S
                                           * min(own_mps, other_mps)))
            if factor <= CLEARANCE_STOP_EPSILON:
                factor = 0.0
                self._note_blocker(vehicle.id, other_id, gap_m)
            best_factor = min(best_factor, factor)
        return best_factor

    def _turning_self_clearance_factor(self, vehicle, vehicle_pos, vehicle_heading, all_vehicles):
        """
        Speed multiplier (0.0-1.0) for a vehicle CURRENTLY mid-turn-arc,
        reflecting real-footprint clearance to every other vehicle nearby
        -- moving or fully stopped, in any direction.

        _turn_clearance_factor (above) brakes a trailing vehicle for a
        leader that's turning ahead of it. This is the other half: the
        turning vehicle's own Bezier arc is a fixed geometric curve (see
        _try_intersection_transition) that departs the stop line tangent
        to the incoming lane and does not itself react to what else is
        nearby, so a turn arc that happens to sweep close to a vehicle
        queued right at the corner (e.g. stopped in an adjacent lane
        waiting on a red or on EVA yield) can carry the turning vehicle's
        real footprint into it -- confirmed via soak trace as a genuine
        footprint overlap distinct from the "leader turned, follower lost
        track of it" case above. Unlike that check this has no forward-cone
        gate: a turn sweeps sideways relative to the turning vehicle's own
        changing heading, so "ahead of my heading" isn't a meaningful test
        for the vehicle doing the turning -- any real footprint proximity
        while mid-arc is treated the same as a following gap.
        """
        length, width = self._vehicle_dimensions(vehicle)
        best_factor = 1.0
        opening_check = None
        arc = vehicle.turn_arc
        is_emergency = getattr(vehicle, 'type', None) == 'emergency'
        # Arc-stall recovery (see _arc_stall_recover): the same opening test
        # as the emergency vehicle's, with its own gap and speed bound.
        recovering = arc is not None and getattr(vehicle, 'arc_stall_recovery', None) is arc
        if (is_emergency or recovering) and arc is not None:
            _l, _r, alen = self._lane_and_length(vehicle)
            if alen > 0:
                opening_check = []
                for step_m in ARC_OPENING_STEPS_M:
                    f_ahead = vk.fraction_after_travel(vehicle.position, arc, alen, step_m)
                    if f_ahead >= arc['end_t']:
                        break
                    x, z, h = vk.arc_point_at_fraction(arc, f_ahead)
                    opening_check.append(([x, z], h if h is not None else vehicle_heading))
        for other_id, other_pos, other_heading, other_length, other_width in all_vehicles:
            if other_id == vehicle.id:
                continue
            center_dist = math.hypot(other_pos[0] - vehicle_pos[0], other_pos[1] - vehicle_pos[1])
            reach = math.hypot(length / 2.0, width / 2.0) + math.hypot(other_length / 2.0, other_width / 2.0)
            if center_dist - reach >= TURN_SELF_SLOWDOWN_ZONE_M:
                continue  # provably clear; reach is an upper bound on extent

            gap_m = self._rect_rect_gap(
                vehicle_pos, vehicle_heading, length, width,
                other_pos, other_heading, other_length, other_width,
            )
            min_gap = EMERGENCY_TURN_CREEP_MIN_GAP_M if is_emergency else ARC_STALL_CREEP_MIN_GAP_M
            if (opening_check and gap_m < TURN_SELF_SLOWDOWN_ZONE_M
                    and gap_m >= min_gap
                    and abs(self._vehicle_speed_index.get(other_id, 0.0)) < 0.5):
                # Emergency vehicle that committed its turn from the corridor
                # with a pulled-aside car beside it (the arc commit accepts
                # TURN_ARC_SWEEP_CLEARANCE_M; this rule wants 1.5 m). If the
                # next ARC_OPENING_STEP_M of its own arc strictly OPENS the
                # gap -- it is turning away from that car -- it may creep on
                # at the slowest ramp speed instead of being held forever.
                # Test: every pose over the next 3 m of its OWN arc keeps at
                # least EMERGENCY_TURN_CREEP_MIN_GAP_M body-to-body to that car
                # (the rear corner swings out briefly at the start of a turn,
                # so the minimum is taken along the path, not only now).
                if all(self._rect_rect_gap(
                        cp, ch, length, width,
                        other_pos, other_heading, other_length, other_width)
                       >= min_gap for cp, ch in opening_check):
                    # Bounded: never above EMERGENCY_TURN_PASS_FACTOR (an
                    # emergency vehicle) / ARC_STALL_CREEP_FACTOR (arc-stall
                    # recovery) of free speed past a stationary car this
                    # close, and the ordinary ramp still applies when that
                    # is higher.
                    span = TURN_SELF_SLOWDOWN_ZONE_M - TURN_SELF_HARD_STOP_GAP_M
                    ramp = max(0.0, min(1.0, (gap_m - TURN_SELF_HARD_STOP_GAP_M) / span))
                    best_factor = min(best_factor, max(
                        ramp, EMERGENCY_TURN_PASS_FACTOR if is_emergency else ARC_STALL_CREEP_FACTOR))
                    continue
            if gap_m <= TURN_SELF_HARD_STOP_GAP_M:
                factor = 0.0
            elif gap_m >= TURN_SELF_SLOWDOWN_ZONE_M:
                factor = 1.0
            else:
                factor = self._stop_room_factor(
                    vehicle, gap_m - TURN_SELF_HARD_STOP_GAP_M)
            if factor <= CLEARANCE_STOP_EPSILON:
                factor = 0.0
                self._note_blocker(vehicle.id, other_id, gap_m)
            best_factor = min(best_factor, factor)
        return best_factor

    def _turning_pedestrian_clearance_factor(self, vehicle, vehicle_pos,
                                             vehicle_heading):
        """
        Speed multiplier (0.0-1.0) for a vehicle CURRENTLY mid-turn-arc,
        reflecting real-footprint clearance to every pedestrian nearby --
        in any state, in any direction.

        This is the pedestrian half of _turning_self_clearance_factor, and
        it exists for exactly the same reason that one does. A turn arc is
        a fixed Bezier curve (see _try_intersection_transition) that
        departs the stop line tangent to the incoming lane; it does not
        react to what is nearby, and it sweeps SIDEWAYS relative to the
        turning vehicle's own swinging heading. So "is this obstacle ahead
        of my heading, inside my lane corridor" -- which is what
        _pedestrian_in_lane_factor asks -- is not a meaningful question for
        the vehicle doing the turning: the corridor it is measuring against
        is the one it is in the act of leaving.

        A junction corner is precisely where those two facts meet. It is
        where turn arcs pass, and it is also footway a pedestrian is
        entitled to walk across (see _sidewalk_step_blocked's junction
        exemption, which permits exactly that). This covers a pedestrian
        reaching the arc AFTER the turn is committed; a turn committed on
        top of someone is refused earlier, by _turn_arc_is_clear, because
        the commit moves the vehicle onto its curve in one step and no
        speed factor can act in time. See TURN_PEDESTRIAN_HARD_STOP_GAP_M.

        Like its vehicle counterpart, no forward-cone gate: any real
        footprint proximity while mid-arc is treated as blocking. Applied
        to the pedestrian factor rather than the following factor so that a
        prolonged hold runs through the same yield/recovery machinery every
        other pedestrian yield does (_pedestrian_yield_recovery_factor),
        instead of becoming a stall nothing can resolve.
        """
        length, width = self._vehicle_dimensions(vehicle)
        reach = math.hypot(length / 2.0, width / 2.0) + PEDESTRIAN_RADIUS_M
        best_factor = 1.0

        for ped in self.pedestrians:
            ped_pos, _heading = self._pedestrian_world_pos(ped)
            center_dist = math.hypot(ped_pos[0] - vehicle_pos[0],
                                     ped_pos[1] - vehicle_pos[1])
            if center_dist - reach >= TURN_PEDESTRIAN_SLOWDOWN_ZONE_M:
                continue  # provably clear; reach bounds both extents

            gap_m = self._point_rect_gap(ped_pos, vehicle_pos, vehicle_heading,
                                         length, width) - PEDESTRIAN_RADIUS_M
            if gap_m <= TURN_PEDESTRIAN_HARD_STOP_GAP_M:
                factor = 0.0
            elif gap_m >= TURN_PEDESTRIAN_SLOWDOWN_ZONE_M:
                factor = 1.0
            else:
                # Left as the proportional ramp it always was (2026-11-16):
                # this is a body-to-body proximity guard in every direction
                # over 0.8-4 m, not a stop before a point on the vehicle's
                # path, so "room to brake in" does not describe it. A
                # constant-rate version was tried and let the vehicle roll at
                # 0.1-0.5 m/s where the ramp holds it under 0.05 m/s, which
                # the independent detector counts as moving, hard
                # over-yields (7 ticks, seed 1234).
                span = (TURN_PEDESTRIAN_SLOWDOWN_ZONE_M
                        - TURN_PEDESTRIAN_HARD_STOP_GAP_M)
                factor = max(0.0, min(
                    1.0, (gap_m - TURN_PEDESTRIAN_HARD_STOP_GAP_M) / span))
            if factor <= CLEARANCE_STOP_EPSILON:
                factor = 0.0
                self._note_blocker(vehicle.id, ped.id, gap_m)
            best_factor = min(best_factor, factor)

        return best_factor

    def _cross_traffic_clearance_factor(self, vehicle, vehicle_pos, vehicle_heading, all_vehicles):
        """
        Speed multiplier (0.0-1.0) reflecting real-footprint clearance to
        any OTHER vehicle directly in this vehicle's own forward path --
        same lane or not, turning or not -- the gap _following_speed_factor
        (same lane_id only) and _turn_clearance_factor (only vehicles
        currently mid-turn-arc) don't cover: a vehicle correctly stopped in
        a genuinely different (e.g. crossing) lane that happens to be
        physically in this vehicle's way.

        Confirmed via stress soak as a real residual gap even after the
        signal/pedestrian stop-line fixes: an emergency vehicle correctly
        stopped just behind its own stop line still had its body reach a
        few centimetres into the perpendicular lane's own physical width at
        this map's intersection geometry, and a straight-through vehicle on
        green had no mechanism at all to notice a stationary obstacle in a
        lane it wasn't following -- ICA's conflict detector only predicts
        moving-vehicle trajectories (see _detect_ica_conflicts) and
        deliberately excludes near-stationary vehicles from candidacy.

        Narrow by construction, unlike _turning_self_clearance_factor's
        omnidirectional check, so it never falsely brakes for ordinary
        opposite-lane traffic (laterally offset by this map's ~5 m lane
        separation, well outside any two vehicles' combined half-widths):
        both a forward-cone test (ahead of this vehicle's own heading) AND
        a lateral tolerance matching the two vehicles' combined half-widths
        (i.e. genuinely in this vehicle's own path-width, not just
        somewhere in front of it) must hold before the real rect-rect gap
        is even computed.
        """
        length, width = self._vehicle_dimensions(vehicle)
        half_width = width / 2.0
        cos_h, sin_h = math.cos(vehicle_heading), math.sin(vehicle_heading)
        # Hoisted: this vehicle's own half-diagonal reach does not change
        # across the loop. This method is O(vehicles^2) per tick and was the
        # largest single block of self-time in the profile at 70 vehicles.
        self_reach = math.hypot(length / 2.0, width / 2.0)
        is_emergency = getattr(vehicle, 'type', None) == 'emergency'
        best_factor = 1.0
        for other_id, other_pos, other_heading, other_length, other_width in all_vehicles:
            if other_id == vehicle.id:
                continue
            if (not is_emergency
                    and getattr(self._vehicle_by_id.get(other_id), 'type', None) == 'emergency'
                    and self._beside_emergency_path(self._vehicle_by_id[other_id], vehicle)):
                # 2026-11-10: the emergency corridor's parallel test, applied
                # from the other side. An emergency vehicle already treats a
                # parallel car laterally clear of it by
                # PASS_LATERAL_CLEARANCE_M as beside its path; the car kept
                # the over-approximated reach below and hard-stopped 0.75 m
                # beside an ambulance in its corridor, nose to nose, so each
                # held the other (measured, `mixed_queues`, 17 s).
                continue
            dx = other_pos[0] - vehicle_pos[0]
            dz = other_pos[1] - vehicle_pos[1]
            other_reach = math.hypot(other_length / 2.0, other_width / 2.0)
            # Broad-phase reject on SQUARED distance: `d - reach >= ZONE` is
            # `d >= reach + ZONE`, and both sides are non-negative, so
            # comparing squares is the identical test without the sqrt.
            limit = self_reach + other_reach + CROSS_TRAFFIC_SLOWDOWN_ZONE_M
            if dx * dx + dz * dz >= limit * limit:
                continue  # provably clear; reach is an upper bound on extent

            ahead = dx * cos_h + dz * sin_h
            if ahead <= 0:
                continue  # behind/beside, not in this vehicle's path
            lateral = abs(-dx * sin_h + dz * cos_h)
            # The other vehicle's relevant lateral extent isn't just its own
            # WIDTH -- a vehicle crossing at roughly 90 degrees (exactly the
            # case this exists for) presents its LENGTH broadside to this
            # vehicle's path instead. Use its half-diagonal reach (a
            # conservative over-approximation) rather than half-width, so a
            # perpendicular obstacle isn't wrongly filtered out here.
            #
            # A heading-exact lateral projection was tried instead and is
            # geometrically tighter, but measured WORSE: it removed braking
            # that was genuinely preventing contact (collisions rose from 0
            # to 1-2 per run) without resolving any deadlock. The
            # over-approximation stays; the real fix for beside-vs-ahead is
            # the forward gate below, not this one.
            if lateral > half_width + other_reach:
                continue  # not actually in this vehicle's own path-width
            if is_emergency:
                # Emergency corridor: a vehicle PARALLEL to the emergency
                # vehicle's LANE (same or opposite direction, within ~11
                # degrees) whose body is laterally clear of the emergency
                # vehicle's body by PASS_LATERAL_CLEARANCE_M is beside its
                # path, not in it -- a pulled-aside car being passed, or
                # oncoming traffic in its own lane. Measured in the lane
                # frame with both bodies' exact extents (each may be angled
                # by a lateral move), and used ONLY here: the general
                # over-approximation above stays for everyone else.
                lane_h = vehicle_heading - math.atan(getattr(vehicle, 'lateral_slope', 0.0) or 0.0)
                dh = other_heading - lane_h
                sin_dh = abs(math.sin(dh))
                if sin_dh < 0.2:
                    own_yaw = abs(math.sin(vehicle_heading - lane_h))
                    own_half = (length / 2.0) * own_yaw + half_width * math.sqrt(max(0.0, 1.0 - own_yaw ** 2))
                    other_half = (other_length / 2.0) * sin_dh + (other_width / 2.0) * abs(math.cos(dh))
                    lat_lane = abs(-dx * math.sin(lane_h) + dz * math.cos(lane_h))
                    if lat_lane - own_half - other_half >= PASS_LATERAL_CLEARANCE_M:
                        continue

            gap_m = self._rect_rect_gap(
                vehicle_pos, vehicle_heading, length, width,
                other_pos, other_heading, other_length, other_width,
            )
            if gap_m <= CROSS_TRAFFIC_HARD_STOP_GAP_M:
                factor = 0.0
            elif gap_m >= CROSS_TRAFFIC_SLOWDOWN_ZONE_M:
                factor = 1.0
            else:
                factor = self._stop_room_factor(
                    vehicle, gap_m - CROSS_TRAFFIC_HARD_STOP_GAP_M)
            if factor <= CLEARANCE_STOP_EPSILON:
                factor = 0.0
                self._note_blocker(vehicle.id, other_id, gap_m)
            best_factor = min(best_factor, factor)
        return best_factor

    # ------------------------------------------------------------------ #
    # PEDESTRIANS (Phase 13)                                             #
    # ------------------------------------------------------------------ #

    def _pedestrian_world_pos(self, ped):
        """
        Resolve a pedestrian's world [x, z] position and heading (radians),
        the pedestrian equivalent of _resolve_vehicle_pose: SIDEWALK state
        interpolates along the current sidewalk polyline (flipped by
        walk_dir for heading), CROSSING state interpolates linearly across
        the crosswalk segment set up in _update_pedestrians.

        Memoised within a tick on the full set of inputs it reads, exactly
        as _resolve_vehicle_pose is and for the same reason: every vehicle
        near a crossing asks for every pedestrian's position several times
        per tick. Both caches are dropped at the top of update().
        """
        cache_key = (id(ped), ped.state, ped.position, ped.cross_progress,
                     ped.walk_dir, ped.sidewalk_id)
        cached = self._ped_pose_cache.get(cache_key)
        if cached is not None:
            return cached

        if ped.state == 'CROSSING' and ped.cross_from and ped.cross_to:
            t = max(0.0, min(1.0, ped.cross_progress))
            x = ped.cross_from[0] + (ped.cross_to[0] - ped.cross_from[0]) * t
            z = ped.cross_from[1] + (ped.cross_to[1] - ped.cross_from[1]) * t
            heading = math.atan2(ped.cross_to[1] - ped.cross_from[1],
                                  ped.cross_to[0] - ped.cross_from[0])
            result = ([round(x, 3), round(z, 3)], heading)
            self._ped_pose_cache[cache_key] = result
            return result

        sw = self.road_network.get_sidewalk(ped.sidewalk_id)
        if sw is None or not sw.get('geometry'):
            return [0.0, 0.0], 0.0
        geom = sw['geometry']
        pos = polyline_point_at_fraction(geom, ped.position)
        ahead = polyline_point_at_fraction(geom, min(1.0, ped.position + 0.01))
        dx, dz = ahead[0] - pos[0], ahead[1] - pos[1]
        if ped.walk_dir < 0:
            dx, dz = -dx, -dz
        heading = math.atan2(dz, dx) if (dx or dz) else 0.0
        result = ([round(pos[0], 3), round(pos[1], 3)], heading)
        self._ped_pose_cache[cache_key] = result
        return result

    def _point_blocked_by_vehicle(self, point, vehicles_snapshot):
        """
        True if `point` (world [x, z]) is within NEAR_MISS_GAP_M of any
        vehicle's real footprint (oriented rectangle, same math as
        _update_collision_metrics). Takes the same pre-tick
        (id, pos, heading, length, width) snapshot update() already builds
        for turn-clearance checks (all_vehicles_snapshot).
        """
        for _vid, v_pos, v_heading, length, width in vehicles_snapshot:
            if self._point_rect_gap(point, v_pos, v_heading, length, width) <= NEAR_MISS_GAP_M:
                return True
        return False

    def _point_blocked_by_vehicle_relaxed(self, point, vehicles_snapshot, stationary_vehicle_ids, relaxed_gap):
        """
        CROSSING stall-recovery variant of _point_blocked_by_vehicle (see
        PEDESTRIAN_CROSS_STALL_S): a vehicle confirmed stationary as of
        this tick's snapshot only blocks within `relaxed_gap` instead of
        the full NEAR_MISS_GAP_M caution buffer -- a stopped, already-
        yielding car can't suddenly lurch forward (its own speed factor is
        what's holding it at 0 in the first place, and stays 0 as long as
        this pedestrian remains within its much larger stop-distance
        threshold, see _pedestrian_in_lane_factor/_pedestrian_speed_factor).
        Any vehicle NOT in stationary_vehicle_ids -- i.e. actually moving,
        or missing from the snapshot -- still uses the full NEAR_MISS_GAP_M
        buffer, exactly as the normal check would.
        """
        for vid, v_pos, v_heading, length, width in vehicles_snapshot:
            threshold = relaxed_gap if vid in stationary_vehicle_ids else NEAR_MISS_GAP_M
            if self._point_rect_gap(point, v_pos, v_heading, length, width) <= threshold:
                return True
        return False

    def _crossing_entry_conflict(self, cross_from, cross_to, vehicles_snapshot):
        """
        True if starting to cross from `cross_from` toward `cross_to` right
        now would put this pedestrian inside a vehicle's path.

        The rule this enforces: a pedestrian never relies on a traffic
        light colour alone. A green man means the signal believes the road
        is clear; it does not mean it IS clear, and a pedestrian released
        by PEDESTRIAN_MAX_WAIT_S at a permissive crossing has no signal
        backing it at all. So before committing, both parties are put in
        motion and checked against each other:

          * the vehicle, swept forward along its own heading at its own
            current speed (self._vehicle_speed_index, from this tick's
            pre-move snapshot), carrying its real oriented footprint;
          * the pedestrian, walked out along the crossing line at
            PEDESTRIAN_CROSS_SPEED_MPS, carrying PEDESTRIAN_RADIUS_M;

        sampled over PEDESTRIAN_ENTRY_LOOKAHEAD_S. If their separation ever
        drops to PEDESTRIAN_ENTRY_SAFETY_GAP_M within that window, the
        answer is WAIT. Otherwise, CROSS.

        A stationary vehicle is projected too -- at zero speed, which
        reduces to the static footprint test, so a car stopped ON the
        crossing still blocks entry exactly as before.

        Deliberately conservative in one direction only: it assumes the
        vehicle holds its current speed and heading rather than that it
        will brake for the pedestrian. Vehicles on this map DO brake
        (_pedestrian_speed_factor / _pedestrian_in_lane_factor), so this
        over-estimates the danger -- which is the correct way for a
        pedestrian's own judgement to be wrong.
        """
        if not vehicles_snapshot:
            return False

        seg_x = cross_to[0] - cross_from[0]
        seg_z = cross_to[1] - cross_from[1]
        seg_len = math.hypot(seg_x, seg_z)
        if seg_len <= 0:
            ped_step = (0.0, 0.0)
        else:
            cross_speed = self._wx_pedestrian_cross_speed_mps()
            ped_step = (seg_x / seg_len * cross_speed,
                        seg_z / seg_len * cross_speed)

        threshold = PEDESTRIAN_ENTRY_SAFETY_GAP_M + PEDESTRIAN_RADIUS_M
        step_s = PEDESTRIAN_ENTRY_LOOKAHEAD_S / PEDESTRIAN_ENTRY_SAMPLES

        for vid, v_pos, v_heading, length, width in vehicles_snapshot:
            speed = self._vehicle_speed_index.get(vid, 0.0)
            path = self._entry_path_poses(vid, v_pos, v_heading, speed, step_s)
            for i in range(PEDESTRIAN_ENTRY_SAMPLES + 1):
                t = i * step_s
                # Pedestrian never projected past the far kerb: once across
                # it is off the carriageway and out of this vehicle's way.
                walked = min(self._wx_pedestrian_cross_speed_mps() * t,
                             seg_len)
                frac = 0.0 if seg_len <= 0 else walked / seg_len
                ped_pt = (cross_from[0] + seg_x * frac,
                          cross_from[1] + seg_z * frac)
                veh_pt, veh_heading = path[i]
                if self._point_rect_gap(ped_pt, veh_pt, veh_heading,
                                        length, width) <= threshold:
                    return True
                if walked >= seg_len:
                    break
        return False

    def _entry_path_poses(self, vehicle_id, v_pos, v_heading, speed, step_s):
        """
        Where a vehicle will be at each crossing-entry sample time, as
        [((x, z), heading)] for i = 0 .. PEDESTRIAN_ENTRY_SAMPLES.

        Along the path it will really drive: its turn arc while one is
        active, then its lane, and past the stop line the turn it will make
        there (`_predicted_turn_path`). Falls back to the straight-line
        projection along the current heading for a vehicle with neither --
        which is every straight-through vehicle, so their behaviour is
        bit-identical to before this existed.

        THE DEFECT THIS FIXES, recorded as limitation 4 of the 2026-09-26
        pass and measured on realism seed 2026: a pedestrian with WALK
        stepped onto a crossing 4.4 m in front of an ambulance TURNING at
        8.3 m/s, closest approach 0.2 m, no contact. The pedestrian's own
        entry check had projected that ambulance straight on down the street
        it was leaving, so the crossing it was actually turning across looked
        clear.

        The response stays spatially justified in both directions, which is
        the point: a vehicle whose real curved path misses the crossing no
        longer blocks entry either, so this is not "freeze pedestrians near
        junctions". Cached per tick, keyed by vehicle id, and built only for
        the vehicles a pedestrian actually looks at.
        """
        # Keyed on everything that determines the answer, not on the vehicle
        # id alone. Within a tick these are constant per vehicle, so the cache
        # still hits once per pedestrian asking about the same vehicle -- which
        # is the whole saving -- while the function stays a true function of its
        # arguments.
        #
        # Keying on the id alone made it silently ignore its own `speed`
        # argument whenever an entry already existed. Caught by
        # test_entry_gate_refuses_a_crossing_in_front_of_a_moving_vehicle, which
        # asks about one car twice in a row -- once at 10 m/s, then stationary
        # -- and correctly expects the stationary car 15 m away to be no
        # threat. It got the 10 m/s projection back and called it a conflict.
        cache = self._entry_path_cache
        key = (vehicle_id, speed, v_pos[0], v_pos[1], v_heading, step_s)
        cached = cache.get(key)
        if cached is not None:
            return cached

        vehicle = self._vehicle_by_id.get(vehicle_id)
        poses = None
        if vehicle is not None and speed > VEHICLE_STATIONARY_SPEED_EPS:
            lane = self.road_network.get_lane(vehicle.lane_id)
            road = self.road_network.get_road(lane.road_id) if lane else None
            road_length = (self.road_network.get_road_length(road)
                           if road else 0.0)
            if lane is not None and road is not None and road_length > 0:
                reach_m = speed * PEDESTRIAN_ENTRY_LOOKAHEAD_S
                turn = self._predicted_turn_path(vehicle, road_length, reach_m)
                if getattr(vehicle, 'turn_arc', None) is not None or turn:
                    poses = []
                    for i in range(PEDESTRIAN_ENTRY_SAMPLES + 1):
                        poses.append(self._projected_pose_at(
                            vehicle, lane, road, road_length,
                            speed * i * step_s, turn, v_pos, v_heading))
        if poses is None:
            cos_h, sin_h = math.cos(v_heading), math.sin(v_heading)
            poses = [((v_pos[0] + cos_h * speed * i * step_s,
                       v_pos[1] + sin_h * speed * i * step_s), v_heading)
                     for i in range(PEDESTRIAN_ENTRY_SAMPLES + 1)]
        cache[key] = poses
        return poses

    def _projected_pose_at(self, vehicle, lane, road, road_length, travelled_m,
                           turn, v_pos, v_heading):
        """
        ((x, z), heading) `travelled_m` along this vehicle's predicted path.

        Same three cases, in the same order, as `_vehicle_path_samples`
        (which samples at fixed DISTANCES for the pedestrian-hazard rule;
        this answers one arbitrary distance, for the fixed TIMES the entry
        gate samples): past the stop line along a predicted turn, inside an
        active arc along its Bezier, otherwise along the lane centreline.
        Held at the lane end rather than inventing a next lane.
        """
        if travelled_m <= 0.0:
            return (v_pos[0], v_pos[1]), v_heading
        if turn is not None and travelled_m > turn[0]:
            (x, z), heading = self._predicted_turn_point(
                turn[1], travelled_m - turn[0])
            return (x, z), (heading if heading is not None else v_heading)
        arc = getattr(vehicle, 'turn_arc', None)
        fraction = min(1.0, vk.fraction_after_travel(
            vehicle.position, arc, road_length, travelled_m))
        if arc is not None and fraction < arc['end_t']:
            x, z, h = vk.arc_point_at_fraction(arc, fraction)
            return (x, z), (h if h is not None else v_heading)
        here = self._lane_world_pos(lane, road, fraction)
        ahead = self._lane_world_pos(lane, road, min(1.0, fraction + 0.005))
        back = self._lane_world_pos(lane, road, max(0.0, fraction - 0.005))
        dx, dz = ahead[0] - back[0], ahead[1] - back[1]
        heading = math.atan2(dz, dx) if (dx or dz) else v_heading
        lat_now = getattr(vehicle, 'lateral_offset', 0.0) or 0.0
        lat_to = self._lateral_target(vehicle)
        if lat_now or lat_to:
            off = lat_now + (lat_to - lat_now) * min(1.0, travelled_m / LATERAL_BLEND_M)
            here = (here[0] - math.sin(heading) * off, here[1] + math.cos(heading) * off)
        return (here[0], here[1]), heading

    def _point_min_vehicle_gap(self, point, vehicles_snapshot):
        """Smallest real footprint gap from `point` to any vehicle."""
        best = float('inf')
        for _vid, vpos, vheading, vlen, vwid in vehicles_snapshot:
            gap = self._point_rect_gap(point, vpos, vheading, vlen, vwid)
            if gap < best:
                best = gap
        return best

    def _nearby_vehicles_all_stopped(self, point, vehicles_snapshot,
                                     stationary_vehicle_ids, radius_m):
        """
        True if every vehicle whose footprint comes within `radius_m` of
        `point` was confirmed stationary as of this tick's pre-move snapshot.

        Used only to decide whether a pedestrian trapped in a carriageway may
        step round a stopped vehicle to get out (see
        PEDESTRIAN_ROAD_ESCAPE_MIN_GAP_M). A single moving vehicle in range
        makes this False and the ordinary never-reduce-the-gap rule stands.
        """
        for vid, vpos, vheading, vlen, vwid in vehicles_snapshot:
            if self._point_rect_gap(point, vpos, vheading, vlen, vwid) > radius_m:
                continue
            if vid not in stationary_vehicle_ids:
                return False
        return True

    def _sidewalk_turnaround_position(self, sidewalk_id, endpoint_t, inward):
        """
        Where a pedestrian reaching the end of a footway should actually turn
        round: the endpoint itself, or -- if the endpoint lies inside a
        carriageway -- the first point along the sidewalk that does not.

        Several of this map's sidewalk polylines start or finish inside the
        lanes of the street they meet, so the raw endpoint is road surface.
        Parking a pedestrian there puts a person in a traffic lane, which
        stops the traffic in it indefinitely (a vehicle will not drive at a
        pedestrian, and a pedestrian at the end of its polyline has nowhere
        further to walk).
        """
        mask = self._sidewalk_road_mask(sidewalk_id, allow_crossings=False)
        candidate = endpoint_t
        for lo, hi in mask:
            if lo <= endpoint_t <= hi:
                # Step just clear of this stretch, into the footway side.
                edge = hi if inward > 0 else lo
                margin = 0.002 * inward
                candidate = max(0.0, min(1.0, edge + margin))
                break

        # The step above clears the ONE stretch the endpoint sits in. On a
        # footway that meets the road twice in quick succession (a narrow
        # block between two junctions) the point it lands on can be inside
        # the NEXT stretch along, which would park the pedestrian in a
        # different carriageway instead of the same one. Keep walking
        # inward, stretch by stretch, until the point is genuinely footway.
        # A pedestrian turning round at the end of a footway must end up on
        # footway; there is no acceptable "close enough" here.
        for _ in range(len(mask) + 1):
            if not self._sidewalk_point_in_road(sidewalk_id, candidate):
                return candidate
            for lo, hi in mask:
                if lo <= candidate <= hi:
                    edge = hi if inward > 0 else lo
                    candidate = max(0.0, min(1.0, edge + 0.002 * inward))
                    break
            else:
                break

        if not self._sidewalk_point_in_road(sidewalk_id, candidate):
            return candidate

        # Every point from this end inward is carriageway: this sidewalk has
        # no footway to retreat to on this side at all. Reported rather than
        # silently returning a road point -- a map in that state cannot be
        # walked safely and the geometry, not the pedestrian, is what needs
        # fixing (tools/audit_sidewalks.py names the offenders).
        self.sidewalk_geometry_faults.add(sidewalk_id)
        return candidate

    def _pedestrian_blocked_ahead(self, ped, tentative_position, vehicles_snapshot):
        """
        True if a SIDEWALK-state pedestrian stepping to `tentative_position`
        along its own sidewalk would land inside/right next to a real
        vehicle footprint. CROSSING has its own analogous check inline in
        _update_pedestrians (tentative point along cross_from->cross_to
        instead of a sidewalk polyline fraction).
        """
        sw = self.road_network.get_sidewalk(ped.sidewalk_id)
        if sw is None or not sw.get('geometry'):
            return False
        point = polyline_point_at_fraction(sw['geometry'], tentative_position)
        return self._point_blocked_by_vehicle(point, vehicles_snapshot)

    def _pedestrian_can_cross(self, ped):
        """
        Whether a WAITING pedestrian may step onto its target crosswalk
        this tick: at a signalized crossing, only once the vehicle signal
        group for the road being crossed is RED (cars on that road are
        stopped); at an unsignalized crossing, after a short look-both-ways
        pause. PEDESTRIAN_MAX_WAIT_S is a hard safety cap either way.
        """
        if ped.wait_time >= PEDESTRIAN_MAX_WAIT_S:
            return True
        geom = self.road_network.crosswalk_geometry.get(ped.crosswalk_id)
        if geom is None:
            return True
        intersection_id = geom.get('intersection_id')
        if intersection_id is None:
            return ped.wait_time >= PEDESTRIAN_UNSIGNALIZED_WAIT_S
        direction = geom.get('direction')
        signal_state = self.intersection_manager.get_signal_state(intersection_id, direction)
        return signal_state == 'RED'

    def _update_pedestrians(self, dt, vehicles_snapshot=(), stationary_vehicle_ids=frozenset()):
        """
        Advance every pedestrian by one tick: walk along its sidewalk,
        decide whether to use an upcoming crosswalk, wait for a safe gap,
        cross, and (only while safely on a sidewalk) age out and respawn
        elsewhere so the population stays roughly steady. Called once per
        update() tick, before vehicles compute their pedestrian-yield
        speed factor for this same tick.

        vehicles_snapshot: pre-tick (id, pos, heading, length, width) tuples
        (update()'s all_vehicles_snapshot) used to keep a SIDEWALK-state
        pedestrian from walking into a vehicle's real footprint -- see
        _pedestrian_blocked_ahead. Defaults to empty for any direct/test
        caller that doesn't have one (no vehicles = never blocked).

        stationary_vehicle_ids: ids (from the same snapshot) of vehicles at
        VEHICLE_STATIONARY_SPEED_EPS or below -- used only by the CROSSING
        stall-recovery path, see _point_blocked_by_vehicle_relaxed.
        """
        rn = self.road_network
        survivors = []

        for ped in self.pedestrians:
            ped.age += dt

            if ped.state == 'SIDEWALK':
                sw = rn.get_sidewalk(ped.sidewalk_id)
                length = polyline_length(sw['geometry']) if sw and sw.get('geometry') else 0.0
                if length > 0:
                    tentative = ped.position + (
                        self._wx_pedestrian_walk_speed_mps()
                        * dt / length) * ped.walk_dir
                    tentative = max(0.0, min(1.0, tentative))
                    # A sidewalk polyline runs straight through every
                    # perpendicular road's lane corridor on this map (see
                    # _pedestrian_in_lane_factor's docstring) -- a vehicle
                    # queued/stopped right where it crosses one is real,
                    # physically there, whether or not it happens to be
                    # moving. A pedestrian must not step into it just
                    # because it isn't a designated crosswalk; this is the
                    # pedestrian-side mirror of vehicles already yielding
                    # to pedestrians in their lane (_pedestrian_in_lane_factor).
                    if not self._sidewalk_point_in_road(ped.sidewalk_id, ped.position):
                        # Out of the carriageway: the escape decision has
                        # served its purpose and must not survive into the
                        # next stretch of road this pedestrian meets.
                        ped.road_escape_dir = None
                        ped.road_escape_interval = None

                    if not self._pedestrian_blocked_ahead(ped, tentative, vehicles_snapshot):
                        # Never WALK off the footway into a traffic lane.
                        # Spawning is validated against the lane network,
                        # but nothing stopped a validly-placed pedestrian
                        # from simply strolling into the carriageway a few
                        # seconds later, which is how pedestrians still
                        # ended up standing in the road. Crossing a road is
                        # done at a crossing, in the CROSSING state; here,
                        # the pedestrian turns around instead, which is
                        # what a person walking a footway that ends at a
                        # kerb actually does.
                        if (self._sidewalk_step_blocked(ped.sidewalk_id, tentative)
                                and not self._sidewalk_step_blocked(ped.sidewalk_id, ped.position)):
                            ped.walk_dir = -ped.walk_dir
                            ped._last_checked_crosswalk = None
                        else:
                            # Never overshoot the kerb of a crossing this
                            # pedestrian has decided to use: stop on it.
                            kerb_t = ped.approach_kerb_t
                            if kerb_t is not None and (tentative - kerb_t) * ped.walk_dir > 0 \
                                    and (ped.position - kerb_t) * ped.walk_dir <= 0:
                                tentative = kerb_t
                            ped.position = tentative
                    elif self._sidewalk_point_in_road(ped.sidewalk_id, ped.position):
                        # Blocked ahead by a vehicle WHILE STANDING IN THE
                        # CARRIAGEWAY. Head for the nearest edge of the
                        # stretch of road we are standing in.
                        #
                        # Without this the pedestrian simply stands there,
                        # and because a vehicle stops for a pedestrian in
                        # its lane, the two hold each other indefinitely --
                        # measured repeatedly as a pedestrian frozen in a
                        # lane 0.59 m from a vehicle for 95 s, with that
                        # vehicle and everything queued behind it stopped
                        # for the rest of the run. Neither could move: the
                        # pedestrian would not step toward the car, and the
                        # car would not drive at the pedestrian.
                        #
                        # Aimed at LEAVING THE ROAD rather than at
                        # maximising distance from the vehicle: the vehicle
                        # usually sits alongside the footway, so stepping
                        # along it barely changes the gap and a
                        # "must increase clearance" rule refuses every
                        # escape route. The step still may not close the
                        # gap, which is what keeps it safe.
                        interval = None
                        for lo, hi in self._sidewalk_road_mask(ped.sidewalk_id,
                                                              allow_crossings=False):
                            if lo <= ped.position <= hi:
                                interval = (lo, hi)
                                break

                        sw_geom = (rn.get_sidewalk(ped.sidewalk_id) or {}).get('geometry') or []
                        if interval is not None and length > 0 and len(sw_geom) >= 2:
                            lo, hi = interval
                            # BOTH ends of the stretch are exits. Prefer the
                            # nearer one, but fall back to the other if the
                            # near side is not clear -- trying only the
                            # nearest is what left a pedestrian stuck: its
                            # closer exit was forward, which reduced
                            # clearance to the vehicle and was refused,
                            # while the other exit was two centimetres
                            # further away, increased clearance, and was
                            # never considered.
                            here = polyline_point_at_fraction(sw_geom, ped.position)
                            gap_here = self._point_min_vehicle_gap(here, vehicles_snapshot)

                            # Score BOTH ways out, then commit to one and
                            # keep walking it.
                            #
                            # Re-deciding this every tick is what left a
                            # pedestrian oscillating in the carriageway for
                            # the whole of a run. Traced tick by tick at 50
                            # vehicles / seed 1 (ped_0007 on
                            # sidewalk_aleksanterinkatu_a, standing in the
                            # mouth of Puistokatu with vehicle_0034 stopped
                            # 0.455 m away): the nearer exit was BACKWARD,
                            # so the backward step was tried first and
                            # allowed at a 0.4522 m gap; from there the next
                            # backward step measured 0.4494 m, just under
                            # PEDESTRIAN_ROAD_ESCAPE_MIN_GAP_M, so it was
                            # refused and the forward step -- which
                            # increases clearance -- was taken instead,
                            # returning the pedestrian to exactly where it
                            # started. A closed two-tick cycle across the
                            # 0.45 m threshold, repeating for 60 s while
                            # vehicle_0034 yielded to it the entire time.
                            #
                            # The old `leaving` test could not prevent this
                            # because it was a tautology: for a forward step
                            # (hi - escape) < (hi - position) is true by
                            # construction, as is its mirror for a backward
                            # one, so it asserted only "you moved in the
                            # direction you moved". It is written here as
                            # what it was meant to say -- this step shortens
                            # the walk to the NEARER kerb.
                            step_frac = (self._wx_pedestrian_walk_speed_mps()
                                         * dt / length)
                            near_dir = -1.0 if (ped.position - lo) <= (hi - ped.position) else 1.0
                            options = []
                            for direction in (-1.0, 1.0):
                                escape = max(0.0, min(1.0, ped.position + step_frac * direction))
                                if escape == ped.position:
                                    continue    # clamped at the end of the polyline
                                there = polyline_point_at_fraction(sw_geom, escape)
                                gap_there = self._point_min_vehicle_gap(
                                    there, vehicles_snapshot)
                                # Normal rule: never step toward a vehicle.
                                keeps_clearance = gap_there >= gap_here
                                relaxed = False
                                if not keeps_clearance:
                                    # Exception, and only this one: the step
                                    # genuinely shortens the remaining walk
                                    # out of the carriageway, it keeps
                                    # PEDESTRIAN_ROAD_ESCAPE_MIN_GAP_M, and
                                    # every vehicle that close is confirmed
                                    # STOPPED this tick. See that constant
                                    # for the 107.6 s standoff it exists to
                                    # break.
                                    relaxed = (
                                        direction == near_dir
                                        and gap_there >= PEDESTRIAN_ROAD_ESCAPE_MIN_GAP_M
                                        and self._nearby_vehicles_all_stopped(
                                            there, vehicles_snapshot,
                                            stationary_vehicle_ids,
                                            radius_m=gap_there + 1.0)
                                    )
                                if keeps_clearance or relaxed:
                                    remaining = ((hi - escape) if direction > 0
                                                 else (escape - lo))
                                    options.append((direction, escape,
                                                    keeps_clearance, remaining))

                            # Prefer the direction already committed to
                            # while it is still walkable, so the
                            # pedestrian keeps heading for the same kerb
                            # rather than reversing whenever the other side
                            # scores marginally better this tick. Otherwise
                            # take a direction that does not reduce
                            # clearance at all, and among those the shorter
                            # way out.
                            chosen = None
                            if ped.road_escape_interval == interval:
                                chosen = next((o for o in options
                                               if o[0] == ped.road_escape_dir), None)
                            if chosen is None and options:
                                chosen = min(options, key=lambda o: (not o[2], o[3]))
                            if chosen is not None:
                                direction, escape = chosen[0], chosen[1]
                                ped.position = escape
                                ped.walk_dir = 1 if direction > 0 else -1
                                ped.road_escape_dir = direction
                                ped.road_escape_interval = interval
                                ped._last_checked_crosswalk = None

                # Turn round at the end of the footway -- but not INTO the
                # road. Several of this map's sidewalks begin or end inside
                # the carriageway of the street they meet (the first 5 m of
                # sidewalk_kauppakatu_b lie inside Keskuskatu's lanes), so
                # clamping to the raw endpoint parks the pedestrian in a
                # traffic lane, where a vehicle then stops for it and the
                # two hold each other. Turn round at the last point that is
                # still footway instead.
                if ped.position >= 1.0:
                    ped.position = self._sidewalk_turnaround_position(
                        ped.sidewalk_id, 1.0, -1)
                    ped.walk_dir = -1
                    ped._last_checked_crosswalk = None
                elif ped.position <= 0.0:
                    ped.position = self._sidewalk_turnaround_position(
                        ped.sidewalk_id, 0.0, 1)
                    ped.walk_dir = 1
                    ped._last_checked_crosswalk = None

                if ped.approach_kerb_t is not None and length > 0:
                    # Signed metres still to walk to the chosen kerb, in the
                    # direction of travel. Negative means it is now behind:
                    # the pedestrian turned round (end of footway, blocked
                    # step, road escape), so the decision lapses and can be
                    # made afresh later.
                    ahead_m = (ped.approach_kerb_t - ped.position) * ped.walk_dir * length
                    if abs(ahead_m) <= PEDESTRIAN_KERB_ARRIVAL_TOL_M:
                        ped.position = ped.approach_kerb_t
                        ped.state = 'WAITING'
                        ped.crosswalk_id = ped.approach_crosswalk
                        ped.wait_time = 0.0
                        ped.approach_crosswalk = ped.approach_kerb_t = None
                    elif ahead_m < 0:
                        ped.approach_crosswalk = ped.approach_kerb_t = None

                upcoming = rn.get_upcoming_crosswalk_for_sidewalk(
                    ped.sidewalk_id, ped.position, ped.walk_dir
                )
                if ped.state == 'SIDEWALK' and upcoming is not None and length > 0:
                    cw_id, t, _key = upcoming
                    if cw_id != ped._last_checked_crosswalk:
                        dist_m = abs(t - ped.position) * length
                        if dist_m <= PEDESTRIAN_APPROACH_TOL_M:
                            ped._last_checked_crosswalk = cw_id
                            if random.random() < PEDESTRIAN_CROSS_PROBABILITY:
                                ped.approach_crosswalk = cw_id
                                ped.approach_kerb_t = t

                if ped.state == 'SIDEWALK' and ped.age >= ped.lifetime:
                    continue  # despawn — replaced below

            elif ped.state == 'WAITING':
                ped.wait_time += dt
                if self._pedestrian_can_cross(ped):
                    geom = rn.crosswalk_geometry.get(ped.crosswalk_id)
                    if geom is None:
                        ped.state = 'SIDEWALK'
                        ped.crosswalk_id = None
                    else:
                        on_a = (geom['sidewalk_a'] == ped.sidewalk_id)
                        cross_from = geom['a'] if on_a else geom['b']
                        cross_to   = geom['b'] if on_a else geom['a']
                        # The signal saying it's this pedestrian's turn
                        # doesn't mean the crossing is physically clear -- a
                        # long vehicle (e.g. a bus) still partway over the
                        # crosswalk when the light changes (it had right of
                        # way while green; its own length just hasn't
                        # finished clearing yet) is still really there.
                        # Same real-footprint check as the SIDEWALK/CROSSING
                        # step-blocking above.
                        #
                        # This check used to be switched OFF once
                        # PEDESTRIAN_MAX_WAIT_S was reached, so that the
                        # "never stuck forever" guarantee could not be
                        # defeated by a permanently occupied kerb. That made
                        # the wait cap a licence to walk into a moving car:
                        # the one situation where a pedestrian is crossing
                        # with NO signal protection was also the one where
                        # it stopped looking. The guarantee is kept a
                        # different way -- see _crossing_entry_conflict,
                        # which is a prediction rather than a standing
                        # obstruction, so it clears as soon as the road
                        # is actually passable and cannot latch.
                        #
                        # A pedestrian never depends solely on a light.
                        still_blocked = (
                            self._point_blocked_by_vehicle(cross_from, vehicles_snapshot)
                            or self._crossing_entry_conflict(
                                cross_from, cross_to, vehicles_snapshot)
                        )
                        if not still_blocked:
                            ped.cross_from = cross_from
                            ped.cross_to = cross_to
                            ped.cross_progress = 0.0
                            ped.cross_stall_time = 0.0
                            ped.cross_squeezing = False
                            ped.cross_retreating = False
                            ped.state = 'CROSSING'

            elif ped.state == 'CROSSING':
                seg_len = math.hypot(ped.cross_to[0] - ped.cross_from[0],
                                      ped.cross_to[1] - ped.cross_from[1])
                step = 1.0 if seg_len <= 0 else (
                    self._wx_pedestrian_cross_speed_mps() * dt / seg_len)

                if ped.cross_retreating:
                    # Committed to retreating (see below) -- a strict
                    # priority state that ignores forward entirely until
                    # back at the origin. Never re-checked against forward
                    # progress here: one retreated waypoint's own forward
                    # neighbour can easily be clear on its own (it's
                    # exactly the point just walked FROM) while the
                    # pedestrian is still deep in the vehicle's danger zone
                    # overall, which produces a forward/retreat oscillation
                    # right at the edge of the blocked zone instead of ever
                    # fully escaping it if forward is allowed to interrupt
                    # a retreat in progress (confirmed via soak trace).
                    #
                    # Judged by the relaxed buffer, NOT the strict one: the
                    # current position may itself only satisfy the relaxed
                    # buffer (having been reached via the squeeze branch
                    # below), so retreating must use the same yardstick or
                    # it can find itself "blocked" retreating from a spot
                    # it was just allowed to stand on. A genuinely MOVING
                    # vehicle still keeps the full NEAR_MISS_GAP_M buffer
                    # either way (see _point_blocked_by_vehicle_relaxed).
                    # Reaching the origin (progress 0) drops back to
                    # WAITING, clearing this pedestrian from the vehicle's
                    # lane/crosswalk entirely (releasing its yield hold)
                    # and letting the normal WAITING logic re-decide when
                    # it's actually safe to retry.
                    retreat_progress = max(0.0, ped.cross_progress - step)
                    rt = retreat_progress
                    retreat_point = [
                        ped.cross_from[0] + (ped.cross_to[0] - ped.cross_from[0]) * rt,
                        ped.cross_from[1] + (ped.cross_to[1] - ped.cross_from[1]) * rt,
                    ]
                    retreat_blocked = self._point_blocked_by_vehicle_relaxed(
                        retreat_point, vehicles_snapshot, stationary_vehicle_ids,
                        PEDESTRIAN_CROSS_RECOVERY_GAP_M,
                    )
                    if retreat_progress < ped.cross_progress and not retreat_blocked:
                        ped.cross_progress = retreat_progress
                    elif retreat_blocked and ped.cross_progress >= 0.5:
                        # The way BACK is the blocked one, and this
                        # pedestrian is already past halfway: retreating
                        # means walking into the vehicle it is trying to
                        # get away from, while the far kerb is closer than
                        # the near one. Abandon the retreat and let the
                        # forward logic below (with its own clearance
                        # checks) take over.
                        #
                        # Without this the strict "never re-check forward
                        # while retreating" rule is a trap: measured with
                        # a pedestrian 81% across, frozen at that exact
                        # progress for the rest of the run because its only
                        # sanctioned escape route was through a stationary
                        # vehicle 0.50 m behind it -- which was itself
                        # stopped yielding to that same pedestrian.
                        ped.cross_retreating = False
                    if ped.cross_progress <= 0.0:
                        ped.state = 'WAITING'
                        ped.wait_time = 0.0
                        ped.cross_stall_time = 0.0
                        ped.cross_squeezing = False
                        ped.cross_retreating = False
                        ped.cross_from = None
                        ped.cross_to = None
                else:
                    tentative_progress = min(1.0, ped.cross_progress + step)
                    t = tentative_progress
                    tentative_point = [
                        ped.cross_from[0] + (ped.cross_to[0] - ped.cross_from[0]) * t,
                        ped.cross_from[1] + (ped.cross_to[1] - ped.cross_from[1]) * t,
                    ]
                    # A vehicle should always have stopped clear of the
                    # crosswalk before a pedestrian is ever waved across it
                    # (_pedestrian_speed_factor / _pedestrian_in_lane_factor)
                    # -- but that check only looks forward of the VEHICLE's
                    # own heading, so it misses a vehicle already stopped to
                    # the SIDE of a pedestrian's crossing line (e.g.
                    # mid-turn-arc, stopped facing the new road). Same
                    # real-footprint check as the SIDEWALK case above, so a
                    # crossing pedestrian pauses rather than walking into a
                    # vehicle physically in its way.
                    strict_blocked = self._point_blocked_by_vehicle(tentative_point, vehicles_snapshot)

                    if not strict_blocked:
                        ped.cross_progress = tentative_progress
                        ped.cross_stall_time = 0.0
                        ped.cross_squeezing = False
                    else:
                        ped.cross_stall_time += dt
                        # A vehicle that stops a CROSSING pedestrian this
                        # way is itself yielding TO this exact pedestrian
                        # (_pedestrian_in_lane_factor /
                        # _pedestrian_speed_factor both hold a blocking
                        # vehicle at a hard 0.0 while it remains true) -- a
                        # mutual stalemate neither side can break on its
                        # own (see PEDESTRIAN_CROSS_STALL_S).
                        if not ped.cross_squeezing and ped.cross_stall_time >= PEDESTRIAN_CROSS_STALL_S:
                            ped.cross_squeezing = True

                        if ped.cross_squeezing:
                            # Recovery mode, once entered, re-attempts
                            # every tick (no re-waiting a fresh
                            # PEDESTRIAN_CROSS_STALL_S for each individual
                            # step) -- the gap between the normal
                            # NEAR_MISS_GAP_M buffer and the relaxed
                            # PEDESTRIAN_CROSS_RECOVERY_GAP_M one can span
                            # several pedestrian steps' worth of real
                            # distance even on a direct approach, and
                            # gating every one of those steps behind its
                            # own full stall wait would take minutes to
                            # cross a gap a real pedestrian clears in about
                            # a second (confirmed via soak trace). Only
                            # relative to a vehicle confirmed stationary
                            # last tick, and only down to
                            # PEDESTRIAN_CROSS_RECOVERY_GAP_M -- still well
                            # clear of actual contact (see its docstring)
                            # -- never a moving vehicle.
                            if not self._point_blocked_by_vehicle_relaxed(
                                tentative_point, vehicles_snapshot, stationary_vehicle_ids,
                                PEDESTRIAN_CROSS_RECOVERY_GAP_M,
                            ):
                                ped.cross_progress = tentative_progress
                                # Stay in squeezing mode -- next tick's
                                # strict check decides whether to fully
                                # exit it (danger zone cleared) or keep
                                # squeezing.
                            else:
                                # Even the relaxed forward check still
                                # fails -- a vehicle can be sitting
                                # squarely across the direct crossing line
                                # itself (not just its edge), in which case
                                # no forward clearance is ever both safe
                                # and sufficient. Commit to retreating
                                # instead of forcing a way through -- see
                                # the cross_retreating branch above, which
                                # takes over starting next tick.
                                ped.cross_squeezing = False
                                ped.cross_retreating = True
                if ped.state == 'CROSSING' and ped.cross_progress >= 1.0:
                    geom = rn.crosswalk_geometry.get(ped.crosswalk_id)
                    on_a = bool(geom) and geom['sidewalk_a'] == ped.sidewalk_id
                    if geom is not None:
                        ped.sidewalk_id = geom['sidewalk_b'] if on_a else geom['sidewalk_a']
                        ped.position    = geom['t_b'] if on_a else geom['t_a']
                    ped.state = 'SIDEWALK'
                    ped.crosswalk_id = None
                    ped.cross_from = None
                    ped.cross_to = None
                    ped.cross_progress = 0.0
                    ped.cross_stall_time = 0.0
                    ped.cross_squeezing = False
                    ped.cross_retreating = False
                    ped._last_checked_crosswalk = None

            survivors.append(ped)

        despawned = len(self.pedestrians) - len(survivors)
        self.pedestrians = survivors
        for _ in range(despawned):
            self._spawn_one_pedestrian()

    def _pedestrian_speed_factor(self, vehicle):
        """
        Speed multiplier (0.0-1.0) reflecting a pedestrian at the next
        crosswalk on THIS vehicle's own lane's road (RoadNetwork.
        get_upcoming_crosswalk — same "road orientation must match" test
        used to build it, so a crossing on an unrelated street never
        affects this vehicle):
          no upcoming crosswalk, or beyond PED_VEHICLE_SLOW_DISTANCE_M -> 1.0
          a pedestrian CROSSING it   -> ramps to 0.0 approaching the line,
                                        fully stopped by PED_VEHICLE_STOP_DISTANCE_M
          a pedestrian WAITING to cross (about to step out), none crossing
                                     -> ramps from 1.0 down to
                                        PED_APPROACH_CAUTION_FACTOR (not a
                                        hard stop -- nothing is in the road
                                        yet), same span as the CROSSING ramp
          otherwise                 -> 1.0

        The WAITING case ramps (not a flat caution factor) so a vehicle
        already committed past its own stop line (e.g. a bus that committed
        through YELLOW -- see _signal_speed_factor's committed_intersection_id)
        is already slow by the time a WAITING pedestrian is actually
        released to cross (_pedestrian_can_cross, gated on this vehicle's
        own signal group going RED) instead of still at a flat 55% cruise
        right up to the line. Confirmed via stress soak: a flat caution
        factor let a committed bus close to within a few metres of the
        crosswalk at speed before the pedestrian stepped out, too late to
        stop -- the BLOCKING branch's own hard-stop distance was reached
        already overlapping the pedestrian's path.
        """
        lane = self.road_network.get_lane(vehicle.lane_id)
        if lane is None:
            return 1.0
        upcoming = self.road_network.get_upcoming_crosswalk(vehicle.lane_id, vehicle.position)
        if upcoming is None:
            return 1.0
        crosswalk_id, t = upcoming

        road = self.road_network.get_road(lane.road_id)
        if road is None:
            return 1.0
        road_length = self.road_network.get_road_length(road)
        if road_length <= 0:
            return 1.0

        # Distance from vehicle CENTER (position) to the line, minus this
        # vehicle's own half-length so "stopped" means its FRONT bumper is
        # at the line, not its center -- otherwise a bus/truck (up to 12 m)
        # stops with several metres of its own length already past the
        # line, into the crosswalk itself. Confirmed via soak trace as a
        # genuine footprint overlap: a bus queued at a red with its centre
        # a nominal 6 m back from the stop line still had its front end
        # sitting on top of a pedestrian crossing there.
        vehicle_length, _ = self._vehicle_dimensions(vehicle)
        dist_m = (t - vehicle.position) * road_length - (vehicle_length / 2.0)
        if dist_m > PED_VEHICLE_SLOW_DISTANCE_M:
            return 1.0

        blocking = False
        approaching = False
        for ped in self.pedestrians:
            if ped.crosswalk_id != crosswalk_id:
                continue
            if ped.state == 'CROSSING':
                blocking = True
                break
            if ped.state == 'WAITING':
                approaching = True

        if blocking:
            if dist_m <= PED_VEHICLE_STOP_DISTANCE_M:
                # Inside the distance it would have stopped at (the
                # pedestrian stepped out late): stopped at once, as always.
                # A braked stop was tried here in the 2026-11-16 pass and
                # withdrawn -- it let a car come to rest with its nose on the
                # band (seed 2, 50 / 25: 13.1 s standing on crosswalk_east_ew).
                return 0.0
            return self._stop_room_factor(vehicle, dist_m - PED_VEHICLE_STOP_DISTANCE_M)
        if approaching and self._pedestrian_release_imminent(crosswalk_id):
            if dist_m <= 0.0:
                # Front bumper is already at/through the line -- this
                # vehicle is physically inside the intersection box. A
                # pedestrian merely WAITING (not yet in the road; the
                # BLOCKING branch above still owns that case) does not
                # justify dawdling at a reduced speed INSIDE the box: a
                # long vehicle (bus/truck) throttled here can still be
                # sitting there, only part cleared, when the phase flips
                # and cross-traffic gets a green -- confirmed via stress
                # soak as a genuine footprint-overlap collision (bus T-
                # boned by cross traffic while still easing through at
                # PED_APPROACH_CAUTION_FACTOR speed). Clear the box instead.
                return 1.0
            if dist_m <= PED_VEHICLE_STOP_DISTANCE_M:
                return self._slow_to_factor(vehicle, PED_APPROACH_CAUTION_FACTOR,
                                            PED_HAZARD_DECEL_MPS2)
            span = PED_VEHICLE_SLOW_DISTANCE_M - PED_VEHICLE_STOP_DISTANCE_M
            ramp = (dist_m - PED_VEHICLE_STOP_DISTANCE_M) / span
            return self._slow_to_factor(
                vehicle,
                PED_APPROACH_CAUTION_FACTOR
                + (1.0 - PED_APPROACH_CAUTION_FACTOR) * max(0.0, min(1.0, ramp)),
                PED_HAZARD_DECEL_MPS2)
        return 1.0

    def _pedestrian_release_imminent(self, crosswalk_id):
        """
        Whether a pedestrian WAITING at `crosswalk_id` could actually step
        into the road soon — which is what makes approach caution
        meaningful.

        At an UNSIGNALISED crossing the answer is always yes: the
        pedestrian is waiting only for a gap, and a driver approaching a
        zebra with someone standing at the kerb genuinely should ease off.

        At a SIGNALISED crossing the pedestrian is held until this road's
        own vehicle signal goes RED (_pedestrian_can_cross). While that
        signal is GREEN the pedestrian cannot legally step out, and a real
        driver with a green light does not crawl past them — nor should
        this one. Cautioning anyway was a systematic, causeless throughput
        loss: with a crossing on nearly every approach, every vehicle
        approaching a green light behind a waiting pedestrian dropped to
        PED_APPROACH_CAUTION_FACTOR (55%), queues built behind them, and a
        measured 25-vehicle / 25-pedestrian run decayed from 8.1 m/s
        average speed to 0.34 m/s over two minutes — network-wide gridlock
        produced entirely by pedestrians who never entered the road.

        A pedestrian actually CROSSING is handled by the caller's separate
        `blocking` branch and always stops traffic, whatever the signal
        says — including the PEDESTRIAN_MAX_WAIT_S safety override, where
        someone steps out against the signal.
        """
        geom = self.road_network.crosswalk_geometry.get(crosswalk_id)
        if geom is None:
            return True
        intersection_id = geom.get('intersection_id')
        if intersection_id is None:
            return True   # unsignalised — the pedestrian may step out at any moment
        state = self.intersection_manager.get_signal_state(
            intersection_id, geom.get('direction'))
        return state != 'GREEN'

    def _pedestrian_in_lane_factor(self, vehicle, vehicle_pos, vehicle_heading):
        """
        Speed multiplier (0.0-1.0) reflecting ANY pedestrian, in any state,
        whose real world position is physically within this vehicle's own
        lane corridor and ahead of it -- independent of crosswalk_id.

        _pedestrian_speed_factor (above) only reacts to a pedestrian
        actively WAITING/CROSSING at the specific crosswalk this vehicle's
        own road owns, by design (an unrelated crossing on another street
        must never brake this vehicle). But this map's sidewalks are drawn
        as one continuous straight polyline for a road's whole length,
        crossing every perpendicular road's lane corridor along the way
        (e.g. sidewalk_aleksanterinkatu_b runs the entire length of
        Aleksanterinkatu at a constant offset, straight through the
        Keskuskatu/road_main_ns lane corridor at intersection_north). A
        SIDEWALK-state pedestrian who rolls to NOT use the crosswalk there
        (a normal, legitimate choice) just keeps walking that straight
        line -- confirmed via soak trace as a real footprint overlap: a
        truck driving straight through intersection_north hit a
        SIDEWALK-state pedestrian who was, at that exact moment, passing
        through the vehicle's own lane corridor. This is a lightweight
        backstop against exactly that: any pedestrian actually standing in
        the lane gets braked for, regardless of why.
        """
        lane = self.road_network.get_lane(vehicle.lane_id)
        if lane is None:
            return 1.0
        half_width = (getattr(lane, 'width', None) or 3.5) / 2.0
        vehicle_length, _ = self._vehicle_dimensions(vehicle)
        half_length = vehicle_length / 2.0
        cos_h, sin_h = math.cos(vehicle_heading), math.sin(vehicle_heading)

        blocking_dist = None
        # Positions come from the flat per-tick list when one exists (inside
        # update()); a direct call from a test resolves them itself. Same
        # values either way -- see the note where _ped_pos_list is built.
        ped_positions = getattr(self, '_ped_pos_list', None)
        if ped_positions is None:
            ped_positions = [(p, *self._pedestrian_world_pos(p)[0])
                             for p in self.pedestrians]
        for _ped, px, pz in ped_positions:
            dx = px - vehicle_pos[0]
            dz = pz - vehicle_pos[1]
            ahead = dx * cos_h + dz * sin_h
            # front_gap is distance from this vehicle's own FRONT bumper,
            # not its centre -- a pedestrian within [-half_length, 0) of
            # centre is already inside a stationary/long vehicle's own
            # body (e.g. a queued bus/truck whose rear half overlaps a
            # pedestrian who walked up beside/behind its midpoint), which
            # `ahead <= 0` alone would wrongly treat as "not blocking".
            front_gap = ahead - half_length
            if front_gap >= PED_VEHICLE_SLOW_DISTANCE_M or ahead <= -half_length:
                continue
            lateral = abs(-dx * sin_h + dz * cos_h)
            if lateral > half_width + PEDESTRIAN_RADIUS_M:
                continue
            front_gap = max(0.0, front_gap)
            if blocking_dist is None or front_gap < blocking_dist:
                blocking_dist = front_gap

        if blocking_dist is None:
            return 1.0
        if blocking_dist <= PED_VEHICLE_STOP_DISTANCE_M:
            return 0.0
        return self._stop_room_factor(vehicle, blocking_dist - PED_VEHICLE_STOP_DISTANCE_M)

    # ── Pedestrian hazard on the predicted path (K1) ──────────────────

    def _vehicle_path_samples(self, vehicle, lane, road, road_length, n_samples,
                              vehicle_pos, vehicle_heading, turn=None):
        """
        [(x, z, cos_h, sin_h)] at distances 0, S, 2S, ... n_samples*S
        (S = PED_HAZARD_SAMPLE_M) along the path this vehicle will actually
        drive: its active turn arc, then its lane's own offset centreline.
        Sample 0 is the vehicle's own current pose.

        Pure: evaluates the same Bezier _resolve_vehicle_pose evaluates, and
        walks the lane centreline with the same interpolation as
        polyline_point_at_fraction -- in ONE forward pass, because the
        samples are monotonic, instead of re-measuring the whole polyline
        for every point (profiled: that re-measurement, three times per
        sample for the heading, was a third of this rule's cost). Past the
        lane end it holds at the end point rather than inventing a next lane.

        `turn` (from _predicted_turn_path) continues the path past the stop
        line along the turn the vehicle WILL make there: the same Bezier
        _try_intersection_transition will build, then the outgoing lane.
        Without it the samples run straight on along the incoming lane, so
        a pedestrian on the crossing of the street being turned into was
        invisible until the commit tick (the K1 residual, measured
        2026-09-26: seed 1234, vehicle_0011 at 9.37 m/s, factor 1.0 on
        every one of the 12 ticks before the stop line although the turn
        target was already known). _pedestrian_path_conflict uses the turn
        path only for pedestrians on a crossing; see the note there.
        """
        arc = getattr(vehicle, 'turn_arc', None)
        turn_dist = turn[0] if turn is not None else None
        start = vehicle.position
        centerline = (lane.centerline if (lane.centerline and len(lane.centerline) >= 2)
                      else [road.start, road.end])
        seg_lengths = self._polyline_segments(centerline)
        total = sum(seg_lengths)

        points = [None] * (n_samples + 1)
        headings = [None] * (n_samples + 1)
        lane_walk = [False] * (n_samples + 1)
        seg_i, acc = 0, 0.0
        for k in range(1, n_samples + 1):
            if turn is not None and turn_dist is not None \
                    and k * PED_HAZARD_SAMPLE_M > turn_dist:
                points[k], headings[k] = self._predicted_turn_point(
                    turn[1], k * PED_HAZARD_SAMPLE_M - turn_dist)
                continue
            fraction = min(1.0, vk.fraction_after_travel(
                start, arc, road_length, k * PED_HAZARD_SAMPLE_M))
            if arc is not None and fraction < arc['end_t']:
                x, z, h = vk.arc_point_at_fraction(arc, fraction)
                points[k] = (x, z)
                if h is not None:
                    headings[k] = h
                continue
            lane_walk[k] = True
            if total <= 0:
                points[k] = (centerline[0][0], centerline[0][1])
                continue
            target = fraction * total
            while (seg_i < len(seg_lengths) - 1
                   and acc + seg_lengths[seg_i] < target):
                acc += seg_lengths[seg_i]
                seg_i += 1
            seg = seg_lengths[seg_i]
            local_t = 0.0 if seg <= 0 else (target - acc) / seg
            a, b = centerline[seg_i], centerline[seg_i + 1]
            points[k] = (a[0] + (b[0] - a[0]) * local_t,
                         a[1] + (b[1] - a[1]) * local_t)
            if seg > 0:
                headings[k] = math.atan2(b[1] - a[1], b[0] - a[0])

        samples = [(vehicle_pos[0], vehicle_pos[1],
                    math.cos(vehicle_heading), math.sin(vehicle_heading))]
        last = vehicle_heading
        lat_now = getattr(vehicle, 'lateral_offset', 0.0) or 0.0
        lat_to = self._lateral_target(vehicle)
        for k in range(1, n_samples + 1):
            h = headings[k] if headings[k] is not None else last
            last = h
            x, z = points[k]
            if (lat_now or lat_to) and lane_walk[k]:
                # Lane-centreline samples carry the vehicle's lateral offset,
                # blending to where it is moving over LATERAL_BLEND_M.
                off = lat_now + (lat_to - lat_now) * min(1.0, k * PED_HAZARD_SAMPLE_M / LATERAL_BLEND_M)
                x, z = x - math.sin(h) * off, z + math.cos(h) * off
            samples.append((x, z, math.cos(h), math.sin(h)))
        return samples

    def _predicted_turn_path(self, vehicle, road_length, reach_m):
        """
        (distance_to_stop_line_m, turn_geometry) when this vehicle, not yet
        on a turn arc, will reach its next junction's stop line within
        `reach_m` and TURN there; else None (no junction in reach, or the
        movement is straight on -- whose path is the incoming lane itself).

        The movement is _select_outgoing_lane's -- the pure function
        _try_intersection_transition calls at the stop line, so this is the
        turn the vehicle will actually make, not a guess. Geometry is cached
        per (vehicle, lane, junction): it depends only on fixed ids and map
        geometry.
        """
        if getattr(vehicle, 'turn_arc', None) is not None:
            return None
        upcoming = self.road_network.get_upcoming_stop(vehicle.lane_id, vehicle.position)
        if upcoming is None:
            return None
        intersection_id, stop_t = upcoming
        dist_m = (stop_t - vehicle.position) * road_length
        if dist_m > reach_m:
            return None
        cache = self.__dict__.setdefault('_predicted_turn_cache', {})
        # The mission state is part of the key because it is part of the
        # ANSWER: an emergency vehicle's movement is steered towards its
        # target while RESPONDING and reverts to the ordinary hash once it is
        # AT_SCENE (which is how it drives away again and clears). Without it
        # in the key, a cached geometry from before that flip would be served
        # afterwards. Harmless in itself -- the turn pass is additive to the
        # straight one, so a stale turn can only add caution -- but it would
        # make this projection disagree with the transition it claims to
        # predict, which is the one property it has to keep.
        mission = self.emergency_missions.get(vehicle.id)
        # The AI route preference is part of the key: a movement chosen by a
        # locked preference must never be served from a prediction cached
        # before the lock (the _entry_path_poses class of bug).
        ai_pref = self.ai_route_preferences.get((vehicle.id, intersection_id))
        key = (vehicle.id, vehicle.lane_id, intersection_id,
               mission.state if mission is not None else None,
               ai_pref["to_lane"] if ai_pref else None)
        if key in cache:
            geom = cache[key]
        else:
            geom = self._build_predicted_turn(vehicle, intersection_id, stop_t)
            if len(cache) > 20000:
                cache.clear()
            cache[key] = geom
        if geom is None:
            return None
        return max(0.0, dist_m), geom

    def _build_predicted_turn(self, vehicle, intersection_id, stop_t):
        """
        The turn _try_intersection_transition would commit for `vehicle` at
        `intersection_id`, as geometry: the Bezier it builds (same start,
        control points and end) and the outgoing lane. None for a straight
        movement or anything the transition itself would not build.

        Kinematics follow the transition exactly: at the stop line the
        vehicle's fraction jumps to the junction's position on the new lane
        plus MIN_POST_TURN_ADVANCE_M, the arc runs from there to
        TURN_ARC_DISTANCE_M past the junction, and lane distance maps
        linearly onto the arc parameter -- which is how the committed
        vehicle's pose really moves along it.
        """
        rn = self.road_network
        intersection = rn.get_intersection(intersection_id)
        old_lane = rn.get_lane(vehicle.lane_id)
        if intersection is None or old_lane is None:
            return None
        out_id = self._select_outgoing_lane(intersection, vehicle.lane_id, vehicle.id)
        if out_id is None or out_id == vehicle.lane_id:
            return None
        new_lane = rn.get_lane(out_id)
        old_road = rn.get_road(old_lane.road_id)
        new_road = rn.get_road(new_lane.road_id) if new_lane else None
        new_len = rn.get_road_length(new_road) if new_road else 0.0
        if new_lane is None or old_road is None or new_len <= 0:
            return None
        new_base_t = rn.lane_frame_t(new_lane, new_road, intersection.position)
        start_frac = min(max(new_base_t + MIN_POST_TURN_ADVANCE_M / new_len, 0.0), 0.999)
        end_frac = min(new_base_t + TURN_ARC_DISTANCE_M / new_len, 0.99)
        in_dir = self._lane_direction_vector(old_lane)
        out_dir = self._lane_direction_vector(new_lane)
        arc = None
        if end_frac > start_frac and in_dir is not None and out_dir is not None:
            start_world = self._lane_world_pos(old_lane, old_road, stop_t)
            end_world = self._lane_world_pos(new_lane, new_road, end_frac)
            h_in, h_out = vk.turn_handles(start_world, in_dir, end_world, out_dir,
                                          TURN_ARC_DISTANCE_M * 0.5)
            arc = ((start_world[0], start_world[1]),
                   (start_world[0] + in_dir[0] * h_in, start_world[1] + in_dir[1] * h_in),
                   (end_world[0] - out_dir[0] * h_out, end_world[1] - out_dir[1] * h_out),
                   (end_world[0], end_world[1]))
        out_heading = (math.atan2(out_dir[1], out_dir[0]) if out_dir is not None else None)
        geom = {"lane": new_lane, "road": new_road, "len": new_len,
                "start_frac": start_frac, "end_frac": end_frac, "arc": arc,
                "out_heading": out_heading, "extra_reach_m": 0.0,
                "turn": (self._turn_direction(in_dir, out_dir)
                         if in_dir is not None and out_dir is not None else None)}
        if arc is not None:
            # Arc-length table: a committed vehicle drives the arc at its own
            # speed (vk.arc_rate_scale), so `beyond_stop_m` metres of travel
            # are `beyond_stop_m` metres along the curve.
            geom["lut"] = vk.bezier_lut(*arc)
            geom["arc_len"] = geom["lut"][-1]
            geom["v_turn"] = self._arc_turn_speed(
                vehicle, {"s": arc[0], "c1": arc[1], "c2": arc[2], "e": arc[3]})
            # How much further the pose can be, in the world, than the lane
            # distance says: the arc is longer than the lane span it is
            # driven over. Widens the pedestrian broad phase by exactly that.
            geo, prev = 0.0, arc[0]
            for i in range(1, 21):
                pt = self._predicted_turn_point(geom, (end_frac - start_frac) * new_len * i / 20.0)[0]
                geo += math.hypot(pt[0] - prev[0], pt[1] - prev[1])
                prev = pt
            geom["extra_reach_m"] = max(0.0, geo - (end_frac - start_frac) * new_len)
        return geom

    def _predicted_turn_point(self, geom, beyond_stop_m):
        """((x, z), heading) `beyond_stop_m` lane metres past the stop line
        along a predicted turn (see _build_predicted_turn)."""
        arc = geom["arc"]
        arc_len = geom.get("arc_len")
        if arc is not None and arc_len:
            # Distance driven past the stop line is distance along the curve
            # (see _build_predicted_turn), then along the outgoing lane.
            if beyond_stop_m < arc_len:
                t = vk.bezier_t_at_length(geom["lut"], beyond_stop_m)
                x, z, h = vk.bezier_point(arc[0], arc[1], arc[2], arc[3], t)
                return (x, z), (h if h is not None else geom["out_heading"])
            frac = geom["end_frac"] + (beyond_stop_m - arc_len) / geom["len"]
        else:
            frac = geom["start_frac"] + beyond_stop_m / geom["len"]
        pos = self._lane_world_pos(geom["lane"], geom["road"], min(frac, 1.0))
        return (pos[0], pos[1]), geom["out_heading"]

    def _polyline_segments(self, points):
        """Segment lengths of a polyline, memoised per polyline object (map
        geometry is immutable once loaded)."""
        cache = self.__dict__.setdefault('_polyline_segment_cache', {})
        key = id(points)
        hit = cache.get(key)
        if hit is not None and hit[0] is points:
            return hit[1]
        segs = [math.hypot(points[i][0] - points[i - 1][0],
                           points[i][1] - points[i - 1][1])
                for i in range(1, len(points))]
        cache[key] = (points, segs)
        return segs

    def _pedestrian_trajectory(self, ped, position):
        """
        Where this pedestrian will be over the hazard horizon, as a list of
        world points at PED_TRAJ_STEP_S intervals (index 0 = now), or None
        for a pedestrian standing still (WAITING).

        Follows the engine's OWN walking rules rather than a straight line
        along the current heading:

          CROSSING  along the crossing segment, holding at the far kerb;
          SIDEWALK  along the footway polyline in its walking direction,
                    holding where _update_pedestrians would stop it -- at
                    the kerb of a crossing it has chosen (approach_kerb_t),
                    at the end of the footway, and at the edge of a
                    carriageway stretch the footway rule will not let it
                    step into (_sidewalk_step_blocked from outside: it
                    turns round there instead).

        The straight-line version predicted footway pedestrians walking into
        mid-block carriageway they are never allowed to enter, and stopped
        traffic for them: measured 70 v / 40 p, 620 s, seed 7, hard
        over-yields 470 -> 821 against the pre-change engine. Memoised per
        tick: every vehicle near a pedestrian asks for the same trajectory.
        """
        cache = self._ped_traj_cache
        key = id(ped)
        hit = cache.get(key)
        if hit is not None and hit[0] == self.tick:
            return hit[1]

        n = int(round(PED_HAZARD_HORIZON_S / PED_TRAJ_STEP_S))
        traj = None
        if ped.state == 'CROSSING' and ped.cross_from and ped.cross_to:
            fx, fz = ped.cross_from
            tx, tz = ped.cross_to
            seg = math.hypot(tx - fx, tz - fz)
            if seg > 1e-9:
                rate = self._wx_pedestrian_cross_speed_mps() / seg
                traj = []
                for k in range(n + 1):
                    u = max(0.0, min(1.0, ped.cross_progress + rate * k * PED_TRAJ_STEP_S))
                    traj.append((fx + (tx - fx) * u, fz + (tz - fz) * u))
        elif ped.state == 'SIDEWALK':
            sw = self.road_network.get_sidewalk(ped.sidewalk_id)
            geom = (sw or {}).get('geometry') or []
            length = polyline_length(geom) if len(geom) >= 2 else 0.0
            if length > 0:
                step = self._wx_pedestrian_walk_speed_mps() * PED_TRAJ_STEP_S / length
                step *= 1 if ped.walk_dir >= 0 else -1
                kerb = ped.approach_kerb_t
                fraction = ped.position
                traj = [(position[0], position[1])]
                held = False
                for _k in range(n):
                    if not held:
                        nxt = max(0.0, min(1.0, fraction + step))
                        if kerb is not None and (nxt - kerb) * step > 0 \
                                and (fraction - kerb) * step <= 0:
                            nxt, held = kerb, True
                        elif (self._sidewalk_step_blocked(ped.sidewalk_id, nxt)
                              and not self._sidewalk_step_blocked(ped.sidewalk_id, fraction)):
                            held = True        # turns round at this kerb
                            nxt = fraction
                        if nxt in (0.0, 1.0):
                            held = True
                        fraction = nxt
                    p = polyline_point_at_fraction(geom, fraction)
                    traj.append((p[0], p[1]))
        cache[key] = (self.tick, traj)
        return traj

    @staticmethod
    def _speed_to_stop_within(distance_m, decel_mps2, reaction_s):
        """
        Highest speed (m/s) from which reaction + braking fits inside
        `distance_m`:  v*tr + v^2 / (2a) = d.  Zero for d <= 0.
        """
        if distance_m <= 0.0:
            return 0.0
        return decel_mps2 * (-reaction_s + math.sqrt(
            reaction_s * reaction_s + 2.0 * distance_m / decel_mps2))

    def _pedestrian_path_conflict(self, vehicle, vehicle_pos, vehicle_heading,
                                  decel=PED_HAZARD_DECEL_MPS2,
                                  buffer_m=PED_HAZARD_STOP_BUFFER_M):
        """
        The nearest pedestrian conflict on this vehicle's predicted path, as
        (conflict_distance_m, ped, free_speed_mps), or (None, None,
        free_speed_mps) when the path is clear.

        conflict_distance_m is how far the vehicle can travel along its
        path before its footprint comes within PED_HAZARD_MARGIN_M of the
        pedestrian (the last clear sample, so it errs short).

        Three hypotheses per pedestrian, and a conflict under ANY of them
        counts:
          * standing still where it is now (covers someone standing in the
            road, and someone who stops);
          * walking on along its own trajectory (_pedestrian_trajectory:
            the engine's own footway and crossing rules), time-aligned with
            this vehicle at its FREE speed -- the detector's question, "would
            I reach them if I carried on normally?", which keeps a conflict
            visible while it is being yielded to;
          * the same, time-aligned at the vehicle's CURRENT speed -- a
            vehicle already slowed by something else arrives later, when a
            walking pedestrian may be further into its path;
          * the same, time-aligned with the vehicle ACCELERATING from its
            current speed (VEHICLE_MAX_ACCEL_MPS2, capped at free speed) --
            the trajectory it would really drive if released now. Without
            it a stopped vehicle has no slow projection at all: measured on
            the realism scenario, an ambulance stopped 3 m from a pedestrian
            walking into its lane saw no conflict at 0 m/s (free speed has
            it past before the pedestrian arrives), released, crept
            forward, re-detected the conflict and stopped again -- four
            stops in 0.8 s.

        Under the STANDING hypothesis a sample only counts if moving there
        CLOSES on the pedestrian compared with staying put (by
        PED_HAZARD_CLOSING_EPS_M). Without
        that, a pedestrian standing just beside the path -- on a footway
        alongside the lane, or next to a queued car -- is inside the margin
        at every sample, including where the vehicle already is, and would
        hold it forever although driving on never brings the two closer.
        Someone in front of the bumper is still caught: every step forward
        reduces the gap.
        """
        lane = self.road_network.get_lane(vehicle.lane_id)
        road = self.road_network.get_road(lane.road_id) if lane else None
        road_length = self.road_network.get_road_length(road) if road else 0.0
        if lane is None or road is None or road_length <= 0 or not self.pedestrians:
            return None, None, 0.0

        free_mps = (abs(vehicle.base_speed) * road_length
                    * self.weather.desired_speed_factor)
        current_mps = abs(self._vehicle_speed_mps(vehicle))
        length, width = self._vehicle_dimensions(vehicle)
        half_l, half_w = length / 2.0, width / 2.0
        half_diag = math.hypot(half_l, half_w)

        # Lookahead: as far as this policy could ever need to react -- the
        # stopping envelope at the faster of free and current speed plus
        # the buffer and two samples of slack -- and never beyond what the
        # horizon covers. A conflict further out than that cannot change
        # this tick's speed cap, and projecting it was the largest single
        # cost of the rule (profiled at 120 v / 60 p).
        v_top = max(free_mps, current_mps)
        stopping = (v_top * PED_HAZARD_REACTION_S
                    + v_top * v_top / (2.0 * decel)) * self.weather.signal_approach_factor
        lookahead = min(v_top * PED_HAZARD_HORIZON_S,
                        stopping + buffer_m + 2.0 * PED_HAZARD_SAMPLE_M)
        lookahead = max(PED_HAZARD_MIN_LOOKAHEAD_M, lookahead)
        n_samples = int(math.ceil(lookahead / PED_HAZARD_SAMPLE_M))

        walk_reach = 2.0 * PED_HAZARD_HORIZON_S
        margin = PED_HAZARD_MARGIN_M + PEDESTRIAN_RADIUS_M
        broad = lookahead + half_diag + walk_reach + margin
        # The turn this vehicle will make at a stop line inside the
        # lookahead (see _vehicle_path_samples / _predicted_turn_path).
        turn = self._predicted_turn_path(vehicle, road_length, n_samples * PED_HAZARD_SAMPLE_M)
        if turn is not None:
            broad += turn[1]["extra_reach_m"]
        broad_sq = broad * broad

        candidates = []
        ped_cache = getattr(self, '_hazard_ped_cache', None)
        for ped in self.pedestrians:
            entry = ped_cache.get(id(ped)) if ped_cache is not None else None
            if entry is None:
                entry = [self._pedestrian_world_pos(ped)[0], None]
                if ped_cache is not None:
                    ped_cache[id(ped)] = entry
            ped_pos = entry[0]
            dx = ped_pos[0] - vehicle_pos[0]
            dz = ped_pos[1] - vehicle_pos[1]
            if dx * dx + dz * dz > broad_sq:
                continue
            if entry[1] is None:
                entry[1] = self._pedestrian_trajectory(ped, ped_pos)
            candidates.append((ped, ped_pos, entry[1]))
        if not candidates:
            return None, None, free_mps

        samples = self._vehicle_path_samples(vehicle, lane, road, road_length,
                                             n_samples, vehicle_pos, vehicle_heading)
        # The predicted turn is checked ONLY against pedestrians who are ON
        # a crossing -- the audited K1 residual (a car committing a turn
        # into a street whose crossing has someone on it). Everything else
        # keeps the accepted straight-on projection unchanged. Measured
        # (2026-09-26): projecting the turn against every pedestrian also
        # anticipated footway walkers at junction corners, raised soft
        # over-yields 11 360 -> 18 549 in 300 s (seed 1234) with 5 024 of
        # them not confirmed by the detector's own conflict model on the
        # true route, and shifted turning traffic enough to reach latent
        # junction interlocks (seed 7: 237 s; seed 2024: 431 s).
        passes = [(samples, candidates)]
        if turn is not None:
            crossing = [c for c in candidates if c[0].state == 'CROSSING']
            if crossing:
                passes.append((self._vehicle_path_samples(
                    vehicle, lane, road, road_length, n_samples,
                    vehicle_pos, vehicle_heading, turn=turn), crossing))

        def gap(px, pz, sample):
            # _point_rect_gap with the pose's cos/sin precomputed, minus the
            # pedestrian's body radius.
            sx, sz, c, s = sample
            dx, dz = px - sx, pz - sz
            f = abs(dx * c + dz * s) - half_l
            l = abs(-dx * s + dz * c) - half_w
            if f <= 0.0 and l <= 0.0:
                return -PEDESTRIAN_RADIUS_M
            return math.hypot(max(f, 0.0), max(l, 0.0)) - PEDESTRIAN_RADIUS_M

        align_speeds = sorted({sp for sp in (free_mps, current_mps) if sp > 0.05})
        accel = VEHICLE_MAX_ACCEL_MPS2
        v0 = min(current_mps, free_mps)
        d_acc = ((free_mps * free_mps - v0 * v0) / (2.0 * accel)
                 if free_mps > v0 + 1e-9 else 0.0)

        def resume_time(distance):
            # Time to cover `distance` accelerating from current speed at
            # VEHICLE_MAX_ACCEL_MPS2, then cruising at free speed.
            if free_mps <= v0 + 1e-9:
                return distance / max(v0, 1e-9)
            if distance <= d_acc:
                return (-v0 + math.sqrt(v0 * v0 + 2.0 * accel * distance)) / accel
            return (free_mps - v0) / accel + (distance - d_acc) / free_mps

        # Arrival times per sample, shared by every pedestrian.
        times = []
        for i in range(n_samples + 1):
            d_i = i * PED_HAZARD_SAMPLE_M
            ts = [d_i / sp for sp in align_speeds]
            if free_mps > 0.05:
                ts.append(resume_time(d_i))
            times.append([t for t in ts if t <= PED_HAZARD_HORIZON_S])

        near_sq = (half_diag + margin) ** 2
        best = None   # (distance, ped)
        last_k = int(round(PED_HAZARD_HORIZON_S / PED_TRAJ_STEP_S))
        for samples, pass_candidates in passes:
            for ped, p0, traj in pass_candidates:
                travel = 0.0
                if traj:
                    travel = max(math.hypot(px - p0[0], pz - p0[1]) for px, pz in traj)
                moving = travel > 1e-6
                reach = half_diag + margin + travel
                reach_sq = reach * reach
                # Cheap reject: no sample centre within reach of the pedestrian.
                if not any((p0[0] - smp[0]) ** 2 + (p0[1] - smp[1]) ** 2 <= reach_sq
                           for smp in samples):
                    continue
                here_gap = gap(p0[0], p0[1], samples[0])
                for i in range(1, n_samples + 1):
                    d_i = i * PED_HAZARD_SAMPLE_M
                    if best is not None and d_i - PED_HAZARD_SAMPLE_M >= best[0]:
                        break
                    smp = samples[i]
                    hit = False
                    if (p0[0] - smp[0]) ** 2 + (p0[1] - smp[1]) ** 2 <= near_sq:
                        g = gap(p0[0], p0[1], smp)
                        if g <= PED_HAZARD_MARGIN_M and g < here_gap - PED_HAZARD_CLOSING_EPS_M:
                            hit = True
                    if not hit and moving:
                        for t in times[i]:
                            q = t / PED_TRAJ_STEP_S
                            k = min(int(q), last_k)
                            f = 0.0 if k >= last_k else q - k
                            ax, az = traj[k]
                            bx, bz = traj[min(k + 1, last_k)]
                            px, pz = ax + (bx - ax) * f, az + (bz - az) * f
                            if (px - smp[0]) ** 2 + (pz - smp[1]) ** 2 > near_sq:
                                continue
                            # No closing test for a WALKING pedestrian: someone
                            # walking into the vehicle's flank closes whether or
                            # not it moves, and driving on sweeps the rest of
                            # the body through where they will be. Measured on
                            # the realism scenario (vehicle_0015 creeping off a
                            # zebra band at 0.9 m/s, ped_0004 walking straight
                            # at its side from 2.1 m): with the closing test
                            # applied here too, every rule read 1.0 for two
                            # ticks and the detector scored two under-yields.
                            if gap(px, pz, smp) <= PED_HAZARD_MARGIN_M:
                                hit = True
                                break
                    if hit:
                        distance = d_i - PED_HAZARD_SAMPLE_M
                        if best is None or distance < best[0]:
                            best = (distance, ped)
                        break
        if best is None:
            return None, None, free_mps
        return best[0], best[1], free_mps

    def _hazard_factor_from_conflict(self, conflict_m, free_mps, decel, buffer_m):
        """Speed factor that lets the vehicle stop `buffer_m` short of the conflict."""
        if conflict_m is None or free_mps <= 1e-9:
            return 1.0
        available = (conflict_m - buffer_m) / self.weather.signal_approach_factor
        if available <= 0.05:          # 5 cm: at rest, not an endless creep
            return 0.0
        allowed = self._speed_to_stop_within(available, decel, PED_HAZARD_REACTION_S)
        factor = max(0.0, min(1.0, allowed / free_mps))
        return 0.0 if factor <= CLEARANCE_STOP_EPSILON else factor

    def _pedestrian_hazard_factor(self, vehicle, vehicle_pos, vehicle_heading,
                                  decel=PED_HAZARD_DECEL_MPS2,
                                  buffer_m=PED_HAZARD_STOP_BUFFER_M):
        """
        Speed multiplier (0.0-1.0) for a pedestrian on this vehicle's
        PREDICTED path -- in any state, crosswalk or not. See
        PED_HAZARD_HORIZON_S for why this rule exists.

        Records the hazard on self._ped_hazards[vehicle.id] (kind,
        pedestrian, distance, factor) whenever a conflict is predicted,
        whether or not it is yet binding, so /api/state, the event ledger
        and the tests can all see what the vehicle is reacting to.

        The speed cap is a stopping envelope, not a distance ramp: the
        vehicle keeps its speed while it could still stop comfortably
        (PED_HAZARD_DECEL_MPS2) short of the conflict, then follows the
        envelope down, coming to rest PED_HAZARD_STOP_BUFFER_M short. It
        is re-evaluated every tick, so the moment the pedestrian leaves the
        predicted path the factor returns to 1.0 and the vehicle resumes
        (acceleration-limited, as every resume is).
        """
        conflict_m, ped, free_mps = self._pedestrian_path_conflict(
            vehicle, vehicle_pos, vehicle_heading, decel=decel, buffer_m=buffer_m)
        if ped is None:
            self._ped_hazards.pop(vehicle.id, None)
            return 1.0
        factor = self._hazard_factor_from_conflict(conflict_m, free_mps, decel, buffer_m)
        self._ped_hazards[vehicle.id] = {
            "kind": (PED_HAZARD_CROSSING if ped.state == 'CROSSING'
                     else PED_HAZARD_CARRIAGEWAY),
            "pedestrian_id": ped.id,
            "pedestrian_state": ped.state,
            "conflict_distance_m": round(conflict_m, 2),
            "factor": round(factor, 4),
        }
        return factor

    def _emergency_pedestrian_factor(self, vehicle, vehicle_pos, vehicle_heading):
        """
        Pedestrian response for an EMERGENCY vehicle, replacing the
        ordinary crosswalk ramp and in-lane ramp (which slow from 25 m and
        stop 6 m short for anyone at or on the crossing ahead).

        Same predicted-path geometry as _pedestrian_hazard_factor, so an
        emergency vehicle still never drives into anyone whose path it will
        cross -- but a different policy:

          no predicted conflict      -> 1.0: keep emergency priority. A
                                        pedestrian waiting at a kerb, or on
                                        a crossing but clear of the path,
                                        does not slow it.
          conflict, still stoppable  -> 1.0 until braking at the physical
                                        limit (EMERGENCY_PED_DECEL_MPS2,
                                        the engine's own braking model)
                                        would no longer stop short; then
                                        follow that envelope down.
          pedestrian on the immediate
          path                       -> 0.0, stopped
                                        EMERGENCY_PED_STOP_BUFFER_M short.

        Resumes the tick the path clears -- nothing here latches.
        """
        return self._pedestrian_hazard_factor(
            vehicle, vehicle_pos, vehicle_heading,
            decel=EMERGENCY_PED_DECEL_MPS2,
            buffer_m=EMERGENCY_PED_STOP_BUFFER_M)

    def _pedestrian_yield_recovery_factor(self, vehicle, vehicle_pos, vehicle_heading, base_factor, dt):
        """
        Stall-recovery ramp for the combined pedestrian-yield hard stop
        (base_factor = min(_pedestrian_speed_factor, _pedestrian_in_lane_factor)).
        See VEHICLE_PEDESTRIAN_STALL_S for the full rationale: both of
        those are sized for a vehicle that's still MOVING and needs real
        stopping distance, so at sustained high pedestrian density they
        can hold an already-fully-stopped vehicle at a hard 0.0 nearly
        continuously -- gridlocking it, and everything queued behind it,
        indefinitely.

        Completely inert for any ordinary yield: base_factor > 0.0 resets
        the stall timer immediately, and even at 0.0 nothing changes for
        the first VEHICLE_PEDESTRIAN_STALL_S seconds. Only past that does
        this substitute a slow VEHICLE_PEDESTRIAN_CREEP_FACTOR creep --
        and only once real-footprint clearance (_point_rect_gap, the same
        math _update_collision_metrics uses for the actual collision
        test) to EVERY pedestrian, in any state, is re-confirmed at
        VEHICLE_PEDESTRIAN_CREEP_GAP_M this same tick. That distance is
        far larger than one tick's worth of closing distance even for a
        pedestrian walking straight at a creeping vehicle (both moving at
        their slow, real speeds, dt = a fraction of a second), so a
        pedestrian actually approaching is detected and this drops back
        to a hard 0.0 long before any real collision risk -- it never
        removes the check, only shrinks its margin once persistently
        stalled, and only down to a bound still far above the real
        collision boundary (PEDESTRIAN_RADIUS_M).
        """
        if base_factor > 0.0:
            vehicle.pedestrian_stall_time = 0.0
            return base_factor
        vehicle.pedestrian_stall_time += dt
        if vehicle.pedestrian_stall_time < VEHICLE_PEDESTRIAN_STALL_S:
            return 0.0
        length, width = self._vehicle_dimensions(vehicle)
        for ped in self.pedestrians:
            ped_pos, _ped_heading = self._pedestrian_world_pos(ped)
            gap = self._point_rect_gap(ped_pos, vehicle_pos, vehicle_heading, length, width)

            # A pedestrian actually crossing the road gets a wide berth
            # wherever it is -- see VEHICLE_CROSSING_PEDESTRIAN_CREEP_GAP_M.
            if (ped.state == 'CROSSING'
                    and gap <= VEHICLE_CROSSING_PEDESTRIAN_CREEP_GAP_M):
                return 0.0

            # Anything this close stops the creep, wherever it is.
            #
            # A position-aware version of this was tried -- allowing the
            # creep for a pedestrian standing abeam or behind, on the
            # reasoning that moving forward only increases that distance.
            # It let a vehicle roll past somebody near its front corner
            # and produced real vehicle/pedestrian contacts on the live
            # server (3 in 45 s), because the pedestrian is moving too and
            # the check is made against its pre-tick position. The
            # standoff it was meant to break is now resolved from the
            # pedestrian's side instead, where the movement is slow enough
            # to be predicted safely (see the carriageway-escape logic in
            # _update_pedestrians).
            if gap <= VEHICLE_PEDESTRIAN_CREEP_GAP_M:
                return 0.0
        return VEHICLE_PEDESTRIAN_CREEP_FACTOR

    @staticmethod
    def _rect_corners(center, heading, length, width):
        """Four corners (perimeter order) of an oriented rectangle footprint
        centred at `center`, pointing `heading` radians, `length` long in
        that direction and `width` across it."""
        hl, hw = length / 2.0, width / 2.0
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        fx, fz = cos_h, sin_h      # forward axis
        lx, lz = -sin_h, cos_h     # lateral axis
        cx, cz = center
        return [
            (cx + fx * hl + lx * hw, cz + fz * hl + lz * hw),
            (cx + fx * hl - lx * hw, cz + fz * hl - lz * hw),
            (cx - fx * hl - lx * hw, cz - fz * hl - lz * hw),
            (cx - fx * hl + lx * hw, cz - fz * hl + lz * hw),
        ]

    @staticmethod
    def _point_seg_dist(p, a, b):
        """Shortest distance from point `p` to segment a->b."""
        px, pz = p
        ax, az = a
        bx, bz = b
        dx, dz = bx - ax, bz - az
        seg_len2 = dx * dx + dz * dz
        if seg_len2 <= 1e-12:
            return math.hypot(px - ax, pz - az)
        t = max(0.0, min(1.0, ((px - ax) * dx + (pz - az) * dz) / seg_len2))
        projx, projz = ax + dx * t, az + dz * t
        return math.hypot(px - projx, pz - projz)

    @staticmethod
    def _rects_overlap(center_a, heading_a, len_a, wid_a, center_b, heading_b, len_b, wid_b):
        """Separating-Axis-Theorem test: True if the two oriented rectangle
        footprints touch or overlap (the 2 unique face-normal axes of each
        rectangle are sufficient/exact for OBB-vs-OBB in 2D)."""
        dx = center_b[0] - center_a[0]
        dz = center_b[1] - center_a[1]
        fa = (math.cos(heading_a), math.sin(heading_a))
        la = (-fa[1], fa[0])
        fb = (math.cos(heading_b), math.sin(heading_b))
        lb = (-fb[1], fb[0])
        half_a = (len_a / 2.0, wid_a / 2.0)
        half_b = (len_b / 2.0, wid_b / 2.0)
        for ax in (fa, la, fb, lb):
            center_proj = abs(dx * ax[0] + dz * ax[1])
            ra = abs(fa[0] * ax[0] + fa[1] * ax[1]) * half_a[0] + abs(la[0] * ax[0] + la[1] * ax[1]) * half_a[1]
            rb = abs(fb[0] * ax[0] + fb[1] * ax[1]) * half_b[0] + abs(lb[0] * ax[0] + lb[1] * ax[1]) * half_b[1]
            if center_proj > ra + rb:
                return False  # a separating axis exists -> footprints clear
        return True

    def _rect_rect_gap(self, center_a, heading_a, len_a, wid_a,
                       center_b, heading_b, len_b, wid_b) -> float:
        """
        Clearance (m) between two vehicles' actual oriented footprints —
        0.0 if they touch/overlap, otherwise the true minimum distance
        between their edges. For two disjoint convex polygons the closest
        pair of points is always a vertex-to-edge (or degenerate
        vertex-to-vertex) pair, so checking every corner of one rectangle
        against every edge of the other (both directions) is exact, not
        an approximation — unlike a single-axis SAT gap, which only gives
        a true distance when the rectangles happen to be separated along
        one axis-aligned direction (e.g. straight following or straight
        opposite-lane passing) and otherwise *underestimates* the real
        gap for diagonal approaches such as two vehicles turning toward
        the same corner — exactly the case this map's turn-arc/T-junction
        false positives came from.
        """
        if self._rects_overlap(center_a, heading_a, len_a, wid_a, center_b, heading_b, len_b, wid_b):
            return 0.0
        corners_a = self._rect_corners(center_a, heading_a, len_a, wid_a)
        corners_b = self._rect_corners(center_b, heading_b, len_b, wid_b)
        best = float("inf")
        for i in range(4):
            a1, a2 = corners_a[i], corners_a[(i + 1) % 4]
            for p in corners_b:
                d = self._point_seg_dist(p, a1, a2)
                if d < best:
                    best = d
            b1, b2 = corners_b[i], corners_b[(i + 1) % 4]
            for p in corners_a:
                d = self._point_seg_dist(p, b1, b2)
                if d < best:
                    best = d
        return best

    @staticmethod
    def _point_in_rect(point, center, heading, length, width):
        dx, dz = point[0] - center[0], point[1] - center[1]
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        local_f = dx * cos_h + dz * sin_h
        local_l = -dx * sin_h + dz * cos_h
        return abs(local_f) <= length / 2.0 and abs(local_l) <= width / 2.0

    @staticmethod
    def _point_rect_gap(point, center, heading, length, width) -> float:
        """Clearance (m) from a point to an oriented rectangle footprint —
        0.0 if the point is inside it.

        Closed form in the rectangle's own frame: rotate the point into
        local coordinates, and the nearest point of an axis-aligned box is
        the per-axis clamp, so the gap is hypot of the two per-axis
        overshoots (both zero, hence 0.0, when the point is inside).

        This replaces building four corners and taking four point-to-
        segment distances, which computed the same number roughly ten times
        more expensively. It is the hottest geometric primitive in the
        engine — every pedestrian-yield, crossing-escape and collision check
        goes through it, ~1.9 million calls per 1200 ticks at 70 vehicles —
        and the two forms were verified to agree to 1e-12 over a randomised
        sweep of positions, headings and box sizes (including the
        degenerate zero-size box used for pedestrians, where this correctly
        reduces to plain point-to-point distance).
        """
        dx = point[0] - center[0]
        dz = point[1] - center[1]
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        local_f = abs(dx * cos_h + dz * sin_h) - length / 2.0
        local_l = abs(-dx * sin_h + dz * cos_h) - width / 2.0
        if local_f <= 0.0 and local_l <= 0.0:
            return 0.0
        return math.hypot(max(local_f, 0.0), max(local_l, 0.0))

    def _vehicle_dimensions(self, vehicle) -> tuple[float, float]:
        vehicle_type = getattr(vehicle, 'type', None)
        if not isinstance(vehicle_type, str):
            vehicle_type = 'car'
        return VEHICLE_DIMENSIONS_M.get(vehicle_type, DEFAULT_VEHICLE_DIMENSIONS_M)

    def _update_collision_metrics(self):
        """
        Footprint-based collision/near-miss detection across every vehicle
        and pedestrian pair this tick (pedestrian-pedestrian pairs are not
        traffic safety events and are skipped). Debounced via
        self._pair_severity so a pair sitting close for many consecutive
        ticks (e.g. queued vehicles, or a vehicle correctly stopped at a
        crosswalk) counts as one episode, not one event per tick.

        Vehicles are oriented rectangles (real length/width by type, real
        heading including mid-turn-arc heading — see _resolve_vehicle_pose)
        and pedestrians are small circles (PEDESTRIAN_RADIUS_M), so the gap
        measured is real shoulder-to-shoulder/bumper-to-bumper clearance,
        not a centre-to-centre circle (see COLLISION_GAP_M/NEAR_MISS_GAP_M
        docstring for why the old flat circle produced systemic false
        positives on this map).

        Performance: a cheap centre-distance lower bound (using each
        entity's half-diagonal/radius "reach") skips the exact footprint
        math for the large majority of pairs that are obviously nowhere
        near each other — safe because reach is always >= the entity's
        true extent in any direction, so `quick_gap` never overstates the
        real clearance.
        """
        entities = []  # (key, pos, heading, length, width, reach)
        for v in self.vehicles:
            pos, heading = self._resolve_vehicle_pose(v)
            if not pos:
                continue
            length, width = self._vehicle_dimensions(v)
            reach = math.hypot(length / 2.0, width / 2.0)
            entities.append((('V', v.id), pos, heading, length, width, reach))
        for p in self.pedestrians:
            pos, heading = self._pedestrian_world_pos(p)
            entities.append((('P', p.id), pos, heading, 0.0, 0.0, PEDESTRIAN_RADIUS_M))

        current_pairs = set()
        min_sep = self.min_separation_observed

        for i in range(len(entities)):
            ka, pa, ha, la, wa, reach_a = entities[i]
            for j in range(i + 1, len(entities)):
                kb, pb, hb, lb, wb, reach_b = entities[j]
                if ka[0] == 'P' and kb[0] == 'P':
                    continue  # pedestrian-pedestrian

                center_dist = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
                quick_gap = center_dist - reach_a - reach_b
                if quick_gap > NEAR_MISS_GAP_M:
                    continue  # provably clear; reach is an upper bound on extent

                if ka[0] == 'V' and kb[0] == 'V':
                    gap = self._rect_rect_gap(pa, ha, la, wa, pb, hb, lb, wb)
                elif ka[0] == 'V':
                    gap = self._point_rect_gap(pb, pa, ha, la, wa) - reach_b
                else:
                    gap = self._point_rect_gap(pa, pb, hb, lb, wb) - reach_a
                gap = max(0.0, gap)

                if min_sep is None or gap < min_sep:
                    min_sep = gap
                if gap > NEAR_MISS_GAP_M:
                    continue

                pair_key = (ka, kb)
                current_pairs.add(pair_key)
                severity = 'collision' if gap <= COLLISION_GAP_M else 'near_miss'
                prev = self._pair_severity.get(pair_key)
                if severity == 'collision' and prev != 'collision':
                    self.collision_count += 1
                    # Reported separately as well: a vehicle/vehicle
                    # collision and a vehicle/pedestrian collision are
                    # different failures with different fixes, and the
                    # acceptance criteria name them individually.
                    if ka[0] == 'V' and kb[0] == 'V':
                        self.collision_count_vehicle_vehicle += 1
                    else:
                        self.collision_count_vehicle_pedestrian += 1
                    self._pair_severity[pair_key] = 'collision'
                    if os.environ.get('SIM_DEBUG_COLLISIONS'):
                        print(f"   [COLLISION-DEBUG] tick={self.tick} pair={pair_key} gap={gap:.3f} "
                              f"pa={pa} ha={ha:.2f} la={la:.2f} wa={wa:.2f} "
                              f"pb={pb} hb={hb:.2f} lb={lb:.2f} wb={wb:.2f}")
                elif severity == 'near_miss' and prev is None:
                    self.near_miss_count += 1
                    self._pair_severity[pair_key] = 'near_miss'

        for pair_key in list(self._pair_severity.keys()):
            if pair_key not in current_pairs:
                del self._pair_severity[pair_key]

        self.min_separation_observed = min_sep

    def _landing_is_clear(self, vehicle, lane_id, position, clearance_m=None):
        """True if this landing is clear of every other vehicle."""
        return self._landing_blocker(vehicle, lane_id, position, clearance_m) is None

    def _landing_pose(self, vehicle, lane_id, position, centred=False):
        """World (pos, heading) `vehicle` would have at `position` on
        `lane_id`, off any turn arc. The vehicle itself is left unchanged.

        `centred`: on the lane centreline, ignoring the vehicle's current
        lateral offset -- where a TURN actually lands it (the arc absorbs any
        offset, see _try_intersection_transition). Without it an emergency
        vehicle in its corridor, 1.9 m towards the centre line, had its turn
        exit tested 1.9 m inside the opposing lane, and was held by a vehicle
        waiting there that its real landing cleared (2026-11-10)."""
        prev_lane, prev_pos, prev_arc = (
            vehicle.lane_id, vehicle.position, vehicle.turn_arc)
        prev_lat = (vehicle.lateral_offset, vehicle.lateral_slope)
        vehicle.lane_id = lane_id
        vehicle.position = min(max(position, 0.0), 0.999)
        vehicle.turn_arc = None
        if centred:
            vehicle.lateral_offset, vehicle.lateral_slope = 0.0, 0.0
        try:
            return self._resolve_vehicle_pose(vehicle)
        finally:
            vehicle.lane_id, vehicle.position = prev_lane, prev_pos
            vehicle.turn_arc = prev_arc
            vehicle.lateral_offset, vehicle.lateral_slope = prev_lat

    def _landing_pedestrian_blocker(self, vehicle, lane_id, position):
        """
        The (pedestrian_id, gap) that `vehicle` would land too close to if
        placed at `position` on `lane_id`, or None.

        Separate from _landing_blocker on purpose. That method also answers
        "is my exit held by a STATIONARY VEHICLE?" for the crossing- and
        intersection-exit gates, which look the blocker up among vehicles
        and release when it is not one -- so a pedestrian reported there
        could mask a real stationary vehicle and let a vehicle into a box
        with no room. This is only for the places a vehicle genuinely
        TELEPORTS, via _teleport_landing_blocker.

        Measured, before this existed (server replay: 70 vehicles of which
        6 buses, 40 pedestrians, the browser-acceptance prompt, seed 2):
        vehicle_0056, a 12 m bus, reached the end of lane_puisto_1 and was
        turned round onto lane_puisto_2 in a single tick -- a 5.01 m jump
        with its heading flipped 180 degrees. Flipped about its centre, its
        rear end landed 6 m north of that centre, 0.20 m from ped_0111, who
        was walking on footway at the end of sidewalk_pohjoiskuja_b. The
        landing had been checked against every vehicle and nothing else.
        """
        pos, heading = self._landing_pose(vehicle, lane_id, position)
        if pos is None:
            return None
        length, width = self._vehicle_dimensions(vehicle)
        reach = math.hypot(length / 2.0, width / 2.0) + PEDESTRIAN_RADIUS_M
        closest = None
        for ped in self.pedestrians:
            ped_pos, _ = self._pedestrian_world_pos(ped)
            if ped_pos is None:
                continue
            if (math.hypot(pos[0] - ped_pos[0], pos[1] - ped_pos[1]) - reach
                    >= TURN_ARC_PEDESTRIAN_CLEARANCE_M):
                continue
            gap = (self._point_rect_gap(ped_pos, pos, heading, length, width)
                   - PEDESTRIAN_RADIUS_M)
            if (gap < TURN_ARC_PEDESTRIAN_CLEARANCE_M
                    and (closest is None or gap < closest[1])):
                closest = (ped.id, gap)
        return closest

    def _arc_release_blocker(self, vehicle):
        """
        Whatever makes dropping `vehicle`'s stalled turn arc unsafe, as
        (blocker_id, gap), or None if the lane pose it falls back to is
        clear.

        Dropping an arc is a TELEPORT and was not treated as one. The arc
        pose and the lane pose are different places -- that is the entire
        point of an arc -- so releasing moves the body, instantly, with no
        tick in between for anyone to brake.

        Measured, before this check existed (seed 1234, 25 vehicles, 25
        pedestrians): vehicle_0001 stopped mid-arc on lane_kauppa_2 at
        (46.4, 733.0), yielding to ped_0009 who was stopped in its
        crosswalk at (48.9, 735.3). At 8.0 s of stall the release fired and
        moved the car to its lane pose at (47.2, 733.9) -- 1.2 m TOWARD the
        pedestrian and straight into them, a vehicle/pedestrian footprint
        collision at 0.000 m.

        The second-order damage was worse than the contact. A CROSSING
        pedestrian's own stalemate escape (PEDESTRIAN_CROSS_STALL_S) needs
        PEDESTRIAN_CROSS_RECOVERY_GAP_M of room to inch past a stopped car,
        and at 0.000 m that can never be satisfied. So the car waited for
        the pedestrian, the pedestrian could not get out from under the
        car, and both were still there 140 s later -- the 149.1 s stall
        that failed test_no_permanent_stall_at_any_density. Holding the arc
        instead leaves ~0.7 m, the pedestrian clears, and the longest stall
        on that seed is 18.9 s.
        """
        return self._teleport_landing_blocker(
            vehicle, vehicle.lane_id, vehicle.position)

    def _teleport_landing_blocker(self, vehicle, lane_id, position):
        """
        Whatever makes a DISCONTINUOUS move onto `lane_id` at `position`
        unsafe -- a vehicle too close, or a pedestrian too close -- as
        (blocker_id, gap), or None.

        For the moves that put a vehicle somewhere it did not drive to:
        turning round at a dead end, and entering at a spawn point. Nothing
        can brake a vehicle out of a pose it arrives in instantaneously, so
        the arrival itself has to be clear of everyone.
        """
        return (self._landing_blocker(vehicle, lane_id, position)
                or self._landing_pedestrian_blocker(vehicle, lane_id, position))

    def _landing_blocker(self, vehicle, lane_id, position, clearance_m=None,
                         ignore_ids=(), centred=False):
        """
        The (vehicle_id, gap) that would be too close if `vehicle` were
        placed at `position` on `lane_id`, or None if the landing is clear.

        Every place this engine MOVES a vehicle discontinuously — turning
        onto a new lane, U-turning at a dead end, re-entering at a spawn
        point — needs this. Lane-fraction comparisons cannot answer it,
        because two vehicles a metre apart in the world can sit on
        different lanes at completely unrelated fractions, and that is
        exactly the arrangement that produced real footprint overlaps.
        """
        if clearance_m is None:
            clearance_m = MIN_TURN_LANDING_FOOTPRINT_GAP_M

        pos, heading = self._landing_pose(vehicle, lane_id, position, centred=centred)
        if pos is None:
            return None

        length, width = self._vehicle_dimensions(vehicle)
        # Half-diagonal "reach" is an upper bound on how far a footprint
        # extends from its centre in any direction, so two centres further
        # apart than reach_a + reach_b + clearance provably cannot be within
        # `clearance_m` of each other. Same lower-bound trick as
        # _update_collision_metrics, and for the same reason: the exact
        # rectangle-to-rectangle math below is expensive and the large
        # majority of pairs are nowhere near each other.
        reach = math.hypot(length / 2.0, width / 2.0)
        closest = None
        for other in self.vehicles:
            if other.id == vehicle.id or other.id in ignore_ids:
                continue
            opos, oheading = self._resolve_vehicle_pose(other)
            if opos is None:
                continue
            olen, owid = self._vehicle_dimensions(other)
            oreach = math.hypot(olen / 2.0, owid / 2.0)
            if (math.hypot(pos[0] - opos[0], pos[1] - opos[1])
                    - reach - oreach) >= clearance_m:
                continue
            gap = self._rect_rect_gap(pos, heading, length, width,
                                      opos, oheading, olen, owid)
            if gap < clearance_m and (closest is None or gap < closest[1]):
                closest = (other.id, gap)
        return closest

    def _recycle_vehicle(self, vehicle):
        """
        Called when a vehicle's fractional `position` has run past 1.0 with
        no intersection left ahead on its current lane (see
        get_upcoming_stop) — i.e. it has reached the physical end of a
        lane that isn't followed by another mapped intersection: either a
        mapped dead-end street (this map has several short local streets
        that only connect to the network at one end) or the outer edge of
        the modelled area on a long through-road.

        History: an earlier fallback reset `vehicle.position` to 0.0 on the
        SAME lane (a same-tick jump of up to the full road length), then a
        later fix replaced that with re-entry at a random spawn point
        elsewhere on the map via _pick_spawn_point. Both are visible
        teleportation — the vehicle vanishes and reappears somewhere
        physically unrelated to where it just was. A soak test with 35+
        vehicles showed this firing dozens of times a minute, since most of
        this map's local streets (Torikatu, Puistokatu, Satamakatu,
        Kauppakatu, Yliopistonkatu, Puutarhakatu, Hämeenkatu) are one-ended
        spurs off an intersection.

        Fix (Phase 15): U-turn onto this same road's opposite-direction
        lane instead. Every road on this map has exactly one forward and
        one backward lane running the same physical corridor, so position
        1.0+overshoot on the outgoing lane maps continuously onto position
        0.0+overshoot on the return lane — same road, same length, so no
        rescaling is needed either. The vehicle visibly reaches the end of
        the street and turns around and drives back out, which is both
        zero-jump and a plausible thing for a car to do at a genuine
        dead end, instead of disappearing and an unrelated car appearing
        somewhere else on the map. Falls back to the old spawn-point
        re-entry only if this lane's road has no opposite lane at all
        (shouldn't happen on this map, but keeps a safe path for future
        one-way-only roads).
        """
        vehicle.turn_arc = None
        vehicle.last_transition_intersection_id = None
        # A dead-end turnaround is not a stop-line crossing; clearing the
        # marker stops the compliance detector reading it as one.
        vehicle.last_transition_tick = None

        lane = self.road_network.get_lane(vehicle.lane_id)
        road = self.road_network.get_road(lane.road_id) if lane else None
        opposite_lane = None
        if road is not None:
            for other in road.lanes:
                if other.id != vehicle.lane_id:
                    opposite_lane = other
                    break

        if opposite_lane is not None:
            overshoot = max(0.0, vehicle.position - 1.0)
            candidate_position = min(max(overshoot, 0.0), 0.999)

            # If the very start of the return lane is occupied, look a little
            # further down it for a clear slot rather than waiting for that
            # one point to empty. A driver turning round at a dead end merges
            # into the first real gap, not into a fixed spot; insisting on
            # the fixed spot leaves the vehicle parked at the dead end for as
            # long as anything happens to be standing there, and everything
            # behind it queued -- observed as a vehicle held in this state for
            # the whole of a 120 s run.
            #
            # Every candidate still goes through the same full-footprint
            # _landing_blocker check, so this widens WHERE the turn may
            # finish, never how close it may finish to another vehicle.
            if self._teleport_landing_blocker(vehicle, opposite_lane.id,
                                              candidate_position) is not None:
                road_length_for_walk = self.road_network.get_road_length(road)
                if road_length_for_walk > 0:
                    step = UTURN_SLOT_SEARCH_STEP_M / road_length_for_walk
                    limit = UTURN_SLOT_SEARCH_RANGE_M / road_length_for_walk
                    offset = step
                    while offset <= limit:
                        probe = min(candidate_position + offset, 0.999)
                        if self._teleport_landing_blocker(
                                vehicle, opposite_lane.id, probe) is None:
                            candidate_position = probe
                            break
                        offset += step

            # The opposite lane is the same corridor but LATERALLY OFFSET
            # (this map separates the two directions by about 5 m), so a
            # U-turn moves the vehicle's footprint sideways by that offset
            # — straight onto anything sitting in the other lane. Traced
            # tick by tick as the last remaining collision in a 22-vehicle
            # run: a vehicle reached the end of lane_yliop_1 alongside a
            # stationary vehicle it had been safely passing at 0.89 m,
            # U-turned, and in that single tick its footprint gap went to
            # 0.00 as it landed in the other lane on top of it.
            #
            # A real driver turning at a dead end waits for the other lane
            # to be clear. Hold at the end of this lane and retry next
            # tick instead.
            blocker = self._teleport_landing_blocker(vehicle, opposite_lane.id,
                                                     candidate_position)
            if blocker is not None:
                # Wait at the end of the lane and retry next tick.
                #
                # Park the vehicle so its FRONT BUMPER is at the end of the
                # street, not its centre. A vehicle's world pose is its
                # lane fraction clamped to [0, 1] (see _lane_world_pos), so
                # holding it at/past 1.0 put its centre on the last point of
                # the lane and left half its length sticking out beyond the
                # end -- 2.25 m for a car, but 6 m for a 12 m bus, which on
                # this map's short spur streets reaches straight across the
                # cross street's own lanes. Traced as the cause of every
                # remaining collision at 70 vehicles: three vehicle/vehicle
                # and one vehicle/pedestrian contact, each one a stopped bus
                # or truck overhanging Aleksanterinkatu from the end of
                # Satamakatu/Puistokatu while traffic ran past it.
                #
                # The retry is kept alive by `awaiting_uturn` rather than by
                # leaving `position` above 1.0. That implicit encoding is
                # why the overhang existed: the movement pass only re-offered
                # the turn while position > 1.0, so the vehicle could not be
                # parked anywhere safe without wedging it there for good
                # (measured as a 110 s stall when it was clamped to 1.0).
                vehicle.speed = 0.0
                vehicle.awaiting_uturn = True
                half_length = self._vehicle_dimensions(vehicle)[0] / 2.0
                road_length = self.road_network.get_road_length(road)
                if road_length > 0:
                    rest = 1.0 - (half_length / road_length)
                    vehicle.position = max(0.0, min(vehicle.position, rest))
                blocker_id, gap = blocker
                self._carry_blockers.setdefault(vehicle.id, {})[blocker_id] = gap
                return

            # Where the vehicle is drawn right now, before the lane swap,
            # so the U-turn arc can start exactly there.
            uturn_start, _h = self._resolve_vehicle_pose(vehicle)
            old_lane_for_arc = lane

            vehicle.awaiting_uturn = False
            vehicle.lane_id = opposite_lane.id
            vehicle.position = candidate_position
            self._reset_lateral_state(vehicle)
            # Same physical road/length in the other direction — the
            # existing speed fraction is still exactly valid, no rescale.

            # Rendered U-turn arc. Without it the swap onto the opposite
            # lane was drawn as a sideways jump: measured 31-36 jumps over
            # 2 m per 120 s run, worst 12.99 m in one tick, every one of
            # them a dead-end turnaround. Same overlay mechanism as a
            # junction turn (see TURN_ARC_DISTANCE_M): only what
            # _resolve_vehicle_pose draws changes, the kinematic
            # lane/position above is untouched.
            self._assign_uturn_arc(vehicle, old_lane_for_arc, opposite_lane,
                                   uturn_start)
        else:
            spawn = self._pick_spawn_point(exclude_vehicle=vehicle)
            if spawn is not None:
                # Same footprint guarantee as the U-turn branch above: a
                # spawn point is chosen by lane-fraction clearance, which
                # says nothing about a vehicle standing on a physically
                # adjacent different lane.
                blocker = self._teleport_landing_blocker(vehicle, spawn.lane_id,
                                                         spawn.position)
                if blocker is not None:
                    vehicle.speed = 0.0
                    vehicle.awaiting_uturn = True
                    half_length = self._vehicle_dimensions(vehicle)[0] / 2.0
                    road_length = self.road_network.get_road_length(road) if road else 0.0
                    if road_length > 0:
                        rest = 1.0 - (half_length / road_length)
                        vehicle.position = max(0.0, min(vehicle.position, rest))
                    blocker_id, gap = blocker
                    self._carry_blockers.setdefault(vehicle.id, {})[blocker_id] = gap
                    return
                vehicle.awaiting_uturn = False
                vehicle.lane_id = spawn.lane_id
                vehicle.position = spawn.position
                fresh_speed = self._spawn_speed_fraction(spawn.lane_id, vehicle.type)
                vehicle.speed = fresh_speed
                vehicle.base_speed = fresh_speed
            else:
                vehicle.awaiting_uturn = False
                vehicle.position = 0.0

    def _assign_uturn_arc(self, vehicle, old_lane, new_lane, start_world):
        """
        Give a dead-end U-turn a rendered arc from where the vehicle was
        drawn on the old lane to a point UTURN_ARC_DISTANCE_M along the
        new one. Both Bezier handles point along the incoming direction,
        so the curve bulges forward past the lane end and comes back,
        rather than sliding sideways across the centre line.
        """
        vehicle.turn_arc = None
        if start_world is None:
            return
        road = self.road_network.get_road(new_lane.road_id)
        if road is None:
            return
        length = self.road_network.get_road_length(road)
        if length <= 0:
            return
        # 2026-10-16: the arc lands UTURN_ARC_LANE_SPAN_M (not
        # UTURN_ARC_DISTANCE_M) along the new lane. Landing 10 m back down
        # the street made the cubic's apex a near-cusp (measured radius
        # ~0.2 m: the heading swung 16 degrees in 5 cm of travel); with the
        # landing just past the turning point the curve is close to a
        # semicircle of half the lane offset, and the arc is driven at the
        # vehicle's own speed along its length (vk.arc_rate_scale).
        end_t = min(vehicle.position + UTURN_ARC_LANE_SPAN_M / length, 0.99)
        in_dir = self._lane_direction_vector(old_lane)
        if end_t <= vehicle.position or in_dir is None:
            return
        end_world = self._lane_world_pos(new_lane, road, end_t)
        # Handle length sets how far the curve swings PAST the lane end.
        # A cubic Bezier's peak excursion along the handles is 0.75 x the
        # handle length. It was UTURN_ARC_DISTANCE_M / 2 (5 m -> 3.75 m of
        # swing), which carried vehicles out over the footway at dead ends:
        # measured, vehicle_0036 mid-U-turn on lane_puisto_1 projected into
        # a pedestrian standing on the pavement (seed 4242, t=83 s). Sized
        # now from the actual lateral offset between the two lanes, so the
        # swing is about half that offset -- a turning circle, not a loop.
        lateral = math.dist(start_world, self._lane_world_pos(
            new_lane, road, vehicle.position))
        handle = max(1.0, (2.0 / 3.0) * lateral)
        vehicle.turn_arc = vk.finish_arc({
            's':  list(start_world),
            'c1': [start_world[0] + in_dir[0] * handle,
                   start_world[1] + in_dir[1] * handle],
            'c2': [end_world[0] + in_dir[0] * handle,
                   end_world[1] + in_dir[1] * handle],
            'e':  end_world,
            'start_t': vehicle.position,
            'end_t':   end_t,
            'intersection_id': None,
            'from_lane': old_lane.id,
            # Right-hand traffic: a U-turn swings across to the left.
            'turn': 'UTURN',
        })
        vehicle.turn_arc['v_turn'] = self._arc_turn_speed(vehicle, vehicle.turn_arc)
        vehicle.turn_arc_gating = True

    def _enforce_signal_stop_line(self, vehicle, old_position):
        """
        Hard, swept-geometry enforcement of a red stop line.

        THE DEFECT THIS EXISTS FOR, measured rather than argued.
        `_signal_speed_factor` ramps a vehicle to a stop before a red line,
        and that ramp is genuinely asymptotic: the factor is proportional to
        the gap still to be closed, so the vehicle approaches the line and
        never arrives. That argument has a hidden premise -- the ramp only
        engages once the vehicle is already inside the approach distance.
        A vehicle that starts a tick OUTSIDE that distance is unbraked for
        the whole tick, and if the tick is long enough it lands past the
        line having never been slowed at all.

        Measured on this map with a forced red at intersection_main:

            60 Hz,  14.0 m/s, 40 m out  ->  stops, 26.64 m short
            60 Hz,  33.0 m/s, 40 m out  ->  stops, 15.63 m short
            dt=0.5, 25.0 m/s, 40 m out  ->  stops,  4.77 m short
            dt=1.0, 45.0 m/s, 40 m out  ->  CROSSES on tick 0, 5.00 m past
                                            (independent detector: 1
                                            red-light violation)

        So compliance was real at 60 Hz and a property of the tick rate,
        not of the rules. This method makes it a property of the rules.

        HOW. Enforcement is on the swept interval [old_position,
        new_position], not on the final position: if the movement just
        applied carried the vehicle's centre from behind a stop line to at
        or past it while its own approach group was RED and it held no
        YELLOW commitment, the movement is rejected and the vehicle is
        placed at its stop point instead. Whether it would have ended the
        tick one millimetre past the line or fifty metres past it makes no
        difference -- there is no distance at which crossing is tolerated,
        which is exactly what "cannot tunnel" has to mean.

        WHAT IT DOES NOT DO.
          * It never moves a vehicle backwards. The stop point is clamped
            to be no earlier than where the vehicle already was, so a
            vehicle that had legitimately inched past its stop point is
            frozen where it is rather than reversed. That keeps the
            no-teleportation invariant intact.
          * It does not touch a committed-YELLOW crossing. That exception is
            the engine's own documented rule (see the yellow-trap note in
            _signal_speed_factor) and the independent detector counts those
            separately; overriding it here would re-introduce the very
            yellow trap that rule exists to prevent.
          * It does not touch a vehicle already inside the intersection --
            a vehicle whose crossing began on an earlier tick is past the
            line and stopping it there would park it in the box.
          * It grants an emergency vehicle no exemption. Emergency
            priority in this engine is signal PREEMPTION (the light
            changes), never a licence to cross a red. An emergency vehicle
            facing a genuine red is held exactly like anyone else.

        WHEN IT FIRES, THAT IS A FINDING. At 60 Hz with this map's speeds
        the ramp still does all the work and this never fires; the counter
        is reported in metrics (`safety.stop_line_guard`) precisely so a
        non-zero value is visible rather than silently absorbed. A guard
        that quietly rescues a broken model every tick would be worse than
        no guard at all.

        Returns True if the vehicle was held.
        """
        # Where was this vehicle relative to the stop line BEFORE moving?
        # Resolved from old_position on purpose: after a large step the
        # "upcoming" stop may already be the NEXT intersection.
        upcoming = self.road_network.get_upcoming_stop(vehicle.lane_id,
                                                       old_position)
        if upcoming is None:
            return False
        intersection_id, stop_t = upcoming

        # Did the swept interval cross the line this tick?
        if not (old_position < stop_t <= vehicle.position):
            return False

        # The engine's own permitted exception, untouched.
        if vehicle.committed_intersection_id == intersection_id:
            return False

        group = self.road_network.get_lane_group(vehicle.lane_id,
                                                 intersection_id)
        if not group:
            return False
        if self.intersection_manager.get_signal_state(intersection_id,
                                                      group) != 'RED':
            return False

        lane = self.road_network.get_lane(vehicle.lane_id)
        road = self.road_network.get_road(lane.road_id) if lane else None
        road_length = self.road_network.get_road_length(road) if road else 0.0
        if road_length <= 0:
            return False

        # Stop point: front bumper SIGNAL_FRONT_BUMPER_GAP_M short of the
        # line, which is the same resting place the ramp aims for, so the
        # next tick reads a signal factor of 0.0 and the vehicle is a
        # normal, explained red-light hold rather than an unexplained stall.
        vehicle_length, _width = self._vehicle_dimensions(vehicle)
        setback = (vehicle_length / 2.0 + SIGNAL_FRONT_BUMPER_GAP_M) / road_length
        stop_point = stop_t - setback

        attempted = vehicle.position
        # Never reverse: a vehicle already past the stop point holds still.
        vehicle.position = max(old_position, min(attempted, stop_point))
        vehicle.speed = 0.0
        vehicle.smoothed_speed_mps = 0.0

        self.stop_line_guard_holds += 1
        self._stop_line_guard_log.append({
            "tick":            self.tick,
            "time":            round(self.time, 3),
            "vehicle_id":      vehicle.id,
            "vehicle_type":    getattr(vehicle, 'type', None),
            "intersection_id": intersection_id,
            "group":           group,
            "stop_t":          round(stop_t, 6),
            "position_before": round(old_position, 6),
            "position_attempted": round(attempted, 6),
            "position_held":   round(vehicle.position, 6),
            # How far past the line the rejected movement would have put
            # this vehicle's centre.
            "overshoot_m":     round((attempted - stop_t) * road_length, 3),
        })
        return True

    def _try_intersection_transition(self, vehicle, old_position):
        """
        Move `vehicle` onto a compatible outgoing lane if it just crossed
        an intersection stop line this tick.

        This map's lanes are long through-roads that pass over one or two
        intersections partway along their length (see lane_stops /
        get_upcoming_stop) rather than short segments that terminate at an
        intersection. So "the end of the incoming lane at an intersection"
        is treated as the stop line, not the lane's own 0..1 array end:
        that is the point where an incoming lane's relationship to a given
        intersection ends and the vehicle should continue on an outgoing
        lane instead. If a vehicle's lane has no intersection ahead this
        lap, the caller falls back to the pre-existing recycle behavior.

        Returns True if the vehicle's lane_id was changed.
        """
        upcoming = self.road_network.get_upcoming_stop(vehicle.lane_id, old_position)
        if upcoming is None:
            return False
        intersection_id, t = upcoming
        if vehicle.position < t:
            return False  # hasn't reached the stop line yet

        intersection = self.road_network.get_intersection(intersection_id)
        if intersection is None:
            return False

        outgoing_lane_id = self._select_outgoing_lane(intersection, vehicle.lane_id, vehicle.id)
        self._record_turn_movement(intersection, vehicle.lane_id, outgoing_lane_id)
        if outgoing_lane_id is None or outgoing_lane_id == vehicle.lane_id:
            return False  # straight-through: same physical lane, nothing to change

        old_lane = self.road_network.get_lane(vehicle.lane_id)
        new_lane = self.road_network.get_lane(outgoing_lane_id)
        if old_lane is None or new_lane is None:
            return False
        old_road = self.road_network.get_road(old_lane.road_id)
        new_road = self.road_network.get_road(new_lane.road_id)
        old_len = self.road_network.get_road_length(old_road) if old_road else 0.0
        # Where the vehicle is actually drawn right now -- including any
        # lateral offset (a vehicle pulled aside, or an emergency vehicle in
        # its corridor) -- so the turn arc starts exactly there instead of
        # jumping back to the lane centreline at the stop line.
        pre_turn_pose, _pre_heading = self._resolve_vehicle_pose(vehicle)
        # A lane with no straight-on movement here (its road ends at this
        # junction) has nowhere to go if the turn is refused: see
        # _hold_refused_turn.
        must_turn = not (vehicle.lane_id in (getattr(intersection, 'outgoing_lanes', []) or [])
                         and self._lane_has_room_past_intersection(old_lane, intersection))
        new_len = self.road_network.get_road_length(new_road) if new_road else 0.0

        # Anchor the turn at THIS intersection's own position on the new
        # lane's road, not at the new road's t=0 (its own start point).
        # On a map where an outgoing road's start is far from the
        # intersection being turned at (e.g. a cross-street whose start is
        # its own far dead-end, crossed by several other intersections
        # along its length), treating overshoot as an absolute fraction
        # from t=0 would place the vehicle nowhere near the intersection it
        # actually turned at — a large, instantaneous jump. new_base_t is
        # in the new lane's OWN direction-of-travel frame (lane_frame_t),
        # the same frame _build_lane_stops registers stop lines in, so
        # this stays consistent with how every other stop/turn on this
        # lane is measured — including when the new lane is 'backward'.
        new_base_t = 0.0
        if new_road is not None and new_len > 0:
            new_base_t = self.road_network.lane_frame_t(new_lane, new_road, intersection.position)

        # Carry the distance already travelled past the stop line onto the
        # new lane, so speed stays continuous instead of snapping to 0. At
        # least MIN_POST_TURN_ADVANCE_M of that is guaranteed even when the
        # vehicle turned with near-zero overshoot, so its centre clears the
        # intersection's own pivot point rather than landing right on it.
        overshoot_m = max(MIN_POST_TURN_ADVANCE_M, (vehicle.position - t) * old_len)
        new_position = new_base_t + ((overshoot_m / new_len) if new_len > 0 else 0.0)

        # ── Landing-clear check (see MIN_TURN_LANDING_GAP_M) ──────────────
        # `leaders` (same-lane following, computed once at the top of this
        # tick) only ever compares vehicles that were ALREADY sharing a lane
        # before anyone moved -- it cannot see two vehicles about to land on
        # the same outgoing lane from different incoming approaches in this
        # same tick. Check the target lane directly; if another vehicle is
        # already within MIN_TURN_LANDING_GAP_M of where this one would
        # land, hold this vehicle at the stop line (a real driver yields
        # rather than turning into an occupied gap) and retry next tick.
        if new_len > 0:
            min_gap_frac = MIN_TURN_LANDING_GAP_M / new_len
            for other in self.vehicles:
                if other is vehicle or other.lane_id != outgoing_lane_id:
                    continue
                if abs(other.position - new_position) < min_gap_frac:
                    vehicle.position = min(vehicle.position, t)
                    self._hold_refused_turn(vehicle, t, old_len, must_turn)
                    return False

        # Real-footprint landing check against EVERY vehicle, not only
        # those already on the outgoing lane. The fraction comparison above
        # cannot see a vehicle stopped on a different lane that happens to
        # be physically right where this one would land -- which is exactly
        # how the last permanent wedge formed (see
        # MIN_TURN_LANDING_FOOTPRINT_GAP_M). Evaluated on the pose the
        # vehicle would actually occupy, by temporarily applying the
        # candidate lane/position and restoring them if the landing is not
        # clear, so the test uses the same pose resolution as everything
        # else rather than an approximation of it.
        prev_lane_id, prev_position = vehicle.lane_id, vehicle.position
        prev_arc = vehicle.turn_arc
        # The vehicle lands centred on the outgoing lane (the arc absorbs
        # any lateral offset it had -- see _reset_lateral_state), so the
        # landing is checked with no offset.
        prev_lat = (vehicle.lateral_offset, vehicle.lateral_slope)
        vehicle.lateral_offset, vehicle.lateral_slope = 0.0, 0.0
        vehicle.lane_id = outgoing_lane_id
        vehicle.position = min(max(new_position, 0.0), 0.999)
        vehicle.turn_arc = None
        landing_pos, landing_heading = self._resolve_vehicle_pose(vehicle)
        vehicle.lane_id, vehicle.position = prev_lane_id, prev_position
        vehicle.turn_arc = prev_arc
        vehicle.lateral_offset, vehicle.lateral_slope = prev_lat

        if landing_pos is not None:
            length, width = self._vehicle_dimensions(vehicle)
            for other in self.vehicles:
                if other is vehicle:
                    continue
                other_pos, other_heading = self._resolve_vehicle_pose(other)
                if other_pos is None:
                    continue
                other_length, other_width = self._vehicle_dimensions(other)
                gap = self._rect_rect_gap(
                    landing_pos, landing_heading, length, width,
                    other_pos, other_heading, other_length, other_width)
                if gap < MIN_TURN_LANDING_FOOTPRINT_GAP_M:
                    vehicle.position = min(vehicle.position, t)
                    self._hold_refused_turn(vehicle, t, old_len, must_turn)
                    return False

        # id/type (and therefore emergency state, derived from type) are
        # untouched, and the Vehicle object itself is mutated in place,
        # never recreated.
        # Saved so the whole transition can be rolled back if the swept
        # arc check at the end of this method rejects the turn.
        old_position_before_turn = vehicle.position
        speed_before_turn = vehicle.speed
        base_speed_before_turn = vehicle.base_speed
        previous_transition_id = vehicle.last_transition_intersection_id
        previous_transition_tick = getattr(vehicle, 'last_transition_tick', None)

        vehicle.lane_id = outgoing_lane_id
        vehicle.position = min(max(new_position, 0.0), 0.999)
        vehicle.last_transition_intersection_id = intersection_id
        vehicle.last_transition_tick = self.tick

        # speed/base_speed are a FRACTION of the vehicle's own road length
        # per second (see SPAWN SPEED config block), not an absolute m/s
        # value — carrying that fraction unchanged onto a new road rescales
        # the vehicle's real-world speed by old_len/new_len. This map's
        # roads range from ~130 m side streets to ~1060 m through-roads,
        # so an unscaled carry-over turned an ordinary side-street car into
        # a 40-70+ m/s outlier the instant it turned onto the long main
        # road — confirmed via soak trace as a direct cause of genuine
        # footprint-overlap collisions. Rescale by the length ratio so the
        # real m/s speed itself stays continuous across the turn instead.
        if old_len > 0 and new_len > 0:
            ratio = old_len / new_len
            vehicle.speed *= ratio
            vehicle.base_speed *= ratio

        # ── Turn arc geometry (rendered/broadcast position only) ─────────
        # This branch only runs for an actual lane change (straight-through
        # returned False above), so it is left/right by construction.
        #
        # Build a cubic Bezier from the point the vehicle left the incoming
        # lane (the stop line) to a point TURN_ARC_DISTANCE_M down the
        # outgoing lane, with its two control points offset from those
        # endpoints along each lane's own travel direction
        # (_lane_direction_vector — existing per-lane geometry, no
        # hardcoded coordinates). That makes the curve tangent-continuous
        # at both ends: it departs the stop line still heading the way the
        # incoming lane was pointing, and arrives on the outgoing lane
        # already heading the way that lane points, so it sweeps through
        # the intersection instead of snapping onto the new road's
        # straight line or kinking at the endpoints.
        #
        # (Using the intersection's own position as control point instead
        # was tried first, but degenerates on this map: incoming stop
        # lines are computed as the projection of the intersection
        # position onto the incoming road, and for two roads that cross
        # exactly at that position — as they do here — that projection
        # *is* the intersection position, collapsing the curve's start
        # and control points together.)
        #
        # `position`/`lane_id` above already carry the real kinematic
        # state; this only changes what _resolve_vehicle_pose renders
        # while the arc is active, and self-clears once vehicle.position
        # passes end_t.
        vehicle.turn_arc = None
        if old_road is not None and new_len > 0:
            # Anchored on each lane's own OFFSET centerline (_lane_world_pos)
            # so the arc starts exactly where straight-line rendering left
            # off on the incoming lane and ends exactly where it resumes on
            # the outgoing lane — no jump at either end now that neither
            # branch uses the shared, unoffset road line.
            # A vehicle off its lane centreline (pulled aside, or an emergency
            # vehicle in its corridor) starts the arc where it is drawn; a
            # centred one at the stop line, exactly as _build_predicted_turn
            # predicts it (the existing behaviour).
            offset_now = (abs(getattr(vehicle, 'lateral_offset', 0.0) or 0.0) > 1e-6
                          or abs(getattr(vehicle, 'lateral_slope', 0.0) or 0.0) > 1e-6)
            start_world = (list(pre_turn_pose) if (pre_turn_pose is not None and offset_now)
                           else self._lane_world_pos(old_lane, old_road, t))
            end_fraction = min(new_base_t + TURN_ARC_DISTANCE_M / new_len, 0.99)
            in_dir = self._lane_direction_vector(old_lane)
            out_dir = self._lane_direction_vector(new_lane)
            if end_fraction > vehicle.position and in_dir is not None and out_dir is not None:
                end_world = self._lane_world_pos(new_lane, new_road, end_fraction)
                # Leave along the heading the body actually has (it may be
                # angled part-way through a lateral move), so the heading is
                # continuous into the arc.
                start_dir = in_dir
                if pre_turn_pose is not None and abs(getattr(vehicle, 'lateral_slope', 0.0) or 0.0) > 1e-4:
                    start_dir = [math.cos(_pre_heading), math.sin(_pre_heading)]
                # Handles sized from the turn's own corner (circular fit,
                # vk.turn_handles), the same rule _build_predicted_turn and
                # the independent pedestrian detector use.
                h_in, h_out = vk.turn_handles(start_world, start_dir, end_world, out_dir,
                                              TURN_ARC_DISTANCE_M * 0.5)
                c1 = [start_world[0] + start_dir[0] * h_in, start_world[1] + start_dir[1] * h_in]
                c2 = [end_world[0] - out_dir[0] * h_out, end_world[1] - out_dir[1] * h_out]
                vehicle.turn_arc = vk.finish_arc({
                    's':               start_world,
                    'c1':              c1,
                    'c2':              c2,
                    'e':               end_world,
                    'start_t':         vehicle.position,
                    'end_t':           end_fraction,
                    'intersection_id': intersection.id,
                    'turn':            self._turn_direction(in_dir, out_dir),
                    # Where it came from, so a turn stuck before it started
                    # can be rolled back without moving the body
                    # (_rollback_unstarted_turn).
                    'from_lane':       old_lane.id,
                    'from_t':          t,
                    'len_ratio':       (old_len / new_len) if new_len > 0 else 1.0,
                })
                vehicle.turn_arc['v_turn'] = self._arc_turn_speed(vehicle, vehicle.turn_arc)
                vehicle.turn_arc_gating = True

        # ── Swept-arc clearance ──────────────────────────────────────────
        # The turn is committed above, but the vehicle will travel the ARC,
        # not the straight landing point the check further up validated.
        # Sample the arc the vehicle is actually about to sweep and abort
        # the whole transition if any point on it would put this vehicle's
        # real footprint into another's (see TURN_ARC_SWEEP_SAMPLES). A
        # driver who cannot complete a turn without hitting someone waits
        # at the line instead, so on failure everything is rolled back and
        # the vehicle simply retries next tick.
        if vehicle.turn_arc is not None and not self._turn_arc_is_clear(vehicle):
            vehicle.lane_id = old_lane.id
            vehicle.position = min(old_position_before_turn, t)
            vehicle.speed = speed_before_turn
            vehicle.base_speed = base_speed_before_turn
            vehicle.turn_arc = None
            vehicle.last_transition_intersection_id = previous_transition_id
            vehicle.last_transition_tick = previous_transition_tick
            # Refused because another vehicle's committed arc occupies the
            # junction: hold at the line (bounded, REFUSED_TURN_MAX_HOLD_S)
            # even on a lane that continues straight. The straight-on
            # fallback drove the refused vehicle across that arc into the box
            # -- two box gridlocks on seed 5 (2026-10-16), reachable once
            # turns are driven at their real speed and stay in the box longer.
            # More generally: for ANY refusal, never fall back to straight on
            # while another vehicle is part-way through an arc in this same
            # junction -- the straight path crosses the box it is in (seed
            # 2024: a refusal by the body check, which sets no reason, took
            # vehicle_0046 straight into vehicle_0034's left turn; 419 s).
            box_has_arc = any(
                o is not vehicle and getattr(o, 'turn_arc', None) is not None
                and o.turn_arc.get('intersection_id') == intersection_id
                and o.position < o.turn_arc['end_t']
                for o in self.vehicles)
            hold = (must_turn or box_has_arc
                    or getattr(self, '_arc_refusal_reason', None) == 'committed_arc')
            if hold and not must_turn:
                self.refused_turn_arc_holds += 1
            self._hold_refused_turn(vehicle, t, old_len, hold)
            return False

        # The arc runs from the drawn pose to the outgoing lane's
        # centreline, so any lateral offset or manoeuvre is absorbed into
        # it: on the new lane the vehicle is centred.
        self._reset_lateral_state(vehicle)
        return True

    def _rollback_unstarted_turn(self, vehicle):
        """
        A vehicle stuck at the very START of its turn arc (it committed the
        turn but has not moved along the curve) is put back on its incoming
        lane just short of the stop line. Its body does not move: the arc
        starts where it was drawn on that lane. Returns True if rolled back.

        Only for an arc that has not been driven (< 0.5 m along it) and only
        when the incoming-lane pose is free; anything else keeps the
        pre-existing release (drop the arc) or hold.
        """
        arc = vehicle.turn_arc
        if arc is None or 'from_lane' not in arc:
            return False
        _l, _r, new_len = self._lane_and_length(vehicle)
        if new_len <= 0:
            return False
        driven_m = ((vehicle.position - arc['start_t']) * new_len
                    / max(1e-6, vk.arc_rate_scale(arc, new_len)))
        if driven_m > 0.5:
            return False
        old_lane = self.road_network.get_lane(arc['from_lane'])
        old_road = self.road_network.get_road(old_lane.road_id) if old_lane else None
        old_len = self.road_network.get_road_length(old_road) if old_road else 0.0
        if old_len <= 0:
            return False
        back_t = arc['from_t'] - REFUSED_TURN_HOLD_M / old_len
        ratio = arc.get('len_ratio') or 1.0
        # Not when that would leave the body standing on a pedestrian
        # crossing: a turning vehicle commits with its centre at the stop
        # line, so its nose is over the zebra just beyond it, and back on the
        # incoming lane a red light then parks it there for a whole phase
        # (measured: 19.8 s, tests/test_crossing_clearance.py seed 1234).
        # The pre-existing release (drop the arc) applies instead.
        prev = (vehicle.lane_id, vehicle.position, vehicle.turn_arc)
        vehicle.lane_id, vehicle.position, vehicle.turn_arc = old_lane.id, back_t, None
        band = self._crossing_band_state(vehicle)
        vehicle.lane_id, vehicle.position, vehicle.turn_arc = prev
        if band is not None and abs(band[2]) < CROSSING_BAND_HALF_DEPTH_M + band[3]:
            return False
        vehicle.lane_id = old_lane.id
        vehicle.position = back_t
        vehicle.turn_arc = None
        vehicle.turn_arc_gating = True
        if ratio > 0:
            vehicle.speed /= ratio
            vehicle.base_speed /= ratio
        vehicle.speed = 0.0
        vehicle.smoothed_speed_mps = 0.0
        vehicle.last_transition_intersection_id = None
        vehicle.last_transition_tick = None
        self._reset_lateral_state(vehicle)
        return True

    def _arc_stall_recover(self, vehicle, dt):
        """
        One tick of recovery for a vehicle stuck on a STARTED turn arc for
        TURN_ARC_STALL_RELEASE_S (unstarted arcs are rolled back first). No
        branch moves the body more than TURN_ARC_RELEASE_MAX_JUMP_M, except
        the counted last resort after TURN_ARC_LAST_RESORT_RELEASE_S (see
        there for the one arrangement it exists for):

          * held by a pedestrian (last tick's pedestrian factor at 0): wait
            on the arc -- the hold clears when the pedestrian moves on, and
            the lane pose is on the far side of them;
          * lane pose within TURN_ARC_RELEASE_MAX_JUMP_M of the arc pose and
            clear (_arc_release_blocker): drop the arc, the pre-existing
            release, now bounded in distance;
          * otherwise: arc-stall recovery -- creep on along its own arc
            where that keeps clear of the stationary vehicle holding it
            (_turning_self_clearance_factor), else back up along it while
            that frees the vehicle holding it (_arc_stall_reverse), else
            hold.
        """
        arc = vehicle.turn_arc
        if (vehicle.stall_time >= TURN_ARC_LAST_RESORT_RELEASE_S
                and self._arc_release_blocker(vehicle) is None):
            vehicle.turn_arc = None
            vehicle.turn_arc_gating = True
            self.turn_arc_stall_releases += 1
            self.turn_arc_last_resort_releases += 1
            return
        if self._last_pedestrian_factors.get(vehicle.id, 1.0) <= CLEARANCE_STOP_EPSILON:
            self.turn_arc_stall_pedestrian_wait_ticks += 1
            if (vehicle.stall_time >= ARC_STALL_PED_REVERSE_AFTER_S
                    and self._arc_stall_reverse(vehicle, arc, dt)):
                self.turn_arc_stall_reverse_ticks += 1
            return
        pos, _h = self._resolve_vehicle_pose(vehicle)
        lane_pos, _lh = self._landing_pose(vehicle, vehicle.lane_id, vehicle.position)
        if (pos is not None and lane_pos is not None
                and math.dist(pos, lane_pos) <= TURN_ARC_RELEASE_MAX_JUMP_M
                and self._arc_release_blocker(vehicle) is None):
            vehicle.turn_arc = None
            vehicle.turn_arc_gating = True
            self.turn_arc_stall_releases += 1
            return
        if vehicle.arc_stall_recovery is not arc:
            vehicle.arc_stall_recovery = arc
            self.turn_arc_stall_recoveries += 1
        if self._arc_stall_reverse(vehicle, arc, dt):
            self.turn_arc_stall_reverse_ticks += 1
        else:
            self.turn_arc_stall_release_blocked_ticks += 1

    def _arc_stall_reverse(self, vehicle, arc, dt):
        """
        Back a stuck vehicle up along its own turn arc by one tick at
        ARC_STALL_REVERSE_MPS if that opens the gap to what is holding it --
        vehicles or pedestrians, as last tick's blocker record names them --
        and the reverse path is otherwise clear (see ARC_STALL_REVERSE_MPS).
        Returns True if it moved. Speed stays 0: this is a deliberate creep,
        not a commanded speed, and nothing else moves the vehicle this tick.
        """
        held_by = set(getattr(self, '_prev_blocking_sources', {}).get(vehicle.id) or {})
        blockers = {b for b in held_by if b in self._vehicle_by_id}
        ped_blockers = held_by - blockers
        if not held_by or dt <= 0:
            return False
        _l, _r, lane_len = self._lane_and_length(vehicle)
        if lane_len <= 0 or vehicle.position <= arc['start_t'] + 1e-9:
            return False
        length, width = self._vehicle_dimensions(vehicle)
        pos, heading = self._resolve_vehicle_pose(vehicle)
        reach = math.hypot(length / 2.0, width / 2.0)

        def back(m):
            f = max(arc['start_t'], vk.fraction_after_travel(vehicle.position, arc, lane_len, -m))
            x, z, h = vk.arc_point_at_fraction(arc, f)
            return f, [x, z], (h if h is not None else heading)

        step_t, _sp, _sh = back(ARC_STALL_REVERSE_MPS * dt)
        probes = [back(ARC_STALL_REVERSE_MPS * dt)[1:]] + [back(m)[1:] for m in ARC_STALL_REVERSE_PROBE_M]
        opened = False
        for other in self.vehicles:
            if other is vehicle:
                continue
            opos, oh = self._resolve_vehicle_pose(other)
            if opos is None:
                continue
            ol, ow = self._vehicle_dimensions(other)
            if math.dist(opos, pos) - reach - math.hypot(ol / 2.0, ow / 2.0) > ARC_STALL_REVERSE_MOVING_ZONE_M:
                continue
            if abs(self._vehicle_speed_index.get(other.id, 0.0)) >= 0.5:
                return False                      # never back up near traffic in motion
            g_now = self._rect_rect_gap(pos, heading, length, width, opos, oh, ol, ow)
            gaps = [self._rect_rect_gap(p, h, length, width, opos, oh, ol, ow) for p, h in probes]
            if other.id in blockers and g_now < ARC_STALL_REVERSE_TARGET_GAP_M:
                if gaps[0] <= g_now + 1e-6:
                    return False                  # backing up does not free it
                opened = True
            elif min(gaps) < min(g_now, ARC_STALL_REVERSE_MIN_GAP_M):
                return False
        for ped in self.pedestrians:
            ppos = self._pedestrian_world_pos(ped)[0]
            if ppos is None or math.dist(ppos, pos) - reach > ARC_STALL_REVERSE_PED_GAP_M + 2.0:
                continue
            g_now = self._point_rect_gap(ppos, pos, heading, length, width) - PEDESTRIAN_RADIUS_M
            gaps = [self._point_rect_gap(ppos, p, h, length, width) - PEDESTRIAN_RADIUS_M
                    for p, h in probes]
            if ped.id in ped_blockers and g_now < ARC_STALL_REVERSE_PED_GAP_M:
                if gaps[0] <= g_now + 1e-6:
                    return False                  # backing up does not free them
                opened = True
            elif min(gaps) < min(g_now, ARC_STALL_REVERSE_PED_GAP_M):
                return False
        if not opened:
            return False
        vehicle.position = step_t
        vehicle.speed = 0.0
        vehicle.smoothed_speed_mps = 0.0
        return True

    def _hold_refused_turn(self, vehicle, stop_t, old_len, must_turn):
        """
        After a refused turn commit on a lane with NO straight-on movement
        at this junction, keep the vehicle just short of its stop line,
        stopped, so it retries the turn next tick instead of carrying on.

        The refusal branches clamp the vehicle to the stop line itself, and
        get_upcoming_stop treats a vehicle AT the line as past it, so the
        vehicle then drives on along its incoming lane. Where that lane
        continues through the junction that is the existing "refused turns
        go straight on" behaviour, unchanged. Where the lane ENDS at the
        junction it drove the vehicle into the middle of the box to the
        lane end and U-turned it there. Measured (2026-09-26, seed 7,
        70 v / 40 p): vehicle_0038 on lane_satama_2, refused at
        intersection_mid_n at 380.8 s, drove on at 6.51 m/s to 1.21 m from
        the junction centre and was then interlocked with vehicle_0007
        turning through the same box -- 237 s, to the end of the run.
        Reproduced on the accepted baseline engine as well: the defect is
        pre-existing; changed traffic timing reached it.

        Stopping from speed here is the engine's ordinary instantaneous
        braking (every hard 0.0 factor does the same); the vehicle
        re-accelerates at VEHICLE_MAX_ACCEL_MPS2 when the turn is allowed.

        Bounded by REFUSED_TURN_MAX_HOLD_S: a turn refused that long falls
        back to the pre-existing behaviour, so this hold can never be the
        permanent blocker itself.
        """
        if not must_turn or old_len <= 0:
            return
        # (lane, stop line, first refusal, latest refusal). A new episode
        # starts on another lane or stop line, or after a pause of more than
        # a second in the refusals (the vehicle turned, or left and came
        # back), so an old episode is never inherited.
        held = getattr(vehicle, 'refused_turn_hold', None)
        if (held is None or held[0] != vehicle.lane_id or held[1] != stop_t
                or self.time - held[3] > 1.0):
            held = (vehicle.lane_id, stop_t, self.time, self.time)
        else:
            held = (held[0], held[1], held[2], self.time)
        vehicle.refused_turn_hold = held
        if self.time - held[2] >= REFUSED_TURN_MAX_HOLD_S:
            self.refused_turn_hold_expiries += 1
            return
        vehicle.position = min(vehicle.position, stop_t - REFUSED_TURN_HOLD_M / old_len)
        vehicle.speed = 0.0
        vehicle.smoothed_speed_mps = 0.0
        self.refused_turn_holds += 1

    def _turn_arc_is_clear(self, vehicle):
        """
        True if `vehicle` can sweep its freshly-assigned turn arc without
        its real footprint reaching another vehicle's — or a pedestrian.

        Sampled along the arc using the same _resolve_vehicle_pose the
        renderer and every clearance check use, so what is validated is
        exactly the path the vehicle will be seen to take.

        Pedestrians are checked on the same samples, at the same
        body-to-body distance (see TURN_ARC_PEDESTRIAN_CLEARANCE_M for the
        traced collision that came of checking only vehicles). This is the
        right place for it rather than a speed factor: the transition puts
        the vehicle onto the curve in one step, so by the time any
        slowing-down logic runs, the vehicle has already arrived.

        Also refused: an arc whose sweep comes within
        TURN_ARC_SWEEP_CLEARANCE_M of the REMAINING arc of another vehicle
        already turning through the same junction. Checking only where the
        others are now missed two paths that cross: traced on seed 1234,
        70 v / 40 p (tests/test_stress_invariants.py), vehicle_0013 (left
        turn, satama_2 -> aleks_1) and vehicle_0041 (opposing movement,
        puisto_2 -> satama_1) waited at opposing reds at
        intersection_mid_n, were released by the same green, and committed
        their arcs on the same tick at 69.5 s -- each clear of where the
        other stood at the stop line, each across the other's path. They
        met mid-junction, every forward move closed the gap, so deadlock
        arbitration could grant neither a creep, and the arc release was
        (correctly) refused because each landing held the other: 108 s
        stuck and seven vehicles queued behind them. A vehicle already in
        the junction has the right of way over one that has not entered;
        the refused vehicle simply holds at its stop line and retries next
        tick.

        And refused: an arc whose sweep meets the path a MOVING vehicle
        going STRAIGHT through the same junction will drive while this
        vehicle is still on its arc (_through_traffic_paths) -- ordinary
        gap acceptance for a turn across opposing traffic. The arc-vs-arc
        check above cannot see a through vehicle: it has no arc. Traced
        (2026-09-26, seed 7, 70 v / 40 p, 620 s): vehicle_0061 on
        lane_aleks_2 committed a left turn onto lane_main_ns_1 at
        intersection_north at 194.8 s, 6.55 m/s, while vehicle_0054 on the
        opposing lane_aleks_1 drove straight through on the same green at
        6.6-9.5 m/s. Neither was in the box when the other entered, so the
        occupancy gate held nobody; they met 2.8 m from the centre and
        stopped 1.51 m apart, each the other's blocker, for the rest of the
        run (424 s). Pedestrian, signal and EVA factors were 1.0 throughout.
        """
        self._arc_refusal_reason: str | None = None
        arc = vehicle.turn_arc
        if not arc:
            return True
        start_t, end_t = arc.get('start_t'), arc.get('end_t')
        if start_t is None or end_t is None or end_t <= start_t:
            return True

        length, width = self._vehicle_dimensions(vehicle)
        others = []
        for other in self.vehicles:
            if other.id == vehicle.id:
                continue
            opos, oheading = self._resolve_vehicle_pose(other)
            if opos is None:
                continue
            olen, owid = self._vehicle_dimensions(other)
            others.append((opos, oheading, olen, owid))

        people = []
        for ped in self.pedestrians:
            ped_pos, _heading = self._pedestrian_world_pos(ped)
            if ped_pos is not None:
                people.append(ped_pos)

        # The remaining swept path of every other vehicle mid-arc through
        # this same junction (see the docstring's traced interlock).
        junction = arc.get('intersection_id')
        committed_paths = []
        for other in self.vehicles:
            o_arc = getattr(other, 'turn_arc', None)
            if (other.id == vehicle.id or not o_arc
                    or not getattr(other, 'turn_arc_gating', True)
                    or o_arc.get('intersection_id') != junction):
                continue
            o_start = max(other.position, o_arc['start_t'])
            o_end = o_arc['end_t']
            if o_end <= o_start:
                continue
            olen, owid = self._vehicle_dimensions(other)
            o_original = other.position
            poses = []
            try:
                for j in range(TURN_ARC_SWEEP_SAMPLES + 1):
                    other.position = o_start + (o_end - o_start) * (j / TURN_ARC_SWEEP_SAMPLES)
                    opos, oheading = self._resolve_vehicle_pose(other)
                    if opos is not None:
                        poses.append((opos, oheading, olen, owid))
            finally:
                other.position = o_original
                other.turn_arc = o_arc
            committed_paths.extend(poses)

        n_arc_poses = len(committed_paths)     # the rest are through traffic
        committed_paths.extend(self._through_traffic_paths(vehicle, arc, junction))
        self._arc_refusal_reason = None

        if not others and not people and not committed_paths:
            return True

        original = vehicle.position
        try:
            for i in range(TURN_ARC_SWEEP_SAMPLES + 1):
                vehicle.position = start_t + (end_t - start_t) * (i / TURN_ARC_SWEEP_SAMPLES)
                pos, heading = self._resolve_vehicle_pose(vehicle)
                if pos is None:
                    continue
                for opos, oheading, olen, owid in others:
                    gap = self._rect_rect_gap(pos, heading, length, width,
                                              opos, oheading, olen, owid)
                    if gap < TURN_ARC_SWEEP_CLEARANCE_M:
                        return False
                for k, (opos, oheading, olen, owid) in enumerate(committed_paths):
                    gap = self._rect_rect_gap(pos, heading, length, width,
                                              opos, oheading, olen, owid)
                    if gap < TURN_ARC_SWEEP_CLEARANCE_M:
                        self._arc_refusal_reason = ('committed_arc' if k < n_arc_poses
                                                    else 'through_traffic')
                        return False
                for ped_pos in people:
                    gap = self._point_rect_gap(ped_pos, pos, heading,
                                               length, width)
                    if gap - PEDESTRIAN_RADIUS_M < TURN_ARC_PEDESTRIAN_CLEARANCE_M:
                        return False
        finally:
            vehicle.position = original
            # Restore the arc itself, not just the position. The last
            # sample sits exactly at end_t, and _resolve_vehicle_pose
            # self-clears an arc once position >= end_t -- so sampling the
            # arc used to DELETE it. Every turn that passed this check lost
            # its arc on the same tick it was created, which (a) snapped the
            # rendered pose 10-17 m from the stop line to the landing point
            # (measured: 101 of 103 lane changes in a 120 s run jumped more
            # than 2 m in one tick, worst 17.41 m), and (b) silently
            # disabled every rule gated on `turn_arc is not None` --
            # _turn_clearance_factor, _turning_self_clearance_factor and
            # _turning_pedestrian_clearance_factor, each written in
            # response to a measured collision.
            vehicle.turn_arc = arc
        return True

    def _through_traffic_paths(self, vehicle, arc, junction_id):
        """
        Poses (pos, heading, length, width) along the path each MOVING
        vehicle driving STRAIGHT through `junction_id` will cover while
        `vehicle` sweeps its arc: from where it is now, along its own lane,
        for (its speed x (arc time + THROUGH_TRAFFIC_MARGIN_S)).

        Arc time is the arc's lane span at the turning vehicle's current
        speed (floored at THROUGH_TRAFFIC_MIN_TURN_SPEED_MPS, since the
        vehicle is committing from the stop line). Only vehicles whose
        next stop is this junction and whose own movement there is
        straight on, or which are already inside the box on a straight
        path, are projected; vehicles on arcs are the arc-vs-arc check's,
        and stationary ones are already tested where they stand.
        """
        rn = self.road_network
        junction = rn.get_intersection(junction_id)
        if junction is None:
            return []
        lane = rn.get_lane(vehicle.lane_id)
        road = rn.get_road(lane.road_id) if lane else None
        L = rn.get_road_length(road) if road else 0.0
        if L <= 0:
            return []
        span_m = max(0.0, (arc['end_t'] - arc['start_t']) * L)
        # The arc is driven at the vehicle's own speed along its LENGTH
        # (vk.arc_rate_scale), so that -- not its lane span -- is how long
        # the turning vehicle is in the way.
        span_m = max(span_m, arc.get('length_m') or 0.0)
        v_turn = max(abs(self._vehicle_speed_mps(vehicle)), THROUGH_TRAFFIC_MIN_TURN_SPEED_MPS)
        horizon_s = span_m / v_turn + THROUGH_TRAFFIC_MARGIN_S
        jpos = junction.position
        paths = []
        for other in self.vehicles:
            if other.id == vehicle.id or getattr(other, 'turn_arc', None):
                continue
            speed = abs(self._vehicle_speed_mps(other))
            if speed < THROUGH_TRAFFIC_MIN_SPEED_MPS:
                continue
            olane = rn.get_lane(other.lane_id)
            oroad = rn.get_road(olane.road_id) if olane else None
            oL = rn.get_road_length(oroad) if oroad else 0.0
            if oL <= 0:
                continue
            reach_m = speed * horizon_s
            opos, _oh = self._resolve_vehicle_pose(other)
            if opos is None or math.hypot(opos[0] - jpos[0], opos[1] - jpos[1]) > (
                    reach_m + INTERSECTION_ZONE_RADIUS_M):
                continue
            up = rn.get_upcoming_stop(other.lane_id, other.position)
            if up is not None and up[0] == junction_id:
                if other.lane_id == arc.get('from_lane'):
                    # Still short of the line on the lane this vehicle is
                    # turning OUT of: it is behind this vehicle, following
                    # it, and cannot reach the arc before this vehicle has
                    # left it. Projecting it "through" refused the turn for
                    # the turning vehicle's own follower (2026-11-16,
                    # `discharge`: a left-turner stopped dead at its line
                    # from 4.2 m/s because the car behind it was moving).
                    continue
                if self._select_outgoing_lane(junction, other.lane_id, other.id) != other.lane_id:
                    continue       # it will turn: its own commit check handles it
            else:
                # Past its stop line for this junction (straight on -- a
                # turn would have moved it onto another lane) and not yet
                # out of the far side of the box.
                last = rn.get_last_stop(other.lane_id, other.position)
                if last is None or last[0] != junction_id:
                    continue
                base_t = rn.lane_frame_t(olane, oroad, jpos)
                if other.position > base_t + INTERSECTION_ZONE_RADIUS_M / oL:
                    continue
            olen, owid = self._vehicle_dimensions(other)
            end_t = min(0.999, other.position + reach_m / oL)
            for j in range(1, TURN_ARC_SWEEP_SAMPLES + 1):
                t = other.position + (end_t - other.position) * (j / TURN_ARC_SWEEP_SAMPLES)
                ppos, pheading = self._landing_pose(other, other.lane_id, t)
                if ppos is not None:
                    paths.append((ppos, pheading, olen, owid))
        return paths

    def _lane_direction_vector(self, lane):
        """
        Unit [dx, dz] a lane actually points in, i.e. the same direction
        vehicle.position moving forward on it actually travels.

        Flipped for 'backward' lanes, matching _lane_world_pos: that
        method samples a backward lane's own (reverse-stored) centerline
        straight at fraction `position` with no counter-flip, so as
        position increases a backward lane's vehicles physically travel
        road.end -> road.start — the opposite of a forward lane's
        road.start -> road.end. This function must agree, since its
        result feeds _select_outgoing_lane's left/right classification
        and the turn-arc tangent handles (in_dir/out_dir): both need the
        direction a vehicle is ACTUALLY heading on this lane, not the
        shared road's own start->end axis.

        (An earlier version of this function did not flip, to match an
        earlier version of _lane_world_pos that flipped `position` itself
        and so, composed with the reversed centerline storage, made every
        lane — forward or backward — kinematically travel road.start ->
        road.end: no real opposing traffic anywhere on the map. See
        _lane_world_pos's docstring for that history. Now that
        _lane_world_pos no longer flips, this function's own flip is what
        keeps the two in agreement.)
        """
        road = self.road_network.get_road(lane.road_id)
        if road is None:
            return None
        dx = road.end[0] - road.start[0]
        dz = road.end[1] - road.start[1]
        length = math.hypot(dx, dz)
        if length <= 0:
            return None
        if getattr(lane, 'direction', None) == 'backward':
            dx, dz = -dx, -dz
        return (dx / length, dz / length)

    def _lane_has_room_past_intersection(self, lane, intersection):
        """
        True if `lane`'s road extends at least TURN_ARC_DISTANCE_M past
        `intersection`'s own position on it, in `lane`'s OWN
        direction-of-travel frame (own_t=1 = the lane's own finish — see
        RoadNetwork.lane_frame_t), so a candidate outgoing lane whose road
        effectively ends right at this intersection has no room for a
        vehicle turning onto it here to actually travel — see
        _select_outgoing_lane's use of this.
        """
        road = self.road_network.get_road(lane.road_id)
        if road is None:
            return False
        road_length = self.road_network.get_road_length(road)
        if road_length <= 0:
            return False
        base_t = self.road_network.lane_frame_t(lane, road, intersection.position)
        return (1.0 - base_t) * road_length >= TURN_ARC_DISTANCE_M

    def _select_outgoing_lane(self, intersection, incoming_lane_id, vehicle_id):
        """
        Deterministically classify and pick a straight/left/right outgoing
        lane for `vehicle_id` arriving on `incoming_lane_id` at
        `intersection`.

        Map data check (per task requirement #1): this map has no explicit
        turn-lane geometry, only incoming_lanes/outgoing_lanes id lists.
        But each lane does carry a 'direction' tag ('forward'/'backward')
        alongside its parent road's start/end vector, which is enough to
        derive a real travel-direction vector per lane (see
        _lane_direction_vector). Classification:
          - straight: incoming_lane_id itself (already in outgoing_lanes)
            — this map's through-lanes span past the intersection, so
            "straight" is simply "no lane change", never a turn.
          - left/right: for every other outgoing lane NOT on the incoming
            lane's own road (same-road candidates are the reverse-direction
            pair lane, i.e. a u-turn, and are excluded), first require the
            DOT product with the incoming direction to clear
            MAX_TURN_ANGLE_DEG — a lane pointing back the way the vehicle
            came is a u-turn even when it belongs to a different road, as
            happens here where two collinear roads meet — then take the 2D
            cross product. cross > 0 -> left, cross < 0 -> right (standard
            x=east/z=north orientation, verified against this map's actual
            coordinates).

        The vehicle then picks a movement deterministically from whichever
        of {straight, left, right} are actually available at this
        intersection (sum-of-char-codes hash of vehicle_id + intersection
        id, no randomness, stable for the whole traversal since it's a
        pure function of fixed ids) — so a mix of straight/left/right
        movements occurs across vehicles without ever recomputing mid-turn.

        Known limitation: this map's vehicle rendering derives position
        from the parent ROAD's start->end vector only (shared by both
        lanes of a road), not the per-lane direction — a pre-existing
        simplification in _get_vehicle_world_pos/get_state, unrelated to
        this change. get_state()'s rotation calc has been adjusted to
        honor lane.direction so left vs right turns face the correct way
        on screen; vehicle *position* interpolation is untouched (left
        untouched deliberately — reversing it would ripple into the
        signal-stop/following/preemption distance math shared by every
        lane, which is out of scope for this change).
        """
        movements = self._legal_movements(intersection, incoming_lane_id)
        if not movements:
            return None  # no valid outgoing lane at all -> caller falls back to recycle
        guided = self._emergency_guided_movement(vehicle_id, intersection,
                                                 movements)
        if guided is not None:
            return guided
        preferred = self._ai_route_choice(vehicle_id, intersection, movements)
        if preferred is not None:
            return preferred

        if self._turn_weights:
            # Measured turning shares, renormalised over the movements this
            # approach actually offers. Still a pure function of the two ids
            # (crc32, not hash(), so it is stable across processes), so every
            # caller -- prediction, conflict checks, the transition itself --
            # keeps agreeing on what this vehicle will do here.
            weighted = [(lane_id, self._turn_weights.get(name, 0.0))
                        for name, lane_id in movements]
            total = sum(w for _l, w in weighted)
            if total > 0:
                u = zlib.crc32(f"{vehicle_id}|{intersection.id}".encode()) / 2**32
                acc = 0.0
                for lane_id, w in weighted:
                    acc += w / total
                    if u < acc:
                        return lane_id
                return weighted[-1][0]

        seed = sum(ord(c) for c in str(vehicle_id)) + sum(ord(c) for c in str(intersection.id))
        return movements[seed % len(movements)][1]

    def _record_turn_movement(self, intersection, incoming_lane_id, outgoing_lane_id):
        """
        Count the movement a vehicle actually took at a stop line -- over
        all crossings, and separately at approaches offering all three
        movements. The latter is what a measured four-way junction compares
        against: on approaches where the map forces a turn (T-junctions,
        road ends) no turn weighting can produce 'straight'.
        """
        if outgoing_lane_id is None:
            return
        movements = self._legal_movements(intersection, incoming_lane_id)
        offered = {n for n, _l in movements}
        if outgoing_lane_id == incoming_lane_id:
            name = 'straight'
        else:
            name = next((n for n, lane_id in movements
                         if lane_id == outgoing_lane_id), None)
        if name not in self.turn_movements:
            return
        self.turn_movements[name] += 1
        self.turn_crossings['total'] += 1
        if 'straight' in offered:
            self.turn_crossings['straight_offered'] += 1
        if offered >= {'straight', 'left', 'right'}:
            self.turn_movements_four_way[name] += 1

    def _reset_turn_counters(self):
        self.turn_movements = {'straight': 0, 'left': 0, 'right': 0}
        self.turn_movements_four_way = {'straight': 0, 'left': 0, 'right': 0}
        self.turn_crossings = {'total': 0, 'straight_offered': 0}

    def set_turn_weights(self, weights):
        """
        Set (or, with None/{}, clear) straight/left/right weights for the
        turn choice at junctions. Weights are normalised; a movement an
        approach does not offer simply drops out there.
        """
        if not weights:
            self._turn_weights = None
            return None
        allowed = {'straight', 'left', 'right'}
        unknown = sorted(set(weights) - allowed)
        if unknown:
            raise ValueError(f"unknown movement(s) {unknown}; allowed: "
                             f"{sorted(allowed)}")
        clean = {k: float(w) for k, w in weights.items() if float(w) > 0}
        total = sum(clean.values())
        if total <= 0:
            raise ValueError("turn weights have no positive weight")
        self._turn_weights = {k: w / total for k, w in clean.items()}
        return dict(self._turn_weights)

    def _legal_movements(self, intersection, incoming_lane_id):
        """
        [(name, lane_id)] of every movement _select_outgoing_lane may choose
        at `intersection` from `incoming_lane_id` right now: straight when
        the lane continues and has room, left/right onto other roads' lanes
        with room past the junction, never a U-turn. Extracted verbatim
        (2026-09-28) so the AI route validator checks legality against the
        engine's own set rather than a copy of it; [] when there is none.
        """
        outgoing = getattr(intersection, 'outgoing_lanes', []) or []
        if not outgoing:
            return []

        incoming_lane = self.road_network.get_lane(incoming_lane_id)
        if incoming_lane is None:
            return []
        incoming_dir = self._lane_direction_vector(incoming_lane)

        movements = []  # [(name, lane_id), ...]
        if incoming_lane_id in outgoing and self._lane_has_room_past_intersection(incoming_lane, intersection):
            # Same "has room past" gate already applied to left/right
            # candidates below: an incoming lane whose own road physically
            # ends at this intersection (a former dead end now folded into
            # a T-junction — own_t~1, no room past) must never be offered
            # as a 'straight' target either. Without this, a vehicle whose
            # deterministic hash happened to pick 'straight' here would
            # sail past its own road's real end, overshoot position > 1.0
            # with no lane change recorded, and fall into the legacy
            # dead-end recycle path (U-turn onto the reverse lane) instead
            # of actually turning onto the connecting road -- confirmed via
            # trace as the direct cause of a same-lane rear-end collision:
            # the U-turned vehicle landed right on top of another vehicle
            # already stopped near that lane's own start.
            movements.append(('straight', incoming_lane_id))

        if incoming_dir is not None:
            for lane_id in outgoing:
                if lane_id == incoming_lane_id:
                    continue
                lane = self.road_network.get_lane(lane_id)
                if lane is None or lane.road_id == incoming_lane.road_id:
                    continue  # same road as incoming = reverse-direction pair (u-turn)
                out_dir = self._lane_direction_vector(lane)
                if out_dir is None:
                    continue
                if not self._lane_has_room_past_intersection(lane, intersection):
                    # This lane's own road ends (in travel direction) at or
                    # right after this intersection's position on it — e.g.
                    # a road that terminates in a T-junction here. Picking
                    # it as a turn TARGET would anchor the vehicle at
                    # ~t=1.0 with nowhere left to travel, so it never
                    # actually clears the conflict zone (confirmed via soak
                    # trace as the direct cause of a genuine footprint
                    # overlap at intersection_corner_ne: a vehicle turned
                    # onto lane_aleks_2, whose road ends exactly at that
                    # intersection, and sat pinned there while crossing
                    # traffic passed through). Such a lane is only ever a
                    # valid *approach* to this intersection, never a target
                    # to turn onto here.
                    continue
                # Reject U-turns before classifying. The cross product
                # below is a sine and is blind to direction reversal: a
                # lane pointing back the way the vehicle came produces a
                # small POSITIVE cross and was accepted as a 'left' turn,
                # routing the vehicle head-on into oncoming traffic (see
                # MAX_TURN_ANGLE_DEG). The dot product is the cosine and
                # is exactly the missing test.
                dot = incoming_dir[0] * out_dir[0] + incoming_dir[1] * out_dir[1]
                if dot < math.cos(math.radians(MAX_TURN_ANGLE_DEG)):
                    continue  # doubles back — a U-turn, not a turn

                cross = incoming_dir[0] * out_dir[1] - incoming_dir[1] * out_dir[0]
                if cross > 1e-6:
                    movements.append(('left', lane_id))
                elif cross < -1e-6:
                    movements.append(('right', lane_id))


        return movements

    def _ai_route_choice(self, vehicle_id, intersection, movements):
        """
        The locked AI route preference for this vehicle at this junction,
        if its lane is STILL among the legal `movements`; else None (the
        ordinary hash decides). Pure given the registry, which the executor
        writes once per (vehicle, junction) and never changes -- and the
        preference is part of _predicted_turn_path's cache key.
        """
        if not self.ai_route_preferences:
            return None
        pref = self.ai_route_preferences.get((vehicle_id, intersection.id))
        if pref is None:
            return None
        for _name, lane_id in movements:
            if lane_id == pref["to_lane"]:
                return lane_id
        return None

    def _emergency_guided_movement(self, vehicle_id, intersection, movements):
        """
        For a vehicle on an active emergency MISSION, the movement out of
        `intersection` that takes it nearest its target; None for everyone
        else (who keep the deterministic hash unchanged).

        THE DEFECT THIS FIXES, measured 2026-09-27. Before it, nothing in the
        simulation steered an ambulance towards the place it had been sent.
        `spawn_emergency_response` drops it on a lane that approaches the
        target junction, and from then on it picked straight/left/right from
        a hash of its own id — the same rule as every other car. It arrived
        only when that fixed walk happened to pass within
        EMERGENCY_ARRIVAL_RADIUS_M of the target, which it usually did
        because it starts on an approach to it, and did NOT when an
        intermediate junction on that approach turned it off first.

        That is the unexplained browser non-arrival recorded as limitation 8
        of the 2026-09-26 pass: the mission ran to the
        EMERGENCY_MAX_MISSION_S ceiling having never arrived, with no error,
        because the ambulance had simply driven somewhere else. Reproduced
        deterministically and headlessly by tools/emergency_arrival_sweep.py
        (see that tool for the seeds).

        Scoring: each candidate outgoing lane is sampled at a few points
        along the stretch it would actually drive (from the junction
        forward), and the candidate whose nearest sample is closest to the
        target wins. Sampling the lane rather than its far end is what makes
        a lane that PASSES the target beat one that merely ends nearer it.

        Purity. This must stay a pure function of fixed ids and map geometry:
        `_predicted_turn_path` caches its result per (vehicle, lane,
        junction), the ICA layer predicts with it, and the independent
        detector projects with it. The mission target is fixed for the life
        of the mission, and nothing here is written, so every caller still
        gets the same answer for the same state.

        Ties, and why there is a hash fallback at all: with no mission, or a
        target this junction cannot be scored against, the ordinary hash
        stands. A tie is broken by the movement order, which is fixed.
        """
        mission = self.emergency_missions.get(vehicle_id)
        if mission is None or mission.state not in ('RESPONDING',):
            return None
        target = mission.target_pos
        if not target:
            return None
        rn = self.road_network
        best = None
        for _name, lane_id in movements:
            lane = rn.get_lane(lane_id)
            road = rn.get_road(lane.road_id) if lane else None
            road_len = rn.get_road_length(road) if road else 0.0
            if lane is None or road is None or road_len <= 0:
                continue
            base_t = rn.lane_frame_t(lane, road, intersection.position)
            nearest = None
            for ahead_m in EMERGENCY_ROUTE_SAMPLE_M:
                frac = base_t + ahead_m / road_len
                if frac > 1.0:
                    break
                point = self._lane_world_pos(lane, road, frac)
                d = math.hypot(point[0] - target[0], point[1] - target[1])
                if nearest is None or d < nearest:
                    nearest = d
            if nearest is None:
                continue
            if best is None or nearest < best[0]:
                best = (nearest, lane_id)
        return best[1] if best is not None else None

    # ------------------------------------------------------------------ #
    # PRIVATE — ICA CONFLICT DETECTION (Phase 12)                        #
    # ------------------------------------------------------------------ #

    def _vehicle_speed_mps(self, vehicle):
        """
        Convert vehicle.speed — a fraction of its current lane's road
        length per second, the native unit `position`/`speed` are always
        expressed in (see _following_speed_factor's identical gap_m
        conversion) — into metres/second.
        """
        lane = self.road_network.get_lane(vehicle.lane_id)
        if lane is None:
            return 0.0
        road = self.road_network.get_road(lane.road_id)
        if road is None:
            return 0.0
        road_length = self.road_network.get_road_length(road)
        return vehicle.speed * road_length

    def _predict_vehicle_path(self, vehicle, stop_t, current_pos, intersection):
        """
        Predict the short polyline a vehicle will trace through
        `intersection`: current position -> stop line -> a point
        ICA_PATH_LOOKAHEAD_M down its predicted outgoing lane.

        Read-only prediction: reuses _select_outgoing_lane, the exact pure
        function _try_intersection_transition calls once the vehicle
        actually arrives, so the forecast straight/left/right movement is
        always consistent with what the vehicle will really do — no second
        routing/movement system.

        stop_point is sampled on the vehicle's own lane's offset centerline
        (_lane_world_pos), matching current_pos (from _resolve_vehicle_pose,
        same source). Using the shared, unoffset road line here instead
        would pull two straight-through vehicles on physically parallel
        opposite lanes back onto a single shared point at the stop line,
        making their predicted paths falsely appear to cross there.
        """
        lane = self.road_network.get_lane(vehicle.lane_id)
        if lane is None:
            return None
        road = self.road_network.get_road(lane.road_id)
        if road is None:
            return None
        stop_point = self._lane_world_pos(lane, road, stop_t)

        outgoing_lane_id = self._select_outgoing_lane(intersection, vehicle.lane_id, vehicle.id)
        outgoing_lane = self.road_network.get_lane(outgoing_lane_id) if outgoing_lane_id else None
        outgoing_road = self.road_network.get_road(outgoing_lane.road_id) if outgoing_lane else None
        out_dir = self._lane_direction_vector(outgoing_lane) if outgoing_lane else None
        if out_dir is None:
            out_dir = self._lane_direction_vector(lane)  # straight-through / fallback
        if out_dir is None:
            return [current_pos, stop_point]

        # Sample the exit point on the OUTGOING lane's own offset
        # centerline — the same anchoring _try_intersection_transition
        # uses for the real rendered turn arc — rather than projecting
        # stop_point (on the INCOMING lane's own offset) forward along
        # out_dir, which for a turning vehicle lands the predicted leg on
        # neither lane's true line and can miss a genuine crossing (or
        # manufacture a false one) once incoming/outgoing lanes have
        # distinct lateral offsets.
        if outgoing_lane is not None and outgoing_road is not None:
            out_len = self.road_network.get_road_length(outgoing_road)
            out_base_t = self.road_network.lane_frame_t(outgoing_lane, outgoing_road, intersection.position)
            end_fraction = min(out_base_t + ICA_PATH_LOOKAHEAD_M / out_len, 0.99) if out_len > 0 else out_base_t
            exit_point = self._lane_world_pos(outgoing_lane, outgoing_road, end_fraction)
        else:
            exit_point = [
                stop_point[0] + out_dir[0] * ICA_PATH_LOOKAHEAD_M,
                stop_point[1] + out_dir[1] * ICA_PATH_LOOKAHEAD_M,
            ]
        return [current_pos, stop_point, exit_point]

    @staticmethod
    def _segment_intersection_point(p1, p2, p3, p4):
        """
        Standard 2D segment-intersection test: returns the [x, z] point
        where segment p1->p2 crosses segment p3->p4, or None if they don't
        cross within both segments' bounds.

        Parallel/collinear segments (denom ~ 0) return None — this is what
        correctly excludes two straight-through vehicles on the same
        road's opposing lanes (their predicted paths run along the exact
        same line, not a real crossing) without any special-casing.
        """
        x1, y1 = p1[0], p1[1]
        x2, y2 = p2[0], p2[1]
        x3, y3 = p3[0], p3[1]
        x4, y4 = p4[0], p4[1]

        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-9:
            return None

        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        u = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / denom
        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            return [x1 + t * (x2 - x1), y1 + t * (y2 - y1)]
        return None

    def _path_crossing_point(self, path_a, path_b):
        """First point where any leg of predicted path A crosses any leg
        of predicted path B, or None if their paths never cross."""
        for i in range(len(path_a) - 1):
            for j in range(len(path_b) - 1):
                point = self._segment_intersection_point(
                    path_a[i], path_a[i + 1], path_b[j], path_b[j + 1]
                )
                if point is not None:
                    return point
        return None

    def _resolve_ica_priority(self, v_a, ttc_a, v_b, ttc_b):
        """
        Deterministically pick which of a genuinely conflicting pair
        proceeds (winner, becomes ICA sender_uid) and which yields (loser,
        becomes ICA receiver_uid and gets its speed reduced) — so a single
        conflict never brakes both vehicles.

        Priority, in order:
          1. an emergency vehicle always wins (reuses the existing
             `vehicle.type == 'emergency'` flag already used by the EVA
             yield logic above — no new emergency system).
          2. a vehicle whose own signal is effectively green/committed
             right now (_signal_speed_factor == 1.0, the same function
             the per-vehicle loop already uses) outranks one still being
             told to slow for its own red/yellow light.
          3. otherwise, whichever vehicle reaches the crossing point
             sooner (lower TTC) has priority.
          4. tie-break on vehicle id, so the outcome is stable even when
             every prior factor is identical.
        """
        def rank(v, ttc):
            emergency_rank = 0 if getattr(v, 'type', None) == 'emergency' else 1
            signal_rank = 0 if self._signal_speed_factor(v) >= 0.999 else 1
            return (emergency_rank, signal_rank, ttc, str(v.id))

        if rank(v_a, ttc_a) <= rank(v_b, ttc_b):
            return v_a, v_b
        return v_b, v_a

    def _detect_ica_conflicts(self):
        """
        Real intersection-conflict detection, replacing the old "both
        within ICA_RANGE_M of the same intersection" heuristic with actual
        trajectory-crossing + time-to-conflict (TTC) prediction.

        Algorithm:
          1. For every vehicle, resolve its very next stop line (reusing
             _get_upcoming_signal, the same lookup traffic-signal
             compliance uses). It's an "approaching" candidate for that
             intersection only if it's within ICA_CONFLICT_RANGE_M of the
             line and moving at or above ICA_MIN_SPEED_MPS — a near-
             stationary vehicle (e.g. queued at red) poses no near-term
             conflict, which is what keeps Case 6/8 (vehicles safely
             stopped at red) from ever tripping a false alert.

             Phase 14 fix: a vehicle mid-turn-arc (vehicle.turn_arc set —
             see _try_intersection_transition) is instead treated as
             occupying THAT intersection's conflict zone directly, using
             its live position and the arc's own end point as a synthetic
             one-leg path. Before this, once a vehicle crossed its stop
             line and switched onto the outgoing lane, _get_upcoming_signal
             immediately started looking for its *next* intersection —
             dropping it out of ICA candidacy for the one it was still
             physically sweeping through for the next ~TURN_ARC_DISTANCE_M
             of travel. A second vehicle still approaching fast on another
             leg (e.g. an emergency vehicle at speed) was then invisible to
             this detector for that whole window, which is what let two
             vehicles' real footprints actually overlap (confirmed via a
             300s/24-vehicle soak trace: every genuine footprint-overlap
             collision had an empty active-ICA list at the moment of
             impact, always a turning vehicle vs. a fast through vehicle
             on a different approach at the same intersection).
          2. For every pair of approaching/occupying vehicles at the same
             intersection (skipping pairs already on the same lane — that
             is a following relationship, not a crossing one), predict
             each vehicle's short path (_predict_vehicle_path) and test
             whether the two paths actually cross (_path_crossing_point).
             Parallel/same-direction/opposing-straight approaches never
             cross here, so Case 1 (parallel lanes) is excluded by
             geometry, not a special rule.
          3. For a crossing pair, each vehicle's TTC is its straight-line
             distance to the crossing point divided by its current speed.
             The pair is only a dangerous conflict — and only then
             generates an ICA / yield response — when the sooner vehicle's
             TTC is within ICA_MAX_TTC_S and the two TTCs are within
             ICA_MAX_TIME_DIFFERENCE_S of each other (Case 2, safely
             separated in time, is excluded here).
          4. The losing vehicle (_resolve_ica_priority) gets a speed
             multiplier that ramps smoothly from 1.0 down to
             ICA_YIELD_FACTOR_FLOOR as severity (how close the TTCs and
             the timing both are) increases — never a hard stop. An
             emergency vehicle is never assigned a multiplier here, even
             if some tie-break made it the "loser" record for messaging
             purposes, so Phase 11's emergency priority is never
             overridden.

        Returns:
            (yield_factors, conflicts)
              yield_factors : dict vehicle_id -> speed multiplier in
                  [ICA_YIELD_FACTOR_FLOOR, 1.0]. Absent = no ICA-driven
                  slowdown this tick.
              conflicts     : list of dicts (sender_uid, receiver_uid,
                  intersection_id, pos, ttc_s, time_difference_s,
                  severity) — the single source of truth get_state() turns
                  into ICA messages (see Phase 12 class docstring note).
        """
        yield_factors = {}
        conflicts = []

        paths_by_intersection = {}
        for v in self.vehicles:
            pos, heading = self._resolve_vehicle_pose(v)
            if pos is None:
                continue
            speed_mps = self._vehicle_speed_mps(v)
            if speed_mps < ICA_MIN_SPEED_MPS:
                continue

            arc = getattr(v, 'turn_arc', None)
            if arc is not None:
                # Still occupying the intersection it just turned at (see
                # Phase 14 fix note above) — path is just where it is now
                # to where the arc ends, no stop-line leg (already past it).
                intersection_id = arc.get('intersection_id')
                if intersection_id is not None:
                    path = [pos, list(arc['e'])]
                    paths_by_intersection.setdefault(intersection_id, []).append((v, speed_mps, pos, path))
                continue  # mid-turn is unambiguous; skip the straight-through checks below

            # Approaching candidate: an upcoming stop line within range.
            upcoming = self._get_upcoming_signal(v)
            if upcoming is not None:
                intersection_id, t, dist_m = upcoming
                if dist_m <= ICA_CONFLICT_RANGE_M:
                    if intersection_id == getattr(v, 'last_transition_intersection_id', None):
                        # Edge case: this vehicle already turned at THIS
                        # exact intersection and get_upcoming_stop is still
                        # returning it as "ahead" — only possible when the
                        # outgoing lane's own stop-line projection sits at
                        # (or the position clamp left it just short of) the
                        # lane's t=1 end, i.e. an intersection sitting at
                        # its outgoing road's own endpoint (this map:
                        # intersection_corner_ne on road_aleksanterinkatu).
                        # Calling _predict_vehicle_path here would make it
                        # pick ANOTHER outgoing lane as if arriving fresh —
                        # a real, confirmed miss (soak trace: two straight
                        # vehicles' predicted paths crossed nowhere because
                        # one was wrongly re-routed as a second turn).
                        # Just continue straight in the direction it's
                        # already facing, projected in world space rather
                        # than sampled from lane geometry — lane-position
                        # sampling degenerates right at this exact boundary
                        # (t=1 IS the road's physical end here, so
                        # "TURN_ARC_DISTANCE_M further down the lane" has
                        # nowhere to go and collapses to the vehicle's own
                        # current point, a zero-length path that can never
                        # register as crossing anything — confirmed via
                        # soak trace as the reason this branch alone didn't
                        # fix the corner_ne miss).
                        end_point = [
                            pos[0] + math.cos(heading) * TURN_ARC_DISTANCE_M,
                            pos[1] + math.sin(heading) * TURN_ARC_DISTANCE_M,
                        ]
                        path = [pos, end_point]
                        paths_by_intersection.setdefault(intersection_id, []).append((v, speed_mps, pos, path))
                    else:
                        intersection = self.road_network.get_intersection(intersection_id)
                        if intersection is not None:
                            path = self._predict_vehicle_path(v, t, pos, intersection)
                            if path is not None:
                                paths_by_intersection.setdefault(intersection_id, []).append((v, speed_mps, pos, path))

            # Occupying candidate: a straight-through vehicle (no turn_arc,
            # since going straight never changes lane_id — see
            # _select_outgoing_lane) that crossed a stop line within the
            # last TURN_ARC_DISTANCE_M of travel is still physically
            # clearing that intersection's footprint, mirroring the
            # turn_arc branch above for non-turning traffic. Without this,
            # a straight-through vehicle dropped out of ICA candidacy for
            # an intersection the instant it crossed that intersection's
            # own stop line — even though it was still inside the
            # conflict box for the crossing road's width — which is what
            # let a genuine footprint-overlap collision through undetected
            # in a soak trace (two straight-through vehicles on
            # perpendicular approaches, neither flagged, both already just
            # past their respective stop lines at intersection_corner_ne).
            last = self.road_network.get_last_stop(v.lane_id, v.position)
            if last is not None:
                last_intersection_id, last_t = last
                lane = self.road_network.get_lane(v.lane_id)
                road = self.road_network.get_road(lane.road_id) if lane else None
                road_length = self.road_network.get_road_length(road) if road else 0.0
                if road_length > 0:
                    cleared_m = (v.position - last_t) * road_length
                    if 0.0 <= cleared_m <= TURN_ARC_DISTANCE_M:
                        end_fraction = min(last_t + TURN_ARC_DISTANCE_M / road_length, 0.999)
                        end_point = self._lane_world_pos(lane, road, end_fraction)
                        path = [pos, end_point]
                        paths_by_intersection.setdefault(last_intersection_id, []).append((v, speed_mps, pos, path))

        for intersection_id, paths in paths_by_intersection.items():
            if len(paths) < 2:
                continue

            for i in range(len(paths)):
                for j in range(i + 1, len(paths)):
                    v_a, speed_a, pos_a, path_a = paths[i]
                    v_b, speed_b, pos_b, path_b = paths[j]
                    if v_a.lane_id == v_b.lane_id:
                        continue  # same lane -> following, not a crossing conflict

                    point = self._path_crossing_point(path_a, path_b)
                    if point is None:
                        continue  # non-converging trajectories -> no conflict

                    dist_a = math.hypot(point[0] - pos_a[0], point[1] - pos_a[1])
                    dist_b = math.hypot(point[0] - pos_b[0], point[1] - pos_b[1])
                    ttc_a = dist_a / speed_a
                    ttc_b = dist_b / speed_b

                    min_ttc = min(ttc_a, ttc_b)
                    if min_ttc > ICA_MAX_TTC_S:
                        continue  # too far out to act on yet

                    time_diff = abs(ttc_a - ttc_b)
                    if time_diff > ICA_MAX_TIME_DIFFERENCE_S:
                        continue  # safely separated in time

                    severity_time    = max(0.0, 1.0 - time_diff / ICA_MAX_TIME_DIFFERENCE_S)
                    severity_urgency = max(0.0, 1.0 - min_ttc / ICA_MAX_TTC_S)
                    severity = max(0.0, min(1.0, 0.5 * severity_time + 0.5 * severity_urgency))

                    # Awareness gate. With V2X the two vehicles exchange
                    # their intent over the radio; without it, the yielding
                    # vehicle can only act on what it can SEE of the other.
                    #
                    # The V2X-enabled reach is deliberately wider than any
                    # conflict this detector can produce (both vehicles are
                    # already within ICA_CONFLICT_RANGE_M of the same stop
                    # line, so they are at most ~2x that apart), which makes
                    # the gate a no-op under the default ideal channel and
                    # leaves existing behaviour exactly as it was.
                    separation_m = math.hypot(pos_a[0] - pos_b[0],
                                              pos_a[1] - pos_b[1])
                    ica_reach = self.v2x_channel.awareness_range_m(
                        "ICA", ICA_CONFLICT_RANGE_M * 2.0)
                    if separation_m > ica_reach:
                        continue  # neither party is aware of the other

                    winner, loser = self._resolve_ica_priority(v_a, ttc_a, v_b, ttc_b)
                    loser_ttc = ttc_a if loser is v_a else ttc_b

                    factor = 1.0 - severity * (1.0 - ICA_YIELD_FACTOR_FLOOR)
                    factor = max(ICA_YIELD_FACTOR_FLOOR, min(1.0, factor))
                    if getattr(loser, 'type', None) != 'emergency':
                        yield_factors[loser.id] = min(yield_factors.get(loser.id, 1.0), factor)

                    conflicts.append({
                        "sender_uid":        winner.id,
                        "receiver_uid":      loser.id,
                        "intersection_id":   intersection_id,
                        "pos":               [round(point[0], 3), round(point[1], 3)],
                        "ttc_s":             round(loser_ttc, 2),
                        "time_difference_s": round(time_diff, 2),
                        "severity":          round(severity, 2),
                    })

        return yield_factors, conflicts

    def _vehicles_within_range(self, origin_pos, range_m, vehicle_positions,
                               exclude_uid=None):
        """
        Return a list of vehicle uids whose world position is within range_m
        of origin_pos.

        Args:
            origin_pos       : [x, z] world position of the sender
            range_m          : radius in metres
            vehicle_positions: dict of uid → [x, z]  (pre-built in get_state)
            exclude_uid      : uid to skip (the sender itself)

        Returns:
            list[str] of matching uids, or None if the list is empty.
            None preserves broadcast semantics for messages with no nearby peers.
        """
        results = []
        ox, oz  = origin_pos[0], origin_pos[1]
        r2      = range_m * range_m   # squared comparison avoids sqrt

        for uid, pos in vehicle_positions.items():
            if uid == exclude_uid:
                continue
            dx = pos[0] - ox
            dz = pos[1] - oz
            if dx * dx + dz * dz <= r2:
                results.append(uid)

        return results if results else None

    # ------------------------------------------------------------------ #
    # PRIVATE — MESSAGE GENERATORS                                       #
    # ------------------------------------------------------------------ #

    def _next_msg_id(self):
        """Return a unique, monotonically increasing message ID string."""
        self._msg_counter += 1
        return f"msg_{self._msg_counter:06d}"

    def _generate_bsm(self, vehicle_id, world_pos, nearby_uids=None):
        """
        Basic Safety Message — one per vehicle per tick.
        world_pos is already computed in get_state(); no duplicate interpolation.
        receiver_uid is the list of vehicles within BSM_RANGE_M, or None for
        broadcast when no peers are in range.
        """
        return {
            "id":           self._next_msg_id(),
            "tick":         self.tick,
            "ttl_ticks":    BSM_TTL_TICKS,
            "type":         "BSM",
            "sender_uid":   vehicle_id,
            "receiver_uid": nearby_uids,
            "pos":          world_pos,
            "range_m":      BSM_RANGE_M,
            "payload":      {}
        }

    def _generate_spat(self, intersection, signal_state_ns, signal_state_ew, nearby_uids=None):
        """
        Signal Phase and Timing message — one per intersection per tick.
        receiver_uid is the list of vehicles within SPAT_RANGE_M, or None.

        payload.signal_state is kept as a backward-compatible alias for the
        NS state; signal_state_ns/signal_state_ew expose both approach
        groups now that NS and EW alternate independently.
        """
        pos = getattr(intersection, 'position', [0.0, 0.0])
        return {
            "id":           self._next_msg_id(),
            "tick":         self.tick,
            "ttl_ticks":    6,
            "type":         "SPAT",
            "sender_uid":   f"spat_{intersection.id}",
            "receiver_uid": nearby_uids,
            "pos":          [round(pos[0], 3), round(pos[1], 3)],
            "range_m":      SPAT_RANGE_M,
            "payload": {
                "intersection_id":  intersection.id,
                "signal_state":     signal_state_ns,
                "signal_state_ns":  signal_state_ns,
                "signal_state_ew":  signal_state_ew,
            }
        }

    def _generate_map(self, intersection):
        """
        MAP message — topology broadcast.
        Transmitted infrequently (every MAP_INTERVAL_TICKS ticks).
        Always broadcast — receiver_uid stays None.
        Returns None when outside transmission window.
        """
        last_emit = self._map_emit_tick.get(intersection.id, -MAP_INTERVAL_TICKS)
        if self.tick - last_emit < MAP_INTERVAL_TICKS:
            return None

        self._map_emit_tick[intersection.id] = self.tick
        pos = getattr(intersection, 'position', [0.0, 0.0])

        return {
            "id":           self._next_msg_id(),
            "tick":         self.tick,
            "ttl_ticks":    MAP_TTL_TICKS,
            "type":         "MAP",
            "sender_uid":   f"map_{intersection.id}",
            "receiver_uid": None,
            "pos":          [round(pos[0], 3), round(pos[1], 3)],
            "range_m":      MAP_RANGE_M,
            "payload": {
                "intersection_id": intersection.id,
                "incoming_lanes":  getattr(intersection, 'incoming_lanes', []),
                "outgoing_lanes":  getattr(intersection, 'outgoing_lanes', []),
                "signal_id":       getattr(intersection, 'signal_id', None)
            }
        }

    def _generate_eva(self, vehicle_id, world_pos, nearby_uids=None):
        """
        Emergency Vehicle Alert — one per emergency vehicle per tick.
        Only called when vehicle.type == 'emergency'.
        receiver_uid is the list of vehicles within EVA_RANGE_M, or None
        for broadcast when no peers are in range.
        """
        return {
            "id":           self._next_msg_id(),
            "tick":         self.tick,
            "ttl_ticks":    30,
            "type":         "EVA",
            "sender_uid":   vehicle_id,
            "receiver_uid": nearby_uids,
            "pos":          world_pos,
            "range_m":      EVA_RANGE_M,
            "payload":      {}
        }

    def _generate_pvm(self, ped, world_pos, nearby_uids=None):
        """
        Pedestrian V2X Message — one per tick for a pedestrian actually
        WAITING to cross or CROSSING (see get_state()'s caller). Follows
        the same architecture as EVA/ICA (Phase 12 class docstring):
        vehicle behavior (_pedestrian_speed_factor) is computed directly
        from pedestrian state in update(), and this message is the
        causally-matching range-limited broadcast of that same state for
        telemetry/visualization — not a separate consumption path that
        could diverge from what actually happened.
        """
        return {
            "id":           self._next_msg_id(),
            "tick":         self.tick,
            "ttl_ticks":    6,
            "type":         "PVM",
            "sender_uid":   ped.id,
            "receiver_uid": nearby_uids,
            "pos":          world_pos,
            "range_m":      PVM_RANGE_M,
            "payload": {
                "crossing_id": ped.crosswalk_id,
                "ped_state":   ped.state,
            }
        }

    def _generate_ica(self, conflict):
        """
        Intersection Collision Alert — emitted for each dangerous conflict
        found by _detect_ica_conflicts() this tick (see that method and
        the Phase 12 class docstring note).
        sender_uid  : the vehicle with right-of-way for this conflict
        receiver_uid: the yielding vehicle — the same vehicle whose speed
                      is being multiplied by the matching ica_factor back
                      in update()
        pos         : the predicted crossing point of the two paths
        payload.conflict_uid is kept as a backward-compatible alias for
        receiver_uid; ttc_s/time_difference_s/severity are new fields
        additive to the existing payload shape.
        """
        return {
            "id":           self._next_msg_id(),
            "tick":         self.tick,
            "ttl_ticks":    ICA_TTL_TICKS,
            "type":         "ICA",
            "sender_uid":   conflict["sender_uid"],
            "receiver_uid": conflict["receiver_uid"],
            "pos":          conflict["pos"],
            "range_m":      ICA_RANGE_M,
            "payload": {
                "intersection_id":   conflict["intersection_id"],
                "conflict_uid":      conflict["receiver_uid"],
                "ttc_s":             conflict["ttc_s"],
                "time_difference_s": conflict["time_difference_s"],
                "severity":          conflict["severity"],
            }
        }

    # ------------------------------------------------------------------ #
    # STATE                                                              #
    # ------------------------------------------------------------------ #

    def get_state(self):
        """
        Get current simulation state including all active V2V messages.

        Message generation order per tick:
            1. BSM  — one per vehicle, targeted to vehicles within BSM_RANGE_M
            2. EVA  — one per emergency vehicle, targeted within EVA_RANGE_M
            3. SPAT — one per intersection, targeted to vehicles within SPAT_RANGE_M
            4. MAP  — one per intersection every MAP_INTERVAL_TICKS, broadcast
            5. ICA  — one per dangerous conflict detected in update(), point-to-point

        Returns:
            dict with keys: status, tick, time, vehicle_count,
                            intersections, roads, lanes, vehicles, messages
        """
        vehicle_list      = []
        message_list      = []
        vehicle_positions = {}   # uid → [x, z]  — shared by all range checks

        # ── Pass 1: resolve world positions for every vehicle ─────────────
        for v in self.vehicles:
            pos, rotation = self._resolve_vehicle_pose(v)
            vehicle_positions[v.id] = pos

            vehicle_list.append({
                "id":           v.id,
                "uid":          v.id,
                "lane_id":      v.lane_id,
                "position":     round(v.position, 3),
                "pos":          pos,
                "rotation":     rotation,
                "speed":        round(v.speed, 2),
                "speed_mps":    round(self._vehicle_speed_mps(v), 2),
                "type":         v.type,
                "is_emergency": v.type == 'emergency',
                # Live V2X response state: whether a message this vehicle
                # received is what is currently holding it back, and which
                # kind. Set in update() at the moment the yield factor is
                # applied (see _record_v2x_responses), so the map highlights
                # exactly the vehicles the event panel lists.
                "yielding":     v.id in self._yield_reasons,
                "yield_reason": self._yield_reasons.get(v.id),
                # The predicted-path pedestrian hazard this vehicle is
                # reacting to (kind, pedestrian_id, conflict distance,
                # factor), or None. See _pedestrian_hazard_factor.
                "ped_hazard":   self._ped_hazards.get(v.id),
                "emergency_state": getattr(v, 'emergency_state', None),
                "emergency_cause": getattr(v, 'emergency_cause', None),
                # Driving realism (2026-10-16): turn signal and how long it
                # has been in that state (the renderer's blink phase, so
                # every client blinks in step with the simulation), lateral
                # offset from the lane centreline, any lateral manoeuvre in
                # progress and the emergency-yield strategy.
                "indicator":     getattr(v, 'indicator', None),
                "indicator_age_s": (round(self.time - v.indicator_since, 2)
                                    if getattr(v, 'indicator', None) else None),
                "lateral_offset": round(getattr(v, 'lateral_offset', 0.0) or 0.0, 3),
                "maneuver": ({
                    "kind": v.lateral_maneuver['kind'],
                    "progress": round(v.lateral_maneuver['progress'], 3),
                    "from": round(v.lateral_maneuver['from'], 3),
                    "to": round(v.lateral_maneuver['to'], 3),
                    "duration_s": v.lateral_maneuver['duration_s'],
                } if getattr(v, 'lateral_maneuver', None) else None),
                "emergency_yield": ((v.emergency_yield or {}).get('strategy')
                                    if getattr(v, 'emergency_yield', None) else None),
                "turn": ((v.turn_arc or {}).get('turn') if v.turn_arc else None),
                # The AI speed advisory in force on this vehicle, if any, and
                # whether it was the BINDING constraint on the last tick
                # (i.e. the AI actually changed its commanded speed).
                "ai_advisory": ({
                    "action_type": self.ai_advisories[v.id].get("action_type"),
                    "target_speed_mps": self.ai_advisories[v.id].get("target_speed_mps"),
                    "decision_id": self.ai_advisories[v.id].get("decision_id"),
                    "binding": v.id in self._ai_bound,
                } if v.id in self.ai_advisories
                     and self.ai_advisories[v.id]["expires"] > self.time else None),
            })

        # ── Pass 2: pedestrians — appended to the SAME vehicle_list (type
        # "pedestrian") rather than a parallel array, so the existing
        # frontend vehicle-rendering pipeline (which already special-cases
        # type == 'pedestrian' — see vehicle-overlay-renderer.js) renders
        # them with zero frontend changes. pedestrian_positions is kept
        # separate from vehicle_positions so pedestrians never leak into
        # vehicle-only BSM/EVA/SPAT nearby-uid range checks above/below.
        pedestrian_positions = {}
        for p in self.pedestrians:
            pos, heading = self._pedestrian_world_pos(p)
            pedestrian_positions[p.id] = pos
            if p.state == 'WAITING':
                speed_mps = 0.0
            elif p.state == 'CROSSING':
                speed_mps = PEDESTRIAN_CROSS_SPEED_MPS
            else:
                speed_mps = PEDESTRIAN_WALK_SPEED_MPS

            vehicle_list.append({
                "id":           p.id,
                "uid":          p.id,
                "lane_id":      p.crosswalk_id or p.sidewalk_id,
                "position":     round(p.position, 3),
                "pos":          pos,
                "rotation":     heading,
                "speed":        round(min(1.0, speed_mps / 2.0), 3),
                "speed_mps":    round(speed_mps, 2),
                "type":         "pedestrian",
                "is_emergency": False,
                "ped_state":    p.state,
            })

        # ── V2X messages: read, not made ──────────────────────────────────
        # Every message on /api/state was generated by the simulation
        # (src/v2x_bus.py, stepped at the end of update()) and carries its
        # real receiver list and delivery counts. Polling no longer creates
        # messages or changes the message metrics.
        message_list = self.v2x_bus.messages_on_air()

        return {
            "status":           "ok",
            "tick":             self.tick,
            "time":             round(self.time, 2),
            "vehicle_count":    len(self.vehicles),
            "pedestrian_count": len(self.pedestrians),
            "intersections":    len(self.road_network.intersections),
            "roads":            len(self.road_network.roads),
            "lanes":            len(self.road_network.lanes),
            "vehicles":         vehicle_list,
            "messages":         message_list,
            # Live conditions, so the renderer shows what is actually being
            # applied rather than what a scenario once asked for. Under
            # CLEAR every factor is 1.0 (see src/conditions/weather.py).
            "weather":          self.weather.to_dict(),
        }

    # ------------------------------------------------------------------ #
    # UTILITIES                                                          #
    # ------------------------------------------------------------------ #

    def get_vehicle_count(self):
        return len(self.vehicles)

    def get_pedestrian_count(self):
        return len(self.pedestrians)

    def get_emergency_vehicle_count(self):
        """
        Return the number of currently active emergency vehicles.

        Returns:
            int: Count of vehicles whose type is 'emergency'.
        """
        return sum(1 for v in self.vehicles if getattr(v, 'type', None) == 'emergency')

    def _signal_state_summary(self):
        counts = {"GREEN": 0, "YELLOW": 0, "RED": 0}
        for ix in self.road_network.intersections:
            info = self.intersection_manager.get_phase_info(ix.id) or {}
            state = (info.get("phase_state") or "RED").upper()
            counts[state if state in counts else "RED"] += 1
        return {
            "junctions": len(self.road_network.intersections),
            "green":     counts["GREEN"],
            "yellow":    counts["YELLOW"],
            "all_red":   counts["RED"],
        }

    def get_metrics(self):
        """
        Real, causally-grounded simulation metrics — every field below is
        derived from actual engine state (self.vehicles, self._active_ica,
        self._msg_log), never randomised. See MSG_METRICS_WINDOW_S and
        ASSUMED_LATENCY_MS above for the two places this method documents
        an explicit modelling assumption instead of fabricating a number.

        Returns:
            dict with keys: simulation_time, simulation_ticks, vehicles,
                            v2x, safety (see server.py's /api/metrics for
                            the full wire schema).
        """
        vehicles = self.vehicles
        speeds_mps = [self._vehicle_speed_mps(v) for v in vehicles]
        emergency_count = sum(1 for v in vehicles if getattr(v, 'type', None) == 'emergency')
        stopped_count = sum(1 for s in speeds_mps if s <= STOPPED_SPEED_THRESHOLD_MPS)

        # Queued = actually blocked behind a leader this tick (following
        # factor hard-stopped at 0.0) — see _following_speed_factor and
        # update()'s self._last_following_factors bookkeeping. This is
        # distinct from "stopped": a lone vehicle stopped at a red with an
        # open lane ahead is stopped but not queued behind anyone.
        queue_length = sum(
            1 for f in self._last_following_factors.values() if f <= 0.0
        )
        average_speed_mps = (sum(speeds_mps) / len(speeds_mps)) if speeds_mps else 0.0

        # ── V2X throughput / delivery ──────────────────────────────────
        # See get_state()'s bookkeeping (the append to self._msg_log) for
        # what "generated"/"delivered" mean. There is no simulated packet
        # loss or transmission delay anywhere in this codebase — pdr
        # therefore measures range-based reachability under an ideal,
        # lossless channel (None when no message has been generated yet,
        # rather than a fabricated 100%), and latency is reported as the
        # documented ASSUMED_LATENCY_MS rather than invented.
        now = self.time
        window_generated = sum(
            g for (t, g, _d) in self._msg_log if now - t <= MSG_METRICS_WINDOW_S
        )
        window_span = min(MSG_METRICS_WINDOW_S, now) if now > 0 else 0.0
        messages_per_second = (window_generated / window_span) if window_span > 0 else 0.0

        pdr = (
            self._msg_total_delivered / self._msg_total_generated
            if self._msg_total_generated > 0 else None
        )

        pedestrians = self.pedestrians
        pedestrians_crossing = sum(1 for p in pedestrians if p.state == 'CROSSING')
        pedestrians_waiting  = sum(1 for p in pedestrians if p.state == 'WAITING')
        # Vehicles actively easing off/stopped for a pedestrian THIS tick —
        # see self._last_pedestrian_factors, set once per update() tick
        # (same pattern as vehicles.queue_length / _last_following_factors).
        vehicles_yielding_to_pedestrians = sum(
            1 for f in self._last_pedestrian_factors.values() if f < 1.0
        )

        return {
            "simulation_time":  round(self.time, 2),
            "simulation_ticks": self.tick,
            # Live environmental conditions and exactly what they are
            # scaling. "clear" reports every factor as 1.0, which is the
            # identity -- see src/conditions/weather.py.
            "weather":          self.weather.to_dict(),
            # Real wall-clock rate, measured by the loop driving this engine
            # (see server.py). null when nothing is pacing it.
            "tick_rate_hz":     self.measured_tick_rate_hz,
            "vehicles": {
                "active":            len(vehicles),
                "emergency":         emergency_count,
                "average_speed_mps": round(average_speed_mps, 2),
                "stopped":           stopped_count,
                "queue_length":      queue_length,
            },
            "pedestrians": {
                "active":              len(pedestrians),
                "crossing":            pedestrians_crossing,
                "waiting":             pedestrians_waiting,
                "vehicles_yielding":   vehicles_yielding_to_pedestrians,
                # INDEPENDENTLY detected: which of those yields were
                # against a real predicted conflict, and -- the number
                # that matters -- whether any vehicle in conflict failed
                # to yield. See src/safety/pedestrian_conflict.py.
                "conflicts":           self.pedestrian_conflict.summary(),
            },
            "v2x": {
                "messages_total":      self._msg_total_generated,
                "messages_per_second": round(messages_per_second, 2),
                "delivered":           self._msg_total_delivered,
                "pdr":                 round(pdr, 4) if pdr is not None else None,
                "average_latency_ms":  ASSUMED_LATENCY_MS,
                # Causal ledger totals — how many message->response episodes
                # have occurred, and how many individual vehicle responses
                # they produced. See src/v2x_events.py. These are the
                # numbers that matter for "did communication change
                # anything", as distinct from raw message throughput above.
                "events":              self.v2x_events.summary(),
                # The channel this run used, and what it actually did.
                # Ideal by default; a non-ideal channel is what makes pdr
                # and latency above a measurement rather than an
                # assumption. See src/v2x_channel.py.
                "channel":             self.v2x_channel.describe(),
            },
            "emergency": {
                "active_missions": len(self.emergency_missions),
                "total_missions":  len(self._emergency_log),
                "missions":        [m.to_dict() for m in self.emergency_missions.values()],
                # Signal pre-emption as the controller actually ran it:
                # which junctions are in which state of the
                # REQUEST -> VALIDATE -> TRANSITION -> ACTIVE -> RECOVERY
                # machine right now, and the completed episodes with their
                # measured request-to-green times. See
                # src/intersection_manager.py. Only junctions doing
                # something are listed, so the normal case is an empty dict
                # rather than 18 rows of "NONE".
                "preemption_active": {
                    iid: state
                    for iid, state in self.intersection_manager.preemption_states().items()
                    if state != "NONE"
                },
                "preemption_episodes": self.intersection_manager.preemption_log[-10:],
                # Requests withheld because the request itself was what
                # blocked the emergency vehicle -- see
                # EMERGENCY_PREEMPT_YIELD_BACK_S. Expected to be rare; a
                # non-empty list is a real event with the blocker named,
                # not a warning to be tidied away.
                "preempt_withdrawals": list(self.preempt_withdrawals)[-5:],
                "preempt_withdrawal_count": len(self.preempt_withdrawals),
                "emergency_gate_releases": self.emergency_gate_releases,
                "emergency_exit_beside_ignored": self.emergency_exit_beside_ignored,
                "emergency_exit_beside_last": self.emergency_exit_beside_last,
                # Multi-emergency-vehicle arbitration (src/emergency_arbiter.py):
                # who is served at each junction, reservations, holds, and
                # the counters of every backstop -- a non-zero backstop or
                # committed_into_conflict is a finding, not normal operation.
                "arbitration": self.ev_arbiter.summary(),
                "exit_beside_emergency_ignored": self.exit_beside_emergency_ignored,
                "emergency_yield_advances": self.emergency_yield_advances,
                "emergency_lateral_holds": self.emergency_lateral_holds,
                "emergency_crossing_beside_releases":
                    self.emergency_crossing_beside_releases,
                # Independent: every emergency-vehicle stop, classified
                # necessary / unnecessary from outside the controller.
                "observer": self.emergency_observer.summary(self),
                "turn_arc_stall_releases": self.turn_arc_stall_releases,
                "realism": self.realism_metrics(),
                "refused_turn_holds": self.refused_turn_holds,
                "refused_turn_hold_expiries": self.refused_turn_hold_expiries,
                "turn_arc_stall_release_blocked_ticks":
                    self.turn_arc_stall_release_blocked_ticks,
                "turn_arc_stall_pedestrian_wait_ticks":
                    self.turn_arc_stall_pedestrian_wait_ticks,
                "turn_arc_stall_recoveries": self.turn_arc_stall_recoveries,
                "turn_arc_stall_reverse_ticks": self.turn_arc_stall_reverse_ticks,
                "turn_arc_last_resort_releases": self.turn_arc_last_resort_releases,
            },
            # Junction-level signal picture, read straight off the
            # controller: how many junctions are currently showing a green,
            # yellow or all-red phase. Counted per junction, not per
            # approach.
            "signals": self._signal_state_summary(),
            "safety": {
                # Cumulative conflicts ever detected vs. this tick's live
                # count — see self._ica_conflicts_total / self._active_ica.
                "ica_conflicts": self._ica_conflicts_total,
                "ica_active":    len(self._active_ica),
                # MEASURED, not asserted. This used to be a hard-coded 0
                # justified by the argument that _signal_speed_factor makes
                # a red-light crossing structurally impossible. The
                # argument still holds, but a compliance number produced by
                # the code that enforces compliance proves nothing — so the
                # figure now comes from src/safety/signal_compliance.py,
                # which watches vehicles cross stop lines and knows nothing
                # about why they did. A non-zero value here is a genuine
                # finding. The full breakdown (valid stops, green
                # releases, yellow decisions, committed-yellow crossings,
                # emergency exceptions) is under "signal_compliance".
                "signal_violations": self.signal_compliance.red_light_violations,
                "signal_compliance": self.signal_compliance.summary(),
                # The hard swept-geometry guard's own record. `holds` is
                # the number of movements it had to REJECT -- i.e. the
                # number of times the speed model let a vehicle reach a red
                # stop line and enforcement, rather than braking, is what
                # kept it out of the junction. Expected 0 at 60 Hz; a
                # non-zero value is a real finding about the speed model,
                # which is why it is reported separately from
                # signal_violations rather than folded into it. See
                # _enforce_signal_stop_line.
                "stop_line_guard": {
                    "holds":  self.stop_line_guard_holds,
                    "recent": list(self._stop_line_guard_log)[-5:],
                },
                # Real world-distance detection — see
                # _update_collision_metrics. Both start at 0 and should
                # stay there under normal operation (ICA/following/signal/
                # pedestrian yield logic is designed to prevent them); a
                # nonzero collision count is a genuine finding, not noise.
                "collisions":         self.collision_count,
                # Broken out because they are different failures: a
                # vehicle/vehicle contact is a right-of-way or following
                # defect, a vehicle/pedestrian contact is a yielding one.
                "vehicle_vehicle_collisions":   self.collision_count_vehicle_vehicle,
                "vehicle_pedestrian_collisions": self.collision_count_vehicle_pedestrian,
                "near_misses":        self.near_miss_count,
                "min_separation_m":   (
                    round(self.min_separation_observed, 2)
                    if self.min_separation_observed is not None else None
                ),
            },
        }