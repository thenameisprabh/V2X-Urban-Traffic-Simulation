"""
Traffic signal and intersection management system
Handles traffic light phase transitions and coordination
"""


# ============================================================
from typing import Optional
# SIGNAL TIMING POLICY
# ============================================================

class SignalTimingPolicy:
    """
    The controller's timing rules, in one place instead of scattered
    literals (see the brief's Phase 20: configurable constants belong in a
    configuration structure).

    Every field is a *policy* bound the controller enforces on top of the
    per-phase durations that come from the map. The map says what the plan
    is; this says what the controller will never do regardless of the plan
    or of any priority request.
    """

    __slots__ = ("minimum_green_s", "maximum_green_s",
                 "queue_extension_factor", "queue_max_green_s",
                 "emergency_extension_s", "emergency_max_green_s",
                 "emergency_truncation_grace_s")

    def __init__(self,
                 minimum_green_s=7.0,
                 maximum_green_s=60.0,
                 queue_extension_factor=1.5,
                 queue_max_green_s=45.0,
                 emergency_extension_s=5.0,
                 emergency_max_green_s=60.0,
                 emergency_truncation_grace_s=0.5):
        # MINIMUM GREEN — the floor on how long a GREEN is served once it
        # has started, including when an emergency vehicle is asking for a
        # conflicting movement.
        #
        # Why this exists: before it, preemption truncated a conflicting
        # green to `elapsed + 0.5 s`. Measured on the real controller, an
        # ambulance requesting EW 0.3 s into a 26 s NS green got NS served
        # for 0.80 s, then YELLOW 4.02 s, then ALL-RED 2.52 s. A 0.8 s
        # green releases a standing queue and arrests it again before the
        # first vehicle has cleared the stop line — it manufactures exactly
        # the dilemma-zone situation the yellow and all-red intervals exist
        # to prevent. 7.0 s is a conventional urban through-movement
        # minimum (MUTCD 4D.17 sets 4 s as the floor for through movements;
        # 7 s is common agency practice) and sits comfortably under this
        # map's shortest planned green of 12 s, so it never binds during
        # normal operation — only against preemption.
        self.minimum_green_s = minimum_green_s
        # MAXIMUM GREEN — hard ceiling on any single green, after every
        # extension (queue or emergency) has been applied.
        self.maximum_green_s = maximum_green_s
        # Queue-responsive extension and its own (lower) ceiling.
        self.queue_extension_factor = queue_extension_factor
        self.queue_max_green_s = queue_max_green_s
        # How much longer than the already-elapsed time an emergency
        # vehicle's own green is held, and that hold's ceiling.
        self.emergency_extension_s = emergency_extension_s
        self.emergency_max_green_s = emergency_max_green_s
        # How long a conflicting green may still run after a validated
        # preemption request is seen, on top of the minimum-green floor.
        self.emergency_truncation_grace_s = emergency_truncation_grace_s

    def to_dict(self):
        return {name: getattr(self, name) for name in self.__slots__}


DEFAULT_SIGNAL_TIMING_POLICY = SignalTimingPolicy()


# ── Emergency preemption state machine ──────────────────────────────────
# REQUEST -> VALIDATE -> SAFE TRANSITION -> PREEMPT -> RESTORE, as the
# brief's Phase 3 requires, rather than a single boolean flag. Each state
# is observable (see IntersectionManager.preemption_info) so "the junction
# was preempted" is a reported measurement and not an assumption.
PREEMPT_NONE       = "NONE"        # normal operation, no request
PREEMPT_REJECTED   = "REJECTED"    # request received but not servable here
PREEMPT_TRANSITION = "TRANSITION"  # serving out protected intervals to reach the target green
PREEMPT_ACTIVE     = "ACTIVE"      # the requested group holds GREEN
PREEMPT_RECOVERY   = "RECOVERY"    # request withdrawn, cycle returning to plan


class PreemptionRecord:
    """One junction's live preemption state plus the timings it produced."""

    __slots__ = ("state", "group", "requested_at", "granted_at",
                 "released_at", "recovered_at", "reject_reason",
                 "truncation_deadline", "truncation_phase_idx")

    def __init__(self):
        self.state: str = PREEMPT_NONE
        self.group: Optional[str] = None
        self.requested_at: Optional[float] = None
        self.granted_at: Optional[float] = None
        self.released_at: Optional[float] = None
        self.recovered_at: Optional[float] = None
        self.reject_reason: Optional[str] = None
        self.truncation_deadline: Optional[float] = None
        self.truncation_phase_idx: Optional[int] = None

    def to_dict(self):
        transition_s = None
        if self.requested_at is not None and self.granted_at is not None:
            transition_s = round(self.granted_at - self.requested_at, 3)
        return {
            "state":            self.state,
            "group":            self.group,
            "requested_at":     (round(self.requested_at, 3)
                                 if self.requested_at is not None else None),
            "granted_at":       (round(self.granted_at, 3)
                                 if self.granted_at is not None else None),
            "released_at":      (round(self.released_at, 3)
                                 if self.released_at is not None else None),
            "recovered_at":     (round(self.recovered_at, 3)
                                 if self.recovered_at is not None else None),
            "reject_reason":    self.reject_reason,
            # Phase 4's "signal pre-emption time": measured request -> green,
            # None until the green is actually granted.
            "transition_time_s": transition_s,
        }


class IntersectionManager:
    """
    Manages traffic signals and intersection logic.
    Coordinates signal phases across multiple intersections.
    """
    
    def __init__(self, intersections, policy=None):
        """
        Initialize intersection manager with a list of intersections.

        Args:
            intersections: List of Intersection objects
            policy: Optional SignalTimingPolicy. Defaults to
                DEFAULT_SIGNAL_TIMING_POLICY, whose minimum-green floor is
                what stops emergency preemption serving a sub-second green.
        """
        self.intersections = intersections
        self.policy = policy or DEFAULT_SIGNAL_TIMING_POLICY
        self.current_phases = {}  # {intersection_id: current_phase_index}
        self.phase_timers = {}    # {intersection_id: elapsed_time_in_current_phase}
        self._base_durations = {}  # snapshot of original phase durations
        self._queue_counts = {}    # {intersection_id: queued_vehicle_count}
        self._emergency_active = {}  # {intersection_id: group string or False}
        # Preemption state machines, one per intersection.
        self._preemption = {}     # {intersection_id: PreemptionRecord}
        # Completed preemption episodes, for reporting. Bounded so a long
        # soak cannot grow it without limit.
        self.preemption_log = []
        self._preemption_log_limit = 200
        # The controller's own clock, advanced by update(dt). Independent of
        # the engine's clock so the controller can be driven standalone
        # (several tools and tests do exactly that).
        self.clock = 0.0
        # Minimum green actually observed per intersection, measured from
        # served phase durations rather than asserted. None until a green
        # has completed. Read by the independent safety detector.
        self.min_green_served_s = {}

        print(f"🚦 IntersectionManager initialized with {len(intersections)} intersections")

        # Initialize state for each intersection
        for intersection in intersections:
            intersection_id = intersection.id
            self.current_phases[intersection_id] = 0
            self.phase_timers[intersection_id] = 0.0
            self._base_durations[intersection_id] = [p.duration for p in intersection.phases]
            self._queue_counts[intersection_id] = 0
            self._emergency_active[intersection_id] = False
            self._preemption[intersection_id] = PreemptionRecord()
            self.min_green_served_s[intersection_id] = None

    # ── phase helpers ───────────────────────────────────────────────────

    def _intersection(self, intersection_id):
        for intersection in self.intersections:
            if intersection.id == intersection_id:
                return intersection
        return None

    def _phase(self, intersection_id, phase_idx):
        intersection = self._intersection(intersection_id)
        if intersection is None or phase_idx >= len(intersection.phases):
            return None
        return intersection.phases[phase_idx]

    def _minimum_green_for(self, intersection_id, phase_idx):
        """
        Minimum green for one phase: the map may override per phase (a
        `min_green` on the phase), otherwise the policy floor applies. Never
        longer than the phase's own planned duration — a plan that asks for
        a 5 s green gets a 5 s minimum, not a 7 s green.
        """
        phase = self._phase(intersection_id, phase_idx)
        if phase is None:
            return 0.0
        override = getattr(phase, "min_green", None)
        floor = self.policy.minimum_green_s if override is None else override
        base_list = self._base_durations.get(intersection_id, [])
        planned = base_list[phase_idx] if phase_idx < len(base_list) else floor
        return min(floor, planned)

    def _target_green_index(self, intersection_id, group):
        """Index of the GREEN phase serving `group`, or None if there is none."""
        intersection = self._intersection(intersection_id)
        if intersection is None:
            return None
        for idx, phase in enumerate(intersection.phases):
            if ((phase.state or "").upper() == "GREEN"
                    and (phase.direction or "").upper() == (group or "").upper()):
                return idx
        return None

    def update(self, dt):
        """
        Update all intersection signal phases.
        Called once per simulation tick.

        Args:
            dt: Delta time in seconds since last update
        """
        self.clock += dt
        for intersection in self.intersections:
            self._advance_preemption(intersection)
            self._update_intersection(intersection, dt)

    # ── emergency preemption state machine ──────────────────────────────

    def _advance_preemption(self, intersection):
        """
        Run one step of this junction's REQUEST -> VALIDATE -> TRANSITION ->
        ACTIVE -> RECOVERY machine, from the request flag that
        set_emergency_active wrote this tick.

        Called before the phase timer is advanced, so `state` describes the
        junction for the whole of the tick that follows.
        """
        iid = intersection.id
        record = self._preemption.get(iid)
        if record is None:
            return
        requested_group = self._emergency_active.get(iid, False)
        phase_idx = self.current_phases.get(iid, 0)
        phase = self._phase(iid, phase_idx)
        phase_state = (phase.state or "").upper() if phase else ""
        phase_dir = (phase.direction or "").upper() if phase else ""

        if not requested_group:
            # Request withdrawn (or never made).
            if record.state in (PREEMPT_TRANSITION, PREEMPT_ACTIVE):
                record.state = PREEMPT_RECOVERY
                record.released_at = self.clock
            elif record.state == PREEMPT_RECOVERY:
                # Recovery completes once the junction has left the phase it
                # was in when the request was dropped, i.e. the plan is
                # running unmodified again.
                if phase_idx != record.truncation_phase_idx:
                    record.recovered_at = self.clock
                    self._log_preemption(iid, record)
                    self._preemption[iid] = PreemptionRecord()
            elif record.state == PREEMPT_REJECTED:
                self._preemption[iid] = PreemptionRecord()
            return

        # A request is present this tick.
        if record.state in (PREEMPT_NONE, PREEMPT_RECOVERY, PREEMPT_REJECTED):
            if record.state != PREEMPT_NONE:
                # A new request during recovery/after a rejection starts a
                # fresh episode rather than reviving the old one.
                if record.state == PREEMPT_RECOVERY:
                    record.recovered_at = self.clock
                    self._log_preemption(iid, record)
                record = PreemptionRecord()
                self._preemption[iid] = record
            # VALIDATE: the junction must actually have a green serving the
            # requested group. Anything else is rejected and recorded --
            # the controller never invents a movement for a caller.
            if self._target_green_index(iid, requested_group) is None:
                record.state = PREEMPT_REJECTED
                record.group = requested_group
                record.requested_at = self.clock
                record.reject_reason = (
                    f"no GREEN phase serves group {requested_group!r} at {iid}")
                return
            record.group = requested_group
            record.requested_at = self.clock
            record.state = PREEMPT_TRANSITION

        if record.state == PREEMPT_REJECTED:
            return

        if record.group != requested_group:
            # The requested group changed mid-episode (a second emergency
            # vehicle on another approach). Close the old episode and
            # revalidate, so the recorded timings stay attributable.
            record.released_at = self.clock
            self._log_preemption(iid, record)
            record = PreemptionRecord()
            self._preemption[iid] = record
            if self._target_green_index(iid, requested_group) is None:
                record.state = PREEMPT_REJECTED
                record.group = requested_group
                record.requested_at = self.clock
                record.reject_reason = (
                    f"no GREEN phase serves group {requested_group!r} at {iid}")
                return
            record.group = requested_group
            record.requested_at = self.clock
            record.state = PREEMPT_TRANSITION

        serving_target = (phase_state == "GREEN" and phase_dir == record.group)
        if record.state == PREEMPT_TRANSITION and serving_target:
            record.state = PREEMPT_ACTIVE
            record.granted_at = self.clock
        elif record.state == PREEMPT_ACTIVE and not serving_target:
            # The held green ended (max green reached) while the request is
            # still live: back to TRANSITION to come round again.
            record.state = PREEMPT_TRANSITION

    def _log_preemption(self, intersection_id, record):
        entry = record.to_dict()
        entry["intersection_id"] = intersection_id
        self.preemption_log.append(entry)
        if len(self.preemption_log) > self._preemption_log_limit:
            del self.preemption_log[:-self._preemption_log_limit]

    def preemption_info(self, intersection_id):
        """
        The live preemption state machine for one junction, as a dict.
        This is what the emergency subsystem and the safety detector read
        instead of inferring priority from a boolean.
        """
        record = self._preemption.get(intersection_id)
        return record.to_dict() if record else PreemptionRecord().to_dict()

    def preemption_states(self):
        """{intersection_id: state string} for every junction."""
        return {iid: rec.state for iid, rec in self._preemption.items()}

    def _update_intersection(self, intersection, dt):
        """
        Update a single intersection's signal phase.
        Transitions to next phase when current phase duration expires.
        
        Args:
            intersection: Intersection object to update
            dt: Delta time in seconds
        """
        intersection_id = intersection.id
        
        # Guard against empty phases list
        if not intersection.phases:
            return
        
        current_phase_idx = self.current_phases[intersection_id]
        current_phase = intersection.phases[current_phase_idx]
        
        # Accumulate elapsed time
        self.phase_timers[intersection_id] += dt
        
        effective_duration = self._effective_duration(intersection_id, current_phase_idx)
        
        # Emergency pre-emption: force rapid transition through any phase
        # that isn't GREEN for the emergency vehicle's own approach group,
        # so the cycle reaches that group's green as fast as possible
        # without skipping the opposing group's green outright.
        #
        # Bug this replaces: the deadline used to be recomputed fresh every
        # tick as `phase_timers + 0.5` -- but phase_timers had already been
        # incremented by dt just above, so the deadline was always ~0.5s
        # AHEAD of the current elapsed time on every single tick, a moving
        # target the "phase_timers >= effective_duration" check below could
        # never catch (confirmed by runtime validation: with vs without an
        # emergency vehicle waiting on a red approach, both reached that
        # approach's green at the identical elapsed time -- preemption was
        # silently a no-op). Fix: compute the deadline once, the first tick
        # this phase is seen as active while an emergency vehicle needs a
        # different phase, and reuse that same fixed value on every
        # subsequent tick of the same phase instead of recomputing it.
        #
        # Only a conflicting GREEN is cut short. YELLOW (the change
        # interval), the all-red CLEARANCE and the PEDESTRIAN phase always
        # run in full: they are what empties the junction and the crossing
        # before the next movement starts, and an approaching ambulance
        # does not make a committed car or a pedestrian halfway over the
        # road disappear. Cutting them was measured (40 vehicles / seed
        # 1234, ambulance to intersection_main): GREEN NS 7.2 s -> YELLOW
        # 0.53 s -> ALL-RED 0.53 s -> GREEN EW, i.e. 1.1 s of intergreen
        # instead of 6.5 s.
        # Only a *validated, in-progress* preemption truncates anything, and
        # only a conflicting GREEN — read from the state machine rather than
        # from the raw request flag, so a rejected request changes nothing.
        record = self._preemption.get(intersection_id)
        if record is not None and record.state in (
                PREEMPT_TRANSITION, PREEMPT_ACTIVE):
            state = (current_phase.state or '').lower()
            direction = (current_phase.direction or '').upper()
            is_target_green = (state == 'green' and direction == record.group)
            if state == 'green' and not is_target_green:
                if record.truncation_phase_idx == current_phase_idx \
                        and record.truncation_deadline is not None:
                    deadline = record.truncation_deadline
                else:
                    deadline = (self.phase_timers[intersection_id]
                                + self.policy.emergency_truncation_grace_s)
                    record.truncation_deadline = deadline
                    record.truncation_phase_idx = current_phase_idx
                # MINIMUM GREEN FLOOR. This is the whole point of the
                # policy: a conflicting green may be cut short, but never
                # below the minimum a driver released on that green needs to
                # clear the stop line. Without the max(), an ambulance
                # arriving 0.3 s into a 26 s green produced a *measured*
                # 0.80 s of green.
                min_green = self._minimum_green_for(intersection_id, current_phase_idx)
                deadline = max(deadline, min_green)
                effective_duration = min(effective_duration, deadline)
                # The floor must also survive the ceiling below: a phase can
                # never be served for less than its minimum green.
                effective_duration = max(effective_duration, min_green)
            else:
                record.truncation_deadline = None
                record.truncation_phase_idx = current_phase_idx
        elif record is not None:
            record.truncation_deadline = None
            record.truncation_phase_idx = current_phase_idx

        # Check if we should transition to next phase
        if self.phase_timers[intersection_id] >= effective_duration:
            served = self.phase_timers[intersection_id]
            if (current_phase.state or '').upper() == 'GREEN':
                previous = self.min_green_served_s.get(intersection_id)
                self.min_green_served_s[intersection_id] = (
                    served if previous is None else min(previous, served))
            # Move to next phase (wrap around to start)
            next_phase_idx = (current_phase_idx + 1) % len(intersection.phases)
            self.current_phases[intersection_id] = next_phase_idx
            self.phase_timers[intersection_id] = 0.0

            # Update intersection's current phase
            intersection.current_phase = next_phase_idx
    
    def get_current_phase(self, intersection_id):
        """
        Get the current signal phase index for an intersection.
        
        Args:
            intersection_id: ID of the intersection
            
        Returns:
            Current phase index (0-based)
        """
        return self.current_phases.get(intersection_id, 0)
    
    def get_phase_info(self, intersection_id):
        """
        Get detailed information about current phase.
        
        Args:
            intersection_id: ID of the intersection
            
        Returns:
            Dictionary with phase information
        """
        for intersection in self.intersections:
            if intersection.id == intersection_id:
                phase_idx = self.current_phases[intersection_id]
                if phase_idx < len(intersection.phases):
                    phase = intersection.phases[phase_idx]
                    return {
                        "phase_index": phase_idx,
                        "phase_name": phase.name,
                        "phase_state": phase.state,
                        "phase_direction": phase.direction,
                        "elapsed_time": self.phase_timers[intersection_id],
                        "duration": self._effective_duration(intersection_id, phase_idx)
                    }
        return None

    def get_signal_state(self, intersection_id, group=None):
        """
        Return the signal state for an intersection.

        Args:
            intersection_id: ID of the intersection
            group: Approach group to query ("NS" or "EW"). When given, only
                the group matching the currently active phase's direction
                sees that phase's state (GREEN/YELLOW) — every other group
                is RED, since exactly one group is ever non-red at a time.
                When omitted, returns the raw current phase state (legacy
                behaviour, for intersections with no direction-tagged
                phases).
        """
        phase_info = self.get_phase_info(intersection_id)
        if phase_info is None:
            return "RED"
        if group is None:
            return phase_info.get("phase_state", "RED")
        phase_direction = (phase_info.get("phase_direction") or "").upper()
        if phase_direction == group.upper():
            return phase_info.get("phase_state", "RED")
        return "RED"
    
    def reset_intersection(self, intersection_id):
        """Reset a specific intersection to initial state"""
        self.current_phases[intersection_id] = 0
        self.phase_timers[intersection_id] = 0.0
        self._queue_counts[intersection_id] = 0
        self._emergency_active[intersection_id] = False
        self._preemption[intersection_id] = PreemptionRecord()
        self.min_green_served_s[intersection_id] = None

    def clear_traffic_state(self):
        """Reset transient traffic inputs before each tick."""
        for intersection in self.intersections:
            self._queue_counts[intersection.id] = 0
            self._emergency_active[intersection.id] = False

    def set_queue_count(self, intersection_id, count):
        """Report queued vehicles near an intersection."""
        if intersection_id in self._queue_counts:
            self._queue_counts[intersection_id] = count

    def set_emergency_active(self, intersection_id, group):
        """
        Report an emergency vehicle approaching on `group` ("NS"/"EW").
        Pass a falsy value to clear.
        """
        if intersection_id in self._emergency_active:
            self._emergency_active[intersection_id] = group

    def is_emergency_active(self, intersection_id):
        """
        Whether an emergency vehicle is currently requesting priority at this
        intersection, and on which approach group.

        Returns the group string ("NS"/"EW") when active, or False. Read back
        from the same flag set_emergency_active writes and _effective_duration
        acts on, so a caller reporting "this junction was preempted" is
        reporting what the signal controller actually did.
        """
        return self._emergency_active.get(intersection_id, False)

    def earliest_green_s(self, intersection_id, group):
        """
        Soonest `group` could hold GREEN at this junction if it were asked
        for now, under this controller's own protected-interval rules: 0 if
        it is green; otherwise what is left of the current phase (a green cut
        to no less than its minimum green, a yellow / all-red / pedestrian
        phase in full) plus every non-green phase between it and the
        target's green. Greens of other groups in between are counted at
        their minimum green. A pure read, used to rank emergency vehicles by
        when they can really get through (src/emergency_arbiter.py).
        Returns None if no phase serves `group`.
        """
        intersection = self._intersection(intersection_id)
        target = self._target_green_index(intersection_id, group)
        if intersection is None or target is None:
            return None
        phases = intersection.phases
        idx = self.current_phases.get(intersection_id, 0)
        if idx == target:
            return 0.0
        elapsed = self.phase_timers.get(intersection_id, 0.0)
        phase = phases[idx]
        if (phase.state or "").upper() == "GREEN":
            wait = max(0.0, self._minimum_green_for(intersection_id, idx) - elapsed)
        else:
            base = self._base_durations[intersection_id][idx]
            wait = max(0.0, base - elapsed)
        k = (idx + 1) % len(phases)
        guard = 0
        while k != target and guard < len(phases):
            if (phases[k].state or "").upper() == "GREEN":
                wait += self._minimum_green_for(intersection_id, k)
            else:
                wait += self._base_durations[intersection_id][k]
            k = (k + 1) % len(phases)
            guard += 1
        return wait

    def _effective_duration(self, intersection_id, phase_idx):
        """
        Compute adaptive phase duration, bounded by the timing policy.

        - Emergency (own group): hold green to `elapsed + emergency_extension_s`,
          capped at 2x base and at policy.emergency_max_green_s.
        - Queue: extend green by policy.queue_extension_factor, capped at
          policy.queue_max_green_s.
        - Every green is finally clamped into
          [minimum green, policy.maximum_green_s].

        Non-green phases are returned unchanged: yellow, all-red clearance
        and the protected pedestrian phase are never adaptive and never
        preemptable.
        """
        base_list = self._base_durations.get(intersection_id, [])
        base = base_list[phase_idx] if phase_idx < len(base_list) else 30.0

        phase_state = ''
        phase_direction = ''
        for inter in self.intersections:
            if inter.id == intersection_id:
                if phase_idx < len(inter.phases):
                    phase = inter.phases[phase_idx]
                    phase_state = (phase.state or '').lower()
                    phase_direction = (phase.direction or '').upper()
                break

        if phase_state != 'green':
            return base

        policy = self.policy
        emergency_group = self._emergency_active.get(intersection_id, False)
        if emergency_group and emergency_group == phase_direction:
            elapsed = self.phase_timers.get(intersection_id, 0.0)
            duration = min(max(base, elapsed + policy.emergency_extension_s),
                           base * 2, policy.emergency_max_green_s)
        elif self._queue_counts.get(intersection_id, 0) > 0:
            duration = min(base * policy.queue_extension_factor,
                           policy.queue_max_green_s)
        else:
            duration = base

        # Clamp into [minimum green, maximum green]. The floor matters when
        # a plan or an extension would otherwise produce a green shorter
        # than a released driver needs; the ceiling stops any extension
        # chain running a movement indefinitely.
        min_green = self._minimum_green_for(intersection_id, phase_idx)
        return max(min(duration, policy.maximum_green_s), min_green)