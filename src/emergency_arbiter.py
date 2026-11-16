"""
Emergency-vehicle priority arbitration at junctions (2026-11-10 pass).

WHY THIS EXISTS (measured, tools/multi_ev_census.py, before this module):
with several emergency vehicles (EVs) at one junction, nothing decided who
went first.

  * Signal requests were last-writer-wins. Every EV called
    IntersectionManager.set_emergency_active(junction, its_group) and the
    controller holds ONE group per junction, so the EV that happened to come
    last in engine.vehicles silently overwrote the others, every tick. In the
    `mixed_queues` scene an NS ambulance that could not move held NS green for
    the whole 180 s run while both EW ambulances' requests were dropped:
    1 of 4 EVs passed, longest wait 165 s.
  * Nothing ordered two EVs on crossing paths. ICA never slows an EV, so two
    ambulances on conflicting movements entered the box together
    (`opposing_left`, `four_turning`: a left-turner and the opposing straight
    EV in the box at the same tick).

WHAT IT DOES. One object, called once per tick from the engine before the
signal controller runs, is the only authority that

  1. RANKS the EVs approaching each junction. The rank key is frozen when the
     EV is first enqueued -- (priority, estimated time it can be at the box,
     distance, id), the estimate being enqueue time + the later of its ETA
     and the soonest its light can turn green -- so two EVs can never swap
     places later: no priority oscillation. Measuring from enqueue time is
     what credits waiting: an EV that has waited keeps the place it earned.
  2. SERVES one approach group at a time: the controller is asked for the
     group of the served EV and nothing else. The served EV keeps the service
     until it is in the box (or gone, or has stopped asking for
     EV_ARB_RELEASE_S), so the request does not flip while it is on its way.
     Bounded: an EV that has had EV_ARB_SERVE_MAX_GREEN_S of green without
     reaching the box is passed over once for an EV on another group, so one
     stuck vehicle cannot starve the junction.
  3. RESERVES the box. An EV close enough to commit, on a green approach,
     whose movement crosses no live reservation and no higher-ranked EV that
     is about to arrive, is granted a reservation. It keeps it until it has
     physically cleared the box. Anything else with a conflicting movement is
     HELD short of its stop line (a speed factor the engine applies like a
     red light). Compatible movements (opposing straights, a follower on the
     same approach) are granted together. Holds are bounded by
     EV_ARB_HOLD_MAX_S.

WHAT IT DOES NOT DO. It never moves a vehicle, never turns a light green
(the controller keeps its minimum green, yellow and all-red), never relaxes
a clearance, gate, pedestrian or stop-line rule. An EV holding a reservation
still stops for anything physically in its way. The arbiter can only ADD a
hold, and only on an emergency vehicle.

It is pure bookkeeping over observations the engine builds; the geometry
question "do these two movements cross" is answered by a callback so the
engine's own lane geometry is the only geometry.
"""

# A served EV that has seen this much GREEN on its approach without reaching
# the box gives up its turn once to an EV on another group. 15 s covers a
# three-car queue discharging ahead of it (~2 s each plus reaction) and 60 m
# of travel; past that it is stuck on something a green light does not fix.
EV_ARB_SERVE_MAX_GREEN_S = 15.0
# A served EV that has stopped asking (left the request range, or withdrew
# under EMERGENCY_PREEMPT_YIELD_BACK_S) keeps its turn this long, so a
# one-tick dropout does not hand the junction to someone else.
EV_ARB_RELEASE_S = 1.0
# Grants are issued from this far out at the least (or the EV's own stopping
# distance plus EV_ARB_GRANT_MARGIN_M, if longer): far enough that an EV that
# is NOT granted is told while it can still stop at its line.
EV_ARB_GRANT_M = 30.0
EV_ARB_GRANT_MARGIN_M = 5.0
# An EV only joins a junction's queue inside this distance of its stop line
# unless it is already asking for priority there.
EV_ARB_ZONE_M = 60.0
# A lower-ranked EV does not take the box ahead of a higher-ranked EV with a
# crossing movement that is due at its own line within this window of it.
EV_ARB_YIELD_WINDOW_S = 4.0
# Backstops. A reservation granted to an EV that then never reaches the box
# is dropped after this long; a hold that has lasted this long is released.
# Both are counted -- each one is a finding, not normal operation.
EV_ARB_RESERVATION_MAX_S = 25.0
EV_ARB_HOLD_MAX_S = 30.0
# A granted EV that can no longer enter (a vehicle it cannot pass is ahead of
# it, or its exit is occupied) gives its reservation back after this long.
EV_ARB_BLOCKED_RELEASE_S = 2.0


class _Entry:
    __slots__ = ("vid", "key", "group", "movement", "enqueued", "last_seen",
                 "requesting", "last_request", "inside", "dist_m", "eta_s",
                 "signal_green", "committed", "grant_range_m", "must_go",
                 "speed_mps", "can_enter")

    def __init__(self, vid, key, now):
        self.vid = vid
        self.key = key
        self.enqueued = now
        self.last_seen = now
        self.last_request = None
        self.group = None
        self.movement = None
        self.requesting = False
        self.inside = False
        self.dist_m = 0.0
        self.eta_s = 0.0
        self.signal_green = False
        self.committed = False
        self.grant_range_m = EV_ARB_GRANT_M
        self.must_go = False
        self.speed_mps = 0.0
        self.can_enter = True


class _Junction:
    __slots__ = ("entries", "reservations", "serving", "serving_green_s",
                 "deferred", "group", "holds")

    def __init__(self):
        self.entries = {}        # vid -> _Entry
        self.reservations = {}   # vid -> {"movement", "granted_at", "reason"}
        self.serving = None      # vid whose group the controller is asked for
        self.serving_green_s = 0.0
        self.deferred = set()    # passed over once for exceeding its budget
        self.group = None        # group requested this tick (None = none)
        self.holds = {}          # vid -> {"since", "blocker", "reason"}

    def ranked(self):
        return sorted(self.entries.values(), key=lambda e: e.key)


class EmergencyArbiter:
    """The single per-junction authority for emergency priority."""

    def __init__(self):
        self.junctions = {}
        self._where = {}               # vid -> junction id it is queued at
        self._holds_by_vid = {}        # vid -> hold dict (+ junction), this tick
        self.stats = {
            "grants": 0,
            "holds": 0,                # hold episodes started
            "holds_for_reservation": 0,
            "holds_for_higher_rank": 0,
            "hold_backstop_releases": 0,
            "reservation_backstop_releases": 0,
            "blocked_releases": 0,     # granted, then could not enter
            "committed_into_conflict": 0,  # must be 0; see _step_junction
            "service_changes": 0,      # served group changed at a junction
            "service_rotations": 0,    # served EV passed over (budget)
        }
        self.log = []                  # recent decisions, bounded
        self._log_limit = 200

    # ── public reads ─────────────────────────────────────────────────────

    def requested_group(self, junction_id):
        j = self.junctions.get(junction_id)
        return j.group if j else None

    def served_vehicle(self, junction_id):
        j = self.junctions.get(junction_id)
        return j.serving if j else None

    def served_inside(self, junction_id):
        """True while the served EV is in the box, finishing its movement."""
        j = self.junctions.get(junction_id)
        e = j.entries.get(j.serving) if j and j.serving else None
        return bool(e and e.inside)

    def active_junctions(self):
        return [jid for jid, j in self.junctions.items() if j.group]

    def hold_for(self, vehicle_id):
        """{"junction", "blocker", "reason", "since"} if this EV must hold
        short of its stop line this tick, else None."""
        return self._holds_by_vid.get(vehicle_id)

    def is_granted(self, vehicle_id):
        jid = self._where.get(vehicle_id)
        j = self.junctions.get(jid) if jid else None
        return bool(j and vehicle_id in j.reservations)

    def movement_of(self, vehicle_id):
        jid = self._where.get(vehicle_id)
        j = self.junctions.get(jid) if jid else None
        entry = j.entries.get(vehicle_id) if j else None
        return entry.movement if entry else None

    def reset(self):
        self.__init__()

    def summary(self):
        active = {}
        for jid, j in self.junctions.items():
            if not j.entries and not j.reservations:
                continue
            active[jid] = {
                "order": [e.vid for e in j.ranked()],
                "serving": j.serving,
                "requested_group": j.group,
                "reservations": sorted(j.reservations),
                "holds": {vid: h["reason"] for vid, h in j.holds.items()},
            }
        return {"stats": dict(self.stats), "junctions": active,
                "recent": self.log[-10:]}

    # ── per tick ────────────────────────────────────────────────────────

    def step(self, now, dt, observations, conflicts):
        """
        observations: list of dicts, one per emergency vehicle that is
          approaching a signalled junction or inside one:
            vid, junction, inside (bool), group, movement (in_lane, out_lane),
            dist_m (centre to stop line, 0 inside), eta_s, requesting (bool),
            signal_green (bool), committed (bool), must_go (bool: cannot
            stop before its line any more), grant_range_m, priority (int,
            higher first).
        conflicts(junction_id, movement_a, movement_b) -> bool.
        """
        seen = {}
        for ob in observations:
            seen[ob["vid"]] = ob

        # An EV queued at one junction that is now observed at another (or
        # not at all) leaves the first one's queue and reservations.
        for vid, jid in list(self._where.items()):
            ob = seen.get(vid)
            if ob is None or ob["junction"] != jid:
                self._forget(jid, vid, now, "cleared" if ob is not None else "gone")

        for vid, ob in seen.items():
            jid = ob["junction"]
            j = self.junctions.setdefault(jid, _Junction())
            entry = j.entries.get(vid)
            if entry is None:
                if not (ob["inside"] or ob["requesting"]
                        or ob["dist_m"] <= EV_ARB_ZONE_M):
                    continue
                # Frozen rank key: higher priority first, then the estimated
                # time it can actually be at the box -- its arrival, or the
                # soonest its light can turn green, whichever is later --
                # measured from when it joined (so earlier arrivals and
                # longer waits come first), then nearer, then id (stable
                # tie-break). Ignoring the light put an ambulance 0.2 s
                # further out but facing red ahead of three on the current
                # green, and cost all of them a 13.5 s change interval
                # (measured, `waves`).
                arrive = now + max(ob["eta_s"], ob.get("signal_wait_s") or 0.0)
                key = (-int(ob.get("priority", 0)), round(arrive, 1),
                       round(ob["dist_m"], 1), vid)
                entry = j.entries[vid] = _Entry(vid, key, now)
                self._where[vid] = jid
            entry.last_seen = now
            if ob["movement"] is not None and (entry.movement is None or not ob["inside"]):
                entry.movement = ob["movement"]
            if ob["group"] and not ob["inside"]:
                entry.group = ob["group"]
            entry.requesting = bool(ob["requesting"]) and not ob["inside"]
            if entry.requesting:
                entry.last_request = now
            entry.inside = bool(ob["inside"])
            entry.dist_m = ob["dist_m"]
            entry.eta_s = ob["eta_s"]
            entry.signal_green = bool(ob["signal_green"])
            entry.committed = bool(ob["committed"])
            entry.grant_range_m = ob.get("grant_range_m", EV_ARB_GRANT_M)
            entry.must_go = bool(ob.get("must_go"))
            entry.speed_mps = float(ob.get("speed_mps", 0.0))
            entry.can_enter = bool(ob.get("can_enter", True))

        self._holds_by_vid = {}
        for jid, j in self.junctions.items():
            self._step_junction(jid, j, now, dt, conflicts)
        for jid in [k for k, j in self.junctions.items()
                    if not j.entries and not j.reservations]:
            del self.junctions[jid]

    def _forget(self, jid, vid, now, why):
        j = self.junctions.get(jid)
        self._where.pop(vid, None)
        if j is None:
            return
        j.entries.pop(vid, None)
        j.holds.pop(vid, None)
        j.deferred.discard(vid)
        if j.reservations.pop(vid, None) is not None:
            self._note(now, jid, vid, "release", why)
        if j.serving == vid:
            j.serving = None
            j.serving_green_s = 0.0
            j.deferred.clear()

    def _step_junction(self, jid, j, now, dt, conflicts):
        ranked = j.ranked()

        # ── reservations: auto for anything inside, backstop the rest ────
        for e in ranked:
            if e.inside and e.vid not in j.reservations:
                j.reservations[e.vid] = {"movement": e.movement,
                                         "granted_at": now, "reason": "inside"}
                self._note(now, jid, e.vid, "reserve", "inside")
            if e.inside:
                j.reservations[e.vid]["movement"] = e.movement
        for vid, res in list(j.reservations.items()):
            e = j.entries.get(vid)
            if e is None or e.inside:
                continue
            if not (e.signal_green or e.committed or e.must_go):
                # Its light is no longer green and it can still stop: it will
                # stop at the line, so it is not about to use the box. Holding
                # the box for it would only make others wait for nothing.
                del j.reservations[vid]
                self._note(now, jid, vid, "release", "signal")
            elif not e.can_enter and not e.must_go:
                # Granted, but now something ahead of it or in its exit stops
                # it using the box. Give the box back after
                # EV_ARB_BLOCKED_RELEASE_S rather than make a conflicting EV
                # wait on a reservation that is not being used.
                since = res.setdefault("blocked_since", now)
                if now - since >= EV_ARB_BLOCKED_RELEASE_S:
                    del j.reservations[vid]
                    self.stats["blocked_releases"] = self.stats.get("blocked_releases", 0) + 1
                    self._note(now, jid, vid, "release", "cannot_enter")
            elif now - res["granted_at"] >= EV_ARB_RESERVATION_MAX_S:
                del j.reservations[vid]
                self.stats["reservation_backstop_releases"] += 1
                self._note(now, jid, vid, "release", "backstop")
            else:
                res.pop("blocked_since", None)

        # ── signal service: one group, held until the served EV is in ────
        waiting = [e for e in ranked if not e.inside and e.requesting]
        current = j.entries.get(j.serving) if j.serving else None
        if current is not None:
            # Once it is in the box the next EV is served: the controller's
            # own yellow and all-red (6.5 s here) run before any conflicting
            # green, which is the protected time a vehicle already in the
            # box has always had, and its RESERVATION -- which is what keeps
            # other emergency vehicles out -- lasts until it has physically
            # cleared. (Holding the green until it cleared was measured too:
            # about 1.2 s slower per hand-over, no safety difference.)
            stopped_asking = (not current.requesting
                              and (current.last_request is None
                                   or now - current.last_request >= EV_ARB_RELEASE_S))
            if current.inside or stopped_asking:
                j.serving, current = None, None
                j.deferred.clear()
            elif (j.serving_green_s >= EV_ARB_SERVE_MAX_GREEN_S
                  and current.vid not in j.reservations
                  and any(w.group != current.group and w.vid not in j.deferred
                          for w in waiting)):
                j.deferred.add(current.vid)
                self.stats["service_rotations"] += 1
                self._note(now, jid, current.vid, "rotate",
                           f"{j.serving_green_s:.1f}s green without entering")
                j.serving, current = None, None
        if current is None and waiting:
            # Prefer an EV already granted the box on its way in (its green
            # must not be cut under it), then rank order, skipping an EV that
            # was just passed over.
            granted = [w for w in waiting if w.vid in j.reservations]
            fresh = [w for w in waiting if w.vid not in j.deferred]
            pick = (granted or fresh or waiting)[0]
            if pick.vid in j.deferred and not fresh:
                j.deferred.clear()
            j.serving = pick.vid
            j.serving_green_s = 0.0
            current = pick
            self._note(now, jid, pick.vid, "serve", pick.group)
        if current is not None and current.signal_green:
            j.serving_green_s += dt
        group = current.group if current is not None else None
        if group != j.group and group is not None and j.group is not None:
            self.stats["service_changes"] += 1
        j.group = group

        # ── entry: grant or hold, in rank order ──────────────────────────
        holds = {}
        approaching = [e for e in ranked if not e.inside]
        # An EV that can no longer stop before its line goes first: the
        # decision has been made by physics, so record it as a reservation
        # rather than pretend to hold it.
        for e in approaching:
            if (e.must_go and e.vid not in j.reservations and e.movement
                    and e.vid not in j.holds
                    and (e.signal_green or e.committed)):
                if any(vid != e.vid and res["movement"]
                       and conflicts(jid, e.movement, res["movement"])
                       for vid, res in j.reservations.items()):
                    # Should be unreachable: a conflicting EV is held from
                    # its grant range, which is longer than its stopping
                    # distance. Counted so a regression is visible.
                    self.stats["committed_into_conflict"] = (
                        self.stats.get("committed_into_conflict", 0) + 1)
                j.reservations[e.vid] = {"movement": e.movement,
                                         "granted_at": now, "reason": "committed"}
                self.stats["grants"] += 1
                self._note(now, jid, e.vid, "reserve", "committed")
        held_now = set()
        for idx, e in enumerate(approaching):
            if e.vid in j.reservations or e.movement is None:
                continue
            blocker, reason = None, None
            for vid, res in j.reservations.items():
                if vid != e.vid and res["movement"] and conflicts(jid, e.movement, res["movement"]):
                    blocker, reason = vid, "reservation"
                    break
            if blocker is None:
                # A higher-ranked EV with a crossing movement that is on its
                # way in right now (moving, green, not itself held) and due at
                # its line within EV_ARB_YIELD_WINDOW_S of this one: do not
                # take the box from under it. A higher-ranked EV that is
                # stopped (queued, held) does not hold anyone -- the box goes
                # to whoever can use it.
                for h in approaching[:idx]:
                    if (h.vid not in j.reservations and h.movement
                            and h.vid not in held_now
                            and h.speed_mps > 0.5 and h.can_enter
                            and (h.signal_green or h.committed)
                            and h.eta_s <= max(e.eta_s, e.dist_m / max(e.speed_mps, 0.5))
                            + EV_ARB_YIELD_WINDOW_S
                            and conflicts(jid, e.movement, h.movement)):
                        blocker, reason = h.vid, "higher_rank"
                        break
            if blocker is not None:
                held_now.add(e.vid)
                prev = j.holds.get(e.vid)
                since = prev["since"] if prev else now
                if prev is None:
                    self.stats["holds"] += 1
                    self.stats["holds_for_" + ("reservation" if reason == "reservation"
                                               else "higher_rank")] += 1
                    self._note(now, jid, e.vid, "hold", f"{reason}:{blocker}")
                # Backstop only for yielding to an EV that has not got the
                # box. A live reservation is never overridden: it ends when
                # its EV clears the box, its light turns, or its own backstop.
                if reason == "higher_rank" and now - since >= EV_ARB_HOLD_MAX_S:
                    if prev is None or not prev.get("expired"):
                        self.stats["hold_backstop_releases"] += 1
                        self._note(now, jid, e.vid, "hold_expired", blocker)
                    holds[e.vid] = {"since": since, "blocker": blocker,
                                    "reason": reason, "expired": True}
                    continue
                holds[e.vid] = {"since": since, "blocker": blocker, "reason": reason}
                self._holds_by_vid[e.vid] = {"junction": jid, "blocker": blocker,
                                             "reason": reason, "since": since}
                continue
            if ((e.signal_green or e.committed) and e.can_enter
                    and e.dist_m <= e.grant_range_m):
                j.reservations[e.vid] = {"movement": e.movement,
                                         "granted_at": now, "reason": "granted"}
                self.stats["grants"] += 1
                self._note(now, jid, e.vid, "reserve", "granted")
        # A hold that expired stays expired until the conflict goes away, so
        # the backstop is not re-armed every tick.
        j.holds = holds

    def _note(self, now, jid, vid, what, detail):
        self.log.append({"time": round(now, 3), "junction": jid,
                         "vehicle_id": vid, "event": what, "detail": detail})
        if len(self.log) > self._log_limit:
            del self.log[:-self._log_limit]
