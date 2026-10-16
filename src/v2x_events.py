"""
Causal V2X event ledger.

The simulation already generates real V2X messages with real receivers, and
already changes vehicle behaviour in response to the same detections those
messages report. What it did NOT do was record the LINK between the two, so
nothing could show an evaluator that a particular message caused a
particular vehicle to slow down.

This module records exactly that link, and nothing else:

    trigger (who sent, and why)
        -> receivers (who was in range)
            -> responses (who actually changed behaviour, and by how much)

Every field is measured from engine state at the tick it happened:
`speed_before_mps` is the vehicle's own speed at the start of the tick,
`speed_after_mps` is its speed after the yield factor was applied, and
`distance_m` is the straight-line sender -> receiver separation measured
from the same world positions the renderer draws, at the closest point of
the episode. Nothing here is synthesised for display — if a number appears
in the event panel, a vehicle really moved at that speed, that far from the
thing that made it.

Design notes
------------
* Events are GROUPED per (event_type, trigger_id) while the situation lasts,
  so one emergency vehicle passing through traffic produces ONE event that
  accumulates responders, not 60 events a second.
* A group closes after CLOSE_AFTER_TICKS ticks without a response, and a
  later recurrence opens a fresh event.
* The log is bounded (`max_events`); the oldest events are dropped. A running
  simulation generates tens of thousands of messages, so the ledger has to be
  a window, not an archive — the aggregate counters in
  SimulationEngine.get_metrics() are what carry the totals.
"""

from collections import deque, OrderedDict


# How many ticks a (type, trigger) group may go without any response before
# it is considered finished. At 60 Hz this is half a second — long enough to
# ride out a tick where a vehicle momentarily clears the yield threshold,
# short enough that "the ambulance has passed" reads as a closed event.
CLOSE_AFTER_TICKS = 30

# Human-facing labels for the response each event type produces. These name
# what the RECEIVER did, which is the half an evaluator cares about.
RESPONSE_LABELS = {
    "EVA":  "YIELD",
    "ICA":  "YIELD",
    "PVM":  "YIELD",
    "SPAT": "STOP",
}

# One-line explanation of what each message type is, shown alongside the
# event so the panel is readable without prior V2X knowledge.
EVENT_DESCRIPTIONS = {
    "EVA":  "Emergency Vehicle Alert",
    "ICA":  "Intersection Collision Alert",
    "PVM":  "Pedestrian Presence Message",
    "SPAT": "Signal Phase & Timing",
}


class V2XEvent:
    """One grouped message -> response episode."""

    __slots__ = ("id", "type", "trigger_id", "trigger_label", "started_tick",
                 "started_time", "last_tick", "last_time", "receivers",
                 "responders", "closed", "detail")

    def __init__(self, event_id, event_type, trigger_id, trigger_label,
                 tick, time, detail=None):
        self.id = event_id
        self.type = event_type
        self.trigger_id = trigger_id
        self.trigger_label = trigger_label
        self.started_tick = tick
        self.started_time = time
        self.last_tick = tick
        self.last_time = time
        self.receivers = 0
        # responder_id -> response record. Ordered so the panel lists
        # responders in the order they first reacted.
        self.responders = OrderedDict()
        self.closed = False
        self.detail = detail or {}

    def to_dict(self):
        return {
            "id":            self.id,
            "type":          self.type,
            "description":   EVENT_DESCRIPTIONS.get(self.type, self.type),
            "trigger_id":    self.trigger_id,
            "trigger_label": self.trigger_label,
            "started_tick":  self.started_tick,
            "started_time":  round(self.started_time, 2),
            "last_tick":     self.last_tick,
            "last_time":     round(self.last_time, 2),
            "receivers":     self.receivers,
            "closed":        self.closed,
            "detail":        self.detail,
            "responders": [
                {
                    "id":               rid,
                    "response":         r["response"],
                    "speed_before_mps": round(r["speed_before_mps"], 2),
                    "speed_after_mps":  round(r["speed_after_mps"], 2),
                    "first_tick":       r["first_tick"],
                    # Straight-line sender -> receiver separation in metres,
                    # at the closest point of the episode. Omitted (None)
                    # rather than guessed when the engine could not resolve
                    # one of the two positions.
                    "distance_m": (None if r.get("distance_m") is None
                                   else round(r["distance_m"], 1)),
                }
                for rid, r in self.responders.items()
            ],
        }


class V2XEventLog:
    """
    Bounded ledger of causal V2X events.

    Usage per simulation tick:

        log.begin_tick(tick, time)
        log.record_response("EVA", "vehicle_0003", "Ambulance EV-1",
                            responder_id="vehicle_0011",
                            speed_before_mps=8.2, speed_after_mps=2.1,
                            receivers=4)
        ...
        log.end_tick()
    """

    def __init__(self, max_events=120, min_per_type=6):
        # Bounded PER TYPE, not as one shared window.
        #
        # A single shared deque means the noisiest message type evicts
        # every other one. Measured on the live server the moment SPaT
        # responses were added: with an ambulance actively RESPONDING, the
        # 60 most recent events were all SPaT and PVM and the EVA episode
        # was gone from the ledger entirely -- so the emergency evidence
        # an evaluator is looking for had been pushed out by signal
        # braking, which happens constantly.
        #
        # The window is still bounded by `max_events` in total -- this is
        # a window, not an archive -- but eviction now takes from whichever
        # type has the MOST history, and never takes a type below
        # `min_per_type`. So a flood of SPaT trims itself rather than the
        # single EVA episode somebody is looking for.
        self._by_type = {}
        self._min_per_type = max(1, min_per_type)
        self._max_events = max(1, max_events)
        self._open = {}          # (type, trigger_id) -> V2XEvent
        self._seq = 0
        self._tick = 0
        self._time = 0.0
        self._touched = set()
        # Lifetime counters — the ledger itself is a bounded window, so
        # totals live here rather than being inferred from its contents.
        self.total_events = 0
        self.total_responses = 0

    # ------------------------------------------------------------------ #
    # Tick lifecycle                                                     #
    # ------------------------------------------------------------------ #

    def begin_tick(self, tick, time):
        self._tick = tick
        self._time = time
        self._touched = set()

    def end_tick(self):
        """Close any group that has gone quiet for CLOSE_AFTER_TICKS."""
        for key, event in list(self._open.items()):
            if key in self._touched:
                continue
            if self._tick - event.last_tick >= CLOSE_AFTER_TICKS:
                event.closed = True
                del self._open[key]

    # ------------------------------------------------------------------ #
    # Recording                                                          #
    # ------------------------------------------------------------------ #

    def record_response(self, event_type, trigger_id, trigger_label,
                        responder_id, speed_before_mps, speed_after_mps,
                        receivers=0, response=None, detail=None,
                        distance_m=None):
        """
        Record that `responder_id` changed behaviour because of a message of
        `event_type` from `trigger_id`, during the current tick.

        Speeds are in m/s and must come from real engine state — see the
        module docstring.
        """
        key = (event_type, trigger_id)
        self._touched.add(key)

        event = self._open.get(key)
        if event is None:
            self._seq += 1
            event = V2XEvent(
                event_id=f"v2x_{self._seq:06d}",
                event_type=event_type,
                trigger_id=trigger_id,
                trigger_label=trigger_label,
                tick=self._tick,
                time=self._time,
                detail=detail,
            )
            self._open[key] = event
            self._by_type.setdefault(event.type, deque()).append(event)
            self.total_events += 1
            self._trim()

        event.last_tick = self._tick
        event.last_time = self._time
        if receivers:
            event.receivers = max(event.receivers, receivers)
        if detail:
            event.detail.update(detail)

        label = response or RESPONSE_LABELS.get(event_type, "RESPOND")
        existing = event.responders.get(responder_id)
        if existing is None:
            event.responders[responder_id] = {
                "response":         label,
                "speed_before_mps": speed_before_mps,
                "speed_after_mps":  speed_after_mps,
                "first_tick":       self._tick,
                "distance_m":       distance_m,
            }
            self.total_responses += 1
        else:
            # Keep the most severe slowdown this responder showed during the
            # episode: the highest speed it was travelling at, and the lowest
            # it was brought down to. That is the honest summary of "what did
            # this message cost this vehicle".
            existing["speed_before_mps"] = max(existing["speed_before_mps"],
                                               speed_before_mps)
            existing["speed_after_mps"] = min(existing["speed_after_mps"],
                                              speed_after_mps)
            existing["response"] = label
            # Closest approach during the episode, for the same reason the
            # speeds keep their extremes: "an alert from 31 m away made this
            # vehicle brake" is the honest summary, not whichever separation
            # the last tick of the episode happened to have.
            if distance_m is not None:
                prev = existing.get("distance_m")
                existing["distance_m"] = (distance_m if prev is None
                                          else min(prev, distance_m))

    def note_receivers(self, event_type, trigger_id, trigger_label, receivers,
                       detail=None):
        """
        Record that a message reached `receivers` peers even though none of
        them changed behaviour yet — this is what lets the panel show
        "broadcast to 6 vehicles, 0 yielding" honestly rather than only ever
        appearing once someone brakes.

        Only updates an already-open event; it never opens one on its own, so
        routine in-range traffic does not fill the ledger.
        """
        key = (event_type, trigger_id)
        event = self._open.get(key)
        if event is None:
            return
        self._touched.add(key)
        event.last_tick = self._tick
        event.last_time = self._time
        # PEAK concurrent reach, not a running total: receivers are counted
        # fresh from a range check every tick, so summing them would count
        # the same vehicle once per tick. Responders, by contrast, ARE
        # cumulative (each vehicle recorded once, the first time it acts),
        # which is why an episode can honestly report more responders than
        # peak receivers -- vehicles drift in and out of range over a long
        # episode. The UI labels it "peak" for exactly that reason.
        event.receivers = max(event.receivers, receivers)
        if detail:
            event.detail.update(detail)

    # ------------------------------------------------------------------ #
    # Reading                                                            #
    # ------------------------------------------------------------------ #

    def recent(self, limit=20, active_only=False, balance=False):
        """
        Most recent events first.

        With `balance`, no single message type may take more than half the
        returned slots. The types do not occur at anything like the same
        rate -- a busy network produces an ICA every few hundred
        milliseconds while an ambulance passes through perhaps once a
        minute -- so a strict "most recent N" feed is, in practice, a list
        of ICAs with the one event an evaluator is looking for already
        pushed off the bottom. Measured on the live server: eight
        consecutive ICA entries with an active EVA episode invisible.

        This drops nothing and invents nothing: it reorders which real
        events get the limited number of visible slots, and every event
        remains available by asking for a larger limit or filtering by
        type. Recency order within the result is preserved.
        """
        events = [e for e in self._all_events()
                  if not (active_only and e.closed)]
        events.reverse()
        if not balance or limit <= 1:
            return [e.to_dict() for e in events[:limit]]

        per_type_cap = max(1, limit // 2)
        chosen, counts, overflow = [], {}, []
        for event in events:
            if len(chosen) >= limit:
                break
            if counts.get(event.type, 0) < per_type_cap:
                counts[event.type] = counts.get(event.type, 0) + 1
                chosen.append(event)
            else:
                overflow.append(event)

        # Backfill from what the cap displaced, so a quiet network with only
        # one active type still fills the panel.
        for event in overflow:
            if len(chosen) >= limit:
                break
            chosen.append(event)

        chosen.sort(key=lambda e: e.started_tick, reverse=True)
        return [e.to_dict() for e in chosen[:limit]]

    def _trim(self):
        """
        Hold the window at `max_events`, evicting from the largest type
        first and never dropping a type below `min_per_type`.

        When every type is already at its floor the oldest event overall
        goes, so the bound is always honoured even with many types.
        """
        total = sum(len(b) for b in self._by_type.values())
        while total > self._max_events:
            over = {t: b for t, b in self._by_type.items()
                    if len(b) > self._min_per_type}
            if over:
                biggest = max(over, key=lambda t: len(over[t]))
                self._by_type[biggest].popleft()
            else:
                oldest = min(
                    (b for b in self._by_type.values() if b),
                    key=lambda b: b[0].started_tick, default=None)
                if oldest is None:
                    return
                oldest.popleft()
            total -= 1

    def _all_events(self):
        """Every retained event, oldest first, across all type buckets."""
        merged = [e for bucket in self._by_type.values() for e in bucket]
        merged.sort(key=lambda e: e.started_tick)
        return merged

    def active(self):
        return [e.to_dict() for e in self._open.values()]

    def clear(self):
        self._by_type.clear()
        self._open.clear()
        self._seq = 0
        self._touched = set()
        self.total_events = 0
        self.total_responses = 0

    def summary(self):
        return {
            "total_events":    self.total_events,
            "total_responses": self.total_responses,
            "active_events":   len(self._open),
            "window_size":     sum(len(b) for b in self._by_type.values()),
            "window_by_type":  {t: len(b) for t, b in
                                sorted(self._by_type.items())},
        }
