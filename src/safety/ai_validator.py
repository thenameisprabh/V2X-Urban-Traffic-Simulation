"""
Deterministic safety validation of AI decisions.

Every proposal in an AIDecision -- from a live model, the deterministic
fallback, or a replay -- passes through here before anything is applied.
Each one comes out ACCEPTED, MODIFIED (with what changed and why) or
REJECTED (with why), and the per-check record is kept for the ledger.

What the AI is structurally unable to do (these are properties of the
executor's design, re-asserted here so a rejected attempt is recorded):

  * raise any vehicle's speed        advisories enter the engine's min()
  * run a red light                  the signal factor and the hard stop-
                                     line enforcement are untouched
  * bypass pedestrian / collision    those factors are untouched and still
    safety                           bind through the same min()
  * move, teleport, spawn or         no such action exists in the schema
    despawn anything
  * set a signal                     priority goes through
                                     IntersectionManager.set_emergency_active,
                                     which keeps min-green / yellow / all-red
  * disable a detector or rule       no such action exists

What this module decides on live state:

  speed       vehicle exists, is connected and in scope, is not clearing
              a junction box / turn arc / crossing band (slowing a vehicle
              inside a conflict zone keeps it there), is not an emergency
              vehicle (unless it is the scope's own ego), the advisory is
              not expired, cites evidence present in its context, and the
              vehicle's AI hold budget is not exhausted. A target below
              MIN_AI_SPEED_FACTOR of free speed is raised to that floor:
              the AI never stops a vehicle outright -- stops belong to the
              deterministic layer, which can prove them bounded.
  route       vehicle exists, is connected, is not an emergency vehicle,
              the named junction is its next one, it is inside the route
              window (far enough that no prediction has been cached for
              that junction yet), the movement is one the engine itself
              lists as legal right now, and no preference is already
              locked for that vehicle at that junction.
  priority    the vehicle is an emergency vehicle on an active mission,
              the junction is its next signalled one, and it is within
              the preemption request range the engine already uses.
"""

from typing import Any

import math
from collections import deque

from src.simulation_engine import EMERGENCY_PREEMPT_ROUTE_RANGE_M

ACCEPTED = "ACCEPTED"
MODIFIED = "MODIFIED"
REJECTED = "REJECTED"

# Context time -> application time, per kind. Speed advice is tactical and
# goes stale fast; a priority request less so; a route preference is
# re-checked against live state (junction, window, legality) anyway.
MAX_AGE_S = {"speed": 1.0, "priority": 2.0, "route": 5.0, "hazard": 5.0}
DECISION_MAX_AGE_S = MAX_AGE_S["speed"]
FUTURE_CONTEXT_TOLERANCE_S = 0.01   # < one 60 Hz tick; > the 1 ms rounding
MIN_AI_SPEED_FACTOR = 0.10        # of free (weather-scaled) speed
HOLD_FACTOR = 0.5                 # advisories below this count as a hold
HOLD_WINDOW_S = 20.0
HOLD_BUDGET_S = 8.0               # max AI hold time per vehicle per window
ROUTE_MIN_DISTANCE_M = 70.0       # see Phase 4: beyond every predictive reach
ROUTE_MAX_DISTANCE_M = 200.0


class HoldBudget:
    """Per-vehicle record of time spent under a binding AI slow-down."""

    def __init__(self):
        self._intervals = {}

    def used(self, vehicle_id, now):
        q = self._intervals.get(vehicle_id)
        if not q:
            return 0.0
        while q and q[0][1] < now - HOLD_WINDOW_S:
            q.popleft()
        return sum(min(e, now) - max(s, now - HOLD_WINDOW_S)
                   for s, e in q if e > now - HOLD_WINDOW_S)

    def record(self, vehicle_id, start, end):
        q = self._intervals.setdefault(vehicle_id, deque())
        if q and q[-1][1] >= start:            # merge overlap
            s, e = q.pop()
            q.append((s, max(e, end)))
        else:
            q.append((start, end))

    def clear(self):
        self._intervals.clear()


class ValidatedItem:
    __slots__ = ("kind", "index", "status", "reasons", "checks", "proposal",
                 "applied")

    def __init__(self, kind, index, proposal):
        self.kind = kind
        self.index = index
        self.status = ACCEPTED
        self.reasons = []
        self.checks = {}
        self.proposal = proposal
        self.applied: dict | None = None

    def check(self, name, ok, reason=None):
        self.checks[name] = bool(ok)
        if not ok:
            self.status = REJECTED
            if reason:
                self.reasons.append(reason)
        return ok

    def modify(self, name, reason):
        self.checks[name] = "modified"
        if self.status != REJECTED:
            self.status = MODIFIED
        self.reasons.append(reason)

    def to_dict(self):
        return {"kind": self.kind, "index": self.index, "status": self.status,
                "reasons": self.reasons, "checks": self.checks,
                "proposal": self.proposal, "applied": self.applied}


class ValidationReport:
    def __init__(self, decision_status, items, reasons):
        self.decision_status = decision_status
        self.items = items
        self.reasons = reasons

    def accepted(self, kind=None):
        return [i for i in self.items if i.status in (ACCEPTED, MODIFIED)
                and (kind is None or i.kind == kind)]

    def counts(self):
        out = {ACCEPTED: 0, MODIFIED: 0, REJECTED: 0}
        for i in self.items:
            out[i.status] += 1
        return out

    def to_dict(self):
        return {"decision_status": self.decision_status,
                "reasons": self.reasons, "counts": self.counts(),
                "items": [i.to_dict() for i in self.items]}


def context_evidence_ids(ctx):
    """Every id a decision may legitimately cite."""
    ids = set()
    for o in ctx.get("objects", []):
        for k in ("id", "lidar_track_id", "v2x_sender_id"):
            if o.get(k):
                ids.add(o[k])
    for c in ctx.get("conflicts", []):
        ids.update([c["a"], c["b"], f"{c['a']}|{c['b']}", f"{c['b']}|{c['a']}"])
    for e in ctx.get("emergency", []):
        ids.add(e["vehicle_id"])
    for q in ctx.get("queues", []):
        ids.add(q["lane_id"])
    for s in ctx.get("signals", []):
        ids.add(s["intersection_id"])
        ids.add(f"spat_{s['intersection_id']}")
    if ctx.get("ego"):
        ids.add(ctx["ego"]["vehicle_id"])
    if ctx.get("map"):
        ids.add(ctx["map"]["intersection_id"])
    for i in ctx.get("v2x", {}).get("ica", []):
        ids.update([i["sender"], i["receiver"]])
    return ids


class AIDecisionValidator:

    def __init__(self, budget=None):
        self.budget = budget or HoldBudget()

    # ── engine reads (read-only) ────────────────────────────────────────
    @staticmethod
    def _free_speed_mps(engine, v):
        lane = engine.road_network.get_lane(v.lane_id)
        road = engine.road_network.get_road(lane.road_id) if lane else None
        length = engine.road_network.get_road_length(road) if road else 0.0
        return max(0.0, v.base_speed * length * engine.weather.desired_speed_factor)

    @staticmethod
    def _in_conflict_zone(engine, v):
        if getattr(v, "turn_arc", None) is not None:
            return "on a turn arc"
        for iid, occ in (engine._intersection_occupants or {}).items():
            if v.id in occ:
                return f"inside junction box {iid}"
        pos = engine._get_vehicle_world_pos(v)
        if pos and engine._vehicle_is_on_a_crossing(pos, tolerance_m=3.0):
            return "on a pedestrian crossing band"
        return None

    # ── entry point ─────────────────────────────────────────────────────
    def validate(self, decision, context, engine, now, route_locks=None):
        """
        decision: a parsed AIDecision. context: the AIContext dict it
        answers. route_locks: {(vehicle_id, intersection_id)} already set.
        """
        route_locks = route_locks or set()
        items = []
        reasons = []
        ctx_time = float(context["time"]["sim_time_s"])
        age = now - ctx_time
        # A context "from the future" can only predate an engine clock reset
        # (engine.clear()): it describes a world that no longer exists. The
        # context time is rounded to 1 ms, hence the small tolerance.
        future = age < -FUTURE_CONTEXT_TOLERANCE_S
        stale_kind = {k: future or age > limit for k, limit in MAX_AGE_S.items()}
        stale = stale_kind["speed"]
        mismatched = decision.context_hash != context.get("context_hash")
        if mismatched:
            reasons.append("decision answers a different context "
                           "(context_hash mismatch)")
        if future:
            reasons.append(f"stale: context is {-age:.2f} s ahead of the engine "
                           "clock (clock was reset)")
        elif stale:
            reasons.append(f"stale: {age:.2f} s after its context "
                           f"(speed limit {MAX_AGE_S['speed']} s)")

        vehicles = {v.id: v for v in engine.vehicles}
        evidence_ids = context_evidence_ids(context)
        controllable = set(context.get("controllable_vehicles", []))
        ego_id = (context.get("ego") or {}).get("vehicle_id")
        if ego_id:
            controllable.add(ego_id)

        seen_vehicles = set()
        for idx, a in enumerate(decision.actions):
            item = ValidatedItem("speed", idx, a.model_dump(mode="json"))
            items.append(item)
            if not item.check("context_match", not mismatched,
                              "context_hash mismatch"):
                continue
            if not item.check("fresh", not stale, "decision is stale"):
                continue
            self._validate_speed(item, a, engine, vehicles, controllable,
                                 evidence_ids, ego_id, ctx_time, now,
                                 seen_vehicles)

        for idx, r in enumerate(decision.route_preferences):
            item = ValidatedItem("route", idx, r.model_dump(mode="json"))
            items.append(item)
            if not (item.check("context_match", not mismatched,
                               "context_hash mismatch")
                    and item.check("fresh", not stale_kind["route"],
                                   "decision is stale")):
                continue
            self._validate_route(item, r, engine, vehicles, controllable,
                                 evidence_ids, route_locks)

        for idx, p in enumerate(decision.priority_requests):
            item = ValidatedItem("priority", idx, p.model_dump(mode="json"))
            items.append(item)
            if not (item.check("context_match", not mismatched,
                               "context_hash mismatch")
                    and item.check("fresh", not stale_kind["priority"],
                                   "decision is stale")):
                continue
            self._validate_priority(item, p, engine, vehicles, evidence_ids,
                                    ctx_time, now)

        for idx, h in enumerate(decision.hazards):
            item = ValidatedItem("hazard", idx, h.model_dump(mode="json"))
            items.append(item)
            # Informational only, but a late or mismatched answer must not
            # make the whole decision count as accepted.
            if not (item.check("context_match", not mismatched,
                               "context_hash mismatch")
                    and item.check("fresh", not stale_kind["hazard"],
                                   "decision is stale")):
                continue
            unknown = [i for i in h.object_ids if i not in evidence_ids]
            if unknown:
                item.check("objects_in_context", False,
                           f"cites objects not in its context: {unknown}")
            else:
                item.checks["objects_in_context"] = True
                item.applied = {"informational": True}

        if not items:
            status = REJECTED if (mismatched or stale_kind["hazard"]) else ACCEPTED
        elif all(i.status == REJECTED for i in items):
            status = REJECTED
        elif any(i.status == REJECTED for i in items):
            status = "PARTIAL"
        else:
            status = ACCEPTED
        return ValidationReport(status, items, reasons)

    # ── speed ───────────────────────────────────────────────────────────
    def _validate_speed(self, item, a, engine, vehicles, controllable,
                        evidence_ids, ego_id, ctx_time, now, seen):
        v = vehicles.get(a.vehicle_id)
        if not item.check("vehicle_exists", v is not None,
                          f"{a.vehicle_id} is not in the simulation"):
            return
        if not item.check("controllable", a.vehicle_id in controllable,
                          f"{a.vehicle_id} is not a connected vehicle in "
                          "this decision's scope"):
            return
        if not item.check("unique_vehicle", a.vehicle_id not in seen,
                          "a second advisory for the same vehicle"):
            return
        seen.add(a.vehicle_id)
        cited = [e for e in a.evidence if e in evidence_ids]
        if not item.check("evidence_in_context",
                          bool(a.evidence) and len(cited) == len(a.evidence),
                          "evidence missing or not present in the context: "
                          f"{[e for e in a.evidence if e not in evidence_ids]}"):
            return
        if a.target_object is not None and not item.check(
                "target_in_context", a.target_object in evidence_ids,
                f"target {a.target_object} is not in the context"):
            return
        if getattr(v, "type", None) == "emergency" and a.vehicle_id != ego_id:
            item.check("not_emergency_vehicle", False,
                       "emergency vehicles are governed by the deterministic "
                       "emergency controller")
            return
        item.checks["not_emergency_vehicle"] = True
        zone = self._in_conflict_zone(engine, v)
        if not item.check("not_clearing_conflict_zone", zone is None,
                          f"vehicle is {zone}; slowing it there would hold it "
                          "in the conflict zone"):
            return
        expires = ctx_time + a.duration_s
        if not item.check("not_expired", expires > now,
                          f"expired at {expires:.2f} s (now {now:.2f} s)"):
            return
        free = self._free_speed_mps(engine, v)
        current = float(engine._vehicle_speed_mps(v))
        target = float(a.target_speed_mps)
        if not item.check("finite_speed", math.isfinite(target) and target >= 0,
                          "target speed must be finite and >= 0"):
            return
        floor = MIN_AI_SPEED_FACTOR * free
        if target < floor:
            item.modify("stop_floor",
                        f"target {target:.2f} m/s raised to the AI floor "
                        f"{floor:.2f} m/s: the AI may slow a vehicle but never "
                        "stop it; stops belong to the deterministic layer")
            target = floor
        factor = (target / free) if free > 0 else 1.0
        binding = a.type.value != "MAINTAIN_SPEED" and target < current - 1e-6
        item.checks["cannot_raise_speed"] = True
        if factor < HOLD_FACTOR and binding:
            used = self.budget.used(a.vehicle_id, now)
            if not item.check("hold_budget", used + (expires - now) <= HOLD_BUDGET_S,
                              f"hold budget exhausted: {used:.1f} s of AI hold "
                              f"in the last {HOLD_WINDOW_S:.0f} s "
                              f"(limit {HOLD_BUDGET_S:.0f} s)"):
                return
        item.applied = {
            "vehicle_id": a.vehicle_id,
            "action_type": a.type.value,
            "target_speed_mps": round(target, 3),
            "factor": round(min(1.0, factor), 4),
            "binding": binding,
            "speed_at_validation_mps": round(current, 3),
            "free_speed_mps": round(free, 3),
            "created_sim_time": round(ctx_time, 3),
            "expires_sim_time": round(expires, 3),
            "constraints": ["final speed = min(deterministic factors, AI "
                            "factor): cannot exceed the deterministic speed",
                            "signal, pedestrian, collision and stop-line "
                            "rules unchanged"],
        }
        if not binding:
            item.reasons.append("non-binding: target is at or above the "
                                "current speed and the AI cannot raise speed")

    # ── route ───────────────────────────────────────────────────────────
    def _validate_route(self, item, r, engine, vehicles, controllable,
                        evidence_ids, route_locks):
        v = vehicles.get(r.vehicle_id)
        if not item.check("vehicle_exists", v is not None,
                          f"{r.vehicle_id} is not in the simulation"):
            return
        if not item.check("controllable", r.vehicle_id in controllable,
                          f"{r.vehicle_id} is not connected / in scope"):
            return
        if not item.check("not_emergency_vehicle",
                          getattr(v, "type", None) != "emergency",
                          "emergency routing is owned by the deterministic "
                          "mission guidance"):
            return
        if not item.check("evidence_in_context",
                          bool(r.evidence) and all(e in evidence_ids
                                                   for e in r.evidence),
                          "evidence missing or not in the context"):
            return
        if not item.check("not_turning", getattr(v, "turn_arc", None) is None,
                          "vehicle is already turning"):
            return
        upcoming = engine._get_upcoming_signal(v)
        if not item.check("junction_is_next",
                          upcoming is not None and upcoming[0] == r.intersection_id,
                          f"{r.intersection_id} is not this vehicle's next "
                          f"junction ({upcoming[0] if upcoming else None})"):
            return
        if upcoming is None:
            return
        dist = upcoming[2]
        if not item.check("route_window",
                          ROUTE_MIN_DISTANCE_M <= dist <= ROUTE_MAX_DISTANCE_M,
                          f"{dist:.1f} m from the stop line; route preferences "
                          f"are accepted only {ROUTE_MIN_DISTANCE_M:.0f}-"
                          f"{ROUTE_MAX_DISTANCE_M:.0f} m out, before any "
                          "prediction of that turn is cached"):
            return
        if not item.check("not_already_locked",
                          (r.vehicle_id, r.intersection_id) not in route_locks,
                          "a preference is already locked for this vehicle at "
                          "this junction"):
            return
        legal_fn = getattr(engine, "_legal_movements", None)
        if not item.check("legality_source_available", legal_fn is not None,
                          "engine exposes no legal-movement set"):
            return
        ix = engine.road_network.get_intersection(r.intersection_id)
        movements: Any = (legal_fn(ix, v.lane_id)
                          if callable(legal_fn) and ix is not None else [])
        lanes = [lane for name, lane in movements if name == r.movement]
        if not item.check("movement_legal", bool(lanes),
                          f"'{r.movement}' is not legal here now; legal: "
                          f"{sorted({n for n, _ in movements})}"):
            return
        item.applied = {"vehicle_id": r.vehicle_id,
                        "intersection_id": r.intersection_id,
                        "movement": r.movement, "to_lane_id": lanes[0],
                        "legal_movements": [list(m) for m in movements],
                        "distance_to_stop_line_m": round(dist, 1)}

    # ── priority ────────────────────────────────────────────────────────
    def _validate_priority(self, item, p, engine, vehicles, evidence_ids,
                           ctx_time, now):
        v = vehicles.get(p.emergency_vehicle_id)
        if not item.check("vehicle_exists", v is not None,
                          f"{p.emergency_vehicle_id} is not in the simulation"):
            return
        if not item.check("is_emergency", getattr(v, "type", None) == "emergency",
                          "only emergency vehicles may be given priority"):
            return
        mission = engine.emergency_missions.get(v.id)
        if not item.check("mission_active",
                          mission is not None and mission.state == "RESPONDING",
                          "no active (RESPONDING) mission"):
            return
        if not item.check("evidence_in_context",
                          bool(p.evidence) and all(e in evidence_ids
                                                   for e in p.evidence),
                          "evidence missing or not in the context"):
            return
        upcoming = engine._get_upcoming_signal(v)
        if not item.check("junction_is_next",
                          upcoming is not None and upcoming[0] == p.intersection_id,
                          f"{p.intersection_id} is not the vehicle's next "
                          "signalled junction"):
            return
        if upcoming is None:
            return
        if not item.check("within_request_range",
                          upcoming[2] <= EMERGENCY_PREEMPT_ROUTE_RANGE_M,
                          f"{upcoming[2]:.0f} m out; the controller accepts "
                          f"requests within {EMERGENCY_PREEMPT_ROUTE_RANGE_M:.0f} m"):
            return
        expires = ctx_time + p.duration_s
        if not item.check("not_expired", expires > now, "expired"):
            return
        group = engine.road_network.get_lane_group(v.lane_id, p.intersection_id)
        if not item.check("approach_group_known", bool(group),
                          "approach group unknown"):
            return
        item.applied = {"emergency_vehicle_id": v.id,
                        "intersection_id": p.intersection_id,
                        "approach_group": group,
                        "distance_m": round(upcoming[2], 1),
                        "created_sim_time": round(ctx_time, 3),
                        "expires_sim_time": round(expires, 3),
                        "interface": "IntersectionManager.set_emergency_active",
                        "constraints": ["controller keeps minimum green, "
                                        "yellow and all-red"]}
