"""
EngineExecutor: the ONLY path by which validated AI items reach the engine.

It writes three bounded, expiring registries that the engine consults:

  engine.ai_advisories[vehicle_id]            speed advisories: a factor
        entered into the engine's min() of NON-vehicle speed factors, so the
        final speed can never exceed what the deterministic model commands
        and every signal / pedestrian / collision rule still binds.
  engine.ai_priority_requests[vehicle_id]     renewed each tick through
        IntersectionManager.set_emergency_active while valid; never
        overwrites a request the engine itself made for another approach.
  engine.ai_route_preferences[(vehicle, junction)]   a locked choice among
        the movements engine._legal_movements lists; used by
        _select_outgoing_lane only if still legal when the vehicle arrives.

And it turns what the ENGINE reports into ledger events:

  ACTION_APPLIED   the first tick the engine applied the item as a binding
                   constraint (speed: commanded speed WITH the AI factor was
                   lower than WITHOUT it; priority: the request flag was set;
                   route: the vehicle took the preferred movement)
  ACTION_RESULT    at expiry / after the junction, from measured state:
                   binding ticks, min / final speed, closest pedestrian,
                   collisions involving the vehicle, signal state, lane taken.

An advisory that never binds produces no ACTION_APPLIED -- it is recorded as
"never binding" in its ACTION_RESULT -- so the ledger can never credit the
AI with a slowdown the deterministic layer would have made anyway.
"""

import math

from src.safety.ai_validator import HOLD_FACTOR


class EngineExecutor:

    def __init__(self):
        self.route_locks = set()
        self._tracking = {}          # key -> state for result measurement
        self.stats = {"speed_applied": 0, "speed_never_binding": 0,
                      "priority_applied": 0, "route_taken": 0,
                      "route_not_taken": 0}

    # ── writing ─────────────────────────────────────────────────────────
    def apply(self, record, items, engine, runtime):
        now = float(engine.time)
        for item in items:
            a = item.applied
            if item.kind == "speed":
                if not a["binding"]:
                    continue                    # cannot slow it: nothing to do
                key = ("speed", a["vehicle_id"], record.decision_id)
                engine.ai_advisories[a["vehicle_id"]] = {
                    "factor": a["factor"], "expires": a["expires_sim_time"],
                    "decision_id": record.decision_id,
                    "action_type": a["action_type"],
                    "target_speed_mps": a["target_speed_mps"],
                    "target_object": item.proposal.get("target_object"),
                    "key": key}
                if a["factor"] < HOLD_FACTOR:
                    runtime.validator.budget.record(
                        a["vehicle_id"], now, a["expires_sim_time"])
                self._tracking[key] = {"record": record, "kind": "speed",
                                       "vehicle_id": a["vehicle_id"],
                                       "expires": a["expires_sim_time"],
                                       "binding_ticks": 0, "applied": False,
                                       "min_speed": None, "min_ped_m": None,
                                       "collided": False, "advisory": a}
            elif item.kind == "priority":
                vid = a["emergency_vehicle_id"]
                key = ("priority", vid, record.decision_id)
                engine.ai_priority_requests[vid] = {
                    "intersection_id": a["intersection_id"],
                    "group": a["approach_group"],
                    "expires": a["expires_sim_time"],
                    "decision_id": record.decision_id, "key": key}
                self._tracking[key] = {"record": record, "kind": "priority",
                                       "vehicle_id": vid,
                                       "intersection_id": a["intersection_id"],
                                       "group": a["approach_group"],
                                       "expires": a["expires_sim_time"],
                                       "applied_ticks": 0, "applied": False}
            elif item.kind == "route":
                k = (a["vehicle_id"], a["intersection_id"])
                engine.ai_route_preferences[k] = {
                    "movement": a["movement"], "to_lane": a["to_lane_id"],
                    "decision_id": record.decision_id, "locked_at": now}
                self.route_locks.add(k)
                self._tracking[("route",) + k] = {
                    "record": record, "kind": "route", "vehicle_id": a["vehicle_id"],
                    "intersection_id": a["intersection_id"],
                    "to_lane": a["to_lane_id"], "movement": a["movement"],
                    "from_lane": None, "locked_at": now}

    # ── measuring ───────────────────────────────────────────────────────
    @staticmethod
    def _in_collision(engine, vid):
        """Whether the engine's own collision metric currently has this
        vehicle in contact with anything (pairs keyed (('V'|'P', id), ...))."""
        for (ka, kb), sev in (getattr(engine, "_pair_severity", {}) or {}).items():
            if sev == "collision" and (ka == ("V", vid) or kb == ("V", vid)):
                return True
        return False

    def observe(self, engine, runtime):
        """Once per tick, after the engine and the runtime stepped."""
        now = float(engine.time)
        ledger = runtime.ledger
        vehicles = {v.id: v for v in engine.vehicles}
        bound = getattr(engine, "_ai_bound", {}) or {}
        pri_applied = getattr(engine, "_ai_priority_applied", {}) or {}
        ped_pos = None

        for key, st in list(self._tracking.items()):
            rec = st["record"]
            vid = st["vehicle_id"]
            v = vehicles.get(vid)
            if st["kind"] == "speed":
                b = bound.get(vid)
                if b is not None and b.get("key") == key:
                    st["binding_ticks"] += 1
                    if not st["applied"]:
                        st["applied"] = True
                        self.stats["speed_applied"] += 1
                        ledger.event(rec, "ACTION_APPLIED", b["time"], b["tick"],
                                     kind="speed", vehicle_id=vid,
                                     action_type=st["advisory"]["action_type"],
                                     speed_before_mps=b["speed_before_mps"],
                                     commanded_with_ai_mps=b["commanded_with_ai_mps"],
                                     commanded_without_ai_mps=b["commanded_without_ai_mps"],
                                     ai_factor=st["advisory"]["factor"])
                if v is not None:
                    st["collided"] |= self._in_collision(engine, vid)
                    sp = float(engine._vehicle_speed_mps(v))
                    st["min_speed"] = sp if st["min_speed"] is None else min(st["min_speed"], sp)
                    if ped_pos is None:
                        ped_pos = [engine._pedestrian_world_pos(p)[0]
                                   for p in engine.pedestrians]
                    vp = engine._get_vehicle_world_pos(v)
                    if vp and ped_pos:
                        d = min(math.dist(vp, p) for p in ped_pos)
                        st["min_ped_m"] = d if st["min_ped_m"] is None else min(st["min_ped_m"], d)
                if now >= st["expires"] or v is None:
                    adv = engine.ai_advisories.get(vid)
                    if adv is not None and adv.get("key") == key:
                        del engine.ai_advisories[vid]
                    if not st["applied"]:
                        self.stats["speed_never_binding"] += 1
                    ledger.event(rec, "ACTION_RESULT", now, engine.tick,
                                 kind="speed", vehicle_id=vid,
                                 bound=st["applied"],
                                 binding_ticks=st["binding_ticks"],
                                 min_speed_mps=_r(st["min_speed"]),
                                 final_speed_mps=_r(engine._vehicle_speed_mps(v)) if v else None,
                                 stopped=bool(st["min_speed"] is not None and st["min_speed"] < 0.1),
                                 min_pedestrian_distance_m=_r(st["min_ped_m"]),
                                 in_collision_during_advisory=st["collided"],
                                 note=(None if st["applied"] else
                                       "never binding: the deterministic layer "
                                       "was already at or below the AI target"))
                    del self._tracking[key]
            elif st["kind"] == "priority":
                hit = pri_applied.get(vid)
                if hit is not None and hit.get("key") == key:
                    st["applied_ticks"] += 1
                    if not st["applied"]:
                        st["applied"] = True
                        self.stats["priority_applied"] += 1
                        ledger.event(rec, "ACTION_APPLIED", hit["time"], hit["tick"],
                                     kind="priority", vehicle_id=vid,
                                     intersection_id=st["intersection_id"],
                                     group=st["group"],
                                     engine_already_requesting=hit["engine_already"],
                                     preemption_state=hit.get("preemption_state"))
                if now >= st["expires"] or v is None:
                    req = engine.ai_priority_requests.get(vid)
                    if req is not None and req.get("key") == key:
                        del engine.ai_priority_requests[vid]
                    im = engine.intersection_manager
                    ledger.event(rec, "ACTION_RESULT", now, engine.tick,
                                 kind="priority", vehicle_id=vid,
                                 applied_ticks=st["applied_ticks"],
                                 signal_for_group=im.get_signal_state(
                                     st["intersection_id"], st["group"]),
                                 preemption=(im.preemption_info(st["intersection_id"])
                                             or {}).get("state"))
                    del self._tracking[key]
            elif st["kind"] == "route":
                if v is None:
                    self._close_route(key, st, engine, ledger, "vehicle left")
                    continue
                if st["from_lane"] is None:
                    st["from_lane"] = v.lane_id
                if (getattr(v, "last_transition_intersection_id", None)
                        == st["intersection_id"] and v.lane_id != st["from_lane"]) \
                        or (v.lane_id == st["from_lane"]
                            and engine._get_upcoming_signal(v) is not None
                            and engine._get_upcoming_signal(v)[0] != st["intersection_id"]):
                    taken = v.lane_id == st["to_lane"]
                    self.stats["route_taken" if taken else "route_not_taken"] += 1
                    if taken:
                        ledger.event(rec, "ACTION_APPLIED", now, engine.tick,
                                     kind="route", vehicle_id=vid,
                                     intersection_id=st["intersection_id"],
                                     movement=st["movement"], lane=v.lane_id)
                    self._close_route(key, st, engine, ledger,
                                      "took the preferred movement" if taken
                                      else f"did not take it (now on {v.lane_id})")

    def _close_route(self, key, st, engine, ledger, outcome):
        ledger.event(st["record"], "ACTION_RESULT", engine.time, engine.tick,
                     kind="route", vehicle_id=st["vehicle_id"],
                     intersection_id=st["intersection_id"], outcome=outcome,
                     seconds_since_lock=_r(engine.time - st["locked_at"]))
        k = (st["vehicle_id"], st["intersection_id"])
        engine.ai_route_preferences.pop(k, None)
        del self._tracking[key]

    def clear(self, engine=None):
        self._tracking.clear()
        self.route_locks = set()
        if engine is not None:
            engine.ai_advisories.clear()
            engine.ai_priority_requests.clear()
            engine.ai_route_preferences.clear()


def _r(v, n=2):
    return None if v is None else round(float(v), n)
