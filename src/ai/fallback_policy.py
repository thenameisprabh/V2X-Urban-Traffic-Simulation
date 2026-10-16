"""
FALLBACK decision policy: deterministic rules over the AIContext.

This is NOT an AI and is never reported as one. It consumes exactly the
same AIContext a language model receives and returns exactly the same
AIDecision schema, so that

    LIVE      context -> LLM                  -> decision -> validator
    FALLBACK  context -> this rule set        -> decision -> validator

are interchangeable, and an A/B between them is like-for-like.

Rules (each one names the use case it serves):

  R1 pedestrian caution (UC2)   a predicted vehicle-pedestrian conflict
       within R1_MAX_TTC_S with probability >= R1_MIN_PROBABILITY: advise
       the speed from which the vehicle could stop, at comfortable
       deceleration, short of the conflict point -- i.e. brake EARLIER and
       GENTLER than the deterministic hazard rule, which reacts late and
       with unbounded deceleration.
  R2 prepare for red (SPAT)     a connected vehicle approaching a stop line
       whose approach will still be red on arrival (from received SPaT):
       advise a comfortable stop-approach speed.
  R3 emergency (UC3)            an EVA-announced emergency vehicle heading
       for the scope junction: request signal priority for its approach
       when that approach is not green (earlier than the engine's own
       "impeded" rule), and ease conflicting cross traffic towards its
       stop line. Vehicles AHEAD of it in its own lane are never slowed:
       that would block it.
  R5 congestion routing (UC1)   route scope only: if the vehicle's PLANNED
       outgoing lane has >= R5_MIN_QUEUE stopped vehicles heard over BSM
       downstream of the junction and a legal alternative has at least
       R5_MARGIN fewer, prefer the alternative. One decision per vehicle
       per junction; nothing otherwise.
  R4 hazard fusion (UC4)        report sensor disagreement (LiDAR vs V2X),
       objects heard over V2X but not seen by LiDAR inside LiDAR range
       (occluded), approaching emergency vehicles, and queues forecast to
       grow -- informational, no control effect.

`confidence` on a fallback item is a RULE APPLICABILITY score derived from
its inputs (the predictor's conflict probability for R1; message freshness
for R2/R3), not a learned confidence.
"""

import math

A_COMFORT_MPS2 = 2.0
R1_MAX_TTC_S = 4.0
R1_MIN_PROBABILITY = 0.3
R1_STOP_BUFFER_M = 4.0
R2_STOP_BUFFER_M = 1.5
R2_MAX_DISTANCE_M = 60.0
R3_MAX_ETA_S = 15.0
R3_MAX_REQUEST_DISTANCE_M = 160.0
R3_CROSS_TRAFFIC_M = 60.0
R4_QUEUE_FORECAST = 6
LIDAR_RANGE_M = 55.0          # "should have been seen" radius for R4
ACTION_DURATION_S = 1.0
PRIORITY_DURATION_S = 1.5
V2X_FRESH_S = 0.5
# how long a red lasts beyond the current phase for this group: the other
# group's yellow + all-red (map signal plans: 4.0 s + 2.5 s)
RED_TAIL_S = 6.5

R5_MIN_QUEUE = 4
R5_MARGIN = 3

POLICY_NAME = "deterministic_fallback_v1"


def comfortable_speed(distance_m, buffer_m, decel=A_COMFORT_MPS2):
    return math.sqrt(2.0 * decel * max(0.0, distance_m - buffer_m))


def _fresh(age_s):
    if age_s is None:
        return 0.0
    return max(0.0, min(1.0, 1.0 - age_s / V2X_FRESH_S))


class FallbackPolicy:
    name = POLICY_NAME
    kind = "fallback"

    def decide(self, ctx):
        """Return a dict in the AIDecision schema. Pure function of ctx."""
        if ctx.get("schema") == "keskustori.ai_route_context.v1":
            return self._decide_route(ctx)
        objects = {o["id"]: o for o in ctx.get("objects", [])}
        controllable = set(ctx.get("controllable_vehicles", []))
        ego = ctx.get("ego")
        if ego:
            controllable.add(ego["vehicle_id"])
        actions, priority, hazards, fired = {}, [], [], []
        signals = {s["intersection_id"]: s for s in ctx.get("signals", [])}

        def advise(vid, typ, target, conf, target_obj, reason, evidence):
            prev = actions.get(vid)
            if prev is None or target < prev["target_speed_mps"]:
                actions[vid] = {"type": typ, "vehicle_id": vid,
                                "target_speed_mps": round(max(0.0, target), 2),
                                "duration_s": ACTION_DURATION_S,
                                "confidence": round(conf, 3),
                                "target_object": target_obj,
                                "reason": reason[:300],
                                "evidence": evidence[:10]}

        # ── R1 pedestrian caution ───────────────────────────────────────
        for c in ctx.get("conflicts", []):
            if c["kind"] != "vehicle_pedestrian" or c["time_to_conflict_s"] is None:
                continue
            if c["time_to_conflict_s"] > R1_MAX_TTC_S or c["probability"] < R1_MIN_PROBABILITY:
                continue
            a, b = objects.get(c["a"]), objects.get(c["b"])
            veh, ped = (a, b) if (a and a["class"] == "VEHICLE") else (b, a)
            if veh is None or ped is None:
                continue
            vid = veh.get("v2x_sender_id")
            if vid not in controllable:
                continue
            d = math.dist(veh["position"], c["point"])
            v_now = veh.get("speed_mps") or 0.0
            v_safe = comfortable_speed(d, R1_STOP_BUFFER_M)
            if v_safe < 0.9 * v_now:
                advise(vid, "YIELD_TO_PEDESTRIAN", v_safe, c["probability"],
                       ped["id"],
                       f"pedestrian {ped['id']} predicted within "
                       f"{c['min_distance_m']:.1f} m of its path in "
                       f"{c['time_to_conflict_s']:.1f} s; {d:.1f} m to the "
                       f"conflict point allows {v_safe:.1f} m/s at "
                       f"{A_COMFORT_MPS2} m/s^2",
                       [veh["id"], ped["id"], f"{c['a']}|{c['b']}"])
                fired.append("R1")

        # ── R2 prepare for red ──────────────────────────────────────────
        for o in objects.values():
            m = o.get("map") or {}
            vid = o.get("v2x_sender_id")
            if (o["class"] != "VEHICLE" or vid not in controllable
                    or o.get("emergency")):
                continue
            d = m.get("distance_to_stop_line_m")
            group = m.get("approach_group")
            sig = signals.get(m.get("next_stop_intersection_id"))
            v_now = o.get("speed_mps") or 0.0
            if d is None or group is None or sig is None or v_now < 1.0:
                continue
            if d > R2_MAX_DISTANCE_M:
                continue
            state = sig.get(group.lower())
            ttc = sig.get("time_to_change_s")
            arrive = d / v_now
            if state == "RED":
                if ttc is not None and arrive > ttc + RED_TAIL_S:
                    continue
            elif state == "YELLOW":
                if ttc is not None and arrive <= ttc:
                    continue
            else:
                continue
            v_safe = comfortable_speed(d, R2_STOP_BUFFER_M)
            if v_safe < 0.9 * v_now:
                advise(vid, "PREPARE_FOR_RED", v_safe, _fresh(sig.get("age_s")),
                       None,
                       f"{group} approach is {state} (SPaT, "
                       f"{ttc if ttc is not None else '?'} s to change); "
                       f"{d:.1f} m to the stop line allows {v_safe:.1f} m/s "
                       f"at {A_COMFORT_MPS2} m/s^2",
                       [o["id"], f"spat_{sig['intersection_id']}"])
                fired.append("R2")

        # ── R3 emergency ────────────────────────────────────────────────
        scope_junction = (ctx.get("map") or {}).get("intersection_id")
        for e in ctx.get("emergency", []):
            ix = e.get("intended_intersection")
            if ix is None or ix != scope_junction:
                continue
            eta = e.get("eta_to_scope_s")
            if eta is None or eta > R3_MAX_ETA_S:
                continue
            sig = signals.get(ix)
            group = e.get("approach_group")
            if sig is None or group is None:
                continue
            state = sig.get(group.lower())
            d = e.get("distance_to_stop_line_m")
            conf = _fresh(e.get("age_s"))
            if state != "GREEN" and d is not None and d <= R3_MAX_REQUEST_DISTANCE_M:
                priority.append({
                    "emergency_vehicle_id": e["vehicle_id"],
                    "intersection_id": ix,
                    "duration_s": PRIORITY_DURATION_S,
                    "confidence": round(conf, 3),
                    "reason": (f"{e['vehicle_id']} ({e.get('priority_state')}) "
                               f"{d:.0f} m from {ix}, ETA {eta:.1f} s, its "
                               f"{group} approach is {state}"),
                    "evidence": [e["vehicle_id"], f"spat_{ix}"]})
                fired.append("R3a")
            for o in objects.values():
                m = o.get("map") or {}
                vid = o.get("v2x_sender_id")
                if (o["class"] != "VEHICLE" or vid not in controllable
                        or o.get("emergency")
                        or m.get("next_stop_intersection_id") != ix
                        or m.get("approach_group") in (None, group)):
                    continue
                dd = m.get("distance_to_stop_line_m")
                v_now = o.get("speed_mps") or 0.0
                if dd is None or dd > R3_CROSS_TRAFFIC_M or v_now < 1.0:
                    continue
                v_safe = comfortable_speed(dd, R2_STOP_BUFFER_M)
                if v_safe < 0.9 * v_now:
                    advise(vid, "YIELD_TO_EMERGENCY", v_safe, conf,
                           e["vehicle_id"],
                           f"cross traffic on the {m['approach_group']} approach "
                           f"while {e['vehicle_id']} approaches {ix} on {group} "
                           f"(ETA {eta:.1f} s)",
                           [o["id"], e["vehicle_id"], f"spat_{ix}"])
                    fired.append("R3b")
            hazards.append({"type": "emergency_approach",
                            "object_ids": [e["vehicle_id"]],
                            "vehicle_id": None,
                            "time_to_conflict_s": round(min(eta, 30.0), 2),
                            "confidence": round(conf, 3),
                            "description": (f"{e['vehicle_id']} approaching "
                                            f"{ix} on {group}, ETA {eta:.1f} s; "
                                            f"seen by LiDAR: "
                                            f"{e.get('seen_by_lidar')}")})

        # ego scope: the emergency vehicle's own request
        if ego and ego.get("type") == "emergency" and ego.get("route"):
            ix = ego.get("next_intersection_id")
            sig = signals.get(ix)
            d = ego.get("distance_to_stop_line_m")
            grp = ego.get("approach_group")
            if (sig is not None and grp and d is not None
                    and d <= R3_MAX_REQUEST_DISTANCE_M):
                state = sig.get(grp.lower())
                if state != "GREEN":
                    priority.append({
                        "emergency_vehicle_id": ego["vehicle_id"],
                        "intersection_id": ix,
                        "duration_s": PRIORITY_DURATION_S,
                        "confidence": round(_fresh(sig.get("age_s")), 3),
                        "reason": f"own {grp} approach to {ix} is {state}, "
                                  f"{d:.0f} m to the stop line",
                        "evidence": [ego["vehicle_id"], f"spat_{ix}"]})
                    fired.append("R3-ego")

        # ── R4 hazard fusion (informational) ────────────────────────────
        centre = (ctx.get("scope") or {}).get("centre")
        for o in objects.values():
            if o.get("speed_disagreement"):
                hazards.append({
                    "type": "sensor_disagreement", "object_ids": [o["id"]],
                    "vehicle_id": o.get("v2x_sender_id"),
                    "time_to_conflict_s": None,
                    "confidence": o.get("confidence") or 0.0,
                    "description": (f"LiDAR speed {o.get('lidar_speed_mps')} m/s "
                                    f"vs reported {o.get('reported_speed_mps')} m/s")})
                fired.append("R4-disagree")
            if (o.get("fusion") == "v2x_only" and centre is not None
                    and math.dist(o["position"], centre) <= LIDAR_RANGE_M):
                hazards.append({
                    "type": "occluded_object", "object_ids": [o["id"]],
                    "vehicle_id": o.get("v2x_sender_id"),
                    "time_to_conflict_s": None,
                    "confidence": o.get("confidence") or 0.0,
                    "description": (f"{o['id']} is heard over V2X "
                                    f"({o.get('v2x_type')}) inside LiDAR range "
                                    "but not seen: likely occluded")})
                fired.append("R4-occluded")
        for q in ctx.get("queues", []):
            if q.get("forecast_5s", 0) >= R4_QUEUE_FORECAST:
                hazards.append({
                    "type": "congestion", "object_ids": [q["lane_id"]],
                    "vehicle_id": None, "time_to_conflict_s": None,
                    "confidence": 1.0,
                    "description": (f"queue on {q['lane_id']} {q['count']} now, "
                                    f"{q['forecast_5s']} forecast in 5 s "
                                    f"({q.get('signal')})")})
                fired.append("R4-queue")

        rules = sorted(set(fired))
        return {
            "context_hash": ctx["context_hash"],
            "actions": sorted(actions.values(), key=lambda a: a["vehicle_id"]),
            "route_preferences": [],
            "priority_requests": priority[:4],
            "hazards": hazards[:20],
            "explanation": ("FALLBACK (deterministic rules, not an AI model). "
                            + (f"Rules fired: {', '.join(rules)}."
                               if rules else "No rule fired.")),
        }

    # ── R5 ─────────────────────────────────────────────────────────────
    def _decide_route(self, ctx):
        opts = ctx.get("route_options", [])
        planned = next((o for o in opts if o["is_planned"]), None)
        prefs, fired = [], []
        if planned is not None and planned["stopped_count"] >= R5_MIN_QUEUE:
            alts = sorted((o for o in opts if not o["is_planned"]),
                          key=lambda o: (o["stopped_count"], o["movement"]))
            if alts and alts[0]["stopped_count"] <= planned["stopped_count"] - R5_MARGIN:
                best = alts[0]
                vid = ctx["ego"]["vehicle_id"]
                prefs.append({
                    "vehicle_id": vid,
                    "intersection_id": ctx["map"]["intersection_id"],
                    "movement": best["movement"],
                    "confidence": round((planned["stopped_count"] - best["stopped_count"])
                                        / planned["stopped_count"], 3),
                    "reason": (f"planned {planned['movement']} leads to "
                               f"{planned['to_lane']} with {planned['stopped_count']} "
                               f"stopped vehicles (BSM); {best['movement']} to "
                               f"{best['to_lane']} has {best['stopped_count']}"),
                    "evidence": [vid] + planned["stopped_bsm_senders_downstream"][:9]})
                fired.append("R5")
        return {"context_hash": ctx["context_hash"], "actions": [],
                "route_preferences": prefs, "priority_requests": [],
                "hazards": [], "explanation":
                    "FALLBACK (deterministic rules, not an AI model). "
                    + ("Rules fired: R5." if fired else "No rule fired.")}
