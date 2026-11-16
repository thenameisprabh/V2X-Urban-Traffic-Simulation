"""
AIContext: the compact, structured input every decision policy receives.

What goes in, and from where
----------------------------
The context is built ONLY from what the scope's receiver could know:

  * perception   its own simulated-LiDAR tracks (src/perception)
  * V2X          messages actually delivered to its inbox (src/v2x_bus)
  * map          the authoritative RoadNetwork (static, public knowledge)
  * ego          for a vehicle scope, the vehicle's own state (a car knows
                 its own speed, lane and route)
  * environment  weather as the WeatherModel reports it

Other road users are never read from engine ground truth here. An object
enters the context because a sensor detected it or a message about it
arrived -- and the context says which (`sources`).

Two scopes
----------
  junction   an edge unit at a signalised junction (the Keskustori RSU):
             RSU LiDAR + RSU inbox; advises connected vehicles in range
  ego        one vehicle (the ambulance): its roof LiDAR + its inbox

Fusion (LiDAR x V2X)
--------------------
Vehicle tracks are associated with BSM/EVA senders, pedestrian tracks with
PVM senders: the message position is extrapolated to the frame time by
its own reported velocity, then matched by globally optimal assignment
inside a gate. A fused object keeps both views; a disagreement between
them (e.g. LiDAR speed vs reported speed) is flagged, not averaged away.
Objects seen by only one source are kept and labelled `lidar_only` /
`v2x_only` -- an occluded vehicle heard over V2X is exactly the case V2X
exists for.

Stated limitations
------------------
* BSM/PVM positions are the engine's own poses: no GNSS error is modelled,
  so V2X position is treated as sigma = V2X_POSITION_SIGMA_M.
* Every simulated vehicle is connected (100 % penetration).

The canonical JSON of a context is hashed (`context_hash`); that hash keys
the decision replay log, so it must cover every input that can change a
decision -- which is why everything is rounded and ordered
deterministically here, and nothing time-varying is left out.
"""

import hashlib
import json
import math

import numpy as np

from src.perception.detector import PEDESTRIAN, VEHICLE
from src.simulation_engine import DEFAULT_VEHICLE_DIMENSIONS_M, VEHICLE_DIMENSIONS_M

SCHEMA = "keskustori.ai_context.v1"
V2X_POSITION_SIGMA_M = 0.5
V2X_MAX_AGE_S = 0.5
VEHICLE_FUSION_GATE_M = 3.5
PEDESTRIAN_FUSION_GATE_M = 1.5
MAX_OBJECTS = 30
MAX_CONFLICTS = 10
MAX_PREDICTIONS = 12
SPEED_DISAGREEMENT_MPS = 1.5
SPEED_DISAGREEMENT_FRAC = 0.3
# A "pedestrian" inside a vehicle's footprint (plus this margin) is
# physically impossible -- two bodies cannot overlap -- and is in practice a
# fragment of that vehicle classified as a pedestrian (measured: 44-89 such
# detections per minute per seed at the RSU, artifacts/ai_pass_2026_09_28/
# phase2a_perception_6seeds.json). Found on the live server 2026-09-28: R1
# slowed vehicle_0004 for a "pedestrian" at 0.97 m while the nearest real
# pedestrian was 20.4 m away.
FRAGMENT_MARGIN_M = 0.3


def _r(v, n=2):
    return None if v is None else round(float(v), n)


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def context_hash(ctx):
    body = {k: v for k, v in ctx.items() if k not in ("context_hash", "build")}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def _assign(cost):
    if cost.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(cost)
        return [(i, j) for i, j in zip(r, c) if np.isfinite(cost[i, j])
                and cost[i, j] < 1e8]
    except ImportError:
        pairs, used_r, used_c = [], set(), set()
        for flat in np.argsort(cost, axis=None):
            i, j = divmod(int(flat), cost.shape[1])
            if i in used_r or j in used_c or cost[i, j] >= 1e8:
                continue
            used_r.add(i)
            used_c.add(j)
            pairs.append((i, j))
        return pairs


class ContextBuilder:

    def __init__(self, road_network, predictor):
        self.rn = road_network
        self.predictor = predictor
        self._movements = {}
        self.last_suppressed = []

    # ── public ──────────────────────────────────────────────────────────
    def junction_context(self, engine, perception, bus, junction_id,
                         sensor_id, receiver_id, radius_m=70.0):
        ix = self.rn.get_intersection(junction_id)
        centre = tuple(ix.position)
        frame = perception.latest.get(sensor_id)
        return self._build(engine, bus, frame, receiver_id,
                           scope={"kind": "junction", "id": junction_id,
                                  "centre": [_r(centre[0]), _r(centre[1])],
                                  "radius_m": radius_m,
                                  "sensor_id": sensor_id,
                                  "receiver_id": receiver_id},
                           centre=centre, radius_m=radius_m, ego=None)

    def ego_context(self, engine, perception, bus, vehicle_id,
                    radius_m=80.0):
        v = next((x for x in engine.vehicles if x.id == vehicle_id), None)
        if v is None:
            return None
        pos, heading = engine._resolve_vehicle_pose(v)
        sensor_id = f"lidar_{vehicle_id}"
        frame = perception.latest.get(sensor_id)
        ego = self._ego_state(engine, v, pos, heading)
        return self._build(engine, bus, frame, vehicle_id,
                           scope={"kind": "ego", "id": vehicle_id,
                                  "centre": [_r(pos[0]), _r(pos[1])],
                                  "radius_m": radius_m,
                                  "sensor_id": sensor_id if frame else None,
                                  "receiver_id": vehicle_id},
                           centre=tuple(pos), radius_m=radius_m, ego=ego)

    def route_context(self, engine, bus, vehicle_id, junction_id):
        """One vehicle's movement choice at its next junction (UC1); see
        _route_context below."""
        return _route_context(self, engine, bus, vehicle_id, junction_id)

    # ── pieces ──────────────────────────────────────────────────────────
    def _ego_state(self, engine, v, pos, heading):
        upcoming = engine._get_upcoming_signal(v)
        mission = engine.emergency_missions.get(v.id)
        group = None
        if upcoming is not None:
            try:
                group = self.rn.get_lane_group(v.lane_id, upcoming[0])
            except Exception:
                group = None
        return {
            "vehicle_id": v.id,
            "type": getattr(v, "type", "car"),
            "position": [_r(pos[0]), _r(pos[1])],
            "heading_rad": _r(heading, 3),
            "speed_mps": _r(engine._vehicle_speed_mps(v)),
            "lane_id": v.lane_id,
            "emergency_state": getattr(v, "emergency_state", None),
            "next_intersection_id": upcoming[0] if upcoming else None,
            "approach_group": group,
            "distance_to_stop_line_m": _r(upcoming[2]) if upcoming else None,
            "route": ({"mission_state": mission.state,
                       "target_id": mission.target_id,
                       "target_pos": [_r(p) for p in mission.target_pos]}
                      if mission is not None else None),
            "source": "ego self-knowledge",
        }

    def legal_movements(self, junction_id):
        """Movements the map allows at a junction: (from_lane, to_lane,
        movement). From the intersection's own incoming/outgoing lanes and
        lane bearings -- the same set _select_outgoing_lane chooses from
        is NOT reproduced here; the route validator asks the engine."""
        if junction_id in self._movements:
            return self._movements[junction_id]
        from src.v2x_bus import movement_between
        ix = self.rn.get_intersection(junction_id)
        out = []
        if ix is not None:
            for a in getattr(ix, "incoming_lanes", []) or []:
                la = self.rn.get_lane(a)
                if la is None:
                    continue
                ba = self.rn.lane_travel_bearing(la)
                for b in getattr(ix, "outgoing_lanes", []) or []:
                    lb = self.rn.get_lane(b)
                    if lb is None or ba is None:
                        continue
                    bb = self.rn.lane_travel_bearing(lb)
                    if bb is None:
                        continue
                    out.append({"from_lane": a, "to_lane": b,
                                "movement": movement_between(
                                    math.radians(ba), math.radians(bb))})
        self._movements[junction_id] = out
        return out

    def _build(self, engine, bus, frame, receiver_id, scope, centre, radius_m,
               ego):
        now = float(engine.time)
        cx, cz = centre

        def near(p):
            return math.hypot(p[0] - cx, p[1] - cz) <= radius_m

        # --- V2X: newest usable message per sender, per type ------------
        v2x = {}
        for mtype in ("BSM", "EVA", "PVM", "SPAT", "ICA", "MAP"):
            v2x[mtype] = bus.latest_by_sender(
                receiver_id, mtype,
                max_age_s=(None if mtype == "MAP" else V2X_MAX_AGE_S), now=now)

        # --- perception -------------------------------------------------
        tracks = list(frame.tracks) if frame is not None else []
        frame_time = frame.time if frame is not None else now
        frame_age = now - frame_time if frame is not None else None

        objects = self._fuse(tracks, v2x, frame_time, near, ego)

        # --- predictions & conflicts ------------------------------------
        preds = []
        for o in objects:
            preds.append(self.predictor.predict_object({
                "id": o["id"], "cls": o["class"],
                "position": o["position"], "velocity": o["velocity"],
                "accel_long": o.get("accel_long"),
                "sigma_pos": o.get("sigma_pos_m"),
                "sigma_vel": o.get("sigma_vel_mps"),
                "source": "+".join(o["sources"]),
                "association": o.get("map"),
                "intended_movement": (o.get("turn_signal") or {}).get("movement"),
            }, frame_time))
        if ego is not None:
            vx = ego["speed_mps"] * math.cos(ego["heading_rad"])
            vz = ego["speed_mps"] * math.sin(ego["heading_rad"])
            preds.append(self.predictor.predict_object({
                "id": ego["vehicle_id"], "cls": VEHICLE,
                "position": tuple(ego["position"]), "velocity": (vx, vz),
                "sigma_pos": 0.1, "sigma_vel": 0.1, "source": "ego",
                "association": {"lane_id": ego["lane_id"]}}, now))
        conflicts = self.predictor.conflicts(preds)[:MAX_CONFLICTS]
        in_conflict = {c.a for c in conflicts} | {c.b for c in conflicts}
        pred_by_id = {p.object_id: p for p in preds}

        # relevance: conflicts first, then emergency, then distance
        def rank(o):
            return (0 if o["id"] in in_conflict else 1,
                    0 if o.get("emergency") else 1,
                    math.hypot(o["position"][0] - cx, o["position"][1] - cz))
        objects.sort(key=rank)
        objects = objects[:MAX_OBJECTS]
        kept = {o["id"] for o in objects} | ({ego["vehicle_id"]} if ego else set())
        predictions = [pred_by_id[i].to_dict() for i in
                       [o["id"] for o in objects][:MAX_PREDICTIONS]
                       if i in pred_by_id]

        # --- signals (from SPAT actually received) ----------------------
        signals = []
        for sender, m in sorted(v2x["SPAT"].items()):
            p = m.payload
            if not near(m.pos) and scope["kind"] == "junction":
                continue
            signals.append({"intersection_id": p["intersection_id"],
                            "ns": p["signal_state_ns"],
                            "ew": p["signal_state_ew"],
                            "time_to_change_s": p.get("time_to_change_s"),
                            "preemption": (p.get("preemption") or {}).get("state"),
                            "age_s": _r(now - m.time, 3)})

        # --- emergency vehicles (EVA) -----------------------------------
        emergency = []
        for sender, m in sorted(v2x["EVA"].items()):
            p = m.payload
            dist = math.hypot(m.pos[0] - cx, m.pos[1] - cz)
            speed = p.get("speed_mps") or 0.0
            group = None
            if p.get("intended_intersection") and p.get("lane_id"):
                try:
                    group = self.rn.get_lane_group(p["lane_id"],
                                                   p["intended_intersection"])
                except Exception:
                    group = None
            emergency.append({
                "vehicle_id": sender, "position": p["position"],
                "approach_group": group,
                "lane_id": p["lane_id"], "speed_mps": p["speed_mps"],
                "priority_state": p.get("priority_state"),
                "intended_intersection": p.get("intended_intersection"),
                "distance_to_stop_line_m": p.get("distance_to_stop_line_m"),
                "turn_signal": p.get("turn_signal"),
                "route": p.get("route"),
                "distance_to_scope_m": _r(dist),
                "eta_to_scope_s": _r(dist / speed) if speed > 0.5 else None,
                "seen_by_lidar": any(o.get("v2x_sender_id") == sender
                                     and "lidar" in o["sources"]
                                     for o in objects),
                "age_s": _r(now - m.time, 3),
            })

        # --- queues ------------------------------------------------------
        queues = []
        if frame is not None:
            for lane_id, q in sorted(frame.queues.items()):
                sig = next((s for s in signals
                            if s["intersection_id"] == q.get("intersection_id")), None)
                group = None
                try:
                    group = self.rn.get_lane_group(lane_id, q.get("intersection_id"))
                except Exception:
                    pass
                state = (sig or {}).get(group.lower()) if (sig and group) else None
                approaching = [
                    (o["map"]["distance_to_stop_line_m"] - q["length_m"], o["speed_mps"])
                    for o in objects
                    if o["class"] == VEHICLE and (o.get("map") or {}).get("lane_id") == lane_id
                    and o["map"].get("distance_to_stop_line_m") is not None
                    and o["map"]["distance_to_stop_line_m"] > q["length_m"]]
                forecast = self.predictor.queue_forecast(
                    q, approaching, state, (sig or {}).get("time_to_change_s"), 5.0)
                queues.append({"lane_id": lane_id, "count": q["count"],
                               "length_m": q["length_m"],
                               "intersection_id": q.get("intersection_id"),
                               "approach_group": group, "signal": state,
                               "forecast_5s": forecast["forecast"]})

        # --- map ---------------------------------------------------------
        junction_id = scope["id"] if scope["kind"] == "junction" else \
            (ego or {}).get("next_intersection_id")
        map_ctx = None
        if junction_id:
            map_ctx = {"intersection_id": junction_id,
                       "legal_movements": self.legal_movements(junction_id),
                       "crosswalks": sorted(cid for cid, g in
                                            self.rn.crosswalk_geometry.items()
                                            if g.get("intersection_id") == junction_id),
                       "map_message_received": any(
                           m.payload.get("intersection_id") == junction_id
                           for m in v2x["MAP"].values())}

        # --- environment -------------------------------------------------
        w = getattr(engine, "weather", None)
        env = {"weather": getattr(getattr(w, "condition", None), "value", "clear"),
               "visibility_m": _r(getattr(getattr(w, "profile", None),
                                          "visibility_m", None)),
               "perception_range_factor": _r(getattr(w, "perception_range_factor",
                                                     1.0), 3),
               "vehicles_in_scope": sum(1 for o in objects if o["class"] == VEHICLE),
               "pedestrians_in_scope": sum(1 for o in objects
                                           if o["class"] == PEDESTRIAN)}

        controllable = sorted(o["v2x_sender_id"] for o in objects
                              if o["class"] == VEHICLE and o.get("v2x_sender_id")
                              and not o.get("emergency"))

        ctx = {
            "schema": SCHEMA,
            "scope": scope,
            "time": {"sim_time_s": _r(now, 3), "tick": engine.tick,
                     "perception_frame_time_s": _r(frame_time, 3),
                     "perception_age_s": _r(frame_age, 3)},
            "environment": env,
            "ego": ego,
            "objects": objects,
            "predictions": predictions,
            "conflicts": [c.to_dict() for c in conflicts
                          if c.a in kept or c.b in kept],
            "signals": signals,
            "emergency": emergency,
            "queues": queues,
            "map": map_ctx,
            "v2x": {"received": {t: len(v) for t, v in v2x.items()},
                    "ica": [{"sender": s, "receiver": m.payload.get("conflict_uid"),
                             "ttc_s": m.payload.get("ttc_s"),
                             "severity": m.payload.get("severity")}
                            for s, m in sorted(v2x["ICA"].items())]},
            "controllable_vehicles": controllable,
            "perception_notes": {"suppressed_vehicle_fragments":
                                 list(getattr(self, "last_suppressed", []))},
            "limitations": ["simulated LiDAR", "no GNSS error on V2X positions",
                            "100% V2X penetration",
                            "predictions are deterministic kinematics"],
        }
        ctx["context_hash"] = context_hash(ctx)
        return ctx

    # ── fusion ──────────────────────────────────────────────────────────
    def _fuse(self, tracks, v2x, frame_time, near, ego):
        ego_id = ego["vehicle_id"] if ego else None
        veh_tracks = [t for t in tracks if t.cls == VEHICLE and near(t.position)]
        ped_tracks = [t for t in tracks if t.cls == PEDESTRIAN and near(t.position)]
        veh_msgs = {**v2x["BSM"], **v2x["EVA"]}        # EVA wins for ambulances
        veh_msgs = {s: m for s, m in veh_msgs.items()
                    if s != ego_id and near(m.pos)}
        ped_msgs = {s: m for s, m in v2x["PVM"].items() if near(m.pos)}
        vehicles = self._fuse_class(veh_tracks, veh_msgs, frame_time, VEHICLE,
                                    VEHICLE_FUSION_GATE_M)
        peds = self._fuse_class(ped_tracks, ped_msgs, frame_time, PEDESTRIAN,
                                PEDESTRIAN_FUSION_GATE_M)
        kept, self.last_suppressed = [], []
        for p in peds:
            host = None
            if "v2x" not in p["sources"]:          # a PVM sender is a real person
                host = next((v["id"] for v in vehicles
                             if self._inside_footprint(p["position"], v)), None)
            if host is None:
                kept.append(p)
            else:
                self.last_suppressed.append({"object": p["id"], "inside_vehicle": host})
        out = vehicles + kept
        out.sort(key=lambda o: o["id"])
        return out

    @staticmethod
    def _inside_footprint(point, veh):
        heading = veh.get("reported_heading_rad")
        if heading is None:
            heading = veh.get("lidar_heading_rad")
        if heading is None:
            return False                         # orientation unknown: keep
        length, width = VEHICLE_DIMENSIONS_M.get(veh.get("vehicle_type") or "car",
                                                 DEFAULT_VEHICLE_DIMENSIONS_M)
        dx = point[0] - veh["position"][0]
        dz = point[1] - veh["position"][1]
        c, s_ = math.cos(heading), math.sin(heading)
        along = dx * c + dz * s_
        across = -dx * s_ + dz * c
        return (abs(along) <= length / 2 + FRAGMENT_MARGIN_M
                and abs(across) <= width / 2 + FRAGMENT_MARGIN_M)

    def _msg_state(self, m, frame_time):
        p = m.payload
        speed = p.get("speed_mps") or 0.0
        h = p.get("heading_rad") or 0.0
        dt = frame_time - m.time
        x = m.pos[0] + speed * math.cos(h) * dt
        z = m.pos[1] + speed * math.sin(h) * dt
        return (x, z), (speed * math.cos(h), speed * math.sin(h)), speed, h

    def _fuse_class(self, tracks, msgs, frame_time, cls, gate):
        senders = sorted(msgs)
        cost = np.full((len(tracks), len(senders)), 1e9)
        states = {s: self._msg_state(msgs[s], frame_time) for s in senders}
        for i, t in enumerate(tracks):
            for j, s in enumerate(senders):
                d = math.dist(t.position, states[s][0])
                if d <= gate:
                    cost[i, j] = d
        pairs = _assign(cost)
        used_t = {i for i, _ in pairs}
        used_s = {j for _, j in pairs}
        out = []
        for i, j in pairs:
            out.append(self._object(tracks[i], senders[j], msgs[senders[j]],
                                    states[senders[j]], cls, frame_time))
        for i, t in enumerate(tracks):
            if i not in used_t:
                out.append(self._object(t, None, None, None, cls, frame_time))
        for j, s in enumerate(senders):
            if j not in used_s:
                out.append(self._object(None, s, msgs[s], states[s], cls,
                                        frame_time))
        return out

    def _object(self, track, sender, msg, mstate, cls, frame_time):
        sources = []
        # V2X source score: freshness of the newest message, 1 -> 0 over
        # V2X_MAX_AGE_S. Derived from the measured message age.
        v2x_score = (max(0.0, 1.0 - abs(frame_time - msg.time) / V2X_MAX_AGE_S)
                     if msg is not None else 0.0)
        o = {"class": cls}
        if track is not None:
            sources.append("lidar")
            d = track.to_dict()
            o.update({"lidar_track_id": track.track_id,
                      "lidar_confidence": d["confidence"],
                      "lidar_speed_mps": d["speed_mps"],
                      "lidar_position": d["position"],
                      "sigma_pos_m": d["position_sigma_m"],
                      "sigma_vel_mps": d["velocity_sigma_mps"],
                      "accel_long": d["longitudinal_accel_mps2"],
                      "lidar_heading_rad": d["heading_rad"],
                      "map": track.association})
        if msg is not None:
            sources.append("v2x")
            p = msg.payload
            o.update({"v2x_sender_id": sender, "v2x_type": msg.type,
                      "reported_heading_rad": p.get("heading_rad"),
                      "vehicle_type": (p.get("vehicle_type")
                                       or ("emergency" if msg.type == "EVA" else None)),
                      "reported_speed_mps": p.get("speed_mps"),
                      "reported_lane_id": p.get("lane_id"),
                      "turn_signal": p.get("turn_signal"),
                      "emergency": msg.type == "EVA",
                      "priority_state": p.get("priority_state"),
                      "ped_state": p.get("ped_state"),
                      "crossing_id": p.get("crossing_id")})
        o["sources"] = sources
        o["id"] = (sender if sender is not None
                   else (track.track_id if track is not None else None))
        if track is not None and mstate is not None:
            # inverse-variance fusion of position; velocity from V2X when
            # reported (a vehicle knows its own speed), else LiDAR
            st = track.position_sigma_m()
            wl, wv = 1.0 / (st * st), 1.0 / (V2X_POSITION_SIGMA_M ** 2)
            x = (track.position[0] * wl + mstate[0][0] * wv) / (wl + wv)
            z = (track.position[1] * wl + mstate[0][1] * wv) / (wl + wv)
            o["position"] = [_r(x), _r(z)]
            o["velocity"] = [_r(mstate[1][0]), _r(mstate[1][1])]
            o["speed_mps"] = _r(mstate[2])
            diff = abs(track.speed - mstate[2])
            o["speed_disagreement"] = bool(
                diff > max(SPEED_DISAGREEMENT_MPS, SPEED_DISAGREEMENT_FRAC * mstate[2]))
            o["fusion"] = "lidar+v2x"
            # noisy-OR of two independent source scores
            o["confidence"] = _r(1 - (1 - track.confidence) * (1 - v2x_score), 3)
        elif track is not None:
            o["position"] = [_r(track.position[0]), _r(track.position[1])]
            o["velocity"] = [_r(track.velocity[0]), _r(track.velocity[1])]
            o["speed_mps"] = _r(track.speed)
            o["fusion"] = "lidar_only"
            o["confidence"] = _r(track.confidence, 3)
        else:
            if msg is None or mstate is None:
                o["position"] = None
                o["velocity"] = None
                o["fusion"] = "none"
                o["confidence"] = 0.0
                o["confidence_kind"] = "no source"
                return o
            o["position"] = [_r(mstate[0][0]), _r(mstate[0][1])]
            o["velocity"] = [_r(mstate[1][0]), _r(mstate[1][1])]
            o["speed_mps"] = _r(mstate[2])
            o["sigma_pos_m"] = V2X_POSITION_SIGMA_M
            o["sigma_vel_mps"] = 0.3
            o["fusion"] = "v2x_only"
            o["confidence"] = _r(v2x_score, 3)
            if cls == VEHICLE:
                lane = msg.payload.get("lane_id")
                o["map"] = {"lane_id": lane,
                            "source": "reported lane (V2X)"}
        o["confidence_kind"] = ("heuristic: LiDAR track score, V2X freshness, "
                                "noisy-OR when fused")
        return o


# ── route scope (UC1: congestion routing) ───────────────────────────────
ROUTE_QUEUE_SPEED_MPS = 1.0
ROUTE_DOWNSTREAM_M = 100.0


def _route_context(builder, engine, bus, vehicle_id, junction_id):
    """
    Compact context for ONE vehicle's movement choice at its next junction,
    built from what that vehicle knows: its own state and planned movement
    (a car knows its route), the junction's legal movements (map), SPaT for
    its approach and BSMs in its own inbox -- in particular, BSM senders
    standing still on each candidate outgoing lane downstream of the
    junction, and on its own approach ahead of it.
    """
    rn = builder.rn
    v = next((x for x in engine.vehicles if x.id == vehicle_id), None)
    if v is None:
        return None
    now = float(engine.time)
    upcoming = engine._get_upcoming_signal(v)
    if upcoming is None or upcoming[0] != junction_id:
        return None
    ix = rn.get_intersection(junction_id)
    legal = engine._legal_movements(ix, v.lane_id)
    default_lane = engine._select_outgoing_lane(ix, v.lane_id, v.id)
    group = rn.get_lane_group(v.lane_id, junction_id)
    bsms = bus.latest_by_sender(vehicle_id, "BSM", max_age_s=V2X_MAX_AGE_S, now=now)
    spat = bus.latest_by_sender(vehicle_id, "SPAT", max_age_s=V2X_MAX_AGE_S, now=now)
    sig = spat.get(f"spat_{junction_id}")
    ixpos = ix.position

    def stopped_on(lane_id, downstream):
        out = []
        for sender, m in bsms.items():
            p = m.payload
            if p.get("lane_id") != lane_id or (p.get("speed_mps") or 0) >= ROUTE_QUEUE_SPEED_MPS:
                continue
            d = math.dist(p["position"], ixpos)
            if downstream and d > ROUTE_DOWNSTREAM_M:
                continue
            out.append(sender)
        return sorted(out)

    options = []
    for name, lane_id in legal:
        stopped = stopped_on(lane_id, True)
        options.append({"movement": name, "to_lane": lane_id,
                        "is_planned": lane_id == default_lane,
                        "stopped_bsm_senders_downstream": stopped,
                        "stopped_count": len(stopped)})
    own_queue = stopped_on(v.lane_id, False)
    ctx = {
        "schema": "keskustori.ai_route_context.v1",
        "scope": {"kind": "route", "id": f"route:{vehicle_id}:{junction_id}",
                  "vehicle_id": vehicle_id, "junction": junction_id,
                  "receiver_id": vehicle_id},
        "time": {"sim_time_s": _r(now, 3), "tick": engine.tick},
        "ego": {"vehicle_id": vehicle_id, "lane_id": v.lane_id,
                "speed_mps": _r(engine._vehicle_speed_mps(v)),
                "distance_to_stop_line_m": _r(upcoming[2]),
                "approach_group": group, "type": getattr(v, "type", "car"),
                "source": "ego self-knowledge"},
        "map": {"intersection_id": junction_id,
                "legal_movements": [{"from_lane": v.lane_id, "to_lane": l,
                                     "movement": n} for n, l in legal]},
        "signals": ([{"intersection_id": junction_id,
                      "ns": sig.payload["signal_state_ns"],
                      "ew": sig.payload["signal_state_ew"],
                      "time_to_change_s": sig.payload.get("time_to_change_s"),
                      "age_s": _r(now - sig.time, 3)}] if sig else []),
        "route_options": options,
        "own_approach_stopped_bsm_senders": own_queue,
        "objects": [{"id": s, "class": "VEHICLE", "sources": ["v2x"],
                     "v2x_sender_id": s, "fusion": "v2x_only"}
                    for s in sorted({x for o in options
                                     for x in o["stopped_bsm_senders_downstream"]}
                                    | set(own_queue))],
        "queues": [{"lane_id": o["to_lane"], "count": o["stopped_count"]}
                   for o in options],
        "conflicts": [], "emergency": [], "v2x": {"ica": []},
        "controllable_vehicles": [vehicle_id],
        "limitations": ["queue estimated from BSMs in this vehicle's inbox only "
                        f"(BSM range; {ROUTE_DOWNSTREAM_M:.0f} m downstream)",
                        "vehicles have no destination in this simulation: a "
                        "movement change changes where the vehicle goes, which "
                        "is only acceptable because trips are open-ended"],
    }
    ctx["context_hash"] = context_hash(ctx)
    return ctx
