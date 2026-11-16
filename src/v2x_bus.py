"""
Tick-driven V2X message bus.

Before this module, V2X messages were built inside
SimulationEngine.get_state(), i.e. only when something polled /api/state:
a headless run produced none, the message rate depended on how often a
browser polled, and BSM/EVA payloads were empty. This bus makes messages
a product of the SIMULATION:

    engine state (after each tick)
        -> message generation at each type's own rate (sim time)
        -> V2XChannel: range, packet loss, latency, message age
        -> per-receiver delivery (the receiver list on every message)
        -> inboxes of subscribed receivers (RSUs, AI-controlled vehicles)

What it is not: a replacement for the engine's causal V2X behaviour. The
engine's EVA yielding still consults the engine's own channel
(`has_current_message`), unchanged. This bus runs a SEPARATE V2XChannel
built from the SAME ChannelConfig -- identical range, loss, latency and
age settings -- but with its own random stream, so that attaching it can
never change what the engine does. With the default ideal channel the two
agree exactly; under a lossy channel the bus's delivery is an independent
draw from the same distribution, and EVA messages additionally carry the
engine's own awareness state (read without drawing) so a consumer can
tell the two apart. That is a stated limitation, not hidden.

Everything in a payload is measured from engine state at the tick the
message was generated.
"""

import math
import zlib
from collections import Counter, deque

import numpy as np

from .v2x_channel import ChannelConfig, V2XChannel

from src.v2x_channel import V2XChannel
from src.simulation_engine import (BSM_RANGE_M, EVA_RANGE_M,
                                   ICA_CONFLICT_RANGE_M, ICA_RANGE_M,
                                   MAP_RANGE_M, PEDESTRIAN_CROSS_SPEED_MPS,
                                   PEDESTRIAN_WALK_SPEED_MPS, PVM_RANGE_M,
                                   SPAT_RANGE_M)

# ICA: the engine ACTS on conflicts it detects within ICA_CONFLICT_RANGE_M
# (100 m) of the junction, while the display constant ICA_RANGE_M is 60 m.
# The old get_state() never range-checked ICA, which hid that vehicles
# yield to alerts that could not have reached them at 60 m. A message layer
# must describe what the engine does, so the ICA's effective range covers
# the range the engine acts on. Found 2026-09-28 by
# tests/test_ica_conflict.py (vehicles 73 m from the crossing point).
NOMINAL_RANGE_M = {"BSM": BSM_RANGE_M, "EVA": EVA_RANGE_M,
                   "SPAT": SPAT_RANGE_M, "MAP": MAP_RANGE_M,
                   "PVM": PVM_RANGE_M,
                   "ICA": max(ICA_RANGE_M, ICA_CONFLICT_RANGE_M)}
# Transmission rates in simulation time. BSM/EVA/SPAT/PVM at the usual
# 10 Hz of SAE J2735 deployments; MAP is static topology, 1 Hz.
RATE_HZ = {"BSM": 10.0, "EVA": 10.0, "SPAT": 10.0, "PVM": 10.0,
           "ICA": 10.0, "MAP": 1.0}
MESSAGE_TYPES = ("BSM", "EVA", "SPAT", "MAP", "PVM", "ICA")
# Ticks a message stays "on air" for renderer purposes (~one period).
ON_AIR_TICKS = {"BSM": 6, "EVA": 6, "SPAT": 6, "PVM": 6, "ICA": 6, "MAP": 60}
INBOX_LEN = 400


def movement_between(in_bearing, out_bearing):
    """straight / left / right / uturn from two travel bearings (radians,
    map frame x -> z, counter-clockwise)."""
    d = (out_bearing - in_bearing + math.pi) % (2 * math.pi) - math.pi
    if abs(d) < math.radians(30):
        return "straight"
    if abs(d) > math.radians(150):
        return "uturn"
    return "left" if d > 0 else "right"


class V2XMessage:
    __slots__ = ("id", "type", "sender_id", "tick", "time", "pos",
                 "range_m", "payload", "receivers", "offered", "dropped")

    def __init__(self, msg_id, mtype, sender_id, tick, time_s, pos, payload):
        self.id = msg_id
        self.type = mtype
        self.sender_id = sender_id
        self.tick = tick
        self.time = time_s
        self.pos = [round(float(pos[0]), 3), round(float(pos[1]), 3)]
        self.range_m = NOMINAL_RANGE_M[mtype]
        self.payload = payload
        self.receivers = []
        self.offered = 0
        self.dropped = Counter()

    def to_dict(self):
        """Superset of the legacy get_state() message shape."""
        return {
            "id": self.id,
            "tick": self.tick,
            "time": round(self.time, 3),
            "ttl_ticks": ON_AIR_TICKS[self.type],
            "type": self.type,
            "sender_uid": self.sender_id,
            # ICA is point-to-point: the legacy shape carries its single
            # receiver id; every other type carries the delivered list.
            "receiver_uid": ((self.receivers[0] if self.receivers else None)
                             if self.type == "ICA"
                             else (list(self.receivers) or None)),
            "pos": self.pos,
            "range_m": self.range_m,
            "payload": self.payload,
            "delivery": {"offered": self.offered,
                         "delivered": len(self.receivers),
                         "dropped": dict(self.dropped)},
            "source": "v2x_bus",
        }


class V2XMessageBus:

    def __init__(self, seed=0, fixed_receivers=None):
        """
        fixed_receivers: {receiver_id: (x, z)} infrastructure receivers
            (e.g. the Keskustori RSU) that listen to everything in range.
        """
        self.seed = int(seed)
        self.fixed_receivers = dict(fixed_receivers or {})
        self.subscribed_vehicles = set()
        self.channel: V2XChannel | None = None
        self._channel_config: ChannelConfig | None = None
        self._engine_channel: V2XChannel | None = None
        self.last_intent_error = None
        self._next_due: dict[str, float | None] = {
            t: None for t in MESSAGE_TYPES}
        self.on_air = {t: [] for t in MESSAGE_TYPES}
        self.inboxes = {rid: deque(maxlen=INBOX_LEN)
                        for rid in self.fixed_receivers}
        self._in_flight = []                 # (deliver_at, receiver, msg)
        self._last_bsm = {}                  # vehicle -> (time, speed_mps)
        self._seq = 0
        self.stats = Counter()
        self.rounds = []                     # (time, generated, delivered)

    # ── configuration ───────────────────────────────────────────────────
    def add_fixed_receiver(self, receiver_id, position):
        """An infrastructure receiver (RSU) listening to everything in range."""
        self.fixed_receivers[receiver_id] = (float(position[0]), float(position[1]))
        self.inboxes.setdefault(receiver_id, deque(maxlen=INBOX_LEN))

    def subscribe_vehicle(self, vehicle_id):
        self.subscribed_vehicles.add(vehicle_id)
        self.inboxes.setdefault(vehicle_id, deque(maxlen=INBOX_LEN))

    def unsubscribe_vehicle(self, vehicle_id):
        self.subscribed_vehicles.discard(vehicle_id)
        self.inboxes.pop(vehicle_id, None)

    def reset(self):
        self._next_due = {t: None for t in MESSAGE_TYPES}
        self.on_air = {t: [] for t in MESSAGE_TYPES}
        for box in self.inboxes.values():
            box.clear()
        self._in_flight = []
        self._last_bsm = {}
        self.rounds = []

    def _sync_channel(self, engine):
        cfg = engine.v2x_channel.config
        if self.channel is None or cfg is not self._channel_config:
            self.channel = V2XChannel(cfg, weather=getattr(engine, "weather", None))
            # own stream: never the engine channel's
            self.channel._rng.seed(zlib.crc32(b"v2x_bus") ^ self.seed ^ int(cfg.seed or 0))
            self._channel_config = cfg

    # ── one tick ────────────────────────────────────────────────────────
    def step(self, engine):
        """Generate every message type that is due, deliver it, and
        release in-flight messages whose latency has elapsed."""
        self._sync_channel(engine)
        self._engine_channel = getattr(engine, "v2x_channel", None)
        now = float(engine.time)
        due = []
        for t in MESSAGE_TYPES:
            nxt = self._next_due[t]
            if nxt is None or now + 1e-9 >= nxt:
                period = 1.0 / RATE_HZ[t]
                nxt = now if nxt is None else nxt
                while nxt <= now + 1e-9:
                    nxt += period
                self._next_due[t] = nxt
                due.append(t)
        generated = delivered = 0
        if due:
            world = self._world(engine)
            for t in due:
                msgs = getattr(self, f"_build_{t.lower()}")(engine, world)
                for m in msgs:
                    self._deliver(m, world, now)
                    generated += 1
                    delivered += 1 if (m.receivers or m.type == "MAP") else 0
                    self.stats[f"generated_{t}"] += 1
                self.on_air[t] = msgs
            self.rounds.append((now, generated, delivered))
            if len(self.rounds) > 2000:
                del self.rounds[:1000]
        self._release(now)
        return generated

    def _world(self, engine):
        ids, pos, heading, types = [], [], [], []
        for v in engine.vehicles:
            try:
                p, h = engine._resolve_vehicle_pose(v)
            except Exception:
                continue
            if p is None:
                continue
            ids.append(v.id)
            pos.append(p)
            heading.append(h)
            types.append(getattr(v, "type", "car"))
        return {"ids": ids,
                "pos": np.asarray(pos, dtype=np.float64).reshape(-1, 2),
                "heading": heading, "types": types,
                "by_id": {v.id: v for v in engine.vehicles},
                "index": {vid: i for i, vid in enumerate(ids)}}

    def _new(self, mtype, sender, engine, pos, payload):
        self._seq += 1
        return V2XMessage(f"v2x_{self._seq}", mtype, sender, engine.tick,
                          engine.time, pos, payload)

    # ── builders (payloads measured from engine state) ──────────────────
    def _build_bsm(self, engine, world):
        out = []
        for i, vid in enumerate(world["ids"]):
            v = world["by_id"][vid]
            speed = float(engine._vehicle_speed_mps(v))
            prev = self._last_bsm.get(vid)
            accel = None
            if prev is not None and engine.time > prev[0]:
                accel = (speed - prev[1]) / (engine.time - prev[0])
            self._last_bsm[vid] = (engine.time, speed)
            intent = self._intent(engine, v)
            out.append(self._new("BSM", vid, engine, world["pos"][i], {
                "vehicle_id": vid,
                "timestamp": round(engine.time, 3),
                "position": [round(float(world["pos"][i][0]), 3),
                             round(float(world["pos"][i][1]), 3)],
                "lane_id": v.lane_id,
                "speed_mps": round(speed, 3),
                "heading_rad": round(float(world["heading"][i]), 4),
                "acceleration_mps2": (round(accel, 3)
                                      if accel is not None else None),
                "vehicle_type": world["types"][i],
                "emergency_state": getattr(v, "emergency_state", None),
                "on_turn_arc": getattr(v, "turn_arc", None) is not None,
                "turn_signal": intent,
            }))
        live = set(world["ids"])
        for gone in [k for k in self._last_bsm if k not in live]:
            del self._last_bsm[gone]
        return out

    def _intent(self, engine, v):
        """The movement this vehicle will make at its next junction, as its
        own turn signal would show it. From the engine's pure
        _select_outgoing_lane (via the memoised _predicted_turn_path), so
        it is the movement the vehicle WILL make, not a guess."""
        if getattr(v, "turn_arc", None) is not None:
            return {"intersection_id": getattr(v, "last_transition_intersection_id", None),
                    "movement": "turning_now", "distance_m": 0.0}
        try:
            upcoming = engine.road_network.get_upcoming_stop(v.lane_id, v.position)
            if upcoming is None:
                return None
            iid, stop_t = upcoming
            lane = engine.road_network.get_lane(v.lane_id)
            road = engine.road_network.get_road(lane.road_id)
            length = engine.road_network.get_road_length(road)
            dist = (stop_t - v.position) * length
            if dist > 60.0:
                return {"intersection_id": iid, "movement": None,
                        "distance_m": round(dist, 1),
                        "note": "signal not yet set (> 60 m)"}
            turn = engine._predicted_turn_path(v, length, 60.0)
            if turn is None:
                return {"intersection_id": iid, "movement": "straight",
                        "distance_m": round(dist, 1)}
            _d, geom = turn
            out_lane_obj = geom.get("lane")
            out_lane = getattr(out_lane_obj, "id", None)
            movement = None
            in_b = engine.road_network.lane_travel_bearing(lane)
            if out_lane_obj is not None:
                movement = movement_between(
                    math.radians(in_b),
                    math.radians(engine.road_network.lane_travel_bearing(out_lane_obj)))
            return {"intersection_id": iid, "movement": movement,
                    "out_lane_id": out_lane, "distance_m": round(dist, 1)}
        except Exception as exc:                  # counted, never silent
            self.stats["intent_errors"] += 1
            self.last_intent_error = f"{type(exc).__name__}: {exc}"
            return None

    def _build_eva(self, engine, world):
        out = []
        for i, vid in enumerate(world["ids"]):
            if world["types"][i] != "emergency":
                continue
            v = world["by_id"][vid]
            mission = engine.emergency_missions.get(vid)
            upcoming = engine._get_upcoming_signal(v)
            out.append(self._new("EVA", vid, engine, world["pos"][i], {
                "vehicle_id": vid,
                "timestamp": round(engine.time, 3),
                "position": [round(float(world["pos"][i][0]), 3),
                             round(float(world["pos"][i][1]), 3)],
                "lane_id": v.lane_id,
                "speed_mps": round(float(engine._vehicle_speed_mps(v)), 3),
                "heading_rad": round(float(world["heading"][i]), 4),
                "priority_state": getattr(v, "emergency_state", None),
                "intended_intersection": (upcoming[0] if upcoming else None),
                "distance_to_stop_line_m": (round(upcoming[2], 1)
                                            if upcoming else None),
                "turn_signal": self._intent(engine, v),
                "route": ({"mission_state": mission.state,
                           "target_id": mission.target_id,
                           "target_pos": list(mission.target_pos)}
                          if mission is not None else None),
            }))
        return out

    def _build_spat(self, engine, world):
        out = []
        im = engine.intersection_manager
        for ix in engine.road_network.intersections:
            info = im.get_phase_info(ix.id) or {}
            remaining = None
            if info.get("duration") is not None and info.get("elapsed_time") is not None:
                remaining = max(0.0, info["duration"] - info["elapsed_time"])
            pre = None
            try:
                pre = im.preemption_info(ix.id)
            except Exception:
                pass
            out.append(self._new("SPAT", f"spat_{ix.id}", engine, ix.position, {
                "intersection_id": ix.id,
                "timestamp": round(engine.time, 3),
                "signal_state": im.get_signal_state(ix.id, "NS"),
                "signal_state_ns": im.get_signal_state(ix.id, "NS"),
                "signal_state_ew": im.get_signal_state(ix.id, "EW"),
                "phase_direction": info.get("phase_direction"),
                "phase_state": info.get("phase_state"),
                "time_to_change_s": (round(remaining, 2)
                                     if remaining is not None else None),
                "preemption": pre,
            }))
        return out

    def _build_map(self, engine, world):
        rn = engine.road_network
        out = []
        for ix in rn.intersections:
            out.append(self._new("MAP", f"map_{ix.id}", engine, ix.position, {
                "intersection_id": ix.id,
                "position": list(ix.position),
                "incoming_lanes": list(getattr(ix, "incoming_lanes", []) or []),
                "outgoing_lanes": list(getattr(ix, "outgoing_lanes", []) or []),
                "signal_id": getattr(ix, "traffic_signal_id", None),
                "movements": rn.intersection_movements.get(ix.id, []),
                "crosswalks": [cid for cid, g in rn.crosswalk_geometry.items()
                               if g.get("intersection_id") == ix.id],
            }))
        return out

    def _build_pvm(self, engine, world):
        out = []
        for p in engine.pedestrians:
            if p.state not in ("WAITING", "CROSSING"):
                continue
            try:
                pos, heading = engine._pedestrian_world_pos(p)
            except Exception:
                continue
            speed = (0.0 if p.state == "WAITING" else PEDESTRIAN_CROSS_SPEED_MPS
                     if p.state == "CROSSING" else PEDESTRIAN_WALK_SPEED_MPS)
            out.append(self._new("PVM", p.id, engine, pos, {
                "pedestrian_id": p.id,
                "timestamp": round(engine.time, 3),
                "position": [round(pos[0], 3), round(pos[1], 3)],
                "heading_rad": round(float(heading), 4),
                "speed_mps": speed,
                "ped_state": p.state,
                "crossing_id": p.crosswalk_id,
                "sidewalk_id": p.sidewalk_id,
            }))
        return out

    def _build_ica(self, engine, world):
        out = []
        for c in getattr(engine, "_active_ica", []) or []:
            m = self._new("ICA", c["sender_uid"], engine, c["pos"], {
                "intersection_id": c["intersection_id"],
                "timestamp": round(engine.time, 3),
                "conflict_uid": c["receiver_uid"],
                "ttc_s": c["ttc_s"],
                "time_difference_s": c["time_difference_s"],
                "severity": c["severity"],
            })
            m.payload["_target"] = c["receiver_uid"]
            out.append(m)
        return out

    # ── delivery ────────────────────────────────────────────────────────
    def _deliver(self, msg, world, now):
        ch = self.channel
        if ch is None:
            raise RuntimeError("V2X channel is not initialized")
        nominal = msg.range_m
        reach = ch.radio_range_m(nominal)
        target = msg.payload.pop("_target", None)
        candidates = []
        if world["ids"]:
            d = np.hypot(world["pos"][:, 0] - msg.pos[0],
                         world["pos"][:, 1] - msg.pos[1])
            for i in np.nonzero(d <= reach)[0]:
                rid = world["ids"][int(i)]
                if rid == msg.sender_id:
                    continue
                if target is not None and rid != target:
                    continue
                candidates.append((rid, float(d[int(i)])))
        if target is None:
            for rid, rpos in self.fixed_receivers.items():
                dist = math.hypot(rpos[0] - msg.pos[0], rpos[1] - msg.pos[1])
                if dist <= reach:
                    candidates.append((rid, dist))
        for rid, dist in candidates:
            msg.offered += 1
            ok, reason = ch.deliver(msg.type, dist, nominal)
            if not ok:
                msg.dropped[reason] += 1
                self.stats[f"dropped_{reason}"] += 1
                continue
            msg.receivers.append(rid)
            self.stats["delivered"] += 1
            if rid in self.inboxes:
                self._in_flight.append((now + ch.latency_s(), rid, msg))
        if msg.type == "EVA" and self._engine_channel is not None:
            # Which receivers the ENGINE's own channel currently holds this
            # EVA for -- the awareness its yield logic actually acted on.
            # Read from its delivery table; draws no randomness.
            eng = self._engine_channel
            hold = eng.config.message_hold_s
            aware = []
            for rid, _dist in candidates:
                st = eng._delivery_state.get(("EVA", msg.sender_id, rid))
                if st and st.get("last_delivery") is not None \
                        and now - st["last_delivery"] <= hold:
                    aware.append(rid)
            msg.payload["engine_aware_receivers"] = aware

    def _release(self, now):
        keep = []
        for item in self._in_flight:
            at, rid, msg = item
            if at <= now + 1e-9:
                box = self.inboxes.get(rid)
                if box is not None:
                    box.append({"received_at": round(now, 3),
                                "latency_s": round(now - msg.time, 4),
                                "message": msg})
            else:
                keep.append(item)
        self._in_flight = keep

    # ── reading ─────────────────────────────────────────────────────────
    def inbox(self, receiver_id, since=None, types=None):
        box = self.inboxes.get(receiver_id, ())
        return [e for e in box
                if (since is None or e["received_at"] > since)
                and (types is None or e["message"].type in types)]

    def latest_by_sender(self, receiver_id, mtype, max_age_s=None, now=None):
        """{sender: newest message of this type} in a receiver's inbox."""
        out = {}
        for e in self.inboxes.get(receiver_id, ()):
            m = e["message"]
            if m.type != mtype:
                continue
            if max_age_s is not None and now is not None and now - m.time > max_age_s:
                continue
            out[m.sender_id] = m
        return out

    def messages_on_air(self, now_tick=None):
        out = []
        for t in MESSAGE_TYPES:
            out.extend(m.to_dict() for m in self.on_air[t])
        return out

    def statistics(self):
        return {"source": "v2x_bus (tick-driven)",
                "rates_hz": RATE_HZ,
                "counts": dict(self.stats),
                "channel": (self.channel.statistics()
                            if self.channel is not None else None),
                "subscribers": sorted(self.inboxes)}
