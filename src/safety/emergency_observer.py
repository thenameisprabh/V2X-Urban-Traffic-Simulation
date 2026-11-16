"""
Independent measurement of emergency-vehicle progress.

Why this module exists
----------------------
The brief for emergency priority is two-sided: the emergency vehicle must
never break a hard safety constraint, and it must not stop when nothing
requires it to. The first half is measured by the collision metrics and the
signal-compliance detector. The second half needs its own observer, because
the engine's report of WHY it stopped (`vehicle.emergency_cause`) is written
by the same code that decided to stop -- the same reason
`signal_compliance.py` exists.

So every stop is judged here from outside:

    A STOP begins when the emergency vehicle, having been moving
    (> MOVING_SPEED_MPS), falls to STOPPED_SPEED_MPS or below.

    It is NECESSARY if, at that tick, at least one hard constraint is
    present, each tested from geometry and signal state alone:
      pedestrian  the independent pedestrian detector's own path projection
                  (turn arc, then lane) finds a pedestrian within
                  PEDESTRIAN_CHECK_M of travel ahead;
      signal      the vehicle's own approach is not GREEN and its stop line
                  is within SIGNAL_CHECK_M;
      vehicle     another vehicle's footprint is within VEHICLE_CHECK_GAP_M
                  of the emergency vehicle's footprint swept VEHICLE_CHECK_M
                  ahead along its path;
      junction    the junction it is about to enter (stop line within
                  SIGNAL_CHECK_M) has another vehicle inside its box;
      exit        the lane it will leave that junction on is occupied: a
                  STATIONARY vehicle whose footprint lies within
                  EXIT_CORRIDOR_LATERAL_M of that lane's centreline and
                  within EXIT_CHECK_GAP_M of where the emergency vehicle
                  would come to rest clear of the box. A vehicle standing
                  beside the exit lane (e.g. queued at its own red on the
                  opposing lane) is NOT an exit constraint.

    Otherwise it is UNNECESSARY.

The engine's own cause is recorded beside each stop for comparison, never
used to classify it. The observer is READ-ONLY: it writes nothing to the
engine, and nothing in the engine reads it.
"""

import math

from .pedestrian_conflict import PedestrianConflictDetector

STOPPED_SPEED_MPS = 0.1
MOVING_SPEED_MPS = 0.5
PEDESTRIAN_CHECK_M = 8.0
SIGNAL_CHECK_M = 30.0
VEHICLE_CHECK_M = 10.0
VEHICLE_CHECK_GAP_M = 1.5
JUNCTION_RADIUS_M = 10.0      # = INTERSECTION_ZONE_RADIUS_M in the engine
EXIT_CHECK_GAP_M = 3.0        # room needed beyond the box and the vehicle
EXIT_CORRIDOR_LATERAL_M = 0.6  # beyond the emergency vehicle's half-width
EXIT_STATIONARY_MPS = 0.05
MAX_STOP_RECORDS = 200


class _Track:
    __slots__ = ("vehicle_id", "first_seen", "moving", "stopped_since",
                 "max_stall_s", "stops", "state_ticks", "current_stop",
                 "yielders")

    def __init__(self, vehicle_id, time):
        self.vehicle_id = vehicle_id
        self.first_seen = time
        self.moving = False
        self.stopped_since: float | None = None
        self.max_stall_s = 0.0
        self.stops = []
        self.state_ticks = {}
        self.current_stop: dict | None = None
        self.yielders = set()


class EmergencyObserver:
    """Per-tick observer; call observe(engine) after engine.update()."""

    def __init__(self):
        self._tracks = {}
        self.observed_ticks = 0

    # ── per tick ────────────────────────────────────────────────────────

    def observe(self, engine):
        emergencies = [v for v in getattr(engine, "vehicles", ())
                       if getattr(v, "type", None) == "emergency"]
        if not emergencies and not self._tracks:
            return
        self.observed_ticks += 1
        now = getattr(engine, "time", 0.0)
        yield_reasons = getattr(engine, "_yield_reasons", {}) or {}
        eva_yielders = {vid for vid, why in yield_reasons.items() if why == "EVA"}

        for ev in emergencies:
            track = self._tracks.get(ev.id)
            if track is None:
                track = self._tracks[ev.id] = _Track(ev.id, now)
            track.yielders |= eva_yielders
            state = getattr(ev, "emergency_state", None)
            track.state_ticks[state] = track.state_ticks.get(state, 0) + 1

            speed = abs(engine._vehicle_speed_mps(ev))
            if speed > MOVING_SPEED_MPS:
                if track.current_stop is not None and track.stopped_since is not None:
                    track.current_stop["duration_s"] = round(now - track.stopped_since, 3)
                track.current_stop = None
                track.moving = True
                track.stopped_since = None
            elif speed <= STOPPED_SPEED_MPS:
                if track.stopped_since is None:
                    track.stopped_since = now
                    if track.moving:
                        track.moving = False
                        reasons = self._hard_constraints(engine, ev)
                        record = {
                            "time": round(now, 3),
                            "tick": getattr(engine, "tick", 0),
                            "necessary": bool(reasons),
                            "constraints": reasons,
                            "engine_cause": getattr(ev, "emergency_cause", None),
                            "engine_state": state,
                            "duration_s": None,
                        }
                        track.current_stop = record
                        if len(track.stops) < MAX_STOP_RECORDS:
                            track.stops.append(record)
                track.max_stall_s = max(track.max_stall_s, now - track.stopped_since)

    # ── the independent hard-constraint tests ──────────────────────────

    def _hard_constraints(self, engine, ev):
        reasons = []
        try:
            pos, heading = engine._resolve_vehicle_pose(ev)
            length, width = engine._vehicle_dimensions(ev)
        except Exception:
            return reasons
        path_fn = PedestrianConflictDetector._path_projector(engine, ev)

        # Pedestrian within PEDESTRIAN_CHECK_M of travel along the path.
        # Two pedestrian hypotheses: the detector's own (a footway
        # pedestrian stands still, a crossing one walks the crossing), and
        # every pedestrian walking on along its current heading at walking
        # speed. The second is needed because the first cannot see someone
        # walking along a footway that runs across the vehicle's path --
        # measured on the realism scenario: a pedestrian 3 m from an
        # ambulance, walking into its lane at a junction mouth, which the
        # stationary model scored as "no pedestrian ahead".
        try:
            from .pedestrian_conflict import PREDICTION_HORIZON_S
            detector_model, walking_model = [], []
            walk_speed = engine._wx_pedestrian_walk_speed_mps()
            for ped in engine.pedestrians:
                p, h = engine._pedestrian_world_pos(ped)
                detector_model.append((ped, p, PedestrianConflictDetector._pedestrian_velocity(
                    engine, ped, p)))
                if ped.state in ("SIDEWALK", "CROSSING"):
                    walking_model.append((ped, p, (math.cos(h) * walk_speed,
                                                   math.sin(h) * walk_speed)))
            creep_speed = PEDESTRIAN_CHECK_M / PREDICTION_HORIZON_S
            for model in (detector_model, walking_model):
                if PedestrianConflictDetector._closest_conflict(
                        pos, heading, creep_speed, length, width, model,
                        path_fn) is not None:
                    reasons.append("pedestrian")
                    break
        except Exception:
            pass

        # Signal / junction ahead.
        try:
            upcoming = engine._get_upcoming_signal(ev)
        except Exception:
            upcoming = None
        if upcoming is not None:
            iid, _t, dist_m = upcoming
            if dist_m - length / 2.0 <= SIGNAL_CHECK_M:
                group = engine.road_network.get_lane_group(ev.lane_id, iid)
                state = engine.intersection_manager.get_signal_state(iid, group)
                if state != "GREEN":
                    reasons.append("signal")
                ix = engine.road_network.get_intersection(iid)
                ipos = getattr(ix, "position", None) if ix else None
                if ipos:
                    for other in engine.vehicles:
                        if other is ev:
                            continue
                        op = engine._get_vehicle_world_pos(other)
                        if op and math.hypot(op[0] - ipos[0], op[1] - ipos[1]) <= JUNCTION_RADIUS_M:
                            reasons.append("junction")
                            break
                    try:
                        if self._exit_occupied(engine, ev, ix, length, width):
                            reasons.append("exit")
                    except Exception:
                        pass

        # Vehicle on the path ahead.
        try:
            steps = path_fn(VEHICLE_CHECK_M / 3.0) if path_fn else [(pos[0], pos[1], heading)]
            for other in engine.vehicles:
                if other is ev:
                    continue
                opos, oheading = engine._resolve_vehicle_pose(other)
                if math.hypot(opos[0] - pos[0], opos[1] - pos[1]) > VEHICLE_CHECK_M + 15.0:
                    continue
                olen, owid = engine._vehicle_dimensions(other)
                if any(engine._rect_rect_gap([x, z], h, length, width,
                                             opos, oheading, olen, owid)
                       <= VEHICLE_CHECK_GAP_M for x, z, h in steps):
                    reasons.append("vehicle")
                    break
        except Exception:
            pass
        return reasons

    @staticmethod
    def _exit_occupied(engine, ev, ix, length, width):
        """Stationary vehicle IN the exit corridor (see module docstring).
        The route is the engine's own deterministic movement choice; the
        test itself is footprint geometry only."""
        rn = engine.road_network
        out_id = engine._select_outgoing_lane(ix, ev.lane_id, ev.id)
        lane = rn.get_lane(out_id) if out_id else None
        road = rn.get_road(lane.road_id) if lane else None
        road_len = rn.get_road_length(road) if road else 0.0
        if road_len <= 0:
            return False
        base = rn.lane_frame_t(lane, road, ix.position)
        exit_t = min(0.999, base + (JUNCTION_RADIUS_M + length / 2.0
                                    + EXIT_CHECK_GAP_M) / road_len)
        lp, lh = engine._landing_pose(ev, out_id, exit_t)
        if lp is None:
            return False
        c, s = math.cos(lh), math.sin(lh)
        strip = width / 2.0 + EXIT_CORRIDOR_LATERAL_M
        for other in engine.vehicles:
            if other is ev or abs(engine._vehicle_speed_mps(other)) > EXIT_STATIONARY_MPS:
                continue
            op, oh = engine._resolve_vehicle_pose(other)
            if op is None or math.hypot(op[0] - lp[0], op[1] - lp[1]) > 25.0:
                continue
            ol, ow = engine._vehicle_dimensions(other)
            if engine._rect_rect_gap(lp, lh, length, width, op, oh, ol, ow) >= EXIT_CHECK_GAP_M:
                continue
            lats = [-(x - lp[0]) * s + (z - lp[1]) * c
                    for x, z in engine._rect_corners(op, oh, ol, ow)]
            lateral = 0.0 if min(lats) <= 0.0 <= max(lats) else min(abs(v) for v in lats)
            if lateral <= strip:
                return True
        return False

    # ── reporting ───────────────────────────────────────────────────────

    def summary(self, engine=None):
        missions = {}
        if engine is not None:
            log = list(getattr(engine, "_emergency_log", ()))
            for m in log:
                missions[m.vehicle_id] = m
        vehicles = []
        for vid, track in self._tracks.items():
            stops = track.stops
            m = missions.get(vid)
            entry = {
                "vehicle_id": vid,
                "stops_total": len(stops),
                "stops_necessary": sum(1 for s in stops if s["necessary"]),
                "stops_unnecessary": sum(1 for s in stops if not s["necessary"]),
                "max_stall_s": round(track.max_stall_s, 2),
                "state_ticks": {str(k): v for k, v in track.state_ticks.items()},
                "distinct_vehicles_yielded": len(track.yielders),
                "stops": stops[-20:],
            }
            if m is not None:
                entry["dispatch_to_arrival_s"] = (
                    round(m.arrived_time - m.dispatched_time, 2)
                    if m.arrived_time is not None else None)
                entry["arrival_to_clear_s"] = (
                    round(m.cleared_time - m.arrived_time, 2)
                    if m.cleared_time is not None and m.arrived_time is not None
                    else None)
                entry["mission_state"] = m.state
            vehicles.append(entry)
        return {
            "vehicles": vehicles,
            "stops_necessary": sum(v["stops_necessary"] for v in vehicles),
            "stops_unnecessary": sum(v["stops_unnecessary"] for v in vehicles),
            "max_stall_s": max((v["max_stall_s"] for v in vehicles), default=0.0),
            "model": ("a stop is necessary only if a pedestrian (detector path "
                      f"projection, standing or walking on, {PEDESTRIAN_CHECK_M} m), a non-green signal "
                      f"({SIGNAL_CHECK_M} m), a vehicle on the path "
                      f"({VEHICLE_CHECK_M} m, {VEHICLE_CHECK_GAP_M} m gap), an "
                      "occupied junction or a stationary vehicle in its exit "
                      "lane is present at the tick it stops; the "
                      "engine's own cause is recorded, never used"),
        }
