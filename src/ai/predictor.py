"""
Short-horizon prediction over perceived objects.

DETERMINISTIC KINEMATIC PREDICTION -- not machine learning, and reported as
such (`model` on every Prediction). It is behind a small interface
(`Predictor.predict_object`, `Predictor.conflicts`) so a learned model can
replace it without touching its consumers.

Models
------
  vehicle, on a known lane, moving   lane_following: advance along the
        lane centreline in its direction of travel at the current speed,
        with the tracked longitudinal acceleration (clamped to the engine's
        braking / acceleration limits) for the first ACCEL_HORIZON_S, then
        at constant speed (speed clamped >= 0). It does NOT know about
        signals or queues: a vehicle approaching a red is predicted through
        its stop line -- the main source of the remaining error tail.
        At the lane's stop line, it continues along the lane unless a
        known intended movement says otherwise (turn intent arrives over
        V2X, Phase 2C fusion); that is an ASSUMPTION and is marked.
  vehicle, otherwise                 constant_velocity
  pedestrian on a crossing, moving   crossing_path: walk the crossing
        segment at current speed and stop at its far end
  pedestrian, otherwise              constant_velocity (a waiting
        pedestrian predicts stationary; when they will step off the kerb
        is not predictable from kinematics and is not claimed)

Uncertainty
-----------
sigma(h) = sqrt(sigma_pos^2 + (sigma_vel * h)^2 + (0.5 * sigma_acc * h^2)^2)
with sigma_pos, sigma_vel from the track's own covariance and sigma_acc a
per-class process assumption. `confidence` at each horizon is the
probability that the true position lies within CONFIDENCE_RADIUS_M of the
prediction under an isotropic Gaussian with that sigma (Rayleigh CDF) --
a model output, not a measured accuracy. Measured accuracy comes from
tools/prediction_eval (ground-truth comparison), reported separately.
"""

import math

from src.perception.detector import PEDESTRIAN, VEHICLE
from src.simulation_engine import SIGNAL_BRAKING_DECEL_MPS2, VEHICLE_MAX_ACCEL_MPS2
from src.road_network import closest_point_on_polyline, polyline_point_at_fraction

HORIZONS_S = (0.5, 1.0, 2.0, 3.0, 5.0)
SAMPLE_DT_S = 0.1
CONFIDENCE_RADIUS_M = 2.0
SIGMA_ACCEL = {VEHICLE: 2.0, PEDESTRIAN: 0.8}        # m/s^2, assumption
# keyed by the SORTED class pair
CONFLICT_DISTANCE_M = {("PEDESTRIAN", "VEHICLE"): 2.5,
                       ("VEHICLE", "VEHICLE"): 3.0}
MIN_MOVING_MPS = 0.3
# Tracked acceleration is applied for the first ACCEL_HORIZON_S only, and
# clamped to the engine's own physical limits. Measured 2026-09-28 on the
# RSU's real tracks (seeds 7 and 1234, 40 s): extrapolating the noisy
# tracked acceleration over the whole horizon gave lane-following p95 errors
# of 96 / 122 m at 5 s; clamped and held for 1 s: 37 / 42 m, with medians at
# 1-3 s no worse. See docs/AI_ARCHITECTURE.md.
ACCEL_HORIZON_S = 1.0
ACCEL_LIMITS_MPS2 = (-SIGNAL_BRAKING_DECEL_MPS2, VEHICLE_MAX_ACCEL_MPS2)


def _polyline_length(points):
    return sum(math.dist(points[i], points[i + 1]) for i in range(len(points) - 1))


def _normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


class Prediction:
    __slots__ = ("object_id", "object_class", "source", "model", "t0",
                 "samples", "horizons", "assumptions", "speed_mps")

    def __init__(self, object_id, object_class, source, model, t0, samples,
                 horizons, assumptions, speed_mps):
        self.object_id = object_id
        self.object_class = object_class
        self.source = source
        self.model = model
        self.t0 = t0
        # [(dt, x, z, vx, vz, sigma)] every SAMPLE_DT_S up to max horizon
        self.samples = samples
        self.horizons = horizons
        self.assumptions = assumptions
        self.speed_mps = speed_mps

    def at(self, dt):
        """Sample nearest to dt."""
        i = min(len(self.samples) - 1, max(0, int(round(dt / SAMPLE_DT_S))))
        return self.samples[i]

    def to_dict(self):
        out = []
        for h in self.horizons:
            dt, x, z, vx, vz, sigma = self.at(h)
            conf = 1.0 - math.exp(-CONFIDENCE_RADIUS_M ** 2 / (2 * sigma * sigma))
            out.append({"horizon_s": h, "position": [round(x, 2), round(z, 2)],
                        "velocity": [round(vx, 2), round(vz, 2)],
                        "sigma_m": round(sigma, 2),
                        "confidence": round(conf, 3)})
        return {"object_id": self.object_id, "class": self.object_class,
                "source": self.source, "model": self.model,
                "model_kind": "deterministic_kinematic",
                "t0": round(self.t0, 3), "speed_mps": round(self.speed_mps, 2),
                "horizons": out,
                "confidence_kind": f"P(within {CONFIDENCE_RADIUS_M} m) under "
                                   "the model's Gaussian",
                "assumptions": self.assumptions}


class Conflict:
    __slots__ = ("a", "b", "kind", "time_to_conflict_s", "min_distance_m",
                 "time_of_min_s", "probability", "point", "threshold_m")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    def to_dict(self):
        return {"a": self.a, "b": self.b, "kind": self.kind,
                "time_to_conflict_s": (round(self.time_to_conflict_s, 2)
                                       if self.time_to_conflict_s is not None
                                       else None),
                "min_distance_m": round(self.min_distance_m, 2),
                "time_of_min_s": round(self.time_of_min_s, 2),
                "probability": round(self.probability, 3),
                "probability_kind": "model estimate (Gaussian separation)",
                "point": [round(self.point[0], 2), round(self.point[1], 2)],
                "threshold_m": self.threshold_m}


class Predictor:
    """Stateless apart from the map; safe to share."""

    def __init__(self, road_network, horizons=HORIZONS_S,
                 accel_horizon_s=ACCEL_HORIZON_S, accel_limits=ACCEL_LIMITS_MPS2,
                 sustain_braking=True):
        """
        accel_horizon_s: apply the tracked longitudinal acceleration only
            for this long, then hold speed (constant-acceleration ->
            constant-velocity). None = for the whole horizon.
        accel_limits: (min, max) m/s^2 clamp on that acceleration, or None.
        """
        self.rn = road_network
        self.horizons = tuple(sorted(horizons))
        self.max_h = self.horizons[-1]
        self.accel_horizon_s = accel_horizon_s
        self.accel_limits = accel_limits
        # braking held for the whole horizon (a braking vehicle usually
        # keeps braking to a stop); acceleration only for accel_horizon_s
        self.sustain_braking = sustain_braking

    # ── single object ───────────────────────────────────────────────────
    def predict_object(self, obj, t0):
        """
        obj: dict with id, cls, position (x, z), velocity (vx, vz),
            accel_long (m/s^2 or None), sigma_pos, sigma_vel, source,
            association (map dict or None), intended_movement (optional).
        """
        cls = obj["cls"]
        x, z = obj["position"]
        vx, vz = obj["velocity"]
        speed = math.hypot(vx, vz)
        a_long = obj.get("accel_long") or 0.0
        if self.accel_limits is not None:
            a_long = max(self.accel_limits[0], min(self.accel_limits[1], a_long))
        s_pos = float(obj.get("sigma_pos") or 0.5)
        s_vel = float(obj.get("sigma_vel") or 0.5)
        s_acc = SIGMA_ACCEL.get(cls, 1.0)
        assoc = obj.get("association") or {}
        assumptions = []

        path = None
        model = "constant_velocity"
        if cls == VEHICLE and speed >= MIN_MOVING_MPS and assoc.get("lane_id"):
            path = self._lane_path(assoc["lane_id"], (x, z),
                                   speed * self.max_h + 0.5 * max(a_long, 0) * self.max_h ** 2 + 5)
            if path is not None:
                model = "lane_following"
                if obj.get("intended_movement") in (None, "straight"):
                    assumptions.append("continues along its lane past the stop "
                                       "line (no turn intent known)")
                else:
                    assumptions.append(f"turn intent '{obj['intended_movement']}' "
                                       "known but turn geometry not projected")
                assumptions.append("does not react to signals or other road users")
        elif cls == PEDESTRIAN and assoc.get("crosswalk_id") and speed >= MIN_MOVING_MPS:
            g = self.rn.crosswalk_geometry.get(assoc["crosswalk_id"])
            if g:
                a, b = g["a"], g["b"]
                end = b if (vx * (b[0] - a[0]) + vz * (b[1] - a[1])) >= 0 else a
                path = [(x, z), (float(end[0]), float(end[1]))]
                model = "crossing_path"
                assumptions.append("walks the crossing at constant speed and "
                                   "stops at the far kerb")
                a_long = 0.0
        if cls == PEDESTRIAN and speed < MIN_MOVING_MPS:
            assumptions.append("stationary; the moment of stepping off the kerb "
                               "is not predictable from kinematics")

        samples = []
        n = int(round(self.max_h / SAMPLE_DT_S))
        path_len = _polyline_length(path) if path else 0.0
        for i in range(n + 1):
            dt = i * SAMPLE_DT_S
            sigma = math.sqrt(s_pos ** 2 + (s_vel * dt) ** 2
                              + (0.5 * s_acc * dt * dt) ** 2)
            if path:
                # distance travelled: acceleration applied for at most
                # accel_horizon_s, speed clamped at 0, then held
                ta = dt if (self.accel_horizon_s is None
                            or (self.sustain_braking and a_long < 0))                     else min(dt, self.accel_horizon_s)
                if a_long < 0 and speed + a_long * ta < 0:
                    t_stop = speed / -a_long
                    s = speed * t_stop + 0.5 * a_long * t_stop ** 2
                    v_now = 0.0
                else:
                    v_ta = speed + a_long * ta
                    s = speed * ta + 0.5 * a_long * ta * ta + v_ta * (dt - ta)
                    v_now = v_ta
                s = min(s, path_len)
                if s >= path_len - 1e-6 and model == "crossing_path":
                    v_now = 0.0
                px, pz = polyline_point_at_fraction(path, s / path_len if path_len else 0)
                # direction of travel at that point
                nx, nz = polyline_point_at_fraction(
                    path, min(1.0, (s + 0.5) / path_len) if path_len else 0)
                d = math.hypot(nx - px, nz - pz) or 1.0
                pvx, pvz = v_now * (nx - px) / d, v_now * (nz - pz) / d
            else:
                px, pz = x + vx * dt, z + vz * dt
                pvx, pvz = vx, vz
            samples.append((dt, float(px), float(pz), float(pvx), float(pvz), sigma))
        return Prediction(obj["id"], cls, obj.get("source", "lidar_track"),
                          model, t0, samples, self.horizons, assumptions, speed)

    def _lane_path(self, lane_id, pos, reach_m):
        """Lane centreline from the projection of `pos`, in travel
        direction, for `reach_m` metres (clamped at the lane end)."""
        lane = self.rn.get_lane(lane_id)
        if lane is None:
            return None
        road = self.rn.get_road(lane.road_id)
        # Lane centrelines are stored in the lane's own travel direction
        # (a 'backward' lane's is already reversed -- see
        # RoadNetwork.lane_travel_bearing). Only the road-line fallback
        # needs reversing.
        if lane.centerline and len(lane.centerline) >= 2:
            line = [tuple(p) for p in lane.centerline]
        else:
            line = [tuple(road.start), tuple(road.end)]
            if getattr(lane, "direction", "forward") == "backward":
                line = list(reversed(line))
        t, _d, foot = closest_point_on_polyline(line, pos)
        total = _polyline_length(line)
        start_s = t * total
        pts = [tuple(foot)]
        cum = 0.0
        for i in range(len(line) - 1):
            seg = math.dist(line[i], line[i + 1])
            if cum + seg > start_s + 1e-9:
                pts.append(line[i + 1])
            cum += seg
        # truncate at reach
        out = [pts[0]]
        left = reach_m
        for p in pts[1:]:
            seg = math.dist(out[-1], p)
            if seg >= left:
                f = left / seg if seg else 0
                out.append((out[-1][0] + (p[0] - out[-1][0]) * f,
                            out[-1][1] + (p[1] - out[-1][1]) * f))
                break
            out.append(p)
            left -= seg
        return out if len(out) >= 2 else None

    # ── pairs ───────────────────────────────────────────────────────────
    def conflicts(self, predictions, pairs=None, max_pairs=400):
        """
        Pairwise conflicts: minimum predicted separation over the horizon
        against a class-pair threshold. Returns [Conflict], most urgent
        first. `pairs` may restrict which (id_a, id_b) are examined.
        """
        by_id = {p.object_id: p for p in predictions}
        if pairs is None:
            ids = list(by_id)
            pairs = [(ids[i], ids[j]) for i in range(len(ids))
                     for j in range(i + 1, len(ids))]
        out = []
        for a_id, b_id in pairs[:max_pairs]:
            a, b = by_id.get(a_id), by_id.get(b_id)
            if a is None or b is None:
                continue
            key = tuple(sorted((a.object_class, b.object_class)))
            thr = CONFLICT_DISTANCE_M.get(key)
            if thr is None:
                continue
            if a.speed_mps < MIN_MOVING_MPS and b.speed_mps < MIN_MOVING_MPS:
                continue
            best = (float("inf"), 0.0, None, 0.0)
            first_under = None
            for sa, sb in zip(a.samples, b.samples):
                d = math.hypot(sa[1] - sb[1], sa[2] - sb[2])
                if d < best[0]:
                    best = (d, sa[0], ((sa[1] + sb[1]) / 2, (sa[2] + sb[2]) / 2),
                            math.hypot(sa[5], sb[5]))
                if first_under is None and d < thr:
                    first_under = sa[0]
            d_min, t_min, point, sig = best
            prob = 1.0 - _normal_cdf((d_min - thr) / max(sig, 1e-3))
            if first_under is None and prob < 0.05:
                continue
            kind = ("vehicle_pedestrian" if key == ("PEDESTRIAN", "VEHICLE")
                    else "vehicle_vehicle")
            out.append(Conflict(a=a_id, b=b_id, kind=kind,
                                time_to_conflict_s=first_under,
                                min_distance_m=d_min, time_of_min_s=t_min,
                                probability=prob, point=point,
                                threshold_m=thr))
        out.sort(key=lambda c: (c.time_to_conflict_s if c.time_to_conflict_s
                                is not None else 99.0, -c.probability))
        return out

    # ── queues and crossings ────────────────────────────────────────────
    @staticmethod
    def queue_forecast(queue, approaching, signal_state, time_to_change_s,
                       horizon_s, discharge_hps=0.5, reaction_s=2.0):
        """
        Vehicles in a lane's queue `horizon_s` from now, from a stated
        deterministic model: arrivals = approaching vehicles whose ETA to
        the queue tail is within the horizon; departures at `discharge_hps`
        vehicles/s (~1800 veh/h saturation flow) during any green time in
        the horizon after a start-up lost time of `reaction_s`.
        `approaching`: [(distance_to_tail_m, speed_mps)].
        """
        count = queue.get("count", 0) if queue else 0
        arrivals = sum(1 for d, v in approaching
                       if v > 0.5 and d / v <= horizon_s)
        green_s = 0.0
        if signal_state == "GREEN":
            green_s = min(horizon_s, time_to_change_s or horizon_s)
        elif signal_state in ("RED", "YELLOW") and time_to_change_s is not None:
            # approximate: the next green starts after the current phase
            green_s = max(0.0, horizon_s - time_to_change_s - 2.5)
        departures = int(max(0.0, green_s - reaction_s) * discharge_hps)
        return {"now": count, "arrivals": arrivals,
                "departures": min(departures, count + arrivals),
                "forecast": max(0, count + arrivals - departures),
                "horizon_s": horizon_s,
                "model": "deterministic queue (arrivals by ETA, saturation "
                         "discharge on green)"}

    def crossing_completion_s(self, crosswalk_id, position, velocity):
        g = self.rn.crosswalk_geometry.get(crosswalk_id)
        speed = math.hypot(*velocity)
        if not g or speed < MIN_MOVING_MPS:
            return None
        a, b = g["a"], g["b"]
        end = b if (velocity[0] * (b[0] - a[0]) + velocity[1] * (b[1] - a[1])) >= 0 else a
        return math.dist(position, end) / speed
