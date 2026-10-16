"""
Multi-object tracking over LiDAR detections.

DETECTION != TRACK. A detection is one sweep's cluster; a track is an
object followed across sweeps, with a persistent id, a filtered position,
an estimated velocity, acceleration and heading, an uncertainty, and a
lifecycle (tentative -> confirmed -> deleted).

Method, deliberately simple and inspectable:

  * state        [x, z, vx, vz], constant-velocity Kalman filter per track
                 (white-noise acceleration process model)
  * gating       Mahalanobis distance of each detection to each predicted
                 track, chi-square 2-dof gate (99 % by default)
  * assignment   globally optimal (Hungarian) over the gated cost matrix,
                 with a penalty -- not a ban -- for a class disagreement,
                 because single-view classification flickers at range
  * lifecycle    a new detection opens a TENTATIVE track; it is CONFIRMED
                 after `confirm_hits` updates within `confirm_window`
                 frames; a confirmed track coasts on prediction for up to
                 `max_missed_confirmed` frames, then is deleted
  * class        confidence-weighted vote over the track's detections

Measurement noise grows with range, and is larger for vehicles: a single
viewpoint sees one or two faces, so a vehicle's detected centre wanders by
up to ~1-2 m as the visible faces change (measured: p95 position error
1.7 m, tools/perception_eval.py).

Nothing here reads ground truth. Tracks are scored by
src/perception/evaluation.TrackingEvaluator.
"""

import math
from collections import deque

import numpy as np

from .detector import PEDESTRIAN, VEHICLE

TRACKABLE = (VEHICLE, PEDESTRIAN)
TENTATIVE = "tentative"
CONFIRMED = "confirmed"


def _reject_unknown(kwargs, allowed, what):
    unknown = sorted(set(kwargs) - set(allowed))
    if unknown:
        raise TypeError(f"unknown {what} setting(s): {', '.join(unknown)}. "
                        f"Known settings: {', '.join(sorted(allowed))}")


class TrackerConfig:
    __slots__ = ("gate_chi2", "q_vehicle", "q_pedestrian",
                 "r_vehicle_m", "r_pedestrian_m", "r_range_gain",
                 "init_speed_sigma_vehicle", "init_speed_sigma_pedestrian",
                 "confirm_hits", "confirm_window", "max_missed_confirmed",
                 "max_missed_tentative", "class_mismatch_cost",
                 "history_len", "moving_speed_mps", "accel_smoothing")

    def __init__(self, **kwargs):
        _reject_unknown(kwargs, self.__slots__, "tracker")
        g = kwargs.get
        self.gate_chi2 = float(g("gate_chi2", 9.21))          # 99 %, 2 dof
        self.q_vehicle = float(g("q_vehicle", 4.0))           # m^2/s^3
        self.q_pedestrian = float(g("q_pedestrian", 1.0))
        self.r_vehicle_m = float(g("r_vehicle_m", 0.6))
        self.r_pedestrian_m = float(g("r_pedestrian_m", 0.2))
        self.r_range_gain = float(g("r_range_gain", 0.01))    # m per m
        self.init_speed_sigma_vehicle = float(g("init_speed_sigma_vehicle", 8.0))
        self.init_speed_sigma_pedestrian = float(
            g("init_speed_sigma_pedestrian", 2.0))
        self.confirm_hits = int(g("confirm_hits", 3))
        self.confirm_window = int(g("confirm_window", 5))
        self.max_missed_confirmed = int(g("max_missed_confirmed", 5))
        self.max_missed_tentative = int(g("max_missed_tentative", 1))
        self.class_mismatch_cost = float(g("class_mismatch_cost", 6.0))
        self.history_len = int(g("history_len", 20))
        self.moving_speed_mps = float(g("moving_speed_mps", 1.0))
        self.accel_smoothing = float(g("accel_smoothing", 0.3))

    def to_dict(self):
        return {name: getattr(self, name) for name in self.__slots__}


def _measurement_sigma(cls, range_m, cfg):
    base = cfg.r_vehicle_m if cls == VEHICLE else cfg.r_pedestrian_m
    return base + cfg.r_range_gain * max(0.0, range_m)


class Track:
    __slots__ = ("track_id", "sensor_id", "state", "cov", "class_votes",
                 "status", "hits", "misses", "missed_total", "age_frames",
                 "frames_since_birth", "created_time", "last_update_time",
                 "last_time", "history", "accel", "heading", "det_conf",
                 "last_detection", "updated", "association", "prev_velocity")

    def __init__(self, track_id, sensor_id, detection, cfg):
        self.track_id = track_id
        self.sensor_id = sensor_id
        self.state = np.array([detection.x, detection.z, 0.0, 0.0])
        r = _measurement_sigma(detection.cls, detection.range_m, cfg)
        sv = (cfg.init_speed_sigma_vehicle if detection.cls == VEHICLE
              else cfg.init_speed_sigma_pedestrian)
        self.cov = np.diag([r * r, r * r, sv * sv, sv * sv])
        self.class_votes = {detection.cls: detection.confidence}
        self.status = TENTATIVE
        self.hits = 1
        self.misses = 0
        self.missed_total = 0
        self.age_frames = 1
        self.frames_since_birth = 1
        self.created_time = detection.timestamp
        self.last_update_time = detection.timestamp
        self.last_time = detection.timestamp
        self.history = deque([(detection.timestamp, detection.x, detection.z)],
                             maxlen=cfg.history_len)
        self.accel = np.zeros(2)
        self.prev_velocity = None
        self.heading = detection.heading
        self.det_conf = detection.confidence
        self.last_detection = detection
        self.updated = True
        self.association = None

    # ── derived ─────────────────────────────────────────────────────────
    @property
    def cls(self):
        return max(self.class_votes.items(), key=lambda kv: kv[1])[0]

    @property
    def position(self):
        return (float(self.state[0]), float(self.state[1]))

    @property
    def velocity(self):
        return (float(self.state[2]), float(self.state[3]))

    @property
    def speed(self):
        return float(math.hypot(self.state[2], self.state[3]))

    @property
    def confirmed(self):
        return self.status == CONFIRMED

    @property
    def confidence(self):
        """Heuristic: detection support x the fraction of frames hit."""
        seen = self.hits / max(1, self.hits + self.missed_total)
        return float(self.det_conf * seen)

    def position_sigma_m(self):
        return float(math.sqrt(max(np.linalg.eigvalsh(self.cov[:2, :2]))))

    def velocity_sigma_mps(self):
        return float(math.sqrt(max(np.linalg.eigvalsh(self.cov[2:, 2:]))))

    def to_dict(self):
        vx, vz = self.velocity
        heading = self.heading
        along = None
        if heading is not None:
            along = float(self.accel[0] * math.cos(heading)
                          + self.accel[1] * math.sin(heading))
        return {
            "track_id": self.track_id,
            "sensor_id": self.sensor_id,
            "class": self.cls,
            "status": self.status,
            "position": [round(self.state[0], 3), round(self.state[1], 3)],
            "velocity": [round(vx, 3), round(vz, 3)],
            "speed_mps": round(self.speed, 3),
            "acceleration_mps2": [round(float(self.accel[0]), 3),
                                  round(float(self.accel[1]), 3)],
            "longitudinal_accel_mps2": (round(along, 3)
                                        if along is not None else None),
            "heading_rad": (round(heading, 4) if heading is not None else None),
            "position_sigma_m": round(self.position_sigma_m(), 3),
            "velocity_sigma_mps": round(self.velocity_sigma_mps(), 3),
            "age_frames": self.age_frames,
            "age_s": round(self.last_time - self.created_time, 3),
            "hits": self.hits,
            "missed_frames": self.misses,
            "confidence": round(self.confidence, 3),
            "confidence_kind": "heuristic_score",
            "last_detection_id": (self.last_detection.id
                                  if self.last_detection else None),
            "updated_this_frame": self.updated,
            "history": [[round(t, 2), round(x, 2), round(z, 2)]
                        for t, x, z in self.history],
            "map": self.association,
        }


class MultiObjectTracker:
    """One tracker per sensor; positions are in the map frame."""

    def __init__(self, sensor_id, config=None):
        self.sensor_id = sensor_id
        self.config = config or TrackerConfig()
        self.tracks = []
        self._next_id = 1
        self.last_time = None
        self.stats = {"created": 0, "confirmed": 0, "deleted": 0,
                      "deleted_tentative": 0, "updates": 0, "coasts": 0}

    # ── filter ──────────────────────────────────────────────────────────
    def _predict(self, track, dt):
        if dt <= 0:
            return
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt],
                      [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        q = (self.config.q_vehicle if track.cls == VEHICLE
             else self.config.q_pedestrian)
        dt2, dt3 = dt * dt, dt * dt * dt
        Q1 = np.array([[dt3 / 3, dt2 / 2], [dt2 / 2, dt]]) * q
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = Q1
        Q[np.ix_([1, 3], [1, 3])] = Q1
        track.state = F @ track.state
        track.cov = F @ track.cov @ F.T + Q

    def _innovation(self, track, det):
        r = _measurement_sigma(det.cls, det.range_m, self.config)
        y = np.array([det.x, det.z]) - track.state[:2]
        S = track.cov[:2, :2] + np.eye(2) * r * r
        return y, S

    def _update(self, track, det, timestamp):
        y, S = self._innovation(track, det)
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        K = track.cov @ H.T @ np.linalg.inv(S)
        track.state = track.state + K @ y
        track.cov = (np.eye(4) - K @ H) @ track.cov
        dt = timestamp - track.last_update_time
        v = track.state[2:].copy()
        if track.prev_velocity is not None and dt > 0:
            a_raw = (v - track.prev_velocity) / dt
            s = self.config.accel_smoothing
            track.accel = (1 - s) * track.accel + s * a_raw
        track.prev_velocity = v
        track.class_votes[det.cls] = (track.class_votes.get(det.cls, 0.0)
                                      + det.confidence)
        track.det_conf = 0.7 * track.det_conf + 0.3 * det.confidence
        track.hits += 1
        track.misses = 0
        track.last_update_time = timestamp
        track.last_detection = det
        track.updated = True
        track.history.append((timestamp, float(track.state[0]),
                              float(track.state[1])))
        # heading: direction of travel when moving; else the detection's
        # (undirected) long axis, oriented to agree with the last heading
        if track.speed >= self.config.moving_speed_mps:
            track.heading = math.atan2(track.state[3], track.state[2])
        elif det.heading is not None:
            h = det.heading
            if track.heading is not None:
                d = (h - track.heading + math.pi) % (2 * math.pi) - math.pi
                if abs(d) > math.pi / 2:
                    h = (h + math.pi) % (2 * math.pi)
            track.heading = h
        self.stats["updates"] += 1

    # ── one frame ───────────────────────────────────────────────────────
    def update(self, detections, timestamp):
        """Advance every track to `timestamp` and fold in `detections`."""
        cfg = self.config
        dt = 0.0 if self.last_time is None else timestamp - self.last_time
        self.last_time = timestamp
        for t in self.tracks:
            self._predict(t, dt)
            t.updated = False
            t.last_time = timestamp
            t.age_frames += 1
            t.frames_since_birth += 1

        dets = [d for d in detections if d.cls in TRACKABLE]
        nT, nD = len(self.tracks), len(dets)
        matches = []
        if nT and nD:
            BIG = 1e6
            cost = np.full((nT, nD), BIG)
            for i, trk in enumerate(self.tracks):
                for j, det in enumerate(dets):
                    y, S = self._innovation(trk, det)
                    try:
                        d2 = float(y @ np.linalg.solve(S, y))
                    except np.linalg.LinAlgError:
                        continue
                    if d2 > cfg.gate_chi2:
                        continue
                    if det.cls != trk.cls:
                        d2 += cfg.class_mismatch_cost
                    cost[i, j] = d2
            try:
                from scipy.optimize import linear_sum_assignment
                rows, cols = linear_sum_assignment(cost)
                pairs = zip(rows, cols)
            except ImportError:                  # greedy fallback
                pairs = []
                used_r, used_c = set(), set()
                for flat in np.argsort(cost, axis=None):
                    i, j = divmod(int(flat), nD)
                    if i in used_r or j in used_c:
                        continue
                    used_r.add(i)
                    used_c.add(j)
                    pairs.append((i, j))
            matches = [(i, j) for i, j in pairs if cost[i, j] < BIG]

        matched_t = {i for i, _ in matches}
        matched_d = {j for _, j in matches}
        for i, j in matches:
            self._update(self.tracks[i], dets[j], timestamp)

        survivors = []
        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.misses += 1
                t.missed_total += 1
                self.stats["coasts"] += 1
            if t.status == TENTATIVE:
                if t.hits >= cfg.confirm_hits:
                    t.status = CONFIRMED
                    self.stats["confirmed"] += 1
                elif (t.misses > cfg.max_missed_tentative
                      or t.frames_since_birth > cfg.confirm_window):
                    self.stats["deleted_tentative"] += 1
                    continue
            elif t.misses > cfg.max_missed_confirmed:
                self.stats["deleted"] += 1
                continue
            survivors.append(t)

        for j, det in enumerate(dets):
            if j in matched_d:
                continue
            t = Track(f"trk_{self.sensor_id}_{self._next_id}", self.sensor_id,
                      det, cfg)
            self._next_id += 1
            self.stats["created"] += 1
            survivors.append(t)
        self.tracks = survivors
        return self.tracks

    def confirmed_tracks(self):
        return [t for t in self.tracks if t.confirmed]
