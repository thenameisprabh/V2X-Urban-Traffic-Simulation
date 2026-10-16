"""
PerceptionSystem: runs the simulated LiDAR units on their own cadence.

Called once after each engine tick (`step(engine)`); each sensor sweeps
only when its period has elapsed in SIMULATION time (10 Hz by default
against a 60 Hz engine), so the cost is paid on sweep ticks only. Missed
sweeps are skipped rather than replayed in a burst.

Strictly read-only with respect to the engine: it reads poses through the
engine's memoised resolvers and draws randomness only from its own numpy
generators. It never writes engine state.
"""

import time
import zlib
from collections import deque

import numpy as np

from .association import MapAssociator
from .detector import (PEDESTRIAN, VEHICLE, BackgroundModel, DetectorConfig,
                       detect)
from .evaluation import PredictionEvaluator, TrackingEvaluator, evaluate_scan
from .lidar_sensor import (KESKUSTORI_RSU_POSITION, LidarConfig,
                           SceneSnapshot, SimulatedLidar,
                           load_building_segments)
from .perception_frame import PerceptionFrame
from .tracker import MultiObjectTracker, TrackerConfig


class PerceptionSystem:

    def __init__(self, seed=0, sensors=None, detector_config=None,
                 emergency_mounts=True, evaluate=False, history=50,
                 buildings=None, tracker_config=None, road_network=None,
                 background_subtraction=True):
        """
        Args:
            sensors: list of SimulatedLidar; defaults to one roadside unit
                at Keskustori Square.
            emergency_mounts: attach a roof LiDAR to every emergency
                vehicle while it exists.
            evaluate: score every frame against ground truth (costs time;
                for tools and tests, off in the live server by default).
        """
        self.seed = int(seed)
        self.detector_config = detector_config or DetectorConfig()
        self.tracker_config = tracker_config or TrackerConfig()
        self.trackers = {}
        self.backgrounds = {}
        self.background_subtraction = background_subtraction
        self.tracking_eval = {}
        self.prediction_eval = {}
        self._associator = (MapAssociator(road_network)
                            if road_network is not None else None)
        self.emergency_mounts = emergency_mounts
        self.evaluate = evaluate
        self.buildings = (buildings if buildings is not None
                          else load_building_segments())
        self.sensors = {}
        self._next_due = {}
        self._detector_rngs = {}
        for s in (sensors if sensors is not None else [
                SimulatedLidar("rsu_keskustori", LidarConfig(),
                               position=KESKUSTORI_RSU_POSITION,
                               seed=self.seed)]):
            self.add_sensor(s)
        self.latest = {}                      # sensor_id -> PerceptionFrame
        self.history = deque(maxlen=history)
        self.sweeps = 0
        self.timing_totals_ms = {"snapshot": 0.0, "scan": 0.0,
                                 "detect": 0.0, "evaluate": 0.0}

    def add_sensor(self, sensor):
        self.sensors[sensor.sensor_id] = sensor
        self._next_due[sensor.sensor_id] = None
        self._detector_rngs[sensor.sensor_id] = np.random.default_rng(
            [self.seed, zlib.crc32(str(sensor.sensor_id).encode()), 1])
        self.trackers[sensor.sensor_id] = MultiObjectTracker(
            sensor.sensor_id, self.tracker_config)
        if self.background_subtraction and sensor.position is not None:
            # fixed mount only: a moving sensor has no static background
            self.backgrounds[sensor.sensor_id] = BackgroundModel(
                sensor.config.channels, len(sensor.config.azimuths()),
                sensor.position, sensor.config.mount_height_m)

    def remove_sensor(self, sensor_id):
        self.sensors.pop(sensor_id, None)
        self._next_due.pop(sensor_id, None)
        self._detector_rngs.pop(sensor_id, None)
        self.trackers.pop(sensor_id, None)
        self.backgrounds.pop(sensor_id, None)
        self.latest.pop(sensor_id, None)

    def reset(self):
        """Forget all frames and cadence (scene rebuilt)."""
        for sid in list(self.sensors):
            if self.sensors[sid].vehicle_id is not None:
                self.remove_sensor(sid)
        for sid in self._next_due:
            self._next_due[sid] = None
            self.trackers[sid] = MultiObjectTracker(sid, self.tracker_config)
        self.tracking_eval.clear()
        self.latest.clear()
        self.history.clear()

    def _sync_emergency_mounts(self, engine):
        if not self.emergency_mounts:
            return
        present = {v.id for v in engine.vehicles
                   if getattr(v, "type", None) == "emergency"}
        for sid, s in list(self.sensors.items()):
            if s.vehicle_id is not None and s.vehicle_id not in present:
                self.remove_sensor(sid)
        for vid in present:
            sid = f"lidar_{vid}"
            if sid not in self.sensors:
                self.add_sensor(SimulatedLidar(
                    sid, LidarConfig.vehicle_roof(), vehicle_id=vid,
                    seed=self.seed))

    def due_sensors(self, now):
        due = []
        for sid, sensor in self.sensors.items():
            nxt = self._next_due[sid]
            if nxt is None or now + 1e-9 >= nxt:
                due.append(sensor)
        return due

    def associator(self, engine=None):
        if self._associator is None and engine is not None:
            self._associator = MapAssociator(engine.road_network)
        return self._associator

    def step(self, engine):
        """Sweep every sensor that is due. Returns the new frames."""
        self._sync_emergency_mounts(engine)
        self.associator(engine)
        now = float(engine.time)
        due = self.due_sensors(now)
        if not due:
            return []
        t0 = time.perf_counter()
        snapshot = SceneSnapshot.from_engine(engine, buildings=self.buildings)
        snap_ms = (time.perf_counter() - t0) * 1000.0
        self.timing_totals_ms["snapshot"] += snap_ms
        weather = getattr(engine, "weather", None)
        frames = []
        for sensor in due:
            period = 1.0 / sensor.config.rate_hz
            nxt = self._next_due[sensor.sensor_id]
            nxt = now if nxt is None else nxt
            while nxt <= now + 1e-9:
                nxt += period
            self._next_due[sensor.sensor_id] = nxt
            frame = self.process(sensor, snapshot, weather, snap_ms)
            if frame is not None:
                frames.append(frame)
        return frames

    def process(self, sensor, snapshot, weather=None, snapshot_ms=0.0):
        scan = sensor.scan(snapshot, weather=weather)
        if scan is None:
            return None
        self.timing_totals_ms["scan"] += scan.stats["scan_ms"]
        detections, report = detect(
            scan.cloud, scan.origin, scan.mount_height_m,
            sensor_id=sensor.sensor_id, timestamp=scan.time, tick=scan.tick,
            config=self.detector_config,
            rng=self._detector_rngs[sensor.sensor_id],
            elevation_step_rad=sensor.elevation_step_rad,
            azimuth_step_rad=sensor.azimuth_step_rad,
            background=self.backgrounds.get(sensor.sensor_id))
        self.timing_totals_ms["detect"] += report["detect_ms"]
        frame = PerceptionFrame(
            sensor.describe(), scan.tick, scan.time, scan.origin,
            scan.summary(), detections, report,
            {"snapshot": round(snapshot_ms, 3),
             "scan": scan.stats["scan_ms"],
             "detect": report["detect_ms"]},
            cloud=scan.cloud)
        t0 = time.perf_counter()
        tracker = self.trackers[sensor.sensor_id]
        tracker.update(detections, scan.time)
        confirmed = tracker.confirmed_tracks()
        t1 = time.perf_counter()
        assoc = self._associator
        if assoc is not None:
            for trk in confirmed:
                x, z = trk.position
                if trk.cls == VEHICLE:
                    trk.association = assoc.associate_vehicle(
                        x, z, trk.heading,
                        moving=trk.speed >= self.tracker_config.moving_speed_mps)
                elif trk.cls == PEDESTRIAN:
                    trk.association = assoc.associate_pedestrian(
                        x, z, trk.velocity)
            frame.queues = MapAssociator.queues(
                [t for t in confirmed if t.cls == VEHICLE])
        t2 = time.perf_counter()
        frame.tracks = confirmed
        frame.tentative_tracks = len(tracker.tracks) - len(confirmed)
        frame.tracker_stats = dict(tracker.stats)
        frame.timings_ms["track"] = round((t1 - t0) * 1e3, 3)
        frame.timings_ms["associate"] = round((t2 - t1) * 1e3, 3)
        self.timing_totals_ms["track"] = self.timing_totals_ms.get(
            "track", 0.0) + (t1 - t0) * 1e3
        self.timing_totals_ms["associate"] = self.timing_totals_ms.get(
            "associate", 0.0) + (t2 - t1) * 1e3
        if self.evaluate:
            t0 = time.perf_counter()
            frame.evaluation = evaluate_scan(scan, detections)
            ev = self.tracking_eval.setdefault(sensor.sensor_id,
                                               TrackingEvaluator())
            ev.update(scan.time, tracker.tracks,
                      frame.evaluation["detection_truth"],
                      scan.truth["objects"])
            if self._associator is not None:
                if sensor.sensor_id not in self.prediction_eval:
                    from src.ai.predictor import Predictor
                    self.prediction_eval[sensor.sensor_id] = PredictionEvaluator(
                        Predictor(self._associator.rn))
                self.prediction_eval[sensor.sensor_id].update(
                    scan.time, tracker.tracks,
                    frame.evaluation["detection_truth"], scan.truth["objects"])
            self.timing_totals_ms["evaluate"] += (time.perf_counter() - t0) * 1e3
        self.latest[sensor.sensor_id] = frame
        self.history.append(frame)
        self.sweeps += 1
        return frame

    def status(self):
        return {
            "sensor_kind": "simulated_lidar",
            "fidelity": ("SIMULATED LiDAR: rays cast against simulation "
                         "ground truth; detection works from points only"),
            "sensors": [s.describe() for s in self.sensors.values()],
            "sweeps": self.sweeps,
            "timing_totals_ms": {k: round(v, 2)
                                 for k, v in self.timing_totals_ms.items()},
            "latest": {sid: {"tick": f.tick, "time": round(f.time, 3),
                             "points": f.scan_stats.get("points"),
                             "detections": len(f.detections)}
                       for sid, f in self.latest.items()},
        }
