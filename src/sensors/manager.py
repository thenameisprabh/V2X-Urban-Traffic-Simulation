"""
Sensor suites and the manager that runs them against a live simulation.

`SensorSuite` is one vehicle's set of sensors. `SensorManager` owns the
suites, builds the world view each one is evaluated against, and fuses
their detections into a single per-observer picture.

Fusion here is association by object id, not by track. That is honest and
it is a limitation: a real fusion stack associates by predicted position
because it does not know the ids, and its association errors are a
significant part of why perception fails. This one cannot make an
association error, so any study using it is studying *range, weather and
noise* effects, not fusion robustness. `fuse()` says so in its report.
"""

import math
import random

from .models import build_sensor


DEFAULT_SUITE = ("lidar", "camera", "radar", "gps", "imu")


class SensorSuite:
    """The sensors carried by one observer."""

    def __init__(self, observer_id, sensors=None, rng=None):
        self.observer_id = observer_id
        self.rng = rng or random.Random(0)
        self.sensors = list(sensors or [])

    @classmethod
    def standard(cls, observer_id, types=DEFAULT_SUITE, seed=0):
        rng = random.Random(seed)
        sensors = [build_sensor(name, sensor_id=f"{observer_id}:{name}",
                                rng=random.Random(rng.randrange(1 << 30)))
                   for name in types]
        return cls(observer_id, sensors, rng=rng)

    def sense(self, observer, world, weather=None, time=0.0):
        return [sensor.sense(observer, world, weather=weather, time=time)
                for sensor in self.sensors]

    def describe(self):
        return {"observer_id": self.observer_id,
                "sensors": [sensor.describe() for sensor in self.sensors]}


class SensorManager:
    """
    Runs sensor suites against a simulation and reports what they saw.

    Read-only with respect to the simulation: it reads vehicle and
    pedestrian poses and returns readings. Nothing in the traffic model
    consumes its output, so attaching it cannot change the traffic — which
    is the same discipline the safety detectors follow, and for the same
    reason.
    """

    def __init__(self, engine=None, seed=0):
        self.engine = engine
        self.seed = seed
        self.suites = {}
        self._rng = random.Random(seed)
        self.readings_taken = 0

    # ── suites ──────────────────────────────────────────────────────────

    def attach(self, observer_id, types=DEFAULT_SUITE):
        suite = SensorSuite.standard(observer_id, types,
                                     seed=self._rng.randrange(1 << 30))
        self.suites[observer_id] = suite
        return suite

    def detach(self, observer_id):
        return self.suites.pop(observer_id, None)

    def describe(self):
        return {
            "suites":       len(self.suites),
            "observers":    sorted(self.suites),
            "sensor_types": sorted({sensor.spec.sensor_type
                                    for suite in self.suites.values()
                                    for sensor in suite.sensors}),
            "readings_taken": self.readings_taken,
            "detail":       [suite.describe() for suite in self.suites.values()],
        }

    # ── world view ──────────────────────────────────────────────────────

    def world_from_engine(self, engine=None):
        """
        Build the object list the sensors are evaluated against, from live
        engine state. Uses the engine's own pose resolution, so a sensor's
        "truth" is exactly where the simulation says things are.
        """
        engine = engine or self.engine
        if engine is None:
            return {"objects": []}

        objects = []
        for vehicle in engine.vehicles:
            pose = engine._resolve_vehicle_pose(vehicle)
            position, _heading = pose if isinstance(pose, tuple) else (pose, 0.0)
            if position is None:
                continue
            vehicle_type = getattr(vehicle, "type", "car")
            objects.append({
                "id":        vehicle.id,
                "class":     vehicle_type,
                "position":  [float(position[0]), float(position[1])],
                "speed_mps": engine._vehicle_speed_mps(vehicle),
            })
        for pedestrian in engine.pedestrians:
            resolved = engine._pedestrian_world_pos(pedestrian)
            position = resolved[0] if isinstance(resolved, tuple) else resolved
            if position is None:
                continue
            objects.append({
                "id":       pedestrian.id,
                "class":    "pedestrian",
                "position": [float(position[0]), float(position[1])],
            })
        return {"objects": objects}

    def observer_from_engine(self, vehicle, engine=None):
        engine = engine or self.engine
        if engine is None:
            return None
        pose = engine._resolve_vehicle_pose(vehicle)
        position, heading = pose if isinstance(pose, tuple) else (pose, 0.0)
        if position is None:
            return None
        return {
            "id":              vehicle.id,
            "position":        [float(position[0]), float(position[1])],
            "heading_rad":     float(heading or 0.0),
            "acceleration_mps2": float(getattr(vehicle, "acceleration", 0.0)),
            "yaw_rate_rads":   0.0,
        }

    # ── sensing ─────────────────────────────────────────────────────────

    def sense_all(self, engine=None, weather=None):
        """
        Take one reading from every attached suite.

        Returns {observer_id: [SensorReading, ...]}. Observers with no
        resolvable pose are skipped rather than sensed from a guess.
        """
        engine = engine or self.engine
        if engine is None:
            return {}
        weather = weather if weather is not None else getattr(
            engine, "weather", None)
        world = self.world_from_engine(engine)
        by_id = {vehicle.id: vehicle for vehicle in engine.vehicles}

        readings = {}
        for observer_id, suite in self.suites.items():
            vehicle = by_id.get(observer_id)
            if vehicle is None:
                continue
            observer = self.observer_from_engine(vehicle, engine)
            if observer is None:
                continue
            readings[observer_id] = suite.sense(
                observer, world, weather=weather, time=engine.time)
            self.readings_taken += 1
        return readings

    # ── fusion ──────────────────────────────────────────────────────────

    @staticmethod
    def fuse(readings):
        """
        Combine one observer's readings into a single object picture.

        Per object: the detection with the highest confidence wins for
        position, confidence is combined as 1 - prod(1 - c) (independent
        evidence), and every contributing sensor is named so a fused track
        can be traced back.
        """
        fused = {}
        for reading in readings:
            for detection in reading.detections:
                entry = fused.setdefault(detection.object_id, {
                    "object_id":    detection.object_id,
                    "object_class": detection.object_class,
                    "position":     detection.position,
                    "true_position": detection.true_position,
                    "best_confidence": 0.0,
                    "sensors":      [],
                    "_miss_product": 1.0,
                })
                entry["sensors"].append(detection.sensor_type)
                entry["_miss_product"] *= (1.0 - detection.confidence)
                if detection.confidence > entry["best_confidence"]:
                    entry["best_confidence"] = detection.confidence
                    entry["position"] = detection.position
                    entry["object_class"] = detection.object_class

        objects = []
        for entry in fused.values():
            confidence = 1.0 - entry.pop("_miss_product")
            entry["confidence"] = round(min(1.0, confidence), 4)
            entry["best_confidence"] = round(entry["best_confidence"], 4)
            entry["position_error_m"] = round(
                math.dist(entry["position"], entry["true_position"]), 3)
            entry["position"] = [round(v, 3) for v in entry["position"]]
            entry["true_position"] = [round(v, 3)
                                      for v in entry["true_position"]]
            entry["sensors"] = sorted(set(entry["sensors"]))
            objects.append(entry)
        objects.sort(key=lambda entry: entry["object_id"])

        detectable = max((r.objects_in_range for r in readings), default=0)
        return {
            "objects":        objects,
            "object_count":   len(objects),
            "detectable_in_range": detectable,
            "recall":         (round(len(objects) / detectable, 4)
                               if detectable else None),
            "mean_position_error_m": (
                round(sum(o["position_error_m"] for o in objects) / len(objects), 3)
                if objects else None),
            "sensors_used":   sorted({r.sensor_type for r in readings}),
            "association":    "by object id (ground-truth association). A "
                              "real fusion stack associates by predicted "
                              "position and can associate wrongly; this "
                              "cannot, so results here isolate range, "
                              "weather and noise effects, not fusion "
                              "robustness.",
        }

    def summary(self, readings):
        """A compact, machine-readable view of one sense_all() result."""
        per_observer = {}
        for observer_id, observer_readings in readings.items():
            fused = self.fuse(observer_readings)
            per_observer[observer_id] = {
                "fused":    {k: v for k, v in fused.items() if k != "objects"},
                "sensors":  [r.to_dict(include_detections=False)
                             for r in observer_readings],
            }
        return {
            "observers":   len(per_observer),
            "per_observer": per_observer,
        }
