"""
The sensor interface every model implements.

A sensor is a function from (observer pose, world state, conditions) to a
`SensorReading`: a list of `Detection`s plus the metadata needed to judge
them. The metadata is not decoration — a detection without its range,
confidence and the conditions it was made in cannot be reasoned about, and
a perception layer that hands the planner bare positions is exactly how an
uncertainty study becomes meaningless.
"""

import math
import random
from abc import ABC, abstractmethod


class SensorSpec:
    """
    One sensor's static capabilities.

    Attributes:
        sensor_type: "lidar" | "camera" | "radar" | "gps" | "imu" |
            "ultrasonic".
        range_m: nominal detection range in clear conditions.
        fov_deg: horizontal field of view, degrees. 360 for a spinning
            lidar, narrower for a camera or radar.
        update_rate_hz: how often the sensor produces a reading.
        position_noise_m: 1-sigma position error on a detection.
        weather_sensitivity: 0..1, how much of the weather's perception
            penalty this sensor takes. A lidar and a camera take nearly all
            of it; a radar takes little; GPS and IMU take none.
        detects: which object classes this sensor can report at all.
        false_negative_rate: baseline probability a detectable object is
            missed, before weather.
    """

    __slots__ = ("sensor_type", "range_m", "fov_deg", "update_rate_hz",
                 "position_noise_m", "weather_sensitivity", "detects",
                 "false_negative_rate", "notes")

    def __init__(self, sensor_type, range_m, fov_deg, update_rate_hz,
                 position_noise_m, weather_sensitivity, detects,
                 false_negative_rate=0.0, notes=()):
        self.sensor_type = sensor_type
        self.range_m = range_m
        self.fov_deg = fov_deg
        self.update_rate_hz = update_rate_hz
        self.position_noise_m = position_noise_m
        self.weather_sensitivity = weather_sensitivity
        self.detects = frozenset(detects)
        self.false_negative_rate = false_negative_rate
        self.notes = tuple(notes)

    def to_dict(self):
        return {
            "sensor_type":          self.sensor_type,
            "range_m":              self.range_m,
            "fov_deg":              self.fov_deg,
            "update_rate_hz":       self.update_rate_hz,
            "position_noise_m":     self.position_noise_m,
            "weather_sensitivity":  self.weather_sensitivity,
            "detects":              sorted(self.detects),
            "false_negative_rate":  self.false_negative_rate,
            "notes":                list(self.notes),
        }


class Detection:
    """
    One object a sensor reports, as the sensor reports it.

    `position` carries the sensor's noise, so it is NOT the object's true
    position; `true_position` is kept alongside precisely so a study can
    measure the error rather than assume it. Anything consuming detections
    as perception must use `position`.
    """

    __slots__ = ("object_id", "object_class", "position", "true_position",
                 "range_m", "bearing_rad", "confidence", "sensor_type",
                 "speed_mps")

    def __init__(self, object_id, object_class, position, true_position,
                 range_m, bearing_rad, confidence, sensor_type,
                 speed_mps=None):
        self.object_id = object_id
        self.object_class = object_class
        self.position = position
        self.true_position = true_position
        self.range_m = range_m
        self.bearing_rad = bearing_rad
        self.confidence = confidence
        self.sensor_type = sensor_type
        self.speed_mps = speed_mps

    @property
    def position_error_m(self):
        return math.dist(self.position, self.true_position)

    def to_dict(self):
        return {
            "object_id":     self.object_id,
            "object_class":  self.object_class,
            "position":      [round(v, 3) for v in self.position],
            "range_m":       round(self.range_m, 2),
            "bearing_deg":   round(math.degrees(self.bearing_rad), 1),
            "confidence":    round(self.confidence, 3),
            "sensor_type":   self.sensor_type,
            "speed_mps":     (round(self.speed_mps, 2)
                              if self.speed_mps is not None else None),
            "position_error_m": round(self.position_error_m, 3),
        }

    def __repr__(self):
        return (f"Detection({self.object_class} {self.object_id} @ "
                f"{self.range_m:.1f} m, conf {self.confidence:.2f})")


class SensorReading:
    """One sensor's output for one observation, with its full context."""

    __slots__ = ("sensor_id", "sensor_type", "time", "observer_id",
                 "detections", "effective_range_m", "weather",
                 "objects_in_range", "missed", "model", "ego")

    # Every reading carries this. A consumer that treats a detection as
    # ground truth is then doing so against an explicit label.
    MODEL_DESCRIPTION = (
        "geometric visibility model with stated noise and dropout; "
        "not a physical sensor simulation")

    def __init__(self, sensor_id, sensor_type, time, observer_id, detections,
                 effective_range_m, weather, objects_in_range, missed):
        self.sensor_id = sensor_id
        self.sensor_type = sensor_type
        self.time = time
        self.observer_id = observer_id
        self.detections = detections
        self.effective_range_m = effective_range_m
        self.weather = weather
        self.objects_in_range = objects_in_range
        self.missed = missed
        self.model = self.MODEL_DESCRIPTION
        # Ego state, for sensors that measure the observer rather than the
        # world (GPS, IMU). None for object-detecting sensors, so a
        # consumer can tell "this sensor does not measure ego" from
        # "this sensor measured ego as zero".
        self.ego: dict | None = None

    @property
    def detection_rate(self):
        """Fraction of in-range detectable objects actually reported."""
        if not self.objects_in_range:
            return None
        return len(self.detections) / self.objects_in_range

    @property
    def mean_position_error_m(self):
        if not self.detections:
            return None
        return sum(d.position_error_m for d in self.detections) / len(self.detections)

    def to_dict(self, include_detections=True):
        payload = {
            "sensor_id":         self.sensor_id,
            "sensor_type":       self.sensor_type,
            "time":              round(self.time, 3),
            "observer_id":       self.observer_id,
            "effective_range_m": round(self.effective_range_m, 2),
            "weather":           self.weather,
            "objects_in_range":  self.objects_in_range,
            "detected":          len(self.detections),
            "missed":            self.missed,
            "detection_rate":    (round(self.detection_rate, 4)
                                  if self.detection_rate is not None else None),
            "mean_position_error_m": (
                round(self.mean_position_error_m, 3)
                if self.mean_position_error_m is not None else None),
            "model":             self.model,
        }
        if self.ego is not None:
            payload["ego"] = self.ego
        if include_detections:
            payload["detections"] = [d.to_dict() for d in self.detections]
        return payload


class Sensor(ABC):
    """
    Base class. Subclasses implement `sense`; everything else — range
    scaling by weather, field-of-view testing, noise, confidence — is
    shared here so every sensor degrades the same way and the differences
    between them live entirely in their `SensorSpec`.
    """

    def __init__(self, sensor_id, spec, rng=None):
        self.sensor_id = sensor_id
        self.spec = spec
        self.rng = rng or random.Random(0)

    # ── shared behaviour ────────────────────────────────────────────────

    def effective_range_m(self, weather=None):
        """
        Nominal range reduced by weather, in proportion to this sensor's
        own sensitivity. A radar (sensitivity 0.15) keeps nearly all its
        range in fog; a camera (0.95) loses nearly all of the penalty.
        """
        if weather is None or getattr(weather, "is_clear", True):
            return self.spec.range_m
        penalty = 1.0 - weather.perception_range_factor
        return self.spec.range_m * (1.0 - penalty * self.spec.weather_sensitivity)

    def confidence_for(self, range_m, weather=None):
        """
        Confidence in a detection: falls with range across this sensor's
        own reach, and with the weather's perception confidence scaled by
        this sensor's sensitivity.
        """
        reach = self.effective_range_m(weather)
        if reach <= 0:
            return 0.0
        near = max(0.0, 1.0 - (range_m / reach) ** 2)
        confidence = 0.35 + 0.65 * near
        if weather is not None and not getattr(weather, "is_clear", True):
            penalty = 1.0 - weather.perception_confidence
            confidence *= (1.0 - penalty * self.spec.weather_sensitivity)
        return max(0.0, min(1.0, confidence))

    def in_field_of_view(self, bearing_rad, heading_rad):
        """Is `bearing_rad` inside this sensor's FOV about `heading_rad`?"""
        if self.spec.fov_deg >= 360.0:
            return True
        half = math.radians(self.spec.fov_deg) / 2.0
        delta = (bearing_rad - heading_rad + math.pi) % (2 * math.pi) - math.pi
        return abs(delta) <= half

    def miss_probability(self, weather=None):
        """Chance a detectable, in-range, in-FOV object is not reported."""
        base = self.spec.false_negative_rate
        if weather is None or getattr(weather, "is_clear", True):
            return base
        penalty = 1.0 - weather.perception_confidence
        return min(0.95, base + penalty * self.spec.weather_sensitivity * 0.5)

    def noisy_position(self, position):
        sigma = self.spec.position_noise_m
        if sigma <= 0:
            return (float(position[0]), float(position[1]))
        return (float(position[0]) + self.rng.gauss(0.0, sigma),
                float(position[1]) + self.rng.gauss(0.0, sigma))

    def describe(self):
        return {
            "sensor_id": self.sensor_id,
            "fidelity":  SensorReading.MODEL_DESCRIPTION,
            **self.spec.to_dict(),
        }

    # ── subclass contract ───────────────────────────────────────────────

    @abstractmethod
    def sense(self, observer, world, weather=None, time=0.0):
        """
        Produce one SensorReading.

        Args:
            observer: dict with at least `id`, `position` (x, y) and
                `heading_rad`.
            world: dict with `objects`: a list of dicts carrying `id`,
                `class`, `position` and optionally `speed_mps`.
            weather: a WeatherModel, or None for clear.
            time: simulation time to stamp the reading with.
        """

    def __repr__(self):
        return f"{type(self).__name__}({self.sensor_id})"
