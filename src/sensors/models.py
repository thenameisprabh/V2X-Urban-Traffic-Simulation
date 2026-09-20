"""
Concrete sensor models.

Each one is a `SensorSpec` plus, where it needs it, a small amount of
type-specific behaviour. The numbers come from the published capability
ranges of automotive sensors in common use; they are stated as nominal
specifications, not as measurements, and `SensorSpec.notes` carries the
caveat for each.

The differences that matter for a traffic-safety study are captured:

  lidar       long range, full 360 degrees, precise, badly hurt by fog and
              heavy precipitation
  camera      long range but narrow, classifies well, hurt worst of all by
              weather and needs light
  radar       shorter and coarser laterally, measures speed directly, and
              barely notices weather — which is why it is the fallback
  ultrasonic  metres only; a parking and creep sensor, not a traffic one
  gps         no object detection at all; an ego-position sensor with
              metre-level error that degrades in urban canyons
  imu         no object detection; ego motion, drifts without correction
"""

import math

from .sensor import Detection, Sensor, SensorReading, SensorSpec


DETECTABLE_TRAFFIC = ("vehicle", "emergency", "bus", "truck", "car",
                      "pedestrian", "cyclist")


class _ObjectDetectingSensor(Sensor):
    """
    Shared implementation for the sensors that report other road users.

    The visibility test is geometric: in range, in field of view, in the
    set of classes this sensor can report. There is no occlusion model —
    a pedestrian behind a bus is still seen — and that is a stated
    limitation, because adding a half-credible occlusion test would change
    results without being defensible.
    """

    OCCLUSION_NOTE = ("no occlusion model: an object behind another is "
                      "still detected")

    def sense(self, observer, world, weather=None, time=0.0):
        origin = observer["position"]
        heading = observer.get("heading_rad", 0.0)
        observer_id = observer.get("id")
        reach = self.effective_range_m(weather)

        detections = []
        in_range = 0
        missed = 0
        for obj in world.get("objects", ()):
            if obj.get("id") == observer_id:
                continue
            object_class = obj.get("class")
            if object_class not in self.spec.detects:
                continue
            position = obj["position"]
            dx = position[0] - origin[0]
            dy = position[1] - origin[1]
            range_m = math.hypot(dx, dy)
            if range_m > reach:
                continue
            bearing = math.atan2(dy, dx)
            if not self.in_field_of_view(bearing, heading):
                continue

            in_range += 1
            if self.rng.random() < self.miss_probability(weather):
                missed += 1
                continue

            detections.append(Detection(
                object_id=obj.get("id"),
                object_class=object_class,
                position=self.noisy_position(position),
                true_position=(float(position[0]), float(position[1])),
                range_m=range_m,
                bearing_rad=bearing,
                confidence=self.confidence_for(range_m, weather),
                sensor_type=self.spec.sensor_type,
                speed_mps=self._reported_speed(obj),
            ))

        return SensorReading(
            sensor_id=self.sensor_id,
            sensor_type=self.spec.sensor_type,
            time=time,
            observer_id=observer_id,
            detections=detections,
            effective_range_m=reach,
            weather=(weather.condition.value
                     if weather is not None else "clear"),
            objects_in_range=in_range,
            missed=missed,
        )

    def _reported_speed(self, obj):
        """Most sensors do not measure speed directly; radar overrides."""
        return None


class LidarSensor(_ObjectDetectingSensor):
    """
    Spinning lidar: 360 degrees, long range, centimetre-class geometry.

    Weather sensitivity is high and deliberately so — water droplets and
    fog scatter the beam, which is the effect that makes an all-lidar
    perception stack fragile and is the reason this platform models
    weather at all.
    """

    def __init__(self, sensor_id="lidar_0", rng=None, range_m=120.0):
        super().__init__(sensor_id, SensorSpec(
            sensor_type="lidar", range_m=range_m, fov_deg=360.0,
            update_rate_hz=10.0, position_noise_m=0.05,
            weather_sensitivity=0.85, detects=DETECTABLE_TRAFFIC,
            false_negative_rate=0.01,
            notes=("range and noise are nominal for a 64-beam automotive "
                   "lidar; not measured",
                   self.OCCLUSION_NOTE,
                   "real point-cloud processing lives in src/lidar/, which "
                   "ingests actual scans rather than modelling one"),
        ), rng=rng)


class CameraSensor(_ObjectDetectingSensor):
    """
    Forward camera: narrow, long, excellent at classification, worst
    affected by weather and unusable without light.
    """

    def __init__(self, sensor_id="camera_0", rng=None, range_m=150.0,
                 fov_deg=60.0):
        super().__init__(sensor_id, SensorSpec(
            sensor_type="camera", range_m=range_m, fov_deg=fov_deg,
            update_rate_hz=30.0, position_noise_m=0.6,
            weather_sensitivity=0.95, detects=DETECTABLE_TRAFFIC,
            false_negative_rate=0.03,
            notes=("monocular range estimation is poor, which is why the "
                   "position noise is an order of magnitude above lidar's",
                   "no illumination model: darkness is not simulated",
                   self.OCCLUSION_NOTE),
        ), rng=rng)


class RadarSensor(_ObjectDetectingSensor):
    """
    Forward radar: measures range rate directly, is nearly weather-proof,
    and is poor laterally. The sensor that still works in the fog.
    """

    def __init__(self, sensor_id="radar_0", rng=None, range_m=200.0,
                 fov_deg=20.0):
        super().__init__(sensor_id, SensorSpec(
            sensor_type="radar", range_m=range_m, fov_deg=fov_deg,
            update_rate_hz=20.0, position_noise_m=0.9,
            weather_sensitivity=0.15, detects=("vehicle", "emergency", "bus",
                                               "truck", "car", "pedestrian"),
            false_negative_rate=0.05,
            notes=("lateral resolution is poor: position noise is high "
                   "while range rate is good",
                   "pedestrians return weakly, which is why the baseline "
                   "false-negative rate is higher than lidar's",
                   self.OCCLUSION_NOTE),
        ), rng=rng)

    def _reported_speed(self, obj):
        """Radar measures closing speed directly, so it reports one."""
        speed = obj.get("speed_mps")
        if speed is None:
            return None
        return speed + self.rng.gauss(0.0, 0.15)


class UltrasonicSensor(_ObjectDetectingSensor):
    """Parking/creep sensor: a few metres, wide, cheap, weather-indifferent."""

    def __init__(self, sensor_id="ultrasonic_0", rng=None, range_m=5.0):
        super().__init__(sensor_id, SensorSpec(
            sensor_type="ultrasonic", range_m=range_m, fov_deg=120.0,
            update_rate_hz=15.0, position_noise_m=0.05,
            weather_sensitivity=0.10, detects=DETECTABLE_TRAFFIC,
            false_negative_rate=0.02,
            notes=("a manoeuvring aid, not a traffic sensor: at 5 m it "
                   "cannot contribute to any gap or yield decision",
                   self.OCCLUSION_NOTE),
        ), rng=rng)


class GpsSensor(Sensor):
    """
    Ego position only. Reports no objects at all — a GPS that returned
    other road users would be a fiction.

    Urban error is modelled as a single noise term. Real multipath in a
    street canyon is correlated, biased and worse than Gaussian; that is
    recorded as a limitation rather than approximated.
    """

    def __init__(self, sensor_id="gps_0", rng=None, position_noise_m=2.5):
        super().__init__(sensor_id, SensorSpec(
            sensor_type="gps", range_m=0.0, fov_deg=0.0, update_rate_hz=10.0,
            position_noise_m=position_noise_m, weather_sensitivity=0.0,
            detects=(), false_negative_rate=0.0,
            notes=("ego position only; detects no objects",
                   "urban multipath is correlated and biased in reality; "
                   "this models it as independent Gaussian noise",
                   "no constellation geometry, no HDOP"),
        ), rng=rng)

    def sense(self, observer, world, weather=None, time=0.0):
        reading = SensorReading(
            sensor_id=self.sensor_id, sensor_type="gps", time=time,
            observer_id=observer.get("id"), detections=[],
            effective_range_m=0.0,
            weather=(weather.condition.value if weather is not None else "clear"),
            objects_in_range=0, missed=0)
        true_position = observer["position"]
        reported = self.noisy_position(true_position)
        reading.ego = {
            "true_position":   [float(v) for v in true_position],
            "reported_position": [round(v, 3) for v in reported],
            "error_m":         round(math.dist(reported, true_position), 3),
            "noise_sigma_m":   self.spec.position_noise_m,
        }
        return reading


class ImuSensor(Sensor):
    """
    Ego motion: longitudinal acceleration and yaw rate, with noise and a
    slowly growing bias. Detects nothing.
    """

    def __init__(self, sensor_id="imu_0", rng=None, accel_noise=0.05,
                 yaw_rate_noise=0.01, bias_drift_per_s=0.0005):
        super().__init__(sensor_id, SensorSpec(
            sensor_type="imu", range_m=0.0, fov_deg=0.0, update_rate_hz=100.0,
            position_noise_m=0.0, weather_sensitivity=0.0, detects=(),
            false_negative_rate=0.0,
            notes=("ego motion only; detects no objects",
                   "bias grows linearly with time and is never corrected "
                   "here; a real system fuses it with GPS"),
        ), rng=rng)
        self.accel_noise = accel_noise
        self.yaw_rate_noise = yaw_rate_noise
        self.bias_drift_per_s = bias_drift_per_s

    def sense(self, observer, world, weather=None, time=0.0):
        bias = self.bias_drift_per_s * time
        reading = SensorReading(
            sensor_id=self.sensor_id, sensor_type="imu", time=time,
            observer_id=observer.get("id"), detections=[],
            effective_range_m=0.0,
            weather=(weather.condition.value if weather is not None else "clear"),
            objects_in_range=0, missed=0)
        true_accel = float(observer.get("acceleration_mps2", 0.0))
        true_yaw_rate = float(observer.get("yaw_rate_rads", 0.0))
        reading.ego = {
            "true_acceleration_mps2": true_accel,
            "reported_acceleration_mps2": round(
                true_accel + bias + self.rng.gauss(0.0, self.accel_noise), 4),
            "true_yaw_rate_rads": true_yaw_rate,
            "reported_yaw_rate_rads": round(
                true_yaw_rate + self.rng.gauss(0.0, self.yaw_rate_noise), 5),
            "bias_mps2": round(bias, 5),
        }
        return reading


SENSOR_TYPES = {
    "lidar":      LidarSensor,
    "camera":     CameraSensor,
    "radar":      RadarSensor,
    "ultrasonic": UltrasonicSensor,
    "gps":        GpsSensor,
    "imu":        ImuSensor,
}


def build_sensor(sensor_type, sensor_id=None, rng=None, **kwargs):
    """Construct a sensor by name. Raises for an unknown type."""
    key = str(sensor_type).lower()
    if key not in SENSOR_TYPES:
        raise ValueError(
            f"unknown sensor type {sensor_type!r}; known: "
            f"{', '.join(sorted(SENSOR_TYPES))}")
    cls = SENSOR_TYPES[key]
    if sensor_id is None:
        sensor_id = f"{key}_0"
    return cls(sensor_id=sensor_id, rng=rng, **kwargs)
