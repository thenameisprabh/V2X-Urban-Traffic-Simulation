"""
Sensor abstraction.

What this is
------------
A clean interface over "what can this vehicle perceive from where it is,
under these conditions" — range, field of view, occlusion-free geometry,
weather-scaled reach, and per-detection noise and confidence.

What this is NOT
----------------
A physical sensor simulation. There is no ray tracing, no radar cross
section, no rolling shutter, no multipath, no GNSS constellation geometry.
Every sensor here reads the simulation's own ground truth and then
*degrades* it — clips it to a range and a field of view, adds noise with a
stated distribution, drops detections with a stated probability, and
attaches a confidence. That is a perception-uncertainty model, and it is
labelled as one everywhere it is reported (`SensorReading.model` and
`Sensor.describe()["fidelity"]`).

Why that is the right level here: the research questions this platform
exists to answer are about what traffic does when perception is imperfect,
not about how a particular lidar behaves. Modelling the uncertainty
honestly answers the first; faking the physics would answer neither while
looking like it answered both.

The one place real sensor *data* is processed rather than modelled is
`src/lidar/`, which ingests actual point clouds.
"""

from .sensor import (Detection, Sensor, SensorReading,            # noqa: F401
                     SensorSpec)
from .models import (CameraSensor, GpsSensor, ImuSensor,          # noqa: F401
                     LidarSensor, RadarSensor, UltrasonicSensor,
                     SENSOR_TYPES, build_sensor)
from .manager import SensorManager, SensorSuite                   # noqa: F401

__all__ = [
    "Detection", "Sensor", "SensorReading", "SensorSpec",
    "CameraSensor", "GpsSensor", "ImuSensor", "LidarSensor",
    "RadarSensor", "UltrasonicSensor", "SENSOR_TYPES", "build_sensor",
    "SensorManager", "SensorSuite",
]
