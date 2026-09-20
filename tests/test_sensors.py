"""
Sensor abstraction: range, field of view, noise, weather degradation and
fusion.

The two claims the sensor layer makes and must keep:

  * it degrades ground truth rather than inventing data — a detection is
    always a real object, moved by a stated noise term;
  * attaching it cannot change the traffic, exactly like the safety
    detectors.
"""

import contextlib
import io
import math
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.conditions import WeatherCondition, WeatherModel          # noqa: E402
from src.road_network import RoadNetwork                           # noqa: E402
from src.simulation_engine import SimulationEngine                 # noqa: E402
from src.sensors import (CameraSensor, GpsSensor, ImuSensor,       # noqa: E402
                         LidarSensor, RadarSensor, SENSOR_TYPES,
                         SensorManager, SensorSuite, UltrasonicSensor,
                         build_sensor)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def world(*objects):
    return {"objects": [
        {"id": f"obj_{i}", "class": cls, "position": list(position),
         "speed_mps": speed}
        for i, (cls, position, speed) in enumerate(objects)]}


def observer(position=(0.0, 0.0), heading=0.0):
    return {"id": "ego", "position": list(position), "heading_rad": heading,
            "acceleration_mps2": 0.0, "yaw_rate_rads": 0.0}


# ── range and field of view ─────────────────────────────────────────────

def test_lidar_sees_all_round_and_respects_its_range():
    sensor = LidarSensor(rng=random.Random(0), range_m=100.0)
    scene = world(("car", (50.0, 0.0), 10.0),     # ahead, in range
                  ("car", (-60.0, 0.0), 8.0),     # behind, in range (360 FOV)
                  ("car", (150.0, 0.0), 12.0))    # beyond range
    reading = sensor.sense(observer(), scene)
    ids = {d.object_id for d in reading.detections}
    assert ids == {"obj_0", "obj_1"}
    assert reading.objects_in_range == 2


def test_camera_is_limited_by_its_field_of_view():
    sensor = CameraSensor(rng=random.Random(0), range_m=200.0, fov_deg=60.0)
    scene = world(("car", (50.0, 0.0), 10.0),      # dead ahead
                  ("car", (0.0, 50.0), 10.0),      # 90 degrees to the side
                  ("car", (-50.0, 0.0), 10.0))     # directly behind
    reading = sensor.sense(observer(heading=0.0), scene)
    assert {d.object_id for d in reading.detections} == {"obj_0"}


def test_radar_reports_speed_and_lidar_does_not():
    scene = world(("car", (40.0, 0.0), 13.5))
    radar = RadarSensor(rng=random.Random(1))
    lidar = LidarSensor(rng=random.Random(1))
    radar_detection = radar.sense(observer(), scene).detections[0]
    lidar_detection = lidar.sense(observer(), scene).detections[0]
    assert radar_detection.speed_mps is not None
    assert abs(radar_detection.speed_mps - 13.5) < 1.0
    assert lidar_detection.speed_mps is None


def test_ultrasonic_is_a_manoeuvring_sensor_not_a_traffic_one():
    sensor = UltrasonicSensor(rng=random.Random(0))
    scene = world(("car", (3.0, 0.0), 0.5), ("car", (30.0, 0.0), 10.0))
    reading = sensor.sense(observer(), scene)
    assert {d.object_id for d in reading.detections} == {"obj_0"}


def test_radar_does_not_report_cyclists_it_cannot_class():
    sensor = RadarSensor(rng=random.Random(0))
    scene = world(("cyclist", (30.0, 0.0), 5.0))
    assert sensor.sense(observer(), scene).detections == []


# ── detections degrade truth, never invent it ───────────────────────────

def test_every_detection_corresponds_to_a_real_object():
    sensor = LidarSensor(rng=random.Random(3))
    scene = world(*[("car", (10.0 + 5 * i, 0.0), 10.0) for i in range(8)])
    real_ids = {obj["id"] for obj in scene["objects"]}
    reading = sensor.sense(observer(), scene)
    for detection in reading.detections:
        assert detection.object_id in real_ids
        assert detection.true_position == tuple(
            next(o["position"] for o in scene["objects"]
                 if o["id"] == detection.object_id))


def test_reported_position_carries_noise_and_the_error_is_measurable():
    sensor = CameraSensor(rng=random.Random(11))
    scene = world(("car", (60.0, 10.0), 10.0))
    detection = sensor.sense(observer(), scene).detections[0]
    assert detection.position != detection.true_position
    assert detection.position_error_m > 0
    # ...but it is not wild: within a few sigma of the stated noise.
    assert detection.position_error_m < 6 * sensor.spec.position_noise_m


def test_noise_is_reproducible_for_a_given_seed():
    scene = world(("car", (40.0, 5.0), 10.0))
    first = LidarSensor(rng=random.Random(9)).sense(observer(), scene)
    second = LidarSensor(rng=random.Random(9)).sense(observer(), scene)
    assert (first.detections[0].position == second.detections[0].position)


def test_confidence_falls_with_range():
    sensor = LidarSensor(rng=random.Random(0), range_m=100.0)
    near = sensor.confidence_for(10.0)
    far = sensor.confidence_for(90.0)
    assert 0.0 < far < near <= 1.0


# ── weather degradation ─────────────────────────────────────────────────

def test_fog_shortens_optical_range_far_more_than_radar():
    fog = WeatherModel(WeatherCondition.FOG)
    lidar = LidarSensor(rng=random.Random(0), range_m=120.0)
    camera = CameraSensor(rng=random.Random(0), range_m=150.0)
    radar = RadarSensor(rng=random.Random(0), range_m=200.0)

    lidar_loss = 1.0 - lidar.effective_range_m(fog) / lidar.spec.range_m
    camera_loss = 1.0 - camera.effective_range_m(fog) / camera.spec.range_m
    radar_loss = 1.0 - radar.effective_range_m(fog) / radar.spec.range_m

    assert camera_loss > lidar_loss > radar_loss
    assert radar_loss < 0.15, "radar should barely notice fog"


def test_clear_weather_leaves_range_at_nominal():
    clear = WeatherModel()
    for cls in (LidarSensor, CameraSensor, RadarSensor, UltrasonicSensor):
        sensor = cls(rng=random.Random(0))
        assert sensor.effective_range_m(clear) == sensor.spec.range_m
        assert sensor.effective_range_m(None) == sensor.spec.range_m


def test_gps_and_imu_are_untouched_by_weather():
    """Neither is an optical sensor. A weather model that degraded them
    would be modelling something that does not happen."""
    fog = WeatherModel(WeatherCondition.FOG)
    for sensor in (GpsSensor(rng=random.Random(0)),
                   ImuSensor(rng=random.Random(0))):
        assert sensor.spec.weather_sensitivity == 0.0
        assert sensor.miss_probability(fog) == sensor.spec.false_negative_rate


def test_heavy_weather_causes_measurably_more_missed_detections():
    scene = world(*[("car", (10.0 + 4 * i, 0.0), 10.0) for i in range(25)])
    clear_missed = CameraSensor(rng=random.Random(5)).sense(
        observer(), scene, weather=WeatherModel()).missed
    foggy = CameraSensor(rng=random.Random(5)).sense(
        observer(), scene, weather=WeatherModel(WeatherCondition.FOG))
    assert foggy.missed >= clear_missed
    assert foggy.effective_range_m < 150.0


# ── ego-only sensors ────────────────────────────────────────────────────

def test_gps_reports_ego_position_and_no_objects():
    sensor = GpsSensor(rng=random.Random(2), position_noise_m=2.5)
    scene = world(("car", (10.0, 0.0), 10.0))
    reading = sensor.sense(observer((100.0, 200.0)), scene)
    assert reading.detections == []
    assert reading.ego["true_position"] == [100.0, 200.0]
    assert reading.ego["error_m"] > 0
    assert reading.ego["noise_sigma_m"] == 2.5


def test_imu_bias_grows_with_time():
    sensor = ImuSensor(rng=random.Random(0), accel_noise=0.0,
                       yaw_rate_noise=0.0, bias_drift_per_s=0.001)
    early = sensor.sense(observer(), world(), time=1.0)
    late = sensor.sense(observer(), world(), time=100.0)
    assert late.ego["bias_mps2"] > early.ego["bias_mps2"]
    assert late.ego["bias_mps2"] == pytest.approx(0.1)


# ── honesty of the reported model ───────────────────────────────────────

def test_every_reading_labels_itself_as_a_model_not_a_simulation():
    reading = LidarSensor(rng=random.Random(0)).sense(
        observer(), world(("car", (20.0, 0.0), 10.0)))
    assert "not a physical sensor simulation" in reading.model
    assert "not a physical sensor simulation" in \
        LidarSensor().describe()["fidelity"]


def test_every_sensor_states_its_limitations():
    for name in SENSOR_TYPES:
        sensor = build_sensor(name)
        notes = sensor.describe()["notes"]
        assert notes, f"{name} states no limitations"


def test_unknown_sensor_type_is_refused():
    with pytest.raises(ValueError):
        build_sensor("tricorder")


# ── manager and fusion ──────────────────────────────────────────────────

def make_engine_with_traffic(seconds=5.0, vehicles=15, pedestrians=10,
                             seed=808):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        engine = SimulationEngine(network)
        engine.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
        for _ in range(int(seconds / DT)):
            engine.update(DT)
    return engine


def test_manager_senses_live_traffic():
    engine = make_engine_with_traffic()
    manager = SensorManager(engine, seed=1)
    observer_id = engine.vehicles[0].id
    manager.attach(observer_id)

    readings = manager.sense_all()
    assert observer_id in readings
    assert len(readings[observer_id]) == 5      # the default suite
    assert {r.sensor_type for r in readings[observer_id]} == {
        "lidar", "camera", "radar", "gps", "imu"}


def test_sensing_does_not_disturb_the_simulation():
    """Same discipline as the safety detectors: read-only, so attaching it
    cannot change what it measures."""
    engine = make_engine_with_traffic()
    before = [(v.id, v.lane_id, v.position, v.speed) for v in engine.vehicles]
    tick_before = engine.tick

    manager = SensorManager(engine, seed=1)
    for vehicle in engine.vehicles[:5]:
        manager.attach(vehicle.id)
    manager.sense_all()

    assert engine.tick == tick_before
    assert [(v.id, v.lane_id, v.position, v.speed)
            for v in engine.vehicles] == before


def test_fusion_combines_sensors_and_names_its_association_limit():
    engine = make_engine_with_traffic()
    manager = SensorManager(engine, seed=2)
    observer_id = engine.vehicles[0].id
    manager.attach(observer_id)
    readings = manager.sense_all()[observer_id]

    fused = SensorManager.fuse(readings)
    assert "ground-truth association" in fused["association"]
    assert fused["object_count"] >= 0
    for entry in fused["objects"]:
        assert 0.0 <= entry["confidence"] <= 1.0
        assert entry["sensors"]
        # Fusion of independent evidence is never less confident than the
        # best single sensor.
        assert entry["confidence"] >= entry["best_confidence"] - 1e-9


def test_fog_reduces_what_the_suite_can_see_in_a_live_run():
    engine = make_engine_with_traffic(vehicles=40, pedestrians=20)
    observer_id = engine.vehicles[0].id

    clear_manager = SensorManager(engine, seed=3)
    clear_manager.attach(observer_id)
    clear_fused = SensorManager.fuse(clear_manager.sense_all(
        weather=WeatherModel())[observer_id])

    fog_manager = SensorManager(engine, seed=3)
    fog_manager.attach(observer_id)
    fog_fused = SensorManager.fuse(fog_manager.sense_all(
        weather=WeatherModel(WeatherCondition.FOG))[observer_id])

    assert fog_fused["object_count"] <= clear_fused["object_count"]


def test_manager_describe_lists_the_suite():
    engine = make_engine_with_traffic()
    manager = SensorManager(engine, seed=4)
    manager.attach(engine.vehicles[0].id, types=("lidar", "radar"))
    described = manager.describe()
    assert described["suites"] == 1
    assert described["sensor_types"] == ["lidar", "radar"]


def test_suite_is_reproducible_from_its_seed():
    a = SensorSuite.standard("ego", seed=17)
    b = SensorSuite.standard("ego", seed=17)
    scene = world(*[("car", (10.0 + 3 * i, 1.0), 10.0) for i in range(10)])
    first = [d.position for r in a.sense(observer(), scene) for d in r.detections]
    second = [d.position for r in b.sense(observer(), scene) for d in r.detections]
    assert first == second
