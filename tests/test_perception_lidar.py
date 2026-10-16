"""
Phase 2A: simulated LiDAR -> point cloud -> detection.

The sensor is simulated; these tests check that it behaves like a
ray-cast sensor (range, occlusion, noise, dropout, weather), that the
detector works from points alone, and that attaching perception to the
engine cannot change what the engine does.
"""

import contextlib
import io
import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

from src.conditions.weather import WeatherModel
from src.lidar.clustering import cluster_euclidean
from src.lidar.point_cloud import PointCloud
from src.perception import (PEDESTRIAN, STATIC_OBSTACLE, VEHICLE, LidarConfig,
                            PerceptionSystem, SceneSnapshot, SimulatedLidar,
                            aggregate, detect, evaluate_scan,
                            load_building_segments)
from src.perception.detector import cluster_xy
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine

MAP_PATH = Path(__file__).resolve().parents[1] / "data" / "maps" / "keskustori.json"
ORIGIN = (0.0, 0.0)


def car(oid, x, z, heading=0.0, vtype="car"):
    dims = {"car": (4.5, 1.9, 1.5), "bus": (12.0, 2.6, 3.1),
            "emergency": (6.0, 2.2, 2.5)}[vtype]
    return {"id": oid, "type": vtype, "x": x, "z": z, "heading": heading,
            "length": dims[0], "width": dims[1], "height": dims[2]}


def ped(oid, x, z):
    return {"id": oid, "x": x, "z": z, "heading": 0.0}


def sweep(vehicles=(), pedestrians=(), config=None, seed=1, weather=None,
          buildings=None):
    sensor = SimulatedLidar("test", config or LidarConfig(), position=ORIGIN,
                            seed=seed)
    snap = SceneSnapshot(vehicles=vehicles, pedestrians=pedestrians,
                         buildings=buildings)
    scan = sensor.scan(snap, weather=weather)
    dets, report = detect(scan.cloud, scan.origin, scan.mount_height_m,
                          elevation_step_rad=sensor.elevation_step_rad,
                          azimuth_step_rad=sensor.azimuth_step_rad)
    return scan, dets, report


def points_on(scan, oid):
    return int((scan.truth["point_object_ids"] == oid).sum())


# ── sensor ──────────────────────────────────────────────────────────────

def test_empty_scene_returns_only_ground_and_no_detections():
    scan, dets, report = sweep()
    assert scan.stats["points"] > 1000
    assert set(scan.truth["point_kinds"]) == {"ground"}
    assert dets == []
    assert report["ground"]["method"] == "ransac"


def test_occluded_pedestrian_behind_bus_returns_no_points():
    scan, _d, _r = sweep(
        vehicles=[car("bus", 0.0, 12.0, heading=0.0, vtype="bus")],
        pedestrians=[ped("hidden", 0.0, 16.0), ped("visible", 10.0, 0.0)])
    assert points_on(scan, "bus") > 0
    assert points_on(scan, "hidden") == 0
    assert points_on(scan, "visible") > 0


def test_object_beyond_range_returns_no_points():
    scan, dets, _r = sweep(vehicles=[car("far", 75.0, 0.0)],
                           config=LidarConfig(range_m=60.0))
    assert points_on(scan, "far") == 0
    assert dets == []


def test_range_noise_matches_configured_sigma():
    # One channel at -10 degrees: every return is ground at a known slant.
    cfg = LidarConfig(channels=1, elevation_min_deg=-10.0,
                      elevation_max_deg=-10.0, range_noise_sigma_m=0.05,
                      dropout_probability=0.0)
    scan, _d, _r = sweep(config=cfg)
    xyz = scan.cloud.xyz
    slant = np.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2
                    + (xyz[:, 2] - cfg.mount_height_m) ** 2)
    true = cfg.mount_height_m / math.sin(math.radians(10.0))
    err = slant - true
    assert abs(err.mean()) < 0.01
    assert 0.04 < err.std() < 0.06


def test_dropout_rate_matches_configuration():
    cfg = LidarConfig(channels=1, elevation_min_deg=-10.0,
                      elevation_max_deg=-10.0, dropout_probability=0.3)
    scan, _d, _r = sweep(config=cfg)
    n = scan.stats["rays"]
    kept = scan.stats["points"] / n
    sigma = math.sqrt(0.3 * 0.7 / n)
    assert abs(kept - 0.7) < 4 * sigma


def test_weather_shortens_reach_and_raises_dropout():
    clear_scan, _d, _r = sweep(vehicles=[car("c", 40.0, 0.0)])
    fog = WeatherModel()
    fog.set("fog")
    fog_scan, _d, _r = sweep(vehicles=[car("c", 40.0, 0.0)], weather=fog)
    assert fog_scan.stats["effective_range_m"] == pytest.approx(
        60.0 * fog.perception_range_factor)
    assert fog_scan.stats["dropout_probability"] > \
        clear_scan.stats["dropout_probability"]
    if 60.0 * fog.perception_range_factor < 38.0:
        assert points_on(fog_scan, "c") == 0
    assert points_on(clear_scan, "c") > 0


def test_same_seed_same_cloud_different_seed_different_noise():
    scene = dict(vehicles=[car("c", 15.0, 3.0)])
    a, _d, _r = sweep(seed=5, **scene)
    b, _d, _r = sweep(seed=5, **scene)
    c, _d, _r = sweep(seed=6, **scene)
    assert np.array_equal(a.cloud.xyz, b.cloud.xyz)
    assert a.cloud.xyz.shape != c.cloud.xyz.shape or \
        not np.array_equal(a.cloud.xyz, c.cloud.xyz)


def test_vehicle_mounted_sensor_excludes_its_host():
    snap = SceneSnapshot(vehicles=[car("host", 0.0, 0.0), car("other", 15.0, 0.0)])
    sensor = SimulatedLidar("roof", vehicle_id="host", seed=1)
    scan = sensor.scan(snap)
    assert points_on(scan, "host") == 0
    assert points_on(scan, "other") > 0
    assert sensor.scan(SceneSnapshot(vehicles=[car("x", 5, 5)])) is None


def test_buildings_occlude_and_are_static_obstacles():
    segs = np.array([[20.0, -15.0, 20.0, 15.0]])       # a wall at x = 20
    buildings = (segs, np.array([12.0]), np.array(["wall"], dtype=object))
    scan, dets, _r = sweep(vehicles=[car("behind", 26.0, 0.0)],
                           buildings=buildings)
    assert points_on(scan, "behind") == 0
    assert points_on(scan, "wall") > 0
    assert [d.cls for d in dets] == [STATIC_OBSTACLE]


def test_building_cache_key_is_the_file_identity(tmp_path):
    path = tmp_path / "buildings.json"
    path.write_text(json.dumps({"buildings": [
        {"id": "a", "footprint": [[0, 0], [0, 1], [1, 1], [1, 0]],
         "heightM": 9.0}]}))
    first = load_building_segments(path)
    path.write_text(json.dumps({"buildings": [
        {"id": "b", "footprint": [[0, 0], [0, 2], [2, 2]], "heightM": 7.0}]}))
    import os
    os.utime(path, ns=(1, 1))                  # force a different mtime
    second = load_building_segments(path)
    assert set(first[2]) == {"a"}
    assert set(second[2]) == {"b"}
    assert second[0].shape[0] == 3


# ── detector ────────────────────────────────────────────────────────────

def test_single_car_detected_as_vehicle_near_true_position():
    scan, dets, _r = sweep(vehicles=[car("c", 14.0, 4.0)])
    assert [d.cls for d in dets] == [VEHICLE]
    assert math.dist(dets[0].position, (14.0, 4.0)) < 1.0
    # every point in the detection is a return from the car (ground and
    # the car's lowest 0.2 m are removed, so it can be fewer, never more)
    members = scan.truth["point_object_ids"][dets[0].point_indices]
    assert set(members) == {"c"}
    assert 0 < dets[0].point_count <= points_on(scan, "c")
    assert 0.0 < dets[0].confidence <= 1.0


def test_single_pedestrian_detected_as_pedestrian():
    _s, dets, _r = sweep(pedestrians=[ped("p", 9.0, -6.0)])
    assert [d.cls for d in dets] == [PEDESTRIAN]
    assert math.dist(dets[0].position, (9.0, -6.0)) < 0.6


def test_multiple_separated_objects_each_detected_with_the_right_class():
    vehicles = [car("c1", 15, 0), car("c2", -12, 10, heading=1.2),
                car("c3", 0, -20, heading=0.3)]
    peds = [ped("p1", 8, 8), ped("p2", -9, -9)]
    scan, dets, _r = sweep(vehicles=vehicles, pedestrians=peds)
    result = evaluate_scan(scan, dets)
    c = result["counts"]
    assert c["visible_ge10"] == 5
    assert c["class_correct_ge10"] == 5
    assert c.get("splits", 0) == 0
    assert c.get("merges", 0) == 0
    assert sorted(d.cls for d in dets) == [PEDESTRIAN] * 2 + [VEHICLE] * 3


def test_detector_uses_points_only():
    """A cloud rebuilt from bare coordinates gives identical detections."""
    scan, dets, _r = sweep(vehicles=[car("c", 14, 4)],
                           pedestrians=[ped("p", 7, -5)])
    bare = PointCloud(scan.cloud.xyz.copy())
    assert bare.meta == {} and bare.intensity is None
    again, _r2 = detect(bare, scan.origin, scan.mount_height_m)
    assert [(d.cls, round(d.x, 6), round(d.z, 6)) for d in dets] == \
        [(d.cls, round(d.x, 6), round(d.z, 6)) for d in again]


def test_radially_oriented_bus_is_one_detection():
    scan, dets, report = sweep(vehicles=[car("bus", 0.0, 17.0,
                                             heading=math.pi / 2, vtype="bus")])
    assert [d.cls for d in dets] == [VEHICLE]
    assert dets[0].size_class == "large"
    assert report["roof_strip_merges"] >= 1


def test_two_queued_cars_are_not_merged():
    scan, dets, _r = sweep(vehicles=[car("q1", 26.5, -3.5), car("q2", 33.0, -3.5)])
    c = evaluate_scan(scan, dets)["counts"]
    assert c.get("merges", 0) == 0
    assert c["visible_ge1"] == 2
    assert c["detected_ge1"] == 2          # each car has its own detection
    for d in dets:                         # and no detection spans both
        assert len(set(scan.truth["point_object_ids"][d.point_indices])) == 1


def test_fast_clustering_matches_reference():
    rng = np.random.default_rng(11)
    for _ in range(25):
        centres = rng.uniform(0, 40, (15, 2))
        pts = np.concatenate([rng.normal(c, 0.5, (rng.integers(1, 50), 2))
                              for c in centres])
        rng.shuffle(pts)
        fast, _ = cluster_xy(pts, 0.7, 4)
        ref, _ = cluster_euclidean(
            PointCloud(np.column_stack([pts, np.zeros(len(pts))])), 0.7, 4)
        assert np.array_equal(fast, ref)


def test_dense_scene_detections_are_made_of_measured_points():
    rng = np.random.default_rng(2)
    vehicles, peds, placed = [], [], []

    def free(x, z, r):
        return all(math.dist((x, z), p) > r + q for p, q in placed) and \
            math.hypot(x, z) > 4

    while len(vehicles) < 40:
        x, z = rng.uniform(-55, 55, 2)
        if free(x, z, 3.5):
            placed.append(((x, z), 3.5))
            vehicles.append(car(f"v{len(vehicles)}", x, z, rng.uniform(0, 3)))
    while len(peds) < 100:
        x, z = rng.uniform(-55, 55, 2)
        if free(x, z, 0.6):
            placed.append(((x, z), 0.6))
            peds.append(ped(f"p{len(peds)}", x, z))
    scan, dets, report = sweep(vehicles=vehicles, pedestrians=peds)
    assert report["detections"] == len(dets) > 0
    assert sum(d.point_count for d in dets) <= report["object_points"]
    s = aggregate([evaluate_scan(scan, dets)])
    # objects returning >= 10 points are overwhelmingly found; the exact
    # figure is measured by tools/perception_eval.py, not asserted here
    assert s["recall_ge10pts"] >= 0.9
    assert s["dynamic_precision"] >= 0.9


# ── engine integration ──────────────────────────────────────────────────

def _engine(seed, vehicles=30, pedestrians=15):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json(str(MAP_PATH))
        e = SimulationEngine(rn)
        e.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
    return e


def _state(e):
    return ([(v.id, v.lane_id, v.position, v.speed) for v in e.vehicles],
            [(p.id, p.state, p.position) for p in e.pedestrians],
            e.tick)


def test_perception_does_not_change_the_simulation():
    plain = _engine(7)
    watched = _engine(7)
    perception = PerceptionSystem(seed=7)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(240):
            random_state = random.getstate()
            plain.update(1 / 60)
            plain_state = random.getstate()
            random.setstate(random_state)
            watched.update(1 / 60)
            perception.step(watched)
            assert random.getstate() == plain_state
    assert perception.sweeps > 0
    assert _state(plain) == _state(watched)


def test_sensor_cadence_follows_simulation_time():
    e = _engine(3, vehicles=10, pedestrians=5)
    perception = PerceptionSystem(seed=3, emergency_mounts=False)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(120):                       # 2.0 s at 60 Hz
            e.update(1 / 60)
            perception.step(e)
    assert perception.sweeps in (20, 21)           # 10 Hz


def test_engine_scene_detection_quality_meets_the_bar():
    e = _engine(1234, vehicles=70, pedestrians=40)
    perception = PerceptionSystem(seed=1234, evaluate=True,
                                  emergency_mounts=False)
    evals = []
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(180):
            e.update(1 / 60)
            evals += [f.evaluation for f in perception.step(e)]
    s = aggregate(evals)
    assert s["counts"]["visible_ge10"] > 0
    assert s["recall_ge10pts"] >= 0.95
    assert s["class_recall_ge10pts"] >= 0.90
    assert s["dynamic_precision"] >= 0.95


# ── background subtraction (fixed sensors) ──────────────────────────────

def test_background_model_learns_then_passes_only_new_objects():
    from src.perception.detector import BackgroundModel
    cfg = LidarConfig()
    sensor = SimulatedLidar("rsu", cfg, position=ORIGIN, seed=4)
    segs = np.array([[25.0, -20.0, 25.0, 20.0]])
    walls = (segs, np.array([12.0]), np.array(["wall"], dtype=object))
    bg = BackgroundModel(cfg.channels, len(cfg.azimuths()), ORIGIN,
                         cfg.mount_height_m, warmup_sweeps=5)

    def run(vehicles):
        scan = sensor.scan(SceneSnapshot(vehicles=vehicles, buildings=walls))
        dets, rep = detect(scan.cloud, scan.origin, scan.mount_height_m,
                           background=bg,
                           elevation_step_rad=sensor.elevation_step_rad,
                           azimuth_step_rad=sensor.azimuth_step_rad)
        return scan, dets, rep

    for _ in range(5):                         # warm-up: full pipeline
        _s, dets, rep = run([])
        assert rep["ground"]["method"] != "background_subtraction"
    _s, dets, rep = run([])                    # learned: road + wall removed
    assert rep["ground"]["method"] == "background_subtraction"
    assert dets == [] and rep["object_points"] == 0
    scan, dets, rep = run([car("c", 12.0, 3.0)])
    assert [d.cls for d in dets] == [VEHICLE]
    assert set(scan.truth["point_object_ids"][dets[0].point_indices]) == {"c"}


def test_vehicle_mounted_sensor_gets_no_background_model():
    ps = PerceptionSystem(seed=1, sensors=[
        SimulatedLidar("roof", vehicle_id="v1", seed=1),
        SimulatedLidar("rsu", LidarConfig(), position=ORIGIN, seed=1)])
    assert "rsu" in ps.backgrounds and "roof" not in ps.backgrounds
