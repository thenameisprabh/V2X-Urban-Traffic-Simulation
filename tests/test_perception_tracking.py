"""
Phase 2B: multi-frame tracking and map association.

Tracker logic is tested on controlled detection streams; the LiDAR ->
detection -> track chain and the map association are tested on real
sweeps and the real map.
"""

import contextlib
import io
import math
import random
from pathlib import Path

import pytest

from src.perception import (PEDESTRIAN, VEHICLE, LidarConfig, LidarDetection,
                            MapAssociator, MultiObjectTracker, PerceptionSystem,
                            SceneSnapshot, SimulatedLidar, detect)
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine

MAP_PATH = Path(__file__).resolve().parents[1] / "data" / "maps" / "keskustori.json"
DT = 0.1


def det(x, z, cls=VEHICLE, t=0.0, n=0, conf=0.9, heading=None, rng_m=20.0):
    return LidarDetection(id=f"d{n}:{x:.2f}:{z:.2f}", cls=cls, size_class=None,
                          x=x, z=z, length=4.5, width=1.9, heading=heading,
                          heading_observable=heading is not None, height=1.5,
                          point_count=50, confidence=conf, timestamp=t, tick=n,
                          sensor_id="s", range_m=rng_m, completed=False,
                          class_reason="", point_indices=None)


def run_stream(frames, tracker=None):
    tracker = tracker or MultiObjectTracker("s")
    history = []
    for n, dets in enumerate(frames):
        tracker.update(dets, n * DT)
        history.append([(t.track_id, t.status) for t in tracker.tracks])
    return tracker, history


def test_track_persists_and_estimates_velocity():
    frames = [[det(10 + 8.0 * n * DT, 5.0, t=n * DT, n=n)] for n in range(25)]
    tracker, _h = run_stream(frames)
    confirmed = tracker.confirmed_tracks()
    assert len(confirmed) == 1
    trk = confirmed[0]
    assert trk.hits == 25
    assert trk.velocity[0] == pytest.approx(8.0, abs=0.3)
    assert trk.velocity[1] == pytest.approx(0.0, abs=0.3)
    assert trk.heading == pytest.approx(0.0, abs=0.05)
    assert tracker.stats["created"] == 1


def test_detection_ids_change_but_track_id_does_not():
    frames = [[det(0 + 1.4 * n * DT, 0, cls=PEDESTRIAN, t=n * DT, n=n)]
              for n in range(10)]
    tracker = MultiObjectTracker("s")
    seen_tracks, seen_dets = set(), set()
    for n, dets in enumerate(frames):
        tracker.update(dets, n * DT)
        seen_dets.add(dets[0].id)
        seen_tracks.update(t.track_id for t in tracker.tracks)
    assert len(seen_dets) == 10
    assert len(seen_tracks) == 1
    assert tracker.tracks[0].speed == pytest.approx(1.4, abs=0.15)


def test_new_track_is_tentative_until_three_hits():
    frames = [[det(0, 0, t=n * DT, n=n)] for n in range(3)]
    _t, history = run_stream(frames)
    assert history[0][0][1] == "tentative"
    assert history[1][0][1] == "tentative"
    assert history[2][0][1] == "confirmed"


def test_single_frame_false_alarm_never_confirmed():
    frames = [[det(0, 0, t=0.0)]] + [[] for _ in range(5)]
    tracker, _h = run_stream(frames)
    assert tracker.tracks == []
    assert tracker.stats["confirmed"] == 0
    assert tracker.stats["deleted_tentative"] == 1


def test_short_occlusion_coasts_and_resumes_same_id():
    frames = []
    for n in range(20):
        frames.append([] if 8 <= n < 11 else
                      [det(5.0 * n * DT, 0, t=n * DT, n=n)])
    tracker, history = run_stream(frames)
    ids = {tid for frame in history for tid, _s in frame}
    assert ids == {"trk_s_1"}
    assert tracker.tracks[0].hits == 17


def test_long_occlusion_deletes_track_and_a_new_one_starts():
    frames = []
    for n in range(24):
        frames.append([] if 6 <= n < 14 else
                      [det(5.0 * n * DT, 0, t=n * DT, n=n)])
    tracker, _h = run_stream(frames)
    assert tracker.stats["deleted"] == 1
    assert [t.track_id for t in tracker.tracks] == ["trk_s_2"]


def test_opposing_vehicles_in_adjacent_lanes_keep_their_ids():
    frames = [[det(0 + 10 * n * DT, 0.0, t=n * DT, n=n),
               det(40 - 10 * n * DT, 3.5, t=n * DT, n=n)] for n in range(40)]
    tracker, history = run_stream(frames)
    assert tracker.stats["created"] == 2
    a, b = sorted(tracker.tracks, key=lambda t: t.track_id)
    assert a.velocity[0] == pytest.approx(10.0, abs=0.5)
    assert b.velocity[0] == pytest.approx(-10.0, abs=0.5)


def test_acceleration_is_estimated():
    frames = [[det(0.5 * 2.0 * (n * DT) ** 2, 0, t=n * DT, n=n)]
              for n in range(40)]
    tracker, _h = run_stream(frames)
    trk = tracker.tracks[0]
    along = trk.to_dict()["longitudinal_accel_mps2"]
    assert 1.0 < along < 3.0


def test_class_follows_the_confidence_weighted_vote():
    frames = [[det(0, 0, cls=VEHICLE if n != 3 else PEDESTRIAN, t=n * DT, n=n)]
              for n in range(8)]
    tracker, _h = run_stream(frames)
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].cls == VEHICLE


# ── LiDAR -> detection -> track ─────────────────────────────────────────

def test_lidar_sweeps_track_a_passing_car():
    sensor = SimulatedLidar("rsu", LidarConfig(), position=(0.0, 0.0), seed=3)
    tracker = MultiObjectTracker("rsu")
    for n in range(20):
        t = n * DT
        snap = SceneSnapshot(tick=n, time_s=t, vehicles=[{
            "id": "car", "type": "car", "x": -20 + 9.0 * t, "z": 8.0,
            "heading": 0.0, "length": 4.5, "width": 1.9, "height": 1.5}])
        scan = sensor.scan(snap)
        dets, _r = detect(scan.cloud, scan.origin, scan.mount_height_m,
                          sensor_id="rsu", timestamp=t, tick=n,
                          elevation_step_rad=sensor.elevation_step_rad,
                          azimuth_step_rad=sensor.azimuth_step_rad)
        tracker.update(dets, t)
    confirmed = tracker.confirmed_tracks()
    assert len(confirmed) == 1
    assert confirmed[0].cls == VEHICLE
    assert confirmed[0].speed == pytest.approx(9.0, abs=1.5)
    assert tracker.stats["created"] == 1


# ── map association ─────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def network():
    rn = RoadNetwork()
    with contextlib.redirect_stdout(io.StringIO()):
        rn.load_from_json(str(MAP_PATH))
    return rn


def test_vehicle_associates_to_its_lane_and_stop_line(network):
    assoc = MapAssociator(network)
    # lane_main_ns_1 centreline x = 197.5, travelling +z (bearing 90 deg)
    a = assoc.associate_vehicle(197.5, 150.0, heading=math.pi / 2, moving=True)
    assert a["lane_id"] == "lane_main_ns_1"
    assert a["next_stop_intersection_id"] == "intersection_main"
    lane = network.get_lane("lane_main_ns_1")
    road = network.get_road(lane.road_id)
    _iid, t_stop = network.get_upcoming_stop("lane_main_ns_1",
                                             network.lane_frame_t(lane, road, (197.5, 150.0)))
    expected = (t_stop - network.lane_frame_t(lane, road, (197.5, 150.0))) \
        * network.get_road_length(road)
    assert a["distance_to_stop_line_m"] == pytest.approx(expected, abs=0.05)
    assert not a["in_intersection"]
    assert a["intended_movement"] is None           # not observable by LiDAR


def test_moving_vehicle_is_not_put_on_the_opposing_lane(network):
    assoc = MapAssociator(network)
    # between the two lanes, heading south: must pick the southbound lane
    a = assoc.associate_vehicle(200.2, 150.0, heading=-math.pi / 2, moving=True)
    assert a["lane_id"] == "lane_main_ns_2"


def test_pedestrian_on_crossing_associates_with_direction(network):
    assoc = MapAssociator(network)
    a = assoc.associate_pedestrian(199.0, 210.0, velocity=(1.3, 0.0))
    assert a["crosswalk_id"] == "crosswalk_main_ns"
    assert a["crossing_direction"] == "a_to_b"
    assert a["on_carriageway"]
    side = assoc.associate_pedestrian(193.5, 120.0)
    assert side["sidewalk_id"] == "sidewalk_main_ns_a"
    assert side["crosswalk_id"] is None


def test_queue_is_built_back_from_the_stop_line(network):
    assoc = MapAssociator(network)

    class T:
        def __init__(self, tid, z, speed=0.0):
            self.track_id, self.speed = tid, speed
            self.association = assoc.associate_vehicle(197.5, z, math.pi / 2)

    # stop line on lane_main_ns_1 before intersection_main
    stop_z = [z for z in range(150, 200)
              if (assoc.associate_vehicle(197.5, z, math.pi / 2)
                  ["distance_to_stop_line_m"] or 99) <= 1.0][0]
    tracks = [T("a", stop_z - 1), T("b", stop_z - 8), T("c", stop_z - 15),
              T("far", stop_z - 60), T("moving", stop_z - 22, speed=6.0)]
    q = MapAssociator.queues(tracks)
    assert list(q) == ["lane_main_ns_1"]
    assert q["lane_main_ns_1"]["count"] == 3
    assert q["lane_main_ns_1"]["track_ids"] == ["a", "b", "c"]


# ── engine ──────────────────────────────────────────────────────────────

def test_engine_tracking_quality_meets_the_bar():
    random.seed(99)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json(str(MAP_PATH))
        e = SimulationEngine(rn)
        e.spawn_agents({"vehicles": 70, "pedestrians": 40})
    perception = PerceptionSystem(seed=99, evaluate=True,
                                  emergency_mounts=False)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(600):                          # 10 s
            e.update(1 / 60)
            perception.step(e)
    s = perception.tracking_eval["rsu_keskustori"].summary()
    frame = perception.latest["rsu_keskustori"]
    assert frame.tracks, "no confirmed tracks on a busy junction"
    assert all(t.association is not None for t in frame.tracks)
    assert s["counts"]["matched_updates"] > 200       # enough to score
    assert s["id_switches_per_100_updates"] < 5.0
    assert s["track_purity_mean"] > 0.95
    assert s["velocity_error_mps"]["pedestrian"]["median"] < 0.3
    assert s["velocity_error_mps"]["vehicle"]["median"] < 1.0
