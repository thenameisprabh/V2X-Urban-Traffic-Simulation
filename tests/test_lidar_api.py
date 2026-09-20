"""
The LiDAR HTTP surface: /api/lidar/status and /api/lidar/scan.

Two things matter here beyond "does it return 200":

  * the status endpoint must say plainly when no scan has been ingested,
    the same way /api/ai/status refuses to imply an AI is running when
    none is;
  * a scan must never be able to touch the running simulation or its map.
"""

import asyncio
import contextlib
import io
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import server                                                     # noqa: E402
from src.road_network import RoadNetwork                          # noqa: E402
from src.simulation_engine import SimulationEngine                # noqa: E402

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"


class FakeRequest:
    def __init__(self, payload):
        self._payload = payload

    async def json(self):
        if self._payload is None:
            raise ValueError("no body")
        return self._payload


def body_of(response):
    return json.loads(bytes(response.body).decode("utf-8"))


@pytest.fixture
def live_engine(monkeypatch):
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        engine = SimulationEngine(network)
        engine.spawn_agents({"vehicles": 8, "pedestrians": 5})
        for _ in range(120):
            engine.update(1.0 / 60.0)
    monkeypatch.setattr(server, "simulation_engine", engine)
    monkeypatch.setattr(server, "road_network", network)
    monkeypatch.setattr(server, "lidar_last_run", None, raising=False)
    return engine, network


def test_status_says_no_scan_loaded_before_any_run(monkeypatch):
    monkeypatch.setattr(server, "lidar_last_run", None, raising=False)
    payload = body_of(asyncio.run(server.lidar_status()))
    assert payload["status"] == "ok"
    assert payload["available"] is True
    assert payload["scan_loaded"] is False
    assert payload["dataset"] is None
    assert payload["point_count"] is None
    assert ".pcd" in payload["supported_formats"]
    # Unsupported formats are named with a reason, not just omitted.
    assert ".las" in payload["unsupported_formats"]


def test_scan_reconstructs_and_reports(live_engine):
    with contextlib.redirect_stdout(io.StringIO()):
        response = asyncio.run(server.lidar_scan(
            FakeRequest({"seed": 3, "density": 3.0,
                         "config": {"voxel_size": 0.3, "denoise": False}})))
    payload = body_of(response)
    assert payload["status"] == "ok", payload.get("message")

    assert payload["report"]["points_in"] > 0
    assert payload["environment"]["objects"] > 0
    assert payload["candidate_map"]["validation"]["connected"] in (True, False)
    # A synthetic scan of a live state knows its own truth, so accuracy is
    # present and real.
    assert payload["accuracy"] is not None
    assert payload["accuracy"]["headline"]["vehicle_recall"] is not None

    summary = payload["summary"]
    assert summary["synthetic"] is True
    assert summary["map_status"]["authoritative_map_untouched"] is True


def test_scan_does_not_disturb_the_running_simulation(live_engine):
    engine, _network = live_engine
    before = {
        "tick":      engine.tick,
        "vehicles":  len(engine.vehicles),
        "positions": [(v.id, v.lane_id, v.position) for v in engine.vehicles],
        "collisions": engine.collision_count,
    }
    with contextlib.redirect_stdout(io.StringIO()):
        asyncio.run(server.lidar_scan(
            FakeRequest({"seed": 1, "density": 2.0,
                         "config": {"voxel_size": 0.4, "denoise": False}})))
    assert engine.tick == before["tick"]
    assert len(engine.vehicles) == before["vehicles"]
    assert [(v.id, v.lane_id, v.position)
            for v in engine.vehicles] == before["positions"]
    assert engine.collision_count == before["collisions"]


def test_scan_never_modifies_the_authoritative_map(live_engine):
    before = MAP_PATH.read_bytes()
    with contextlib.redirect_stdout(io.StringIO()):
        asyncio.run(server.lidar_scan(
            FakeRequest({"seed": 2, "density": 2.0,
                         "config": {"voxel_size": 0.4, "denoise": False}})))
    assert MAP_PATH.read_bytes() == before


def test_status_reflects_the_last_run(live_engine):
    with contextlib.redirect_stdout(io.StringIO()):
        asyncio.run(server.lidar_scan(
            FakeRequest({"seed": 4, "density": 2.0,
                         "config": {"voxel_size": 0.4, "denoise": False}})))
        payload = body_of(asyncio.run(server.lidar_status()))
    assert payload["scan_loaded"] is True
    assert payload["point_count"] > 0
    assert payload["objects"] > 0
    assert payload["synthetic"] is True
    assert payload["notes"], "a run must always state what it could not derive"
    assert payload["map_status"]["usable_for_simulation"] is False


def test_scan_rejects_a_path_outside_the_project(live_engine):
    with contextlib.redirect_stdout(io.StringIO()):
        response = asyncio.run(server.lidar_scan(
            FakeRequest({"path": "C:/Windows/System32/drivers/etc/hosts"})))
    payload = body_of(response)
    assert payload["status"] == "error"
    assert response.status_code == 400


def test_scan_reports_a_missing_file_as_404(live_engine):
    with contextlib.redirect_stdout(io.StringIO()):
        response = asyncio.run(server.lidar_scan(
            FakeRequest({"path": "artifacts/lidar/does_not_exist.pcd"})))
    assert response.status_code == 404


def test_scan_from_a_real_file(live_engine, tmp_path):
    """The file path is the route a real dataset takes in. Written as a
    .pcd through this project's own writer, then read back through the
    public endpoint."""
    from src.lidar import PointCloud, write_pcd
    import numpy as np

    rng = np.random.default_rng(0)
    ground = np.column_stack([rng.uniform(0, 40, 4000),
                              rng.uniform(0, 40, 4000),
                              np.zeros(4000)])
    box = np.column_stack([rng.uniform(18, 22.5, 600),
                           rng.uniform(19, 21, 600),
                           rng.uniform(0.2, 1.55, 600)])
    scan_dir = PROJECT_ROOT / "artifacts" / "lidar"
    scan_dir.mkdir(parents=True, exist_ok=True)
    scan_path = scan_dir / "_test_scan.pcd"
    write_pcd(PointCloud(np.vstack([ground, box])), scan_path)

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            response = asyncio.run(server.lidar_scan(FakeRequest({
                "path": "artifacts/lidar/_test_scan.pcd",
                "config": {"voxel_size": 0.15, "denoise": False,
                           "cluster_tolerance": 0.6,
                           "corridor_min_area_m2": 100.0}})))
        payload = body_of(response)
        assert payload["status"] == "ok", payload.get("message")
        assert payload["report"]["points_in"] == 4600
        assert payload["environment"]["objects"] >= 1
        # No ground truth for a file scan, so no accuracy is claimed.
        assert payload["accuracy"] is None
        assert payload["summary"]["synthetic"] is False
    finally:
        scan_path.unlink(missing_ok=True)
