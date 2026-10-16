"""
The HTTP surface of the LiDAR import workflow.

    GET  /api/lidar/formats
    POST /api/lidar/upload?filename=...        (raw body)
    POST /api/lidar/import                     {"path": ...}
    GET  /api/lidar/imports
    GET  /api/lidar/imports/{id}
    GET  /api/lidar/imports/{id}/preview
    POST /api/lidar/imports/{id}/apply         {"confirm": true}

The routes are exercised directly rather than through a TestClient, so the
module does not have to boot a 70-vehicle simulation loop to check a 400.
The request double implements exactly the three things the routes touch:
`query_params`, `headers`, and either `json()` or `stream()`.

What is asserted throughout: a rejection carries a code and a sentence a
user can act on, an import is never applied by importing it, and the
authoritative map is byte-identical when the module finishes.
"""

import asyncio
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import server                                                      # noqa: E402
from src.lidar import LidarImportService, write_pcd                # noqa: E402
from src.lidar.synthetic import generate_from_map                  # noqa: E402
from src.road_network import RoadNetwork                           # noqa: E402

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"


class FakeRequest:
    """Only what the import routes actually read off a request."""

    def __init__(self, payload=None, raw=None, query=None, headers=None):
        self._payload = payload
        self._raw = raw
        self.query_params = dict(query or {})
        self.headers = dict(headers or {})

    async def json(self):
        if self._payload is None:
            raise ValueError("no body")
        return self._payload

    async def stream(self):
        # Delivered in two chunks on purpose: the upload route accumulates
        # against its size cap as the body arrives, and a single-chunk
        # double would never exercise that.
        raw = self._raw or b""
        half = len(raw) // 2
        for chunk in (raw[:half], raw[half:]):
            if chunk:
                yield chunk


def body_of(response):
    return json.loads(bytes(response.body).decode("utf-8"))


def call(coro):
    with contextlib.redirect_stdout(io.StringIO()):
        return asyncio.run(coro)


def map_digest():
    return hashlib.sha256(MAP_PATH.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def scan_bytes(tmp_path_factory):
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        cloud, _truth = generate_from_map(network, seed=11,
                                          ground_density=1.5,
                                          area=((100, 100), (500, 500)))
    path = tmp_path_factory.mktemp("api_scans") / "site.pcd"
    write_pcd(cloud, str(path))
    return path.read_bytes()


@pytest.fixture(autouse=True)
def isolated_service(tmp_path, monkeypatch):
    """
    A fresh store and fresh upload/candidate directories per test, so no
    test can pass because of a record another test left behind, and no
    upload lands in the real data/ tree.
    """
    service = LidarImportService(storage_dir=str(tmp_path / "candidates"))
    monkeypatch.setattr(server, "lidar_import_service", service,
                        raising=False)
    monkeypatch.setattr(server, "LIDAR_UPLOAD_DIR", tmp_path / "uploads",
                        raising=False)
    monkeypatch.setattr(server, "LIDAR_CANDIDATE_DIR",
                        tmp_path / "candidates", raising=False)
    monkeypatch.setattr(server, "lidar_last_run", None, raising=False)
    return service


def upload(scan_bytes, filename="site.pcd", **query):
    return call(server.lidar_upload(FakeRequest(
        raw=scan_bytes, query={"filename": filename, **query},
        headers={"content-length": str(len(scan_bytes))})))


# ── formats ─────────────────────────────────────────────────────────────

def test_formats_names_what_is_read_and_what_is_refused():
    payload = body_of(call(server.lidar_formats()))
    assert payload["status"] == "ok"
    assert ".pcd" in payload["supported"]
    assert ".ply" in payload["supported"]
    # Refused formats come with the reason, so the UI can show it.
    assert payload["unsupported"][".las"]
    assert payload["notes"]


# ── upload ──────────────────────────────────────────────────────────────

def test_uploading_a_real_scan_imports_it_and_reports_statistics(scan_bytes):
    response = upload(scan_bytes)
    assert response.status_code == 200
    payload = body_of(response)

    assert payload["status"] == "ok"
    assert payload["import_id"]
    assert payload["filename"] == "site.pcd"
    assert payload["authoritative_map_untouched"] is True

    stats = payload["stats"]
    assert stats["point_count"] > 0
    assert stats["ground_points"] > 0
    assert stats["road_segments"] > 0
    assert stats["bounding_box"]["min"]
    assert payload["validation"] is not None
    assert payload["next_step"].startswith("GET /api/lidar/imports/")


def test_an_upload_appears_in_the_import_list(scan_bytes):
    import_id = body_of(upload(scan_bytes))["import_id"]
    listing = body_of(call(server.lidar_imports()))
    assert [r["import_id"] for r in listing["imports"]] == [import_id]
    assert listing["imports"][0]["applied"] is False


def test_an_upload_updates_the_status_endpoint(scan_bytes):
    upload(scan_bytes)
    status = body_of(call(server.lidar_status()))
    assert status["scan_loaded"] is True
    assert status["point_count"] > 0
    assert status["map_status"]["authoritative_map_untouched"] is True


def test_an_empty_upload_is_refused():
    response = call(server.lidar_upload(FakeRequest(
        raw=b"", query={"filename": "empty.pcd"},
        headers={"content-length": "0"})))
    assert response.status_code == 400
    assert body_of(response)["code"] == "empty_file"


def test_an_unsupported_format_is_refused_with_its_reason():
    response = call(server.lidar_upload(FakeRequest(
        raw=b"LASF" + b"\x00" * 400, query={"filename": "survey.las"},
        headers={"content-length": "404"})))
    assert response.status_code == 400
    payload = body_of(response)
    assert payload["code"] == "unsupported_format"
    assert "convert" in payload["message"].lower()


def test_a_corrupt_file_is_refused_as_unreadable():
    raw = b"garbage that is not a point cloud" * 8
    response = call(server.lidar_upload(FakeRequest(
        raw=raw, query={"filename": "corrupt.pcd"},
        headers={"content-length": str(len(raw))})))
    assert response.status_code == 400
    assert body_of(response)["code"] == "unreadable_file"


def test_a_rejected_upload_leaves_no_file_behind(tmp_path, isolated_service):
    call(server.lidar_upload(FakeRequest(
        raw=b"LASF" + b"\x00" * 400, query={"filename": "survey.las"},
        headers={"content-length": "404"})))
    uploads = tmp_path / "uploads"
    assert not uploads.exists() or list(uploads.iterdir()) == []


def test_an_oversized_upload_is_refused_on_its_declared_length():
    from src.lidar import MAX_FILE_BYTES
    response = call(server.lidar_upload(FakeRequest(
        raw=b"x" * 32, query={"filename": "huge.pcd"},
        headers={"content-length": str(MAX_FILE_BYTES + 1)})))
    assert response.status_code == 413
    assert body_of(response)["code"] == "too_large"


def test_an_unknown_pipeline_setting_in_the_query_is_refused(scan_bytes):
    response = upload(scan_bytes, voxel_siz="0.2")
    assert response.status_code == 400
    payload = body_of(response)
    assert payload["code"] == "bad_config"
    assert "voxel_size" in payload["message"]


def test_a_pipeline_override_from_the_query_is_actually_applied(scan_bytes,
                                                                isolated_service):
    response = upload(scan_bytes, voxel_size="0.5")
    assert response.status_code == 200
    record = isolated_service.latest()
    assert record.pipeline_report["config"]["voxel_size"] == 0.5


def test_a_traversal_filename_cannot_escape_the_upload_directory(
        scan_bytes, tmp_path):
    response = upload(scan_bytes, filename="../../../evil.pcd")
    assert response.status_code == 200
    written = list((tmp_path / "uploads").iterdir())
    assert len(written) == 1
    assert written[0].parent == tmp_path / "uploads"
    assert "evil.pcd" in written[0].name


# ── import by path ──────────────────────────────────────────────────────

def test_import_requires_a_path():
    response = call(server.lidar_import(FakeRequest(payload={})))
    assert response.status_code == 400
    assert body_of(response)["code"] == "no_path"


def test_import_refuses_a_path_outside_the_project():
    response = call(server.lidar_import(
        FakeRequest(payload={"path": "C:/Windows/System32/drivers/etc/hosts"
                                     if sys.platform == "win32"
                                     else "/etc/hosts"})))
    assert response.status_code == 400
    assert body_of(response)["code"] == "path_outside_project"


def test_import_reports_a_missing_project_file_clearly():
    response = call(server.lidar_import(
        FakeRequest(payload={"path": "data/lidar/does_not_exist.pcd"})))
    assert response.status_code == 400
    assert body_of(response)["code"] == "not_found"


# ── preview ─────────────────────────────────────────────────────────────

def test_preview_returns_candidate_geometry_marked_as_a_candidate(scan_bytes):
    import_id = body_of(upload(scan_bytes))["import_id"]
    payload = body_of(call(server.lidar_import_preview(import_id)))

    assert payload["status"] == "ok"
    assert payload["is_candidate_only"] is True
    assert payload["authoritative_map_untouched"] is True
    assert payload["roads"]
    assert payload["validation"] is not None
    assert payload["stats"]["point_count"] > 0


def test_preview_of_an_unknown_id_is_a_404_naming_the_id():
    response = call(server.lidar_import_preview("nope"))
    assert response.status_code == 404
    assert body_of(response)["code"] == "unknown_import"


def test_detail_carries_the_candidate_map_itself(scan_bytes):
    import_id = body_of(upload(scan_bytes))["import_id"]
    payload = body_of(call(server.lidar_import_detail(import_id)))
    assert payload["candidate_map"]["roads"]
    assert payload["applied"] is False


# ── apply ───────────────────────────────────────────────────────────────

def test_apply_without_confirmation_is_refused(scan_bytes):
    import_id = body_of(upload(scan_bytes))["import_id"]
    response = call(server.lidar_import_apply(import_id,
                                              FakeRequest(payload={})))
    assert response.status_code == 400
    payload = body_of(response)
    assert payload["code"] == "not_confirmed"
    assert payload["applied"] is False


def test_apply_of_a_scan_candidate_is_refused_with_a_reason(scan_bytes):
    import_id = body_of(upload(scan_bytes))["import_id"]
    response = call(server.lidar_import_apply(
        import_id, FakeRequest(payload={"confirm": True})))

    assert response.status_code == 409
    payload = body_of(response)
    assert payload["applied"] is False
    assert payload["code"] in ("structurally_invalid",
                              "not_usable_for_simulation")
    assert payload["message"]
    assert payload["authoritative_map_untouched"] is True


def test_a_refused_apply_leaves_the_running_simulation_alone(scan_bytes,
                                                             monkeypatch):
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
    monkeypatch.setattr(server, "road_network", network)
    before_roads = len(network.roads)

    import_id = body_of(upload(scan_bytes))["import_id"]
    call(server.lidar_import_apply(import_id,
                                   FakeRequest(payload={"confirm": True})))

    assert server.road_network is network
    assert len(server.road_network.roads) == before_roads


def test_apply_of_an_unknown_id_is_a_404():
    response = call(server.lidar_import_apply(
        "nope", FakeRequest(payload={"confirm": True})))
    assert response.status_code == 404


# ── the map on disk ─────────────────────────────────────────────────────

def test_the_api_workflow_leaves_the_authoritative_map_byte_identical(
        scan_bytes):
    before = map_digest()

    import_id = body_of(upload(scan_bytes))["import_id"]
    call(server.lidar_import_preview(import_id))
    call(server.lidar_import_detail(import_id))
    call(server.lidar_import_apply(import_id,
                                   FakeRequest(payload={"confirm": True})))
    call(server.lidar_imports())

    assert map_digest() == before
