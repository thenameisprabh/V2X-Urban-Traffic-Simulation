"""
The LiDAR import workflow: upload -> import -> preview -> validate -> apply.

The tests that matter here are not "does it return 200". They are:

  * a bad file is refused with a reason a person can act on, and is refused
    *before* a pipeline run is spent on it;
  * a good file produces every statistic the workflow promises, each
    measured rather than assumed;
  * a candidate map is only ever a candidate until someone explicitly
    applies it, and applying is gated, confirmed, and currently refused for
    a stated reason;
  * nothing anywhere in the chain writes data/maps/keskustori.json.

The last one is asserted by hashing the authoritative map before and after
the whole workflow, not by trusting that no code path writes it.
"""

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

from src.lidar import (ImportValidationError, LidarImportService,  # noqa: E402
                       MAX_FILE_BYTES, MIN_POINTS, safe_upload_name,
                       supported_formats, validate_file, write_pcd)
from src.lidar.synthetic import generate_from_map                  # noqa: E402
from src.road_network import RoadNetwork                           # noqa: E402

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"


def map_digest():
    return hashlib.sha256(MAP_PATH.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def sample_scan(tmp_path_factory):
    """
    A real point-cloud FILE on disk, generated from the authoritative map
    and written through the .pcd writer, so the import path under test is
    the same one a user's own file takes: open, parse, run.

    Cropped to a quadrant to keep the module fast; the crop is why its road
    graph comes out disconnected, which is itself a useful thing for the
    apply-gate tests to exercise.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        cloud, _truth = generate_from_map(
            network, seed=7, ground_density=1.5,
            area=((100, 100), (500, 500)))
    path = tmp_path_factory.mktemp("scans") / "site.pcd"
    write_pcd(cloud, str(path))
    return path


@pytest.fixture
def service(tmp_path):
    return LidarImportService(storage_dir=str(tmp_path / "candidates"))


# ── file validation ─────────────────────────────────────────────────────

def test_a_missing_file_is_refused_by_name(tmp_path):
    with pytest.raises(ImportValidationError) as caught:
        validate_file(tmp_path / "nothing.pcd")
    assert caught.value.code == "not_found"
    assert "nothing.pcd" in caught.value.message


def test_an_empty_file_is_refused_before_the_reader_sees_it(tmp_path):
    path = tmp_path / "empty.pcd"
    path.write_bytes(b"")
    with pytest.raises(ImportValidationError) as caught:
        validate_file(path)
    assert caught.value.code == "empty_file"


def test_las_is_refused_with_the_reason_it_is_refused(tmp_path):
    path = tmp_path / "survey.las"
    path.write_bytes(b"LASF" + b"\x00" * 512)
    with pytest.raises(ImportValidationError) as caught:
        validate_file(path)
    assert caught.value.code == "unsupported_format"
    # The message has to tell the user what to DO, not merely that it failed.
    assert "convert" in caught.value.message.lower()
    assert ".ply" in caught.value.message or ".pcd" in caught.value.message
    assert caught.value.detail["supported"]


def test_an_unknown_extension_lists_what_is_supported(tmp_path):
    path = tmp_path / "scan.wibble"
    path.write_bytes(b"x" * 64)
    with pytest.raises(ImportValidationError) as caught:
        validate_file(path)
    assert caught.value.code == "unknown_format"
    assert ".pcd" in caught.value.message


def test_a_file_with_no_extension_is_refused(tmp_path):
    path = tmp_path / "scandata"
    path.write_bytes(b"x" * 64)
    with pytest.raises(ImportValidationError) as caught:
        validate_file(path)
    assert caught.value.code == "no_extension"


def test_an_oversized_file_is_refused_on_its_declared_size(tmp_path):
    path = tmp_path / "huge.pcd"
    path.write_bytes(b"x" * 16)
    with pytest.raises(ImportValidationError) as caught:
        validate_file(path, size_bytes=MAX_FILE_BYTES + 1)
    assert caught.value.code == "too_large"


def test_a_supported_file_passes_validation(sample_scan):
    info = validate_file(sample_scan)
    assert info["extension"] == ".pcd"
    assert info["size_bytes"] > 0


def test_garbage_with_a_valid_extension_is_reported_as_unreadable(
        service, tmp_path):
    path = tmp_path / "corrupt.pcd"
    path.write_bytes(b"this is not a point cloud")
    with pytest.raises(ImportValidationError) as caught:
        service.import_file(path)
    assert caught.value.code == "unreadable_file"
    assert "corrupt.pcd" in caught.value.message


def test_a_scan_with_too_few_points_is_refused(service, tmp_path):
    path = tmp_path / "tiny.xyz"
    path.write_text("\n".join(f"{i}.0 {i}.0 0.0" for i in range(10)))
    with pytest.raises(ImportValidationError) as caught:
        service.import_file(path)
    assert caught.value.code == "too_few_points"
    assert str(MIN_POINTS) in caught.value.message


def test_a_scan_in_the_wrong_units_is_refused_as_degenerate(service, tmp_path):
    """
    A metres-vs-millimetres error gives a cloud with plenty of points and a
    few centimetres of extent. That must be named, because the pipeline
    would otherwise run happily and return an environment of zeroes.
    """
    path = tmp_path / "millimetres.xyz"
    rows = [f"{i * 0.001:.6f} {i * 0.001:.6f} 0.0" for i in range(400)]
    path.write_text("\n".join(rows))
    with pytest.raises(ImportValidationError) as caught:
        service.import_file(path)
    assert caught.value.code == "degenerate_extent"
    assert "units" in caught.value.message.lower()


def test_upload_names_are_reduced_to_something_safe():
    assert safe_upload_name("../../etc/passwd.pcd") == "passwd.pcd"
    assert safe_upload_name(r"C:\evil\..\scan.ply") == "scan.ply"
    assert safe_upload_name("") == "upload"
    assert "/" not in safe_upload_name("a/b/c.pcd")


def test_supported_formats_names_both_sides():
    formats = supported_formats()
    assert ".pcd" in formats["supported"]
    assert ".las" in formats["unsupported"]
    assert formats["unsupported"][".las"]


# ── import ──────────────────────────────────────────────────────────────

def test_a_real_file_imports_and_reports_every_promised_statistic(
        service, sample_scan):
    record = service.import_file(sample_scan)
    stats = record.stats

    assert record.status == "IMPORTED"
    # Point count and bounding box.
    assert stats["point_count"] > MIN_POINTS
    box = stats["bounding_box"]
    assert len(box["min"]) == 3 and len(box["max"]) == 3
    assert all(hi >= lo for lo, hi in zip(box["min"], box["max"]))
    # Ground detection.
    assert stats["ground_points"] > 0
    assert stats["ground_points"] <= stats["points_after_preprocessing"]
    # Road regions and objects.
    assert stats["road_regions"] is not None
    assert stats["carriageway_area_m2"] > 0
    assert stats["objects"] is not None
    assert isinstance(stats["objects_by_class"], dict)
    # Generated network.
    assert stats["road_segments"] > 0
    assert stats["lanes"] > 0
    assert stats["intersections"] is not None
    assert stats["graph_nodes"] > 0
    # Timing is measured, not assumed.
    assert stats["pipeline_elapsed_s"] > 0
    assert stats["total_elapsed_s"] >= stats["pipeline_elapsed_s"]


def test_import_records_what_the_scan_could_not_determine(service,
                                                          sample_scan):
    record = service.import_file(sample_scan)
    joined = " ".join(record.notes).lower()
    assert "speed limit" in joined or "signal phase" in joined


def test_a_pipeline_override_is_applied_and_reported(service, sample_scan):
    record = service.import_file(sample_scan, config={"voxel_size": 0.5})
    assert record.pipeline_report["config"]["voxel_size"] == 0.5


def test_an_unknown_pipeline_setting_is_rejected_not_ignored(service,
                                                             sample_scan):
    with pytest.raises(TypeError):
        service.import_file(sample_scan, config={"voxel_siz": 0.5})


# ── preview ─────────────────────────────────────────────────────────────

def test_preview_returns_drawable_geometry_marked_as_a_candidate(
        service, sample_scan):
    record = service.import_file(sample_scan)
    preview = service.preview(record.import_id)

    assert preview["available"] is True
    assert preview["is_candidate_only"] is True
    assert preview["authoritative_map_untouched"] is True
    assert preview["roads"]
    for road in preview["roads"]:
        assert len(road["geometry"]) >= 2
        for point in road["geometry"]:
            assert len(point) == 2
    # Validation travels WITH the preview, so nobody looks at the picture
    # without the caveats.
    assert preview["validation"] is not None


def test_previewing_does_not_apply_anything(service, sample_scan):
    record = service.import_file(sample_scan)
    service.preview(record.import_id)
    assert record.applied is False
    assert record.status == "PREVIEWED"


def test_preview_decimation_keeps_the_last_vertex(service, sample_scan):
    record = service.import_file(sample_scan)
    preview = service.preview(record.import_id, max_points=2)
    for road, original in zip(preview["roads"],
                              record.candidate["roads"]):
        if road["points_total"] > road["points_drawn"]:
            assert road["geometry"][-1] == original["geometry"][-1]


def test_an_unknown_import_id_is_named_not_silently_empty(service):
    with pytest.raises(ImportValidationError) as caught:
        service.preview("nosuchimport")
    assert caught.value.code == "unknown_import"


# ── apply ───────────────────────────────────────────────────────────────

def test_a_candidate_map_never_applies_itself(service, sample_scan):
    """
    The central invariant of this workflow: importing produces a candidate
    and changes nothing. Applying is a separate call.
    """
    record = service.import_file(sample_scan)
    assert record.applied is False
    assert record.status == "IMPORTED"
    assert record.candidate is not None


def test_apply_without_a_callback_changes_nothing(service, sample_scan):
    record = service.import_file(sample_scan)
    result = service.apply(record.import_id)
    # This candidate is refused on its merits before the callback question
    # even arises — which is itself the assertion that matters.
    assert result["applied"] is False
    assert record.applied is False


def test_apply_is_refused_with_a_stated_reason(service, sample_scan):
    record = service.import_file(sample_scan)
    applied_calls = []
    result = service.apply(record.import_id,
                           apply_callback=applied_calls.append)

    assert result["status"] == "refused"
    assert result["applied"] is False
    assert result["code"] in ("structurally_invalid",
                             "not_usable_for_simulation")
    assert result["message"]
    assert result["authoritative_map_untouched"] is True
    # The refusal happens BEFORE the swap, not after it.
    assert applied_calls == []
    assert record.applied is False


def test_a_scan_derived_candidate_is_not_usable_for_simulation(
        service, sample_scan):
    """
    Not a limitation being papered over: a point cloud contains no signal
    plans, sidewalks or spawn points, so a candidate built from one cannot
    drive this simulation. The workflow must say so rather than apply a map
    that would run an empty, signal-less city.
    """
    record = service.import_file(sample_scan)
    validation = record.candidate_validation
    assert validation["usable_for_simulation"] is False
    assert validation["usable_reason"]
    assert set(validation["empty_sections"]) >= {"traffic_signals",
                                                 "spawn_points"}


def test_apply_runs_the_callback_once_every_gate_passes(service,
                                                        sample_scan):
    """
    The positive path, proven against a candidate whose gates are made to
    pass. This is what stops the refusal tests above from passing merely
    because apply() never works.
    """
    record = service.import_file(sample_scan)
    record.candidate_validation = dict(record.candidate_validation,
                                       valid=True,
                                       usable_for_simulation=True,
                                       problems=[], empty_sections=[])
    seen = []

    def callback(candidate):
        seen.append(candidate)
        return {"roads": len(candidate["roads"])}

    result = service.apply(record.import_id, apply_callback=callback)
    assert result["applied"] is True
    assert len(seen) == 1
    assert record.applied is True
    assert record.status == "APPLIED"
    assert result["authoritative_map_untouched"] is True


def test_force_bypasses_usability_but_never_structural_validity(
        service, sample_scan):
    record = service.import_file(sample_scan)
    record.candidate_validation = dict(record.candidate_validation,
                                       valid=False,
                                       usable_for_simulation=False)
    result = service.apply(record.import_id, apply_callback=lambda c: c,
                           force=True)
    assert result["applied"] is False
    assert result["code"] == "structurally_invalid"


# ── the map on disk ─────────────────────────────────────────────────────

def test_the_whole_workflow_leaves_the_authoritative_map_byte_identical(
        service, sample_scan, tmp_path):
    before = map_digest()

    record = service.import_file(sample_scan)
    service.preview(record.import_id)
    service.apply(record.import_id, apply_callback=lambda c: c)
    service.write_candidate(record.import_id, str(tmp_path / "cand.json"))

    assert map_digest() == before


def test_writing_a_candidate_over_the_authoritative_map_raises(
        service, sample_scan):
    record = service.import_file(sample_scan)
    with pytest.raises(ValueError, match="refusing to overwrite"):
        service.write_candidate(record.import_id,
                                str(PROJECT_ROOT / "data" / "maps" /
                                    "keskustori.json"))
    assert MAP_PATH.exists()


def test_a_written_candidate_is_valid_json_carrying_its_own_caveats(
        service, sample_scan, tmp_path):
    record = service.import_file(sample_scan)
    path = service.write_candidate(record.import_id,
                                   str(tmp_path / "candidate.json"))
    candidate = json.loads(Path(path).read_text(encoding="utf-8"))
    assert candidate["roads"]
    assert candidate["metadata"]["not_derived"]
    # It must not masquerade as the authoritative map.
    assert candidate.get("name") != "keskustori"


# ── the store ───────────────────────────────────────────────────────────

def test_the_store_is_bounded_and_keeps_the_newest(sample_scan, tmp_path):
    service = LidarImportService(storage_dir=str(tmp_path), max_records=2)
    first = service.import_file(sample_scan)
    second = service.import_file(sample_scan)
    third = service.import_file(sample_scan)

    ids = [r.import_id for r in service.records()]
    assert ids == [third.import_id, second.import_id]
    with pytest.raises(ImportValidationError):
        service.require(first.import_id)


def test_records_are_newest_first(service, sample_scan):
    first = service.import_file(sample_scan)
    second = service.import_file(sample_scan)
    assert [r.import_id for r in service.records()] == [second.import_id,
                                                        first.import_id]
