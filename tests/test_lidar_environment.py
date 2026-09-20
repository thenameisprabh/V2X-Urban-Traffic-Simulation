"""
End-to-end LiDAR reconstruction against the authoritative map.

Every figure asserted here is measured against ground truth that is known
exactly, because the scan was generated *from* the map the simulation uses
(src/lidar/synthetic.py). Thresholds are set from measured behaviour with
headroom, not from whatever the current run happens to produce — a test
that asserts today's number to three decimals is a changelog, not a test.
"""

import contextlib
import io
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork                          # noqa: E402
from src.lidar import (PipelineConfig, build_candidate_map,       # noqa: E402
                       run_pipeline, split_surface_by_kerb,
                       validate_candidate_map, write_candidate_map)
from src.lidar.synthetic import (GENERATOR_LIMITATIONS,           # noqa: E402
                                 generate_from_map)
from src.lidar.validation import validate                         # noqa: E402

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"


@pytest.fixture(scope="module")
def road_network():
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
    return network


@pytest.fixture(scope="module")
def city_scan(road_network):
    """One full-city synthetic scan with three vehicles and two pedestrians
    at known positions, and the pipeline result for it."""
    vehicles = [
        {"id": "gt_car_n", "position": [197.5, 150.0],
         "heading_rad": math.pi / 2, "length": 4.5, "width": 2.0,
         "height": 1.55},
        {"id": "gt_car_s", "position": [202.5, 260.0],
         "heading_rad": -math.pi / 2, "length": 4.5, "width": 2.0,
         "height": 1.55},
        {"id": "gt_bus", "position": [240.0, 197.5], "heading_rad": 0.0,
         "length": 11.0, "width": 2.6, "height": 3.2},
    ]
    pedestrians = [{"id": "gt_ped_a", "position": [193.5, 220.0]},
                   {"id": "gt_ped_b", "position": [206.5, 240.0]}]
    cloud, truth = generate_from_map(
        road_network, seed=7, ground_density=4.0,
        vehicles=vehicles, pedestrians=pedestrians)
    result = run_pipeline(cloud, PipelineConfig(
        voxel_size=0.25, denoise=False, cluster_tolerance=0.6))
    return cloud, truth, result


# ── generator honesty ───────────────────────────────────────────────────

def test_synthetic_scan_declares_its_limitations(city_scan):
    """A figure from synthetic data must never be quotable as a field
    measurement. The limitations travel with the cloud, into the
    environment's provenance, into the validation report."""
    cloud, _truth, result = city_scan
    assert cloud.meta["generator"].endswith("generate_from_map")
    assert cloud.meta["limitations"] == list(GENERATOR_LIMITATIONS)
    assert any("SYNTHETIC SCAN" in note for note in result.environment.notes)


def test_synthetic_scan_is_reproducible(road_network):
    a, _ = generate_from_map(road_network, seed=5, ground_density=1.0)
    b, _ = generate_from_map(road_network, seed=5, ground_density=1.0)
    assert len(a) == len(b)
    assert np.array_equal(a.xyz, b.xyz)


def test_different_seeds_give_different_scans(road_network):
    a, _ = generate_from_map(road_network, seed=1, ground_density=1.0)
    b, _ = generate_from_map(road_network, seed=2, ground_density=1.0)
    assert not np.array_equal(a.xyz[:100], b.xyz[:100])


# ── pipeline stages ─────────────────────────────────────────────────────

def test_pipeline_reports_every_stage(city_scan):
    """The run must be explainable: every stage says what it did to how
    many points."""
    _cloud, _truth, result = city_scan
    stages = [s["stage"] for s in result.report["stages"]]
    for required in ("load", "voxel_downsample", "ground_segmentation",
                     "clustering", "detection", "kerb_split", "surface_grid",
                     "carriageway_grid", "road_graph", "markings"):
        assert required in stages, stages
    assert result.report["points_in"] > 0
    assert result.report["elapsed_s"] > 0


def test_kerb_split_separates_footway_at_the_right_height(city_scan):
    """The generator puts footway 0.12 m proud of the carriageway. The
    split must recover that step, not some fraction of it -- a cell-level
    split measured 0.085 m because a 1 m cell averages across the kerb."""
    _cloud, _truth, result = city_scan
    carriageway, footway, report = split_surface_by_kerb(result.ground_cloud)
    assert report["carriageway_points"] > 0
    assert report["footway_points"] > 0
    assert 0.09 <= report["median_footway_elevation_m"] <= 0.18, report
    assert len(carriageway) + len(footway) == len(result.ground_cloud)


def test_marking_extraction_needs_intensity(road_network):
    """No intensity channel means no marking detection -- and the reason
    must be recorded, not silently reported as zero markings."""
    from src.lidar.environment import extract_markings_by_intensity
    from src.lidar import PointCloud
    plain = PointCloud(np.zeros((10, 3)))
    markings, report = extract_markings_by_intensity(plain)
    assert markings == []
    assert "intensity" in report["skipped"]


# ── measured accuracy ───────────────────────────────────────────────────

def test_all_known_vehicles_are_detected_and_located(city_scan):
    _cloud, truth, result = city_scan
    report = validate(result, truth)["objects"]["vehicles"]
    assert report["truth_count"] == 3
    assert report["matched"] == 3, report["missed_ids"]
    assert report["false_positives"] == 0
    assert report["position_error_max_m"] < 0.5
    assert report["heading_error_deg_max"] < 10.0
    assert report["length_error_m_max"] < 0.6


def test_pedestrians_are_detected(city_scan):
    _cloud, truth, result = city_scan
    report = validate(result, truth)["objects"]["pedestrians"]
    assert report["truth_count"] == 2
    assert report["matched"] == 2, report["missed_ids"]
    assert report["position_error_max_m"] < 0.5


def test_road_centrelines_land_on_the_real_roads(city_scan):
    """Extracted centrelines must sit on the map's actual road centrelines.
    Measured median error is ~0.5 m; the bound allows for the 1 m surface
    raster plus polyline simplification."""
    _cloud, truth, result = city_scan
    report = validate(result, truth)["centreline_error"]
    assert report["samples"] > 100
    assert report["median_error_m"] < 1.5, report
    assert report["within_2m"] > 0.90, report


def test_road_network_coverage_is_near_complete(city_scan):
    """The complement of centreline error: did the reconstruction find all
    sixteen streets, or one street very accurately."""
    _cloud, truth, result = city_scan
    report = validate(result, truth)["centreline_coverage"]
    assert report["covered_fraction"] > 0.90, report
    assert report["roads_fully_covered"] >= report["roads_total"] - 2, report


def test_extracted_road_graph_is_connected(city_scan):
    """Safety invariant 13 (no invalid map connectivity), applied to the
    reconstruction: a network with unreachable streets cannot drive a
    simulation."""
    _cloud, _truth, result = city_scan
    graph = result.environment.road_graph
    assert graph is not None
    assert graph.is_connected(), graph.summary()


def test_carriageway_area_is_close_to_truth(city_scan):
    """Rasterising strips into square cells dilates them, so a positive
    bias is expected; a large one would mean footway leaked in."""
    _cloud, truth, result = city_scan
    report = validate(result, truth)["surface"]
    assert 0.0 <= report["error_fraction"] < 0.25, report


def test_painted_crossings_are_found(city_scan):
    _cloud, truth, result = city_scan
    report = validate(result, truth)["crossings"]
    assert report["crossings_truth"] > 0
    assert report["recall"] > 0.85, report["missed_ids"]


def test_validation_report_carries_provenance(city_scan):
    _cloud, truth, result = city_scan
    provenance = validate(result, truth)["provenance"]
    assert provenance["synthetic"] is True
    assert provenance["limitations"]
    assert provenance["config"]["voxel_size"] == 0.25


# ── candidate map ───────────────────────────────────────────────────────

def test_candidate_map_is_structurally_valid_and_connected(city_scan):
    _cloud, _truth, result = city_scan
    candidate, build_report = build_candidate_map(result.environment)
    assert candidate is not None
    assert build_report["roads"] > 0

    validation = validate_candidate_map(candidate)
    assert validation["problems"] == [], validation["problems"]
    assert validation["connected"], validation


def test_candidate_map_admits_what_it_cannot_know(city_scan):
    """A scan carries no signal plans, speed limits or spawn points. The
    candidate must leave them absent and say so, not fill them with
    defaults that would read as measurements."""
    _cloud, _truth, result = city_scan
    candidate, _report = build_candidate_map(result.environment)

    assert candidate["traffic_signals"] == []
    assert candidate["spawn_points"] == []
    assert candidate["sidewalks"] == []
    not_derived = candidate["metadata"]["not_derived"]
    assert any("signal" in item for item in not_derived)
    assert any("speed limit" in item for item in not_derived)
    for road in candidate["roads"]:
        assert road["speed_limit"] == 0          # 0 = unknown, not 50
    for intersection in candidate["intersections"]:
        assert intersection["phases"] == []
        assert intersection["traffic_signal_id"] is None

    validation = validate_candidate_map(candidate)
    assert validation["usable_for_simulation"] is False
    assert "traffic_signals" in validation["empty_sections"]


def test_candidate_map_lane_geometry_is_consistent(city_scan):
    _cloud, _truth, result = city_scan
    candidate, _report = build_candidate_map(result.environment)
    for road in candidate["roads"]:
        assert len(road["lanes"]) >= 2
        assert len(road["lanes"]) % 2 == 0      # no unmeasurable direction split
        for lane in road["lanes"]:
            assert len(lane["centerline"]) == len(road["geometry"])
            assert lane["width"] > 0


def test_candidate_map_refuses_to_overwrite_the_authoritative_map(city_scan,
                                                                  tmp_path):
    """The single-authoritative-map rule, enforced in code. A scan must
    never be able to replace data/maps/keskustori.json."""
    _cloud, _truth, result = city_scan
    candidate, _report = build_candidate_map(result.environment)

    with pytest.raises(ValueError) as exception:
        write_candidate_map(candidate, "data/maps/keskustori.json")
    assert "authoritative" in str(exception.value)

    # ...but writing elsewhere is fine.
    written = write_candidate_map(candidate, tmp_path / "candidate.json")
    assert Path(written).is_file()


def test_authoritative_map_is_untouched_by_a_full_run(city_scan):
    """Belt and braces: after generating, reconstructing and building a
    candidate, the real map file must be byte-identical."""
    before = MAP_PATH.read_bytes()
    _cloud, _truth, result = city_scan
    build_candidate_map(result.environment)
    assert MAP_PATH.read_bytes() == before


# ── degradation ─────────────────────────────────────────────────────────

def test_pipeline_survives_an_empty_cloud():
    """"This scan yielded nothing" is a result the caller needs to see, not
    an exception to swallow."""
    from src.lidar import PointCloud
    result = run_pipeline(PointCloud(np.zeros((0, 3)), source="empty"))
    assert result.environment is not None
    assert result.report["objects"] == 0
    assert result.report["points_in"] == 0


def test_noise_and_dropout_degrade_gracefully(road_network):
    """A noisier, sparser scan should still find the vehicle, with worse
    numbers -- not crash, and not silently report the same accuracy."""
    vehicles = [{"id": "gt_car", "position": [197.5, 150.0],
                 "heading_rad": math.pi / 2, "length": 4.5, "width": 2.0,
                 "height": 1.55}]
    cloud, truth = generate_from_map(
        road_network, seed=13, ground_density=4.0, vehicles=vehicles,
        range_noise_m=0.06, dropout=0.35,
        area=((150, 100), (260, 220)))
    result = run_pipeline(cloud, PipelineConfig(
        voxel_size=0.25, denoise=False, cluster_tolerance=0.7))
    report = validate(result, truth)["objects"]["vehicles"]
    assert report["matched"] == 1, report["missed_ids"]
    assert report["position_error_max_m"] < 1.0
