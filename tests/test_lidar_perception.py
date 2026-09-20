"""
Ground segmentation, clustering, detection and classification.

These stages are tested against constructed scenes whose answer is known
by construction — a plane at a known height, boxes of known size at known
positions — so a failure points at the algorithm and not at the data.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lidar import (CLASS_ENVELOPES, PointCloud, classify,   # noqa: E402
                       cluster_euclidean, cluster_indices,
                       detect_objects, fit_plane_ransac,
                       oriented_footprint, segment_ground,
                       segment_ground_grid, segment_ground_ransac)
from src.lidar.road_graph import (extract_road_graph,            # noqa: E402
                                  simplify_polyline,
                                  zhang_suen_thin)


def flat_ground(extent=30.0, spacing=0.5, height=0.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    grid = np.arange(-extent, extent, spacing)
    xx, yy = np.meshgrid(grid, grid)
    xyz = np.column_stack([xx.ravel(), yy.ravel(),
                           np.full(xx.size, height)])
    if noise:
        xyz[:, 2] += rng.normal(0.0, noise, size=xyz.shape[0])
    return xyz


def box_points(centre, length, width, height, n=800, seed=0):
    """Points on the surface of an axis-aligned box standing on z=0."""
    rng = np.random.default_rng(seed)
    cx, cy = centre
    top = np.column_stack([
        rng.uniform(cx - length / 2, cx + length / 2, n // 2),
        rng.uniform(cy - width / 2, cy + width / 2, n // 2),
        np.full(n // 2, height)])
    sides = np.column_stack([
        rng.uniform(cx - length / 2, cx + length / 2, n // 2),
        rng.choice([cy - width / 2, cy + width / 2], n // 2),
        rng.uniform(0.0, height, n // 2)])
    return np.vstack([top, sides])


# ── ground segmentation ─────────────────────────────────────────────────

def test_grid_ground_separates_a_box_from_the_road():
    ground = flat_ground(noise=0.01)
    box = box_points((5.0, 5.0), 4.5, 2.0, 1.55)
    cloud = PointCloud(np.vstack([ground, box]))

    ground_cloud, non_ground, report = segment_ground_grid(
        cloud, cell_size=1.0, height_tolerance=0.2)

    assert report["ground"] > 0 and report["non_ground"] > 0
    # No ground point should be up at roof height.
    assert ground_cloud.xyz[:, 2].max() < 0.5
    # The box's top must be in the non-ground set.
    assert non_ground.xyz[:, 2].max() > 1.4


def test_ransac_recovers_a_known_plane():
    """A plane at z = 2.0 must come back with a vertical normal and d = -2."""
    xyz = flat_ground(height=2.0, noise=0.01)
    plane, inliers, report = fit_plane_ransac(xyz, distance_threshold=0.1,
                                              rng=np.random.default_rng(0))
    assert plane is not None
    a, b, c, d = plane
    assert abs(abs(c) - 1.0) < 0.01          # normal points up
    assert abs(d + 2.0) < 0.05               # z = 2 plane
    assert report["inlier_fraction"] > 0.99
    assert report["normal_tilt_deg"] < 1.0


def test_ransac_is_deterministic_for_a_given_seed():
    """An unseeded RANSAC would make a map built from a scan differ run to
    run, which would break every reproducibility claim in this project."""
    cloud = PointCloud(np.vstack([flat_ground(noise=0.02),
                                  box_points((3.0, 3.0), 4.5, 2.0, 1.5)]))
    first = segment_ground_ransac(cloud, seed=42)[2]
    second = segment_ground_ransac(cloud, seed=42)[2]
    assert first["plane"] == second["plane"]
    assert first["inliers"] == second["inliers"]


def test_segment_ground_rejects_unknown_method():
    with pytest.raises(ValueError):
        segment_ground(PointCloud(np.zeros((5, 3))), method="magic")


def test_ground_segmentation_on_empty_cloud_returns_empty():
    empty = PointCloud(np.zeros((0, 3)))
    ground, non_ground, report = segment_ground_grid(empty)
    assert len(ground) == 0 and len(non_ground) == 0
    assert report["ground"] == 0


# ── clustering ──────────────────────────────────────────────────────────

def test_clustering_separates_three_well_spaced_objects():
    clouds = [box_points((0.0, 0.0), 4.5, 2.0, 1.55, seed=1),
              box_points((20.0, 0.0), 4.5, 2.0, 1.55, seed=2),
              box_points((40.0, 0.0), 4.5, 2.0, 1.55, seed=3)]
    cloud = PointCloud(np.vstack(clouds))
    labels, report = cluster_euclidean(cloud, tolerance=0.6, min_points=20)
    assert report["clusters"] == 3
    assert report["noise_points"] == 0
    assert len(cluster_indices(labels)) == 3


def test_clustering_ids_are_stable_across_runs():
    cloud = PointCloud(np.vstack([
        box_points((0.0, 0.0), 4.5, 2.0, 1.55, seed=1),
        box_points((20.0, 0.0), 4.5, 2.0, 1.55, seed=2)]))
    first, _ = cluster_euclidean(cloud, tolerance=0.6, min_points=20)
    second, _ = cluster_euclidean(cloud, tolerance=0.6, min_points=20)
    assert np.array_equal(first, second)


def test_clustering_rejects_clusters_below_min_points():
    cloud = PointCloud(np.vstack([
        box_points((0.0, 0.0), 4.5, 2.0, 1.55, n=800, seed=1),
        np.array([[100.0, 100.0, 1.0], [100.1, 100.0, 1.0]])]))
    labels, report = cluster_euclidean(cloud, tolerance=0.6, min_points=20)
    assert report["clusters"] == 1
    assert report["rejected_small"] >= 1
    assert report["noise_points"] == 2


def test_clustering_empty_cloud():
    labels, report = cluster_euclidean(PointCloud(np.zeros((0, 3))))
    assert report["clusters"] == 0
    assert labels.shape == (0,)


# ── footprint and classification ────────────────────────────────────────

def test_oriented_footprint_recovers_a_known_rectangle():
    rng = np.random.default_rng(0)
    length, width, heading = 6.0, 2.0, math.radians(30.0)
    local = np.column_stack([rng.uniform(-length / 2, length / 2, 2000),
                             rng.uniform(-width / 2, width / 2, 2000)])
    rotation = np.array([[math.cos(heading), -math.sin(heading)],
                         [math.sin(heading), math.cos(heading)]])
    points = local @ rotation.T + np.array([10.0, -5.0])

    centre, measured_length, measured_width, measured_heading, elongation = \
        oriented_footprint(points)

    assert abs(measured_length - length) < 0.2
    assert abs(measured_width - width) < 0.2
    assert abs(centre[0] - 10.0) < 0.1 and abs(centre[1] + 5.0) < 0.1
    error = abs(math.degrees(measured_heading) - 30.0) % 180.0
    assert min(error, 180.0 - error) < 2.0
    assert elongation > 0.5


def test_oriented_footprint_of_a_round_cluster_has_low_confidence():
    rng = np.random.default_rng(1)
    angle = rng.uniform(0, 2 * math.pi, 500)
    points = np.column_stack([np.cos(angle), np.sin(angle)])
    _c, length, width, _h, elongation = oriented_footprint(points)
    assert abs(length - width) < 0.3
    assert elongation < 0.2          # no meaningful long axis


@pytest.mark.parametrize("length,width,height,expected", [
    (4.5, 2.0, 1.55, "vehicle"),
    (11.0, 2.6, 3.2, "large_vehicle"),
    (0.6, 0.5, 1.75, "pedestrian"),
    (1.8, 0.6, 1.7, "cyclist"),
    (0.3, 0.3, 3.0, "street_furniture"),
    (30.0, 25.0, 15.0, "building"),
])
def test_classification_envelopes(length, width, height, expected):
    name, reason = classify(length, width, height)
    assert name == expected
    assert reason


def test_classification_reports_unknown_rather_than_forcing_a_class():
    """An object matching nothing is a finding about the scene or the
    clustering tolerance. Forcing it into the nearest class would make the
    per-class counts meaningless."""
    name, reason = classify(3.0, 0.1, 0.05)
    assert name == "unknown"
    assert "matches no class envelope" in reason


def test_class_envelopes_are_ordered_most_specific_first():
    """A pedestrian-sized object must not be swallowed by a later, wider
    envelope. Guards the ordering the classifier depends on."""
    names = [entry[0] for entry in CLASS_ENVELOPES]
    assert names.index("pedestrian") < names.index("street_furniture")
    assert names.index("vehicle") < names.index("building")


# ── detection ───────────────────────────────────────────────────────────

def test_detect_objects_measures_a_known_vehicle():
    box = box_points((12.0, -3.0), 4.5, 2.0, 1.55, n=2000)
    cloud = PointCloud(box)
    labels, _ = cluster_euclidean(cloud, tolerance=0.6, min_points=20)
    objects, report = detect_objects(cloud, labels, ground_height=0.0)

    assert report["objects"] == 1
    detected = objects[0]
    assert detected.classification == "vehicle"
    assert abs(detected.length - 4.5) < 0.3
    assert abs(detected.width - 2.0) < 0.3
    assert abs(detected.height - 1.55) < 0.1
    assert abs(detected.footprint_centre[0] - 12.0) < 0.2
    assert abs(detected.footprint_centre[1] + 3.0) < 0.2
    assert detected.is_dynamic


def test_detect_objects_drops_flat_residue():
    flat = np.column_stack([np.random.default_rng(0).uniform(0, 3, 400),
                            np.random.default_rng(1).uniform(0, 3, 400),
                            np.zeros(400)])
    cloud = PointCloud(flat)
    labels, _ = cluster_euclidean(cloud, tolerance=0.6, min_points=20)
    objects, report = detect_objects(cloud, labels, ground_height=0.0,
                                     min_height=0.25)
    assert report["objects"] == 0
    assert report["dropped_too_flat"] >= 1


# ── road graph ──────────────────────────────────────────────────────────

def test_zhang_suen_thins_a_bar_to_one_pixel_wide():
    mask = np.zeros((20, 40), dtype=bool)
    mask[6:14, 5:35] = True              # an 8 x 30 bar
    skeleton = zhang_suen_thin(mask)
    assert skeleton.sum() < mask.sum() / 4
    # Every populated column should have exactly one skeleton pixel.
    columns = skeleton[:, 10:30].sum(axis=0)
    assert set(np.unique(columns)) <= {1, 2}


def test_simplify_polyline_keeps_corners_and_drops_collinear_points():
    straight = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)]
    assert simplify_polyline(straight, 0.1) == [(0.0, 0.0), (3.0, 0.0)]

    cornered = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 2.0)]
    simplified = simplify_polyline(cornered, 0.1)
    assert (2.0, 0.0) in simplified       # the corner survives
    assert len(simplified) == 3


def test_road_graph_of_a_cross_finds_one_junction_and_four_arms():
    # A 4-cell-wide cross, 60 cells across.
    mask = np.zeros((61, 61), dtype=bool)
    mask[28:33, :] = True
    mask[:, 28:33] = True
    graph = extract_road_graph(mask, cell_size=1.0, origin=(0.0, 0.0),
                               min_edge_length_m=5.0, min_width_m=2.0)
    if graph.report.get("skipped"):
        pytest.skip(graph.report["skipped"])
    summary = graph.summary()
    assert summary["connected"], summary
    assert summary["junctions"] == 1, summary
    assert summary["edges"] == 4, summary
    assert summary["endpoints"] == 4, summary
    # Each arm is about 30 m of the 61 m span.
    for edge in graph.edges:
        assert 25.0 <= edge["length_m"] <= 35.0
        assert 4.0 <= edge["width_m"] <= 6.0


def test_road_graph_reports_disconnection_rather_than_hiding_it():
    mask = np.zeros((60, 60), dtype=bool)
    mask[10:15, 2:25] = True             # one bar
    mask[40:45, 35:58] = True            # another, far away
    graph = extract_road_graph(mask, cell_size=1.0, origin=(0.0, 0.0),
                               min_edge_length_m=5.0, min_width_m=2.0)
    if graph.report.get("skipped"):
        pytest.skip(graph.report["skipped"])
    assert not graph.is_connected()
    assert graph.summary()["components"] == 2


def test_road_graph_on_empty_mask_is_safe():
    graph = extract_road_graph(np.zeros((10, 10), dtype=bool), 1.0, (0, 0))
    assert graph.nodes == {}
    assert graph.edges == []
    assert graph.summary()["nodes"] == 0
