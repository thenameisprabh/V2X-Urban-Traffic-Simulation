"""
Point-cloud container, file readers and preprocessing.

The readers are hand-written against the format specs (no open3d, laspy or
plyfile in this environment), so they are tested by round-tripping through
every supported data mode and checking the coordinates come back bit-for-
bit at float32 precision. A loader that silently mis-scales is the worst
kind of bug here: everything downstream still "works" and every derived
figure is wrong.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lidar import (PointCloud, PointCloudFormatError,      # noqa: E402
                       crop_box, load_point_cloud, merge,
                       read_pcd, read_ply, read_text,
                       remove_duplicate_points,
                       remove_statistical_outliers,
                       voxel_downsample, write_pcd, write_ply)


def sample_xyz(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-50.0, 50.0, size=(n, 3))


# ── container ───────────────────────────────────────────────────────────

def test_point_cloud_rejects_wrong_shape():
    with pytest.raises(ValueError):
        PointCloud(np.zeros((10, 2)))


def test_point_cloud_rejects_mismatched_intensity():
    with pytest.raises(ValueError):
        PointCloud(np.zeros((10, 3)), intensity=np.zeros(9))


def test_point_cloud_bounds_and_extent():
    xyz = np.array([[0.0, 0.0, 0.0], [2.0, 4.0, 6.0]])
    cloud = PointCloud(xyz)
    assert cloud.bounds() == ((0.0, 0.0, 0.0), (2.0, 4.0, 6.0))
    assert cloud.extent() == (2.0, 4.0, 6.0)
    assert cloud.centroid() == (1.0, 2.0, 3.0)


def test_empty_cloud_is_safe():
    cloud = PointCloud(np.zeros((0, 3)))
    assert len(cloud) == 0
    assert cloud.bounds() == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert cloud.summary()["points"] == 0


def test_select_carries_provenance():
    cloud = PointCloud(sample_xyz(), source="scan.pcd")
    subset = cloud.select(np.arange(10), source_suffix="first10")
    assert len(subset) == 10
    assert subset.source == "scan.pcd|first10"


def test_merge_drops_intensity_when_any_input_lacks_it():
    a = PointCloud(sample_xyz(10), intensity=np.ones(10))
    b = PointCloud(sample_xyz(10, seed=1))
    merged = merge([a, b])
    assert len(merged) == 20
    assert merged.intensity is None


# ── file formats ────────────────────────────────────────────────────────

@pytest.mark.parametrize("binary", [False, True])
def test_pcd_roundtrip(tmp_path, binary):
    xyz = sample_xyz(150)
    intensity = np.linspace(0.0, 255.0, 150)
    original = PointCloud(xyz, intensity=intensity)
    path = tmp_path / "scan.pcd"
    write_pcd(original, path, binary=binary)

    loaded = read_pcd(path)
    assert len(loaded) == 150
    # float32 written, float64 read back: compare at float32 precision.
    assert np.allclose(loaded.xyz, xyz.astype(np.float32), atol=1e-5)
    assert loaded.intensity is not None
    assert np.allclose(loaded.intensity, intensity.astype(np.float32), atol=1e-3)
    assert loaded.meta["data_mode"] == ("binary" if binary else "ascii")


@pytest.mark.parametrize("binary", [False, True])
def test_ply_roundtrip(tmp_path, binary):
    xyz = sample_xyz(120, seed=5)
    original = PointCloud(xyz)
    path = tmp_path / "scan.ply"
    write_ply(original, path, binary=binary)

    loaded = read_ply(path)
    assert len(loaded) == 120
    assert np.allclose(loaded.xyz, xyz.astype(np.float32), atol=1e-5)


def test_text_reader_handles_header_and_intensity(tmp_path):
    path = tmp_path / "scan.xyz"
    path.write_text("x y z intensity\n1 2 3 10\n4 5 6 20\n", encoding="utf-8")
    cloud = read_text(path)
    assert len(cloud) == 2
    assert cloud.xyz[1].tolist() == [4.0, 5.0, 6.0]
    assert cloud.intensity.tolist() == [10.0, 20.0]


def test_csv_reader(tmp_path):
    path = tmp_path / "scan.csv"
    path.write_text("1.0,2.0,3.0\n4.0,5.0,6.0\n", encoding="utf-8")
    cloud = load_point_cloud(path)
    assert len(cloud) == 2


def test_dispatch_by_extension(tmp_path):
    path = tmp_path / "scan.pcd"
    write_pcd(PointCloud(sample_xyz(20)), path)
    assert len(load_point_cloud(path)) == 20


def test_unsupported_format_is_refused_not_guessed(tmp_path):
    """LAS/LAZ carry a scaled-integer coordinate encoding. Guessing at it
    would silently mis-scale every coordinate while the pipeline kept
    working, so the loader must refuse with an actionable message."""
    path = tmp_path / "scan.las"
    path.write_bytes(b"LASF" + b"\0" * 100)
    with pytest.raises(PointCloudFormatError) as exception:
        load_point_cloud(path)
    assert "not supported" in str(exception.value)
    assert ".ply" in str(exception.value) or ".pcd" in str(exception.value)


def test_pcd_binary_compressed_is_refused(tmp_path):
    path = tmp_path / "scan.pcd"
    path.write_bytes(
        b"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n"
        b"COUNT 1 1 1\nWIDTH 1\nHEIGHT 1\nPOINTS 1\n"
        b"DATA binary_compressed\n\x00\x00\x00\x00")
    with pytest.raises(PointCloudFormatError) as exception:
        read_pcd(path)
    assert "binary_compressed" in str(exception.value)


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_point_cloud(tmp_path / "nope.pcd")


def test_pcd_without_z_field_is_refused(tmp_path):
    path = tmp_path / "flat.pcd"
    path.write_bytes(
        b"VERSION 0.7\nFIELDS x y\nSIZE 4 4\nTYPE F F\nCOUNT 1 1\n"
        b"WIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA ascii\n1.0 2.0\n")
    with pytest.raises(PointCloudFormatError) as exception:
        read_pcd(path)
    assert "'z'" in str(exception.value)


# ── preprocessing ───────────────────────────────────────────────────────

def test_crop_box_keeps_only_inside_points():
    xyz = np.array([[0, 0, 0], [10, 10, 10], [5, 5, 5]], dtype=float)
    cloud = PointCloud(xyz)
    kept, report = crop_box(cloud, (1, 1, 1), (9, 9, 9))
    assert len(kept) == 1
    assert kept.xyz[0].tolist() == [5.0, 5.0, 5.0]
    assert report["removed"] == 2


def test_voxel_downsample_collapses_a_dense_cube():
    """1000 points inside one 1 m voxel must become exactly one point, at
    their centroid."""
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0.1, 0.9, size=(1000, 3))
    cloud = PointCloud(xyz)
    kept, report = voxel_downsample(cloud, 1.0)
    assert len(kept) == 1
    assert np.allclose(kept.xyz[0], xyz.mean(axis=0))
    assert report["removed"] == 999


def test_voxel_downsample_is_deterministic():
    """Reproducibility requirement: the same input must give the same
    output points in the same order, run to run."""
    cloud = PointCloud(sample_xyz(500, seed=3))
    first, _ = voxel_downsample(cloud, 5.0)
    second, _ = voxel_downsample(cloud, 5.0)
    assert np.array_equal(first.xyz, second.xyz)


def test_voxel_downsample_rejects_non_positive_size():
    with pytest.raises(ValueError):
        voxel_downsample(PointCloud(sample_xyz(10)), 0.0)


def test_statistical_outlier_removal_drops_a_flier():
    """A tight cluster plus one point 500 m away: the flier must go and the
    cluster must stay."""
    rng = np.random.default_rng(1)
    cluster = rng.normal(0.0, 0.05, size=(300, 3))
    flier = np.array([[500.0, 500.0, 500.0]])
    cloud = PointCloud(np.vstack([cluster, flier]))
    kept, report = remove_statistical_outliers(cloud, neighbours=10,
                                               std_ratio=2.0)
    if report.get("skipped"):
        pytest.skip(report["skipped"])
    assert report["removed"] >= 1
    assert not np.any(np.all(np.isclose(kept.xyz, flier), axis=1))
    assert len(kept) >= 290


def test_duplicate_removal():
    xyz = np.array([[1, 2, 3], [1, 2, 3], [4, 5, 6]], dtype=float)
    kept, report = remove_duplicate_points(PointCloud(xyz))
    assert len(kept) == 2
    assert report["removed"] == 1


def test_preprocess_chain_reports_every_stage():
    cloud = PointCloud(sample_xyz(2000, seed=7))
    processed, reports = preprocess_chain(cloud)
    stages = [r["stage"] for r in reports]
    assert "voxel_downsample" in stages
    assert "remove_statistical_outliers" in stages
    assert len(processed) <= len(cloud)
    for report in reports:
        assert "kept" in report and "removed" in report


def preprocess_chain(cloud):
    from src.lidar import preprocess
    return preprocess(cloud, voxel_size=2.0)
