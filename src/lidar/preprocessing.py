"""
Point-cloud preprocessing: cropping, downsampling and outlier removal.

Every function takes a PointCloud and returns a new one, together with a
small dict describing what it removed. Those dicts are what make the
pipeline *measurable* — a stage that silently drops 90 % of the points is
the difference between a working detector and a broken one, and the only
way to see it is to count.
"""

import numpy as np
from typing import Any

from .point_cloud import PointCloud


def crop_box(cloud, min_xyz=None, max_xyz=None):
    """
    Keep only points inside an axis-aligned box. Either bound may be None
    (or contain None per axis) to leave that side unbounded.
    """
    if len(cloud) == 0:
        return cloud, {"stage": "crop_box", "removed": 0, "kept": 0}
    mask = np.ones(len(cloud), dtype=bool)
    for axis in range(3):
        lo = None if min_xyz is None else min_xyz[axis]
        hi = None if max_xyz is None else max_xyz[axis]
        if lo is not None:
            mask &= cloud.xyz[:, axis] >= lo
        if hi is not None:
            mask &= cloud.xyz[:, axis] <= hi
    kept = cloud.select(mask, source_suffix="cropped")
    return kept, {"stage": "crop_box", "removed": len(cloud) - len(kept),
                  "kept": len(kept)}


def voxel_downsample(cloud, voxel_size):
    """
    Replace all points inside each `voxel_size` cube with their centroid.

    This is the standard first step of any LiDAR pipeline: it bounds the
    cost of everything downstream and, more importantly, makes point
    density roughly uniform, which is what lets a fixed clustering radius
    mean the same thing near the sensor and far from it.

    Implemented with a lexicographic sort over integer voxel indices rather
    than a dict, so the result is deterministic and independent of hash
    ordering — a reproducibility requirement, not an optimisation.
    """
    if voxel_size <= 0:
        raise ValueError("voxel_size must be positive")
    if len(cloud) == 0:
        return cloud, {"stage": "voxel_downsample", "voxel_size": voxel_size,
                       "removed": 0, "kept": 0}

    keys = np.floor(cloud.xyz / voxel_size).astype(np.int64)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    sorted_keys = keys[order]
    sorted_xyz = cloud.xyz[order]

    # Boundaries between runs of identical voxel keys.
    changed = np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)
    starts = np.concatenate(([0], np.nonzero(changed)[0] + 1))
    counts = np.diff(np.concatenate((starts, [len(sorted_keys)])))

    sums = np.add.reduceat(sorted_xyz, starts, axis=0)
    centroids = sums / counts[:, None]

    intensity = None
    if cloud.intensity is not None:
        sorted_i = cloud.intensity[order]
        intensity = np.add.reduceat(sorted_i, starts) / counts

    kept = PointCloud(centroids, intensity=intensity,
                      source=f"{cloud.source}|voxel{voxel_size}",
                      meta=dict(cloud.meta))
    return kept, {"stage": "voxel_downsample", "voxel_size": voxel_size,
                  "removed": len(cloud) - len(kept), "kept": len(kept)}


def remove_statistical_outliers(cloud, neighbours=12, std_ratio=2.0):
    """
    Drop points whose mean distance to their `neighbours` nearest points is
    more than `std_ratio` standard deviations above the cloud-wide mean —
    the classic statistical outlier filter, which removes the sparse
    "flying pixels" a LiDAR returns off edges, rain and glass.

    Requires scipy's cKDTree. If scipy is unavailable the cloud is returned
    unchanged with `"skipped": "scipy unavailable"` in the report, rather
    than silently pretending the filter ran.
    """
    if len(cloud) <= neighbours:
        return cloud, {"stage": "remove_statistical_outliers",
                       "removed": 0, "kept": len(cloud),
                       "skipped": "too few points"}
    try:
        from scipy import spatial
        tree_type: Any = getattr(spatial, "cKDTree")
    except ImportError:
        return cloud, {"stage": "remove_statistical_outliers",
                       "removed": 0, "kept": len(cloud),
                       "skipped": "scipy unavailable"}

    tree = tree_type(cloud.xyz)
    # k+1 because the first neighbour of a point is itself.
    distances, _ = tree.query(cloud.xyz, k=neighbours + 1, workers=-1)
    mean_distance = distances[:, 1:].mean(axis=1)
    threshold = mean_distance.mean() + std_ratio * mean_distance.std()
    mask = mean_distance <= threshold
    kept = cloud.select(mask, source_suffix="denoised")
    return kept, {"stage": "remove_statistical_outliers",
                  "neighbours": neighbours, "std_ratio": std_ratio,
                  "threshold_m": round(float(threshold), 4),
                  "removed": len(cloud) - len(kept), "kept": len(kept)}


def remove_duplicate_points(cloud, tolerance=1e-6):
    """Drop exactly-coincident points (common after merging several scans)."""
    if len(cloud) == 0:
        return cloud, {"stage": "remove_duplicate_points", "removed": 0,
                       "kept": 0}
    keys = np.round(cloud.xyz / max(tolerance, 1e-12)).astype(np.int64)
    _unique, index = np.unique(keys, axis=0, return_index=True)
    index.sort()
    kept = cloud.select(index, source_suffix="deduped")
    return kept, {"stage": "remove_duplicate_points",
                  "removed": len(cloud) - len(kept), "kept": len(kept)}


def preprocess(cloud, voxel_size=0.25, crop_min=None, crop_max=None,
               denoise=True, neighbours=12, std_ratio=2.0):
    """
    Run the standard preprocessing chain and return (cloud, [reports]).

    Order matters: crop first (cheapest way to lose the most points),
    downsample second (so the outlier filter's fixed neighbour count means
    something consistent), denoise last.
    """
    reports = []
    if crop_min is not None or crop_max is not None:
        cloud, report = crop_box(cloud, crop_min, crop_max)
        reports.append(report)
    if voxel_size and voxel_size > 0:
        cloud, report = voxel_downsample(cloud, voxel_size)
        reports.append(report)
    if denoise:
        cloud, report = remove_statistical_outliers(
            cloud, neighbours=neighbours, std_ratio=std_ratio)
        reports.append(report)
    return cloud, reports
