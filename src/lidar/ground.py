"""
Ground segmentation: separating the drivable/walkable surface from
everything standing on it.

Two methods, because they fail in different ways and a research pipeline
should be able to say which one produced a result:

    `grid`   Divide the XY plane into cells, take the lowest point in each
             cell as local ground height, and keep points within a
             tolerance of it. Handles gently sloping and uneven terrain,
             which a single plane cannot. Fails where a cell contains only
             the roof of something (no ground return at all).

    `ransac` Fit one dominant plane by RANSAC. Exact on genuinely flat
             ground and gives an explicit plane equation, which the map
             builder can use as the reference surface. Fails on hills and
             on scenes where a large facade or car park roof out-votes the
             road.

Both return (ground_cloud, non_ground_cloud, report). The report carries
the numbers that let a reader judge the split — inlier fraction, residuals,
plane normal — rather than just asserting it worked.
"""
from typing import Any

import numpy as np

from .point_cloud import PointCloud


def segment_ground_grid(cloud, cell_size=1.0, height_tolerance=0.25,
                        max_slope_ratio=0.35):
    """
    Grid-minimum ground segmentation.

    Args:
        cell_size: XY cell edge, metres. Must be comfortably smaller than
            the objects being separated (a 4.5 m car over 1 m cells leaves
            several cells of clear road around it) and larger than the
            point spacing, or cells come up empty.
        height_tolerance: how far above its cell's minimum a point may sit
            and still be ground. Covers road camber, kerb chamfer and
            range noise.
        max_slope_ratio: cells whose minimum sits more than this times
            `cell_size` above the *neighbourhood* minimum are treated as
            having no true ground return (they are on top of something),
            so their points are not admitted as ground.
    """
    if len(cloud) == 0:
        empty = PointCloud(np.zeros((0, 3)), source=cloud.source)
        return empty, empty, {"method": "grid", "ground": 0, "non_ground": 0}

    xy = cloud.xyz[:, :2]
    origin = xy.min(axis=0)
    cells = np.floor((xy - origin) / cell_size).astype(np.int64)
    nx = int(cells[:, 0].max()) + 1
    ny = int(cells[:, 1].max()) + 1
    flat = cells[:, 0] * ny + cells[:, 1]

    # Minimum height per cell, via a scatter-min over the flat index.
    cell_min = np.full(nx * ny, np.inf)
    np.minimum.at(cell_min, flat, cloud.xyz[:, 2])

    # Neighbourhood minimum, so a cell sitting entirely on a roof is
    # recognised by how far its floor is above the ground around it.
    grid = cell_min.reshape(nx, ny)
    finite = np.isfinite(grid)
    padded = np.where(finite, grid, np.inf)
    neighbourhood = padded.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.roll(np.roll(padded, dx, axis=0), dy, axis=1)
            neighbourhood = np.minimum(neighbourhood, shifted)
    # `grid` and `neighbourhood` are +inf in empty cells, and inf - inf is
    # NaN; compute the rise only where both sides are finite so an empty
    # neighbourhood cannot raise a warning or produce a NaN comparison.
    with np.errstate(invalid="ignore"):
        rise = np.where(finite & np.isfinite(neighbourhood),
                        grid - neighbourhood, 0.0)
    elevated = rise > (max_slope_ratio * cell_size)
    cell_is_ground = finite & ~elevated

    point_cell_min = cell_min[flat]
    mask = (
        cell_is_ground.reshape(-1)[flat]
        & (cloud.xyz[:, 2] <= point_cell_min + height_tolerance)
    )

    ground = cloud.select(mask, source_suffix="ground")
    non_ground = cloud.select(~mask, source_suffix="nonground")
    report: dict[str, Any] = {
        "method":            "grid",
        "cell_size_m":       cell_size,
        "height_tolerance_m": height_tolerance,
        "cells_total":       int(finite.sum()),
        "cells_elevated":    int((elevated & finite).sum()),
        "ground":            len(ground),
        "non_ground":        len(non_ground),
        "ground_fraction":   round(len(ground) / len(cloud), 4),
        "ground_z_mean":     (round(float(ground.xyz[:, 2].mean()), 4)
                              if len(ground) else None),
    }
    return ground, non_ground, report


def fit_plane_ransac(points, distance_threshold=0.15, iterations=200,
                     rng=None):
    """
    Fit a plane ax + by + cz + d = 0 to `points` by RANSAC.

    Returns (plane, inlier_mask, report). `plane` is a length-4 array with
    a unit normal. Deterministic when given a seeded rng — reproducibility
    is a requirement of every experiment in this project, and an
    unseeded RANSAC would make the map built from a scan differ run to run.
    """
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    if n < 3:
        return None, np.zeros(n, dtype=bool), {
            "method": "ransac", "skipped": "fewer than 3 points"}
    rng = rng if rng is not None else np.random.default_rng(0)

    best_plane = None
    best_inliers = np.zeros(n, dtype=bool)
    best_count = 0
    for _ in range(iterations):
        idx = rng.choice(n, size=3, replace=False)
        p0, p1, p2 = points[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue                      # degenerate (collinear) sample
        normal = normal / norm
        d = -float(normal @ p0)
        distance = np.abs(points @ normal + d)
        inliers = distance <= distance_threshold
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers
            best_plane = np.array([normal[0], normal[1], normal[2], d])

    if best_plane is None:
        return None, best_inliers, {"method": "ransac",
                                    "skipped": "no valid sample"}

    # Refine on the winning consensus set: the three-point plane is only a
    # hypothesis; the least-squares fit over all its inliers is the answer.
    inlier_points = points[best_inliers]
    centroid = inlier_points.mean(axis=0)
    _u, _s, vt = np.linalg.svd(inlier_points - centroid, full_matrices=False)
    normal = vt[-1]
    normal = normal / np.linalg.norm(normal)
    if normal[2] < 0:
        normal = -normal                  # keep the normal pointing up
    d = -float(normal @ centroid)
    plane = np.array([normal[0], normal[1], normal[2], d])
    distance = np.abs(points @ normal + d)
    inliers = distance <= distance_threshold

    report: dict[str, Any] = {
        "method":               "ransac",
        "iterations":           iterations,
        "distance_threshold_m": distance_threshold,
        "inliers":              int(inliers.sum()),
        "inlier_fraction":      round(float(inliers.mean()), 4),
        "plane":                [round(float(v), 6) for v in plane],
        "normal_tilt_deg":      round(float(
            np.degrees(np.arccos(min(1.0, abs(float(normal[2])))))), 3),
        "rms_residual_m":       round(float(
            np.sqrt((distance[inliers] ** 2).mean())), 5) if inliers.any() else None,
    }
    return plane, inliers, report


def segment_ground_ransac(cloud, distance_threshold=0.15, iterations=200,
                          seed=0):
    """RANSAC ground segmentation over a whole cloud."""
    if len(cloud) == 0:
        empty = PointCloud(np.zeros((0, 3)), source=cloud.source)
        return empty, empty, {"method": "ransac", "ground": 0, "non_ground": 0}
    plane, inliers, report = fit_plane_ransac(
        cloud.xyz, distance_threshold=distance_threshold,
        iterations=iterations, rng=np.random.default_rng(seed))
    ground = cloud.select(inliers, source_suffix="ground")
    non_ground = cloud.select(~inliers, source_suffix="nonground")
    report.update({
        "ground":          len(ground),
        "non_ground":      len(non_ground),
        "ground_fraction": round(len(ground) / len(cloud), 4),
        "seed":            seed,
    })  # type: ignore[arg-type]
    return ground, non_ground, report


def segment_ground(cloud, method="grid", **kwargs):
    """Dispatch to a named ground-segmentation method."""
    if method == "grid":
        return segment_ground_grid(cloud, **kwargs)
    if method == "ransac":
        return segment_ground_ransac(cloud, **kwargs)
    raise ValueError(f"unknown ground segmentation method {method!r}; "
                     "expected 'grid' or 'ransac'")
