"""
Point cloud -> detected objects, for the tick-driven simulated LiDAR.

Input is a PointCloud and the sensor's own pose. Nothing else: no
simulation state, no ground-truth labels. Every detection this module
reports is traceable to a cluster of measured points.

    points
      -> validity filter (finite, inside the configured reach)
      -> ground separation (RANSAC plane on a subsample; falls back to the
         sensor's calibrated ground height if the fit is implausible)
      -> Euclidean clustering in the ground plane (same contract as
         src/lidar/clustering.cluster_euclidean, compiled backend)
      -> roof-strip merge (one object cut into strips by channel spacing)
      -> oriented footprint per cluster (reuses
         src/lidar/detection.oriented_footprint)
      -> partial-view classification
      -> LidarDetection

Why not src/lidar/detection.classify
-----------------------------------
That classifier was written for merged, multi-view survey scans and
requires a full footprint (e.g. a vehicle must measure >= 1.4 m wide). A
single sensor sees one or two faces of a car -- a line or an L -- so a
real car routinely measures 0.1-0.5 m "wide" here. The classifier below
therefore keys on what one viewpoint does measure reliably: the visible
extent along the principal axis and the height of the highest return.

It does NOT use intensity. The intensity channel of the simulated sensor
is a model this project wrote; a classifier tuned on it would mostly be
validating that model. Geometry only, and the confusion that causes is
measured (src/perception/evaluation.py), not assumed away.

The `confidence` on a detection is a HEURISTIC SCORE from point support
and envelope margin, not a calibrated probability. It is reported as such
(`confidence_kind`), and its calibration is measured by the evaluator.
"""

import math
import time
from typing import Any

import numpy as np

from src.lidar.clustering import cluster_euclidean, cluster_indices
from src.lidar.detection import oriented_footprint
from src.lidar.ground import fit_plane_ransac
from src.lidar.point_cloud import PointCloud


VEHICLE = "VEHICLE"
PEDESTRIAN = "PEDESTRIAN"
STATIC_OBSTACLE = "STATIC_OBSTACLE"
UNKNOWN = "UNKNOWN"
CLASSES = (VEHICLE, PEDESTRIAN, STATIC_OBSTACLE, UNKNOWN)

# Nominal car width used to complete a one-face vehicle view (L/I-shape
# completion). Taken from the engine's car footprint so the two agree.
from src.simulation_engine import VEHICLE_DIMENSIONS_M  # noqa: E402
NOMINAL_VEHICLE_WIDTH_M = VEHICLE_DIMENSIONS_M["car"][1]


def _reject_unknown(kwargs, allowed, what):
    unknown = sorted(set(kwargs) - set(allowed))
    if unknown:
        raise TypeError(f"unknown {what} setting(s): {', '.join(unknown)}. "
                        f"Known settings: {', '.join(sorted(allowed))}")


class DetectorConfig:
    __slots__ = ("ground_distance_m", "ground_fit_sample", "ground_iterations",
                 "max_ground_tilt_deg", "cluster_tolerance_m", "min_points",
                 "min_object_height_m", "ped_max_extent_m",
                 "ped_min_height_m", "ped_max_height_m",
                 "veh_min_extent_m", "veh_max_extent_m",
                 "veh_min_height_m", "veh_max_height_m",
                 "static_min_height_m", "static_min_extent_m",
                 "heading_min_elongation", "complete_vehicle_width",
                 "merge_roof_strips", "merge_height_tolerance_m",
                 "merge_gap_factor", "merge_gap_margin_m")

    def __init__(self, **kwargs):
        _reject_unknown(kwargs, self.__slots__, "detector")
        g = kwargs.get
        self.ground_distance_m = float(g("ground_distance_m", 0.20))
        self.ground_fit_sample = int(g("ground_fit_sample", 600))
        self.ground_iterations = int(g("ground_iterations", 40))
        self.max_ground_tilt_deg = float(g("max_ground_tilt_deg", 5.0))
        self.cluster_tolerance_m = float(g("cluster_tolerance_m", 0.9))
        self.min_points = int(g("min_points", 3))
        self.min_object_height_m = float(g("min_object_height_m", 0.5))
        self.ped_max_extent_m = float(g("ped_max_extent_m", 1.3))
        self.ped_min_height_m = float(g("ped_min_height_m", 0.9))
        self.ped_max_height_m = float(g("ped_max_height_m", 2.2))
        self.veh_min_extent_m = float(g("veh_min_extent_m", 1.3))
        self.veh_max_extent_m = float(g("veh_max_extent_m", 14.0))
        self.veh_min_height_m = float(g("veh_min_height_m", 0.9))
        self.veh_max_height_m = float(g("veh_max_height_m", 3.8))
        self.static_min_height_m = float(g("static_min_height_m", 3.8))
        self.static_min_extent_m = float(g("static_min_extent_m", 14.0))
        self.heading_min_elongation = float(g("heading_min_elongation", 0.5))
        self.complete_vehicle_width = bool(g("complete_vehicle_width", True))
        # Roof-strip merge (see _merge_roof_strips).
        self.merge_roof_strips = bool(g("merge_roof_strips", True))
        self.merge_height_tolerance_m = float(g("merge_height_tolerance_m", 0.12))
        self.merge_gap_factor = float(g("merge_gap_factor", 1.5))
        self.merge_gap_margin_m = float(g("merge_gap_margin_m", 0.3))

    def to_dict(self):
        return {name: getattr(self, name) for name in self.__slots__}


class LidarDetection:
    """
    One object detected in one sweep. Map frame (x, z) positions.

    `point_indices` indexes the INPUT cloud, so a UI can walk
    raw points -> cluster -> detection for a selected object.
    """

    __slots__ = ("id", "cls", "size_class", "x", "z", "length", "width",
                 "heading", "heading_observable", "height", "point_count",
                 "confidence", "timestamp", "tick", "sensor_id", "range_m",
                 "completed", "class_reason", "point_indices")

    def __init__(self, **kwargs):
        for name in self.__slots__:
            setattr(self, name, kwargs.get(name))

    @property
    def position(self):
        return (self.x, self.z)

    def to_dict(self):
        return {
            "id": self.id,
            "class": self.cls,
            "size_class": self.size_class,
            "position": [round(self.x, 3), round(self.z, 3)],
            "bbox": {"centre": [round(self.x, 3), round(self.z, 3)],
                     "length_m": round(self.length, 3),
                     "width_m": round(self.width, 3),
                     "heading_rad": (round(self.heading, 4)
                                     if self.heading is not None else None)},
            "heading_rad": (round(self.heading, 4)
                            if self.heading is not None else None),
            "heading_observable": self.heading_observable,
            "height_m": round(self.height, 3),
            "point_count": self.point_count,
            "confidence": round(self.confidence, 3),
            "confidence_kind": "heuristic_score",
            "timestamp": round(self.timestamp, 3),
            "tick": self.tick,
            "sensor_id": self.sensor_id,
            "range_m": round(self.range_m, 2),
            "footprint_completed": self.completed,
            "class_reason": self.class_reason,
        }



def cluster_xy(points, tolerance, min_points):
    """
    Euclidean clustering with EXACTLY the contract of
    src/lidar/clustering.cluster_euclidean (labels ordered by each
    cluster's smallest member index; clusters under `min_points` get -1),
    computed with scipy's compiled connected-components instead of a
    Python union-find loop.

    Why a second implementation: a street-level sweep has ~10^5 point
    pairs within tolerance (building facades are dense), and the offline
    pipeline's per-pair Python loop spent ~0.5 s on each sweep here. The
    equivalence is asserted label-for-label by
    tests/test_perception_lidar.py::test_fast_clustering_matches_reference.
    Falls back to the reference implementation without scipy.
    """
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64), {"clusters": 0, "backend": "none"}
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy import spatial
        tree_type: Any = getattr(spatial, "cKDTree")
    except ImportError:
        cloud = PointCloud(points if points.shape[1] == 3 else np.column_stack(
            [points, np.zeros(n)]))
        return cluster_euclidean(cloud, tolerance=tolerance,
                                 min_points=min_points)
    pairs = tree_type(points).query_pairs(r=tolerance, output_type="ndarray")
    graph = coo_matrix((np.ones(pairs.shape[0], dtype=np.int8),
                        (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _ncomp, comp = connected_components(graph, directed=False)
    # order components by smallest member index
    first = np.full(comp.max() + 1, n, dtype=np.int64)
    np.minimum.at(first, comp, np.arange(n))
    counts = np.bincount(comp)
    keep = counts >= min_points
    order = np.argsort(first)
    new_id = np.full(first.shape[0], -1, dtype=np.int64)
    kept_order = order[keep[order]]
    new_id[kept_order] = np.arange(kept_order.shape[0])
    labels = new_id[comp]
    return labels, {"backend": "csgraph", "tolerance_m": tolerance,
                    "min_points": min_points,
                    "clusters": int(kept_order.shape[0]),
                    "clustered_points": int((labels >= 0).sum()),
                    "noise_points": int((labels < 0).sum()),
                    "rejected_small": int((~keep).sum())}


def classify_partial_view(extent, height, config):
    """
    (class, size_class, reason, margin in [0, 1]) from what one viewpoint
    measures: visible extent (longest footprint axis) and the height of the
    highest return. Most specific first.
    """
    c = config
    if height >= c.static_min_height_m or extent >= c.static_min_extent_m:
        return (STATIC_OBSTACLE, None,
                f"height {height:.2f} m / extent {extent:.2f} m exceed any "
                f"road user", 1.0)
    if (extent <= c.ped_max_extent_m
            and c.ped_min_height_m <= height <= c.ped_max_height_m):
        margin = min(1.0, (c.ped_max_extent_m - extent) / 0.4,
                     (height - c.ped_min_height_m) / 0.3,
                     (c.ped_max_height_m - height) / 0.3)
        return (PEDESTRIAN, None,
                f"extent {extent:.2f} m <= {c.ped_max_extent_m} and height "
                f"{height:.2f} m in person range", max(0.0, margin))
    if (c.veh_min_extent_m < extent <= c.veh_max_extent_m
            and c.veh_min_height_m <= height <= c.veh_max_height_m):
        size = "large" if (height > 2.2 or extent > 7.0) else "car"
        margin = min(1.0, (extent - c.veh_min_extent_m) / 0.6,
                     (height - c.veh_min_height_m) / 0.3)
        return (VEHICLE, size,
                f"extent {extent:.2f} m and height {height:.2f} m fit a "
                f"{size} vehicle", max(0.0, margin))
    return (UNKNOWN, None,
            f"extent {extent:.2f} m / height {height:.2f} m match no class",
            0.0)


# Longest body a road user of a given roof height can have: a prior taken
# from the engine's footprint table (car 4.5 m at 1.5 m high, ambulance
# 6.0 m at 2.5 m, bus 12.0 m / truck 8.0 m at >3 m), with a margin.
def max_body_length_m(top_height_m):
    if top_height_m <= 1.9:
        return 5.2
    if top_height_m <= 2.7:
        return 6.8
    return 12.8


def _merge_roof_strips(groups, pts_xy, heights, origin, sensor_height_m,
                       elevation_step_rad, azimuth_step_rad, config):
    """
    Re-join one object that xy clustering cut into radial strips.

    Why it happens: a beam at elevation e meets a roof of height h at
    horizontal range t = (H - h) / tan(-e). Consecutive channels therefore
    land dt ~= (H - h) * de / sin(e)^2 apart ALONG the ray -- metres, at
    mid range -- while neighbouring azimuths are centimetres apart. A fixed
    Euclidean tolerance small enough to keep neighbouring objects apart
    cuts every roof into strips.

    Two clusters are the same object only if ALL of:
      * their highest returns agree within merge_height_tolerance_m (roof
        returns sit at exactly the object's height) -- widened by one
        channel's vertical spacing when the LOWER cluster is the NEARER
        one, because a near face can top out just below the roof edge;
      * their azimuth spans, as seen from the sensor, overlap;
      * the radial gap between them is within merge_gap_factor x the
        channel spacing expected at that range and height (+ a margin);
      * the merged footprint is no longer than the body-length prior for
        that roof height -- which is what keeps two queued cars apart.
    Uses only measured points and the sensor's own intrinsics.
    """
    ox, oz = origin
    H = sensor_height_m

    def describe(members):
        p = pts_xy[members]
        dx, dz = p[:, 0] - ox, p[:, 1] - oz
        r = np.hypot(dx, dz)
        ang = np.arctan2(dz, dx)
        ref = math.atan2(float(dz.mean()), float(dx.mean()))
        rel = (ang - ref + math.pi) % (2 * math.pi) - math.pi
        return {"members": members, "top": float(heights[members].max()),
                "rmin": float(r.min()), "rmax": float(r.max()),
                "amin": ref + float(rel.min()), "amax": ref + float(rel.max()),
                "ref": ref}

    items = [describe(m) for m in groups]
    merges = 0
    changed = True
    while changed and len(items) > 1:
        changed = False
        for i in range(len(items)):
            a = items[i]
            for j in range(i + 1, len(items)):
                b = items[j]
                top = max(a["top"], b["top"])
                near, far = (a, b) if a["rmin"] <= b["rmin"] else (b, a)
                # A near FACE may top out up to one channel's vertical
                # spacing below the roof edge; a far cluster may not be
                # lower than the near one by more than the base tolerance.
                tol = config.merge_height_tolerance_m
                if near["top"] < far["top"]:
                    tol += near["rmax"] * elevation_step_rad
                if abs(a["top"] - b["top"]) > tol:
                    continue
                if H - top < 0.2:
                    continue                 # roof not visible from here
                # angular overlap (compare in a's reference frame)
                shift = (b["ref"] - a["ref"] + math.pi) % (2 * math.pi) - math.pi
                b_lo = a["ref"] + (b["amin"] - b["ref"]) + shift
                b_hi = a["ref"] + (b["amax"] - b["ref"]) + shift
                if b_lo > a["amax"] + azimuth_step_rad or                         a["amin"] > b_hi + azimuth_step_rad:
                    continue
                gap = max(0.0, max(a["rmin"], b["rmin"])
                          - min(a["rmax"], b["rmax"]))
                t_mid = (min(a["rmax"], b["rmax"])
                         + max(a["rmin"], b["rmin"])) / 2.0
                e = math.atan2(H - top, max(t_mid, 0.1))
                expected = (H - top) * elevation_step_rad / max(
                    math.sin(e) ** 2, 1e-6)
                if gap > config.merge_gap_factor * expected                         + config.merge_gap_margin_m:
                    continue
                members = np.concatenate([a["members"], b["members"]])
                _c, length, _w, _h, _e = oriented_footprint(pts_xy[members])
                if length > max_body_length_m(top):
                    continue
                items[i] = describe(members)
                del items[j]
                merges += 1
                changed = True
                break
            if changed:
                break
    return [it["members"] for it in items], merges


class BackgroundModel:
    """
    Per-ray static background for a FIXED sensor (roadside unit).

    For every (ring, azimuth) ray it keeps the farthest range returned over
    the sweeps seen so far. The static scene -- road surface, facades --
    sits at that range; anything returning clearly NEARER than it
    (by `margin_m`) is foreground. Uses only measurements (the ray indices
    and ranges every spinning LiDAR reports), never ground truth.

    Warm-up: for the first `warmup_sweeps` sweeps it only learns and
    `foreground()` returns None, so the caller runs the full pipeline.
    Known limitation, stated: an object that stands still on one ray for
    the whole warm-up becomes background until something farther is seen
    on that ray (the maximum never decreases, so it recovers as soon as the
    object moves).
    """

    def __init__(self, channels, azimuths, origin, mount_height_m,
                 warmup_sweeps=20, margin_m=0.4):
        self.bg = np.full((channels, azimuths), -np.inf)
        self.origin = origin
        self.mount_height_m = mount_height_m
        self.warmup_sweeps = warmup_sweeps
        self.margin_m = margin_m
        self.sweeps = 0

    def _ranges(self, cloud):
        xyz = cloud.xyz
        return np.sqrt((xyz[:, 0] - self.origin[0]) ** 2
                       + (xyz[:, 1] - self.origin[1]) ** 2
                       + (xyz[:, 2] - self.mount_height_m) ** 2)

    def foreground(self, valid, idx_valid):
        """Boolean mask over `valid` (None during warm-up)."""
        meta = valid.meta
        ring, az = meta.get("ring"), meta.get("azimuth_index")
        if ring is None or az is None:
            return None
        ring = ring[idx_valid]
        az = az[idx_valid]
        r = self._ranges(valid)
        ready = self.sweeps >= self.warmup_sweeps
        mask = r < self.bg[ring, az] - self.margin_m if ready else None
        np.maximum.at(self.bg, (ring, az), r)
        self.sweeps += 1
        return mask


def estimate_ground(cloud, sensor_height_m, config, rng):
    """
    Ground plane from a RANSAC fit on a subsample of low points. Returns
    (height_above_ground (N,), report). Falls back to the calibrated plane
    z = 0 when the fit is implausible (tilted, or too few inliers), and
    says which ran.
    """
    z = cloud.xyz[:, 2]
    n = len(cloud)
    report: dict[str, Any] = {"method": "calibrated", "tilt_deg": None, "inliers": None}
    if n < 50:
        return z.copy(), report
    low = np.nonzero(z < sensor_height_m * 0.5)[0]
    if low.size < 50:
        return z.copy(), report
    take = low if low.size <= config.ground_fit_sample else rng.choice(
        low, config.ground_fit_sample, replace=False)
    plane, inliers, _ = fit_plane_ransac(
        cloud.xyz[take], distance_threshold=config.ground_distance_m,
        iterations=config.ground_iterations, rng=rng)
    if plane is None:
        return z.copy(), report
    a, b, c, d = (float(v) for v in plane)
    if c < 0:
        a, b, c, d = -a, -b, -c, -d
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, c))))
    report["tilt_deg"] = round(tilt, 3)
    report["inliers"] = int(np.asarray(inliers).sum())
    if tilt > config.max_ground_tilt_deg or report["inliers"] < 30:
        return z.copy(), report
    report["method"] = "ransac"
    hag = (cloud.xyz @ np.array([a, b, c]) + d)     # signed distance
    return hag, report


def detect(cloud, sensor_origin, sensor_height_m, sensor_id="lidar",
           timestamp=0.0, tick=0, config=None, rng=None,
           elevation_step_rad=math.radians(32.0 / 31.0),
           azimuth_step_rad=math.radians(0.5), background=None):
    """
    Detect objects in one sweep. Returns (detections, report).

    Args:
        cloud: PointCloud in the LiDAR frame (x, y=map z, z=height).
        sensor_origin: (x, z) of the sensor in the map frame.
        sensor_height_m: mount height (ground prefilter, strip merge).
        elevation_step_rad / azimuth_step_rad: the sensor's channel and
            azimuth spacing -- intrinsics, used by the roof-strip merge.
        rng: numpy Generator for the RANSAC subsample (determinism).
    """
    t0 = time.perf_counter()
    config = config or DetectorConfig()
    rng = rng if rng is not None else np.random.default_rng(0)
    report: dict[str, Any] = {"points_in": len(cloud)}

    xyz = cloud.xyz
    finite = np.all(np.isfinite(xyz), axis=1)
    idx_valid = np.nonzero(finite)[0]
    report["invalid_points"] = int(len(cloud) - idx_valid.size)
    valid = cloud.select(idx_valid) if idx_valid.size != len(cloud) else cloud

    fg = background.foreground(valid, idx_valid) if background is not None else None
    if fg is not None:
        # Fixed sensor with a learned background: everything static (road,
        # facades) is removed per ray, and the sensor's calibrated frame
        # gives height above ground directly -- no plane fit needed.
        idx_valid = idx_valid[fg]
        valid = cloud.select(idx_valid)
        hag = valid.xyz[:, 2].copy()
        ground_report = {"method": "background_subtraction",
                         "background_points": int(fg.size - int(fg.sum())),
                         "tilt_deg": None, "inliers": None}
    else:
        hag, ground_report = estimate_ground(valid, sensor_height_m, config, rng)
    report["ground"] = ground_report
    above = np.nonzero(hag > config.ground_distance_m)[0]
    report["ground_points"] = int(len(valid) - above.size)
    report["object_points"] = int(above.size)

    detections = []
    if above.size:
        flat = np.column_stack([valid.xyz[above, 0], valid.xyz[above, 1],
                                np.zeros(above.size)])
        labels, cluster_report = cluster_xy(
            flat[:, :2], tolerance=config.cluster_tolerance_m,
            min_points=config.min_points)
        report["clustering"] = cluster_report
        heights = hag[above]
        ox, oz = sensor_origin
        too_low = 0
        groups = list(cluster_indices(labels).values())
        merges = 0
        if config.merge_roof_strips and len(groups) > 1:
            groups, merges = _merge_roof_strips(
                groups, flat[:, :2], heights, sensor_origin, sensor_height_m,
                elevation_step_rad, azimuth_step_rad, config)
        report["roof_strip_merges"] = merges
        for members in groups:
            pts = flat[members, :2]
            height = float(heights[members].max())
            if height < config.min_object_height_m:
                too_low += 1
                continue
            centre, length, width, heading, elong = oriented_footprint(pts)
            cls, size, reason, margin = classify_partial_view(
                length, height, config)
            cx, cz = float(centre[0]), float(centre[1])
            completed = False
            if (cls == VEHICLE and config.complete_vehicle_width
                    and width < NOMINAL_VEHICLE_WIDTH_M * 0.6
                    and elong >= config.heading_min_elongation):
                # One visible face: the body lies on the far side of it.
                nx, nz = -math.sin(heading), math.cos(heading)
                if nx * (cx - ox) + nz * (cz - oz) < 0:
                    nx, nz = -nx, -nz
                shift = (NOMINAL_VEHICLE_WIDTH_M - width) / 2.0
                cx += nx * shift
                cz += nz * shift
                width = NOMINAL_VEHICLE_WIDTH_M
                completed = True
            n = int(members.shape[0])
            support = 1.0 - math.exp(-n / 10.0)
            confidence = support * (0.5 + 0.5 * margin) if cls != UNKNOWN \
                else support * 0.3
            observable = (elong >= config.heading_min_elongation
                          and length >= 1.0)
            detections.append(LidarDetection(
                id=f"{sensor_id}:{tick}:{len(detections)}",
                cls=cls, size_class=size, x=cx, z=cz,
                length=float(length), width=float(width),
                heading=float(heading) if observable else None,
                heading_observable=bool(observable), height=height,
                point_count=n, confidence=float(confidence),
                timestamp=float(timestamp), tick=tick, sensor_id=sensor_id,
                range_m=math.hypot(cx - ox, cz - oz), completed=completed,
                class_reason=reason,
                point_indices=idx_valid[above[members]],
            ))
        report["dropped_too_low"] = too_low
    else:
        report["clustering"] = {"clusters": 0}
        report["dropped_too_low"] = 0

    by_class: dict[str, int] = {}
    for d in detections:
        by_class[d.cls] = by_class.get(d.cls, 0) + 1
    report["detections"] = len(detections)
    report["by_class"] = dict(sorted(by_class.items()))
    report["detect_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return detections, report
