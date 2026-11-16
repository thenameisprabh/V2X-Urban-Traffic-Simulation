"""
Turning clusters into described objects, and giving them a class.

Detection here means: fit an oriented footprint to each cluster, measure
it, and assign the class whose size envelope it falls in. That is a
geometric classifier, not a learned one, and it is stated as such
everywhere it is reported. It is enough for the job this pipeline has —
deciding what belongs in a simulation environment — and it has a property
a learned detector would not: every decision is traceable to three
measured numbers, so a wrong classification can be explained.

Class envelopes are taken from the dimensions the simulation itself uses
for its agents (see VEHICLE_DIMENSIONS in src/simulation_engine.py) and
from ordinary urban object sizes, with deliberate overlap handled by
testing the most specific class first.
"""

from typing import Any, cast

import math

import numpy as np

from .clustering import cluster_indices


# ── class envelopes ─────────────────────────────────────────────────────
# (name, min_len, max_len, min_wid, max_wid, min_hgt, max_hgt)
# Ordered most-specific first; the first envelope a cluster fits wins.
CLASS_ENVELOPES = (
    # A standing person: small footprint, roughly human height.
    ("pedestrian", 0.20, 1.20, 0.20, 1.20, 0.90, 2.30),
    # Bicycles and scooters: long and very narrow, person-height.
    ("cyclist",    1.20, 2.40, 0.20, 0.90, 0.90, 2.20),
    # Passenger cars, vans (simulation car = 4.5 x 2.0 m).
    ("vehicle",    3.00, 6.20, 1.40, 2.60, 1.20, 2.40),
    # Buses, trucks, trams (simulation bus = 11.0 x 2.6 m).
    ("large_vehicle", 6.20, 20.00, 2.00, 3.20, 2.40, 4.60),
    # Street furniture: bollards, posts, signals, poles, bins.
    ("street_furniture", 0.10, 1.60, 0.10, 1.60, 0.40, 6.00),
    # Trees: wide crown, tall.
    ("vegetation", 1.50, 12.00, 1.50, 12.00, 2.50, 25.00),
    # Anything with a large footprint and real height is structure.
    ("building",   4.00, 1e6, 4.00, 1e6, 3.00, 1e6),
)

# Classes that the simulation treats as moving agents rather than scenery.
DYNAMIC_CLASSES = frozenset({"vehicle", "large_vehicle", "pedestrian",
                             "cyclist"})


class DetectedObject:
    """
    One clustered object with its measured geometry and assigned class.

    Attributes:
        cluster_id: stable id from the clustering stage.
        centroid: (x, y, z) mean of the cluster's points.
        footprint_centre: (x, y) centre of the oriented bounding box.
        length/width: oriented footprint dimensions, metres, length >= width.
        height: z extent above the local ground height, metres.
        heading_rad: orientation of the footprint's long axis, radians,
            measured from +x towards +y. Meaningless for round objects; the
            `heading_confidence` says how elongated the object actually is.
        point_count: how many points supported this detection.
        classification: the assigned class name, or "unknown".
        class_reason: the human-readable reason it got that class.
    """

    __slots__ = ("cluster_id", "centroid", "footprint_centre", "length",
                 "width", "height", "heading_rad", "heading_confidence",
                 "point_count", "classification", "class_reason",
                 "ground_z", "z_min", "z_max")

    def __init__(self, **kwargs):
        for name in self.__slots__:
            setattr(self, name, kwargs.get(name))

    @property
    def is_dynamic(self):
        return self.classification in DYNAMIC_CLASSES

    def to_dict(self):
        return {
            "cluster_id":      self.cluster_id,
            "classification":  self.classification,
            "class_reason":    self.class_reason,
            "centroid":        [round(float(v), 3) for v in self.centroid],
            "footprint_centre": [round(float(v), 3)
                                 for v in self.footprint_centre],
            "length_m":        round(float(self.length), 3),
            "width_m":         round(float(self.width), 3),
            "height_m":        round(float(self.height), 3),
            "heading_rad":     round(float(self.heading_rad), 4),
            "heading_deg":     round(math.degrees(self.heading_rad), 2),
            "heading_confidence": round(float(self.heading_confidence), 3),
            "point_count":     int(self.point_count),
            "ground_z":        (round(float(self.ground_z), 3)
                                if self.ground_z is not None else None),
            "z_range":         [round(float(self.z_min), 3),
                                round(float(self.z_max), 3)],
        }

    def __repr__(self):
        return (f"DetectedObject({self.classification}, "
                f"{self.length:.1f}x{self.width:.1f}x{self.height:.1f} m, "
                f"{self.point_count} pts)")


def oriented_footprint(points_xy):
    """
    Minimum-area-ish oriented bounding box of a 2D point set, via principal
    component analysis of the footprint.

    PCA rather than true rotating-calipers minimum-area: for the vehicle-
    and pedestrian-shaped clusters this pipeline cares about, the principal
    axis *is* the direction of travel, which is the number the simulation
    needs. Returns (centre_xy, length, width, heading_rad, elongation),
    where `elongation` (0..1) says how much to trust the heading — a round
    cluster has no meaningful long axis and gets a value near 0.
    """
    points_xy = np.asarray(points_xy, dtype=np.float64)
    if points_xy.shape[0] < 2:
        centre = (points_xy.mean(axis=0) if points_xy.size
                  else np.zeros(2))
        return tuple(centre), 0.0, 0.0, 0.0, 0.0

    centroid = points_xy.mean(axis=0)
    centred = points_xy - centroid
    covariance = np.cov(centred, rowvar=False)
    if not np.all(np.isfinite(covariance)):
        return tuple(centroid), 0.0, 0.0, 0.0, 0.0
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    axes = eigenvectors[:, order]

    projected = centred @ axes
    lo = projected.min(axis=0)
    hi = projected.max(axis=0)
    extent = hi - lo
    length, width = float(extent[0]), float(extent[1])
    if width > length:                     # keep length >= width
        length, width = width, length
        axes = axes[:, ::-1]
        projected = centred @ axes
        lo, hi = projected.min(axis=0), projected.max(axis=0)

    centre = centroid + axes @ ((lo + hi) / 2.0)
    heading = math.atan2(float(axes[1, 0]), float(axes[0, 0]))
    # Normalise heading to [0, pi): a footprint's long axis is undirected.
    if heading < 0:
        heading += math.pi
    elongation = 0.0 if length <= 1e-9 else 1.0 - (width / length)
    return tuple(centre), length, width, heading, elongation


def classify(length, width, height):
    """
    Assign a class from measured dimensions. Returns (name, reason).

    Reports "unknown" rather than forcing a class: an object that matches
    nothing is a finding about the scene or the clustering tolerance, and
    hiding it inside the nearest class would make the detection counts
    meaningless.
    """
    for (name, min_l, max_l, min_w, max_w, min_h, max_h) in CLASS_ENVELOPES:
        if (min_l <= length <= max_l and min_w <= width <= max_w
                and min_h <= height <= max_h):
            return name, (f"{length:.2f}x{width:.2f}x{height:.2f} m fits "
                          f"{name} envelope "
                          f"[{min_l}-{max_l} x {min_w}-{max_w} x "
                          f"{min_h}-{max_h}]")
    return "unknown", (f"{length:.2f}x{width:.2f}x{height:.2f} m matches no "
                       f"class envelope")


def detect_objects(cloud, labels, ground_height=None, min_height=0.15):
    """
    Describe and classify every cluster.

    Args:
        cloud: the non-ground cloud the labels refer to.
        labels: cluster labels from clustering.cluster_euclidean.
        ground_height: either a scalar ground z, a callable taking (x, y)
            and returning ground z, or None to use each cluster's own
            lowest point (the honest default when no ground model exists).
        min_height: clusters shorter than this are dropped as surface
            residue, and counted in the report.

    Returns:
        (objects, report)
    """
    objects = []
    dropped_flat = 0
    for cluster_id, index in cluster_indices(labels).items():
        points = cloud.xyz[index]
        z_min = float(points[:, 2].min())
        z_max = float(points[:, 2].max())
        ground_height_fn: Any = ground_height
        if callable(ground_height_fn):
            base = cast(float, ground_height_fn(
                float(cast(Any, points[:, 0].mean())),
                float(cast(Any, points[:, 1].mean()))))
        elif ground_height is not None:
            base = float(cast(Any, ground_height))
        else:
            base = z_min
        height = z_max - base
        if height < min_height:
            dropped_flat += 1
            continue

        centre, length, width, heading, elongation = oriented_footprint(
            points[:, :2])
        name, reason = classify(length, width, height)
        objects.append(DetectedObject(
            cluster_id=int(cluster_id),
            centroid=tuple(float(v) for v in points.mean(axis=0)),
            footprint_centre=tuple(float(v) for v in centre),
            length=length, width=width, height=height,
            heading_rad=heading, heading_confidence=elongation,
            point_count=int(index.shape[0]),
            classification=name, class_reason=reason,
            ground_z=base, z_min=z_min, z_max=z_max,
        ))

    counts = {}
    for obj in objects:
        counts[obj.classification] = counts.get(obj.classification, 0) + 1
    report = {
        "objects":          len(objects),
        "dropped_too_flat": dropped_flat,
        "by_class":         dict(sorted(counts.items())),
        "unknown":          counts.get("unknown", 0),
        "min_height_m":     min_height,
    }
    return objects, report
