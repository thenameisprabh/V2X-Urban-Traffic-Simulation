"""
The point-cloud container every stage of the LiDAR pipeline passes around.

Deliberately small: an (N, 3) float array of XYZ plus optional per-point
attributes, and a `source` string recording where the points came from.
Nothing here knows about roads, vehicles or the simulation — that mapping
happens later, in `environment.py`, so the ingestion stages stay testable
against arbitrary point data.

Coordinate convention
---------------------
Points are stored as (x, y, z) with **z up**, which is what every common
point-cloud format uses. The Keskustori simulation map instead uses a
planar (x, z) ground frame with its own `z` meaning *northing*, not height
(see data/maps/keskustori.json — its `bounds` are min_x/max_x/min_z/max_z
across a flat 1110 x 1180 m city). The conversion between the two happens
once, explicitly, in `environment.EnvironmentModel.to_simulation_frame`;
everything upstream of that stays in honest LiDAR coordinates.
"""

import numpy as np


class PointCloud:
    """
    An immutable-by-convention point cloud.

    Attributes:
        xyz: (N, 3) float64 array of point coordinates, z up, metres.
        intensity: (N,) float array, or None when the source had none.
        source: human-readable provenance string (a file path, or a
            description such as "synthetic:keskustori").
        meta: free-form dict of whatever the loader knew about the file.
    """

    __slots__ = ("xyz", "intensity", "source", "meta")

    def __init__(self, xyz, intensity=None, source="unknown", meta=None):
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(
                f"point cloud must be (N, 3); got {xyz.shape}")
        self.xyz = xyz
        if intensity is not None:
            intensity = np.asarray(intensity, dtype=np.float64).reshape(-1)
            if intensity.shape[0] != xyz.shape[0]:
                raise ValueError(
                    f"intensity has {intensity.shape[0]} values for "
                    f"{xyz.shape[0]} points")
        self.intensity = intensity
        self.source = source
        self.meta = dict(meta or {})

    # ── basic properties ────────────────────────────────────────────────

    def __len__(self):
        return int(self.xyz.shape[0])

    @property
    def count(self):
        return len(self)

    @property
    def x(self):
        return self.xyz[:, 0]

    @property
    def y(self):
        return self.xyz[:, 1]

    @property
    def z(self):
        return self.xyz[:, 2]

    def bounds(self):
        """((min_x, min_y, min_z), (max_x, max_y, max_z)); zeros if empty."""
        if len(self) == 0:
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        lo = self.xyz.min(axis=0)
        hi = self.xyz.max(axis=0)
        return (tuple(float(v) for v in lo), tuple(float(v) for v in hi))

    def extent(self):
        """(dx, dy, dz) of the bounding box."""
        lo, hi = self.bounds()
        return tuple(float(h - l) for l, h in zip(lo, hi))

    def centroid(self):
        if len(self) == 0:
            return (0.0, 0.0, 0.0)
        return tuple(float(v) for v in self.xyz.mean(axis=0))

    # ── derivation ──────────────────────────────────────────────────────

    def select(self, mask, source_suffix=None):
        """
        A new cloud containing only the points selected by `mask` (a boolean
        array or an index array). Provenance is carried forward so a report
        can still say which file a filtered cloud came from.
        """
        mask = np.asarray(mask)
        xyz = self.xyz[mask]
        intensity = self.intensity[mask] if self.intensity is not None else None
        source = self.source
        if source_suffix:
            source = f"{source}|{source_suffix}"
        return PointCloud(xyz, intensity=intensity, source=source,
                          meta=dict(self.meta))

    def summary(self):
        lo, hi = self.bounds()
        return {
            "points":   len(self),
            "source":   self.source,
            "bounds":   {"min": [round(v, 3) for v in lo],
                         "max": [round(v, 3) for v in hi]},
            "extent_m": [round(v, 3) for v in self.extent()],
            "has_intensity": self.intensity is not None,
        }

    def __repr__(self):
        return f"PointCloud({len(self)} pts, source={self.source!r})"


def merge(clouds, source="merged"):
    """Concatenate several clouds into one. Intensity is kept only if every
    input has it, so a merged cloud never carries half-fabricated values."""
    clouds = [c for c in clouds if c is not None]
    if not clouds:
        return PointCloud(np.zeros((0, 3)), source=source)
    xyz = np.vstack([c.xyz for c in clouds])
    if all(c.intensity is not None for c in clouds):
        intensity = np.concatenate([c.intensity for c in clouds])
    else:
        intensity = None
    return PointCloud(xyz, intensity=intensity, source=source)
