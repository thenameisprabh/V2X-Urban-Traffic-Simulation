"""
The intermediate environment representation: RAW -> PROCESSED -> VALIDATED
ENVIRONMENT -> SIMULATION MAP.

`EnvironmentModel` is the "validated environment" stage. It is deliberately
*between* the point cloud and the simulation map, because the simulation's
map is authoritative and must never be overwritten from noisy raw returns
(see data/maps/keskustori.json and this project's single-authoritative-map
rule). Everything a scan can support lives here, with its measurement
attached; `map_builder.py` then decides what of it is good enough to become
a map.

What this stage can and cannot derive
-------------------------------------
Derivable from a ground-classified urban scan, and implemented:
    * a drivable-surface occupancy grid and its height field;
    * road corridors as connected components of that surface, with area,
      extent and orientation;
    * corridor centrelines, by distance-transform ridge extraction;
    * painted road markings, where the scan carries intensity (paint
      retroreflects far more strongly than asphalt — this is how real
      road-marking extraction works, not a convenience);
    * static obstacles, vehicles and pedestrians, from `detection.py`.

NOT derivable from geometry alone, and therefore left empty with a stated
reason rather than invented:
    * lane counts and lane boundaries where no lane marking was detected;
    * signal phase plans, speed limits, street names, right-of-way rules;
    * the difference between a footway and a shared surface, absent a kerb
      return.

Coordinate frames
-----------------
The cloud is in LiDAR convention (x east, y north, **z up**). The
simulation map is a planar frame whose second axis is called `z` and means
northing (see data/maps/keskustori.json). `to_simulation_frame` performs
that one conversion explicitly: sim_x = lidar_x, sim_z = lidar_y, with
lidar_z (height) retained separately as `elevation`.
"""

from typing import Any

import math

import numpy as np


class EnvironmentModel:
    """
    A scan-derived description of one urban area.

    Attributes:
        bounds: ((min_x, min_y), (max_x, max_y)) in LiDAR ground coordinates.
        cell_size: metres per occupancy-grid cell.
        surface_mask: (nx, ny) bool — cell contains drivable/walkable ground.
        height_field: (nx, ny) float — mean ground height per cell, NaN where
            no ground return landed.
        corridors: list of RoadCorridor.
        markings: list of dicts describing detected painted markings.
        objects: list of detection.DetectedObject.
        notes: list of strings recording what could NOT be derived and why.
        provenance: dict describing the scan and the settings that made this.
    """

    def __init__(self, bounds, cell_size, surface_mask, height_field,
                 origin, corridors=None, markings=None, objects=None,
                 notes=None, provenance=None, crs="local_sim_metres",
                 carriageway_mask=None, footway_mask=None, road_graph=None):
        self.bounds = bounds
        self.cell_size = cell_size
        self.surface_mask = surface_mask
        # Carriageway and footway, split at the kerb. `carriageway_mask`
        # falls back to the whole surface when the split was not run, so a
        # caller never has to guess; `footway_mask` stays None in that case
        # rather than pretending an empty pavement was measured.
        self.carriageway_mask = (carriageway_mask if carriageway_mask is not None
                                 else surface_mask)
        self.footway_mask = footway_mask
        # RoadGraph (nodes/edges/connectivity), or None when not extracted.
        self.road_graph = road_graph
        self.height_field = height_field
        self.origin = origin              # world (x, y) of cell (0, 0)
        self.corridors = list(corridors or [])
        self.markings = list(markings or [])
        self.objects = list(objects or [])
        self.notes = list(notes or [])
        self.provenance = dict(provenance or {})
        self.crs = crs

    # ── geometry helpers ────────────────────────────────────────────────

    def cell_to_world(self, ix, iy):
        """Centre of cell (ix, iy) in LiDAR ground coordinates."""
        return (self.origin[0] + (ix + 0.5) * self.cell_size,
                self.origin[1] + (iy + 0.5) * self.cell_size)

    def world_to_cell(self, x, y):
        return (int(math.floor((x - self.origin[0]) / self.cell_size)),
                int(math.floor((y - self.origin[1]) / self.cell_size)))

    @property
    def surface_area_m2(self):
        return float(self.surface_mask.sum()) * self.cell_size ** 2

    @property
    def carriageway_area_m2(self):
        return float(self.carriageway_mask.sum()) * self.cell_size ** 2

    @property
    def footway_area_m2(self):
        if self.footway_mask is None:
            return None
        return float(self.footway_mask.sum()) * self.cell_size ** 2

    def objects_of_class(self, *names):
        wanted = set(names)
        return [o for o in self.objects if o.classification in wanted]

    @property
    def dynamic_objects(self):
        return [o for o in self.objects if o.is_dynamic]

    @property
    def static_objects(self):
        return [o for o in self.objects if not o.is_dynamic]

    # ── frame conversion ────────────────────────────────────────────────

    @staticmethod
    def to_simulation_frame(x, y):
        """
        LiDAR ground (x east, y north) -> simulation map (x, z).

        The simulation's `z` is a planar northing, not a height. Keeping
        this as one named function means the flip is stated once and can be
        pointed at, instead of being re-derived (and occasionally
        transposed) at every call site.
        """
        return (float(x), float(y))

    # ── reporting ───────────────────────────────────────────────────────

    def summary(self):
        by_class = {}
        for obj in self.objects:
            by_class[obj.classification] = by_class.get(obj.classification, 0) + 1
        return {
            "crs":               self.crs,
            "bounds":            {"min": [round(v, 2) for v in self.bounds[0]],
                                  "max": [round(v, 2) for v in self.bounds[1]]},
            "cell_size_m":       self.cell_size,
            "grid_shape":        list(self.surface_mask.shape),
            "surface_cells":     int(self.surface_mask.sum()),
            "surface_area_m2":   round(self.surface_area_m2, 1),
            "carriageway_area_m2": round(self.carriageway_area_m2, 1),
            "footway_area_m2":   (round(self.footway_area_m2, 1)
                                  if self.footway_area_m2 is not None else None),
            "road_graph":        (self.road_graph.summary()
                                  if self.road_graph else None),
            "corridors":         len(self.corridors),
            "corridor_detail":   [c.to_dict() for c in self.corridors],
            "markings":          len(self.markings),
            "objects":           len(self.objects),
            "objects_by_class":  dict(sorted(by_class.items())),
            "dynamic_objects":   len(self.dynamic_objects),
            "static_objects":    len(self.static_objects),
            "notes":             list(self.notes),
            "provenance":        dict(self.provenance),
        }


class RoadCorridor:
    """
    One connected stretch of drivable surface, with a centreline.

    `centreline` is a list of (x, y) in LiDAR ground coordinates, ordered
    along the corridor. `width_m` is the median of twice the distance
    transform along that centreline — i.e. the measured corridor width, not
    an assumed lane count times an assumed lane width.
    """

    __slots__ = ("corridor_id", "centreline", "area_m2", "length_m",
                 "width_m", "width_min_m", "width_max_m", "cell_count",
                 "orientation_rad")

    def __init__(self, corridor_id, centreline, area_m2, length_m, width_m,
                 width_min_m, width_max_m, cell_count, orientation_rad):
        self.corridor_id = corridor_id
        self.centreline = centreline
        self.area_m2 = area_m2
        self.length_m = length_m
        self.width_m = width_m
        self.width_min_m = width_min_m
        self.width_max_m = width_max_m
        self.cell_count = cell_count
        self.orientation_rad = orientation_rad

    def to_dict(self):
        return {
            "corridor_id":    self.corridor_id,
            "centreline":     [[round(float(x), 2), round(float(y), 2)]
                               for x, y in self.centreline],
            "points":         len(self.centreline),
            "area_m2":        round(float(self.area_m2), 1),
            "length_m":       round(float(self.length_m), 1),
            "width_m":        round(float(self.width_m), 2),
            "width_range_m":  [round(float(self.width_min_m), 2),
                               round(float(self.width_max_m), 2)],
            "cell_count":     int(self.cell_count),
            "orientation_deg": round(math.degrees(self.orientation_rad), 1),
        }


# ── surface extraction ──────────────────────────────────────────────────

def build_surface_grid(ground_cloud, cell_size=1.0, min_points_per_cell=1,
                       bounds=None):
    """
    Rasterise a ground cloud into an occupancy mask and a height field.

    Returns (surface_mask, height_field, origin, bounds). Cells with fewer
    than `min_points_per_cell` returns are not surface: on a real scan the
    difference between "no ground here" and "one stray return here" is the
    difference between a kerb line and a ragged one.
    """
    if len(ground_cloud) == 0:
        empty = np.zeros((1, 1), dtype=bool)
        return empty, np.full((1, 1), np.nan), (0.0, 0.0), ((0.0, 0.0), (0.0, 0.0))

    xy = ground_cloud.xyz[:, :2]
    if bounds is None:
        lo = xy.min(axis=0)
        hi = xy.max(axis=0)
    else:
        lo = np.asarray(bounds[0], dtype=np.float64)
        hi = np.asarray(bounds[1], dtype=np.float64)
    origin = (float(lo[0]), float(lo[1]))

    nx = max(1, int(math.ceil((hi[0] - lo[0]) / cell_size)))
    ny = max(1, int(math.ceil((hi[1] - lo[1]) / cell_size)))

    ix = np.clip(np.floor((xy[:, 0] - lo[0]) / cell_size).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((xy[:, 1] - lo[1]) / cell_size).astype(np.int64), 0, ny - 1)
    flat = ix * ny + iy

    counts = np.bincount(flat, minlength=nx * ny)
    height_sum = np.bincount(flat, weights=ground_cloud.xyz[:, 2],
                             minlength=nx * ny)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_height = np.where(counts > 0, height_sum / np.maximum(counts, 1),
                               np.nan)

    surface_mask = (counts >= min_points_per_cell).reshape(nx, ny)
    height_field = mean_height.reshape(nx, ny)
    return (surface_mask, height_field, origin,
            ((float(lo[0]), float(lo[1])), (float(hi[0]), float(hi[1]))))


def split_surface_by_kerb(ground_cloud, kerb_height_m=0.10, window_m=20.0,
                          reference_cell_m=2.0):
    """
    Separate carriageway from raised footway **at point level**, using the
    kerb.

    A kerb is the one reliable geometric cue that distinguishes a pavement
    from the road beside it: footway sits roughly 0.08-0.16 m proud of the
    channel. Without this split the two merge, and every derived road width
    becomes the building-line-to-building-line distance instead of the
    carriageway.

    Why point level and not cell level: a kerb step is ~0.12 m and a
    surface grid cell is ~1 m. A cell straddling the kerb has a *mean*
    height near half the step, so a cell-level threshold misclassifies a
    half-cell-wide strip along both sides of every street — measured at
    26 % of the carriageway on this map's synthetic scan. Classifying each
    return against its own local channel level has no such boundary term;
    the rasterisation then happens per class, on already-classified points.

    Method:
      1. reduce the ground cloud to a coarse `reference_cell_m` grid of
         **mean** heights;
      2. take a running minimum over a `window_m` neighbourhood of that
         grid, so a point is compared against the lowest nearby surface
         level rather than its own cell (which on a pavement is the
         pavement);
      3. a point within half a kerb height of that reference is
         carriageway; a point above it is footway.

    Step 1 uses the cell mean and not the cell minimum, which matters more
    than it looks: the minimum of n noisy returns is biased low by roughly
    the noise sigma times the expected minimum of n standard normals, and
    the running minimum in step 2 compounds that over every cell in the
    window. Measured on this map's synthetic scan at sigma = 0.02 m, a
    minimum-based reference sat ~0.07 m below true channel level — more
    than half a kerb — and pushed 80 % of the carriageway into the footway
    class. The cell mean is unbiased, so the reference lands on the
    channel and the kerb step is what separates the classes.

    Known limitation: where no carriageway falls inside the window (the
    middle of a large pedestrian square), the reference is the footway's
    own level and its points classify as carriageway. Distinguishing a
    plaza from a road needs a cue this stage does not have, and it is
    listed in the environment's notes rather than papered over.

    Returns (carriageway_cloud, footway_cloud, report).
    """
    if len(ground_cloud) == 0:
        return (ground_cloud, ground_cloud,
                {"skipped": "empty ground cloud",
                 "carriageway_points": 0, "footway_points": 0})
    try:
        from scipy import ndimage
    except ImportError:
        return (ground_cloud, ground_cloud.select(
                    np.zeros(len(ground_cloud), dtype=bool)),
                {"skipped": "scipy.ndimage unavailable",
                 "carriageway_points": len(ground_cloud),
                 "footway_points": 0})

    xy = ground_cloud.xyz[:, :2]
    z = ground_cloud.xyz[:, 2]
    lo = xy.min(axis=0)
    nx = max(1, int(math.ceil((xy[:, 0].max() - lo[0]) / reference_cell_m)) + 1)
    ny = max(1, int(math.ceil((xy[:, 1].max() - lo[1]) / reference_cell_m)) + 1)
    ix = np.clip(((xy[:, 0] - lo[0]) / reference_cell_m).astype(np.int64), 0, nx - 1)
    iy = np.clip(((xy[:, 1] - lo[1]) / reference_cell_m).astype(np.int64), 0, ny - 1)
    flat = ix * ny + iy

    counts = np.bincount(flat, minlength=nx * ny)
    totals = np.bincount(flat, weights=z, minlength=nx * ny)
    with np.errstate(invalid="ignore", divide="ignore"):
        cell_mean = np.where(counts > 0, totals / np.maximum(counts, 1), np.inf)
    grid = cell_mean.reshape(nx, ny)

    window = max(3, int(round(window_m / reference_cell_m)) | 1)
    reference = ndimage.minimum_filter(grid, size=window, mode="nearest")
    # Empty neighbourhoods stay +inf; fall back to the cell's own minimum,
    # and where even that is empty the point is left unclassified rather
    # than forced into a class.
    reference = np.where(np.isfinite(reference), reference, grid)

    point_reference = reference.reshape(-1)[flat]
    known = np.isfinite(point_reference)
    elevation = np.where(known, z - point_reference, np.nan)

    carriageway_mask = known & (elevation <= kerb_height_m / 2.0)
    footway_mask = known & (elevation > kerb_height_m / 2.0)

    carriageway = ground_cloud.select(carriageway_mask, source_suffix="carriageway")
    footway = ground_cloud.select(footway_mask, source_suffix="footway")
    report = {
        "kerb_height_m":       kerb_height_m,
        "window_m":            window_m,
        "reference_cell_m":    reference_cell_m,
        "carriageway_points":  len(carriageway),
        "footway_points":      len(footway),
        "unclassified_points": int((~known).sum()),
        "carriageway_fraction": round(len(carriageway) / len(ground_cloud), 4),
        "median_footway_elevation_m": (
            round(float(np.nanmedian(elevation[footway_mask])), 4)
            if footway_mask.any() else None),
    }
    return carriageway, footway, report


def extract_corridors(surface_mask, cell_size, origin, min_area_m2=200.0,
                      close_iterations=1, min_centreline_points=3):
    """
    Split the surface into connected corridors and trace a centreline
    through each.

    Method:
      1. morphological closing, to bridge the one-cell gaps a sparse scan
         leaves across a road;
      2. connected-component labelling (8-connectivity);
      3. per component, a Euclidean distance transform — its ridge is the
         set of cells furthest from any edge, i.e. the corridor's medial
         axis;
      4. the ridge cells are ordered into a polyline by projecting them
         onto the component's principal axis, which is stable for the
         roughly-straight corridors of an urban grid and is *stated* as a
         limitation for anything that loops back on itself.

    Components smaller than `min_area_m2` are discarded as yards, kerb
    aprons and scan artefacts, and counted in the returned report.
    """
    try:
        from scipy import ndimage
    except ImportError:
        return [], {"skipped": "scipy.ndimage unavailable", "corridors": 0}

    mask = surface_mask
    if close_iterations > 0:
        mask = ndimage.binary_closing(
            mask, structure=np.ones((3, 3), dtype=bool),
            iterations=close_iterations)

    label_fn: Any = ndimage.label
    labels, count = label_fn(mask, structure=np.ones((3, 3), dtype=bool))
    cell_area = cell_size ** 2
    corridors = []
    discarded = 0
    for label_id in range(1, count + 1):
        component = labels == label_id
        area = float(component.sum()) * cell_area
        if area < min_area_m2:
            discarded += 1
            continue

        distance = ndimage.distance_transform_edt(component) * cell_size
        # Ridge: cells at least as far from the edge as the local maximum,
        # which for a corridor is its medial axis.
        local_max = ndimage.maximum_filter(distance, size=3)
        ridge = component & (distance >= local_max - 1e-9) & (distance > 0)
        ridge_idx = np.argwhere(ridge)
        if ridge_idx.shape[0] < min_centreline_points:
            ridge_idx = np.argwhere(component)

        world = np.column_stack([
            origin[0] + (ridge_idx[:, 0] + 0.5) * cell_size,
            origin[1] + (ridge_idx[:, 1] + 0.5) * cell_size,
        ])
        centroid = world.mean(axis=0)
        centred = world - centroid
        covariance = np.cov(centred, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(np.atleast_2d(covariance))
        axis = eigenvectors[:, int(np.argmax(eigenvalues))]
        orientation = math.atan2(float(axis[1]), float(axis[0]))
        projection = centred @ axis
        order = np.argsort(projection)
        ordered = world[order]

        # Thin the polyline: one representative every cell_size along the
        # axis, so a 400 m road is ~400 points rather than every ridge cell.
        keep = [0]
        for i in range(1, ordered.shape[0]):
            if np.linalg.norm(ordered[i] - ordered[keep[-1]]) >= cell_size:
                keep.append(i)
        centreline = [tuple(float(v) for v in ordered[i]) for i in keep]
        if len(centreline) < 2:
            centreline = [tuple(float(v) for v in world[order[0]]),
                          tuple(float(v) for v in world[order[-1]])]

        length = float(sum(
            math.dist(centreline[i], centreline[i + 1])
            for i in range(len(centreline) - 1)))
        widths = 2.0 * distance[ridge] if ridge.any() else np.array([0.0])
        corridors.append(RoadCorridor(
            corridor_id=f"corridor_{len(corridors):03d}",
            centreline=centreline,
            area_m2=area,
            length_m=length,
            width_m=float(np.median(widths)),
            width_min_m=float(widths.min()),
            width_max_m=float(widths.max()),
            cell_count=int(component.sum()),
            orientation_rad=orientation,
        ))

    report = {
        "corridors":            len(corridors),
        "components_found":     int(count),
        "discarded_small":      discarded,
        "min_area_m2":          min_area_m2,
        "close_iterations":     close_iterations,
    }
    return corridors, report


def extract_markings_by_intensity(ground_cloud, percentile=97.0,
                                  cell_size=0.5, min_cluster_points=6):
    """
    Find painted road markings from LiDAR intensity.

    Road paint is retroreflective; asphalt is not. Thresholding intensity
    at a high percentile of the *ground* returns is the standard way road
    markings are extracted from mobile mapping scans, and it is why the
    intensity channel is carried all the way through this pipeline.

    Returns (markings, report). Each marking is a dict with a centroid,
    oriented extent and point count. No attempt is made to say whether a
    marking is a lane line, a stop line or a zebra band: that inference
    needs the road geometry, and it happens in `map_builder.py` where the
    corridor is known.
    """
    if ground_cloud.intensity is None:
        return [], {"skipped": "scan carries no intensity channel",
                    "markings": 0}
    if len(ground_cloud) == 0:
        return [], {"markings": 0}

    threshold = float(np.percentile(ground_cloud.intensity, percentile))
    mask = ground_cloud.intensity >= threshold
    bright = ground_cloud.select(mask, source_suffix="markings")
    if len(bright) == 0:
        return [], {"markings": 0, "threshold": threshold}

    from .clustering import cluster_euclidean, cluster_indices
    from .detection import oriented_footprint

    labels, cluster_report = cluster_euclidean(
        bright, tolerance=max(cell_size, 0.4), min_points=min_cluster_points)
    markings = []
    for cluster_id, index in cluster_indices(labels).items():
        points = bright.xyz[index]
        centre, length, width, heading, elongation = oriented_footprint(
            points[:, :2])
        markings.append({
            "marking_id":  f"marking_{len(markings):03d}",
            "centre":      [round(float(v), 3) for v in centre],
            "length_m":    round(float(length), 3),
            "width_m":     round(float(width), 3),
            "heading_deg": round(math.degrees(heading), 2),
            "elongation":  round(float(elongation), 3),
            "points":      int(index.shape[0]),
            "mean_intensity": round(float(bright.intensity[index].mean()), 2),
        })
    report = {
        "markings":         len(markings),
        "threshold":        round(threshold, 2),
        "percentile":       percentile,
        "bright_points":    len(bright),
        "cluster_backend":  cluster_report.get("backend"),
    }
    return markings, report
