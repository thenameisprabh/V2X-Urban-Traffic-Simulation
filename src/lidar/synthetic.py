"""
Synthetic point-cloud generation from a known simulation map.

Why this exists
---------------
The pipeline in this package can be run on any scan, but "it produced 23
objects" is not a result unless something says how many there should have
been. There is no ground-truth-annotated LiDAR scan of Keskustori, and
inventing accuracy figures against a real scan with no labels would be
exactly the fabrication this project forbids.

So the validation dataset is generated *from* the authoritative map, whose
geometry is known exactly. Every road surface point, every vehicle box and
every pedestrian cylinder is placed from map geometry, and the generator
returns the ground truth alongside the cloud. Detection accuracy against
that is a real, checkable measurement — of the pipeline, under stated
conditions.

What it is NOT: a claim that this resembles a real Velodyne scan of
Tampere. It has no ray-casting, no occlusion, no range-dependent density
falloff and no sensor-specific scan pattern. It models three things that
matter to the algorithms under test — surface extent, object shape, and
intensity contrast between paint and asphalt — plus configurable Gaussian
range noise and random dropout. Every one of those limits is listed in
`GENERATOR_LIMITATIONS` and carried in the returned provenance, so a
figure derived from this data can never be quoted as if it came from a
field scan.
"""

import math

import numpy as np

from .point_cloud import PointCloud


GENERATOR_LIMITATIONS = (
    "no ray casting: every surface is sampled uniformly, so nothing is "
    "occluded by anything else",
    "no range-dependent density falloff or beam divergence",
    "no sensor scan pattern (no rings, no motion distortion)",
    "no multi-return, no weather attenuation",
    "intensity is a per-material constant plus noise, not a physical "
    "reflectance model",
    "buildings are sampled as vertical facade strips, not full geometry",
)

# Per-material intensity means. The contrast that matters is paint vs
# asphalt: real retroreflective road paint returns several times the
# intensity of aged asphalt, which is what makes intensity thresholding a
# workable marking detector.
MATERIAL_INTENSITY = {
    "asphalt":   28.0,
    "paint":     185.0,
    "sidewalk":  55.0,
    "vehicle":   90.0,
    "pedestrian": 70.0,
    "building":  65.0,
    "furniture": 80.0,
}


class GroundTruth:
    """Exactly what the generator placed, for scoring the pipeline against."""

    def __init__(self):
        self.vehicles = []       # dicts: position, length, width, height, heading
        self.pedestrians = []
        self.buildings = []
        self.furniture = []
        self.road_centrelines = []   # (road_id, [(x, y), ...], width)
        self.crossings = []
        self.road_area_m2 = 0.0

    @property
    def dynamic_object_count(self):
        return len(self.vehicles) + len(self.pedestrians)

    def to_dict(self):
        return {
            "vehicles":         self.vehicles,
            "pedestrians":      self.pedestrians,
            "buildings":        len(self.buildings),
            "furniture":        len(self.furniture),
            "road_centrelines": [
                {"road_id": rid, "points": len(pts), "width_m": round(w, 2)}
                for rid, pts, w in self.road_centrelines],
            "crossings":        len(self.crossings),
            "road_area_m2":     round(self.road_area_m2, 1),
            "counts": {
                "vehicles":    len(self.vehicles),
                "pedestrians": len(self.pedestrians),
                "buildings":   len(self.buildings),
                "furniture":   len(self.furniture),
                "roads":       len(self.road_centrelines),
            },
        }


def _sample_strip(p0, p1, half_width, density, rng, jitter=0.0):
    """
    Sample points over a rectangular strip from p0 to p1 of the given half
    width, at `density` points per square metre.
    """
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    span = p1 - p0
    length = float(np.linalg.norm(span))
    if length < 1e-9 or half_width <= 0:
        return np.zeros((0, 2))
    direction = span / length
    normal = np.array([-direction[1], direction[0]])
    count = max(1, int(round(length * 2.0 * half_width * density)))
    along = rng.uniform(0.0, length, size=count)
    across = rng.uniform(-half_width, half_width, size=count)
    points = p0 + along[:, None] * direction + across[:, None] * normal
    if jitter:
        points += rng.normal(0.0, jitter, size=points.shape)
    return points


def _sample_box_surface(centre, length, width, height, heading, density, rng):
    """
    Sample the visible surface of an upright box: top face plus four sides.
    Returns (N, 3) points with the box standing on z = centre_z.
    """
    cx, cy, cz = centre
    c, s = math.cos(heading), math.sin(heading)

    def to_world(local):
        lx, ly, lz = local[:, 0], local[:, 1], local[:, 2]
        return np.column_stack([cx + lx * c - ly * s,
                                cy + lx * s + ly * c,
                                cz + lz])

    faces = []
    # Top face.
    n_top = max(4, int(length * width * density))
    faces.append(np.column_stack([
        rng.uniform(-length / 2, length / 2, n_top),
        rng.uniform(-width / 2, width / 2, n_top),
        np.full(n_top, height)]))
    # Long sides.
    n_side = max(4, int(length * height * density))
    for sign in (-1.0, 1.0):
        faces.append(np.column_stack([
            rng.uniform(-length / 2, length / 2, n_side),
            np.full(n_side, sign * width / 2),
            rng.uniform(0.0, height, n_side)]))
    # Short ends.
    n_end = max(4, int(width * height * density))
    for sign in (-1.0, 1.0):
        faces.append(np.column_stack([
            np.full(n_end, sign * length / 2),
            rng.uniform(-width / 2, width / 2, n_end),
            rng.uniform(0.0, height, n_end)]))
    return to_world(np.vstack(faces))


def _sample_cylinder_surface(centre, radius, height, density, rng):
    """Sample the curved surface and top of an upright cylinder."""
    cx, cy, cz = centre
    area = 2 * math.pi * radius * height
    n = max(8, int(area * density))
    theta = rng.uniform(0.0, 2 * math.pi, n)
    z = rng.uniform(0.0, height, n)
    points = np.column_stack([cx + radius * np.cos(theta),
                              cy + radius * np.sin(theta),
                              cz + z])
    n_top = max(4, int(math.pi * radius ** 2 * density))
    r_top = radius * np.sqrt(rng.uniform(0.0, 1.0, n_top))
    t_top = rng.uniform(0.0, 2 * math.pi, n_top)
    top = np.column_stack([cx + r_top * np.cos(t_top),
                           cy + r_top * np.sin(t_top),
                           np.full(n_top, cz + height)])
    return np.vstack([points, top])


def generate_from_map(road_network, seed=0, ground_density=6.0,
                      object_density=120.0, marking_density=90.0,
                      range_noise_m=0.02, dropout=0.0,
                      vehicles=None, pedestrians=None,
                      include_sidewalks=True, include_crossings=True,
                      include_buildings=False, area=None):
    """
    Build a synthetic scan of a loaded RoadNetwork.

    Args:
        road_network: a loaded src.road_network.RoadNetwork.
        seed: RNG seed. The same seed always produces the same cloud.
        ground_density: points per m^2 on road and footway surfaces.
        object_density: points per m^2 on vehicle/pedestrian surfaces.
            Applied to the box/cylinder surface area directly, so a 4.5 m
            car (about 29 m^2 of visible surface) carries ~3500 returns at
            the default. Sparser than this and a voxel-downsampled vehicle
            breaks into several clusters, which is a property of the
            sampling, not of the clustering under test.
        marking_density: points per m^2 on painted crossings.
        range_noise_m: per-point Gaussian noise, applied along all three
            axes (a simplification of real range-only noise, stated as
            such).
        dropout: fraction of points to delete at random, modelling missing
            returns.
        vehicles: optional list of dicts with `position` [x, y],
            `heading_rad`, `length`, `width`, `height`. When None, no
            vehicles are placed.
        pedestrians: optional list of dicts with `position` and `height`.
        area: optional ((min_x, min_y), (max_x, max_y)) crop, in map
            coordinates, to generate only part of the city.

    Returns:
        (PointCloud, GroundTruth)
    """
    rng = np.random.default_rng(seed)
    truth = GroundTruth()
    chunks = []          # (points_xyz, material)

    def in_area(point):
        if area is None:
            return True
        (min_x, min_y), (max_x, max_y) = area
        return (min_x <= point[0] <= max_x) and (min_y <= point[1] <= max_y)

    # ── road surfaces ───────────────────────────────────────────────────
    for road in road_network.roads:
        geometry = [tuple(p) for p in (road.geometry or [])]
        if len(geometry) < 2:
            continue
        lane_count = max(1, len(road.lanes))
        lane_width = (road.lanes[0].width if road.lanes else 3.5) or 3.5
        half_width = lane_count * lane_width / 2.0
        kept = []
        for a, b in zip(geometry, geometry[1:]):
            if not (in_area(a) or in_area(b)):
                continue
            points = _sample_strip(a, b, half_width, ground_density, rng)
            if points.shape[0]:
                chunks.append((np.column_stack([
                    points, np.zeros(points.shape[0])]), "asphalt"))
                truth.road_area_m2 += math.dist(a, b) * 2 * half_width
            kept.append(a)
        if kept:
            kept.append(geometry[-1])
            truth.road_centrelines.append(
                (road.id, [tuple(float(v) for v in p) for p in geometry],
                 2 * half_width))

    # ── footways ────────────────────────────────────────────────────────
    if include_sidewalks:
        for sidewalk_id, sidewalk in _iter_sidewalks(road_network):
            geometry = sidewalk.get("geometry") or []
            width = sidewalk.get("width", 2.0) or 2.0
            for a, b in zip(geometry, geometry[1:]):
                if not (in_area(a) or in_area(b)):
                    continue
                points = _sample_strip(a, b, width / 2.0, ground_density, rng)
                if points.shape[0]:
                    # Footways sit 0.12 m above the carriageway — the kerb
                    # height that makes them separable by a height filter.
                    chunks.append((np.column_stack([
                        points, np.full(points.shape[0], 0.12)]), "sidewalk"))

    # ── painted crossings ───────────────────────────────────────────────
    if include_crossings:
        geometry_table = getattr(road_network, "crosswalk_geometry", {}) or {}
        for crossing_id, geometry in geometry_table.items():
            a, b = geometry.get("a"), geometry.get("b")
            if a is None or b is None or not (in_area(a) or in_area(b)):
                continue
            span = math.dist(a, b)
            if span < 1e-6:
                continue
            direction = ((b[0] - a[0]) / span, (b[1] - a[1]) / span)
            normal = (-direction[1], direction[0])
            # Zebra: 0.5 m bands on a 1.0 m pitch, 2.4 m deep.
            bands = max(1, int(span / 1.0))
            for i in range(bands):
                t0 = (i + 0.25) * span / bands
                t1 = (i + 0.75) * span / bands
                p0 = (a[0] + direction[0] * t0, a[1] + direction[1] * t0)
                p1 = (a[0] + direction[0] * t1, a[1] + direction[1] * t1)
                band = _sample_strip(
                    (p0[0] - normal[0] * 1.2, p0[1] - normal[1] * 1.2),
                    (p1[0] + normal[0] * 1.2, p1[1] + normal[1] * 1.2),
                    0.25, marking_density, rng)
                if band.shape[0]:
                    chunks.append((np.column_stack([
                        band, np.full(band.shape[0], 0.005)]), "paint"))
            truth.crossings.append({"crossing_id": crossing_id,
                                    "a": list(a), "b": list(b),
                                    "span_m": round(span, 2)})

    # ── vehicles ────────────────────────────────────────────────────────
    for spec in (vehicles or []):
        position = spec["position"]
        if not in_area(position):
            continue
        length = float(spec.get("length", 4.5))
        width = float(spec.get("width", 2.0))
        height = float(spec.get("height", 1.55))
        heading = float(spec.get("heading_rad", 0.0))
        points = _sample_box_surface(
            (position[0], position[1], 0.0), length, width, height,
            heading, object_density, rng)
        chunks.append((points, "vehicle"))
        truth.vehicles.append({
            "id":       spec.get("id", f"gt_vehicle_{len(truth.vehicles):03d}"),
            "position": [float(position[0]), float(position[1])],
            "length":   length, "width": width, "height": height,
            "heading_rad": heading,
            "heading_deg": round(math.degrees(heading), 2),
        })

    # ── pedestrians ─────────────────────────────────────────────────────
    for spec in (pedestrians or []):
        position = spec["position"]
        if not in_area(position):
            continue
        height = float(spec.get("height", 1.72))
        radius = float(spec.get("radius", 0.28))
        points = _sample_cylinder_surface(
            (position[0], position[1], 0.0), radius, height,
            object_density, rng)
        chunks.append((points, "pedestrian"))
        truth.pedestrians.append({
            "id":       spec.get("id", f"gt_ped_{len(truth.pedestrians):03d}"),
            "position": [float(position[0]), float(position[1])],
            "height":   height, "radius": radius,
        })

    if not chunks:
        return (PointCloud(np.zeros((0, 3)), source="synthetic:empty"), truth)

    xyz = np.vstack([c for c, _m in chunks])
    intensity = np.concatenate([
        rng.normal(MATERIAL_INTENSITY[material], MATERIAL_INTENSITY[material] * 0.08,
                   size=c.shape[0])
        for c, material in chunks])

    if range_noise_m:
        xyz = xyz + rng.normal(0.0, range_noise_m, size=xyz.shape)
    if dropout:
        keep = rng.random(xyz.shape[0]) >= dropout
        xyz, intensity = xyz[keep], intensity[keep]

    cloud = PointCloud(
        xyz, intensity=intensity,
        source=f"synthetic:{getattr(road_network, 'map_name', 'map')}",
        meta={
            "generator":      "src.lidar.synthetic.generate_from_map",
            "seed":           seed,
            "ground_density": ground_density,
            "object_density": object_density,
            "range_noise_m":  range_noise_m,
            "dropout":        dropout,
            "limitations":    list(GENERATOR_LIMITATIONS),
        })
    return cloud, truth


def _iter_sidewalks(road_network):
    """Yield (id, dict) for each sidewalk, tolerating either storage shape."""
    sidewalks = getattr(road_network, "sidewalks", None)
    if not sidewalks:
        return
    if isinstance(sidewalks, dict):
        for sidewalk_id, sidewalk in sidewalks.items():
            yield sidewalk_id, (sidewalk if isinstance(sidewalk, dict)
                                else {"geometry": getattr(sidewalk, "geometry", []),
                                      "width": getattr(sidewalk, "width", 2.0)})
    else:
        for sidewalk in sidewalks:
            if isinstance(sidewalk, dict):
                yield sidewalk.get("id", "sidewalk"), sidewalk
            else:
                yield getattr(sidewalk, "id", "sidewalk"), {
                    "geometry": getattr(sidewalk, "geometry", []),
                    "width": getattr(sidewalk, "width", 2.0)}


def vehicles_from_engine(engine, limit=None):
    """
    Build a `vehicles=` list for generate_from_map from a live simulation,
    so a scan can be generated of an actual traffic state. Positions come
    from the engine's own pose resolution, so the ground truth is exactly
    where the simulation says its vehicles are.
    """
    specs = []
    for vehicle in engine.vehicles[:limit]:
        pose = engine._resolve_vehicle_pose(vehicle)
        position, rotation = pose if isinstance(pose, tuple) else (pose, 0.0)
        if position is None:
            continue
        length, width = engine._vehicle_dimensions(vehicle)
        specs.append({
            "id":          vehicle.id,
            "position":    [float(position[0]), float(position[1])],
            "heading_rad": float(rotation or 0.0),
            "length":      float(length),
            "width":       float(width),
            "height":      1.55 if getattr(vehicle, "type", "car") == "car" else 3.2,
        })
    return specs


def pedestrians_from_engine(engine, limit=None):
    """The pedestrian equivalent of vehicles_from_engine."""
    specs = []
    for pedestrian in engine.pedestrians[:limit]:
        # _pedestrian_world_pos returns (position, heading), mirroring
        # _resolve_vehicle_pose. Unpack rather than index, so a bare
        # position from a future build still works.
        resolved = engine._pedestrian_world_pos(pedestrian)
        position = resolved[0] if isinstance(resolved, tuple) else resolved
        if position is None:
            continue
        specs.append({
            "id":       pedestrian.id,
            "position": [float(position[0]), float(position[1])],
            "height":   1.72,
        })
    return specs
