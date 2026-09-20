"""
The LiDAR ingestion pipeline, end to end.

    LiDAR file / synthetic cloud
        -> load
        -> preprocess (crop, voxel downsample, outlier removal)
        -> ground segmentation
        -> clustering
        -> object detection + classification
        -> marking extraction
        -> corridor extraction
        -> EnvironmentModel

Every stage appends a report. `PipelineResult.report` is the complete,
machine-readable record of what each stage did to how many points — which
is what makes a run repeatable, measurable and explainable rather than a
black box that emits objects.

Nothing here writes to the simulation map. Converting an EnvironmentModel
into a candidate map is a separate, explicit step (`map_builder.py`).
"""

import json
import time

from . import ground as ground_module
from .clustering import cluster_euclidean
from .detection import detect_objects
from .environment import (EnvironmentModel, build_surface_grid,
                          extract_corridors, extract_markings_by_intensity,
                          split_surface_by_kerb)
from .road_graph import extract_road_graph
from .loaders import load_point_cloud
from .preprocessing import preprocess


def _reject_unknown(kwargs, allowed, what):
    """
    Raise on a setting this config does not have.

    Silently ignoring an unknown key is the worst option available: a
    caller that writes `packet_los=0.3` gets a config that looks accepted,
    a response that says "ok", and a run with no packet loss in it. The
    whole point of these config objects is that a reported setting is the
    setting that ran.
    """
    unknown = sorted(set(kwargs) - set(allowed))
    if unknown:
        raise TypeError(
            f"unknown {what} setting(s): {', '.join(unknown)}. "
            f"Known settings: {', '.join(sorted(allowed))}")


class PipelineConfig:
    """
    Every knob the pipeline has, in one seeded, serialisable object.

    Defaults are tuned for a street-scale urban scan at roughly 0.1-0.3 m
    point spacing. They are not universal, and `to_dict()` is carried into
    every result so a reported figure always travels with the settings that
    produced it.
    """

    __slots__ = ("voxel_size", "crop_min", "crop_max", "denoise",
                 "denoise_neighbours", "denoise_std_ratio",
                 "ground_method", "ground_cell_size", "ground_tolerance",
                 "ground_ransac_threshold", "ground_ransac_iterations",
                 "cluster_tolerance", "cluster_min_points",
                 "cluster_max_points", "object_min_height",
                 "surface_cell_size", "surface_min_points_per_cell",
                 "corridor_min_area_m2", "corridor_close_iterations",
                 "marking_percentile", "seed", "extract_markings",
                 "extract_corridors", "split_kerb", "kerb_height_m",
                 "kerb_window_m", "extract_graph", "graph_min_edge_length_m",
                 "graph_simplify_tolerance_m", "graph_min_width_m")

    def __init__(self, **kwargs):
        _reject_unknown(kwargs, self.__slots__, "LiDAR pipeline")
        self.voxel_size = kwargs.get("voxel_size", 0.20)
        self.crop_min = kwargs.get("crop_min")
        self.crop_max = kwargs.get("crop_max")
        self.denoise = kwargs.get("denoise", True)
        self.denoise_neighbours = kwargs.get("denoise_neighbours", 12)
        self.denoise_std_ratio = kwargs.get("denoise_std_ratio", 2.5)
        self.ground_method = kwargs.get("ground_method", "grid")
        self.ground_cell_size = kwargs.get("ground_cell_size", 1.5)
        self.ground_tolerance = kwargs.get("ground_tolerance", 0.30)
        self.ground_ransac_threshold = kwargs.get("ground_ransac_threshold", 0.15)
        self.ground_ransac_iterations = kwargs.get("ground_ransac_iterations", 200)
        self.cluster_tolerance = kwargs.get("cluster_tolerance", 0.55)
        self.cluster_min_points = kwargs.get("cluster_min_points", 12)
        self.cluster_max_points = kwargs.get("cluster_max_points")
        self.object_min_height = kwargs.get("object_min_height", 0.25)
        self.surface_cell_size = kwargs.get("surface_cell_size", 1.0)
        self.surface_min_points_per_cell = kwargs.get(
            "surface_min_points_per_cell", 1)
        self.corridor_min_area_m2 = kwargs.get("corridor_min_area_m2", 400.0)
        self.corridor_close_iterations = kwargs.get(
            "corridor_close_iterations", 1)
        self.marking_percentile = kwargs.get("marking_percentile", 97.0)
        self.seed = kwargs.get("seed", 0)
        self.extract_markings = kwargs.get("extract_markings", True)
        self.extract_corridors = kwargs.get("extract_corridors", True)
        # Kerb-based carriageway/footway split. On by default: without it
        # every measured road width is the building-line distance, not the
        # carriageway (see environment.split_surface_by_kerb).
        self.split_kerb = kwargs.get("split_kerb", True)
        self.kerb_height_m = kwargs.get("kerb_height_m", 0.10)
        self.kerb_window_m = kwargs.get("kerb_window_m", 20.0)
        # Road-network graph extraction (nodes, edges, connectivity).
        self.extract_graph = kwargs.get("extract_graph", True)
        self.graph_min_edge_length_m = kwargs.get("graph_min_edge_length_m", 12.0)
        self.graph_simplify_tolerance_m = kwargs.get(
            "graph_simplify_tolerance_m", 1.5)
        self.graph_min_width_m = kwargs.get("graph_min_width_m", 2.5)

    def to_dict(self):
        return {name: getattr(self, name) for name in self.__slots__}

    @classmethod
    def from_dict(cls, data):
        return cls(**(data or {}))


class PipelineResult:
    """The environment a run produced, plus the full record of how."""

    def __init__(self, environment, report, raw_cloud=None,
                 processed_cloud=None, ground_cloud=None,
                 non_ground_cloud=None, objects=None):
        self.environment = environment
        self.report = report
        self.raw_cloud = raw_cloud
        self.processed_cloud = processed_cloud
        self.ground_cloud = ground_cloud
        self.non_ground_cloud = non_ground_cloud
        self.objects = list(objects or [])

    def to_dict(self):
        return {
            "report":      self.report,
            "environment": self.environment.summary() if self.environment else None,
            "objects":     [o.to_dict() for o in self.objects],
        }

    def write_json(self, path):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)
        return path


def run_pipeline(cloud, config=None):
    """
    Run every stage against an already-loaded cloud.

    Returns a PipelineResult. Raises nothing for an empty or degenerate
    cloud: it produces an environment with zero of everything and a report
    saying so, because "this scan yielded nothing" is a result the caller
    needs to see, not an exception to swallow.
    """
    config = config or PipelineConfig()
    stages = []
    started = time.perf_counter()

    stages.append({"stage": "load", **cloud.summary()})

    processed, preprocess_reports = preprocess(
        cloud,
        voxel_size=config.voxel_size,
        crop_min=config.crop_min, crop_max=config.crop_max,
        denoise=config.denoise,
        neighbours=config.denoise_neighbours,
        std_ratio=config.denoise_std_ratio)
    stages.extend(preprocess_reports)

    if config.ground_method == "ransac":
        ground_cloud, non_ground, ground_report = ground_module.segment_ground(
            processed, method="ransac",
            distance_threshold=config.ground_ransac_threshold,
            iterations=config.ground_ransac_iterations,
            seed=config.seed)
    else:
        ground_cloud, non_ground, ground_report = ground_module.segment_ground(
            processed, method="grid",
            cell_size=config.ground_cell_size,
            height_tolerance=config.ground_tolerance)
    stages.append({"stage": "ground_segmentation", **ground_report})

    labels, cluster_report = cluster_euclidean(
        non_ground,
        tolerance=config.cluster_tolerance,
        min_points=config.cluster_min_points,
        max_points=config.cluster_max_points)
    stages.append({"stage": "clustering", **cluster_report})

    ground_z = (float(ground_cloud.xyz[:, 2].mean())
                if len(ground_cloud) else None)
    objects, detection_report = detect_objects(
        non_ground, labels, ground_height=ground_z,
        min_height=config.object_min_height)
    stages.append({"stage": "detection", **detection_report})

    # Kerb split, BEFORE rasterising: a 0.12 m kerb cannot be resolved by a
    # 1 m cell's mean height (see split_surface_by_kerb).
    carriageway_cloud, footway_cloud = ground_cloud, None
    if config.split_kerb:
        carriageway_cloud, footway_cloud, kerb_report = split_surface_by_kerb(
            ground_cloud, kerb_height_m=config.kerb_height_m,
            window_m=config.kerb_window_m)
        stages.append({"stage": "kerb_split", **kerb_report})

    surface_mask, height_field, origin, bounds = build_surface_grid(
        ground_cloud, cell_size=config.surface_cell_size,
        min_points_per_cell=config.surface_min_points_per_cell)
    stages.append({"stage": "surface_grid",
                   "cells": int(surface_mask.size),
                   "surface_cells": int(surface_mask.sum()),
                   "cell_size_m": config.surface_cell_size})

    # The carriageway raster shares the full surface's origin and bounds so
    # every mask in the environment indexes the same grid.
    carriageway_mask, carriageway_heights, _o, _b = build_surface_grid(
        carriageway_cloud, cell_size=config.surface_cell_size,
        min_points_per_cell=config.surface_min_points_per_cell,
        bounds=bounds)
    footway_mask = None
    if footway_cloud is not None:
        footway_mask, _fh, _fo, _fb = build_surface_grid(
            footway_cloud, cell_size=config.surface_cell_size,
            min_points_per_cell=config.surface_min_points_per_cell,
            bounds=bounds)
    stages.append({"stage": "carriageway_grid",
                   "carriageway_cells": int(carriageway_mask.sum()),
                   "footway_cells": (int(footway_mask.sum())
                                     if footway_mask is not None else None),
                   "carriageway_area_m2": round(
                       float(carriageway_mask.sum())
                       * config.surface_cell_size ** 2, 1)})

    road_graph = None
    if config.extract_graph:
        road_graph = extract_road_graph(
            carriageway_mask, config.surface_cell_size, origin,
            min_edge_length_m=config.graph_min_edge_length_m,
            simplify_tolerance_m=config.graph_simplify_tolerance_m,
            min_width_m=config.graph_min_width_m,
            close_iterations=config.corridor_close_iterations)
        stages.append({"stage": "road_graph", **road_graph.summary()})

    corridors, corridor_report = ([], {"corridors": 0, "skipped": "disabled"})
    if config.extract_corridors:
        corridors, corridor_report = extract_corridors(
            carriageway_mask, config.surface_cell_size, origin,
            min_area_m2=config.corridor_min_area_m2,
            close_iterations=config.corridor_close_iterations)
    stages.append({"stage": "corridors", **corridor_report})

    markings, marking_report = ([], {"markings": 0, "skipped": "disabled"})
    if config.extract_markings:
        markings, marking_report = extract_markings_by_intensity(
            ground_cloud, percentile=config.marking_percentile)
    stages.append({"stage": "markings", **marking_report})

    notes = _limitation_notes(cloud, markings, corridors, road_graph,
                              config.split_kerb)

    environment = EnvironmentModel(
        bounds=bounds, cell_size=config.surface_cell_size,
        surface_mask=surface_mask, height_field=height_field, origin=origin,
        corridors=corridors, markings=markings, objects=objects, notes=notes,
        carriageway_mask=carriageway_mask, footway_mask=footway_mask,
        road_graph=road_graph,
        provenance={
            "source":     cloud.source,
            "raw_points": len(cloud),
            "config":     config.to_dict(),
            "cloud_meta": dict(cloud.meta),
        })

    elapsed = time.perf_counter() - started
    report = {
        "stages":            stages,
        "elapsed_s":         round(elapsed, 4),
        "points_in":         len(cloud),
        "points_processed":  len(processed),
        "points_ground":     len(ground_cloud),
        "points_non_ground": len(non_ground),
        "objects":           len(objects),
        "corridors":         len(corridors),
        "markings":          len(markings),
        "road_graph":        road_graph.summary() if road_graph else None,
        "config":            config.to_dict(),
    }
    return PipelineResult(environment, report, raw_cloud=cloud,
                          processed_cloud=processed, ground_cloud=ground_cloud,
                          non_ground_cloud=non_ground, objects=objects)


def run_pipeline_on_file(path, config=None):
    """Load a point-cloud file and run the pipeline on it."""
    return run_pipeline(load_point_cloud(path), config=config)


def _limitation_notes(cloud, markings, corridors, road_graph=None,
                      kerb_split=True):
    """
    State plainly what this run could not determine. These notes travel
    with the environment into every downstream report, so a map built from
    it can never quietly imply knowledge the scan did not contain.
    """
    notes = [
        "Lane count and lane boundaries are not derived from geometry "
        "alone; only corridor width is measured.",
        "Speed limits, street names, signal phase plans and right-of-way "
        "rules are not present in a point cloud and are never inferred.",
    ]
    if cloud.intensity is None:
        notes.append("Scan carries no intensity channel, so no painted road "
                     "marking could be detected.")
    elif not markings:
        notes.append("Intensity channel present but no marking cluster "
                     "passed threshold; markings may be worn or the "
                     "percentile too high.")
    if not corridors:
        notes.append("No drivable corridor met the minimum-area threshold; "
                     "the surface may be fragmented or the scan too small.")
    if not kerb_split:
        notes.append("Kerb split disabled: carriageway and footway are one "
                     "surface, so every road width is the building-line "
                     "distance, not the carriageway.")
    else:
        notes.append("Where no carriageway falls inside the kerb-reference "
                     "window (the middle of a large pedestrian square), that "
                     "surface classifies as carriageway; distinguishing a "
                     "plaza from a road needs a cue this stage does not have.")
    if road_graph is not None and not road_graph.is_connected():
        notes.append(
            f"Extracted road graph is NOT connected: "
            f"{len(road_graph.connected_components())} components. A map "
            f"built from it would have unreachable streets.")
    if cloud.meta.get("generator"):
        notes.append("SYNTHETIC SCAN: " + "; ".join(
            cloud.meta.get("limitations", [])))
    return notes
