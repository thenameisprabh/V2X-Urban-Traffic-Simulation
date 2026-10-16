"""
LiDAR ingestion and environment reconstruction.

    LiDAR file
        -> point-cloud loader          (loaders.py)
        -> filtering / preprocessing   (preprocessing.py)
        -> ground estimation           (ground.py)
        -> clustering                  (clustering.py)
        -> object detection / classes  (detection.py)
        -> semantic environment        (environment.py)
        -> candidate simulation map    (map_builder.py)

Two rules this package keeps:

1. **It never writes the authoritative map.** `data/maps/keskustori.json`
   stays the single source of truth for the simulation. A scan produces a
   *candidate* map, in its own file, with validation attached; promoting
   one is a human decision.

2. **It never reports what it did not measure.** Every stage returns a
   report of what it did to how many points, and `EnvironmentModel.notes`
   lists what the scan could not determine. Accuracy figures exist only
   where ground truth exists — which, for this project, means the
   synthetic scans generated from the known map by `synthetic.py`.

Dependencies: numpy is required; scipy is used where available (KD-tree
clustering, outlier removal, corridor extraction) and every such stage
degrades to a stated fallback or a recorded skip rather than failing.
"""

from .point_cloud import PointCloud, merge                     # noqa: F401
from .loaders import (load_point_cloud, load_kitti_bin,        # noqa: F401
                      read_pcd, read_ply, read_text,
                      write_pcd, write_ply,
                      PointCloudFormatError,
                      SUPPORTED_EXTENSIONS)
from .preprocessing import (preprocess, crop_box,              # noqa: F401
                            voxel_downsample,
                            remove_statistical_outliers,
                            remove_duplicate_points)
from .ground import (segment_ground, segment_ground_grid,      # noqa: F401
                     segment_ground_ransac, fit_plane_ransac)
from .clustering import cluster_euclidean, cluster_indices     # noqa: F401
from .detection import (detect_objects, classify,              # noqa: F401
                        oriented_footprint, DetectedObject,
                        CLASS_ENVELOPES, DYNAMIC_CLASSES)
from .environment import (EnvironmentModel, RoadCorridor,      # noqa: F401
                          build_surface_grid, extract_corridors,
                          extract_markings_by_intensity,
                          split_surface_by_kerb)
from .road_graph import (RoadGraph, extract_road_graph,        # noqa: F401
                         zhang_suen_thin, simplify_polyline)
from .pipeline import (PipelineConfig, PipelineResult,         # noqa: F401
                       run_pipeline, run_pipeline_on_file)
from .map_builder import (build_candidate_map,                 # noqa: F401
                          validate_candidate_map,
                          write_candidate_map)
from .validation import validate, match_objects                # noqa: F401
from .import_service import (LidarImportService, ImportRecord,  # noqa: F401
                             ImportValidationError, validate_file,
                             validate_cloud, supported_formats,
                             safe_upload_name, MIN_POINTS,
                             MAX_FILE_BYTES)

__all__ = [
    "PointCloud", "merge",
    "load_point_cloud", "load_kitti_bin", "read_pcd", "read_ply",
    "read_text", "write_pcd", "write_ply", "PointCloudFormatError",
    "SUPPORTED_EXTENSIONS",
    "preprocess", "crop_box", "voxel_downsample",
    "remove_statistical_outliers", "remove_duplicate_points",
    "segment_ground", "segment_ground_grid", "segment_ground_ransac",
    "fit_plane_ransac",
    "cluster_euclidean", "cluster_indices",
    "detect_objects", "classify", "oriented_footprint", "DetectedObject",
    "CLASS_ENVELOPES", "DYNAMIC_CLASSES",
    "EnvironmentModel", "RoadCorridor", "build_surface_grid",
    "extract_corridors", "extract_markings_by_intensity",
    "split_surface_by_kerb",
    "RoadGraph", "extract_road_graph", "zhang_suen_thin",
    "simplify_polyline",
    "PipelineConfig", "PipelineResult", "run_pipeline",
    "run_pipeline_on_file",
    "build_candidate_map", "validate_candidate_map", "write_candidate_map",
    "validate", "match_objects",
    "LidarImportService", "ImportRecord", "ImportValidationError",
    "validate_file", "validate_cloud", "supported_formats",
    "safe_upload_name", "MIN_POINTS", "MAX_FILE_BYTES",
]
