"""
Tick-driven perception for the Keskustori V2X simulation.

    simulation ground truth
        -> SIMULATED LiDAR (ray cast; noise, dropout, occlusion, weather)
        -> point cloud
        -> detector (ground separation, clustering, partial-view classes)
        -> LidarDetection
        -> tracker (CV Kalman, gated Hungarian assignment, lifecycle)
        -> map association (lane, stop line, crossing, queue)
        -> PerceptionFrame

The sensor is simulated and labelled so everywhere. The processing is
real: the detector sees only points. Ground truth is used in exactly two
places -- to generate the points, and (in evaluation.py) to score the
detections -- and never reaches the detector.
"""

from .lidar_sensor import (LidarConfig, LidarScan, SceneSnapshot,     # noqa: F401
                           SimulatedLidar, load_building_segments,
                           KESKUSTORI_RSU_POSITION)
from .detector import (DetectorConfig, LidarDetection, detect,        # noqa: F401
                       classify_partial_view, VEHICLE, PEDESTRIAN,
                       STATIC_OBSTACLE, UNKNOWN)
from .evaluation import (evaluate_scan, aggregate,                    # noqa: F401
                         TrackingEvaluator)
from .tracker import (MultiObjectTracker, Track, TrackerConfig,       # noqa: F401
                      CONFIRMED, TENTATIVE)
from .association import MapAssociator                                # noqa: F401
from .perception_frame import PerceptionFrame                         # noqa: F401
from .system import PerceptionSystem                                  # noqa: F401
