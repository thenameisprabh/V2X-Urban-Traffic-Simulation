"""
PerceptionFrame: what one sensor perceived at one instant.

The compact, structured product of the perception pipeline -- the thing
downstream stages (tracking, prediction, the AI context builder, the UI)
consume. It never contains ground truth; evaluation results, when
computed, are attached separately under `evaluation` and are labelled as
such.
"""


class PerceptionFrame:
    __slots__ = ("sensor", "tick", "time", "origin", "scan_stats",
                 "detections", "detector_report", "tracks", "timings_ms",
                 "evaluation", "cloud", "queues", "tentative_tracks",
                 "tracker_stats")

    def __init__(self, sensor, tick, time_s, origin, scan_stats, detections,
                 detector_report, timings_ms, cloud=None):
        self.sensor = sensor                  # SimulatedLidar.describe()
        self.tick = tick
        self.time = time_s
        self.origin = origin
        self.scan_stats = scan_stats
        self.detections = list(detections)
        self.detector_report = detector_report
        self.tracks = []                      # confirmed tracks
        self.tentative_tracks = 0
        self.tracker_stats = {}
        self.queues = {}
        self.timings_ms = timings_ms
        self.evaluation: dict | None = None
        self.cloud = cloud                    # kept for UI point view only

    @property
    def sensor_id(self):
        return self.sensor["sensor_id"]

    def to_dict(self, include_points=False, max_points=4000):
        out = {
            "sensor": self.sensor,
            "sensor_kind": "simulated_lidar",
            "tick": self.tick,
            "time": round(self.time, 3),
            "origin": [round(self.origin[0], 3), round(self.origin[1], 3)],
            "scan": self.scan_stats,
            "detections": [d.to_dict() for d in self.detections],
            "tracks": [t.to_dict() for t in self.tracks],
            "tentative_tracks": self.tentative_tracks,
            "tracker": self.tracker_stats,
            "queues": self.queues,
            "detector": self.detector_report,
            "timings_ms": self.timings_ms,
        }
        if self.evaluation is not None:
            out["evaluation"] = {
                "source": "ground truth (evaluation only)",
                "counts": self.evaluation["counts"],
                "confusion": self.evaluation["confusion"]}
        if include_points and self.cloud is not None:
            xyz = self.cloud.xyz
            step = max(1, len(xyz) // max_points) if len(xyz) else 1
            out["points"] = {
                "stride": step,
                "total": int(len(xyz)),
                "xyz": [[round(float(p[0]), 2), round(float(p[1]), 2),
                         round(float(p[2]), 2)] for p in xyz[::step]],
            }
        return out
