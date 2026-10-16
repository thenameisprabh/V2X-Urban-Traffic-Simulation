"""
Scoring perception against the simulator's ground truth.

This is the ONLY perception module allowed to read `LidarScan.truth`. It
exists so detection quality is a measured number rather than a claim.

Association is by point membership, not by distance: a detection's points
carry (hidden) labels of the surface each ray actually hit, so the object
a detection "is" is the majority label among its own points. That makes
splits (two detections of one object), merges (one detection spanning two
objects) and misclassifications countable exactly, instead of depending on
a distance gate that would hide them.
"""

import math
from collections import Counter

import numpy as np

from .detector import PEDESTRIAN, STATIC_OBSTACLE, UNKNOWN, VEHICLE


KIND_TO_CLASS = {"vehicle": VEHICLE, "pedestrian": PEDESTRIAN,
                 "building": STATIC_OBSTACLE, "ground": None}
DYNAMIC_KINDS = ("vehicle", "pedestrian")
VISIBILITY_THRESHOLDS = (1, 5, 10)
MERGE_SHARE = 0.30


def evaluate_scan(scan, detections):
    """
    Score one sweep. Returns a dict of counts (not ratios) so that results
    from many sweeps can be summed before any ratio is taken.
    """
    ids = scan.truth["point_object_ids"]
    kinds = scan.truth["point_kinds"]
    objects = scan.truth["objects"]

    # points per dynamic truth object
    points_per_obj = Counter()
    for oid, kind in zip(ids, kinds):
        if kind in DYNAMIC_KINDS:
            points_per_obj[oid] += 1

    counts = Counter()
    confusion = Counter()
    pos_errors = []
    detected_objects = Counter()
    dominant_by_det = {}

    for det in detections:
        members = det.point_indices
        labels = Counter(zip(ids[members], kinds[members]))
        (dom_id, dom_kind), dom_n = labels.most_common(1)[0]
        purity = dom_n / max(1, len(members))
        dominant_by_det[det.id] = (dom_id, dom_kind, purity)

        counts[f"detections_{det.cls}"] += 1
        confusion[(dom_kind, det.cls)] += 1

        dynamic_det = det.cls in (VEHICLE, PEDESTRIAN)
        if dom_kind in DYNAMIC_KINDS:
            detected_objects[dom_id] += 1
            truth = objects.get(dom_id)
            if truth is not None:
                pos_errors.append(math.hypot(det.x - truth["x"],
                                             det.z - truth["z"]))
            # a merge: a second dynamic object contributes a real share
            second = [n for (oid, k), n in labels.items()
                      if k in DYNAMIC_KINDS and oid != dom_id]
            if second and max(second) / len(members) >= MERGE_SHARE:
                counts["merges"] += 1
            if dynamic_det:
                counts["dynamic_true_positive_detections"] += 1
                if KIND_TO_CLASS[dom_kind] == det.cls:
                    counts["dynamic_class_correct"] += 1
        elif dynamic_det:
            # a VEHICLE/PEDESTRIAN detection made of ground or building
            counts["dynamic_false_positive_detections"] += 1
        if dynamic_det:
            counts["dynamic_detections"] += 1

    # splits: more than one detection dominated by the same object
    counts["splits"] = sum(n - 1 for n in detected_objects.values() if n > 1)

    correctly_classified = {
        dominant_by_det[d.id][0] for d in detections
        if KIND_TO_CLASS.get(dominant_by_det[d.id][1]) == d.cls}
    for k in VISIBILITY_THRESHOLDS:
        visible = [oid for oid, n in points_per_obj.items() if n >= k]
        counts[f"visible_ge{k}"] = len(visible)
        counts[f"detected_ge{k}"] = sum(1 for oid in visible
                                        if detected_objects.get(oid))
        counts[f"class_correct_ge{k}"] = sum(
            1 for oid in visible if oid in correctly_classified)

    # everything dynamic in reach, seen or not (occlusion accounting)
    reach = scan.stats["effective_range_m"]
    ox, oz = scan.origin
    in_reach = [oid for oid, o in objects.items()
                if o["kind"] in DYNAMIC_KINDS
                and oid != scan.truth.get("host_vehicle_id")
                and math.hypot(o["x"] - ox, o["z"] - oz) <= reach]
    counts["dynamic_in_reach"] = len(in_reach)
    counts["dynamic_in_reach_no_points"] = sum(
        1 for oid in in_reach if points_per_obj.get(oid, 0) == 0)

    return {"counts": dict(counts),
            "confusion": {f"{t}->{p}": n for (t, p), n in confusion.items()},
            "position_errors_m": pos_errors,
            # det id -> (truth id, truth kind, purity); consumed by
            # TrackingEvaluator, never by the tracker
            "detection_truth": dominant_by_det}


def aggregate(results):
    """Sum per-scan results and derive ratios. Ratios are None when the
    denominator is zero, never 0 or 1 by default."""
    counts = Counter()
    confusion = Counter()
    errors = []
    for r in results:
        if r is None:
            continue
        counts.update(r["counts"])
        confusion.update(r["confusion"])
        errors.extend(r["position_errors_m"])

    def ratio(num, den):
        return round(counts[num] / counts[den], 4) if counts[den] else None

    summary = {
        "scans": len(results),
        "counts": dict(sorted(counts.items())),
        "confusion": dict(sorted(confusion.items())),
        "dynamic_precision": ratio("dynamic_true_positive_detections",
                                   "dynamic_detections"),
        "dynamic_class_precision": ratio("dynamic_class_correct",
                                         "dynamic_detections"),
    }
    for k in VISIBILITY_THRESHOLDS:
        summary[f"recall_ge{k}pts"] = ratio(f"detected_ge{k}", f"visible_ge{k}")
        summary[f"class_recall_ge{k}pts"] = ratio(f"class_correct_ge{k}",
                                                  f"visible_ge{k}")
    summary["occluded_or_unseen_share"] = ratio("dynamic_in_reach_no_points",
                                                "dynamic_in_reach")
    if errors:
        arr = np.asarray(errors)
        summary["position_error_m"] = {
            "mean": round(float(arr.mean()), 3),
            "median": round(float(np.median(arr)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "max": round(float(arr.max()), 3),
            "n": int(arr.size),
        }
    else:
        summary["position_error_m"] = None
    return summary


def _stats(values):
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": round(float(arr.mean()), 3),
            "median": round(float(np.median(arr)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "max": round(float(arr.max()), 3), "n": int(arr.size)}


class TrackingEvaluator:
    """
    Scores one sensor's tracks against ground truth, frame by frame.

    * ID switch: a truth object whose confirmed track id changes between
      frames (the standard CLEAR-MOT definition).
    * Purity: share of a track's updates that came from its majority truth
      object.
    * Velocity error: |track velocity - truth velocity|, where truth
      velocity is the truth object's DISPLACEMENT between this sensor's
      consecutive sweeps. Scored only once a track has >= settle_hits
      updates, so filter start-up is reported separately, not averaged in.
    * Pose-speed ratio: truth displacement speed / the engine's nominal
      speed, split by whether the vehicle is on a turn arc -- an
      independent measurement of open item 6 (turn-arc pose speed).
    """

    def __init__(self, settle_hits=5):
        self.settle_hits = settle_hits
        self.truth_to_track = {}
        self.track_truths = {}
        self.prev_truth = {}
        self.prev_time = None
        self.counts = Counter()
        self.vel_err = {"vehicle": [], "pedestrian": []}
        self.vel_err_unsettled = []
        self.speed_err = {"vehicle": [], "pedestrian": []}
        self.pose_ratio = {"straight": [], "turn_arc": []}

    def update(self, frame_time, tracks, detection_truth, truth_objects):
        truth_vel = {}
        if self.prev_time is not None and frame_time > self.prev_time:
            dt = frame_time - self.prev_time
            for oid, o in truth_objects.items():
                prev = self.prev_truth.get(oid)
                if prev is None:
                    continue
                vx, vz = (o["x"] - prev[0]) / dt, (o["z"] - prev[1]) / dt
                truth_vel[oid] = (vx, vz)
                if o["kind"] == "vehicle" and o.get("speed_mps", 0) > 2.0:
                    key = "turn_arc" if o.get("on_turn_arc") else "straight"
                    self.pose_ratio[key].append(
                        math.hypot(vx, vz) / o["speed_mps"])
        for t in tracks:
            if not t.confirmed:
                continue
            self.counts["confirmed_track_frames"] += 1
            if not t.updated:
                self.counts["coasting_track_frames"] += 1
                continue
            det = t.last_detection
            tid, kind, _purity = detection_truth.get(det.id, (None, None, 0))
            if kind not in DYNAMIC_KINDS:
                self.counts["false_track_updates"] += 1
                continue
            self.counts["matched_updates"] += 1
            prev_track = self.truth_to_track.get(tid)
            if prev_track is not None and prev_track != t.track_id:
                self.counts["id_switches"] += 1
            self.truth_to_track[tid] = t.track_id
            self.track_truths.setdefault(t.track_id, Counter())[tid] += 1
            if tid in truth_vel:
                tv = truth_vel[tid]
                err = math.hypot(t.velocity[0] - tv[0], t.velocity[1] - tv[1])
                if t.hits >= self.settle_hits:
                    self.vel_err[kind].append(err)
                    self.speed_err[kind].append(
                        abs(t.speed - math.hypot(*tv)))
                else:
                    self.vel_err_unsettled.append(err)
        self.prev_truth = {oid: (o["x"], o["z"]) for oid, o in truth_objects.items()}
        self.prev_time = frame_time

    def summary(self):
        purities = [c.most_common(1)[0][1] / sum(c.values())
                    for c in self.track_truths.values()]
        matched = self.counts["matched_updates"]
        return {
            "counts": dict(self.counts),
            "tracks_scored": len(self.track_truths),
            "truth_objects_tracked": len(self.truth_to_track),
            "id_switches_per_100_updates": (
                round(100.0 * self.counts["id_switches"] / matched, 3)
                if matched else None),
            "track_purity_mean": (round(float(np.mean(purities)), 4)
                                  if purities else None),
            "velocity_error_mps": {k: _stats(v) for k, v in self.vel_err.items()},
            "speed_error_mps": {k: _stats(v) for k, v in self.speed_err.items()},
            "velocity_error_unsettled_mps": _stats(self.vel_err_unsettled),
            "truth_pose_speed_ratio": {k: _stats(v)
                                       for k, v in self.pose_ratio.items()},
        }


class PredictionEvaluator:
    """
    Measured error of the kinematic predictor on real tracks.

    At each frame, every confirmed, updated track whose detection maps to a
    truth object is predicted at each horizon. When a later frame of the
    same sensor reaches that target time (within half a sweep), the
    prediction is compared with the truth object's actual position then.
    Errors are split by horizon, class and prediction model. Objects that
    left the scene before the target time are counted, not scored.
    """

    def __init__(self, predictor, horizons=(0.5, 1.0, 2.0, 3.0, 5.0),
                 tolerance_s=0.05):
        self.predictor = predictor
        self.horizons = horizons
        self.tolerance_s = tolerance_s
        self.pending = []          # (target_time, h, truth_id, cls, model, x, z)
        self.errors = {}           # (h, cls, model) -> [m]
        self.counts = Counter()

    def update(self, frame_time, tracks, detection_truth, truth_objects):
        still = []
        for item in self.pending:
            target, h, tid, cls, model, px, pz = item
            if frame_time + self.tolerance_s < target:
                still.append(item)
                continue
            if abs(frame_time - target) > self.tolerance_s:
                self.counts["missed_target_frame"] += 1
                continue
            o = truth_objects.get(tid)
            if o is None:
                self.counts["object_gone"] += 1
                continue
            self.errors.setdefault((h, cls, model), []).append(
                math.hypot(px - o["x"], pz - o["z"]))
        self.pending = still
        for t in tracks:
            if not t.confirmed or not t.updated:
                continue
            tid, kind, _p = detection_truth.get(t.last_detection.id, (None, None, 0))
            if kind not in DYNAMIC_KINDS:
                continue
            d = t.to_dict()
            pred = self.predictor.predict_object({
                "id": t.track_id, "cls": t.cls, "position": t.position,
                "velocity": t.velocity, "accel_long": d["longitudinal_accel_mps2"],
                "sigma_pos": d["position_sigma_m"], "sigma_vel": d["velocity_sigma_mps"],
                "association": t.association}, frame_time)
            for h in self.horizons:
                _dt, x, z, _vx, _vz, _s = pred.at(h)
                self.pending.append((frame_time + h, h, tid, t.cls, pred.model, x, z))
            self.counts["predictions"] += 1

    def summary(self):
        out = {"counts": dict(self.counts), "by_horizon": {}}
        for (h, cls, model), errs in sorted(self.errors.items()):
            out["by_horizon"].setdefault(str(h), {})[f"{cls}/{model}"] = _stats(errs)
        return out
