"""
Scoring a reconstructed environment against known ground truth.

This module is what turns "the pipeline produced 5 objects" into a result.
It only ever runs against data whose truth is known exactly — which, in
this project, means scans produced by `synthetic.py` from the
authoritative map. There is deliberately no code path that scores a real
scan, because there is no labelled real scan of Keskustori and a number
produced against unlabelled data would be an invention.

Everything reported is a count or a distance. No score is normalised into
a single "accuracy %" figure that hides which part failed.
"""

import math

import numpy as np


# ── object detection ────────────────────────────────────────────────────

# Which detected classes count as a match for which ground-truth kind. A
# bus detected as "large_vehicle" is a correct vehicle detection; a bus
# detected as "vegetation" is not.
CLASS_EQUIVALENCE = {
    "vehicle":    {"vehicle", "large_vehicle"},
    "pedestrian": {"pedestrian"},
}


def match_objects(truth_objects, detected_objects, kind,
                  position_tolerance_m=2.5):
    """
    Greedy nearest-neighbour matching between ground-truth objects and
    detections, scored by footprint-centre distance.

    Greedy rather than optimal (Hungarian) assignment: with a tolerance
    well below the spacing between distinct objects, the two agree, and
    greedy keeps the matching explainable — each pair can be pointed at.
    Where they would disagree the scene is too crowded for the tolerance,
    and that shows up as unmatched objects rather than a silently
    different pairing.

    Returns a dict with matched pairs, misses, false positives and the
    error distribution over matched pairs.
    """
    acceptable = CLASS_EQUIVALENCE.get(kind, {kind})
    candidates = [d for d in detected_objects
                  if d.classification in acceptable]

    pairs = []
    for truth_index, truth in enumerate(truth_objects):
        tx, ty = truth["position"]
        for detection_index, detection in enumerate(candidates):
            dx, dy = detection.footprint_centre
            distance = math.hypot(dx - tx, dy - ty)
            if distance <= position_tolerance_m:
                pairs.append((distance, truth_index, detection_index))
    pairs.sort()

    used_truth, used_detection = set(), set()
    matches = []
    for distance, truth_index, detection_index in pairs:
        if truth_index in used_truth or detection_index in used_detection:
            continue
        used_truth.add(truth_index)
        used_detection.add(detection_index)
        truth = truth_objects[truth_index]
        detection = candidates[detection_index]
        entry = {
            "truth_id":        truth.get("id"),
            "detected_class":  detection.classification,
            "position_error_m": round(distance, 3),
            "truth_position":  [round(v, 3) for v in truth["position"]],
            "detected_position": [round(float(v), 3)
                                  for v in detection.footprint_centre],
            "point_count":     detection.point_count,
        }
        if "length" in truth:
            entry["length_error_m"] = round(
                float(detection.length) - float(truth["length"]), 3)
            entry["width_error_m"] = round(
                float(detection.width) - float(truth["width"]), 3)
        if "height" in truth:
            entry["height_error_m"] = round(
                float(detection.height) - float(truth["height"]), 3)
        if "heading_rad" in truth:
            entry["heading_error_deg"] = round(
                _heading_error_deg(detection.heading_rad,
                                   float(truth["heading_rad"])), 2)
        matches.append(entry)

    missed = [truth_objects[i].get("id", f"truth_{i}")
              for i in range(len(truth_objects)) if i not in used_truth]
    false_positives = [candidates[i].to_dict()
                       for i in range(len(candidates))
                       if i not in used_detection]

    errors = [m["position_error_m"] for m in matches]
    result = {
        "kind":              kind,
        "truth_count":       len(truth_objects),
        "detected_count":    len(candidates),
        "matched":           len(matches),
        "missed":            len(missed),
        "false_positives":   len(false_positives),
        "missed_ids":        missed,
        "recall":            (round(len(matches) / len(truth_objects), 4)
                              if truth_objects else None),
        "precision":         (round(len(matches) / len(candidates), 4)
                              if candidates else None),
        "position_tolerance_m": position_tolerance_m,
        "position_error_mean_m": (round(float(np.mean(errors)), 4)
                                  if errors else None),
        "position_error_max_m":  (round(float(np.max(errors)), 4)
                                  if errors else None),
        "matches":           matches,
        "false_positive_detail": false_positives[:10],
    }
    for key in ("length_error_m", "width_error_m", "height_error_m",
                "heading_error_deg"):
        values = [m[key] for m in matches if key in m]
        if values:
            result[f"{key}_mean"] = round(float(np.mean(np.abs(values))), 3)
            result[f"{key}_max"] = round(float(np.max(np.abs(values))), 3)
    return result


def _heading_error_deg(detected_rad, truth_rad):
    """
    Absolute heading error, modulo 180 degrees.

    A footprint's long axis is undirected: a car pointing north and the
    same car pointing south have the same oriented bounding box, and this
    pipeline has no way to tell them apart (it would need motion, or the
    asymmetry of a windscreen return). Scoring modulo 180 measures what the
    detector can actually determine, instead of charging it 180 degrees for
    a distinction it never claimed to make.
    """
    error = math.degrees(detected_rad - truth_rad) % 180.0
    return min(error, 180.0 - error)


# ── road geometry ───────────────────────────────────────────────────────

def _point_segment_distance(point, a, b):
    px, py = point
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    span_sq = dx * dx + dy * dy
    if span_sq < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / span_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def centreline_error(road_graph, truth_centrelines, sample_step_m=2.0):
    """
    How far the extracted road centrelines sit from the true ones.

    For every sample along every extracted edge, the distance to the
    nearest ground-truth road centreline. This is a one-sided measure —
    "is what we found really road?" — and is reported alongside its
    complement, `coverage`, which asks "did we find all of it?".
    """
    if road_graph is None or not road_graph.edges:
        return {"skipped": "no road graph", "samples": 0}
    segments = []
    for _road_id, points, _width in truth_centrelines:
        for a, b in zip(points, points[1:]):
            segments.append((a, b))
    if not segments:
        return {"skipped": "no ground-truth centrelines", "samples": 0}

    distances = []
    for edge in road_graph.edges:
        polyline = edge["polyline"]
        for a, b in zip(polyline, polyline[1:]):
            span = math.dist(a, b)
            steps = max(1, int(span / sample_step_m))
            for i in range(steps + 1):
                t = i / steps
                sample = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                distances.append(min(
                    _point_segment_distance(sample, s0, s1)
                    for s0, s1 in segments))

    distances = np.asarray(distances)
    return {
        "samples":        int(distances.size),
        "sample_step_m":  sample_step_m,
        "mean_error_m":   round(float(distances.mean()), 3),
        "median_error_m": round(float(np.median(distances)), 3),
        "p95_error_m":    round(float(np.percentile(distances, 95)), 3),
        "max_error_m":    round(float(distances.max()), 3),
        "within_1m":      round(float((distances <= 1.0).mean()), 4),
        "within_2m":      round(float((distances <= 2.0).mean()), 4),
        "within_5m":      round(float((distances <= 5.0).mean()), 4),
    }


def centreline_coverage(road_graph, truth_centrelines, sample_step_m=2.0,
                        tolerance_m=5.0):
    """
    The complement of `centreline_error`: what fraction of the true road
    network has an extracted centreline within `tolerance_m`.

    Reported separately because the two fail differently. A pipeline that
    extracts one perfect street out of sixteen scores a superb mean error
    and a terrible coverage; one that smears centrelines across the whole
    surface scores the reverse.
    """
    if not truth_centrelines:
        return {"skipped": "no ground-truth centrelines"}
    extracted = []
    if road_graph is not None:
        for edge in road_graph.edges:
            polyline = edge["polyline"]
            extracted.extend(zip(polyline, polyline[1:]))
    if not extracted:
        return {"covered_fraction": 0.0, "samples": 0,
                "note": "no extracted centreline"}

    covered, total = 0, 0
    per_road = {}
    for road_id, points, _width in truth_centrelines:
        road_covered, road_total = 0, 0
        for a, b in zip(points, points[1:]):
            span = math.dist(a, b)
            steps = max(1, int(span / sample_step_m))
            for i in range(steps + 1):
                t = i / steps
                sample = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                nearest = min(_point_segment_distance(sample, s0, s1)
                              for s0, s1 in extracted)
                road_total += 1
                if nearest <= tolerance_m:
                    road_covered += 1
        per_road[road_id] = round(road_covered / road_total, 3) if road_total else None
        covered += road_covered
        total += road_total

    return {
        "samples":          total,
        "tolerance_m":      tolerance_m,
        "covered_fraction": round(covered / total, 4) if total else 0.0,
        "roads_fully_covered": sum(1 for v in per_road.values()
                                   if v is not None and v >= 0.95),
        "roads_total":      len(per_road),
        "per_road":         per_road,
    }


def surface_area_error(environment, truth):
    """Carriageway area found, against the area the generator laid down."""
    measured = environment.carriageway_area_m2
    expected = truth.road_area_m2
    return {
        "measured_m2": round(measured, 1),
        "truth_m2":    round(expected, 1),
        "error_m2":    round(measured - expected, 1),
        "error_fraction": (round((measured - expected) / expected, 4)
                           if expected else None),
        "note": ("Rasterising a strip into square cells dilates it by up to "
                 "one cell along each edge, so a positive bias of roughly "
                 "(perimeter x cell_size) is expected and is not a "
                 "detection error."),
    }


def crossing_detection(environment, truth, tolerance_m=6.0):
    """
    How many ground-truth crossings have at least one detected marking
    cluster near them.

    A zebra crossing is detected as several separate bright clusters (one
    per painted band), so this is scored per crossing and not per marking:
    "how many crossings did the scan reveal", which is the question the map
    builder actually asks.
    """
    if not truth.crossings:
        return {"skipped": "no ground-truth crossings"}
    if not environment.markings:
        return {"crossings_truth": len(truth.crossings), "crossings_found": 0,
                "recall": 0.0, "note": "no markings detected"}

    centres = np.array([m["centre"] for m in environment.markings])
    found, missed = 0, []
    for crossing in truth.crossings:
        a = np.array(crossing["a"], dtype=float)
        b = np.array(crossing["b"], dtype=float)
        midpoint = (a + b) / 2.0
        span = float(np.linalg.norm(b - a))
        # Any marking within half the crossing's span plus the tolerance.
        distances = np.linalg.norm(centres - midpoint, axis=1)
        if (distances <= (span / 2.0 + tolerance_m)).any():
            found += 1
        else:
            missed.append(crossing["crossing_id"])
    return {
        "crossings_truth": len(truth.crossings),
        "crossings_found": found,
        "recall":          round(found / len(truth.crossings), 4),
        "markings_total":  len(environment.markings),
        "tolerance_m":     tolerance_m,
        "missed_ids":      missed[:10],
    }


def graph_validity(road_graph, truth, expected_junctions=None):
    """
    Structural checks on the extracted network: is it connected, does it
    have roughly the right number of junctions, are there dangling ends.

    Junction count is reported as a comparison, never as a pass/fail: a
    thinning-derived skeleton splits some junctions and merges others, and
    the honest statement is the pair of numbers.
    """
    if road_graph is None:
        return {"skipped": "no road graph"}
    summary = road_graph.summary()
    result = {
        "connected":        summary["connected"],
        "components":       summary["components"],
        "nodes":            summary["nodes"],
        "edges":            summary["edges"],
        "junctions_found":  summary["junctions"],
        "dangling_edges":   summary["dangling_edges"],
        "total_length_m":   summary["total_length_m"],
        "mean_width_m":     summary["mean_width_m"],
    }
    if expected_junctions is not None:
        result["junctions_expected"] = expected_junctions
        result["junction_count_error"] = summary["junctions"] - expected_junctions
    truth_length = sum(
        math.dist(a, b)
        for _road_id, points, _width in truth.road_centrelines
        for a, b in zip(points, points[1:]))
    if truth_length:
        result["truth_length_m"] = round(truth_length, 1)
        result["length_error_fraction"] = round(
            (summary["total_length_m"] - truth_length) / truth_length, 4)
    widths = [w for _r, _p, w in truth.road_centrelines]
    if widths and summary["mean_width_m"] is not None:
        result["truth_mean_width_m"] = round(float(np.mean(widths)), 2)
        result["width_error_m"] = round(
            summary["mean_width_m"] - float(np.mean(widths)), 2)
    return result


# ── one call ────────────────────────────────────────────────────────────

def validate(result, truth, expected_junctions=None,
             position_tolerance_m=2.5):
    """
    Score a PipelineResult against the GroundTruth that generated its cloud.

    Returns one dict covering object detection, road geometry, network
    structure and crossings, with every figure traceable to a count or a
    distance.
    """
    environment = result.environment
    report = {
        "objects": {
            "vehicles":    match_objects(truth.vehicles, result.objects,
                                         "vehicle", position_tolerance_m),
            "pedestrians": match_objects(truth.pedestrians, result.objects,
                                         "pedestrian", position_tolerance_m),
        },
        "surface":   surface_area_error(environment, truth),
        "crossings": crossing_detection(environment, truth),
        "graph":     graph_validity(environment.road_graph, truth,
                                    expected_junctions),
        "centreline_error":    centreline_error(environment.road_graph,
                                                truth.road_centrelines),
        "centreline_coverage": centreline_coverage(environment.road_graph,
                                                   truth.road_centrelines),
        "provenance": {
            "cloud_source":  environment.provenance.get("source"),
            "raw_points":    environment.provenance.get("raw_points"),
            "config":        environment.provenance.get("config"),
            "synthetic":     bool(environment.provenance
                                  .get("cloud_meta", {}).get("generator")),
            "limitations":   environment.provenance
                             .get("cloud_meta", {}).get("limitations", []),
        },
    }
    objects = report["objects"]
    report["headline"] = {
        "vehicle_recall":       objects["vehicles"]["recall"],
        "vehicle_precision":    objects["vehicles"]["precision"],
        "pedestrian_recall":    objects["pedestrians"]["recall"],
        "pedestrian_precision": objects["pedestrians"]["precision"],
        "road_graph_connected": report["graph"].get("connected"),
        "centreline_median_error_m":
            report["centreline_error"].get("median_error_m"),
        "centreline_coverage":
            report["centreline_coverage"].get("covered_fraction"),
        "crossing_recall":      report["crossings"].get("recall"),
    }
    return report
