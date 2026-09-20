"""
EnvironmentModel -> candidate simulation map.

The last stage of RAW -> PROCESSED -> VALIDATED ENVIRONMENT -> SIMULATION
MAP, and the one with the strictest rule attached:

    **This module never writes data/maps/keskustori.json.**

It produces a *candidate* map in its own file, with a validation report
saying what is sound about it and what is not. Promoting a candidate to
the authoritative map is a human decision made against that report, not
something a scan does to a running simulation.

What a scan can and cannot supply
---------------------------------
A candidate map built from a scan carries: road ids, centreline geometry,
measured carriageway width, a lane split derived from that width, and the
junction positions where streets meet. It does **not** carry signal phase
plans, speed limits, street names, pedestrian crossing linkage to
sidewalks, or spawn points, because none of those is present in a point
cloud. Every one of them is listed in the candidate's
`metadata.not_derived` and left absent rather than filled with a default
that would look like a measurement.
"""

import json
import math

from .road_graph import simplify_polyline


# A lane this wide is what the derived lane count is measured against.
# Chosen to match the authoritative map's own lane width so a candidate and
# the real map are directly comparable.
DEFAULT_LANE_WIDTH_M = 3.5

# Below this measured carriageway width a street is treated as
# single-lane-each-way rather than rounding down to zero lanes.
MIN_CARRIAGEWAY_WIDTH_M = 4.0

NOT_DERIVED_FROM_SCAN = (
    "traffic signal phase plans and timings",
    "posted speed limits",
    "street names",
    "right-of-way and turn restrictions",
    "crossing-to-sidewalk linkage (which kerb a crossing lands on)",
    "vehicle spawn points",
    "one-way restrictions and lane direction",
)


def _lane_count_from_width(width_m, lane_width=DEFAULT_LANE_WIDTH_M):
    """
    Lanes implied by a measured carriageway width.

    Always even and at least 2: the scan sees a carriageway, not its
    direction split, so the neutral reading of a two-way urban street is
    one lane each way. A width that supports 4+ lanes is reported as such.
    An odd result would assert a direction split the scan cannot see.
    """
    if width_m < MIN_CARRIAGEWAY_WIDTH_M:
        return 2
    lanes = int(round(width_m / lane_width))
    lanes = max(2, lanes)
    if lanes % 2:
        lanes -= 1
    return max(2, lanes)


def _offset_polyline(points, offset_m):
    """
    Offset a polyline laterally by `offset_m` (positive = left of travel).

    Per-segment offsetting with vertex averaging: enough for the gentle
    bends of an urban street grid, and it is stated as a limitation for
    tight corners, where a proper mitred offset would be needed.
    """
    if len(points) < 2:
        return list(points)
    normals = []
    for a, b in zip(points, points[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        span = math.hypot(dx, dy)
        if span < 1e-9:
            normals.append((0.0, 0.0))
        else:
            normals.append((-dy / span, dx / span))
    offset = []
    for index, point in enumerate(points):
        if index == 0:
            nx, ny = normals[0]
        elif index == len(points) - 1:
            nx, ny = normals[-1]
        else:
            ax, ay = normals[index - 1]
            bx, by = normals[index]
            nx, ny = (ax + bx) / 2.0, (ay + by) / 2.0
            norm = math.hypot(nx, ny)
            if norm > 1e-9:
                nx, ny = nx / norm, ny / norm
        offset.append((point[0] + nx * offset_m, point[1] + ny * offset_m))
    return offset


def build_candidate_map(environment, name="lidar_candidate",
                        simplify_tolerance_m=1.0,
                        min_road_length_m=0.0):
    """
    Convert an EnvironmentModel into a candidate simulation map dict.

    Returns (map_dict, build_report). The map follows the same schema the
    simulation's loader reads (roads/lanes/intersections/traffic_signals/
    sidewalks/crosswalks/spawn_points), with the sections a scan cannot
    supply present but empty, so the shape is recognisable and the gaps
    are obvious.

    `min_road_length_m` defaults to 0: the road graph has already pruned
    its thinning spurs, so every edge that survives to here is a street
    between two places. Dropping short ones at this stage was measured to
    remove 68 of 121 edges and split a connected network into 19
    components — the connector between two junctions 12 m apart is short
    *and* load-bearing. Raise it only with that trade in mind.
    """
    graph = environment.road_graph
    if graph is None or not graph.edges:
        return None, {"error": "environment has no road graph",
                      "roads": 0}

    roads = []
    skipped_short = 0
    for edge in graph.edges:
        if edge["length_m"] < min_road_length_m:
            skipped_short += 1
            continue
        polyline = simplify_polyline(edge["polyline"], simplify_tolerance_m)
        geometry = [[round(float(x), 2), round(float(y), 2)]
                    for x, y in polyline]
        if len(geometry) < 2:
            skipped_short += 1
            continue
        width = float(edge["width_m"])
        lane_count = _lane_count_from_width(width)
        lane_width = width / lane_count

        lanes = []
        for lane_index in range(lane_count):
            # Lanes are laid out symmetrically about the centreline. The
            # forward/backward labelling is a CONVENTION, not a
            # measurement: a scan sees a carriageway, not which side
            # traffic drives on. It is recorded as such in the report.
            side = lane_index - (lane_count - 1) / 2.0
            centreline = _offset_polyline(polyline, side * lane_width)
            lanes.append({
                "id":        f"lane_{edge['edge_id']}_{lane_index}",
                "direction": "forward" if side < 0 else "backward",
                "width":     round(lane_width, 2),
                "centerline": [[round(float(x), 2), round(float(y), 2)]
                               for x, y in centreline],
                "speed_limit": 0,      # not derivable; 0 = unknown
            })

        roads.append({
            "id":       f"road_{edge['edge_id']}",
            "name":     f"Unnamed ({edge['edge_id']})",
            "geometry": geometry,
            "lanes":    lanes,
            "speed_limit": 0,
            "measured": {
                "carriageway_width_m": round(width, 2),
                "width_range_m":       [edge["width_min_m"], edge["width_max_m"]],
                "length_m":            edge["length_m"],
                "from_node":           edge["from"],
                "to_node":             edge["to"],
            },
        })

    # Junction degree is taken from the graph's ADJACENCY, not from the
    # skeleton pixel's neighbour count: a thinning blob can have four
    # skeleton neighbours while only two streets actually attach to it, and
    # using the pixel count turned 22 real junctions into 103.
    adjacency = graph.adjacency()

    intersections = []
    for node_id, node in graph.nodes.items():
        if len(adjacency.get(node_id, ())) < 3:
            continue
        x, y = node["position"]
        intersections.append({
            "id":       f"intersection_{node_id}",
            "name":     f"Unnamed junction ({node_id})",
            "position": [round(float(x), 2), round(float(y), 2)],
            # Deliberately absent: a scan sees where streets meet, not how
            # the junction is controlled.
            "traffic_signal_id": None,
            "incoming_lanes": [],
            "outgoing_lanes": [],
            "phases": [],
            "measured": {"street_degree": len(adjacency.get(node_id, ())),
                         "skeleton_degree": node.get("degree"),
                         "node_cells": node.get("cells")},
        })

    crosswalks = []
    for marking in environment.markings:
        # Markings are reported as detected geometry, NOT promoted to
        # crossings: telling a zebra band from a stop line or a lane line
        # needs the road context and the band grouping that this stage does
        # not do. They are carried so a human (or a later stage) can.
        crosswalks.append({
            "id":       f"marking_{marking['marking_id']}",
            "pos":      marking["centre"],
            "kind":     "detected_marking",
            "heading_deg": marking["heading_deg"],
            "length_m": marking["length_m"],
            "width_m":  marking["width_m"],
            "confirmed": False,
        })

    (min_x, min_y), (max_x, max_y) = environment.bounds
    candidate = {
        "metadata": {
            "version":     "2.0",
            "city":        name,
            "crs":         environment.crs,
            "description": (
                "CANDIDATE map reconstructed from a LiDAR scan by "
                "src/lidar/map_builder.py. Not authoritative. "
                "data/maps/keskustori.json remains the simulation's only "
                "map until a human promotes a candidate."),
            "source":      environment.provenance.get("source"),
            "bounds": {"min_x": round(min_x, 1), "max_x": round(max_x, 1),
                       "min_z": round(min_y, 1), "max_z": round(max_y, 1)},
            "not_derived": list(NOT_DERIVED_FROM_SCAN),
            "environment_notes": list(environment.notes),
        },
        "roads":          roads,
        "intersections":  intersections,
        "traffic_signals": [],
        "sidewalks":      [],
        "crosswalks":     crosswalks,
        "spawn_points":   [],
    }

    report = {
        "roads":            len(roads),
        "lanes":            sum(len(r["lanes"]) for r in roads),
        "intersections":    len(intersections),
        "detected_markings": len(crosswalks),
        "skipped_short":    skipped_short,
        "min_road_length_m": min_road_length_m,
        "lane_direction_is_convention": True,
        "empty_sections":   ["traffic_signals", "sidewalks", "spawn_points"],
    }
    return candidate, report


def validate_candidate_map(candidate, environment=None):
    """
    Structural checks on a candidate map, independent of how it was built.

    Checks:
      * every road has >= 2 geometry points and >= 1 lane;
      * every lane centreline has the same number of points as its road;
      * road lengths are positive and finite;
      * every intersection position falls inside the map bounds;
      * the road network is connected, via shared junction nodes;
      * measured carriageway widths are plausible for an urban street.

    Returns a dict with `valid` and a list of `problems`. The candidate is
    NOT modified, and nothing is silently repaired.
    """
    problems = []
    warnings = []

    roads = candidate.get("roads", [])
    if not roads:
        problems.append("candidate has no roads")

    bounds = candidate.get("metadata", {}).get("bounds", {})
    for road in roads:
        geometry = road.get("geometry", [])
        if len(geometry) < 2:
            problems.append(f"{road['id']}: fewer than 2 geometry points")
            continue
        length = sum(math.dist(a, b) for a, b in zip(geometry, geometry[1:]))
        if not math.isfinite(length) or length <= 0:
            problems.append(f"{road['id']}: non-positive length {length}")
        if not road.get("lanes"):
            problems.append(f"{road['id']}: no lanes")
        for lane in road.get("lanes", []):
            centreline = lane.get("centerline", [])
            if len(centreline) != len(geometry):
                problems.append(
                    f"{lane['id']}: centreline has {len(centreline)} points, "
                    f"road geometry has {len(geometry)}")
            if lane.get("width", 0) <= 0:
                problems.append(f"{lane['id']}: non-positive width")
        width = road.get("measured", {}).get("carriageway_width_m")
        if width is not None and not (2.0 <= width <= 40.0):
            warnings.append(
                f"{road['id']}: measured carriageway width {width} m is "
                "outside the plausible urban range 2-40 m")

    if bounds:
        for intersection in candidate.get("intersections", []):
            x, z = intersection["position"]
            if not (bounds["min_x"] <= x <= bounds["max_x"]
                    and bounds["min_z"] <= z <= bounds["max_z"]):
                problems.append(
                    f"{intersection['id']}: position {[x, z]} outside map bounds")

    # Connectivity over the junction nodes the roads reference.
    adjacency = {}
    for road in roads:
        measured = road.get("measured", {})
        a, b = measured.get("from_node"), measured.get("to_node")
        if a is None or b is None:
            continue
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    components = 0
    seen = set()
    for node in adjacency:
        if node in seen:
            continue
        components += 1
        stack = [node]
        seen.add(node)
        while stack:
            current = stack.pop()
            for neighbour in adjacency.get(current, ()):
                if neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
    if components > 1:
        problems.append(
            f"road network is not connected: {components} components")

    empty_sections = [name for name in
                      ("traffic_signals", "sidewalks", "spawn_points")
                      if not candidate.get(name)]

    return {
        "valid":     not problems,
        "problems":  problems,
        "warnings":  warnings,
        "roads":     len(roads),
        "lanes":     sum(len(r.get("lanes", [])) for r in roads),
        "intersections": len(candidate.get("intersections", [])),
        "components": components,
        "connected": components <= 1,
        "empty_sections": empty_sections,
        "usable_for_simulation": False if empty_sections else not problems,
        "usable_reason": (
            "A map with no traffic signals, sidewalks or spawn points "
            "cannot drive this simulation. Those sections are not present "
            "in a point cloud; a candidate supplies geometry, and the rest "
            "has to come from a human or another source."
            if empty_sections else "all required sections present"),
    }


def write_candidate_map(candidate, path):
    """
    Write a candidate map to disk.

    Refuses to write over the authoritative map. That is not a courtesy
    check: the whole design of this package rests on the simulation having
    exactly one map that a scan cannot touch.
    """
    path = str(path)
    normalised = path.replace("\\", "/").lower()
    if normalised.endswith("data/maps/keskustori.json"):
        raise ValueError(
            "refusing to overwrite the authoritative map "
            "data/maps/keskustori.json with a scan-derived candidate; "
            "write it elsewhere and promote it deliberately")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(candidate, handle, indent=2)
    return path
