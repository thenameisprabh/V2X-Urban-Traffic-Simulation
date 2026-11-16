"""
Road-network graph extraction from a drivable-surface mask.

Why a graph and not a list of corridors
---------------------------------------
An urban road surface is one connected region, not a set of separate
strips: every street in Keskustori touches every other. Fitting a single
centreline to that connected component — which is what a principal-axis
corridor fit does — produces a polyline that runs diagonally across the
whole city and means nothing.

The structure a road network actually has is a graph: segments that meet
at junctions. This module recovers it:

    surface mask
      -> morphological thinning (Zhang-Suen)   -> 1-pixel skeleton
      -> neighbour counting                    -> endpoints and junctions
      -> path tracing between nodes            -> edges as polylines
      -> distance transform sampled along edge -> measured width
      -> polyline simplification               -> map-sized geometry

That gives exactly what Phase 9's map connectivity check needs: nodes,
edges, degrees, and whether the graph is connected.

Zhang-Suen is implemented here rather than imported because
scikit-image is not installed in this environment, and the algorithm is
small, standard and exactly specifiable — see the two sub-iteration
conditions below, which are the published ones.
"""

from typing import Any

import math

import numpy as np


def zhang_suen_thin(mask, max_iterations=200):
    """
    Thin a binary mask to a 1-pixel-wide skeleton (Zhang & Suen, 1984).

    Both sub-iterations delete a foreground pixel P1 when:
        (a) 2 <= B(P1) <= 6      — it has between 2 and 6 foreground
                                   neighbours, so it is neither an isolated
                                   point nor an interior pixel;
        (b) A(P1) == 1           — exactly one 0->1 transition going round
                                   its eight neighbours, so deleting it
                                   cannot disconnect the shape;
        (c)/(d) differ between the two sub-iterations and are what make the
                thinning symmetric rather than biased to one side.

    Returns the skeleton as a bool array of the same shape.
    """
    image = np.ascontiguousarray(mask.astype(bool)).copy()
    padded_shape = (image.shape[0] + 2, image.shape[1] + 2)

    for _ in range(max_iterations):
        changed = False
        for sub_iteration in (0, 1):
            padded = np.zeros(padded_shape, dtype=np.uint8)
            padded[1:-1, 1:-1] = image

            # The eight neighbours, named as in the paper (P2 is north,
            # then clockwise).
            p2 = padded[0:-2, 1:-1]
            p3 = padded[0:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, 0:-2]
            p8 = padded[1:-1, 0:-2]
            p9 = padded[0:-2, 0:-2]

            neighbours = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            sequence = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            transitions = sum(
                ((sequence[i] == 0) & (sequence[i + 1] == 1)).astype(np.uint8)
                for i in range(8))

            condition = image & (neighbours >= 2) & (neighbours <= 6) \
                & (transitions == 1)
            if sub_iteration == 0:
                condition &= (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                condition &= (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)

            if condition.any():
                image = image & ~condition
                changed = True
        if not changed:
            break
    return image


_NEIGHBOUR_OFFSETS = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1),           (0, 1),
                      (1, -1),  (1, 0),  (1, 1)]


def _neighbour_count(skeleton):
    padded = np.zeros((skeleton.shape[0] + 2, skeleton.shape[1] + 2),
                      dtype=np.uint8)
    padded[1:-1, 1:-1] = skeleton
    total = np.zeros(skeleton.shape, dtype=np.uint8)
    for dx, dy in _NEIGHBOUR_OFFSETS:
        total += padded[1 + dx: 1 + dx + skeleton.shape[0],
                        1 + dy: 1 + dy + skeleton.shape[1]]
    return total * skeleton


def simplify_polyline(points, tolerance):
    """
    Ramer-Douglas-Peucker simplification.

    A skeleton traced pixel by pixel gives one vertex per cell; a 400 m
    street becomes 400 points. The map only needs the vertices that carry
    shape, and `tolerance` states exactly how much geometric error that
    reduction is allowed to introduce.
    """
    if len(points) <= 2:
        return list(points)
    points = [tuple(float(v) for v in p) for p in points]

    def recurse(start, end):
        ax, ay = points[start]
        bx, by = points[end]
        dx, dy = bx - ax, by - ay
        span = math.hypot(dx, dy)
        worst_index, worst_distance = -1, 0.0
        for i in range(start + 1, end):
            px, py = points[i]
            if span < 1e-12:
                distance = math.hypot(px - ax, py - ay)
            else:
                distance = abs(dy * px - dx * py + bx * ay - by * ax) / span
            if distance > worst_distance:
                worst_index, worst_distance = i, distance
        if worst_distance <= tolerance or worst_index < 0:
            return [points[start], points[end]]
        left = recurse(start, worst_index)
        right = recurse(worst_index, end)
        return left[:-1] + right

    return recurse(0, len(points) - 1)


class RoadGraph:
    """
    Nodes (junctions and street ends) and edges (street segments).

    Attributes:
        nodes: {node_id: {"position": (x, y), "degree": int, "kind": str}}
        edges: list of dicts with `edge_id`, `from`, `to`, `polyline`,
            `length_m`, `width_m`, `width_min_m`, `width_max_m`.
    """

    def __init__(self, nodes, edges, report=None):
        self.nodes = nodes
        self.edges = edges
        self.report = dict(report or {})

    # ── connectivity ────────────────────────────────────────────────────

    def adjacency(self):
        adjacency = {node_id: set() for node_id in self.nodes}
        for edge in self.edges:
            a, b = edge["from"], edge["to"]
            if a in adjacency and b in adjacency and a != b:
                adjacency[a].add(b)
                adjacency[b].add(a)
        return adjacency

    def connected_components(self):
        adjacency = self.adjacency()
        seen, components = set(), []
        for node_id in self.nodes:
            if node_id in seen:
                continue
            stack, component = [node_id], []
            seen.add(node_id)
            while stack:
                current = stack.pop()
                component.append(current)
                for neighbour in adjacency[current]:
                    if neighbour not in seen:
                        seen.add(neighbour)
                        stack.append(neighbour)
            components.append(sorted(component))
        return components

    def is_connected(self):
        return len(self.connected_components()) <= 1

    def dangling_edges(self):
        """Edges with an endpoint of degree 1 — a street that stops dead."""
        adjacency = self.adjacency()
        return [e["edge_id"] for e in self.edges
                if len(adjacency.get(e["from"], ())) <= 1
                or len(adjacency.get(e["to"], ())) <= 1]

    @property
    def total_length_m(self):
        return float(sum(e["length_m"] for e in self.edges))

    def summary(self):
        components = self.connected_components()
        degrees = {node_id: len(neighbours)
                   for node_id, neighbours in self.adjacency().items()}
        junctions = sum(1 for d in degrees.values() if d >= 3)
        return {
            "nodes":               len(self.nodes),
            "edges":               len(self.edges),
            "junctions":           junctions,
            "endpoints":           sum(1 for d in degrees.values() if d == 1),
            "connected":           len(components) <= 1,
            "components":          len(components),
            "largest_component":   max((len(c) for c in components), default=0),
            "dangling_edges":      len(self.dangling_edges()),
            "total_length_m":      round(self.total_length_m, 1),
            "mean_width_m":        (round(float(np.mean(
                [e["width_m"] for e in self.edges])), 2) if self.edges else None),
            **self.report,
        }

    def to_dict(self):
        return {
            "summary": self.summary(),
            "nodes": {node_id: {"position": [round(v, 2) for v in data["position"]],
                                "kind": data["kind"]}
                      for node_id, data in self.nodes.items()},
            "edges": [
                {**{k: v for k, v in edge.items() if k != "polyline"},
                 "polyline": [[round(x, 2), round(y, 2)]
                              for x, y in edge["polyline"]]}
                for edge in self.edges],
        }


def extract_road_graph(surface_mask, cell_size, origin, min_edge_length_m=8.0,
                       simplify_tolerance_m=1.0, close_iterations=1,
                       min_width_m=2.5):
    """
    Build a RoadGraph from a drivable-surface occupancy mask.

    Args:
        surface_mask: (nx, ny) bool, True where there is drivable surface.
        cell_size: metres per cell.
        origin: world (x, y) of the mask's (0, 0) corner.
        min_edge_length_m: skeleton branches shorter than this are pruned.
            Thinning always produces short spurs at wide areas (a junction
            apron sprouts stubs); below roughly a lane width they are
            artefacts of the thinning, not streets.
        simplify_tolerance_m: Douglas-Peucker tolerance for edge polylines.
        min_width_m: an edge whose measured width is below this is not a
            carriageway; reported, and excluded from the graph.
    """
    try:
        from scipy import ndimage
    except ImportError:
        return RoadGraph({}, [], {"skipped": "scipy.ndimage unavailable"})

    mask = surface_mask.astype(bool)
    if close_iterations > 0:
        mask = ndimage.binary_closing(
            mask, structure=np.ones((3, 3), dtype=bool),
            iterations=close_iterations)
    if not mask.any():
        return RoadGraph({}, [], {"skipped": "empty surface mask"})

    distance = ndimage.distance_transform_edt(mask) * cell_size
    skeleton = zhang_suen_thin(mask)
    if not skeleton.any():
        return RoadGraph({}, [], {"skipped": "thinning produced no skeleton"})

    counts = _neighbour_count(skeleton)
    node_mask = skeleton & ((counts == 1) | (counts >= 3))

    # A junction is usually a small blob of >=3-degree pixels; collapse each
    # blob to one node at its centroid so a crossroads is one junction and
    # not four.
    label_fn: Any = ndimage.label
    node_labels, node_count = label_fn(
        node_mask, structure=np.ones((3, 3), dtype=bool))
    nodes = {}
    pixel_to_node = {}
    for label_id in range(1, node_count + 1):
        cells = np.argwhere(node_labels == label_id)
        centroid = cells.mean(axis=0)
        degree_here = int(counts[node_labels == label_id].max())
        node_id = f"node_{label_id:03d}"
        nodes[node_id] = {
            "position": (origin[0] + (centroid[0] + 0.5) * cell_size,
                         origin[1] + (centroid[1] + 0.5) * cell_size),
            "degree":   degree_here,
            "kind":     "endpoint" if degree_here == 1 else "junction",
            "cells":    int(cells.shape[0]),
        }
        for cx, cy in cells:
            pixel_to_node[(int(cx), int(cy))] = node_id

    edges = []
    visited_links = set()
    pruned_short = 0
    pruned_narrow = 0

    def trace(from_pixel, first_step):
        """Walk the skeleton from a node pixel until another node is met."""
        path = [from_pixel, first_step]
        previous, current = from_pixel, first_step
        seen = {from_pixel, first_step}
        while True:
            if current in pixel_to_node:
                return path, pixel_to_node[current]
            options = []
            for dx, dy in _NEIGHBOUR_OFFSETS:
                nxt = (current[0] + dx, current[1] + dy)
                if nxt == previous or nxt in seen:
                    continue
                if (0 <= nxt[0] < skeleton.shape[0]
                        and 0 <= nxt[1] < skeleton.shape[1]
                        and skeleton[nxt]):
                    options.append(nxt)
            if not options:
                return path, None                    # genuine dead end
            # Reaching a node ends the edge, whichever neighbour it is. A
            # junction is a *blob* of node pixels, so the last few metres
            # of an approach often touch two or three of them at once;
            # bailing out on "more than one way forward" there was what
            # left a quarter of this map's streets unattached to the
            # junction they visibly run into.
            node_options = [o for o in options if o in pixel_to_node]
            if node_options:
                chosen = node_options[0]
                path.append(chosen)
                return path, pixel_to_node[chosen]
            if len(options) > 1:
                # A fork off a degree-2 pixel: the thinning left a small
                # loop. Continue along the straightest branch so the edge
                # still terminates somewhere, rather than abandoning it.
                direction = (current[0] - previous[0], current[1] - previous[1])
                options.sort(key=lambda o: -(
                    (o[0] - current[0]) * direction[0]
                    + (o[1] - current[1]) * direction[1]))
            previous, current = current, options[0]
            seen.add(current)
            path.append(current)

    for node_id, data in nodes.items():
        node_cells = [p for p, n in pixel_to_node.items() if n == node_id]
        for cell in node_cells:
            for dx, dy in _NEIGHBOUR_OFFSETS:
                neighbour = (cell[0] + dx, cell[1] + dy)
                if not (0 <= neighbour[0] < skeleton.shape[0]
                        and 0 <= neighbour[1] < skeleton.shape[1]):
                    continue
                if not skeleton[neighbour] or neighbour in pixel_to_node:
                    continue
                if (cell, neighbour) in visited_links:
                    continue
                path, other_node = trace(cell, neighbour)
                visited_links.add((cell, neighbour))
                if len(path) >= 2:
                    visited_links.add((path[-1], path[-2]))

                world = [(origin[0] + (px + 0.5) * cell_size,
                          origin[1] + (py + 0.5) * cell_size)
                         for px, py in path]
                length = sum(math.dist(world[i], world[i + 1])
                             for i in range(len(world) - 1))
                # Prune only SPURS: a short branch whose far end dangles
                # (an endpoint, or a trace that ran out of skeleton) is a
                # thinning artefact of a wide junction apron. A short
                # branch between two junctions is a real short street, and
                # deleting it would break the graph's connectivity — which
                # is precisely the property this graph exists to report.
                far_is_dangling = (
                    other_node is None
                    or nodes.get(other_node, {}).get("kind") == "endpoint")
                near_is_dangling = data["kind"] == "endpoint"
                if (length < min_edge_length_m
                        and (far_is_dangling or near_is_dangling)):
                    pruned_short += 1
                    continue
                widths = np.array([2.0 * distance[p] for p in path])
                width = float(np.median(widths))
                if width < min_width_m:
                    pruned_narrow += 1
                    continue
                polyline = simplify_polyline(world, simplify_tolerance_m)
                edges.append({
                    "edge_id":      f"edge_{len(edges):03d}",
                    "from":         node_id,
                    "to":           other_node or f"{node_id}_open",
                    "polyline":     polyline,
                    "length_m":     round(length, 2),
                    "width_m":      round(width, 2),
                    "width_min_m":  round(float(widths.min()), 2),
                    "width_max_m":  round(float(widths.max()), 2),
                    "cells":        len(path),
                })

    # Drop nodes left with no incident edge. Pruning a spur removes the
    # only edge its endpoint node had, and an endpoint with no street
    # attached is not a place — it is the stub the pruning just deleted.
    # Keeping them made every pruned spur read as its own "component" and
    # the graph as disconnected when the surface plainly was not.
    attached = set()
    for edge in edges:
        attached.add(edge["from"])
        attached.add(edge["to"])
    orphaned = [node_id for node_id in nodes if node_id not in attached]
    for node_id in orphaned:
        del nodes[node_id]

    report = {
        "skeleton_cells":  int(skeleton.sum()),
        "surface_cells":   int(mask.sum()),
        "orphaned_nodes_dropped": len(orphaned),
        "pruned_short":    pruned_short,
        "pruned_narrow":   pruned_narrow,
        "min_edge_length_m": min_edge_length_m,
        "min_width_m":     min_width_m,
        "simplify_tolerance_m": simplify_tolerance_m,
    }
    return RoadGraph(nodes, edges, report)
