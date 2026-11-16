"""
Euclidean clustering of the non-ground points into candidate objects.

This is the step that turns "a lot of points above the road" into "seven
things". It is the classic region-growing Euclidean cluster extraction:
two points belong to the same object if they are within `tolerance` of
each other, transitively.

Two implementations with identical semantics:

    * a KD-tree + union-find version (scipy present) — near-linear, used
      for anything above a few thousand points;
    * a voxel-connectivity fallback (numpy only) — groups points by
      occupied voxel and connects 26-neighbour voxels, which is what
      Euclidean clustering degenerates to when the tolerance is one voxel.

Both are deterministic: clusters come back ordered by their smallest point
index, so cluster ids are stable across runs of the same input. That is a
reproducibility requirement — a thesis table of "objects detected" that
renumbers itself every run is not a result.
"""

import numpy as np
from typing import Any


class _UnionFind:
    __slots__ = ("parent",)

    def __init__(self, n):
        self.parent = np.arange(n, dtype=np.int64)

    def find(self, i):
        parent = self.parent
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:          # path compression
            parent[i], i = root, parent[i]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def cluster_euclidean(cloud, tolerance=0.6, min_points=10, max_points=None):
    """
    Group points into clusters of mutually-reachable neighbours.

    Args:
        tolerance: two points within this distance (m) are connected.
            Must exceed the post-downsampling point spacing or every point
            becomes its own cluster; must stay below the smallest gap
            between distinct objects or two of them merge.
        min_points: clusters smaller than this are discarded as noise, and
            counted in the report rather than silently dropped.
        max_points: optional ceiling; a cluster above it is reported as
            oversized (usually a whole building facade) and kept, since
            splitting it would require a second criterion this stage does
            not have.

    Returns:
        (labels, report). `labels` is an (N,) int array: cluster index, or
        -1 for a point in no retained cluster.
    """
    n = len(cloud)
    labels = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return labels, {"clusters": 0, "clustered_points": 0,
                        "noise_points": 0, "rejected_small": 0}

    try:
        from scipy import spatial
        tree_type: Any = getattr(spatial, "cKDTree")
        backend = "kdtree"
    except ImportError:
        tree_type = None
        backend = "voxel"

    if backend == "kdtree":
        tree = tree_type(cloud.xyz)
        pairs = tree.query_pairs(r=tolerance, output_type="ndarray")
        uf = _UnionFind(n)
        for a, b in pairs:
            uf.union(int(a), int(b))
        roots = np.array([uf.find(i) for i in range(n)], dtype=np.int64)
    else:
        roots = _voxel_connected_components(cloud.xyz, tolerance)

    # Order clusters by their smallest member index so ids are stable.
    unique_roots, inverse, counts = np.unique(
        roots, return_inverse=True, return_counts=True)
    keep = counts >= min_points
    rejected_small = int((~keep).sum())
    oversized = 0
    if max_points is not None:
        oversized = int((counts[keep] > max_points).sum())

    order = np.argsort(unique_roots)      # roots are min-index by construction
    new_id = np.full(unique_roots.shape[0], -1, dtype=np.int64)
    next_id = 0
    for idx in order:
        if keep[idx]:
            new_id[idx] = next_id
            next_id += 1
    labels = new_id[inverse]

    report = {
        "backend":          backend,
        "tolerance_m":      tolerance,
        "min_points":       min_points,
        "clusters":         int(next_id),
        "clustered_points": int((labels >= 0).sum()),
        "noise_points":     int((labels < 0).sum()),
        "rejected_small":   rejected_small,
        "oversized":        oversized,
    }
    return labels, report


def _voxel_connected_components(xyz, tolerance):
    """
    numpy-only fallback: label points by connected components over occupied
    voxels of edge `tolerance`, using 26-neighbour connectivity.

    Returns an array of component representatives (smallest member index
    per component), matching the KD-tree path's contract.
    """
    n = xyz.shape[0]
    keys = np.floor(xyz / tolerance).astype(np.int64)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    m = unique_keys.shape[0]

    # Map each occupied voxel to its index, so neighbour lookups are O(1).
    lookup = {tuple(k): i for i, k in enumerate(unique_keys)}
    uf = _UnionFind(m)
    offsets = [(dx, dy, dz)
               for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
               if (dx, dy, dz) != (0, 0, 0)]
    for i, key in enumerate(unique_keys):
        kx, ky, kz = int(key[0]), int(key[1]), int(key[2])
        for dx, dy, dz in offsets:
            j = lookup.get((kx + dx, ky + dy, kz + dz))
            if j is not None and j > i:
                uf.union(i, j)

    voxel_root = np.array([uf.find(i) for i in range(m)], dtype=np.int64)
    point_voxel_root = voxel_root[inverse]

    # Convert voxel-component ids into smallest-point-index representatives.
    roots = np.empty(n, dtype=np.int64)
    order = np.argsort(point_voxel_root, kind="stable")
    sorted_roots = point_voxel_root[order]
    boundaries = np.concatenate((
        [0], np.nonzero(sorted_roots[1:] != sorted_roots[:-1])[0] + 1,
        [n]))
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        members = order[start:end]
        roots[members] = members.min()
    return roots


def cluster_indices(labels):
    """{cluster_id: index array} for every retained cluster, id-ordered."""
    result = {}
    valid = labels >= 0
    if not valid.any():
        return result
    ids = labels[valid]
    positions = np.nonzero(valid)[0]
    order = np.argsort(ids, kind="stable")
    ids, positions = ids[order], positions[order]
    boundaries = np.concatenate((
        [0], np.nonzero(ids[1:] != ids[:-1])[0] + 1, [ids.shape[0]]))
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        result[int(ids[start])] = positions[start:end]
    return result
