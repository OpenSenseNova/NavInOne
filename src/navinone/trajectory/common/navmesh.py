# Derived from SenseNova-Nav; see trajectory/COPYING for the MIT notice.
"""Navmesh loading, point-to-triangle lookup, navgraph construction and DFS path
planning helpers."""

from typing import List  # noqa: UP035

import numpy as np
from habitat_sim.nav import PathFinder


def load_navmesh(navmesh_path: str, finder: PathFinder = None):
    if finder is None:
        finder = PathFinder()
    finder.load_nav_mesh(navmesh_path)
    verts = finder.build_navmesh_vertices()
    idx = finder.build_navmesh_vertex_indices()
    verts = np.asarray(verts, dtype=np.float32)
    idx = np.asarray(idx, dtype=np.int32)
    verts = verts.reshape(-1, 3, 3)
    return verts, idx, finder


def get_navmesh_from_finder(finder: PathFinder):
    verts = finder.build_navmesh_vertices()
    idx = finder.build_navmesh_vertex_indices()
    verts = np.asarray(verts, dtype=np.float32)
    idx = np.asarray(idx, dtype=np.int32)
    verts = verts.reshape(-1, 3, 3)
    return verts, idx, finder


def pos_to_triangle_id(pos, navmesh_verts: np.ndarray, eps: float = 1e-6) -> int:
    """
    Return the triangle index in navmesh_verts that best matches a 3D point.

    Logic:
    1. Project triangles and point to XZ plane and perform robust point-in-triangle test.
    2. If one or more triangles contain the projected point, compute the interpolated
       surface Y at (x, z) for each candidate and choose the one with minimal |y_hat - py|.
       This resolves stacked floors and sloped surfaces correctly.
    3. If no projected triangle contains the point, fall back to the nearest 3D triangle
       by true point-to-triangle distance (not centroid distance).

    Args:
        pos: array-like, shape (3,)
        navmesh_verts: ndarray, shape (T, 3, 3), each triangle has 3 vertices in 3D
        eps: numerical tolerance

    Returns:
        int: best-matching triangle index
    """
    pos = np.asarray(pos, dtype=np.float64)
    tris = np.asarray(navmesh_verts, dtype=np.float64)

    if tris.ndim != 3 or tris.shape[1:] != (3, 3):
        raise ValueError(f"navmesh_verts must have shape (T, 3, 3), got {tris.shape}")

    p = pos
    px, py, pz = p
    q = np.array([px, pz], dtype=np.float64)  # XZ projection

    # ---------- helpers ----------
    def cross2(a: np.ndarray, b: np.ndarray) -> float:
        return a[0] * b[1] - a[1] * b[0]

    def barycentric_2d(q: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray):
        """
        Barycentric coordinates of q w.r.t. triangle (a, b, c) in 2D.
        Returns (u, v, w, valid), where valid=False if triangle is degenerate in 2D.
        """
        v0 = b - a
        v1 = c - a
        v2 = q - a
        den = cross2(v0, v1)
        if abs(den) < eps:
            return 0.0, 0.0, 0.0, False
        v = cross2(v2, v1) / den
        w = cross2(v0, v2) / den
        u = 1.0 - v - w
        return u, v, w, True

    def point_segment_distance_sq(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        ab = b - a
        denom = np.dot(ab, ab)
        if denom < eps:
            return float(np.dot(p - a, p - a))
        t = np.dot(p - a, ab) / denom
        t = np.clip(t, 0.0, 1.0)
        proj = a + t * ab
        d = p - proj
        return float(np.dot(d, d))

    def point_triangle_distance_sq(p: np.ndarray, tri: np.ndarray) -> float:
        """
        True squared distance from point p to 3D triangle tri.
        Robust fallback for points outside all XZ projections.
        """
        a, b, c = tri
        ab = b - a
        ac = c - a
        ap = p - a

        # Check if triangle is degenerate in 3D.
        n = np.cross(ab, ac)
        n_norm_sq = np.dot(n, n)
        if n_norm_sq < eps:
            return min(
                point_segment_distance_sq(p, a, b),
                point_segment_distance_sq(p, b, c),
                point_segment_distance_sq(p, c, a),
            )

        # Project p onto triangle plane, then test if projection lies inside the triangle.
        dist_plane = np.dot(ap, n) / np.sqrt(n_norm_sq)
        p_proj = p - (np.dot(ap, n) / n_norm_sq) * n

        # 3D barycentric test via dot products
        v0 = ab
        v1 = ac
        v2 = p_proj - a
        d00 = np.dot(v0, v0)
        d01 = np.dot(v0, v1)
        d11 = np.dot(v1, v1)
        d20 = np.dot(v2, v0)
        d21 = np.dot(v2, v1)
        denom = d00 * d11 - d01 * d01

        if abs(denom) >= eps:
            v = (d11 * d20 - d01 * d21) / denom
            w = (d00 * d21 - d01 * d20) / denom
            u = 1.0 - v - w
            if u >= -eps and v >= -eps and w >= -eps:
                return float(dist_plane * dist_plane)

        # Otherwise, nearest point lies on one of the edges.
        return min(
            point_segment_distance_sq(p, a, b),
            point_segment_distance_sq(p, b, c),
            point_segment_distance_sq(p, c, a),
        )

    # ---------- main selection by XZ containment + interpolated surface Y ----------
    candidates = []
    for i, tri in enumerate(tris):
        a3, b3, c3 = tri
        a2 = a3[[0, 2]]
        b2 = b3[[0, 2]]
        c2 = c3[[0, 2]]

        u, v, w, valid = barycentric_2d(q, a2, b2, c2)
        if not valid:
            continue

        # Robust inside-or-on-boundary test with tolerance.
        if u >= -eps and v >= -eps and w >= -eps:
            # Interpolate the actual surface height at (x, z), not centroid Y.
            y_hat = u * a3[1] + v * b3[1] + w * c3[1]
            candidates.append((abs(y_hat - py), i))

    if candidates:
        candidates.sort(key=lambda x: x[0])
        return int(candidates[0][1])

    # ---------- robust fallback: true nearest 3D triangle ----------
    best_idx = -1
    best_dist_sq = float("inf")
    for i, tri in enumerate(tris):
        d2 = point_triangle_distance_sq(p, tri)
        if d2 < best_dist_sq:
            best_dist_sq = d2
            best_idx = i

    return int(best_idx)


def generate_navpath_via_dfs(adj: List[List[int]], start_idx: int, end_idx: int,
                              navmesh_verts: np.ndarray = None) -> List[int]:
    """Return sparse DFS waypoints: [start, leaf_1, leaf_2, ..., end].

    Runs a full DFS from start_idx to end_idx and retains only three kinds of
    nodes:
      * the start node,
      * every DFS-tree leaf node (a dead end where all branches were exhausted
        and the search backtracked), and
      * the end node.

    When navmesh_verts is provided, each node's neighbours are sorted by XZ
    distance to end_idx (ascending) before the DFS begins.  This biases the
    search toward the target so that dead-end branches explored before finding
    end_idx are spatially near the route rather than scattered across the map.

    Args:
        adj: adjacency list of the navgraph (length T, each entry is a list of
             neighbouring triangle indices)
        start_idx: navgraph node ID of the starting position
        end_idx:   navgraph node ID of the target position
        navmesh_verts: shape (T, 3, 3); when provided, neighbours are sorted by
                       XZ distance to end_idx so DFS explores toward the target
                       first.

    Returns:
        [start_idx, leaf_1, ..., leaf_k, end_idx], or [] if unreachable.
    """
    if start_idx == end_idx:
        return [start_idx]

    n = len(adj)
    if not (0 <= start_idx < n and 0 <= end_idx < n):
        return []

    # Sort each adjacency list by XZ distance to end_idx (ascending) so that
    # the DFS explores in the direction of the target first, avoiding large
    # excursions across unrelated parts of the navgraph.
    if navmesh_verts is not None:
        centroids_xz = navmesh_verts.mean(axis=1)[:, [0, 2]]  # (T, 2)
        end_cxz = centroids_xz[end_idx]                        # (2,)
        dists_sq = np.sum((centroids_xz - end_cxz) ** 2, axis=1)  # (T,)
        work_adj = [sorted(neighbors, key=lambda nb: dists_sq[nb]) for neighbors in adj]
    else:
        work_adj = adj

    visited = {start_idx}
    stack = [(start_idx, 0)]
    has_child = set()   # nodes that pushed at least one DFS child
    key_nodes = [start_idx]

    while stack:
        node, ptr = stack[-1]

        if node == end_idx:
            break

        if ptr < len(work_adj[node]):
            nxt = work_adj[node][ptr]
            stack[-1] = (node, ptr + 1)

            if nxt not in visited:
                visited.add(nxt)
                has_child.add(node)
                stack.append((nxt, 0))
        else:
            # All neighbours exhausted → this node is a DFS-tree leaf
            if node not in has_child and node != start_idx:
                key_nodes.append(node)
            stack.pop()

    if not stack or stack[-1][0] != end_idx:
        return []

    if key_nodes[-1] != end_idx:
        key_nodes.append(end_idx)
    return key_nodes


def navmesh_to_navgraph(verts: np.ndarray, eps: float = 1e-4):
    if verts.ndim == 3 and verts.shape[1:] == (3, 3):
        verts = verts.reshape(-1, 3)
    assert verts.ndim == 2 and verts.shape[1] == 3 and (len(verts) % 3 == 0)
    T = len(verts) // 3

    q = np.round(verts / eps).astype(np.int64)

    edge2tri = {}
    adj_sets = [set() for _ in range(T)]

    for t in range(T):
        a = tuple(q[3 * t + 0])
        b = tuple(q[3 * t + 1])
        c = tuple(q[3 * t + 2])

        edges = [(a, b), (b, c), (c, a)]
        for u, v in edges:
            if u == v:
                continue
            ekey = (u, v) if u < v else (v, u)

            other = edge2tri.get(ekey, None)
            if other is None:
                edge2tri[ekey] = t
            else:
                if other != t:
                    adj_sets[t].add(other)
                    adj_sets[other].add(t)

    adj = [sorted(list(s)) for s in adj_sets]
    return adj


def _closest_point_on_triangle(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Closest point on triangle tri to point p (3D, Christer Ericson §5.1.5).

    Args:
        p:   query point, shape (3,)
        tri: triangle vertices, shape (3, 3), rows are A, B, C

    Returns:
        Closest point on (or inside) the triangle, shape (3,)
    """
    a, b, c = tri[0], tri[1], tri[2]
    ab = b - a;  ac = c - a;  ap = p - a
    d1 = float(np.dot(ab, ap));  d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a.copy()

    bp = p - b
    d3 = float(np.dot(ab, bp));  d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b.copy()

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + (d1 / (d1 - d3)) * ab

    cp = p - c
    d5 = float(np.dot(ab, cp));  d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c.copy()

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + (d2 / (d2 - d6)) * ac

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)

    inv = 1.0 / (va + vb + vc)
    return a + (vb * inv) * ab + (vc * inv) * ac


def navpath_to_waypoints(navpath, navmesh_verts: np.ndarray,
                         start_pos, target_pos) -> list:
    """Convert DFS key nodes (triangle indices) to a list of 3D waypoints.

    Waypoints are computed sequentially:
      - waypoints[0] = start_pos (exact agent position)
      - waypoints[i] = closest point on triangle navpath[i]'s surface to
                       waypoints[i-1]   (lies inside the navigable triangle)
      - waypoints[-1] = target_pos (exact snap position of the target object)

    Args:
        navpath:       list of triangle indices from generate_navpath_via_dfs
        navmesh_verts: shape (T, 3, 3)
        start_pos:     3D exact start position of the agent
        target_pos:    3D snap position of the target object

    Returns:
        List of numpy arrays of shape (3,)
    """
    start_pos  = np.asarray(start_pos,  dtype=np.float32)
    target_pos = np.asarray(target_pos, dtype=np.float32)

    if not navpath:
        return [target_pos]

    waypoints = [start_pos]
    for i in range(1, len(navpath)):
        tri = navmesh_verts[navpath[i]].astype(np.float32)   # (3, 3)
        wp  = _closest_point_on_triangle(waypoints[-1], tri)
        waypoints.append(wp)

    # Replace last waypoint with the exact object snap position
    waypoints[-1] = target_pos
    return waypoints
