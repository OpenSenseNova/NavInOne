# Derived from SenseNova-Nav; see trajectory/COPYING for the MIT notice.
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import habitat_sim
import numpy as np

from navinone.trajectory.common import (
    check_can_reach_directly,
    compute_yaw_angle_diff,
    compute_yaw_to_target,
    generate_navpath_via_dfs,
    get_navmesh_from_finder,
    navmesh_to_navgraph,
    navpath_to_waypoints,
    pos_to_triangle_id,
)
from navinone.trajectory.lhpr import Scene, save_views as display_env


# ---------------------------------------------------------------------------
# Region graph data structures
# (replaces the removed region_graph / region_graph_tracker modules,
#  which now exist only as a pre-built JSON written by region_graph_builder.py)
# ---------------------------------------------------------------------------

class RegionGraph:
    """Lightweight container for a region graph loaded from region_segmentation.json."""

    def __init__(self, navmesh_verts, tri_to_region, regions, adjacency,
                 floor_heights=None):
        self.navmesh_verts = navmesh_verts
        self.tri_to_region = tri_to_region   # {triangle_id (int): region_id (int)}
        self.regions = regions               # [{'id': int, 'label': str}, ...]
        self.adjacency = adjacency           # {region_id (int): [adj_region_id, ...]}
        self.floor_heights = floor_heights or []  # sorted list of floor Y-heights
        # Precompute per-region triangle lists and centroids for fast lookup
        _rtmap = {}
        for tid, rid in tri_to_region.items():
            _rtmap.setdefault(rid, []).append(tid)
        self._region_tri_map = _rtmap
        self._region_centroids = {
            rid: navmesh_verts[tids].mean(axis=1).mean(axis=0)
            for rid, tids in _rtmap.items() if tids
        }

        # Precompute connected components via Union-Find
        # Enables can_reach() checks to detect unreachable targets early
        self._connected_components = self._compute_connected_components()
        self._region_to_component = {
            rid: comp_id
            for comp_id, comp in enumerate(self._connected_components)
            for rid in comp
        }

    def summary(self):
        return (f"{len(self.regions)} regions, "
                f"{len(self.tri_to_region)} mapped triangles, "
                f"{len(self._connected_components)} connected component(s)")

    def _compute_connected_components(self):
        """Return list of sets, each set contains region_ids in one connected component.

        Uses Union-Find to efficiently partition the region graph into connected
        components. Regions in different components have no path between them.
        """
        from collections import defaultdict

        parent = {}

        def find(x):
            if x not in parent:
                parent[x] = x
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        # Collect all region IDs from both adjacency keys and values
        # This ensures isolated regions (not in adjacency) are included
        all_regions = set(self.adjacency.keys())
        for neighbors in self.adjacency.values():
            all_regions.update(neighbors)
        # Also add any regions that map triangles but have no adjacency entry
        all_regions.update(self.tri_to_region.values())

        # Union-Find: merge regions connected by edges
        for rid, neighbors in self.adjacency.items():
            for nid in neighbors:
                union(rid, nid)

        # Group regions by their root
        comps = defaultdict(set)
        for rid in all_regions:
            comps[find(rid)].add(rid)

        return list(comps.values())

    def can_reach(self, region_a, region_b):
        """Check if region_a and region_b are in the same connected component.

        Args:
            region_a: source region ID
            region_b: target region ID

        Returns:
            True if a path exists between the regions, False otherwise.
            Returns False if either region is None.
        """
        if region_a is None or region_b is None:
            return False
        return self._region_to_component.get(region_a) == \
               self._region_to_component.get(region_b)

    def get_region_at_pos(self, pos):
        """Get the region ID and label at the given 3D position.

        Args:
            pos: 3D position as array-like (x, y, z)

        Returns:
            Tuple of (region_id, label) if position maps to a region, else (None, 'unknown')
        """
        tri_id = pos_to_triangle_id(pos, self.navmesh_verts)
        if tri_id is None:
            import warnings
            warnings.warn(
                f"⚠️  位置 {pos} 不在导航网格上。可能原因:\n"
                f"  1. 位置坐标超出场景范围\n"
                f"  2. 位置在导航网格之外的障碍物区域\n"
                f"  3. 场景加载或坐标系配置有误",
                UserWarning
            )
            return None, 'unknown'

        region_id = self.tri_to_region.get(tri_id)
        if region_id is None:
            import warnings
            warnings.warn(
                f"⚠️  三角形 {tri_id} 未被分配到任何区域。可能原因:\n"
                f"  1. 区域分割不完整 - 并非所有三角形都被映射\n"
                f"  2. region_segmentation.json 生成过程中出错\n"
                f"  3. 该位置在导航网格的边缘或孤立区域",
                UserWarning
            )
            return None, 'unknown'

        # Find the region label
        for r in self.regions:
            if r['id'] == region_id:
                return region_id, r['label']

        import warnings
        warnings.warn(
            f"⚠️  区域 ID {region_id} 被分配但未在定义列表中找到。可能原因:\n"
            f"  1. 数据不一致 - tri_to_region 和 regions 列表不同步\n"
            f"  2. region_segmentation.json 损坏或不完整\n"
            f"  3. 区域定义被部分删除或修改\n"
            f"已分配的区域 ID: {set(self.tri_to_region.values())}\n"
            f"已定义的区域 ID: {[r['id'] for r in self.regions]}",
            UserWarning
        )
        return region_id, 'unknown'

    def get_region_label_at_pos(self, pos):
        """Get a formatted region label at the given 3D position.

        Args:
            pos: 3D position as array-like (x, y, z)

        Returns:
            Formatted string like "#1 bedroom" or "unknown"
        """
        region_id, label = self.get_region_at_pos(pos)
        if region_id is None:
            return 'unknown'
        return f"#{region_id} {label}"


class DFSState:
    """Tracks region-based DFS exploration state across sub-targets."""

    def __init__(self):
        self.visited = set()   # region_ids that have been explored
        self.entry_wps = {}    # region_id -> np.array (entry 3D position)
        self.node_pos = {}     # region_id -> np.array (last position in region)
        self.node_yaw = {}     # region_id -> float yaw when in region


def _load_region_graph_from_json(anno_dir, navmesh_verts):
    """Load a RegionGraph from a pre-built region_segmentation.json file.

    Args:
        anno_dir:      directory containing region_segmentation.json
        navmesh_verts: navmesh triangle vertices, shape (T, 3, 3)
    Returns:
        RegionGraph instance

    Raises:
        FileNotFoundError: if neither JSON file exists.
    """
    json_path = os.path.join(anno_dir, REGION_SEG_JSON)
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"region_segmentation.json not found at {json_path}")
    with open(json_path, 'r') as fh:
        data = json.load(fh)

    tri_to_region = {}
    regions = []
    for rid_str, rdata in data.get('regions', {}).items():
        rid = int(rid_str)
        regions.append({'id': rid, 'label': rdata['name']})
        for mesh_id in rdata.get('mesh_ids', []):
            tri_to_region[int(mesh_id)] = rid
    regions.sort(key=lambda r: r['id'])

    adjacency = {}
    for rid_str, adj_list in data.get('region_graph', {}).items():
        adjacency[int(rid_str)] = [int(x) for x in adj_list]

    # Load floor heights from the same directory (optional; used for layout)
    floor_heights = []
    fh_path = os.path.join(anno_dir, 'floor_heights.json')
    if os.path.exists(fh_path):
        with open(fh_path, 'r') as _fh:
            _fh_data = json.load(_fh)
        floor_heights = _fh_data.get('floor_heights', [])

    return RegionGraph(navmesh_verts, tri_to_region, regions, adjacency,
                       floor_heights=floor_heights)


def generate_region_path_via_dfs(rg, current_pos, target_pos,
                                  start_yaw=0, dfs_state=None,
                                  blocked_regions=None):
    """DFS path through region graph from current_pos to target_pos.

    Mirrors generate_navpath_via_dfs: returns key nodes (start, DFS-tree
    leaves, end) rather than the full traversal, so the agent naturally
    explores dead-end regions before reaching the target.

    Unvisited regions (not in dfs_state.visited) are preferred; among those,
    neighbours closer to the target in XZ are explored first.

    Args:
        rg:          RegionGraph instance
        current_pos: agent 3D position
        target_pos:  target object snap 3D position
        start_yaw:   agent yaw in degrees (unused; kept for call-site compat)
        dfs_state:   shared DFSState, updated in-place with visited regions

    Returns:
        (region_path, entry_waypoints):
            region_path     — list of region_ids [current, ..., target]
            entry_waypoints — dict region_id -> np.float32 3D position
    """
    current_tri = pos_to_triangle_id(current_pos, rg.navmesh_verts)
    target_tri = pos_to_triangle_id(target_pos, rg.navmesh_verts)
    current_region = rg.tri_to_region.get(current_tri)
    target_region = rg.tri_to_region.get(target_tri)

    if current_region is None or target_region is None:
        return [], {}

    # Special case: already in target region
    if current_region == target_region:
        entry_waypoints = {
            current_region: np.asarray(current_pos, dtype=np.float32),
            target_region: np.asarray(target_pos, dtype=np.float32)
        }
        # Update DFS state
        if dfs_state is not None:
            dfs_state.visited.add(current_region)
            if current_region not in dfs_state.entry_wps:
                dfs_state.entry_wps[current_region] = np.asarray(current_pos, dtype=np.float32)
        # Return path with both start and end positions (same region, different positions)
        return [current_region, target_region], entry_waypoints

    # Check if target region is reachable from current region
    # (i.e., they are in the same connected component)
    if not rg.can_reach(current_region, target_region):
        print(f"[DFS] Target region {target_region} is unreachable from "
              f"{current_region} (different connected components)")
        return [], {}

    blocked_regions = set(blocked_regions or [])
    blocked_regions.discard(current_region)
    blocked_regions.discard(target_region)

    already_visited = dfs_state.visited.copy() if dfs_state is not None else set()
    target_c = rg._region_centroids.get(
        target_region, np.asarray(target_pos, dtype=np.float32))

    def _nbr_key(nid):
        c = rg._region_centroids.get(nid, target_c)
        dist = float(np.sum((c[[0, 2]] - target_c[[0, 2]]) ** 2))
        return (1e9 if nid in already_visited else 0.0) + dist

    sorted_adj = {
        rid: sorted([n for n in nbrs if n not in blocked_regions], key=_nbr_key)
        for rid, nbrs in rg.adjacency.items()
    }

    # DFS: collect key nodes (start, DFS-tree leaves, end)
    visited_in_dfs = {current_region}
    has_child = set()
    key_nodes = [current_region]
    stack = [(current_region, 0)]

    while stack:
        region, ptr = stack[-1]
        if region == target_region:
            break
        neighbors = sorted_adj.get(region, [])
        if ptr < len(neighbors):
            nxt = neighbors[ptr]
            stack[-1] = (region, ptr + 1)
            if nxt not in visited_in_dfs:
                visited_in_dfs.add(nxt)
                has_child.add(region)
                stack.append((nxt, 0))
        else:
            if region not in has_child and region != current_region:
                key_nodes.append(region)
            stack.pop()

    if not stack or stack[-1][0] != target_region:
        return [], {}

    if key_nodes[-1] != target_region:
        key_nodes.append(target_region)

    # Build entry_waypoints: region centroid for intermediate nodes; exact
    # positions for current and target.
    entry_waypoints = {current_region: np.asarray(current_pos, dtype=np.float32)}
    for rid in key_nodes[1:]:
        if rid == target_region:
            entry_waypoints[rid] = np.asarray(target_pos, dtype=np.float32)
        else:
            c = rg._region_centroids.get(rid)
            if c is not None:
                entry_waypoints[rid] = c.astype(np.float32)

    # Update shared DFS state
    if dfs_state is not None:
        for rid in visited_in_dfs:
            dfs_state.visited.add(rid)
        for rid, wp in entry_waypoints.items():
            if rid not in dfs_state.entry_wps:
                dfs_state.entry_wps[rid] = wp

    return key_nodes, entry_waypoints


def find_path_through_visited(rg, dfs_state, current_pos, target_pos):
    """BFS shortest path through already-visited regions to target.

    Args:
        rg:          RegionGraph instance
        dfs_state:   DFSState with visited region set and stored entry waypoints
        current_pos: agent 3D position
        target_pos:  target object snap 3D position

    Returns:
        (region_path, entry_waypoints) — same structure as
        generate_region_path_via_dfs, or ([], {}) on failure.
    """
    from collections import deque

    current_tri = pos_to_triangle_id(current_pos, rg.navmesh_verts)
    target_tri = pos_to_triangle_id(target_pos, rg.navmesh_verts)
    current_region = rg.tri_to_region.get(current_tri)
    target_region = rg.tri_to_region.get(target_tri)

    if current_region is None or target_region is None:
        return [], {}

    if current_region == target_region:
        return (
            [current_region],
            {current_region: np.asarray(current_pos, dtype=np.float32),
             target_region:  np.asarray(target_pos,  dtype=np.float32)},
        )

    allowed = dfs_state.visited | {current_region, target_region}
    queue = deque([[current_region]])
    seen = {current_region}
    best_path = None

    while queue:
        path = queue.popleft()
        last = path[-1]
        if last == target_region:
            best_path = path
            break
        for nbr in rg.adjacency.get(last, []):
            if nbr not in seen and nbr in allowed:
                seen.add(nbr)
                queue.append(path + [nbr])

    if best_path is None:
        return [], {}

    entry_waypoints = {current_region: np.asarray(current_pos, dtype=np.float32)}
    for rid in best_path[1:]:
        if rid == target_region:
            entry_waypoints[rid] = np.asarray(target_pos, dtype=np.float32)
        elif rid in dfs_state.entry_wps:
            entry_waypoints[rid] = dfs_state.entry_wps[rid]
        else:
            c = rg._region_centroids.get(rid)
            if c is not None:
                entry_waypoints[rid] = c.astype(np.float32)

    return best_path, entry_waypoints


def region_path_to_waypoints(rg, region_path, current_pos, target_pos,
                              entry_waypoints=None):
    """Convert a region path to a list of 3D navigation waypoints.

    Args:
        rg:              RegionGraph instance
        region_path:     list of region_ids from generate_region_path_via_dfs
        current_pos:     agent 3D position (becomes waypoints[0])
        target_pos:      target snap 3D position (becomes waypoints[-1])
        entry_waypoints: dict region_id -> 3D position; region centroid used
                         as fallback when a region is absent.

    Returns:
        List of np.float32 arrays of shape (3,).
    """
    if not region_path:
        return [np.asarray(target_pos, dtype=np.float32)]

    waypoints = [np.asarray(current_pos, dtype=np.float32)]
    for rid in region_path[1:]:
        if entry_waypoints and rid in entry_waypoints:
            wp = np.asarray(entry_waypoints[rid], dtype=np.float32)
        else:
            c = rg._region_centroids.get(rid)
            wp = (c.astype(np.float32) if c is not None
                  else np.asarray(target_pos, dtype=np.float32))
        waypoints.append(wp)

    # Force the last waypoint to be the exact target position
    waypoints[-1] = np.asarray(target_pos, dtype=np.float32)
    return waypoints


def _find_unreachable_waypoints(sim, waypoints):
    """Return [(index, waypoint), ...] unreachable from the current agent pose."""
    current_pos = sim.agent.get_state().position
    unreachable_waypoints = []
    for i, wp in enumerate(waypoints[1:], start=1):
        shortest_path = habitat_sim.nav.ShortestPath()
        shortest_path.requested_start = current_pos
        shortest_path.requested_end = wp
        path_found = sim.sim.pathfinder.find_path(shortest_path)
        if not path_found or shortest_path.geodesic_distance < 0:
            unreachable_waypoints.append((i, wp))
    return unreachable_waypoints


def _find_reachable_region_waypoint(sim, rg, region_id, next_pos):
    """Pick a reachable triangle centroid inside region_id, preferring next_pos."""
    current_pos = sim.agent.get_state().position
    tri_ids = rg._region_tri_map.get(region_id, [])
    if not tri_ids:
        return None

    centroids = rg.navmesh_verts[tri_ids].mean(axis=1)
    next_pos = np.asarray(next_pos, dtype=np.float32)
    order = np.argsort(np.sum((centroids[:, [0, 2]] - next_pos[[0, 2]]) ** 2, axis=1))

    for local_idx in order:
        wp = centroids[int(local_idx)].astype(np.float32)
        shortest_path = habitat_sim.nav.ShortestPath()
        shortest_path.requested_start = current_pos
        shortest_path.requested_end = wp
        path_found = sim.sim.pathfinder.find_path(shortest_path)
        if path_found and shortest_path.geodesic_distance >= 0:
            return wp
    return None


def _navmesh_dfs_waypoints(current_pos, target_pos, navmesh_verts,
                           navgraph_adj, obj):
    """Fallback planner using triangle-level navmesh DFS."""
    current_id = pos_to_triangle_id(current_pos, navmesh_verts)
    target_id = pos_to_triangle_id(target_pos, navmesh_verts)
    navpath = generate_navpath_via_dfs(
        navgraph_adj, current_id, target_id, navmesh_verts)
    waypoints = navpath_to_waypoints(navpath, navmesh_verts, current_pos, target_pos)
    waypoints.insert(0, current_pos)
    print(f"[{obj}] NavMesh DFS: {len(navpath)} nodes → {len(waypoints)} waypoints")
    return waypoints


def _repair_region_waypoints(sim, waypoints, region_path, entry_waypoints,
                             rg, current_pos, target_pos,
                             dfs_state, yaw, obj, mode_tag):
    """Repair only unreachable intermediate region waypoints.

    Iteratively:
      - replace each unreachable intermediate region waypoint with a reachable
        triangle centroid inside the same region;
      - regions where no reachable centroid exists are added to a cumulative
        ``blocked_regions`` set, then the region path is replanned. Multiple
        replans are allowed; ``blocked_regions`` grows across iterations.

    No NavMesh DFS fallback. If the unreachable waypoint is the target, or
    no further regions can be blocked, or replanning yields an empty path,
    the latest waypoints are returned unchanged so the caller's reachability
    validation raises and the task is recorded as failed (original behavior).
    """
    unreachable = _find_unreachable_waypoints(sim, waypoints)
    if not unreachable:
        return waypoints

    blocked_regions = set()
    cur_region_path = list(region_path)
    cur_entry_wps = dict(entry_waypoints)
    cur_waypoints = waypoints

    max_iterations = max(8, len(rg.regions) if rg.regions else 8)
    for _ in range(max_iterations):
        target_idx = len(cur_waypoints) - 1

        # If the target waypoint itself is unreachable, fail (no fallback).
        for idx, _wp in unreachable:
            if idx >= target_idx or idx >= len(cur_region_path):
                print(f"[{obj}] Region {mode_tag} target waypoint unreachable, "
                      "treating as failure (no NavMesh DFS fallback)")
                return cur_waypoints

        # Try to replace each unreachable intermediate region waypoint with a
        # reachable centroid inside the same region.
        new_blocked = set()
        fixed_any = False
        for idx, _wp in unreachable:
            rid = cur_region_path[idx]
            next_pos = cur_waypoints[min(idx + 1, target_idx)]
            replacement = _find_reachable_region_waypoint(sim, rg, rid, next_pos)
            if replacement is None:
                new_blocked.add(rid)
                continue
            cur_entry_wps[rid] = replacement
            fixed_any = True
            print(f"[{obj}] Replaced unreachable region waypoint "
                  f"{idx} (region {rid}) with reachable point {replacement}")

        if fixed_any:
            cur_waypoints = region_path_to_waypoints(
                rg, cur_region_path, current_pos, target_pos,
                entry_waypoints=cur_entry_wps)
            unreachable = _find_unreachable_waypoints(sim, cur_waypoints)
            if not unreachable:
                return cur_waypoints

        # No more progress possible: nothing new to block, or current mode has
        # no replan capability (Shortcut path is already minimal).
        new_blocked.discard(cur_region_path[0])
        new_blocked.discard(cur_region_path[-1])
        new_blocked -= blocked_regions
        if not new_blocked or mode_tag != 'DFS-explore':
            print(f"[{obj}] Region waypoint repair failed "
                  "(no further regions to block), treating as failure "
                  "(no NavMesh DFS fallback)")
            return cur_waypoints
        blocked_regions |= new_blocked

        print(f"[{obj}] Replanning region DFS without intermediate regions "
              f"{sorted(blocked_regions)}")
        retry_path, retry_entry_wps = generate_region_path_via_dfs(
            rg, current_pos, target_pos, start_yaw=yaw, dfs_state=dfs_state,
            blocked_regions=blocked_regions)
        if not retry_path:
            print(f"[{obj}] Region DFS-replan returned empty path, "
                  "treating as failure (no NavMesh DFS fallback)")
            return cur_waypoints

        cur_region_path = retry_path
        cur_entry_wps = dict(retry_entry_wps)
        cur_waypoints = region_path_to_waypoints(
            rg, cur_region_path, current_pos, target_pos,
            entry_waypoints=cur_entry_wps)
        unreachable = _find_unreachable_waypoints(sim, cur_waypoints)
        if not unreachable:
            rid_to_label = {r['id']: r['label'] for r in rg.regions}
            labels_str = ' → '.join(rid_to_label.get(r, r) for r in cur_region_path)
            print(f"[{obj}] Region DFS-replan: {labels_str} "
                  f"({len(set(cur_region_path))} unique regions, "
                  f"{len(cur_region_path)} trace steps → {len(cur_waypoints)} waypoints)")
            return cur_waypoints

    print(f"[{obj}] Region waypoint repair failed (max iterations reached), "
          "treating as failure (no NavMesh DFS fallback)")
    return cur_waypoints


class RegionGraphTracker:
    """Region exploration tracker that saves per-step topology visualizations.

    At each call to save(), writes into save_dir:
      - topo_state.json  — JSON snapshot of current state
      - topo.png         — topology image with fixed node positions derived
                           from real-world XZ centroids of each region:
                             gray circle   = unvisited
                             green circle  = visited
                             blue circle   = current region
                             dashed border = target region
    """

    def __init__(self, region_graph):
        self._rg = region_graph
        self._current_pos = None
        self._current_region = None
        self._plan = []
        self._target_region = None
        self._visited = set()
        # Fixed canvas positions (dict rid -> (cx, cy) in data coords).
        # Derived once from world XZ centroids so rooms that are far apart
        # in reality map to nodes spread across the canvas.
        self._node_pos = self._build_node_positions()

    # ------------------------------------------------------------------
    # Layout: floor-stratified layout
    #   canvas Y: floor 0 (lowest) at TOP, higher floors downward
    #   canvas X: within each floor band, normalised from region XZ centroid
    # ------------------------------------------------------------------
    def _build_node_positions(self):
        """Return dict {region_id: (canvas_x, canvas_y)} in [0.05, 0.95]^2.

        Layout strategy:
          1. Assign each region to a floor based on centroid Y vs floor_heights.
          2. Divide the canvas vertically into N equal bands (floor 0 at top).
          3. Within each band, normalise region centroid X and Z independently
             to spread nodes across the band's horizontal extent.
          4. Staircase regions are placed on the boundary between their floor
             band and the one below it (visually connecting the two floors).
        """
        centroids = self._rg._region_centroids  # {rid: ndarray(3)}
        floor_heights = self._rg.floor_heights  # sorted list of Y values

        if not centroids:
            return {}

        MARGIN_X = 0.05
        MARGIN_Y = 0.05
        BAND_GAP = 0.04   # vertical gap between floor bands

        # -------------------------------------------------------------------
        # Step 1: assign each region to a floor index (0-based)
        # Same boundary logic as region_graph_builder._map_triangles_to_regions
        # -------------------------------------------------------------------
        def _assign_floor(cy):
            if not floor_heights:
                return 0
            for i, fh in enumerate(floor_heights):
                if i == len(floor_heights) - 1:
                    if cy >= fh - 0.5:
                        return i
                elif i == 0:
                    if cy < floor_heights[i + 1] - 0.5:
                        return i
                else:
                    if fh - 0.5 <= cy < floor_heights[i + 1] - 0.5:
                        return i
            return len(floor_heights) - 1  # fallback: top floor

        rid_to_label = {r['id']: r['label'] for r in self._rg.regions}
        rid_to_floor = {}
        for rid, c in centroids.items():
            rid_to_floor[rid] = _assign_floor(float(c[1]))

        n_floors = max(rid_to_floor.values()) + 1 if rid_to_floor else 1

        # -------------------------------------------------------------------
        # Step 2: vertical band boundaries
        # floor 0 → top of canvas; floor n_floors-1 → bottom
        # Each band occupies an equal share of (1 - 2*MARGIN_Y - (n-1)*BAND_GAP)
        # -------------------------------------------------------------------
        usable_y = 1.0 - 2 * MARGIN_Y - (n_floors - 1) * BAND_GAP
        band_h = usable_y / max(n_floors, 1)

        def _band_center_y(floor_idx):
            # top of band for floor_idx (floor 0 at top)
            band_top = MARGIN_Y + floor_idx * (band_h + BAND_GAP)
            return band_top + band_h * 0.5

        def _band_boundary_y(floor_idx):
            """Y coordinate of lower edge of floor_idx band (= staircase Y)."""
            band_top = MARGIN_Y + floor_idx * (band_h + BAND_GAP)
            return band_top + band_h  # bottom of this band

        # -------------------------------------------------------------------
        # Step 3: within each floor, normalise X from centroid X and Z jointly
        #         (treat the floor plan as a 2-D scatter; use X for canvas X,
        #          Z is absorbed into the band — only X matters horizontally)
        # -------------------------------------------------------------------
        from collections import defaultdict
        floor_rids = defaultdict(list)
        for rid, fl in rid_to_floor.items():
            floor_rids[fl].append(rid)

        node_pos = {}

        for fl, rids in floor_rids.items():
            cx_arr = np.array([float(centroids[rid][0]) for rid in rids])
            cz_arr = np.array([float(centroids[rid][2]) for rid in rids])

            # Use both X and Z to compute a 1-D horizontal spread via PCA-like
            # projection: project onto the axis of greatest variance so that
            # the horizontal ordering reflects the true 2-D layout.
            if len(rids) == 1:
                xs_norm = np.array([0.5])
            else:
                # Centre
                xc, zc = cx_arr.mean(), cz_arr.mean()
                dx, dz = cx_arr - xc, cz_arr - zc
                # Principal axis (largest variance direction in XZ)
                cov = np.array([[float(np.dot(dx, dx)), float(np.dot(dx, dz))],
                                [float(np.dot(dx, dz)), float(np.dot(dz, dz))]])
                eigvals, eigvecs = np.linalg.eigh(cov)
                main_axis = eigvecs[:, np.argmax(eigvals)]  # (2,)
                proj = dx * main_axis[0] + dz * main_axis[1]
                p_min, p_max = proj.min(), proj.max()
                p_range = (p_max - p_min) or 1.0
                xs_norm = (proj - p_min) / p_range

            USABLE_X = 1.0 - 2 * MARGIN_X
            band_cy = _band_center_y(fl)
            stair_y = _band_boundary_y(fl)

            for i, rid in enumerate(rids):
                canvas_x = MARGIN_X + xs_norm[i] * USABLE_X
                lbl = rid_to_label.get(rid, '')
                # Staircase regions sit on the band boundary to visually
                # connect adjacent floor bands
                if 'staircase' in lbl.lower():
                    canvas_y = stair_y
                else:
                    canvas_y = band_cy
                node_pos[rid] = (float(canvas_x), float(canvas_y))

        # Fallback: regions with no centroid (unmapped)
        for r in self._rg.regions:
            if r['id'] not in node_pos:
                node_pos[r['id']] = (0.5, 0.5)

        return node_pos

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def update(self, pos):
        """Record agent position and infer current region."""
        self._current_pos = np.asarray(pos, dtype=np.float32)
        tri = pos_to_triangle_id(pos, self._rg.navmesh_verts)
        rid = self._rg.tri_to_region.get(tri)
        self._current_region = rid
        if rid is not None:
            self._visited.add(rid)

    def set_plan(self, region_path, target_region=None):
        """Record the planned region path and target for the current sub-target."""
        self._plan = list(region_path) if region_path else []
        self._target_region = target_region

    def save(self, save_dir, render_png=False):
        """Write topo_state.json (always) and topo.png (if render_png) into save_dir."""
        os.makedirs(save_dir, exist_ok=True)
        # --- JSON ---
        state = {
            'current_pos': (self._current_pos.tolist()
                            if self._current_pos is not None else None),
            'current_region': self._current_region,
            'visited': sorted(self._visited),
            'plan': self._plan,
            'target_region': self._target_region,
        }
        with open(os.path.join(save_dir, 'topo_state.json'), 'w') as fh:
            json.dump(state, fh, indent=2)
        # --- PNG ---
        if render_png and self._node_pos:
            self._save_topo_image(save_dir)

    # ------------------------------------------------------------------
    # Visualization: Graphviz with pinned positions from _build_node_positions
    # ------------------------------------------------------------------
    def _save_topo_image(self, save_dir):
        try:
            import graphviz

            CANVAS_W = 14.0   # inches — canvas width fed to graphviz
            CANVAS_H = 10.0   # inches — canvas height

            rid_to_label = {r['id']: r['label'] for r in self._rg.regions}
            pos = self._node_pos   # {rid: (canvas_x, canvas_y)} in [0,1]^2

            # planned-path edge set (unordered pairs)
            plan_set = set()
            for i in range(len(self._plan) - 1):
                a, b = self._plan[i], self._plan[i + 1]
                plan_set.add((min(a, b), max(a, b)))

            # ---- Build graph ----
            g = graphviz.Graph(engine='neato')
            g.attr(
                # size in inches; '!' means exactly this size
                size=str(CANVAS_W) + ',' + str(CANVAS_H) + '!',
                dpi='100',
                bgcolor='#F5F5F5',
                overlap='false',
                splines='true',
            )
            # Default node style
            g.attr('node',
                   shape='circle',
                   fixedsize='true',
                   width='0.75',
                   height='0.75',
                   fontname='Helvetica',
                   fontsize='11',
                   fontcolor='white',
                   style='filled')
            # Default edge style
            g.attr('edge',
                   fontname='Helvetica',
                   fontsize='9',
                   color='#BDBDBD',
                   penwidth='1.5')

            # ---- Nodes ----
            for rid in pos:
                lbl = rid_to_label.get(rid, str(rid))
                lbl = lbl[:11] + '..' if len(lbl) > 12 else lbl
                node_label = str(rid) + '\n' + lbl

                if rid == self._current_region:
                    fillcolor = '#1565C0'   # blue
                elif rid in self._visited:
                    fillcolor = '#2E7D32'   # green
                else:
                    fillcolor = '#9E9E9E'   # gray

                node_attrs = {
                    'label':     node_label,
                    'fillcolor': fillcolor,
                    'color':     'white',
                    'penwidth':  '2',
                }

                # Target: dashed red border (override color/style)
                if rid == self._target_region:
                    node_attrs['color']    = '#D50000'
                    node_attrs['style']    = 'filled,dashed'
                    node_attrs['penwidth'] = '3'

                g.node(str(rid), **node_attrs)

            # ---- Legend (graph caption at bottom, never overlaps nodes) ----
            legend_html = (
                '<<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="3"'
                ' BGCOLOR="#FFFFFF">'
                '<TR>'
                '<TD BGCOLOR="#1565C0">  </TD><TD> Current </TD>'
                '<TD BGCOLOR="#2E7D32">  </TD><TD> Visited </TD>'
                '<TD BGCOLOR="#9E9E9E">  </TD><TD> Unvisited </TD>'
                '<TD BGCOLOR="#D50000">  </TD><TD> Target </TD>'
                '<TD><FONT COLOR="#FFA000">- - -</FONT></TD><TD> Planned path </TD>'
                '</TR>'
                '</TABLE>>'
            )
            g.attr(label=legend_html, labelloc='b', labeljust='c')

            # ---- Edges ----
            seen = set()
            for rid, nbrs in self._rg.adjacency.items():
                for n in nbrs:
                    key = (min(rid, n), max(rid, n))
                    if key in seen:
                        continue
                    seen.add(key)
                    is_plan = key in plan_set
                    g.edge(str(key[0]), str(key[1]),
                           color='#FFA000' if is_plan else '#BDBDBD',
                           penwidth='2.5' if is_plan else '1.5',
                           style='dashed' if is_plan else 'solid')

            # ---- Render ----
            out_path = os.path.join(save_dir, 'topo')
            g.render(filename=out_path, format='png', cleanup=True)
            # graphviz produces out_path + '.png' = topo.png  ✓

        except Exception as exc:
            import traceback
            print('[WARN] topo visualization failed: ' + str(exc))
            traceback.print_exc()

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
# sys.path injection for third_libs/lhvln is handled centrally in
# traj_gen.common.paths (imported above).

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_STEPS_PER_WAYPOINT = 500   # step budget per DFS waypoint
REGION_SEG_JSON = 'region_segmentation.json'



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _target_region(task_config, obj_idx):
    regions = task_config.get('Region', [])
    return regions[obj_idx] if obj_idx < len(regions) else None


def _subtask_prompt_key(objects, regions, idx):
    obj = objects[idx]
    if objects.count(obj) == 1:
        return obj
    region = regions[idx] if idx < len(regions) else None
    return f"{idx}:{obj}_{region}" if region is not None else f"{idx}:{obj}"


def _build_subtask_prompts(task_config, step_tasks):
    objects = list(task_config.get('Object', []))
    regions = [str(r) for r in task_config.get('Region', [])]
    prompts = {}
    used = set()

    for st in step_tasks or []:
        targets = st.get('target', st.get('Object', []))
        if isinstance(targets, str):
            targets = [targets]
        st_regions = [str(r) for r in st.get('Region', [])]
        for local_idx, target in enumerate(targets):
            region = st_regions[local_idx] if local_idx < len(st_regions) else None
            match_idx = next(
                (
                    i for i, obj in enumerate(objects)
                    if i not in used and obj == target
                    and (region is None or (i < len(regions) and regions[i] == region))
                ),
                None,
            )
            if match_idx is None:
                continue
            used.add(match_idx)
            prompts[_subtask_prompt_key(objects, regions, match_idx)] = \
                st.get('Task instruction', '')

    return prompts


def _pos_to_region_label(pos, region_graph) -> str:
    """Return the human-readable region label for *pos*, or 'unknown'."""
    if region_graph is None or region_graph.navmesh_verts is None:
        return 'unknown'
    tri = pos_to_triangle_id(pos, region_graph.navmesh_verts)
    rid = region_graph.tri_to_region.get(tri)
    if rid is None:
        return 'unknown'
    for r in region_graph.regions:
        if r['id'] == rid:
            return r['label']
    return rid




# ---------------------------------------------------------------------------
# NavMesh: recompute with lhvln-compatible settings and cache to disk
# ---------------------------------------------------------------------------
def ensure_lhvln_navmesh(sim, scene_name, anno_dir, force=False):
    """Load a cached lhvln navmesh or recompute & save one.

    The regenerated navmesh typically has more connected walkable areas than
    the pre-baked HM3D navmesh, fixing 'unreachable island' failures.
    Saved to: {anno_dir}/{scene_name}.lhvln.navmesh
    """
    cached_path = os.path.join(anno_dir, f"{scene_name}.lhvln.navmesh")
    if not force and os.path.exists(cached_path):
        sim.sim.pathfinder.load_nav_mesh(cached_path)
        print(f"[NavMesh] Loaded cached lhvln navmesh: {cached_path}")
        return

    settings = habitat_sim.nav.NavMeshSettings()
    settings.agent_height = 1.5     # minimum floor-to-ceiling clearance (m)
    settings.agent_radius = 0.1     # collision radius (m)
    settings.agent_max_climb = 0.2  # max climbable step height (m)
    settings.cell_size = 0.05       # XZ voxel size (m)
    settings.cell_height = 0.2      # Y voxel size (m)

    success = sim.sim.recompute_navmesh(sim.sim.pathfinder, settings)
    if not success:
        raise RuntimeError(
            f"[NavMesh] recompute_navmesh() failed for scene {scene_name}")

    os.makedirs(anno_dir, exist_ok=True)
    sim.sim.pathfinder.save_nav_mesh(cached_path)
    print(f"[NavMesh] Recomputed and saved lhvln navmesh: {cached_path}")


# ---------------------------------------------------------------------------
# Core: run one task - helper functions
# ---------------------------------------------------------------------------
def _setup_simulator(task_config, args):
    """Initialize simulator with GreedyGeodesicFollower."""
    return Scene(task_config, args)


def _load_navmesh_and_graph(sim, args):
    """Load navmesh and build navgraph. Returns (scene_name, anno_dir, navmesh_verts, navgraph_adj)."""
    scene_name = sim.scene_id
    anno_dir = os.path.join(args.scene_outputs_dir, scene_name)

    if sim.dataset == "hm3d":
        ensure_lhvln_navmesh(
            sim, scene_name, anno_dir,
            force=getattr(args, 'recompute_navmesh', False))
    else:
        mesh = Path("data/scenes/mp3d") / scene_name / f"{scene_name}.navmesh"
        if not sim.pathfinder.load_nav_mesh(str(mesh)):
            raise ValueError(f"Could not load navigation mesh: {mesh}")

    navmesh_verts, _, _ = get_navmesh_from_finder(sim.sim.pathfinder)
    navgraph_adj = navmesh_to_navgraph(navmesh_verts)

    return scene_name, anno_dir, navmesh_verts, navgraph_adj


def _setup_region_graph(anno_dir, navmesh_verts, use_region_mode):
    """Load region graph and create topology tracker if in region mode."""
    region_graph = _load_region_graph_from_json(anno_dir, navmesh_verts)

    region_graph_for_planning = region_graph if use_region_mode else None

    topo_tracker = None
    if region_graph is not None and use_region_mode:
        topo_tracker = RegionGraphTracker(region_graph)

    return region_graph, region_graph_for_planning, topo_tracker


def _record_state(trial_data, pos, yaw, action, region_label):
    """Record agent state to trial data."""
    trial_data['pos'].append(pos.tolist())
    trial_data['yaw'].append(yaw)
    trial_data['action'].append(action)
    trial_data['region'].append(region_label)


def _save_observation(sim, save_path, step_counter, action, obj, topo_tracker, pos,
                      topo_render_png=False):
    """Save observation images and topology visualization."""

    display_env(sim.observations, action, save_path, step_counter, obj)

    if topo_tracker is not None:
        topo_tracker.update(pos)
        obj_clean = obj.replace('/', '')
        step_dir = os.path.join(
            save_path, 'temp',
            f"{step_counter}_{action}_for_{obj_clean}")
        topo_tracker.save(step_dir, render_png=topo_render_png)


def _check_target_reached(sim, pos, target_pos, yaw, args):
    """Check if target is reached (distance + yaw alignment)."""
    geo_dis, _ = sim.geodesic_distance([target_pos])
    target_yaw = compute_yaw_to_target(pos, target_pos)
    yaw_diff = compute_yaw_angle_diff(yaw, target_yaw)

    print(f"Target visibility: distance={geo_dis:.2f}m(<{args.success_dis}m?), "
          f"yaw_diff={yaw_diff:.1f}°(<60°?)")

    reached = geo_dis < args.success_dis and yaw_diff < 60.0
    if reached:
        print(f"✓ Task success! Distance={geo_dis:.2f}m, Yaw_diff={yaw_diff:.1f}°")

    return reached, geo_dis


def _get_next_action(sim, goal, pos, target_pos, yaw, geo_dis, args):
    """Determine next action: follow path or turn toward target."""
    try:
        action = sim.follower.next_action_along(goal)
    except Exception as e:
        print(f"  Follower error: {e}, skipping waypoint")
        return None

    # If follower stopped but yaw not aligned, turn toward target
    if action is None or action == 'stop':
        yaw_diff = compute_yaw_angle_diff(yaw, compute_yaw_to_target(pos, target_pos))
        if geo_dis < args.success_dis and yaw_diff >= 60.0:
            target_yaw_now = compute_yaw_to_target(pos, target_pos)
            diff_signed = target_yaw_now - yaw
            while diff_signed > 180:
                diff_signed -= 360
            while diff_signed < -180:
                diff_signed += 360
            action = 'turn_left' if diff_signed > 0 else 'turn_right'

    return action


def _update_yaw(yaw, action):
    """Update yaw based on turn action."""
    if action == 'turn_left':
        yaw += 30
        if yaw > 180:
            yaw -= 360
    elif action == 'turn_right':
        yaw -= 30
        if yaw <= -180:
            yaw += 360
    return yaw


def _plan_waypoints(sim, current_pos, target_pos, navmesh_verts, navgraph_adj,
                    region_graph_for_planning, dfs_state, yaw, obj):
    """Plan waypoints using region DFS, BFS shortcut, or navmesh DFS fallback."""
    waypoints = None

    # Try region-based planning if available
    if region_graph_for_planning is not None:
        # Check reachability
        tgt_tri = pos_to_triangle_id(target_pos, region_graph_for_planning.navmesh_verts)
        tgt_region = region_graph_for_planning.tri_to_region.get(tgt_tri)
        cur_tri = pos_to_triangle_id(current_pos, region_graph_for_planning.navmesh_verts)
        cur_region = region_graph_for_planning.tri_to_region.get(cur_tri)

        cur_region_label = region_graph_for_planning.get_region_label_at_pos(current_pos)
        tgt_region_label = region_graph_for_planning.get_region_label_at_pos(target_pos)

        # import pdb; pdb.set_trace()

        if not region_graph_for_planning.can_reach(cur_region, tgt_region):
            raise RuntimeError(f"Target region {tgt_region} is not reachable from current region {cur_region} in the region graph.")
        else:
            # Choose DFS explore or Shortcut
            if dfs_state is not None and tgt_region in dfs_state.visited:
                region_path = [cur_region, tgt_region]
                entry_waypoints = {cur_region: current_pos, tgt_region: target_pos}
                mode_tag = 'Shortcut'
            else:
                region_path, entry_waypoints = generate_region_path_via_dfs(
                    region_graph_for_planning, current_pos, target_pos,
                    start_yaw=yaw, dfs_state=dfs_state)
                mode_tag = 'DFS-explore'

            if region_path:
                waypoints = region_path_to_waypoints(
                    region_graph_for_planning, region_path,
                    current_pos, target_pos, entry_waypoints=entry_waypoints)
                rid_to_label = {r['id']: r['label'] for r in region_graph_for_planning.regions}
                labels_str = ' → '.join(rid_to_label.get(r, r) for r in region_path)
                print(f"[{obj}] Region {mode_tag}: {labels_str} "
                      f"({len(set(region_path))} unique regions, "
                      f"{len(region_path)} trace steps → {len(waypoints)} waypoints)")
                waypoints = _repair_region_waypoints(
                    sim, waypoints, region_path, entry_waypoints,
                    region_graph_for_planning, current_pos, target_pos,
                    dfs_state, yaw, obj, mode_tag)
            else:
                print(f"[{obj}] Region {mode_tag} returned empty path, falling back to NavMesh DFS")

    # Fallback to navmesh DFS
    if waypoints is None:
        waypoints = _navmesh_dfs_waypoints(
            current_pos, target_pos, navmesh_verts, navgraph_adj, obj)

    return waypoints


def _navigate_to_target(sim, waypoints, target_pos, yaw, step_counter,
                       save_path, obj, region_graph, topo_tracker, args, trial_data):
    """Navigate through waypoints to reach target. Returns (reached, yaw, step_counter)."""
    reached_target = False

    # Validate all waypoints are reachable from current position
    current_pos = sim.agent.get_state().position
    unreachable_waypoints = []
    for i, wp in enumerate(waypoints[1:], start=1):
        shortest_path = habitat_sim.nav.ShortestPath()
        shortest_path.requested_start = current_pos
        shortest_path.requested_end = wp
        path_found = sim.sim.pathfinder.find_path(shortest_path)
        # If path is not found or geodesic distance is invalid, waypoint is unreachable
        if not path_found or shortest_path.geodesic_distance < 0:
            unreachable_waypoints.append((i, wp))

    if unreachable_waypoints:
        error_msg = f"Unreachable waypoints detected for target '{obj}':\n"
        for idx, wp in unreachable_waypoints:
            error_msg += f"  Waypoint {idx}: {wp}\n"
        error_msg += f"Current position: {current_pos}\n"
        error_msg += f"Total waypoints: {len(waypoints)}"
        raise RuntimeError(error_msg)

    for wp in waypoints[1:]:
        if reached_target:
            break
        goal = np.array(wp, dtype=np.float32)

        for _ in range(MAX_STEPS_PER_WAYPOINT):
            pos = sim.agent.get_state().position

            # Check if can reach target directly
            if check_can_reach_directly(sim, pos, target_pos, yaw,
                                       distance_threshold=5.0, yaw_threshold=60.0,
                                       region_graph=region_graph):
                print(f"Can reach target directly! Skipping waypoint {wp}")
                goal = np.array(target_pos, dtype=np.float32)

            # Check if target reached
            reached, geo_dis = _check_target_reached(sim, pos, target_pos, yaw, args)
            if reached:
                reached_target = True
                break

            # Get next action
            action = _get_next_action(sim, goal, pos, target_pos, yaw, geo_dis, args)
            if action is None or action == 'stop':
                break

            # Record state before executing
            region_label = _pos_to_region_label(pos, region_graph)
            _record_state(trial_data, pos, yaw, action, region_label)

            # Execute action
            sim.observations = sim.sim.step(action)
            step_counter += 1
            pos_after = sim.agent.get_state().position

            print(f"action: {action}, step: {step_counter}, region: {region_label}")
            print(f"agent_state: position  {pos_after} , yaw  {yaw}")
            print(f"{geo_dis:.6f} meters from the {obj}")

            # Update yaw
            yaw = _update_yaw(yaw, action)

            # Save observation
            _save_observation(sim, save_path, step_counter, action, obj, topo_tracker, pos_after,
                              topo_render_png=getattr(args, 'topo', False))

    return reached_target, yaw, step_counter


def _update_dfs_state(dfs_state, sim, navmesh_verts, region_graph_for_planning, yaw):
    """Update shared DFS state with current position and yaw."""
    if dfs_state is not None and region_graph_for_planning is not None:
        cur_pos = sim.agent.get_state().position
        cur_tri = pos_to_triangle_id(cur_pos, navmesh_verts)
        cur_rid = region_graph_for_planning.tri_to_region.get(cur_tri)
        if cur_rid is not None:
            dfs_state.visited.add(cur_rid)
            dfs_state.entry_wps[cur_rid] = np.asarray(cur_pos, dtype=np.float32)
            dfs_state.node_pos[cur_rid] = np.asarray(cur_pos, dtype=np.float32)
            dfs_state.node_yaw[cur_rid] = yaw


def build_spatial_memory(trial_path, region_graph):
    """Build per-step SpatialMemoryGraph snapshots from topo_state.json files.

    Reads each step directory's topo_state.json (always written in region
    mode regardless of --topo) to obtain the ground-truth annotation
    region_id at that step. Using region_id as the dedup key avoids the
    same-label-different-room collision that plain label matching has.

    Mirrors agent4vln's SpatialMemoryGraph semantics:
      - Node ids are chronological (0, 1, 2, ...) in first-visit order.
      - Undirected edge added when entering a never-seen region from the
        previous current node. Re-visits update current_region_id and
        trajectory but never add new edges.

    Output: a list of snapshots ordered by ascending step_counter. Only
    steps that mutate the memory (first known region + every subsequent
    region transition) emit an entry — stationary steps and 'unknown'
    pass-throughs are skipped to avoid redundancy. State at any step k is
    the snapshot with the largest ``step`` <= k. Each entry carries the
    SpatialMemoryGraph fields (regions / adjacent_list / current_region_id
    / trajectory) AFTER the update, plus a ``step`` int.

    DFS-specific defaults:
      - Annotation rid == None ('unknown' / off-mesh) does not create a
        node and does not emit a snapshot.
      - 'imgs' is a single-element list pointing to the region's
        pre-rendered panorama directory under outputs/region_panoramas/.
        Sample selection is left to downstream consumers.

    Returns None when no topo_state.json files are found (e.g. navmesh
    mode, where topo_tracker is not constructed) or no resolvable region
    was ever entered.
    """
    if region_graph is None or not os.path.isdir(trial_path):
        return None

    # trial_path = output_dir/{scene_id}/task_NNNN/success|fail/trial_1
    scene_id = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(trial_path))))

    def _sanitize_region_name(s: str) -> str:
        # Mirror region_paronoma_capture._sanitize_name
        for ch in ('/', '\\', ':', '*', '?', '"', '<', '>', '|', ' '):
            s = s.replace(ch, '_')
        return s.strip('_')[:80]

    def _region_pano_dir(rid, label):
        return os.path.join('outputs', 'region_panoramas',
                            scene_id, f'{rid}_{_sanitize_region_name(label)}')

    step_entries = []
    for name in os.listdir(trial_path):
        step_dir = os.path.join(trial_path, name)
        if not os.path.isdir(step_dir):
            continue
        prefix = name.split('_', 1)[0]
        try:
            step_idx = int(prefix)
        except ValueError:
            continue
        topo_path = os.path.join(step_dir, 'topo_state.json')
        if not os.path.exists(topo_path):
            continue
        step_entries.append((step_idx, topo_path))

    if not step_entries:
        return None

    step_entries.sort(key=lambda x: x[0])

    rid_to_label = {r['id']: r['label'] for r in region_graph.regions}

    rid_to_node = {}    # annotation rid -> spatial memory node id
    regions = {}
    adjacent_list = {}
    trajectory = []
    next_id = 0
    current_id = None
    prev_rid = None

    snapshots = []
    for step_idx, topo_path in step_entries:
        with open(topo_path, 'r') as fh:
            topo = json.load(fh)
        rid = topo.get('current_region')

        if rid is None or rid == prev_rid:
            continue

        if rid not in rid_to_node:
            nid = next_id
            next_id += 1
            label = rid_to_label.get(rid, str(rid))
            regions[nid] = {
                "name": label,
                "imgs": [_region_pano_dir(rid, label)],
            }
            adjacent_list[nid] = []
            if current_id is not None:
                adjacent_list[current_id].append(nid)
                adjacent_list[nid].append(current_id)
            rid_to_node[rid] = nid
        else:
            nid = rid_to_node[rid]
        current_id = nid
        trajectory.append(nid)
        prev_rid = rid

        snapshots.append({
            "step": step_idx,
            "regions": {
                str(k): {"name": v["name"], "imgs": list(v["imgs"])}
                for k, v in regions.items()
            },
            "adjacent_list": {str(k): list(v) for k, v in adjacent_list.items()},
            "current_region_id": current_id,
            "trajectory": list(trajectory),
        })

    if not snapshots:
        return None

    return snapshots


def _save_trial_output(save_path, num_success, total_objects, config_out,
                       render_video, region_graph=None):
    """Save trial output to success/ or fail/ directory."""
    temp_path = os.path.join(save_path, 'temp')
    if not os.path.exists(temp_path):
        print("No images were saved, skipping output.")
        return

    if num_success == total_objects:
        result_dir = os.path.join(save_path, 'success')
    else:
        result_dir = os.path.join(save_path, 'fail')

    os.makedirs(result_dir, exist_ok=True)
    # Since save_path is unique per task (scene_id/task_NNNN), trial_1 is
    # always the first and only trial. No race condition possible.
    trial_path = os.path.join(result_dir, 'trial_1')
    shutil.move(temp_path, trial_path)
    with open(os.path.join(trial_path, 'task.json'), 'w') as f:
        json.dump(config_out, f, indent=4)

    spatial_memory = build_spatial_memory(trial_path, region_graph)
    if spatial_memory is not None:
        with open(os.path.join(trial_path, 'spatial_memory.json'), 'w') as f:
            json.dump(spatial_memory, f, indent=4)

    bi = f'{num_success}-{total_objects}'
    status = "Success" if num_success == total_objects else f"Failure ({bi} targets reached)"
    print(f"{status}! Saved to {trial_path}")



# ---------------------------------------------------------------------------
# Core: run one task
# ---------------------------------------------------------------------------
def run_task(task_config, args, output_dir, render_video=True, task_index=0):
    """Run one trajectory task and always release its simulator resources."""
    sim = _setup_simulator(task_config, args)
    try:
        return _run_task_with_sim(
            sim,
            task_config,
            args,
            output_dir,
            render_video=render_video,
            task_index=task_index,
        )
    finally:
        sim.sim.close()


def _run_task_with_sim(
    sim, task_config, args, output_dir, render_video=True, task_index=0
):
    """Generate and record a DFS exploration trajectory for one task.

    For each target object the agent:
      1. Plans a DFS exploration path on the navgraph.
      2. Decimates it to coarse 3D waypoints (tree-root-node level).
      3. Uses the simulator's GreedyGeodesicFollower to navigate between
         consecutive waypoints, recording every action, position, and image.
      4. Records a final 'stop' action when the object is reached.

    Output mirrors the lhvln nav_gen structure:
        output_dir/{instruction}/
            success/trial_1/
                task.json
                {step}_{action}_for_{obj}/
                    front.png  left.png  right.png
                    depth_front.png  depth_left.png  depth_right.png
    """


    # Load navmesh for the simulator owned by run_task().
    _, anno_dir, navmesh_verts, navgraph_adj = _load_navmesh_and_graph(sim, args)

    # Setup region graph (for labels and optional planning)
    use_region_mode = getattr(args, 'mode', 'navmesh') == 'region'
    region_graph, region_graph_for_planning, topo_tracker = _setup_region_graph(
        anno_dir, navmesh_verts, use_region_mode)

    # Initialize agent and output directory
    # Use task_index-based path: {output_dir}/{scene_id}/task_{index:04d}/
    # This is parallel-safe (unique per task index, no race condition).
    start_pos = task_config['Start pos']
    sim.set_state(np.array(start_pos, dtype=np.float32), [1, 0, 0, 0])

    scene_id = task_config.get('Scene', 'unknown_scene')
    save_path = os.path.join(output_dir, scene_id, f'task_{task_index:04d}')
    os.makedirs(save_path, exist_ok=True)
    sim.save_path = save_path

    display_env(sim.observations, 'stop', save_path, -1, task_config['Object'][0])

    # Save initial topology frame (step -1)
    topo_render_png = getattr(args, 'topo', False)
    if topo_tracker is not None:
        topo_tracker.update(np.array(start_pos, dtype=np.float32))
        obj0_clean = task_config['Object'][0].replace('/', '')
        init_step_dir = os.path.join(save_path, 'temp', f"-1_stop_for_{obj0_clean}")
        topo_tracker.save(init_step_dir, render_png=topo_render_png)

    # Initialize task state
    config_out = dict(task_config)
    config_out['trial'] = {}

    # Read initial yaw from task_config if available, otherwise default to 180
    # (matching lhvln's convention: utils/agent.py:78 and split_task.py:265)
    yaw = 180

    # Add start_yaw to output config if not present (for lhvln compatibility)
    if 'start_yaw' not in config_out:
        config_out['start_yaw'] = yaw

    step_counter = -1
    num_success = 0
    dfs_state = DFSState() if use_region_mode else None

    # Process each target object
    for obj_idx, obj in enumerate(task_config['Object']):
        region_id = _target_region(task_config, obj_idx)
        trial_key = f'trial_{obj_idx}'
        trial_data = {'pos': [], 'yaw': [], 'action': [], 'region': []}
        config_out['trial'][trial_key] = trial_data

        current_pos = sim.agent.get_state().position
        target_pos = sim.target_position(task_config, obj_idx, obj, region_id)
        if target_pos is None:
            raise RuntimeError(f"Unreachable object '{obj}' in region '{region_id}'!")

        # Check if path exists between current_pos and target_pos
        path = habitat_sim.nav.ShortestPath()
        path.requested_start = np.array(current_pos, dtype=np.float32)
        path.requested_end = np.array(target_pos, dtype=np.float32)

        path_found = sim.pathfinder.find_path(path)
        print(f"[DEBUG] find_path returned: {path_found}, geodesic_distance: {path.geodesic_distance}")

        if not path_found:
            raise RuntimeError(
                f"Path not found from {current_pos} to target '{obj}' in region "
                f"'{region_id}' at {target_pos}. "
                f"Target may be in disconnected region."
            )

        print(f"target coord:  {target_pos}")

        # Plan waypoints
        waypoints = _plan_waypoints(
            sim, current_pos, target_pos, navmesh_verts, navgraph_adj,
            region_graph_for_planning, dfs_state, yaw, obj
        )

        # Update topology tracker with plan
        if topo_tracker is not None and region_graph_for_planning is not None:
            tgt_tri = pos_to_triangle_id(target_pos, region_graph_for_planning.navmesh_verts)
            tgt_region = region_graph_for_planning.tri_to_region.get(tgt_tri)
            if tgt_region is not None:
                # Reconstruct region_path for visualization (simplified)
                topo_tracker.set_plan([], target_region=tgt_region)

        # Record initial state for first trial only
        if obj_idx == 0:
            init_region = _pos_to_region_label(current_pos, region_graph)
            print(f"[region] {init_region}")
            _record_state(trial_data, current_pos, yaw, 'stop', init_region)

        assert len(waypoints) >= 2 and np.allclose(waypoints[-1], target_pos, atol=1e-3), f"len={len(waypoints)}, last={waypoints[-1]}, target={target_pos}"

        # Navigate to target
        reached_target, yaw, step_counter = _navigate_to_target(
            sim, waypoints, target_pos, yaw, step_counter,
            save_path, obj, region_graph, topo_tracker, args, trial_data)

        # Record final stop
        pos = sim.agent.get_state().position
        final_region = _pos_to_region_label(pos, region_graph)
        print(f"[region] {final_region}")
        _record_state(trial_data, pos, yaw, 'stop', final_region)
        step_counter += 1
        display_env(sim.observations, 'stop', save_path, step_counter, obj)

        # Save topology for stop step
        if topo_tracker is not None:
            topo_tracker.update(pos)
            obj_clean = obj.replace('/', '')
            stop_dir = os.path.join(save_path, 'temp', f"{step_counter}_stop_for_{obj_clean}")
            topo_tracker.save(stop_dir, render_png=topo_render_png)

        # Update success counter
        if reached_target:
            num_success += 1
            print(f"  Reached '{obj}' (total steps so far: {step_counter})")
        else:
            print(f"  Failed to reach '{obj}' (total steps so far: {step_counter})")

        # Update shared DFS state
        _update_dfs_state(dfs_state, sim, navmesh_verts, region_graph_for_planning, yaw)

    # Save trial output
    _save_trial_output(save_path, num_success, len(task_config['Object']),
                       config_out, render_video, region_graph)






