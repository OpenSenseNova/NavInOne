# Derived from SenseNova-Nav; see trajectory/COPYING for the MIT notice.
"""Scene-level IO helpers: output directories, floor heights, render params,
bounding boxes and pathfinder-based reachability checks."""

import json
import os

import numpy as np

from navinone.trajectory.common.geometry import compute_yaw_angle_diff, compute_yaw_to_target
from navinone.trajectory.common.navmesh import pos_to_triangle_id


def ensure_scene_output_dir(output_dir: str, scene_name: str) -> str:
    """Create and return the per-scene output subdirectory path."""
    path = os.path.join(output_dir, scene_name)
    os.makedirs(path, exist_ok=True)
    return path


def load_floor_heights(scene_output_dir: str, fallback_dir: str = None):
    """Load floor_heights.json from scene_output_dir (or fallback_dir).

    Returns a list of floor height floats, or None if not found or invalid.
    """
    for d in [scene_output_dir, fallback_dir]:
        if not d:
            continue
        fh_file = os.path.join(d, "floor_heights.json")
        if not os.path.exists(fh_file):
            continue
        try:
            with open(fh_file) as f:
                data = json.load(f)
            fh = data.get("floor_heights", [])
            nf = data.get("num_floors", 0)
            if nf > 0 and len(fh) == nf:
                return fh
        except Exception as e:
            print(f"Error loading floor_heights.json from {d}: {e}")
    return None


def load_render_params(scene_output_dir: str) -> dict:
    """Load render_params.json; return defaults if missing.

    Returns a dict with keys: width, height, ortho_scale, center_x, center_z.
    """
    path = os.path.join(scene_output_dir, 'render_params.json')
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {'width': 4096, 'height': 4096, 'ortho_scale': 0.02,
            'center_x': 0.0, 'center_z': 0.0}


def get_snap_pos_for_obj(sim, obj_name: str):
    """Return the navmesh snap point of obj_name closest to the agent.

    Args:
        sim:      SceneSimulator instance
        obj_name: object identifier string

    Returns:
        Snap position as a 3D array, or None if coordinates could not be found.
    """
    coord_list = sim.get_coord(obj_name)
    if not coord_list:
        print(f"Warning: could not find coordinates for '{obj_name}'")
        return None
    snap_coords = [sim.pathfinder.snap_point(c) for c in coord_list]
    _, pos = sim.geodesic_distance(snap_coords)
    return pos


def get_snap_pos_for_obj_in_region(sim, obj_name: str, region_id=None):
    """Return the navmesh snap point for obj_name in a specific region."""
    if region_id is None:
        return get_snap_pos_for_obj(sim, obj_name)

    coord_list = []
    for region in sim.sim.semantic_scene.regions:
        if str(region.id).lstrip("_r") != str(region_id):
            continue
        for obj in region.objects:
            if obj.category.name() == obj_name:
                coord_list.append(obj.aabb.center)

    if not coord_list:
        print(f"Warning: could not find '{obj_name}' in region '{region_id}'")
        return None

    snap_coords = [sim.pathfinder.snap_point(c) for c in coord_list]
    _, pos = sim.geodesic_distance(snap_coords)
    return pos


def check_can_reach_directly(sim, agent_pos: np.ndarray, target_pos: np.ndarray,
                              current_yaw: float, distance_threshold: float = 5.0,
                              yaw_threshold: float = 60.0,
                              region_graph=None) -> bool:
    """Check if agent can directly reach the target without going through waypoints.

    Checks three conditions:
    1. Geodesic distance to target < distance_threshold
    2. Yaw angle difference to target < yaw_threshold
    3. Target and agent are in the same region (if region_graph provided)

    Args:
        sim:                SceneSimulator instance with pathfinder
        agent_pos:          agent's current 3D position
        target_pos:         target's 3D position
        current_yaw:        agent's current yaw angle in degrees
        distance_threshold: max geodesic distance in meters (default 5.0)
        yaw_threshold:      max yaw difference in degrees (default 60.0)
                            Note: Habitat robot has cameras at ±30° and 0°, so
                            60° covers the full visible range.
        region_graph:       Optional RegionGraph instance for region-based check.
                            If None, region check is skipped.

    Returns:
        True if all conditions are met, False otherwise
    """
    geo_dis, _ = sim.geodesic_distance([target_pos])
    if geo_dis >= distance_threshold:
        return False

    target_yaw = compute_yaw_to_target(agent_pos, target_pos)
    yaw_diff   = compute_yaw_angle_diff(current_yaw, target_yaw)
    if yaw_diff >= yaw_threshold:
        return False

    # Region check: target and agent must be in the same region
    if region_graph is not None:
        agent_tri = pos_to_triangle_id(agent_pos, region_graph.navmesh_verts)
        target_tri = pos_to_triangle_id(target_pos, region_graph.navmesh_verts)
        agent_region = region_graph.tri_to_region.get(agent_tri)
        target_region = region_graph.tri_to_region.get(target_tri)

        # If either position is not mapped to a region, or they're in different regions, fail
        if agent_region is None or target_region is None or agent_region != target_region:
            return False

    return True


class SceneBBox:
    """Simple container for a 3D bounding box corner (x, y, z)."""
    def __init__(self, x, y, z):
        self.x, self.y, self.z = float(x), float(y), float(z)


def get_scene_bb(sim, glb_path: str = None):
    """Return scene XZ bounding box as (bb_min, bb_max) pair of SceneBBox.

    Uses pathfinder.get_bounds() (CPU-only, no GL context).  If the navmesh
    is not loaded, attempts to find and load a .navmesh file in the same
    directory as glb_path.  Falls back to a ±25 m default range if neither
    is available.

    Args:
        sim:      habitat_sim.Simulator instance
        glb_path: path to the scene .glb file (used to locate .navmesh)

    Returns:
        (bb_min, bb_max) tuple of SceneBBox
    """
    pf = sim.pathfinder
    if not pf.is_loaded and glb_path:
        glb_dir = os.path.dirname(glb_path)
        candidates = [f for f in os.listdir(glb_dir) if f.endswith('.navmesh')]
        if candidates:
            try:
                pf.load_nav_mesh(os.path.join(glb_dir, candidates[0]))
            except Exception:
                pass
    if pf.is_loaded:
        bounds = pf.get_bounds()
        return (SceneBBox(bounds[0][0], bounds[0][1], bounds[0][2]),
                SceneBBox(bounds[1][0], bounds[1][1], bounds[1][2]))
    print("  WARNING: pathfinder not loaded, using default bb [-25,25]x[-25,25]")
    return SceneBBox(-25.0, -10.0, -25.0), SceneBBox(25.0, 50.0, 25.0)
