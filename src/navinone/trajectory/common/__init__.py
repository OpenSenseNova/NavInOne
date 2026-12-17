# Derived from SenseNova-Nav; see trajectory/COPYING for the MIT notice.
"""Shared infrastructure for the traj_gen package.

Re-exports the helpers that were previously defined in the monolithic
``utils.py`` so callers can simply do ``from traj_gen.common import <name>``.
"""

from navinone.trajectory.common.geometry import (
    ORTHO_SCALE_FACTOR,
    compute_yaw_angle_diff,
    compute_yaw_to_target,
    pixel_to_world_coords,
    world_to_pixel_coords,
)
from navinone.trajectory.common.navmesh import (
    generate_navpath_via_dfs,
    get_navmesh_from_finder,
    load_navmesh,
    navmesh_to_navgraph,
    navpath_to_waypoints,
    pos_to_triangle_id,
)
from navinone.trajectory.common.scene_io import (
    SceneBBox,
    check_can_reach_directly,
    ensure_scene_output_dir,
    get_scene_bb,
    get_snap_pos_for_obj,
    get_snap_pos_for_obj_in_region,
    load_floor_heights,
    load_render_params,
)

