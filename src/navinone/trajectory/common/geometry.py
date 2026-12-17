# Derived from SenseNova-Nav; see trajectory/COPYING for the MIT notice.
"""Coordinate-transform and yaw helpers."""

import numpy as np

# Calibrated relationship between ortho_scale and meters-per-pixel
# (Habitat orthographic camera model). Used by coordinate transform functions;
# must stay consistent with scene_prep/topdown_map.py.
ORTHO_SCALE_FACTOR: float = 1.632


def world_to_pixel_coords(world_x: float, world_z: float, cam_params: dict) -> tuple:
    """
    Convert 3D world coordinates to 2D pixel coordinates

    Args:
        world_x: X coordinate in world space
        world_z: Z coordinate in world space
        cam_params: Camera parameters (must contain 'width', 'height', 'ortho_scale')

    Returns:
        (pixel_x, pixel_y) tuple
    """
    width = cam_params['width']
    height = cam_params['height']
    ortho_scale = cam_params['ortho_scale']

    center_x = cam_params.get('center_x', 0.0)
    center_z = cam_params.get('center_z', 0.0)

    meters_per_pixel = ortho_scale / ORTHO_SCALE_FACTOR

    # Convert world offset (relative to camera center) to pixel offset
    pixel_offset_x = (world_x - center_x) / meters_per_pixel
    pixel_offset_y = (world_z - center_z) / meters_per_pixel

    # Calculate absolute pixel coordinates
    pixel_x = int(pixel_offset_x + width / 2)
    pixel_y = int(pixel_offset_y + height / 2)

    return (pixel_x, pixel_y)


def pixel_to_world_coords(pixel_x: int, pixel_y: int, cam_params: dict, y_height: float = 50.0) -> tuple:
    """
    Convert pixel coordinates to 3D world coordinates

    Args:
        pixel_x: X coordinate in image (column)
        pixel_y: Y coordinate in image (row)
        cam_params: Camera parameters (must contain 'width', 'height', 'ortho_scale')
        y_height: Y coordinate in world space (height)

    Returns:
        (world_x, world_y, world_z) tuple
    """
    width = cam_params['width']
    height = cam_params['height']
    ortho_scale = cam_params['ortho_scale']

    center_x = cam_params.get('center_x', 0.0)
    center_z = cam_params.get('center_z', 0.0)

    meters_per_pixel = ortho_scale / ORTHO_SCALE_FACTOR

    # Calculate pixel offset from center
    pixel_offset_x = pixel_x - width / 2
    pixel_offset_y = pixel_y - height / 2

    # Convert to world coordinates (add camera center offset)
    world_x = pixel_offset_x * meters_per_pixel + center_x
    world_z = pixel_offset_y * meters_per_pixel + center_z
    world_y = y_height

    return (world_x, world_y, world_z)


def compute_yaw_to_target(agent_pos: np.ndarray, target_pos: np.ndarray) -> float:
    """Compute the desired yaw angle (in degrees) from agent to target.

    Args:
        agent_pos:  agent's 3D position [x, y, z]
        target_pos: target's 3D position [x, y, z]

    Returns:
        Desired yaw angle in degrees (clockwise from +Z axis, habitat convention)
    """
    agent_pos  = np.asarray(agent_pos,  dtype=np.float32)
    target_pos = np.asarray(target_pos, dtype=np.float32)

    dx = float(target_pos[0] - agent_pos[0])
    dz = float(target_pos[2] - agent_pos[2])

    angle_rad = np.arctan2(dx, dz)
    return float(np.degrees(angle_rad))


def compute_yaw_angle_diff(current_yaw: float, target_yaw: float) -> float:
    """Compute the absolute angular difference between two yaw angles.

    Args:
        current_yaw: current yaw angle in degrees
        target_yaw:  target yaw angle in degrees

    Returns:
        Absolute angle difference in degrees [0, 180]
    """
    diff = current_yaw - target_yaw
    while diff > 180:
        diff -= 360
    while diff < -180:
        diff += 360
    return abs(diff)
