import numpy as np


def quat_to_rotmat(quat, quat_format="xyzw"):
    """
    quat -> rotation matrix
    Supports both xyzw and wxyz.
    """
    q = np.asarray(quat, dtype=np.float64).copy()

    if quat_format == "wxyz":
        w, x, y, z = q
    elif quat_format == "xyzw":
        x, y, z, w = q
    else:
        raise ValueError(f"Unsupported quat_format: {quat_format}")

    n = np.linalg.norm([w, x, y, z]) + 1e-8
    w, x, y, z = w / n, x / n, y / n, z / n

    R = np.array(
        [
            [1 - 2 * (y**2 + z**2), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x**2 + z**2), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x**2 + y**2)],
        ],
        dtype=np.float64,
    )
    return R


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v) + 1e-8
    return v / n


def angle_deg(v1, v2):
    v1 = unit(v1)
    v2 = unit(v2)
    c = np.clip(np.dot(v1, v2), -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def eef_axis_world_from_quat(quat, axis_local, quat_format="xyzw"):
    R = quat_to_rotmat(quat, quat_format=quat_format)
    axis_local = np.asarray(axis_local, dtype=np.float64)
    return R @ axis_local


def downward_error_deg(
    eef_quat,
    tool_down_axis_local=(0.0, 0.0, -1.0),
    quat_format="xyzw",
):
    """
    Downward gripper error: the angle between the tool's local down axis and world -Z.
    """
    world_axis = eef_axis_world_from_quat(
        eef_quat,
        axis_local=np.array(tool_down_axis_local, dtype=np.float64),
        quat_format=quat_format,
    )
    return angle_deg(world_axis, np.array([0.0, 0.0, -1.0], dtype=np.float64))


def yaw_parallel_error_deg(
    eef_quat,
    table_edge_axis_world=(1.0, 0.0, 0.0),
    tool_parallel_axis_local=(1.0, 0.0, 0.0),
    quat_format="xyzw",
):
    """
    Angle between the tool's local parallel axis and the table edge direction after
    projecting both onto the tabletop plane.

    Using abs(dot) treats both 0 degrees and 180 degrees as parallel.
    """
    world_axis = eef_axis_world_from_quat(
        eef_quat,
        axis_local=np.array(tool_parallel_axis_local, dtype=np.float64),
        quat_format=quat_format,
    )

    # Project onto the XY plane.
    a = np.array([world_axis[0], world_axis[1], 0.0], dtype=np.float64)
    b = np.array([table_edge_axis_world[0], table_edge_axis_world[1], 0.0], dtype=np.float64)

    if np.linalg.norm(a) < 1e-8 or np.linalg.norm(b) < 1e-8:
        return 90.0

    a = unit(a)
    b = unit(b)

    c = np.clip(np.abs(np.dot(a, b)), -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def cube_corners_xy(cube_pos, cube_size=0.04):
    cube_pos = np.asarray(cube_pos, dtype=np.float64)
    half = float(cube_size) / 2.0
    cx, cy = float(cube_pos[0]), float(cube_pos[1])
    return np.array(
        [
            [cx - half, cy - half],
            [cx - half, cy + half],
            [cx + half, cy - half],
            [cx + half, cy + half],
        ],
        dtype=np.float64,
    )


def pad_midpoint_xy(left_pad, right_pad):
    left_pad = np.asarray(left_pad, dtype=np.float64)
    right_pad = np.asarray(right_pad, dtype=np.float64)
    return (left_pad[:2] + right_pad[:2]) / 2.0


def pad_midpoint_axis_error(left_pad, right_pad, target_xy=(0.0, 0.0)):
    midpoint_xy = pad_midpoint_xy(left_pad, right_pad)
    target_xy = np.asarray(target_xy, dtype=np.float64)
    return np.abs(midpoint_xy - target_xy)


def pad_center_distance(left_pad, right_pad):
    left_pad = np.asarray(left_pad, dtype=np.float64)
    right_pad = np.asarray(right_pad, dtype=np.float64)
    return float(np.linalg.norm(right_pad - left_pad))


def pad_line_parallel_error_deg(left_pad, right_pad):
    left_pad = np.asarray(left_pad, dtype=np.float64)
    right_pad = np.asarray(right_pad, dtype=np.float64)
    line_xy = right_pad[:2] - left_pad[:2]
    if np.linalg.norm(line_xy) < 1e-8:
        return 90.0

    line_xy = unit(line_xy)
    x_axis = np.array([1.0, 0.0], dtype=np.float64)
    y_axis = np.array([0.0, 1.0], dtype=np.float64)
    c_x = np.clip(np.abs(np.dot(line_xy, x_axis)), -1.0, 1.0)
    c_y = np.clip(np.abs(np.dot(line_xy, y_axis)), -1.0, 1.0)
    err_x = float(np.degrees(np.arccos(c_x)))
    err_y = float(np.degrees(np.arccos(c_y)))
    return min(err_x, err_y)


def diameter_disk_cover_margin(left_pad, right_pad, cube_pos, cube_size=0.04):
    left_pad = np.asarray(left_pad, dtype=np.float64)
    right_pad = np.asarray(right_pad, dtype=np.float64)
    midpoint_xy = pad_midpoint_xy(left_pad, right_pad)
    radius = float(np.linalg.norm(right_pad[:2] - left_pad[:2]) / 2.0)
    corners = cube_corners_xy(cube_pos, cube_size=cube_size)
    corner_distances = np.linalg.norm(corners - midpoint_xy[None, :], axis=1)
    max_corner_distance = float(np.max(corner_distances))
    margin = float(radius - max_corner_distance)
    return {
        "midpoint_xy": midpoint_xy,
        "radius": radius,
        "max_corner_distance": max_corner_distance,
        "margin": margin,
        "covers_cube": bool(margin >= 0.0),
    }


def pad_z_axis_error(left_pad, right_pad, target_z):
    left_pad = np.asarray(left_pad, dtype=np.float64)
    right_pad = np.asarray(right_pad, dtype=np.float64)
    target_z = float(target_z)
    z_errors = np.abs(np.array([left_pad[2] - target_z, right_pad[2] - target_z], dtype=np.float64))
    return z_errors


def gap_error_to_cube(pad_inner_gap, cube_size=0.04):
    if pad_inner_gap is None:
        return float("inf")
    return abs(float(pad_inner_gap) - float(cube_size))


def lift_delta(cube_pos, cube_initial_pos):
    return float(cube_pos[2] - cube_initial_pos[2])