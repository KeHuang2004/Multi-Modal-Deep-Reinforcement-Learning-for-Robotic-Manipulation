import numpy as np


def _pad_center_vector(pad_centers, key: str) -> np.ndarray:
    if pad_centers is None:
        return np.zeros(3, dtype=np.float32)

    value = pad_centers.get(key)
    if value is None:
        return np.zeros(3, dtype=np.float32)

    return np.asarray(value, dtype=np.float32)


def get_state_obs(raw_obs, cube_pos, gripper_contact: float, gripper_open_signal: float, pad_centers):
    """
    Low-dimensional state modality:
    - robot joint positions
    - robot joint velocities
    - cube world position
    - binary signal for whether the gripper is touching an external object
    - normalized signal for whether the gripper is close to fully open
    - world coordinates of the left and right pad centers
    """
    parts = [
        raw_obs["robot0_joint_pos"],
        raw_obs["robot0_joint_vel"],
        np.asarray(cube_pos, dtype=np.float32),
        np.array([float(gripper_contact)], dtype=np.float32),
        np.array([float(gripper_open_signal)], dtype=np.float32),
        _pad_center_vector(pad_centers, "left_pad"),
        _pad_center_vector(pad_centers, "right_pad"),
    ]
    return np.concatenate(parts, axis=0).astype(np.float32)