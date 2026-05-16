from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class GraspingRewardConfig:
    # Intentionally empty: grasping stage is binary contact reward only.
    pass


class GraspingReward:
    """
    Grasp-stage reward:
    - reward = 1.0 when both-finger contact is achieved
    - reward = 0.0 otherwise
    """

    def __init__(self, config: GraspingRewardConfig | None = None):
        self.cfg = config if config is not None else GraspingRewardConfig()

    def evaluate(
        self,
        eef_pos: np.ndarray,
        cube_pos: np.ndarray,
        eef_rotmat: np.ndarray,
        gripper_open_ratio: float,
        both_fingers_contact_cube: bool,
        single_finger_contact_cube: bool = False,
    ) -> Tuple[float, Dict[str, float | bool]]:
        eef_pos = np.asarray(eef_pos, dtype=np.float64).reshape(-1)
        cube_pos = np.asarray(cube_pos, dtype=np.float64).reshape(-1)

        x_error = float(abs(eef_pos[0] - cube_pos[0]))
        y_error = float(abs(eef_pos[1] - cube_pos[1]))
        xy_error = float(np.linalg.norm(eef_pos[:2] - cube_pos[:2]))
        eef_z = float(eef_pos[2])

        reward = 1.0 if both_fingers_contact_cube else 0.0
        is_success = bool(both_fingers_contact_cube)

        _ = x_error
        _ = y_error
        _ = xy_error
        _ = eef_z
        _ = gripper_open_ratio
        _ = single_finger_contact_cube
        info = {
            "reward_grasping": float(reward),
            "reward_grasping_close": float("nan"),
            "reward_grasping_contact": float(reward),
            "is_success": bool(is_success),
        }
        return float(reward), info
