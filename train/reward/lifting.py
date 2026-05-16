from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class LiftingRewardConfig:
	# All fields are intentionally required from reward_config.
	target_cube_z: float
	success_lift_height: float
	k_z: float


class LiftingReward:
	"""
	Lifting reward:
	- reward combines gripper closing and lift height
	- success is triggered when lift_height >= success_lift_height
	"""

	def __init__(self, config: LiftingRewardConfig | None = None):
		if config is None:
			raise ValueError("LiftingRewardConfig must be provided from reward_config.")
		self.cfg = config
		self.cube_z_reference: float | None = None

	def reset(self, cube_z_reference: float) -> None:
		self.cube_z_reference = float(cube_z_reference)

	def evaluate(
		self,
		cube_z: float,
		gripper_open_ratio: float,
		cube_z_reference: float | None = None,
	) -> Tuple[float, Dict[str, float | bool]]:
		if cube_z_reference is not None:
			reference = float(cube_z_reference)
			self.cube_z_reference = reference
		elif self.cube_z_reference is not None:
			reference = float(self.cube_z_reference)
		else:
			reference = float(cube_z)

		cube_z = float(cube_z)
		lift_height = float(max(cube_z - reference, 0.0))

		r_close = float(np.clip(1.0 - gripper_open_ratio, 0.0, 1.0))
		r_lift = float(np.tanh(self.cfg.k_z * max(lift_height, 0.0)))
		r_lift = float(np.clip(r_lift, 0.0, 1.0))
		reward = float(np.clip(0.1 * r_close + 0.9 * r_lift, 0.0, 1.0))
		is_success = bool(lift_height >= float(self.cfg.success_lift_height))

		info = {
			"reward_lifting": float(reward),
			"reward_lifting_close": float(r_close),
			"reward_lifting_height": float(r_lift),
			"is_success": bool(is_success),
		}
		return float(reward), info
