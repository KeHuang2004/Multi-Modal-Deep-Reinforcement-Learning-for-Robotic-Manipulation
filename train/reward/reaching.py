from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class ReachingRewardConfig:
	# All fields are intentionally required from reward_config.
	k_xy: float
	w_x: float
	w_y: float
	xy_success_tolerance: float


class ReachingReward:
	Z_TARGET = 0.93
	"""
	Reaching reward for locate stage:
	- reach target [cube_x, cube_y, z_target]

	Reward range: [0, 1].
	- reach_xy in [0, 1]
	"""

	def __init__(self, config: ReachingRewardConfig | None = None):
		if config is None:
			raise ValueError("ReachingRewardConfig must be provided from reward_config.")
		self.cfg = config

	def _raw(self, error: float, k: float) -> float:
		return float(1.0 - np.tanh(k * max(error, 0.0)))

	def evaluate(
		self,
		eef_pos: np.ndarray,
		cube_pos: np.ndarray,
		eef_rotmat: np.ndarray,
	) -> Tuple[float, Dict[str, float | bool]]:
		eef_pos = np.asarray(eef_pos, dtype=np.float64)
		cube_pos = np.asarray(cube_pos, dtype=np.float64)
		target_pos = np.array([cube_pos[0], cube_pos[1], self.Z_TARGET], dtype=np.float64)

		x_error = float(abs(eef_pos[0] - target_pos[0]))
		y_error = float(abs(eef_pos[1] - target_pos[1]))
		z_error = float(abs(eef_pos[2] - target_pos[2]))
		dist_error = float(np.linalg.norm(eef_pos - target_pos))

		r_x = self._raw(x_error, self.cfg.k_xy)
		r_y = self._raw(y_error, self.cfg.k_xy)
		xy_error = float(np.linalg.norm(eef_pos[:2] - target_pos[:2]))
		reward = float(np.clip(self.cfg.w_x * r_x + self.cfg.w_y * r_y, 0.0, 1.0))

		info = {
			"reward_reaching": float(reward),
			"reward_reaching_x": float(r_x),
			"reward_reaching_y": float(r_y),
			"dist_error": float(dist_error),
			"x_error": float(x_error),
			"y_error": float(y_error),
			"xy_error": float(xy_error),
			"z_error": float(z_error),
		}
		return float(reward), info

