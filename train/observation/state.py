from typing import Any

import numpy as np

from env import ResetEnvironment


class LocateStateObservation:
	"""Build 64-dim structured state observation for locate/reaching."""

	component_dims: tuple[int, ...] = (7, 7, 7, 7, 7, 3, 3, 1, 3, 3, 9, 1, 3, 3)

	@property
	def dim(self) -> int:
		return int(sum(self.component_dims))

	def extract(self, env: ResetEnvironment, target_pos: np.ndarray, prev_eef_pos: np.ndarray) -> np.ndarray:
		qpos, qvel, joint_norm, lower_dist, upper_dist = self._arm_joint_state(env)
		cube_pos = env.get_cube_pos()
		contact_flags = self._contact_flags(env)
		gripper_open = self._gripper_open_ratio(env)
		eef_pos = env.get_eef_pos()
		prev_eef_pos = np.asarray(prev_eef_pos, dtype=np.float64)

		R = env.get_eef_rotation_matrix()
		eef_rotmat = R.reshape(-1)
		down_alignment = float(np.clip(float(-R[2, 2]), -1.0, 1.0))
		target_pos = np.asarray(target_pos, dtype=np.float64)
		eef_to_target = target_pos - eef_pos

		state = np.concatenate(
			[
				qpos,
				qvel,
				joint_norm,
				lower_dist,
				upper_dist,
				cube_pos,
				contact_flags,
				np.array([gripper_open], dtype=np.float64),
				eef_pos,
				prev_eef_pos,
				eef_rotmat,
				np.array([down_alignment], dtype=np.float64),
				target_pos,
				eef_to_target,
			],
			axis=0,
		)
		assert len(state) == self.dim, f"State dim mismatch: {len(state)} != {self.dim}"
		return state.astype(np.float32)

	def _arm_joint_state(self, env: ResetEnvironment):
		qpos = []
		qvel = []
		joint_norm = []
		lower_dist = []
		upper_dist = []

		for joint_name in env.robots[0].robot_model.joints:
			joint_id = env.sim.model.joint_name2id(joint_name)
			qpos_addr = int(env.sim.model.jnt_qposadr[joint_id])
			qvel_addr = int(env.sim.model.jnt_dofadr[joint_id])
			qpos_val = float(env.sim.data.qpos[qpos_addr])
			qpos.append(qpos_val)
			qvel.append(float(env.sim.data.qvel[qvel_addr]))

			low, high = env.sim.model.jnt_range[joint_id]
			if np.isfinite(low) and np.isfinite(high) and low < high:
				span = max(float(high - low), 1e-8)
				joint_norm.append(float((qpos_val - low) / span))
				lower_dist.append(float(qpos_val - low))
				upper_dist.append(float(high - qpos_val))
			else:
				joint_norm.append(0.0)
				lower_dist.append(0.0)
				upper_dist.append(0.0)

		return (
			np.asarray(qpos, dtype=np.float64),
			np.asarray(qvel, dtype=np.float64),
			np.asarray(joint_norm, dtype=np.float64),
			np.asarray(lower_dist, dtype=np.float64),
			np.asarray(upper_dist, dtype=np.float64),
		)

	def _gripper_joint_names(self, env: ResetEnvironment):
		robot = env.robots[0]
		gripper = getattr(robot, "gripper", None)
		if gripper is None:
			return []
		if isinstance(gripper, dict):
			names = []
			for g in gripper.values():
				names.extend(list(getattr(g, "joints", [])))
			return names
		return list(getattr(gripper, "joints", []))

	def _gripper_open_ratio(self, env: ResetEnvironment) -> float:
		joint_names = self._gripper_joint_names(env)
		if not joint_names:
			return 0.0

		open_ratios = []
		for joint_name in joint_names:
			try:
				joint_id = env.sim.model.joint_name2id(joint_name)
				qpos_addr = int(env.sim.model.jnt_qposadr[joint_id])
				low, high = env.sim.model.jnt_range[joint_id]
			except Exception:
				continue

			if not (np.isfinite(low) and np.isfinite(high) and low < high):
				continue

			qpos = float(env.sim.data.qpos[qpos_addr])
			max_open_target = high if abs(high) >= abs(low) else low
			span = max(float(high - low), 1e-8)
			open_ratio = 1.0 - abs(qpos - max_open_target) / span
			open_ratios.append(float(np.clip(open_ratio, 0.0, 1.0)))

		if not open_ratios:
			return 0.0
		return float(np.mean(open_ratios))

	def _contact_flags(self, env: ResetEnvironment) -> np.ndarray:
		model = env.sim.model
		data = env.sim.data

		gripper_geom_ids = set()
		cube_geom_ids = set()
		table_geom_ids = set()
		robot_prefixes = ("robot0_", "gripper0_", "fixed_mount0_")

		for geom_id in range(model.ngeom):
			geom_name = model.geom_id2name(geom_id)
			if not geom_name:
				continue
			if geom_name.startswith("cube_"):
				cube_geom_ids.add(int(geom_id))
			if geom_name.startswith("table_") or "table" in geom_name.lower():
				table_geom_ids.add(int(geom_id))
			if "finger1" in geom_name or "finger2" in geom_name or geom_name.endswith("hand_collision"):
				gripper_geom_ids.add(int(geom_id))

		any_external = 0.0
		cube_contact = 0.0
		table_contact = 0.0

		for contact_idx in range(int(data.ncon)):
			contact = data.contact[contact_idx]
			geom1 = int(contact.geom1)
			geom2 = int(contact.geom2)

			if geom1 in gripper_geom_ids:
				other_geom = geom2
			elif geom2 in gripper_geom_ids:
				other_geom = geom1
			else:
				continue

			other_name = model.geom_id2name(other_geom)
			if other_name is None:
				continue
			if not other_name.startswith(robot_prefixes):
				any_external = 1.0
			if other_geom in cube_geom_ids:
				cube_contact = 1.0
			if other_geom in table_geom_ids:
				table_contact = 1.0

		return np.array([any_external, cube_contact, table_contact], dtype=np.float64)


