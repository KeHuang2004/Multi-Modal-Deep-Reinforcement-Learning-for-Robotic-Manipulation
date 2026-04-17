import numpy as np
import gymnasium as gym
from gymnasium import spaces

from train.observations import (
    build_multimodal_obs,
    infer_multimodal_observation_space,
)
from train.reward.stage_metrics import quat_to_rotmat
from train.reward import StagedLiftReward
from train.reward.staged_lift_reward import STAGE_NAMES


class MultiModalLiftTrainEnv(gym.Env):
    """
    Wrap env.CustomEnvironment as an SB3 / Gymnasium training environment.

    Responsibilities:
    - Keep a stable reset interface.
    - Convert raw robosuite observations into a multimodal Dict observation.
    - Replace the base reward with a staged reward function.
    """

    metadata = {"render_modes": ["human"], "render_fps": 20}

    HORIZONTAL_STAGE = 0
    VERTICAL_STAGE = 1
    CLOSE_STAGE = 2
    LIFT_STAGE = 3

    def __init__(
        self,
        base_env,
        rewarder: StagedLiftReward,
        image_key: str = "robot0_eye_in_hand_image",
    ):
        super().__init__()
        self.base_env = base_env
        self.rewarder = rewarder
        self.image_key = image_key
        self._last_raw_obs = None
        self._last_gripper_state = None
        self._fixed_eef_quat = None
        self._controller_target_eef_pos = None
        self._episode_initial_eef_pos = None
        self._episode_initial_cube_pos = None
        self._episode_initial_pad_centers = None
        self._horizontal_stage_pad_midpoint_z = None
        self._workspace_margin = float(getattr(self.base_env.panda_obj, "eef_xy_workspace_margin", 0.0))
        self._table_top_z = float(self.base_env.table_obj.table_offset[2])
        self._controller_linear_limit, self._controller_rotation_limit = self._get_controller_delta_limits()
        self._orientation_hold_gain = 1.5
        self._horizontal_z_hold_gain = 4.0
        self._z_floor_margin = 1e-3

        table_center_xy = np.asarray(self.base_env.table_obj.table_offset[:2], dtype=np.float32)
        table_half_xy = np.array(
            [self.base_env.table_obj.length / 2.0, self.base_env.table_obj.width / 2.0],
            dtype=np.float32,
        )
        workspace_half_xy = np.maximum(table_half_xy - self._workspace_margin, 1e-4)
        self._workspace_xy_low = table_center_xy - workspace_half_xy
        self._workspace_xy_high = table_center_xy + workspace_half_xy

        low, high = self.base_env.action_spec
        self.action_space = spaces.Box(
            low=np.asarray(low, dtype=np.float32),
            high=np.asarray(high, dtype=np.float32),
            dtype=np.float32,
        )

        # Infer observation_space from a single reset sample.
        raw_obs = self.base_env.reset()
        self.rewarder.reset()
        self._cube_initial_pos = self.base_env.get_cube_pos().copy()
        cube_pos = self.base_env.get_cube_pos().copy()
        gripper_state = self.base_env.get_gripper_state()
        gripper_contact = gripper_state.get("contact_signal", self.base_env.get_gripper_contact_signal())
        gripper_open_signal = gripper_state.get("open_signal", 0.0)
        pad_centers = {
            "left_pad": gripper_state.get("left_pad"),
            "right_pad": gripper_state.get("right_pad"),
        }

        mm_obs = build_multimodal_obs(
            raw_obs=raw_obs,
            cube_pos=cube_pos,
            gripper_contact=gripper_contact,
            gripper_open_signal=gripper_open_signal,
            pad_centers=pad_centers,
            stage_idx=self.rewarder.stage,
            image_key=self.image_key,
        )
        self.observation_space = infer_multimodal_observation_space(mm_obs)

    def _get_controller_delta_limits(self):
        controller_cfg = getattr(self.base_env.panda_obj, "controller_configs", {}) or {}
        right_arm_cfg = (
            controller_cfg.get("body_parts", {})
            .get("arms", {})
            .get("right", {})
        )
        output_max = right_arm_cfg.get("output_max", [0.03, 0.03, 0.03, 0.20, 0.20, 0.20])
        linear_limit = np.asarray(output_max[:3], dtype=np.float32)
        rotation_limit = np.asarray(output_max[3:6], dtype=np.float32)
        return linear_limit, rotation_limit

    def _copy_pad_centers(self, pad_centers):
        if pad_centers is None:
            return {
                "left_pad": None,
                "right_pad": None,
            }
        return {
            "left_pad": None if pad_centers.get("left_pad") is None else np.asarray(pad_centers.get("left_pad"), dtype=np.float32).copy(),
            "right_pad": None if pad_centers.get("right_pad") is None else np.asarray(pad_centers.get("right_pad"), dtype=np.float32).copy(),
        }

    def _pad_midpoint_z(self, gripper_state):
        if gripper_state is None:
            return None

        midpoint = gripper_state.get("midpoint")
        if midpoint is not None:
            midpoint = np.asarray(midpoint, dtype=np.float32)
            if midpoint.shape[0] >= 3:
                return float(midpoint[2])

        left_pad = gripper_state.get("left_pad")
        right_pad = gripper_state.get("right_pad")
        if left_pad is None or right_pad is None:
            return None

        left_pad = np.asarray(left_pad, dtype=np.float32)
        right_pad = np.asarray(right_pad, dtype=np.float32)
        return float((left_pad[2] + right_pad[2]) / 2.0)

    def _update_constraint_state(self, raw_obs):
        self._last_raw_obs = raw_obs
        self._last_gripper_state = self.base_env.get_gripper_state()
        if self._fixed_eef_quat is None:
            self._fixed_eef_quat = raw_obs["robot0_eef_quat"].astype(np.float32).copy()
        if self._controller_target_eef_pos is None:
            self._controller_target_eef_pos = raw_obs["robot0_eef_pos"].astype(np.float32).copy()

    def _workspace_clamp_target(self, candidate_pos, current_eef_pos, gripper_state):
        target = np.asarray(candidate_pos, dtype=np.float32).copy()
        left_pad = gripper_state.get("left_pad") if gripper_state is not None else None
        right_pad = gripper_state.get("right_pad") if gripper_state is not None else None

        if left_pad is None or right_pad is None:
            target[0] = np.clip(target[0], self._workspace_xy_low[0], self._workspace_xy_high[0])
            target[1] = np.clip(target[1], self._workspace_xy_low[1], self._workspace_xy_high[1])
            target[2] = max(float(target[2]), self._table_top_z + self._z_floor_margin)
            return target

        pads = np.stack(
            [
                np.asarray(left_pad, dtype=np.float32),
                np.asarray(right_pad, dtype=np.float32),
            ],
            axis=0,
        )
        offsets = pads - np.asarray(current_eef_pos, dtype=np.float32)[None, :]

        x_low = self._workspace_xy_low[0] - float(np.min(offsets[:, 0]))
        x_high = self._workspace_xy_high[0] - float(np.max(offsets[:, 0]))
        y_low = self._workspace_xy_low[1] - float(np.min(offsets[:, 1]))
        y_high = self._workspace_xy_high[1] - float(np.max(offsets[:, 1]))
        z_low = float(self._table_top_z + self._z_floor_margin - np.min(offsets[:, 2]))

        target[0] = np.clip(target[0], x_low, x_high)
        target[1] = np.clip(target[1], y_low, y_high)
        target[2] = max(float(target[2]), z_low)
        return target

    def _orientation_error_vec(self, target_quat, current_quat):
        target_rotmat = quat_to_rotmat(target_quat, quat_format="xyzw")
        current_rotmat = quat_to_rotmat(current_quat, quat_format="xyzw")
        return 0.5 * (
            np.cross(current_rotmat[:, 0], target_rotmat[:, 0])
            + np.cross(current_rotmat[:, 1], target_rotmat[:, 1])
            + np.cross(current_rotmat[:, 2], target_rotmat[:, 2])
        )

    def _build_constrained_action(self, policy_action):
        current_stage = int(self.rewarder.stage)
        policy_action = np.asarray(policy_action, dtype=np.float32)
        constrained_action = np.zeros(self.action_space.shape, dtype=np.float32)

        current_eef_pos = self._last_raw_obs["robot0_eef_pos"].astype(np.float32)
        current_gripper_state = self._last_gripper_state or self.base_env.get_gripper_state()
        candidate_target = self._controller_target_eef_pos.copy()

        if current_stage == self.HORIZONTAL_STAGE and policy_action.shape[0] >= 2:
            candidate_target[0] += policy_action[0] * self._controller_linear_limit[0]
            candidate_target[1] += policy_action[1] * self._controller_linear_limit[1]
            current_pad_midpoint_z = self._pad_midpoint_z(current_gripper_state)
            if (
                self._horizontal_stage_pad_midpoint_z is not None
                and current_pad_midpoint_z is not None
            ):
                candidate_target[2] = current_eef_pos[2] + (
                    self._horizontal_stage_pad_midpoint_z - current_pad_midpoint_z
                )
        elif current_stage == self.VERTICAL_STAGE and policy_action.shape[0] >= 3:
            candidate_target[2] += policy_action[2] * self._controller_linear_limit[2]
        elif current_stage == self.LIFT_STAGE and policy_action.shape[0] >= 3:
            candidate_target[2] += max(float(policy_action[2]), 0.0) * self._controller_linear_limit[2]

        clamped_target = self._workspace_clamp_target(candidate_target, current_eef_pos, current_gripper_state)
        self._controller_target_eef_pos = clamped_target.copy()
        position_delta = clamped_target - current_eef_pos
        constrained_action[:3] = np.clip(
            position_delta / np.maximum(self._controller_linear_limit, 1e-6),
            -1.0,
            1.0,
        )

        if current_stage == self.HORIZONTAL_STAGE:
            current_pad_midpoint_z = self._pad_midpoint_z(current_gripper_state)
            if (
                self._horizontal_stage_pad_midpoint_z is not None
                and current_pad_midpoint_z is not None
            ):
                pad_z_error = self._horizontal_stage_pad_midpoint_z - current_pad_midpoint_z
                constrained_action[2] = np.clip(
                    self._horizontal_z_hold_gain * pad_z_error / max(float(self._controller_linear_limit[2]), 1e-6),
                    -1.0,
                    1.0,
                )
                self._controller_target_eef_pos[2] = float(
                    current_eef_pos[2] + constrained_action[2] * self._controller_linear_limit[2]
                )
                clamped_target[2] = self._controller_target_eef_pos[2]

        if constrained_action.shape[0] >= 6:
            orientation_error = self._orientation_error_vec(
                target_quat=self._fixed_eef_quat,
                current_quat=self._last_raw_obs["robot0_eef_quat"],
            )
            constrained_action[3:6] = np.clip(
                self._orientation_hold_gain * orientation_error / np.maximum(self._controller_rotation_limit, 1e-6),
                -1.0,
                1.0,
            )

        if constrained_action.shape[0] >= 7:
            if current_stage in (self.HORIZONTAL_STAGE, self.VERTICAL_STAGE):
                constrained_action[6] = -1.0
            else:
                constrained_action[6] = 1.0

        return constrained_action, current_stage, clamped_target

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)

        raw_obs = self.base_env.reset()
        self.rewarder.reset()
        self._cube_initial_pos = self.base_env.get_cube_pos().copy()
        self._fixed_eef_quat = raw_obs["robot0_eef_quat"].astype(np.float32).copy()
        self._controller_target_eef_pos = raw_obs["robot0_eef_pos"].astype(np.float32).copy()
        self._episode_initial_eef_pos = raw_obs["robot0_eef_pos"].astype(np.float32).copy()
        self._update_constraint_state(raw_obs)

        cube_pos = self.base_env.get_cube_pos().copy()
        gripper_state = self.base_env.get_gripper_state()
        gripper_contact = gripper_state.get("contact_signal", self.base_env.get_gripper_contact_signal())
        gripper_open_signal = gripper_state.get("open_signal", 0.0)
        pad_centers = {
            "left_pad": gripper_state.get("left_pad"),
            "right_pad": gripper_state.get("right_pad"),
        }
        self._horizontal_stage_pad_midpoint_z = self._pad_midpoint_z(gripper_state)
        self._episode_initial_cube_pos = np.asarray(cube_pos, dtype=np.float32).copy()
        self._episode_initial_pad_centers = self._copy_pad_centers(pad_centers)
        obs = build_multimodal_obs(
            raw_obs=raw_obs,
            cube_pos=cube_pos,
            gripper_contact=gripper_contact,
            gripper_open_signal=gripper_open_signal,
            pad_centers=pad_centers,
            stage_idx=self.rewarder.stage,
            image_key=self.image_key,
        )

        info = {
            "stage": int(self.rewarder.stage),
            "stage_name": self.rewarder.stage_name,
            "lift_delta": 0.0,
            "cube_pos": np.asarray(cube_pos, dtype=np.float32).copy(),
            "pad_centers": self._copy_pad_centers(pad_centers),
            "episode_initial_cube_pos": None if self._episode_initial_cube_pos is None else self._episode_initial_cube_pos.copy(),
            "episode_initial_pad_centers": self._copy_pad_centers(self._episode_initial_pad_centers),
        }
        return obs, info

    def step(self, action):
        constrained_action, current_stage, clamped_target = self._build_constrained_action(action)

        raw_obs, _, done, info = self.base_env.step(constrained_action)
        self._update_constraint_state(raw_obs)

        cube_pos = self.base_env.get_cube_pos().copy()
        gripper_state = self.base_env.get_gripper_state()
        reward, reward_info = self.rewarder.compute(
            raw_obs=raw_obs,
            cube_pos=cube_pos,
            cube_initial_pos=self._cube_initial_pos,
            gripper_state=gripper_state,
        )

        if int(self.rewarder.stage) != current_stage:
            self._controller_target_eef_pos = raw_obs["robot0_eef_pos"].astype(np.float32).copy()

        gripper_contact = gripper_state.get("contact_signal", self.base_env.get_gripper_contact_signal())
        pad_centers = {
            "left_pad": gripper_state.get("left_pad"),
            "right_pad": gripper_state.get("right_pad"),
        }
        obs = build_multimodal_obs(
            raw_obs=raw_obs,
            cube_pos=cube_pos,
            gripper_contact=gripper_contact,
            gripper_open_signal=gripper_state.get("open_signal", 0.0),
            pad_centers=pad_centers,
            stage_idx=self.rewarder.stage,
            image_key=self.image_key,
        )

        terminated = bool(reward_info["success"])
        truncated = bool(done and not terminated)

        info = dict(info)
        info.update(reward_info)
        info["reward_stage"] = int(current_stage)
        info["reward_stage_name"] = STAGE_NAMES[int(current_stage)]
        info["controller_stage"] = current_stage
        info["controller_action"] = constrained_action.copy()
        info["controller_target_eef_pos"] = clamped_target.copy()
        info["gripper_contact"] = float(gripper_contact)
        info["gripper_open_signal"] = float(gripper_state.get("open_signal", 0.0))
        info["gripper_close_signal"] = float(gripper_state.get("close_signal", 1.0))
        info["gripper_max_open_error"] = float(gripper_state.get("max_open_error", 1.0))
        info["pad_inner_gap"] = gripper_state.get("pad_inner_gap")
        info["pad_center_distance"] = gripper_state.get("pad_center_distance")
        info["pad_midpoint_z"] = self._pad_midpoint_z(gripper_state)
        info["horizontal_stage_pad_midpoint_z"] = self._horizontal_stage_pad_midpoint_z
        if info["pad_midpoint_z"] is None or self._horizontal_stage_pad_midpoint_z is None:
            info["pad_midpoint_z_error"] = None
        else:
            info["pad_midpoint_z_error"] = float(info["pad_midpoint_z"] - self._horizontal_stage_pad_midpoint_z)
        info["cube_pos"] = np.asarray(cube_pos, dtype=np.float32).copy()
        info["pad_centers"] = self._copy_pad_centers(pad_centers)
        info["episode_initial_cube_pos"] = None if self._episode_initial_cube_pos is None else self._episode_initial_cube_pos.copy()
        info["episode_initial_pad_centers"] = self._copy_pad_centers(self._episode_initial_pad_centers)

        return obs, reward, terminated, truncated, info

    def get_logging_snapshot(self):
        snapshot = {
            "stage": int(self.rewarder.stage),
            "stage_name": self.rewarder.stage_name,
            "episode_initial_cube_pos": None,
            "episode_initial_pad_centers": None,
            "cube_pos": None,
            "pad_centers": None,
        }
        if self._episode_initial_cube_pos is not None:
            snapshot["episode_initial_cube_pos"] = self._episode_initial_cube_pos.copy()
        if self._episode_initial_pad_centers is not None:
            snapshot["episode_initial_pad_centers"] = self._copy_pad_centers(self._episode_initial_pad_centers)
        if self._last_gripper_state is not None:
            snapshot["cube_pos"] = self.base_env.get_cube_pos().astype(np.float32).copy()
            snapshot["pad_centers"] = self._copy_pad_centers(
                {
                    "left_pad": self._last_gripper_state.get("left_pad"),
                    "right_pad": self._last_gripper_state.get("right_pad"),
                }
            )
        return snapshot

    def render(self):
        return self.base_env.render()

    def close(self):
        return self.base_env.close()