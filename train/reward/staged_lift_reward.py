from dataclasses import dataclass

import numpy as np

from train.reward.stage_metrics import (
    diameter_disk_cover_margin,
    downward_error_deg,
    gap_error_to_cube,
    lift_delta,
    pad_line_parallel_error_deg,
    pad_midpoint_axis_error,
    pad_z_axis_error,
)


STAGE_NAMES = (
    "move_xy",
    "move_z",
    "close_gripper",
    "lift",
)


@dataclass
class RewardConfig:
    cube_size: float = 0.04
    target_lift_height: float = 0.1
    cube_center_xy: tuple = (0.0, 0.0)
    xy_tolerance: float = 0.01
    z_tolerance: float = 0.01
    gap_tolerance: float = 0.005
    parallel_tolerance_deg: float = 5.0
    move_xy_position_scale: float = 4.0
    move_xy_progress_scale: float = 20.0
    move_xy_regress_scale: float = 12.0
    move_xy_disk_scale: float = 1.5
    move_xy_disk_progress_scale: float = 8.0
    move_xy_parallel_scale: float = 0.25
    move_xy_step_penalty_scale: float = 0.2
    move_xy_bonus_scale: float = 25.0
    move_z_position_scale: float = 1.0
    move_z_xy_hold_scale: float = 1.0
    move_z_parallel_scale: float = 1.0
    move_z_bonus_scale: float = 1.0
    open_stage_penalty_scale: float = 25.0
    close_stage_penalty_scale: float = 12.0

    # quat / axes convention
    quat_format: str = "xyzw"
    tool_down_axis_local: tuple = (0.0, 0.0, -1.0)


class StagedLiftReward:
    """
    4-stage staged reward

    stage 0: move horizontally above the cube
    stage 1: descend vertically to grasp height
    stage 2: close the gripper
    stage 3: lift
    """

    def __init__(self, config: RewardConfig):
        self.cfg = config
        self.stage = 0
        self._metric_stage = None
        self._prev_xy_err = None
        self._prev_disk_margin = None
        self._prev_parallel_err = None
        self._prev_z_err = None

    @property
    def stage_name(self):
        return STAGE_NAMES[self.stage]

    def reset(self):
        self.stage = 0
        self._metric_stage = None
        self._prev_xy_err = None
        self._prev_disk_margin = None
        self._prev_parallel_err = None
        self._prev_z_err = None

    def compute(self, raw_obs, cube_pos, cube_initial_pos, gripper_state):
        eef_quat = raw_obs["robot0_eef_quat"]

        down_err = downward_error_deg(
            eef_quat,
            tool_down_axis_local=self.cfg.tool_down_axis_local,
            quat_format=self.cfg.quat_format,
        )

        left_pad = gripper_state.get("left_pad")
        right_pad = gripper_state.get("right_pad")
        if left_pad is None or right_pad is None:
            info = {
                "stage": int(self.stage),
                "stage_name": self.stage_name,
                "down_err_deg": float(down_err),
                "lift_delta": float(lift_delta(cube_pos, cube_initial_pos)),
                "success": False,
                "geometry_valid": False,
            }
            return 0.0, info

        target_xy = np.asarray(self.cfg.cube_center_xy, dtype=np.float64)
        midpoint_axis_err = pad_midpoint_axis_error(left_pad, right_pad, target_xy=target_xy)
        xy_err = float(np.max(midpoint_axis_err))
        disk_cover = diameter_disk_cover_margin(left_pad, right_pad, cube_pos, cube_size=self.cfg.cube_size)
        disk_margin = float(disk_cover["margin"])
        disk_covers_cube = bool(disk_cover["covers_cube"])
        parallel_err = float(pad_line_parallel_error_deg(left_pad, right_pad))

        target_z = float(cube_pos[2])
        z_errors = pad_z_axis_error(left_pad, right_pad, target_z=target_z)
        z_err = float(np.max(z_errors))

        pad_center_distance = gripper_state.get("pad_center_distance")
        pad_inner_gap = gripper_state.get("pad_inner_gap")
        gap_err = float(gap_error_to_cube(pad_inner_gap, cube_size=self.cfg.cube_size))
        gripper_open_signal = float(gripper_state.get("open_signal", 0.0))
        gripper_close_signal = float(gripper_state.get("close_signal", 1.0))
        gripper_max_open_error = float(gripper_state.get("max_open_error", 1.0))

        any_contact = bool(gripper_state.get("any_contact", False))
        cube_contact = bool(gripper_state.get("cube_contact", False))
        table_contact = bool(gripper_state.get("table_contact", False))
        current_lift = lift_delta(cube_pos, cube_initial_pos)

        xy_ready = bool(np.all(midpoint_axis_err <= float(self.cfg.xy_tolerance)))
        parallel_ready = bool(parallel_err <= float(self.cfg.parallel_tolerance_deg))
        z_ready = bool(np.all(z_errors <= float(self.cfg.z_tolerance)))
        close_ready = bool(cube_contact and gap_err <= float(self.cfg.gap_tolerance))
        grasp_valid = bool(cube_contact and gap_err <= float(self.cfg.gap_tolerance))

        prev_xy_err = self._prev_xy_err if self._metric_stage == self.stage else None
        prev_disk_margin = self._prev_disk_margin if self._metric_stage == self.stage else None
        prev_parallel_err = self._prev_parallel_err if self._metric_stage == self.stage else None
        prev_z_err = self._prev_z_err if self._metric_stage == self.stage else None

        xy_progress = 0.0 if prev_xy_err is None else float(prev_xy_err - xy_err)
        disk_margin_progress = 0.0 if prev_disk_margin is None else float(disk_margin - prev_disk_margin)
        parallel_progress = 0.0 if prev_parallel_err is None else float(prev_parallel_err - parallel_err)
        z_progress = 0.0 if prev_z_err is None else float(prev_z_err - z_err)

        reward = 0.0

        # ---------------- Stage 0: horizontal motion ----------------
        if self.stage == 0:
            reward += float(self.cfg.move_xy_position_scale) * np.exp(-40.0 * xy_err)
            reward += float(self.cfg.move_xy_progress_scale) * max(0.0, xy_progress)
            reward -= float(self.cfg.move_xy_regress_scale) * max(0.0, -xy_progress)
            reward += float(self.cfg.move_xy_disk_scale) * np.exp(-80.0 * max(0.0, -disk_margin))
            reward += float(self.cfg.move_xy_disk_progress_scale) * max(0.0, disk_margin_progress)
            reward += float(self.cfg.move_xy_parallel_scale) * np.exp(-0.25 * parallel_err) * np.exp(-40.0 * xy_err)
            reward -= float(self.cfg.move_xy_step_penalty_scale)
            reward -= float(self.cfg.open_stage_penalty_scale) * gripper_max_open_error
            if xy_ready and disk_covers_cube and parallel_ready:
                reward += float(self.cfg.move_xy_bonus_scale)
                self.stage = 1

        # ---------------- Stage 1: vertical motion ----------------
        elif self.stage == 1:
            reward += float(self.cfg.move_z_position_scale) * np.exp(-200.0 * z_err)
            reward += float(self.cfg.move_z_xy_hold_scale) * np.exp(-200.0 * xy_err)
            reward += float(self.cfg.move_z_parallel_scale) * np.exp(-0.25 * parallel_err)
            reward -= float(self.cfg.open_stage_penalty_scale) * gripper_max_open_error
            if xy_ready and disk_covers_cube and parallel_ready and z_ready:
                reward += float(self.cfg.move_z_bonus_scale)
                self.stage = 2

        # ---------------- Stage 2: close the gripper ----------------
        elif self.stage == 2:
            reward += 6.0 * np.exp(-120.0 * gap_err)
            reward += 6.0 * float(cube_contact)
            reward -= 4.0 * float(table_contact)
            reward -= float(self.cfg.close_stage_penalty_scale) * gripper_open_signal
            if close_ready:
                reward += 40.0
                self.stage = 3

        # ---------------- Stage 3: Lift ----------------
        elif self.stage == 3:
            progress = np.clip(current_lift / self.cfg.target_lift_height, 0.0, 1.0) if grasp_valid else 0.0
            reward += 20.0 * progress
            reward += 4.0 * float(grasp_valid)
            reward -= 4.0 * float(table_contact)
            reward -= float(self.cfg.close_stage_penalty_scale) * gripper_open_signal
            if grasp_valid and current_lift >= self.cfg.target_lift_height:
                reward += 200.0

        success = bool(grasp_valid and current_lift >= self.cfg.target_lift_height)

        info = {
            "stage": int(self.stage),
            "stage_name": self.stage_name,
            "down_err_deg": float(down_err),
            "xy_err": float(xy_err),
            "z_err": float(z_err),
            "xy_progress": float(xy_progress),
            "disk_margin_progress": float(disk_margin_progress),
            "parallel_progress": float(parallel_progress),
            "z_progress": float(z_progress),
            "pad_midpoint_axis_error": np.asarray(midpoint_axis_err, dtype=np.float32),
            "disk_margin": float(disk_margin),
            "disk_covers_cube": bool(disk_covers_cube),
            "parallel_err_deg": float(parallel_err),
            "pad_z_errors": np.asarray(z_errors, dtype=np.float32),
            "pad_center_distance": None if pad_center_distance is None else float(pad_center_distance),
            "pad_inner_gap": None if pad_inner_gap is None else float(pad_inner_gap),
            "gap_err": float(gap_err),
            "gripper_open_signal": float(gripper_open_signal),
            "gripper_close_signal": float(gripper_close_signal),
            "gripper_max_open_error": float(gripper_max_open_error),
            "any_contact": bool(any_contact),
            "cube_contact": bool(cube_contact),
            "table_contact": bool(table_contact),
            "xy_ready": bool(xy_ready),
            "z_ready": bool(z_ready),
            "close_ready": bool(close_ready),
            "grasp_valid": bool(grasp_valid),
            "lift_delta": float(current_lift),
            "geometry_valid": True,
            "success": success,
        }

        self._metric_stage = self.stage
        self._prev_xy_err = float(xy_err)
        self._prev_disk_margin = float(disk_margin)
        self._prev_parallel_err = float(parallel_err)
        self._prev_z_err = float(z_err)

        return float(reward), info