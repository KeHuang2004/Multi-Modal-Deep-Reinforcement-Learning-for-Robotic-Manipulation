from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from train.reward.grasping import GraspingReward, GraspingRewardConfig
from train.reward.lifting import LiftingReward, LiftingRewardConfig
from train.reward.reaching import ReachingReward, ReachingRewardConfig


@dataclass
class TotalRewardPipelineConfig:
    # All fields are intentionally required from reward_config.
    reaching: ReachingRewardConfig
    grasping: GraspingRewardConfig
    lifting: LiftingRewardConfig
    reach_ready_consecutive_steps: int
    grasp_success_consecutive_steps: int
    lift_success_consecutive_steps: int
    reach_total_reward: float
    grasp_total_reward: float
    lift_total_reward: float
    task_success_reward: float


class TotalRewardPipeline:
    """
    Three-stage reward pipeline:

    Stage 0 (reaching):
        reward = reach_total_reward * reaching_reward
        where reaching_reward in [0, 1]

    Stage 1 (grasping):
        reward = reach_total_reward + grasp_total_reward * grasping_reward

    Stage 2 (lifting):
        reward = reach_total_reward + grasp_total_reward + lift_total_reward * lifting_reward

    Task success:
        reward = task_success_reward
    """

    STAGE_REACHING = 0
    STAGE_GRASPING = 1
    STAGE_LIFTING = 2
    REACH_Z_MAX = 0.93

    def __init__(self, config: TotalRewardPipelineConfig | None = None):
        if config is None:
            raise ValueError("TotalRewardPipelineConfig must be provided from reward_config.")
        self.cfg = config

        self.reaching_reward = ReachingReward(self.cfg.reaching)
        self.grasping_reward = GraspingReward(self.cfg.grasping)
        self.lifting_reward = LiftingReward(self.cfg.lifting)

        self.stage: int = self.STAGE_REACHING
        self._reach_ready_count: int = 0
        self._grasp_success_count: int = 0
        self._lift_success_count: int = 0
        self.last_is_success: bool = False

    @staticmethod
    def stage_name(stage: int) -> str:
        if stage == TotalRewardPipeline.STAGE_REACHING:
            return "reaching"
        if stage == TotalRewardPipeline.STAGE_GRASPING:
            return "grasping"
        if stage == TotalRewardPipeline.STAGE_LIFTING:
            return "lifting"
        return f"unknown({stage})"

    def reset(self, cube_pos: np.ndarray) -> None:
        cube_pos = np.asarray(cube_pos, dtype=np.float64).reshape(-1)
        self.stage = self.STAGE_REACHING
        self._reach_ready_count = 0
        self._grasp_success_count = 0
        self._lift_success_count = 0
        self.last_is_success = False
        self.lifting_reward.reset(float(cube_pos[2]))

    def _reach_ready(self, eef_pos: np.ndarray, cube_pos: np.ndarray) -> bool:
        eef_pos = np.asarray(eef_pos, dtype=np.float64).reshape(-1)
        cube_pos = np.asarray(cube_pos, dtype=np.float64).reshape(-1)

        xy_error = float(np.linalg.norm(eef_pos[:2] - cube_pos[:2]))
        eef_z = float(eef_pos[2])

        return bool(
            xy_error <= float(self.cfg.reaching.xy_success_tolerance)
            and eef_z <= float(self.REACH_Z_MAX)
        )

    def evaluate(
        self,
        eef_pos: np.ndarray,
        cube_pos: np.ndarray,
        eef_rotmat: np.ndarray,
        gripper_open_ratio: float,
        both_fingers_contact_cube: bool,
        single_finger_contact_cube: bool = False,
    ) -> Tuple[float, Dict[str, float | bool | int | str]]:
        cube_pos = np.asarray(cube_pos, dtype=np.float64).reshape(-1)

        reaching_reward, reaching_info = self.reaching_reward.evaluate(
            eef_pos=eef_pos,
            cube_pos=cube_pos,
            eef_rotmat=eef_rotmat,
        )

        grasping_reward, grasping_info = self.grasping_reward.evaluate(
            eef_pos=eef_pos,
            cube_pos=cube_pos,
            eef_rotmat=eef_rotmat,
            gripper_open_ratio=gripper_open_ratio,
            both_fingers_contact_cube=both_fingers_contact_cube,
            single_finger_contact_cube=single_finger_contact_cube,
        )

        reach_ready = self._reach_ready(eef_pos=eef_pos, cube_pos=cube_pos)

        lifting_reward, lifting_info = self.lifting_reward.evaluate(
            cube_z=float(cube_pos[2]),
            gripper_open_ratio=gripper_open_ratio,
        )
        grasp_success = bool(grasping_info.get("is_success", False))
        lift_success = bool(lifting_info.get("is_success", False))

        reach_max = float(self.cfg.reach_total_reward)
        reach_cap = 1.0
        reach_fixed = float(reach_max * reach_cap)
        grasp_max = float(self.cfg.grasp_total_reward)
        lift_max = float(self.cfg.lift_total_reward)

        if self.stage == self.STAGE_REACHING:
            if bool(reach_ready):
                self._reach_ready_count += 1
            else:
                self._reach_ready_count = 0

            if self._reach_ready_count >= int(self.cfg.reach_ready_consecutive_steps):
                self.stage = self.STAGE_GRASPING
                self._reach_ready_count = 0
                self._grasp_success_count = 0
                self._lift_success_count = 0
                # Enter-grasp step: reaching contribution becomes fixed reach_total_reward.
                total_reward = float(reach_fixed + grasp_max * grasping_reward)
            else:
                total_reward = float(reach_max * reaching_reward)

        elif self.stage == self.STAGE_GRASPING:
            if grasp_success:
                self._grasp_success_count += 1
            else:
                self._grasp_success_count = 0

            if self._grasp_success_count >= int(self.cfg.grasp_success_consecutive_steps):
                self.stage = self.STAGE_LIFTING
                self._grasp_success_count = 0
                self._lift_success_count = 0
                self.lifting_reward.reset(float(cube_pos[2]))
                # Enter-lift step: reach+grasp become fixed by their stage maxima.
                total_reward = float(reach_fixed + grasp_max + lift_max * lifting_reward)
            else:
                total_reward = float(reach_fixed + grasp_max * grasping_reward)

        else:
            total_reward = float(reach_fixed + grasp_max + lift_max * lifting_reward)
            if lift_success:
                self._lift_success_count += 1
            else:
                self._lift_success_count = 0

            if self._lift_success_count >= int(self.cfg.lift_success_consecutive_steps):
                total_reward = float(self.cfg.task_success_reward)
                self.last_is_success = True
            else:
                self.last_is_success = False

        if self.stage != self.STAGE_LIFTING:
            self.last_is_success = False

        stage_after = int(self.stage)
        reaching_raw = float(reaching_info.get("reward_reaching", reaching_reward))
        grasping_raw = float(grasping_info.get("reward_grasping", grasping_reward))
        lifting_raw = float(lifting_info.get("reward_lifting", lifting_reward))

        nan = float("nan")
        if stage_after == self.STAGE_REACHING:
            reaching_log = reaching_raw
            grasping_log = nan
            lifting_log = nan
        elif stage_after == self.STAGE_GRASPING:
            reaching_log = reach_cap
            grasping_log = grasping_raw
            lifting_log = nan
        else:
            reaching_log = reach_cap
            grasping_log = 1.0
            lifting_log = lifting_raw

        if stage_after == self.STAGE_REACHING:
            reach_x = float(reaching_info.get("reward_reaching_x", 0.0))
            reach_y = float(reaching_info.get("reward_reaching_y", 0.0))
        else:
            reach_x = nan
            reach_y = nan

        info: Dict[str, float | bool | int | str] = {
            "reward_reaching": reaching_log,
            "reward_reaching_x": reach_x,
            "reward_reaching_y": reach_y,
            "reward_grasping": grasping_log,
            "reward_lifting": lifting_log,
            "total_reward": float(total_reward),
            "pipeline_stage": stage_after,
            "pipeline_stage_name": self.stage_name(stage_after),
            "is_success": bool(self.last_is_success),
        }
        return float(total_reward), info
