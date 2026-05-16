from typing import Any, Dict

from train.reward.grasping import GraspingReward, GraspingRewardConfig
from train.reward.lifting import LiftingReward, LiftingRewardConfig
from train.reward.reaching import ReachingReward, ReachingRewardConfig
from train.reward.total_reward import TotalRewardPipeline, TotalRewardPipelineConfig


def validate_reward_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    required_root = {"reaching", "grasping", "lifting", "pipeline"}
    allowed_root = set(required_root)
    root_keys = set(cfg.keys())
    missing_root = sorted(required_root - root_keys)
    extra_root = sorted(root_keys - allowed_root)
    if missing_root:
        raise ValueError(f"Missing sections in reward config: {', '.join(missing_root)}")
    if extra_root:
        raise ValueError(f"Unknown sections in reward config: {', '.join(extra_root)}")

    for section in required_root:
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f"Section '{section}' in reward config must be an object.")

    reaching_required = {
        "k_xy",
        "w_x",
        "w_y",
        "xy_success_tolerance",
    }
    lifting_required = {"target_cube_z", "success_lift_height", "k_z"}
    pipeline_required = {
        "reach_ready_consecutive_steps",
        "grasp_success_consecutive_steps",
        "lift_success_consecutive_steps",
        "reach_total_reward",
        "grasp_total_reward",
        "lift_total_reward",
        "task_success_reward",
    }

    for name, required in [
        ("reaching", reaching_required),
        ("lifting", lifting_required),
        ("pipeline", pipeline_required),
    ]:
        keys = set(cfg[name].keys())
        missing = sorted(required - keys)
        extra = sorted(keys - required)
        if missing:
            raise ValueError(f"Missing keys in reward.{name}: {', '.join(missing)}")
        if extra:
            raise ValueError(f"Unknown keys in reward.{name}: {', '.join(extra)}")

    if set(cfg["grasping"].keys()):
        extra = sorted(cfg["grasping"].keys())
        raise ValueError(f"Section reward.grasping must be empty, found: {', '.join(extra)}")

    return cfg

__all__ = [
    "ReachingReward",
    "ReachingRewardConfig",
    "GraspingReward",
    "GraspingRewardConfig",
    "LiftingReward",
    "LiftingRewardConfig",
    "TotalRewardPipeline",
    "TotalRewardPipelineConfig",
    "validate_reward_config",
]
