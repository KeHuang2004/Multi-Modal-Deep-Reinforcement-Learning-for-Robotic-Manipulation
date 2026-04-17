import numpy as np

from train.reward.staged_lift_reward import STAGE_NAMES


def stage_one_hot(stage_idx: int, num_stages: int | None = None) -> np.ndarray:
    if num_stages is None:
        num_stages = len(STAGE_NAMES)
    v = np.zeros(num_stages, dtype=np.float32)
    stage_idx = int(np.clip(stage_idx, 0, num_stages - 1))
    v[stage_idx] = 1.0
    return v


def get_stage_obs(stage_idx: int, num_stages: int | None = None) -> np.ndarray:
    return stage_one_hot(stage_idx, num_stages=num_stages)