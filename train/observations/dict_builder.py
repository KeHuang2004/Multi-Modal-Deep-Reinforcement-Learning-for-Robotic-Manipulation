import numpy as np
from gymnasium import spaces

from train.observations.vision_obs import get_vision_obs
from train.observations.state_obs import get_state_obs
from train.observations.stage_obs import get_stage_obs


def build_multimodal_obs(
    raw_obs,
    cube_pos,
    gripper_contact,
    gripper_open_signal,
    pad_centers,
    stage_idx: int,
    image_key="robot0_eye_in_hand_image",
):
    return {
        "vision": get_vision_obs(raw_obs, image_key=image_key),
        "state": get_state_obs(
            raw_obs,
            cube_pos,
            gripper_contact=gripper_contact,
            gripper_open_signal=gripper_open_signal,
            pad_centers=pad_centers,
        ),
        "stage": get_stage_obs(stage_idx=stage_idx),
    }


def infer_multimodal_observation_space(obs_dict):
    """
    Infer the Gym Dict space automatically from a sample observation.
    """
    spaces_dict = {}

    vision = obs_dict["vision"]
    spaces_dict["vision"] = spaces.Box(
        low=0.0,
        high=1.0,
        shape=vision.shape,
        dtype=np.float32,
    )

    state = obs_dict["state"]
    spaces_dict["state"] = spaces.Box(
        low=-np.inf,
        high=np.inf,
        shape=state.shape,
        dtype=np.float32,
    )

    stage = obs_dict["stage"]
    spaces_dict["stage"] = spaces.Box(
        low=0.0,
        high=1.0,
        shape=stage.shape,
        dtype=np.float32,
    )

    return spaces.Dict(spaces_dict)