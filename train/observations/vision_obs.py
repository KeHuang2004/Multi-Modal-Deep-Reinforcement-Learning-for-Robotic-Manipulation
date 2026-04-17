import numpy as np


def get_vision_obs(raw_obs, image_key="robot0_eye_in_hand_image"):
    """
    Return a CHW float32 image in the range [0, 1].
    """
    img = raw_obs[image_key]
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
    return img