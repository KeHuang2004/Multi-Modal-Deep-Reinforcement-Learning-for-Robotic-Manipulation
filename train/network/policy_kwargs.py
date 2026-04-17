from train.network.multimodal_extractor import MultiModalExtractor


def get_policy_kwargs():
    return dict(
        features_extractor_class=MultiModalExtractor,
        features_extractor_kwargs=dict(features_dim=256),
        net_arch=dict(pi=[256, 128], vf=[256, 128]),
        normalize_images=False,  # Images are already manually normalized by dividing by 255.
    )