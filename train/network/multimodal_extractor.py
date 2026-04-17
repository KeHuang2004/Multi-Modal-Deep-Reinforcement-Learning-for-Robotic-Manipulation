import gymnasium as gym
import torch
import torch.nn as nn

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class MultiModalExtractor(BaseFeaturesExtractor):
    """
    vision -> CNN
    state  -> MLP
    stage  -> MLP
    fused at the end
    """

    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 256):
        super().__init__(observation_space, features_dim)

        vision_shape = observation_space["vision"].shape
        state_dim = observation_space["state"].shape[0]
        stage_dim = observation_space["stage"].shape[0]

        c, h, w = vision_shape

        self.vision_net = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            n_flatten = self.vision_net(torch.zeros(1, c, h, w)).shape[1]

        self.vision_head = nn.Sequential(
            nn.Linear(n_flatten, 128),
            nn.ReLU(),
        )

        self.state_net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )

        self.stage_net = nn.Sequential(
            nn.Linear(stage_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(128 + 64 + 16, 256),
            nn.ReLU(),
            nn.Linear(256, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        vision_feat = self.vision_head(self.vision_net(observations["vision"]))
        state_feat = self.state_net(observations["state"])
        stage_feat = self.stage_net(observations["stage"])

        fused = torch.cat([vision_feat, state_feat, stage_feat], dim=1)
        return self.fusion(fused)