import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from train.network.mlp_state import StateMLP


class VisionCNN(nn.Module):
	"""4x128x128 RGBD encoder -> 256-dim vision feature."""

	def __init__(self, in_channels: int = 4, out_dim: int = 256):
		super().__init__()
		self.conv = nn.Sequential(
			nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
			nn.ReLU(),
			nn.Conv2d(32, 64, kernel_size=4, stride=2),
			nn.ReLU(),
			nn.Conv2d(64, 64, kernel_size=3, stride=2),
			nn.ReLU(),
			nn.Conv2d(64, 128, kernel_size=3, stride=2),
			nn.ReLU(),
		)
		self.fc = nn.Sequential(
			nn.Flatten(),
			nn.Linear(128 * 2 * 2, out_dim),
			nn.ReLU(),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.fc(self.conv(x))


class LateFusionMLP(nn.Module):
	"""Fuse state(128) + vision(256) -> fused(256)."""

	def __init__(self, in_dim: int = 384, out_dim: int = 256):
		super().__init__()
		self.model = nn.Sequential(
			nn.Linear(in_dim, 256),
			nn.LayerNorm(256),
			nn.ReLU(),
			nn.Linear(256, out_dim),
			nn.ReLU(),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.model(x)


class LocateMultimodalFeatureExtractor(BaseFeaturesExtractor):
	"""SB3 multimodal extractor for dict observation with state + vision."""

	def __init__(
		self,
		observation_space: gym.spaces.Dict,
		state_dim: int = 128,
		vision_dim: int = 256,
		fused_dim: int = 256,
	):
		if not isinstance(observation_space, gym.spaces.Dict):
			raise ValueError("LocateMultimodalFeatureExtractor expects Dict observation space.")
		if "state" not in observation_space.spaces or "vision" not in observation_space.spaces:
			raise ValueError("Dict observation must contain keys: 'state' and 'vision'.")

		super().__init__(observation_space, features_dim=fused_dim)

		state_space = observation_space.spaces["state"]
		if not isinstance(state_space, gym.spaces.Box):
			raise ValueError("'state' observation must be gym.spaces.Box.")
		state_in_dim = int(state_space.shape[0])

		self.state_encoder = StateMLP(in_dim=state_in_dim, out_dim=state_dim)
		self.vision_encoder = VisionCNN(in_channels=4, out_dim=vision_dim)
		self.fusion = LateFusionMLP(in_dim=state_dim + vision_dim, out_dim=fused_dim)

	def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
		state = observations["state"]
		vision = observations["vision"]
		state_feat = self.state_encoder(state)
		vision_feat = self.vision_encoder(vision)
		fused = torch.cat([state_feat, vision_feat], dim=1)
		return self.fusion(fused)


