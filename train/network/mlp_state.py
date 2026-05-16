import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class StateMLP(nn.Module):
	"""64-dim state encoder -> 128-dim feature."""

	def __init__(self, in_dim: int = 64, out_dim: int = 128):
		super().__init__()
		self.model = nn.Sequential(
			nn.Linear(in_dim, 256),
			nn.LayerNorm(256),
			nn.ReLU(),
			nn.Linear(256, 256),
			nn.LayerNorm(256),
			nn.ReLU(),
			nn.Linear(256, out_dim),
			nn.ReLU(),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.model(x)


class LocateStateFeatureExtractor(BaseFeaturesExtractor):
	"""SB3 features extractor for state-only observation."""

	def __init__(self, observation_space: gym.Space, features_dim: int = 128):
		if not isinstance(observation_space, gym.spaces.Box):
			raise ValueError("LocateStateFeatureExtractor expects Box observation space.")
		in_dim = int(observation_space.shape[0])
		super().__init__(observation_space, features_dim)
		self.encoder = StateMLP(in_dim=in_dim, out_dim=features_dim)

	def forward(self, observations: torch.Tensor) -> torch.Tensor:
		return self.encoder(observations)


