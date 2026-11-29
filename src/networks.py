"""Neural networks used by the DQN and PPO agents."""

import math

import torch
from torch import nn


def _orthogonal_init(module: nn.Module, gain: float) -> None:
    """Initialize a convolution or linear layer with zero bias."""

    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain)
        nn.init.zeros_(module.bias)


class NatureCNN(nn.Module):
    """The feature extractor introduced for the Nature DQN agent."""

    def __init__(self, in_channels: int = 4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512),
            nn.ReLU(),
        )
        self.network.apply(lambda layer: _orthogonal_init(layer, math.sqrt(2.0)))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.network(observation.float() / 255.0)


class QNetwork(nn.Module):
    """DQN action-value network."""

    def __init__(self, n_actions: int = 4):
        super().__init__()
        self.features = NatureCNN()
        self.head = nn.Linear(512, n_actions)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(observation))


class ActorCritic(nn.Module):
    """PPO network with a shared visual trunk and separate output heads."""

    def __init__(self, n_actions: int = 4):
        super().__init__()
        self.features = NatureCNN()
        self.policy = nn.Linear(512, n_actions)
        self.value = nn.Linear(512, 1)
        _orthogonal_init(self.policy, gain=0.01)
        _orthogonal_init(self.value, gain=1.0)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(observation)
        return self.policy(features), self.value(features).squeeze(-1)
