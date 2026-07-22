"""Small neural networks used by the drone PPO agent."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.distributions import Independent, Normal


def _initialize_hidden_layers(network: nn.Sequential) -> None:
    for module in network:
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(module.bias)


class DroneActor(nn.Module):
    """Gaussian policy over latent collective, pitch, roll and yaw residuals."""

    def __init__(self, observation_size: int, action_size: int, hidden_size: int = 256) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_size, action_size)
        initial_standard_deviation = torch.tensor([0.05, 0.025, 0.025, 0.025])
        self.log_standard_deviation = nn.Parameter(initial_standard_deviation.log())
        _initialize_hidden_layers(self.backbone)
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)

    def forward(self, observations: Tensor) -> Tensor:
        return self.mean_head(self.backbone(observations))

    def distribution(self, observations: Tensor) -> Independent:
        mean = self.forward(observations)
        log_standard_deviation = self.log_standard_deviation.clamp(-4.0, 0.0)
        return Independent(Normal(mean, log_standard_deviation.exp().expand_as(mean)), 1)

    def deterministic(self, observations: Tensor) -> Tensor:
        return self.forward(observations)


class DroneCritic(nn.Module):
    """State-value estimator with the same compact capacity as the actor."""

    def __init__(self, observation_size: int, hidden_size: int = 256) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        _initialize_hidden_layers(self.network)
        output = self.network[-1]
        if isinstance(output, nn.Linear):
            nn.init.orthogonal_(output.weight, gain=1.0)

    def forward(self, observations: Tensor) -> Tensor:
        return self.network(observations).squeeze(-1)
