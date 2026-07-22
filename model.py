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
    """Policy whose public output is one normalized target per physical motor."""

    def __init__(
        self,
        observation_size: int,
        action_size: int,
        hidden_size: int = 256,
        initial_motor_command: float = 0.5,
    ) -> None:
        super().__init__()
        if not 0.0 < initial_motor_command < 1.0:
            raise ValueError("initial_motor_command must be strictly inside (0, 1)")
        self.backbone = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_size, action_size)
        initial_standard_deviation = torch.full((action_size,), 0.05)
        self.log_standard_deviation = nn.Parameter(initial_standard_deviation.log())
        _initialize_hidden_layers(self.backbone)
        nn.init.zeros_(self.mean_head.weight)
        initial_logit = math.log(initial_motor_command / (1.0 - initial_motor_command))
        nn.init.constant_(self.mean_head.bias, initial_logit)

    def latent_mean(self, observations: Tensor) -> Tensor:
        return self.mean_head(self.backbone(observations))

    def forward(self, observations: Tensor) -> Tensor:
        return torch.sigmoid(self.latent_mean(observations))

    def latent_distribution(self, observations: Tensor) -> Independent:
        mean = self.latent_mean(observations)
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
