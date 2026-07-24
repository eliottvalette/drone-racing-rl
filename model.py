"""Small neural networks used by the drone PPO agent."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.distributions import Independent, Normal

import config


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
        initial_motor_command: float | Tensor = 0.5,
    ) -> None:
        super().__init__()
        initial_command = torch.as_tensor(initial_motor_command, dtype=torch.float32)
        if initial_command.ndim == 0:
            initial_command = initial_command.expand(action_size)
        if initial_command.shape != (action_size,):
            raise ValueError(f"initial_motor_command must be scalar or shape ({action_size},)")
        if not torch.all((initial_command > 0.0) & (initial_command < 1.0)):
            raise ValueError("initial_motor_command values must be strictly inside (0, 1)")
        self.backbone = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_size, action_size)
        initial_standard_deviation = torch.full(
            (action_size,),
            config.POLICY_INITIAL_LATENT_STD,
        )
        self.log_standard_deviation = nn.Parameter(initial_standard_deviation.log())
        _initialize_hidden_layers(self.backbone)
        nn.init.zeros_(self.mean_head.weight)
        initial_logit = torch.log(initial_command / (1.0 - initial_command))
        with torch.no_grad():
            self.mean_head.bias.copy_(initial_logit)

    def latent_mean(self, observations: Tensor) -> Tensor:
        return self.mean_head(self.backbone(observations))

    def forward(self, observations: Tensor) -> Tensor:
        return torch.sigmoid(self.latent_mean(observations))

    def latent_parameters(self, observations: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean = self.latent_mean(observations)
        base_standard_deviation = self.log_standard_deviation.exp().clamp(
            config.POLICY_MIN_LATENT_STD,
            config.POLICY_MAX_LATENT_STD,
        )
        plane_distance = observations[..., 31].abs() * config.OBSERVATION_POSITION_SCALE
        distance_fraction = torch.clamp(
            plane_distance / config.POLICY_EXPLORATION_PRECISE_DISTANCE,
            0.0,
            1.0,
        )
        exploration_scale = config.POLICY_NEAR_GATE_EXPLORATION_SCALE + (
            1.0 - config.POLICY_NEAR_GATE_EXPLORATION_SCALE
        ) * distance_fraction
        standard_deviation = (
            base_standard_deviation.expand_as(mean)
            * exploration_scale.unsqueeze(-1)
        )
        return mean, standard_deviation, standard_deviation.log()

    def latent_distribution(self, observations: Tensor) -> Independent:
        mean, standard_deviation, _ = self.latent_parameters(observations)
        return Independent(Normal(mean, standard_deviation), 1)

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
