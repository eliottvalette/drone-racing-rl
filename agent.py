"""PPO agent, rollout storage and versioned checkpoint inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

import config
from model import DroneActor, DroneCritic
from physics_env.control import mix_control_actions

CHECKPOINT_FORMAT_VERSION = 4
CHECKPOINT_CONFIG_KEYS = (
    "GAMMA",
    "GAE_LAMBDA",
    "PPO_CLIP_EPS",
    "PPO_EPOCHS",
    "PPO_MINIBATCH_SIZE",
    "PPO_TARGET_KL",
    "ENTROPY_COEFFICIENT",
    "REWARD_SCALE",
    "TEACHER_REGULARIZATION_START",
    "TEACHER_REGULARIZATION_EPISODES",
    "MODEL_HIDDEN_SIZE",
    "OBSERVATION_SIZE",
    "OBSERVATION_POSITION_SCALE",
    "OBSERVATION_LINEAR_SPEED_SCALE",
    "OBSERVATION_ANGULAR_SPEED_SCALE",
    "MAX_COLLECTIVE_ADJUSTMENT",
    "MAX_DIFFERENTIAL_THRUST",
)


@dataclass
class RolloutBuffer:
    observations: list[NDArray[np.float32]] = field(default_factory=list)
    actions: list[NDArray[np.float32]] = field(default_factory=list)
    log_probabilities: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    terminated: list[float] = field(default_factory=list)
    truncated: list[float] = field(default_factory=list)
    reference_actions: list[NDArray[np.float32]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.rewards)

    def clear(self) -> None:
        self.observations.clear()
        self.actions.clear()
        self.log_probabilities.clear()
        self.values.clear()
        self.rewards.clear()
        self.terminated.clear()
        self.truncated.clear()
        self.reference_actions.clear()


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def approximate_kl_divergence(
    old_log_probabilities: Tensor, new_log_probabilities: Tensor
) -> Tensor:
    """Return the non-negative Schulman approximation of reverse KL."""
    log_ratio = new_log_probabilities - old_log_probabilities
    return ((torch.exp(log_ratio) - 1.0) - log_ratio).mean()


def _validate_checkpoint(checkpoint: dict[str, Any], source: Path) -> None:
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"incompatible checkpoint format in {source}; expected version "
            f"{CHECKPOINT_FORMAT_VERSION}. Retrain or migrate the checkpoint."
        )


def _training_config_snapshot() -> dict[str, float | int]:
    return {name: getattr(config, name) for name in CHECKPOINT_CONFIG_KEYS}


class PPOAgent:
    """Continuous on-policy PPO over four latent flight-control residuals."""

    def __init__(
        self,
        observation_size: int,
        action_size: int,
        hover_command: float,
        device: str | torch.device,
        learning_rate: float = config.LEARNING_RATE,
    ) -> None:
        self.observation_size = observation_size
        self.action_size = action_size
        self.hover_command = hover_command
        self.device = torch.device(device)
        self.actor = DroneActor(observation_size, action_size, config.MODEL_HIDDEN_SIZE).to(
            self.device
        )
        self.critic = DroneCritic(observation_size, config.MODEL_HIDDEN_SIZE).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=learning_rate)
        self.buffer = RolloutBuffer()
        self.reference_observations: Tensor | None = None
        self.reference_targets: Tensor | None = None

    def _observation_tensor(self, observation: NDArray[np.floating]) -> Tensor:
        array = np.asarray(observation, dtype=np.float32)
        if array.shape != (self.observation_size,):
            raise ValueError(
                f"Expected observation shape ({self.observation_size},), got {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("Observation must be finite")
        return torch.as_tensor(array, device=self.device).unsqueeze(0)

    def act(
        self,
        observation: NDArray[np.floating],
        deterministic: bool = False,
    ) -> tuple[NDArray[np.float32], dict[str, float | NDArray[np.float32]]]:
        observation_tensor = self._observation_tensor(observation)
        with torch.no_grad():
            distribution = self.actor.distribution(observation_tensor)
            latent_action = (
                self.actor.deterministic(observation_tensor)
                if deterministic
                else distribution.sample()
            )
            motor_action = mix_control_actions(
                latent_action,
                hover_command=self.hover_command,
                collective_scale=config.MAX_COLLECTIVE_ADJUSTMENT,
                differential_scale=config.MAX_DIFFERENTIAL_THRUST,
            )
            log_probability = distribution.log_prob(latent_action)
            value = self.critic(observation_tensor)
            entropy = distribution.entropy()
        return motor_action.squeeze(0).cpu().numpy().astype(np.float32), {
            "policy_action": latent_action.squeeze(0).cpu().numpy().astype(np.float32),
            "log_probability": float(log_probability.item()),
            "value": float(value.item()),
            "entropy": float(entropy.item()),
        }

    def value(self, observation: NDArray[np.floating]) -> float:
        with torch.no_grad():
            return float(self.critic(self._observation_tensor(observation)).item())

    def pretraining_error(
        self,
        observations: NDArray[np.floating],
        targets: NDArray[np.floating],
    ) -> float:
        observation_tensor = torch.as_tensor(
            np.asarray(observations, dtype=np.float32), device=self.device
        )
        target_tensor = torch.as_tensor(np.asarray(targets, dtype=np.float32), device=self.device)
        if observation_tensor.ndim != 2 or observation_tensor.shape[1] != self.observation_size:
            raise ValueError("Invalid pretraining observation matrix")
        if target_tensor.shape != (observation_tensor.shape[0], self.action_size):
            raise ValueError("Invalid pretraining target matrix")
        with torch.no_grad():
            return float(
                torch.nn.functional.mse_loss(
                    self.actor.deterministic(observation_tensor), target_tensor
                ).item()
            )

    def pretrain(
        self,
        observations: NDArray[np.floating],
        targets: NDArray[np.floating],
        epochs: int,
        learning_rate: float,
    ) -> dict[str, float]:
        if epochs < 1 or learning_rate <= 0.0:
            raise ValueError("Pretraining epochs and learning rate must be positive")
        observation_tensor = torch.as_tensor(
            np.asarray(observations, dtype=np.float32), device=self.device
        )
        target_tensor = torch.as_tensor(np.asarray(targets, dtype=np.float32), device=self.device)
        if observation_tensor.ndim != 2 or observation_tensor.shape[1] != self.observation_size:
            raise ValueError("Invalid pretraining observation matrix")
        if target_tensor.shape != (observation_tensor.shape[0], self.action_size):
            raise ValueError("Invalid pretraining target matrix")
        self.set_reference_dataset(observations, targets)
        optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        for _ in range(epochs):
            prediction = self.actor.deterministic(observation_tensor)
            loss = torch.nn.functional.mse_loss(prediction, target_tensor)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), config.MAX_GRAD_NORM)
            optimizer.step()
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.LEARNING_RATE)
        return {"pretrain_loss": self.pretraining_error(observations, targets)}

    def set_reference_dataset(
        self,
        observations: NDArray[np.floating],
        targets: NDArray[np.floating],
    ) -> None:
        observation_tensor = torch.as_tensor(
            np.asarray(observations, dtype=np.float32), device=self.device
        )
        target_tensor = torch.as_tensor(np.asarray(targets, dtype=np.float32), device=self.device)
        if observation_tensor.ndim != 2 or observation_tensor.shape[1] != self.observation_size:
            raise ValueError("Invalid reference observation matrix")
        if target_tensor.shape != (observation_tensor.shape[0], self.action_size):
            raise ValueError("Invalid reference target matrix")
        self.reference_observations = observation_tensor
        self.reference_targets = target_tensor

    def store(
        self,
        observation: NDArray[np.floating],
        action_info: dict[str, float | NDArray[np.float32]],
        reward: float,
        terminated: bool,
        truncated: bool,
        reference_action: NDArray[np.floating] | None = None,
    ) -> None:
        self.buffer.observations.append(np.asarray(observation, dtype=np.float32).copy())
        latent_action = np.asarray(action_info["policy_action"], dtype=np.float32)
        if latent_action.shape != (self.action_size,):
            raise ValueError(f"Policy action must have shape ({self.action_size},)")
        self.buffer.actions.append(latent_action.copy())
        self.buffer.log_probabilities.append(float(action_info["log_probability"]))
        self.buffer.values.append(float(action_info["value"]))
        self.buffer.rewards.append(float(reward) * config.REWARD_SCALE)
        self.buffer.terminated.append(float(terminated))
        self.buffer.truncated.append(float(truncated))
        if reference_action is None:
            with torch.no_grad():
                reference_action = (
                    self.actor.deterministic(self._observation_tensor(observation))
                    .squeeze(0)
                    .cpu()
                    .numpy()
                )
        reference = np.asarray(reference_action, dtype=np.float32)
        if reference.shape != (self.action_size,):
            raise ValueError(f"Reference action must have shape ({self.action_size},)")
        self.buffer.reference_actions.append(reference.copy())

    def _advantages_and_returns(
        self, last_value: float
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        rewards = np.asarray(self.buffer.rewards, dtype=np.float32)
        values = np.asarray([*self.buffer.values, last_value], dtype=np.float32)
        terminated = np.asarray(self.buffer.terminated, dtype=np.float32)
        truncated = np.asarray(self.buffer.truncated, dtype=np.float32)
        advantages = np.zeros_like(rewards)
        gae = 0.0
        for index in range(len(rewards) - 1, -1, -1):
            bootstrap_mask = 1.0 - terminated[index]
            recurrence_mask = 1.0 - max(terminated[index], truncated[index])
            delta = (
                rewards[index] + config.GAMMA * values[index + 1] * bootstrap_mask - values[index]
            )
            gae = delta + config.GAMMA * config.GAE_LAMBDA * recurrence_mask * gae
            advantages[index] = gae
        return advantages, advantages + values[:-1]

    def update(
        self,
        last_value: float,
        teacher_coefficient: float = 0.0,
    ) -> dict[str, float] | None:
        if len(self.buffer) == 0:
            return None
        advantages, returns = self._advantages_and_returns(last_value)
        observations = torch.as_tensor(np.asarray(self.buffer.observations), device=self.device)
        actions = torch.as_tensor(np.asarray(self.buffer.actions), device=self.device)
        old_log_probabilities = torch.as_tensor(
            self.buffer.log_probabilities, dtype=torch.float32, device=self.device
        )
        advantages_tensor = torch.as_tensor(advantages, device=self.device)
        returns_tensor = torch.as_tensor(returns, device=self.device)
        reference_actions = torch.as_tensor(
            np.asarray(self.buffer.reference_actions), device=self.device
        )
        if len(advantages_tensor) > 1:
            advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (
                advantages_tensor.std(unbiased=False) + 1e-8
            )

        actor_losses: list[float] = []
        critic_losses: list[float] = []
        entropy_values: list[float] = []
        kl_values: list[float] = []
        teacher_losses: list[float] = []
        completed_epochs = 0
        rollout_length = len(self.buffer)
        minibatch_size = min(config.PPO_MINIBATCH_SIZE, rollout_length)

        for _ in range(config.PPO_EPOCHS):
            stop_early = False
            permutation = torch.randperm(rollout_length, device=self.device)
            for start in range(0, rollout_length, minibatch_size):
                indices = permutation[start : start + minibatch_size]
                distribution = self.actor.distribution(observations[indices])
                log_probabilities = distribution.log_prob(actions[indices])
                ratios = torch.exp(log_probabilities - old_log_probabilities[indices])
                unclipped = ratios * advantages_tensor[indices]
                clipped = (
                    torch.clamp(
                        ratios,
                        1.0 - config.PPO_CLIP_EPS,
                        1.0 + config.PPO_CLIP_EPS,
                    )
                    * advantages_tensor[indices]
                )
                entropy = distribution.entropy().mean()
                actor_loss = (
                    -torch.min(unclipped, clipped).mean() - config.ENTROPY_COEFFICIENT * entropy
                )
                if self.reference_observations is not None and self.reference_targets is not None:
                    reference_indices = torch.randint(
                        len(self.reference_observations),
                        (len(indices),),
                        device=self.device,
                    )
                    teacher_loss = torch.nn.functional.mse_loss(
                        self.actor.deterministic(self.reference_observations[reference_indices]),
                        self.reference_targets[reference_indices],
                    )
                else:
                    teacher_loss = torch.nn.functional.mse_loss(
                        self.actor.deterministic(observations[indices]),
                        reference_actions[indices],
                    )
                actor_loss += teacher_coefficient * teacher_loss

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), config.MAX_GRAD_NORM)
                self.actor_optimizer.step()

                predicted_values = self.critic(observations[indices])
                critic_loss = torch.nn.functional.smooth_l1_loss(
                    predicted_values, returns_tensor[indices]
                )
                self.critic_optimizer.zero_grad()
                (config.VALUE_LOSS_COEFFICIENT * critic_loss).backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), config.MAX_GRAD_NORM)
                self.critic_optimizer.step()

                with torch.no_grad():
                    updated_log_probabilities = self.actor.distribution(
                        observations[indices]
                    ).log_prob(actions[indices])
                    approximate_kl = approximate_kl_divergence(
                        old_log_probabilities[indices],
                        updated_log_probabilities,
                    )
                actor_losses.append(float(actor_loss.item()))
                critic_losses.append(float(critic_loss.item()))
                entropy_values.append(float(entropy.item()))
                kl_values.append(float(approximate_kl.item()))
                teacher_losses.append(float(teacher_loss.item()))
                if approximate_kl.item() > config.PPO_TARGET_KL:
                    stop_early = True
                    break
            completed_epochs += 1
            if stop_early:
                break

        metrics = {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "entropy": float(np.mean(entropy_values)),
            "approximate_kl": float(np.mean(kl_values)),
            "teacher_loss": float(np.mean(teacher_losses)),
            "rollout_reward": float(np.sum(self.buffer.rewards)),
            "ppo_epochs_completed": float(completed_epochs),
        }
        self.buffer.clear()
        return metrics

    def save(self, destination: Path) -> None:
        """Save model weights and compatibility metadata only."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": CHECKPOINT_FORMAT_VERSION,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "agent_spec": {
                    "observation_size": self.observation_size,
                    "action_size": self.action_size,
                    "hover_command": self.hover_command,
                    "hidden_size": config.MODEL_HIDDEN_SIZE,
                },
                "training_config": _training_config_snapshot(),
            },
            destination,
        )

    def load(self, source: Path) -> None:
        """Load pretrained actor and critic weights into a fresh optimizer state."""
        checkpoint = torch.load(source, map_location=self.device, weights_only=False)
        _validate_checkpoint(checkpoint, source)
        expected_spec = {
            "observation_size": self.observation_size,
            "action_size": self.action_size,
            "hover_command": self.hover_command,
            "hidden_size": config.MODEL_HIDDEN_SIZE,
        }
        if checkpoint.get("agent_spec") != expected_spec:
            raise ValueError(f"checkpoint agent specification does not match: {source}")
        saved_config = checkpoint.get("training_config")
        current_config = _training_config_snapshot()
        if saved_config != current_config and not config.ALLOW_CHECKPOINT_CONFIG_MISMATCH:
            raise ValueError(
                "checkpoint training configuration differs from config.py; "
                "set ALLOW_CHECKPOINT_CONFIG_MISMATCH=True to override"
            )
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])


class DronePolicyPlayer:
    """Actor-only deterministic inference facade used by the live environment."""

    def __init__(
        self,
        actor: DroneActor,
        observation_size: int,
        hover_command: float,
        collective_scale: float,
        differential_scale: float,
        device: str | torch.device = "cpu",
    ) -> None:
        self.actor = actor
        self.observation_size = observation_size
        self.hover_command = hover_command
        self.collective_scale = collective_scale
        self.differential_scale = differential_scale
        self.device = torch.device(device)
        self.actor.to(self.device).eval()

    @classmethod
    def from_checkpoint(
        cls,
        source: Path,
        observation_size: int,
        action_size: int,
        hover_command: float,
        collective_scale: float,
        differential_scale: float,
        device: str | torch.device = "cpu",
    ) -> DronePolicyPlayer:
        checkpoint = torch.load(source, map_location=device, weights_only=False)
        _validate_checkpoint(checkpoint, source)
        actor = DroneActor(observation_size, action_size, config.MODEL_HIDDEN_SIZE)
        actor.load_state_dict(checkpoint["actor"])
        return cls(
            actor,
            observation_size,
            hover_command,
            collective_scale,
            differential_scale,
            device,
        )

    def act(self, observation: NDArray[np.floating]) -> NDArray[np.float32]:
        array = np.asarray(observation, dtype=np.float32)
        if array.shape != (self.observation_size,):
            raise ValueError(
                f"Expected observation shape ({self.observation_size},), got {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("Observation must be finite")
        observation_tensor = torch.as_tensor(array, device=self.device).unsqueeze(0)
        with torch.no_grad():
            latent_action = self.actor.deterministic(observation_tensor)
            action = mix_control_actions(
                latent_action,
                self.hover_command,
                self.collective_scale,
                self.differential_scale,
            )
        return action.squeeze(0).cpu().numpy().astype(np.float32)
