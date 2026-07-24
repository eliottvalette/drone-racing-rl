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

LOG_TWO_PI = float(np.log(2.0 * np.pi))
CHECKPOINT_CONFIG_KEYS = (
    "COURSE_ID",
    "GAMMA",
    "GAE_LAMBDA",
    "PPO_CLIP_EPS",
    "PPO_EPOCHS",
    "PPO_MINIBATCH_SIZE",
    "PPO_TARGET_KL",
    "ENTROPY_COEFFICIENT",
    "REWARD_SCALE",
    "ACTOR_LEARNING_RATE",
    "CRITIC_LEARNING_RATE",
    "CRITIC_WARMUP_EPISODES",
    "POLICY_INITIAL_LATENT_STD",
    "POLICY_MIN_LATENT_STD",
    "POLICY_MAX_LATENT_STD",
    "POLICY_EXPLORATION_PRECISE_DISTANCE",
    "POLICY_NEAR_GATE_EXPLORATION_SCALE",
    "RESTORE_BEST_ACTOR_ON_REGRESSION",
    "TEACHER_TARGET_SPEED",
    "TEACHER_MIN_TURN_SPEED",
    "TEACHER_ANTICIPATION_START_DISTANCE",
    "TEACHER_ANTICIPATION_DISTANCE",
    "TEACHER_ANTICIPATION_MAX_RADIAL_RATIO",
    "TEACHER_GATE_LOCAL_CORRECTION_GAIN",
    "TEACHER_LATERAL_VELOCITY_DAMPING",
    "TEACHER_REGULARIZATION_START",
    "TEACHER_REGULARIZATION_EPISODES",
    "TRAIN_DEVICE",
    "MODEL_HIDDEN_SIZE",
    "ACTION_SIZE",
    "OBSERVATION_SIZE",
    "OBSERVATION_POSITION_SCALE",
    "OBSERVATION_LINEAR_SPEED_SCALE",
    "OBSERVATION_ANGULAR_SPEED_SCALE",
    "SEGMENT_TIME_TARGET_SECONDS",
    "BASE_TIME_PENALTY",
    "LATE_TIME_PENALTY",
    "GATE_ALIGNMENT_APPROACH_DISTANCE",
    "GATE_ALIGNMENT_REWARD_WEIGHT",
    "FORWARD_ALIGNMENT_REWARD_WEIGHT",
    "FORWARD_ALIGNMENT_APPROACH_DISTANCE",
    "TEACHER_YAW_ALIGNMENT_GAIN",
    "TEACHER_MAX_SIDE_ACCELERATION",
    "TEACHER_MAX_SIDE_YAW_COMMAND",
    "MIN_CENTERED_GATE_REWARD",
    "MAX_CENTERED_GATE_REWARD",
    "SEGMENT_PROGRESS_REWARD_WEIGHT",
    "GATE_RADIAL_COMFORT_RATIO",
    "GATE_RADIAL_OFFSET_PENALTY",
    "GATE_CLEARANCE_APPROACH_DISTANCE",
    "GATE_CLEARANCE_MARGIN_TARGET_RATIO",
    "GATE_CLEARANCE_MARGIN_PENALTY",
    "GATE_CLEARANCE_RADIAL_PENALTY",
    "SIDE_THRUSTER_OFFSET",
    "MAX_SIDE_THRUST",
    "TEACHER_MAX_COLLECTIVE_ADJUSTMENT",
    "TEACHER_MAX_DIFFERENTIAL_THRUST",
)


@dataclass
class RolloutBuffer:
    observations: list[NDArray[np.float32]] = field(default_factory=list)
    action_logits: list[NDArray[np.float32]] = field(default_factory=list)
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
        self.action_logits.clear()
        self.log_probabilities.clear()
        self.values.clear()
        self.rewards.clear()
        self.terminated.clear()
        self.truncated.clear()
        self.reference_actions.clear()


def choose_device() -> torch.device:
    configured_device = config.TRAIN_DEVICE.lower()
    if configured_device != "auto":
        return torch.device(configured_device)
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


def normal_log_probability(actions: Tensor, mean: Tensor, log_standard_deviation: Tensor) -> Tensor:
    normalized = (actions - mean) / log_standard_deviation.exp()
    return (-0.5 * (normalized.square() + 2.0 * log_standard_deviation + LOG_TWO_PI)).sum(-1)


def normal_entropy(log_standard_deviation: Tensor) -> Tensor:
    return (log_standard_deviation + 0.5 * (1.0 + LOG_TWO_PI)).sum(-1)


def _validate_checkpoint(checkpoint: dict[str, Any], source: Path) -> None:
    if checkpoint.get("format_version") != config.CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"incompatible checkpoint format in {source}; expected version "
            f"{config.CHECKPOINT_FORMAT_VERSION}. Retrain or migrate the checkpoint."
        )


def _training_config_snapshot() -> dict[str, float | int | str]:
    return {name: getattr(config, name) for name in CHECKPOINT_CONFIG_KEYS}


class PPOAgent:
    """Continuous on-policy PPO commanding four physical motors directly."""

    def __init__(
        self,
        observation_size: int,
        action_size: int,
        hover_command: float,
        device: str | torch.device,
        learning_rate: float | None = None,
    ) -> None:
        self.observation_size = observation_size
        self.action_size = action_size
        self.hover_command = hover_command
        self.device = torch.device(device)
        initial_action_command = torch.full((action_size,), 0.5, device=self.device)
        initial_action_command[: min(4, action_size)] = float(hover_command)
        self.actor = DroneActor(
            observation_size,
            action_size,
            config.MODEL_HIDDEN_SIZE,
            initial_motor_command=initial_action_command,
        ).to(self.device)
        self.critic = DroneCritic(observation_size, config.MODEL_HIDDEN_SIZE).to(self.device)
        actor_learning_rate = (
            config.ACTOR_LEARNING_RATE if learning_rate is None else learning_rate
        )
        critic_learning_rate = (
            config.CRITIC_LEARNING_RATE if learning_rate is None else learning_rate
        )
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=actor_learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=critic_learning_rate
        )
        self.buffer = RolloutBuffer()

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
            mean, standard_deviation, log_standard_deviation = self.actor.latent_parameters(
                observation_tensor
            )
            action_logits = (
                mean
                if deterministic
                else mean + standard_deviation * torch.randn_like(standard_deviation)
            )
            motor_action = torch.sigmoid(action_logits)
            log_probability = normal_log_probability(
                action_logits,
                mean,
                log_standard_deviation,
            )
            value = self.critic(observation_tensor)
            entropy = normal_entropy(log_standard_deviation)
            action_arrays = (
                torch.stack((motor_action.squeeze(0), action_logits.squeeze(0)))
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            scalar_values = (
                torch.stack((log_probability.squeeze(0), value.squeeze(0), entropy.squeeze(0)))
                .cpu()
                .numpy()
            )
        return action_arrays[0], {
            "policy_logits": action_arrays[1],
            "log_probability": float(scalar_values[0]),
            "value": float(scalar_values[1]),
            "entropy": float(scalar_values[2]),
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
        optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        for _ in range(epochs):
            prediction = self.actor.deterministic(observation_tensor)
            loss = torch.nn.functional.mse_loss(prediction, target_tensor)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), config.MAX_GRAD_NORM)
            optimizer.step()
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.ACTOR_LEARNING_RATE
        )
        return {"pretrain_loss": self.pretraining_error(observations, targets)}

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
        action_logits = np.asarray(action_info["policy_logits"], dtype=np.float32)
        if action_logits.shape != (self.action_size,):
            raise ValueError(f"Policy logits must have shape ({self.action_size},)")
        self.buffer.action_logits.append(action_logits.copy())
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
        train_actor: bool = True,
    ) -> dict[str, float] | None:
        if len(self.buffer) == 0:
            return None
        advantages, returns = self._advantages_and_returns(last_value)
        observations = torch.as_tensor(np.asarray(self.buffer.observations), device=self.device)
        action_logits = torch.as_tensor(
            np.asarray(self.buffer.action_logits), device=self.device
        )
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
                mean, _, log_standard_deviation = self.actor.latent_parameters(
                    observations[indices]
                )
                selected_action_logits = action_logits[indices]
                log_probabilities = normal_log_probability(
                    selected_action_logits,
                    mean,
                    log_standard_deviation,
                )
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
                entropy = normal_entropy(log_standard_deviation).mean()
                actor_loss = (
                    -torch.min(unclipped, clipped).mean() - config.ENTROPY_COEFFICIENT * entropy
                )
                teacher_loss = torch.nn.functional.mse_loss(
                    torch.sigmoid(mean),
                    reference_actions[indices],
                )
                actor_loss += teacher_coefficient * teacher_loss

                if train_actor:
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
                    if train_actor:
                        updated_mean, _, updated_log_standard_deviation = (
                            self.actor.latent_parameters(observations[indices])
                        )
                        updated_log_probabilities = normal_log_probability(
                            selected_action_logits,
                            updated_mean,
                            updated_log_standard_deviation,
                        )
                        approximate_kl = approximate_kl_divergence(
                            old_log_probabilities[indices],
                            updated_log_probabilities,
                        )
                    else:
                        approximate_kl = torch.zeros((), device=self.device)
                actor_losses.append(float(actor_loss.item()))
                critic_losses.append(float(critic_loss.item()))
                entropy_values.append(float(entropy.item()))
                kl_values.append(float(approximate_kl.item()))
                teacher_losses.append(float(teacher_loss.item()))
                if train_actor and approximate_kl.item() > config.PPO_TARGET_KL:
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
            "actor_updated": float(train_actor),
        }
        self.buffer.clear()
        return metrics

    def save(self, destination: Path) -> None:
        """Save model weights and compatibility metadata only."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": config.CHECKPOINT_FORMAT_VERSION,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "agent_spec": {
                    "observation_size": self.observation_size,
                    "action_size": self.action_size,
                    "hover_command": self.hover_command,
                    "hidden_size": config.MODEL_HIDDEN_SIZE,
                    "action_semantics": "direct_motor_thrust",
                },
                "training_config": _training_config_snapshot(),
            },
            destination,
        )

    def _load_compatible_checkpoint(self, source: Path) -> dict[str, Any]:
        checkpoint = torch.load(source, map_location=self.device, weights_only=False)
        _validate_checkpoint(checkpoint, source)
        expected_spec = {
            "observation_size": self.observation_size,
            "action_size": self.action_size,
            "hover_command": self.hover_command,
            "hidden_size": config.MODEL_HIDDEN_SIZE,
            "action_semantics": "direct_motor_thrust",
        }
        if checkpoint.get("agent_spec") != expected_spec:
            raise ValueError(f"checkpoint agent specification does not match: {source}")
        saved_config = checkpoint.get("training_config")
        current_config = _training_config_snapshot()
        comparable_current_config = (
            {name: current_config.get(name) for name in saved_config}
            if isinstance(saved_config, dict)
            else None
        )
        if (
            saved_config != comparable_current_config
            and not config.ALLOW_CHECKPOINT_CONFIG_MISMATCH
        ):
            raise ValueError(
                "checkpoint training configuration differs from config.py; "
                "set ALLOW_CHECKPOINT_CONFIG_MISMATCH=True to override"
            )
        return checkpoint

    def load(self, source: Path) -> None:
        """Load pretrained actor and critic weights into fresh optimizers."""
        checkpoint = self._load_compatible_checkpoint(source)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.ACTOR_LEARNING_RATE
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.CRITIC_LEARNING_RATE
        )

    def load_actor(self, source: Path) -> None:
        """Rollback the policy and discard rollout data from the replaced policy."""
        checkpoint = self._load_compatible_checkpoint(source)
        self.actor.load_state_dict(checkpoint["actor"])
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.ACTOR_LEARNING_RATE
        )
        self.buffer.clear()


class DronePolicyPlayer:
    """Actor-only deterministic inference facade used by the live environment."""

    def __init__(
        self,
        actor: DroneActor,
        observation_size: int,
        device: str | torch.device = "cpu",
    ) -> None:
        self.actor = actor
        self.observation_size = observation_size
        self.device = torch.device(device)
        self.actor.to(self.device).eval()

    @classmethod
    def from_checkpoint(
        cls,
        source: Path,
        observation_size: int,
        action_size: int,
        hover_command: float,
        device: str | torch.device = "cpu",
    ) -> DronePolicyPlayer:
        checkpoint = torch.load(source, map_location=device, weights_only=False)
        _validate_checkpoint(checkpoint, source)
        initial_action_command = torch.full((action_size,), 0.5)
        initial_action_command[: min(4, action_size)] = float(hover_command)
        actor = DroneActor(
            observation_size,
            action_size,
            config.MODEL_HIDDEN_SIZE,
            initial_motor_command=initial_action_command,
        )
        actor.load_state_dict(checkpoint["actor"])
        return cls(
            actor,
            observation_size,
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
            action = self.actor.deterministic(observation_tensor)
        return action.squeeze(0).cpu().numpy().astype(np.float32)
