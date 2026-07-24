from pathlib import Path

import numpy as np
import pytest
import torch

import config
from agent import (
    DronePolicyPlayer,
    PPOAgent,
    approximate_kl_divergence,
    normal_entropy,
    normal_log_probability,
)


def test_discount_horizon_preserves_delayed_gate_credit() -> None:
    four_seconds = 4 * config.CONTROL_HZ
    eight_seconds = 8 * config.CONTROL_HZ

    assert pytest.approx(0.997) == config.GAMMA
    assert pytest.approx(0.97) == config.GAE_LAMBDA
    assert config.GAMMA**four_seconds >= 0.69
    assert config.GAMMA**eight_seconds >= 0.48


def test_default_finetuning_uses_conservative_actor_learning_rate() -> None:
    agent = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, 0.49, "cpu")

    assert agent.actor_optimizer.param_groups[0]["lr"] == config.ACTOR_LEARNING_RATE
    assert agent.critic_optimizer.param_groups[0]["lr"] == config.CRITIC_LEARNING_RATE
    assert config.ACTOR_LEARNING_RATE < config.CRITIC_LEARNING_RATE


def test_policy_player_loads_versioned_checkpoint(tmp_path: Path) -> None:
    hover_command = 0.4905
    checkpoint = tmp_path / "best.pt"
    agent = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, hover_command, "cpu")
    agent.save(checkpoint)

    player = DronePolicyPlayer.from_checkpoint(
        checkpoint,
        observation_size=config.OBSERVATION_SIZE,
        action_size=config.ACTION_SIZE,
        hover_command=hover_command,
    )

    action = player.act(np.zeros(config.OBSERVATION_SIZE, dtype=np.float32))
    np.testing.assert_allclose(action, np.concatenate((np.full(4, hover_command), np.full(2, 0.5))), atol=1e-6)
    assert action.dtype == np.float32
    with pytest.raises(ValueError):
        player.act(np.zeros(18, dtype=np.float32))


def test_supervised_pretraining_reduces_teacher_action_error() -> None:
    rng = np.random.default_rng(7)
    observations = rng.normal(size=(64, config.OBSERVATION_SIZE)).astype(np.float32)
    targets = np.clip(
        0.5
        + np.column_stack(
            (
                observations[:, 0] * -0.1,
                observations[:, 6] * 0.1,
                observations[:, 8] * -0.1,
                observations[:, 12] * -0.1,
                observations[:, 35] * -0.05,
                observations[:, 42] * 0.05,
            )
        ),
        0.1,
        0.9,
    ).astype(np.float32)
    agent = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, 0.49, "cpu")
    before = agent.pretraining_error(observations, targets)
    metrics = agent.pretrain(observations, targets, epochs=40, learning_rate=3e-3)
    after = agent.pretraining_error(observations, targets)
    assert metrics["pretrain_loss"] == pytest.approx(after)
    assert after < before * 0.25


def test_ppo_teacher_regularization_uses_rollout_states_after_pretraining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "PPO_EPOCHS", 1)
    monkeypatch.setattr(config, "PPO_MINIBATCH_SIZE", 8)
    monkeypatch.setattr(config, "ACTOR_LEARNING_RATE", 1e-2)
    agent = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, 0.49, "cpu", learning_rate=1e-2)
    observations = np.zeros((8, config.OBSERVATION_SIZE), dtype=np.float32)
    zero_targets = np.full((8, config.ACTION_SIZE), 0.5, dtype=np.float32)
    agent.pretrain(observations, zero_targets, epochs=1, learning_rate=1e-6)
    action_before_update = agent.actor.deterministic(
        torch.zeros((1, config.OBSERVATION_SIZE))
    ).detach()

    online_teacher_target = np.full(config.ACTION_SIZE, 0.8, dtype=np.float32)
    for observation in observations:
        _, action_info = agent.act(observation, deterministic=True)
        agent.store(
            observation,
            action_info,
            reward=0.0,
            terminated=False,
            truncated=False,
            reference_action=online_teacher_target,
        )

    agent.update(last_value=0.0, teacher_coefficient=10.0)
    learned_action = agent.actor.deterministic(torch.zeros((1, config.OBSERVATION_SIZE)))

    assert torch.all(learned_action > action_before_update)


def test_critic_warmup_updates_value_without_moving_pretrained_actor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "PPO_EPOCHS", 1)
    agent = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, 0.49, "cpu")
    observation = np.zeros(config.OBSERVATION_SIZE, dtype=np.float32)
    actor_before = {
        name: value.detach().clone() for name, value in agent.actor.state_dict().items()
    }
    critic_before = {
        name: value.detach().clone() for name, value in agent.critic.state_dict().items()
    }
    for _ in range(8):
        _, action_info = agent.act(observation, deterministic=True)
        agent.store(
            observation,
            action_info,
            reward=1.0,
            terminated=False,
            truncated=False,
            reference_action=np.zeros(config.ACTION_SIZE, dtype=np.float32),
        )

    metrics = agent.update(last_value=0.0, teacher_coefficient=10.0, train_actor=False)

    assert metrics is not None
    assert metrics["actor_updated"] == 0.0
    for name, value in agent.actor.state_dict().items():
        torch.testing.assert_close(value, actor_before[name])
    assert any(
        not torch.equal(value, critic_before[name])
        for name, value in agent.critic.state_dict().items()
    )


def test_kl_estimator_is_zero_for_same_policy_and_positive_for_shift() -> None:
    old = torch.tensor([0.0, -0.2, -1.0])
    assert approximate_kl_divergence(old, old).item() == pytest.approx(0.0)
    shifted = approximate_kl_divergence(old, old + 0.5)
    assert shifted.item() > 0.0


def test_manual_normal_math_matches_torch_distribution() -> None:
    mean = torch.tensor([[0.1, -0.2, 0.3, -0.4], [0.0, 0.2, -0.1, 0.5]])
    standard_deviation = torch.tensor([[0.2, 0.3, 0.4, 0.5], [0.6, 0.7, 0.8, 0.9]])
    actions = torch.tensor([[0.2, -0.1, 0.0, -0.7], [0.3, 0.1, -0.2, 0.4]])
    distribution = torch.distributions.Independent(
        torch.distributions.Normal(mean, standard_deviation),
        1,
    )

    torch.testing.assert_close(
        normal_log_probability(actions, mean, standard_deviation.log()),
        distribution.log_prob(actions),
    )
    torch.testing.assert_close(
        normal_entropy(standard_deviation.log()),
        distribution.entropy(),
    )
