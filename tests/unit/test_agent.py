from pathlib import Path

import numpy as np
import pytest
import torch

import config
from agent import DronePolicyPlayer, PPOAgent, approximate_kl_divergence


def test_policy_player_loads_versioned_checkpoint(tmp_path: Path) -> None:
    hover_command = 0.4905
    checkpoint = tmp_path / "best.pt"
    agent = PPOAgent(config.OBSERVATION_SIZE, 4, hover_command, "cpu")
    agent.save(checkpoint)

    player = DronePolicyPlayer.from_checkpoint(
        checkpoint,
        observation_size=config.OBSERVATION_SIZE,
        action_size=4,
        hover_command=hover_command,
        collective_scale=0.25,
        differential_scale=0.12,
    )

    action = player.act(np.zeros(config.OBSERVATION_SIZE, dtype=np.float32))
    np.testing.assert_allclose(action, np.full(4, hover_command), atol=1e-6)
    assert action.dtype == np.float32
    with pytest.raises(ValueError):
        player.act(np.zeros(18, dtype=np.float32))


def test_supervised_pretraining_reduces_teacher_action_error() -> None:
    rng = np.random.default_rng(7)
    observations = rng.normal(size=(64, config.OBSERVATION_SIZE)).astype(np.float32)
    targets = np.column_stack(
        (
            observations[:, 0] * -0.3,
            observations[:, 6] * 0.2,
            observations[:, 8] * -0.2,
            observations[:, 12] * -0.1,
        )
    ).astype(np.float32)
    agent = PPOAgent(config.OBSERVATION_SIZE, 4, 0.49, "cpu")
    before = agent.pretraining_error(observations, targets)
    metrics = agent.pretrain(observations, targets, epochs=40, learning_rate=3e-3)
    after = agent.pretraining_error(observations, targets)
    assert metrics["pretrain_loss"] == pytest.approx(after)
    assert after < before * 0.25


def test_kl_estimator_is_zero_for_same_policy_and_positive_for_shift() -> None:
    old = torch.tensor([0.0, -0.2, -1.0])
    assert approximate_kl_divergence(old, old).item() == pytest.approx(0.0)
    shifted = approximate_kl_divergence(old, old + 0.5)
    assert shifted.item() > 0.0
