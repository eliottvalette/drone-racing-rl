import numpy as np
import torch

import config
from model import DroneActor, DroneCritic


def test_actor_distribution_samples_four_finite_latent_actions() -> None:
    actor = DroneActor(observation_size=config.OBSERVATION_SIZE, action_size=4)
    assert actor.backbone[0].out_features == 256
    distribution = actor.distribution(torch.zeros((8, config.OBSERVATION_SIZE)))
    actions = distribution.sample()
    assert actions.shape == (8, 4)
    assert torch.isfinite(actions).all()
    assert torch.isfinite(distribution.log_prob(actions)).all()


def test_actor_deterministic_mean_starts_at_neutral_residual() -> None:
    actor = DroneActor(observation_size=config.OBSERVATION_SIZE, action_size=4)
    mean = actor.deterministic(torch.zeros((1, config.OBSERVATION_SIZE)))
    np.testing.assert_array_equal(mean.detach().numpy(), np.zeros((1, 4)))


def test_actor_has_learnable_bounded_initial_standard_deviation() -> None:
    actor = DroneActor(observation_size=config.OBSERVATION_SIZE, action_size=4)
    distribution = actor.distribution(torch.zeros((1, config.OBSERVATION_SIZE)))
    standard_deviation = distribution.base_dist.scale.detach().numpy()[0]
    assert np.all(standard_deviation >= 0.02)
    assert np.all(standard_deviation <= 0.25)


def test_critic_returns_one_value_per_state() -> None:
    critic = DroneCritic(observation_size=config.OBSERVATION_SIZE)
    values = critic(torch.zeros((7, config.OBSERVATION_SIZE)))
    assert values.shape == (7,)
