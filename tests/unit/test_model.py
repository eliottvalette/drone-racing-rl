import numpy as np
import torch

import config
from model import DroneActor, DroneCritic


def test_actor_exposes_four_bounded_motor_thrust_targets() -> None:
    actor = DroneActor(
        observation_size=config.OBSERVATION_SIZE,
        action_size=4,
        initial_motor_command=0.4905,
    )
    assert actor.backbone[0].out_features == 256
    observations = torch.zeros((8, config.OBSERVATION_SIZE))
    motors = actor(observations)
    assert motors.shape == (8, 4)
    assert torch.all((motors > 0.0) & (motors < 1.0))
    np.testing.assert_allclose(motors.detach().numpy(), np.full((8, 4), 0.4905), atol=1e-6)

    distribution = actor.latent_distribution(observations)
    logits = distribution.sample()
    assert logits.shape == (8, 4)
    assert torch.isfinite(distribution.log_prob(logits)).all()


def test_actor_deterministic_output_is_motor_thrust_not_control_axes() -> None:
    actor = DroneActor(
        observation_size=config.OBSERVATION_SIZE,
        action_size=4,
        initial_motor_command=0.4905,
    )
    mean = actor.deterministic(torch.zeros((1, config.OBSERVATION_SIZE)))
    np.testing.assert_allclose(mean.detach().numpy(), np.full((1, 4), 0.4905), atol=1e-6)


def test_actor_has_learnable_bounded_initial_standard_deviation() -> None:
    actor = DroneActor(observation_size=config.OBSERVATION_SIZE, action_size=4)
    distribution = actor.latent_distribution(torch.zeros((1, config.OBSERVATION_SIZE)))
    standard_deviation = distribution.base_dist.scale.detach().numpy()[0]
    assert np.all(standard_deviation >= 0.02)
    assert np.all(standard_deviation <= 0.25)


def test_critic_returns_one_value_per_state() -> None:
    critic = DroneCritic(observation_size=config.OBSERVATION_SIZE)
    values = critic(torch.zeros((7, config.OBSERVATION_SIZE)))
    assert values.shape == (7,)
