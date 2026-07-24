import numpy as np
import torch

import config
from model import DroneActor, DroneCritic


def test_actor_exposes_six_bounded_motor_targets() -> None:
    initial_command = np.concatenate((np.full(4, 0.4905), np.full(2, 0.5)))
    actor = DroneActor(
        observation_size=config.OBSERVATION_SIZE,
        action_size=config.ACTION_SIZE,
        initial_motor_command=torch.as_tensor(initial_command, dtype=torch.float32),
    )
    assert actor.backbone[0].out_features == 256
    observations = torch.zeros((8, config.OBSERVATION_SIZE))
    motors = actor(observations)
    assert motors.shape == (8, config.ACTION_SIZE)
    assert torch.all((motors > 0.0) & (motors < 1.0))
    np.testing.assert_allclose(
        motors.detach().numpy(),
        np.tile(initial_command, (8, 1)),
        atol=1e-6,
    )

    distribution = actor.latent_distribution(observations)
    logits = distribution.sample()
    assert logits.shape == (8, config.ACTION_SIZE)
    assert torch.isfinite(distribution.log_prob(logits)).all()
    mean, standard_deviation, log_standard_deviation = actor.latent_parameters(observations)
    torch.testing.assert_close(mean, actor.latent_mean(observations))
    torch.testing.assert_close(standard_deviation.log(), log_standard_deviation)


def test_actor_deterministic_output_is_motor_thrust_not_control_axes() -> None:
    actor = DroneActor(
        observation_size=config.OBSERVATION_SIZE,
        action_size=config.ACTION_SIZE,
        initial_motor_command=torch.as_tensor(
            np.concatenate((np.full(4, 0.4905), np.full(2, 0.5))),
            dtype=torch.float32,
        ),
    )
    mean = actor.deterministic(torch.zeros((1, config.OBSERVATION_SIZE)))
    np.testing.assert_allclose(
        mean.detach().numpy(),
        np.array([[0.4905, 0.4905, 0.4905, 0.4905, 0.5, 0.5]]),
        atol=1e-6,
    )


def test_actor_reduces_exploration_smoothly_near_gate_plane() -> None:
    actor = DroneActor(observation_size=config.OBSERVATION_SIZE, action_size=config.ACTION_SIZE)
    observations = torch.zeros((2, config.OBSERVATION_SIZE))
    observations[0, 31] = (
        config.POLICY_EXPLORATION_PRECISE_DISTANCE
        / config.OBSERVATION_POSITION_SCALE
    )

    distribution = actor.latent_distribution(observations)
    standard_deviations = distribution.base_dist.scale.detach().numpy()
    _, parameter_standard_deviations, _ = actor.latent_parameters(observations)

    np.testing.assert_allclose(
        standard_deviations[0],
        np.full(config.ACTION_SIZE, config.POLICY_INITIAL_LATENT_STD),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        standard_deviations[1],
        np.full(
            config.ACTION_SIZE,
            config.POLICY_INITIAL_LATENT_STD
            * config.POLICY_NEAR_GATE_EXPLORATION_SCALE,
        ),
        atol=1e-7,
    )
    assert np.all(standard_deviations[1] < standard_deviations[0])
    np.testing.assert_allclose(
        parameter_standard_deviations.detach().numpy(),
        standard_deviations,
    )


def test_critic_returns_one_value_per_state() -> None:
    critic = DroneCritic(observation_size=config.OBSERVATION_SIZE)
    values = critic(torch.zeros((7, config.OBSERVATION_SIZE)))
    assert values.shape == (7,)
