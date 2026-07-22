import numpy as np
import torch

from physics_env.control import mix_control_actions


def test_zero_latent_control_maps_to_hover() -> None:
    motors = mix_control_actions(
        torch.zeros((1, 4)),
        hover_command=0.4905,
        collective_scale=0.25,
        differential_scale=0.12,
    )
    np.testing.assert_allclose(motors.numpy(), np.full((1, 4), 0.4905), atol=1e-7)


def test_latent_collective_and_pitch_have_physical_motor_patterns() -> None:
    collective = mix_control_actions(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), 0.49, 0.25, 0.12)
    pitched = mix_control_actions(torch.tensor([[0.0, 1.0, 0.0, 0.0]]), 0.49, 0.25, 0.12)
    assert torch.all(collective > 0.49)
    assert pitched[0, 0] < pitched[0, 2]
    assert pitched[0, 1] < pitched[0, 3]
    assert torch.all((pitched >= 0.0) & (pitched <= 1.0))


def test_mixer_rejects_non_four_axis_controls() -> None:
    with np.testing.assert_raises(ValueError):
        mix_control_actions(torch.zeros((2, 3)), 0.49, 0.25, 0.12)
