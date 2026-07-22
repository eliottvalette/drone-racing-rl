"""Mapping from learned flight axes to physical rotor commands."""

from __future__ import annotations

import torch
from torch import Tensor


def mix_control_actions(
    controls: Tensor,
    hover_command: float,
    collective_scale: float,
    differential_scale: float,
) -> Tensor:
    """Map latent collective/pitch/roll/yaw residuals to four motors."""
    if controls.shape[-1] != 4:
        raise ValueError(f"Expected four control axes, got shape {tuple(controls.shape)}")
    bounded = torch.tanh(controls)
    collective = hover_command + bounded[..., 0] * collective_scale
    pitch = bounded[..., 1] * differential_scale
    roll = bounded[..., 2] * differential_scale
    yaw = bounded[..., 3] * differential_scale
    motors = torch.stack(
        (
            collective - pitch - roll + yaw,
            collective - pitch + roll - yaw,
            collective + pitch + roll + yaw,
            collective + pitch - roll - yaw,
        ),
        dim=-1,
    )
    return motors.clamp(0.0, 1.0)
