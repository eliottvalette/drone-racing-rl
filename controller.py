"""Physics-informed teacher used only for supervised policy initialization."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

import config


def racing_latent_action(
    observation: NDArray[np.floating],
    hover_command: float,
) -> NDArray[np.float32]:
    """Return a direction-aware racing command from the public observation."""
    state = np.asarray(observation, dtype=np.float64)
    if state.shape != (config.OBSERVATION_SIZE,) or not np.all(np.isfinite(state)):
        raise ValueError(f"Expected a finite ({config.OBSERVATION_SIZE},) observation")

    target_local = state[0:3] * config.OBSERVATION_POSITION_SCALE
    gate_normal_local = state[3:6]
    local_velocity = state[18:21] * config.OBSERVATION_LINEAR_SPEED_SCALE
    world_up_local = state[21:24]
    local_angular_velocity = state[24:27] * config.OBSERVATION_ANGULAR_SPEED_SCALE

    lookahead_local = target_local + gate_normal_local * config.GATE_EXIT_LOOKAHEAD
    direction_norm = max(float(np.linalg.norm(lookahead_local)), 1e-8)
    desired_velocity = config.TEACHER_TARGET_SPEED * lookahead_local / direction_norm
    desired_acceleration = (
        config.TEACHER_POSITION_GAIN * lookahead_local
        + config.TEACHER_VELOCITY_GAIN * (desired_velocity - local_velocity)
    )
    acceleration_norm = float(np.linalg.norm(desired_acceleration))
    if acceleration_norm > config.TEACHER_MAX_ACCELERATION:
        desired_acceleration *= config.TEACHER_MAX_ACCELERATION / acceleration_norm
    gravity_local = -world_up_local * float(np.linalg.norm(config.GRAVITY))
    desired_force = config.BODY_MASS * (desired_acceleration - gravity_local)
    force_norm = max(float(np.linalg.norm(desired_force)), 1e-8)
    desired_up = desired_force / force_norm
    collective = force_norm / (4.0 * config.MAX_THRUST)

    desired_torque_body = (
        config.TEACHER_ATTITUDE_GAIN * np.cross(np.array([0.0, 1.0, 0.0]), desired_up)
        - config.TEACHER_ANGULAR_VELOCITY_GAIN * local_angular_velocity
    )

    collective_ratio = (collective - hover_command) / config.MAX_COLLECTIVE_ADJUSTMENT
    torque_gain = 4.0 * config.ARM_OFFSET * config.MAX_THRUST
    yaw_gain = 4.0 * config.YAW_TORQUE_COEFFICIENT * config.MAX_THRUST
    bounded_axes = np.array(
        [
            collective_ratio,
            desired_torque_body[0] / torque_gain / config.MAX_DIFFERENTIAL_THRUST,
            desired_torque_body[2] / torque_gain / config.MAX_DIFFERENTIAL_THRUST,
            desired_torque_body[1] / yaw_gain / config.MAX_DIFFERENTIAL_THRUST,
        ],
        dtype=np.float64,
    )
    return np.arctanh(np.clip(bounded_axes, -0.95, 0.95)).astype(np.float32)
