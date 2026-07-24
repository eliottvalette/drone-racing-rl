"""Physics-informed teacher used only for supervised policy initialization."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

import config


def _validated_state(
    observation: NDArray[np.floating],
) -> NDArray[np.float64]:
    state = np.asarray(observation, dtype=np.float64)
    if state.shape != (config.OBSERVATION_SIZE,) or not np.all(np.isfinite(state)):
        raise ValueError(f"Expected a finite ({config.OBSERVATION_SIZE},) observation")
    return state


def _smoothstep(value: float) -> float:
    clipped = float(np.clip(value, 0.0, 1.0))
    return clipped * clipped * (3.0 - 2.0 * clipped)


def teacher_lookahead_target(
    observation: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Blend the current gate exit toward the next gate's entry point."""
    state = _validated_state(observation)
    target_local = state[0:3] * config.OBSERVATION_POSITION_SCALE
    gate_normal_local = state[3:6]
    next_gate_offset_local = state[6:9] * config.OBSERVATION_POSITION_SCALE
    next_gate_normal_local = state[9:12]

    current_exit = target_local + gate_normal_local * config.GATE_EXIT_LOOKAHEAD
    next_entry = (
        target_local
        + next_gate_offset_local
        - next_gate_normal_local * config.GATE_SPAWN_DISTANCE
    )
    outgoing = next_entry - current_exit
    outgoing_norm = float(np.linalg.norm(outgoing))
    if outgoing_norm <= 1e-8:
        outgoing = gate_normal_local
        outgoing_norm = max(float(np.linalg.norm(outgoing)), 1e-8)
    outgoing /= outgoing_norm

    plane_distance = abs(float(state[31])) * config.OBSERVATION_POSITION_SCALE
    proximity = _smoothstep(
        1.0 - plane_distance / config.TEACHER_ANTICIPATION_START_DISTANCE
    )
    radial_ratio = max(float(state[32]), 0.0)
    centering = _smoothstep(
        1.0 - radial_ratio / config.TEACHER_ANTICIPATION_MAX_RADIAL_RATIO
    )
    anticipation = proximity * centering * config.TEACHER_ANTICIPATION_DISTANCE

    signed_distance = float(state[31]) * config.OBSERVATION_POSITION_SCALE
    body_offset_from_gate = -target_local
    body_in_gate_plane = body_offset_from_gate - signed_distance * gate_normal_local
    center_correction = -config.TEACHER_GATE_LOCAL_CORRECTION_GAIN * body_in_gate_plane
    gate_local_offset = float(np.hypot(state[35], state[36]))
    correction_weight = _smoothstep(min(gate_local_offset / 0.8, 1.0))
    return current_exit + outgoing * anticipation + center_correction * correction_weight


def teacher_target_speed(observation: NDArray[np.floating]) -> float:
    """Return a lower target speed for sharp upcoming turns."""
    state = _validated_state(observation)
    turn_fraction = min(abs(float(state[42])), 1.0)
    slowdown = _smoothstep(turn_fraction)
    return float(
        config.TEACHER_TARGET_SPEED
        - (config.TEACHER_TARGET_SPEED - config.TEACHER_MIN_TURN_SPEED) * slowdown
    )


def racing_motor_action(
    observation: NDArray[np.floating],
    hover_command: float,
) -> NDArray[np.float32]:
    """Return six direction-aware physical motor targets in ``[0, 1]``."""
    state = _validated_state(observation)

    local_velocity = state[18:21] * config.OBSERVATION_LINEAR_SPEED_SCALE
    world_up_local = state[21:24]
    local_angular_velocity = state[24:27] * config.OBSERVATION_ANGULAR_SPEED_SCALE
    lookahead_local = teacher_lookahead_target(state)
    direction_norm = max(float(np.linalg.norm(lookahead_local)), 1e-8)
    desired_velocity = teacher_target_speed(state) * lookahead_local / direction_norm
    gate_normal_local = state[3:6]
    lateral_velocity = local_velocity - (local_velocity @ gate_normal_local) * gate_normal_local
    desired_velocity -= config.TEACHER_LATERAL_VELOCITY_DAMPING * lateral_velocity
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
    desired_yaw_torque = (
        desired_torque_body[1] + config.TEACHER_YAW_ALIGNMENT_GAIN * float(state[48])
    )
    desired_torque_body[1] = 0.0

    collective_ratio = (
        collective - hover_command
    ) / config.TEACHER_MAX_COLLECTIVE_ADJUSTMENT
    torque_gain = 4.0 * config.ARM_OFFSET * config.MAX_THRUST
    yaw_gain = 4.0 * config.YAW_TORQUE_COEFFICIENT * config.MAX_THRUST
    bounded_axes = np.array(
        [
            collective_ratio,
            desired_torque_body[0] / torque_gain / config.TEACHER_MAX_DIFFERENTIAL_THRUST,
            desired_torque_body[2] / torque_gain / config.TEACHER_MAX_DIFFERENTIAL_THRUST,
            desired_torque_body[1] / yaw_gain / config.TEACHER_MAX_DIFFERENTIAL_THRUST,
        ],
        dtype=np.float64,
    )
    collective_offset, pitch, roll, yaw = np.clip(bounded_axes, -0.95, 0.95) * np.array(
        [
            config.TEACHER_MAX_COLLECTIVE_ADJUSTMENT,
            config.TEACHER_MAX_DIFFERENTIAL_THRUST,
            config.TEACHER_MAX_DIFFERENTIAL_THRUST,
            config.TEACHER_MAX_DIFFERENTIAL_THRUST,
        ]
    )
    collective_target = hover_command + collective_offset
    motors = np.array(
        [
            collective_target - pitch - roll + yaw,
            collective_target - pitch + roll - yaw,
            collective_target + pitch + roll + yaw,
            collective_target + pitch - roll - yaw,
        ],
        dtype=np.float64,
    )
    side_acceleration = float(
        np.clip(
            desired_acceleration[2],
            -config.TEACHER_MAX_SIDE_ACCELERATION,
            config.TEACHER_MAX_SIDE_ACCELERATION,
        )
    )
    side_common = (
        config.BODY_MASS
        * side_acceleration
        / (4.0 * config.MAX_SIDE_THRUST)
    )
    side_yaw = float(
        np.clip(
            desired_yaw_torque
            / (4.0 * config.SIDE_THRUSTER_OFFSET * config.MAX_SIDE_THRUST),
            -config.TEACHER_MAX_SIDE_YAW_COMMAND,
            config.TEACHER_MAX_SIDE_YAW_COMMAND,
        )
    )
    side_thrusters = np.array(
        [
            0.5 + side_common + side_yaw,
            0.5 + side_common - side_yaw,
        ],
        dtype=np.float64,
    )
    return np.clip(np.concatenate((motors, side_thrusters)), 0.0, 1.0).astype(np.float32)
