"""Quadrotor force model composed around a generic rigid body."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from .rigid_body import RigidBody


class Drone:
    """Four fixed-pitch rotors mounted at the corners of a square chassis."""

    def __init__(
        self,
        body: RigidBody,
        arm_offset: float,
        rotor_height: float,
        max_thrust: float,
        motor_time_constant: float,
        yaw_torque_coefficient: float,
    ) -> None:
        positive_values = (arm_offset, rotor_height, max_thrust, motor_time_constant)
        if any(value <= 0.0 or not math.isfinite(value) for value in positive_values):
            raise ValueError("Geometry, thrust and motor time constant must be positive and finite")
        if yaw_torque_coefficient < 0.0 or not math.isfinite(yaw_torque_coefficient):
            raise ValueError("yaw_torque_coefficient must be finite and non-negative")

        self.body = body
        self.max_thrust = float(max_thrust)
        self.motor_time_constant = float(motor_time_constant)
        self.yaw_torque_coefficient = float(yaw_torque_coefficient)
        self.rotor_positions_body = np.array(
            [
                [-arm_offset, rotor_height, arm_offset],
                [arm_offset, rotor_height, arm_offset],
                [arm_offset, rotor_height, -arm_offset],
                [-arm_offset, rotor_height, -arm_offset],
            ],
            dtype=np.float64,
        )
        self.rotor_x_offsets = self.rotor_positions_body[:, 0]
        self.rotor_z_offsets = self.rotor_positions_body[:, 2]
        self.spin_directions = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
        self.motor_commands = np.zeros(4, dtype=np.float64)
        self.motor_thrusts = np.zeros(4, dtype=np.float64)

    @property
    def hover_command(self) -> float:
        return float(np.clip(self.body.mass * 9.81 / (4.0 * self.max_thrust), 0.0, 1.0))

    def set_motor_commands(self, commands: NDArray[np.floating]) -> None:
        command_array = np.asarray(commands, dtype=np.float64)
        if command_array.shape != (4,):
            raise ValueError(f"Expected four motor commands, got shape {command_array.shape}")
        if not np.all(np.isfinite(command_array)):
            raise ValueError("Motor commands must be finite")
        self.motor_commands = np.clip(command_array, 0.0, 1.0)

    def update_motors(self, dt: float) -> None:
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError("dt must be finite and strictly positive")
        target = self.motor_commands * self.max_thrust
        response = 1.0 - math.exp(-dt / self.motor_time_constant)
        self.motor_thrusts += (target - self.motor_thrusts) * response
        self.motor_thrusts = np.clip(self.motor_thrusts, 0.0, self.max_thrust)

    def apply_propulsion(self) -> None:
        rotation = self.body.rotation_matrix
        local_up = rotation[:, 1]
        total_thrust = float(np.sum(self.motor_thrusts))
        torque_body = np.array(
            [
                -float(self.rotor_z_offsets @ self.motor_thrusts),
                self.yaw_torque_coefficient
                * float(self.spin_directions @ self.motor_thrusts),
                float(self.rotor_x_offsets @ self.motor_thrusts),
            ],
            dtype=np.float64,
        )
        self.body.apply_force_and_torque_trusted(
            local_up * total_thrust,
            rotation @ torque_body,
        )

    def reset(self) -> None:
        self.motor_commands.fill(0.0)
        self.motor_thrusts.fill(0.0)
