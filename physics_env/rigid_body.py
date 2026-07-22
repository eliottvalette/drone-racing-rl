"""Generic rigid cuboid with force, torque and impulse integration."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from .math3d import as_vector3, integrate_quaternion, normalize_quaternion, quaternion_to_matrix


def cuboid_inertia(mass: float, size: NDArray[np.floating]) -> NDArray[np.float64]:
    """Return the inertia tensor of a solid cuboid around its center of mass."""
    dimensions = as_vector3(size)
    if mass <= 0.0 or not math.isfinite(mass):
        raise ValueError("mass must be finite and strictly positive")
    if np.any(dimensions <= 0.0):
        raise ValueError("All cuboid dimensions must be strictly positive")
    width, height, depth = dimensions
    return np.diag(
        [
            mass * (height**2 + depth**2) / 12.0,
            mass * (width**2 + depth**2) / 12.0,
            mass * (width**2 + height**2) / 12.0,
        ]
    ).astype(np.float64)


class RigidBody:
    """A single rigid cuboid whose position is its center of mass."""

    def __init__(
        self,
        mass: float,
        size: NDArray[np.floating],
        position: NDArray[np.floating],
        orientation: NDArray[np.floating] | None = None,
        linear_velocity: NDArray[np.floating] | None = None,
        angular_velocity: NDArray[np.floating] | None = None,
    ) -> None:
        self.mass = float(mass)
        self.size = as_vector3(size)
        self.inertia_body = cuboid_inertia(self.mass, self.size)
        self.inverse_inertia_body = np.linalg.inv(self.inertia_body)
        self.position = as_vector3(position)
        self.orientation = normalize_quaternion(
            np.array([1.0, 0.0, 0.0, 0.0]) if orientation is None else orientation
        )
        self.linear_velocity = as_vector3(
            np.zeros(3) if linear_velocity is None else linear_velocity
        )
        self.angular_velocity = as_vector3(
            np.zeros(3) if angular_velocity is None else angular_velocity
        )
        self.force_accumulator = np.zeros(3, dtype=np.float64)
        self.torque_accumulator = np.zeros(3, dtype=np.float64)

    @property
    def rotation_matrix(self) -> NDArray[np.float64]:
        return quaternion_to_matrix(self.orientation)

    @property
    def inertia_world(self) -> NDArray[np.float64]:
        rotation = self.rotation_matrix
        return rotation @ self.inertia_body @ rotation.T

    @property
    def inverse_inertia_world(self) -> NDArray[np.float64]:
        rotation = self.rotation_matrix
        return rotation @ self.inverse_inertia_body @ rotation.T

    def apply_force(
        self,
        force_world: NDArray[np.floating],
        point_world: NDArray[np.floating] | None = None,
    ) -> None:
        force = as_vector3(force_world)
        self.force_accumulator += force
        if point_world is not None:
            lever = as_vector3(point_world) - self.position
            self.torque_accumulator += np.cross(lever, force)

    def apply_torque(self, torque_world: NDArray[np.floating]) -> None:
        self.torque_accumulator += as_vector3(torque_world)

    def apply_impulse(
        self,
        impulse_world: NDArray[np.floating],
        point_world: NDArray[np.floating],
    ) -> None:
        impulse = as_vector3(impulse_world)
        lever = as_vector3(point_world) - self.position
        self.linear_velocity += impulse / self.mass
        self.angular_velocity += self.inverse_inertia_world @ np.cross(lever, impulse)

    def point_velocity(self, point_world: NDArray[np.floating]) -> NDArray[np.float64]:
        lever = as_vector3(point_world) - self.position
        return self.linear_velocity + np.cross(self.angular_velocity, lever)

    def clear_accumulators(self) -> None:
        self.force_accumulator.fill(0.0)
        self.torque_accumulator.fill(0.0)

    def integrate(
        self,
        dt: float,
        gravity: NDArray[np.floating],
        linear_drag: float = 0.0,
        angular_drag: float = 0.0,
    ) -> None:
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError("dt must be finite and strictly positive")
        if linear_drag < 0.0 or angular_drag < 0.0:
            raise ValueError("Drag coefficients cannot be negative")

        net_force = self.force_accumulator + self.mass * as_vector3(gravity)
        net_force -= linear_drag * self.linear_velocity
        self.linear_velocity += (net_force / self.mass) * dt
        self.position += self.linear_velocity * dt

        inertia_world = self.inertia_world
        gyroscopic = np.cross(self.angular_velocity, inertia_world @ self.angular_velocity)
        net_torque = self.torque_accumulator - gyroscopic - angular_drag * self.angular_velocity
        self.angular_velocity += (self.inverse_inertia_world @ net_torque) * dt
        self.orientation = integrate_quaternion(self.orientation, self.angular_velocity, dt)
        self.clear_accumulators()

    def local_vertices(self) -> NDArray[np.float64]:
        half = self.size / 2.0
        return np.array(
            [
                [x, y, z]
                for x in (-half[0], half[0])
                for y in (-half[1], half[1])
                for z in (-half[2], half[2])
            ],
            dtype=np.float64,
        )

    def world_vertices(self) -> NDArray[np.float64]:
        return self.local_vertices() @ self.rotation_matrix.T + self.position

    def is_finite(self) -> bool:
        return all(
            np.all(np.isfinite(value))
            for value in (
                self.position,
                self.orientation,
                self.linear_velocity,
                self.angular_velocity,
            )
        )
