"""Generic rigid cuboid with force, torque and impulse integration."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from .math3d import (
    as_vector3,
    cross3,
    integrate_quaternion_trusted,
    normalize_quaternion,
    quaternion_components_to_matrix,
)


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
        self._local_vertices = self._build_local_vertices()
        self._rotation_matrix = np.eye(3, dtype=np.float64)
        self._inertia_world = np.eye(3, dtype=np.float64)
        self._inverse_inertia_world = np.eye(3, dtype=np.float64)
        self._orientation_cache_dirty = True
        self._refresh_orientation_cache()

    def _build_local_vertices(self) -> NDArray[np.float64]:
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

    def _refresh_orientation_cache(self) -> None:
        if not self._orientation_cache_dirty:
            return
        rotation = quaternion_components_to_matrix(
            float(self.orientation[0]),
            float(self.orientation[1]),
            float(self.orientation[2]),
            float(self.orientation[3]),
        )
        self._rotation_matrix = rotation
        self._inertia_world = rotation @ self.inertia_body @ rotation.T
        self._inverse_inertia_world = rotation @ self.inverse_inertia_body @ rotation.T
        self._orientation_cache_dirty = False

    @property
    def rotation_matrix(self) -> NDArray[np.float64]:
        self._refresh_orientation_cache()
        return self._rotation_matrix

    @property
    def inertia_world(self) -> NDArray[np.float64]:
        self._refresh_orientation_cache()
        return self._inertia_world

    @property
    def inverse_inertia_world(self) -> NDArray[np.float64]:
        self._refresh_orientation_cache()
        return self._inverse_inertia_world

    def apply_force(
        self,
        force_world: NDArray[np.floating],
        point_world: NDArray[np.floating] | None = None,
    ) -> None:
        force = as_vector3(force_world)
        self.force_accumulator += force
        if point_world is not None:
            lever = as_vector3(point_world) - self.position
            self.torque_accumulator += cross3(lever, force)

    def apply_torque(self, torque_world: NDArray[np.floating]) -> None:
        self.torque_accumulator += as_vector3(torque_world)

    def apply_force_and_torque(
        self,
        force_world: NDArray[np.floating],
        torque_world: NDArray[np.floating],
    ) -> None:
        self.force_accumulator += as_vector3(force_world)
        self.torque_accumulator += as_vector3(torque_world)

    def apply_force_and_torque_trusted(
        self,
        force_world: NDArray[np.floating],
        torque_world: NDArray[np.floating],
    ) -> None:
        self.force_accumulator += force_world
        self.torque_accumulator += torque_world

    def apply_impulse(
        self,
        impulse_world: NDArray[np.floating],
        point_world: NDArray[np.floating],
    ) -> None:
        impulse = as_vector3(impulse_world)
        lever = as_vector3(point_world) - self.position
        self.linear_velocity += impulse / self.mass
        self.angular_velocity += self.inverse_inertia_world @ cross3(lever, impulse)

    def apply_impulse_trusted(
        self,
        impulse_world: NDArray[np.floating],
        point_world: NDArray[np.floating],
        inverse_inertia_world: NDArray[np.float64],
    ) -> None:
        lever = point_world - self.position
        self.linear_velocity += impulse_world / self.mass
        self.angular_velocity += inverse_inertia_world @ cross3(lever, impulse_world)

    def point_velocity(self, point_world: NDArray[np.floating]) -> NDArray[np.float64]:
        lever = as_vector3(point_world) - self.position
        return self.linear_velocity + cross3(self.angular_velocity, lever)

    def point_velocity_trusted(self, point_world: NDArray[np.floating]) -> NDArray[np.float64]:
        return self.linear_velocity + cross3(self.angular_velocity, point_world - self.position)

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

        self.integrate_trusted(
            dt,
            as_vector3(gravity),
            linear_drag,
            angular_drag,
        )

    def integrate_trusted(
        self,
        dt: float,
        gravity: NDArray[np.float64],
        linear_drag: float = 0.0,
        angular_drag: float = 0.0,
    ) -> None:
        net_force = self.force_accumulator + self.mass * gravity
        net_force -= linear_drag * self.linear_velocity
        self.linear_velocity += (net_force / self.mass) * dt
        self.position += self.linear_velocity * dt

        self._refresh_orientation_cache()
        inertia_world = self._inertia_world
        inverse_inertia_world = self._inverse_inertia_world
        gyroscopic = cross3(self.angular_velocity, inertia_world @ self.angular_velocity)
        net_torque = self.torque_accumulator - gyroscopic - angular_drag * self.angular_velocity
        self.angular_velocity += (inverse_inertia_world @ net_torque) * dt
        self.orientation = integrate_quaternion_trusted(
            self.orientation,
            self.angular_velocity,
            dt,
        )
        self._orientation_cache_dirty = True
        self.clear_accumulators()

    def local_vertices(self) -> NDArray[np.float64]:
        return self._local_vertices.copy()

    def world_vertices(self) -> NDArray[np.float64]:
        return self._local_vertices @ self.rotation_matrix.T + self.position

    def world_vertices_trusted(self) -> NDArray[np.float64]:
        self._refresh_orientation_cache()
        return self._local_vertices @ self._rotation_matrix.T + self.position

    def write_world_vertices_trusted(self, out: NDArray[np.float64]) -> None:
        self._refresh_orientation_cache()
        out[:] = self._local_vertices @ self._rotation_matrix.T + self.position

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
