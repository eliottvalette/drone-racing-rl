"""Impulse-based collision against an infinite horizontal ground plane."""

from __future__ import annotations

import math

import numpy as np

from .rigid_body import RigidBody

GROUND_NORMAL = np.array([0.0, 1.0, 0.0], dtype=np.float64)


class GroundContactSolver:
    """Sequential normal/friction impulse solver for cuboid vertices."""

    def __init__(
        self,
        friction: float,
        restitution: float,
        slop: float,
        iterations: int,
        contact_threshold: float = 0.002,
    ) -> None:
        if friction < 0.0 or not math.isfinite(friction):
            raise ValueError("friction must be finite and non-negative")
        if not 0.0 <= restitution <= 1.0:
            raise ValueError("restitution must be between zero and one")
        if slop < 0.0 or contact_threshold < 0.0:
            raise ValueError("Contact margins must be non-negative")
        if iterations < 1:
            raise ValueError("iterations must be positive")
        self.friction = float(friction)
        self.restitution = float(restitution)
        self.slop = float(slop)
        self.iterations = int(iterations)
        self.contact_threshold = float(contact_threshold)
        self.active_contact_indices = np.empty(0, dtype=np.int64)

    def solve(self, body: RigidBody) -> None:
        vertices = body.world_vertices()
        indices = np.flatnonzero(vertices[:, 1] <= self.contact_threshold)
        self.active_contact_indices = indices.astype(np.int64)
        if indices.size == 0:
            return

        for _ in range(self.iterations):
            vertices = body.world_vertices()
            for index in indices:
                point = vertices[index]
                velocity = body.point_velocity(point)
                normal_speed = float(velocity @ GROUND_NORMAL)
                if normal_speed >= 0.0:
                    continue
                lever = point - body.position
                cross_normal = np.cross(lever, GROUND_NORMAL)
                denominator = 1.0 / body.mass + float(
                    GROUND_NORMAL @ np.cross(body.inverse_inertia_world @ cross_normal, lever)
                )
                if denominator <= 1e-12:
                    continue
                normal_impulse_magnitude = -(1.0 + self.restitution) * normal_speed / denominator
                body.apply_impulse(GROUND_NORMAL * normal_impulse_magnitude, point)

                post_velocity = body.point_velocity(point)
                tangent = post_velocity - GROUND_NORMAL * float(post_velocity @ GROUND_NORMAL)
                tangent_speed = float(np.linalg.norm(tangent))
                if tangent_speed <= 1e-12:
                    continue
                tangent_direction = tangent / tangent_speed
                cross_tangent = np.cross(lever, tangent_direction)
                tangent_denominator = 1.0 / body.mass + float(
                    tangent_direction @ np.cross(body.inverse_inertia_world @ cross_tangent, lever)
                )
                if tangent_denominator <= 1e-12:
                    continue
                tangent_magnitude = min(
                    tangent_speed / tangent_denominator,
                    self.friction * normal_impulse_magnitude,
                )
                body.apply_impulse(-tangent_direction * tangent_magnitude, point)

        deepest = float(body.world_vertices()[:, 1].min())
        penetration = max(0.0, -deepest)
        if penetration > self.slop:
            body.position[1] += penetration - self.slop
        if -1e-5 < body.linear_velocity[1] < 0.0:
            body.linear_velocity[1] = 0.0
