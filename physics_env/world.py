"""Fixed-step world orchestration."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from .collision import GroundContactSolver
from .math3d import as_vector3
from .rigid_body import RigidBody


class PhysicsWorld:
    """Integrate one body and resolve its contact with the ground."""

    def __init__(
        self,
        body: RigidBody,
        contact_solver: GroundContactSolver,
        dt: float,
        gravity: NDArray[np.floating],
        linear_drag: float = 0.0,
        angular_drag: float = 0.0,
    ) -> None:
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError("dt must be finite and strictly positive")
        self.body = body
        self.contact_solver = contact_solver
        self.dt = float(dt)
        self.gravity = as_vector3(gravity)
        self.linear_drag = float(linear_drag)
        self.angular_drag = float(angular_drag)

    def step(self) -> None:
        self.body.integrate_trusted(
            dt=self.dt,
            gravity=self.gravity,
            linear_drag=self.linear_drag,
            angular_drag=self.angular_drag,
        )
        self.contact_solver.solve(self.body)
