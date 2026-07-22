import numpy as np

from physics_env.collision import GroundContactSolver
from physics_env.rigid_body import RigidBody


def test_ground_solver_prevents_persistent_penetration() -> None:
    body = RigidBody(
        mass=1.0,
        size=np.array([0.6, 0.1, 0.6]),
        position=np.array([0.0, 0.045, 0.0]),
        linear_velocity=np.array([0.0, -1.0, 0.0]),
    )
    solver = GroundContactSolver(friction=0.8, restitution=0.0, slop=0.002, iterations=8)
    solver.solve(body)
    assert body.world_vertices()[:, 1].min() >= -0.0020001
    assert body.linear_velocity[1] >= -1e-9
    assert len(solver.active_contact_indices) > 0


def test_ground_friction_reduces_horizontal_speed() -> None:
    body = RigidBody(
        mass=1.0,
        size=np.array([0.6, 0.1, 0.6]),
        position=np.array([0.0, 0.049, 0.0]),
        linear_velocity=np.array([2.0, -1.0, 0.0]),
    )
    solver = GroundContactSolver(friction=0.8, restitution=0.0, slop=0.002, iterations=8)
    solver.solve(body)
    assert abs(body.linear_velocity[0]) < 2.0
