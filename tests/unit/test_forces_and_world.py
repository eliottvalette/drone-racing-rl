import numpy as np
import pytest

from physics_env.collision import GroundContactSolver
from physics_env.forces import PointForce
from physics_env.rigid_body import RigidBody
from physics_env.world import PhysicsWorld


def test_point_force_delegates_force_and_torque_to_body() -> None:
    body = RigidBody(1.0, np.ones(3), np.zeros(3))
    point_force = PointForce(force=np.array([0.0, 2.0, 0.0]), point=np.array([1.0, 0.0, 0.0]))
    point_force.apply(body)
    np.testing.assert_allclose(body.force_accumulator, [0.0, 2.0, 0.0])
    np.testing.assert_allclose(body.torque_accumulator, [0.0, 0.0, 2.0])


def test_world_rejects_non_positive_timestep() -> None:
    body = RigidBody(1.0, np.ones(3), np.zeros(3))
    solver = GroundContactSolver(0.5, 0.0, 0.001, 1)
    with pytest.raises(ValueError):
        PhysicsWorld(body, solver, 0.0, np.zeros(3))
