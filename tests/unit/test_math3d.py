import numpy as np
import pytest

from physics_env.math3d import (
    cross3,
    integrate_quaternion,
    quaternion_from_euler,
    quaternion_to_matrix,
)


def test_identity_quaternion_produces_identity_matrix() -> None:
    matrix = quaternion_to_matrix(np.array([1.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(matrix, np.eye(3), atol=1e-12)


def test_quaternion_rotation_matrix_is_orthonormal() -> None:
    quaternion = quaternion_from_euler(0.3, -0.4, 0.7)
    matrix = quaternion_to_matrix(quaternion)
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)
    assert np.linalg.det(matrix) == pytest.approx(1.0, abs=1e-12)


def test_quaternion_integration_preserves_norm() -> None:
    quaternion = quaternion_from_euler(0.2, 0.1, -0.3)
    for _ in range(10_000):
        quaternion = integrate_quaternion(
            quaternion,
            angular_velocity_world=np.array([0.4, -0.2, 0.3]),
            dt=1.0 / 240.0,
        )
    assert np.linalg.norm(quaternion) == pytest.approx(1.0, abs=1e-12)


def test_cross3_matches_numpy_cross_for_valid_vectors() -> None:
    left = np.array([1.0, 2.0, 3.0])
    right = np.array([-4.0, 5.0, -6.0])
    np.testing.assert_allclose(cross3(left, right), np.cross(left, right))
