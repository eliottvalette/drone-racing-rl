import numpy as np
import pytest

from physics_env.rigid_body import RigidBody, cuboid_inertia


def make_body() -> RigidBody:
    return RigidBody(
        mass=2.0,
        size=np.array([2.0, 1.0, 4.0]),
        position=np.array([0.0, 3.0, 0.0]),
    )


def test_cuboid_inertia_matches_closed_form() -> None:
    inertia = cuboid_inertia(2.0, np.array([2.0, 1.0, 4.0]))
    expected = np.diag(
        [
            2.0 * (1.0**2 + 4.0**2) / 12.0,
            2.0 * (2.0**2 + 4.0**2) / 12.0,
            2.0 * (2.0**2 + 1.0**2) / 12.0,
        ]
    )
    np.testing.assert_allclose(inertia, expected)


def test_force_at_center_changes_linear_not_angular_velocity() -> None:
    body = make_body()
    body.apply_force(np.array([4.0, 0.0, 0.0]))
    body.integrate(0.5, gravity=np.zeros(3))
    np.testing.assert_allclose(body.linear_velocity, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(body.angular_velocity, np.zeros(3))


def test_off_center_force_generates_cross_product_torque() -> None:
    body = make_body()
    point = body.position + np.array([0.0, 0.0, 1.0])
    body.apply_force(np.array([2.0, 0.0, 0.0]), point_world=point)
    np.testing.assert_allclose(body.torque_accumulator, [0.0, 2.0, 0.0])


def test_combined_force_and_torque_matches_separate_accumulation() -> None:
    separate = make_body()
    combined = make_body()
    force = np.array([1.0, 2.0, 3.0])
    torque = np.array([-0.5, 0.25, 0.75])

    separate.apply_force(force)
    separate.apply_torque(torque)
    combined.apply_force_and_torque(force, torque)

    np.testing.assert_allclose(combined.force_accumulator, separate.force_accumulator)
    np.testing.assert_allclose(combined.torque_accumulator, separate.torque_accumulator)


def test_local_vertices_are_cached_but_not_externally_mutable() -> None:
    body = make_body()
    vertices = body.local_vertices()
    vertices.fill(99.0)
    assert not np.all(body.local_vertices() == 99.0)


def test_semi_implicit_free_fall_matches_discrete_solution() -> None:
    body = make_body()
    dt = 1.0 / 240.0
    steps = 240
    for _ in range(steps):
        body.integrate(dt, gravity=np.array([0.0, -9.81, 0.0]))
    expected_y = 3.0 - 9.81 * dt**2 * steps * (steps + 1) / 2.0
    assert body.position[1] == pytest.approx(expected_y, abs=1e-11)
    assert body.linear_velocity[1] == pytest.approx(-9.81, abs=1e-11)


def test_free_fall_error_converges_when_timestep_is_halved() -> None:
    def simulate(dt: float) -> float:
        body = make_body()
        for _ in range(round(1.0 / dt)):
            body.integrate(dt, gravity=np.array([0.0, -9.81, 0.0]))
        return abs(body.position[1] - (3.0 - 0.5 * 9.81))

    coarse_error = simulate(1.0 / 60.0)
    fine_error = simulate(1.0 / 120.0)
    assert fine_error == pytest.approx(coarse_error / 2.0, rel=1e-10)


def test_invalid_mass_and_size_are_rejected() -> None:
    with pytest.raises(ValueError):
        RigidBody(mass=0.0, size=np.ones(3), position=np.zeros(3))
    with pytest.raises(ValueError):
        RigidBody(mass=1.0, size=np.array([1.0, -1.0, 1.0]), position=np.zeros(3))
