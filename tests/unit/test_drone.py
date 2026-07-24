import numpy as np
import pytest

from physics_env.drone import Drone
from physics_env.rigid_body import RigidBody


def make_drone() -> Drone:
    body = RigidBody(
        mass=1.2,
        size=np.array([0.6, 0.08, 0.6]),
        position=np.array([0.0, 1.5, 0.0]),
    )
    return Drone(
        body=body,
        arm_offset=0.25,
        rotor_height=0.06,
        max_thrust=6.0,
        side_thruster_offset=0.34,
        max_side_thrust=1.8,
        motor_time_constant=0.08,
        yaw_torque_coefficient=0.02,
    )


def test_motor_commands_are_clipped_and_shape_checked() -> None:
    drone = make_drone()
    drone.set_motor_commands(np.array([-1.0, 0.25, 0.75, 2.0, 0.4, 0.6]))
    np.testing.assert_allclose(drone.motor_commands, [0.0, 0.25, 0.75, 1.0, 0.4, 0.6])
    with pytest.raises(ValueError):
        drone.set_motor_commands(np.ones(4))
    with pytest.raises(ValueError):
        drone.set_motor_commands(np.array([0.0, np.nan, 0.0, 0.0, 0.5, 0.5]))


def test_motor_response_uses_exact_first_order_solution() -> None:
    drone = make_drone()
    drone.set_motor_commands(np.ones(6))
    drone.update_motors(0.08)
    expected = 6.0 * (1.0 - np.exp(-1.0))
    expected_side = 1.8 * (1.0 - np.exp(-1.0))
    np.testing.assert_allclose(drone.motor_thrusts[:4], np.full(4, expected), atol=1e-12)
    np.testing.assert_allclose(drone.motor_thrusts[4:], np.full(2, expected_side), atol=1e-12)


def test_hover_thrust_exactly_cancels_gravity() -> None:
    drone = make_drone()
    drone.motor_thrusts[:4].fill(drone.body.mass * 9.81 / 4.0)
    drone.motor_thrusts[4:].fill(0.0)
    drone.apply_propulsion()
    drone.body.integrate(1.0 / 240.0, gravity=np.array([0.0, -9.81, 0.0]))
    np.testing.assert_allclose(drone.body.linear_velocity, np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(drone.body.angular_velocity, np.zeros(3), atol=1e-12)


def test_symmetric_thrust_cancels_all_torques() -> None:
    drone = make_drone()
    drone.motor_thrusts[:4].fill(3.0)
    drone.motor_thrusts[4:].fill(0.0)
    drone.apply_propulsion()
    np.testing.assert_allclose(drone.body.torque_accumulator, np.zeros(3), atol=1e-12)


def test_front_pair_generates_pitch_with_no_roll() -> None:
    drone = make_drone()
    drone.motor_thrusts[:] = [4.0, 4.0, 1.0, 1.0, 0.0, 0.0]
    drone.apply_propulsion()
    assert drone.body.torque_accumulator[0] < 0.0
    assert drone.body.torque_accumulator[2] == pytest.approx(0.0, abs=1e-12)


def test_cw_ccw_imbalance_generates_yaw_only() -> None:
    drone = make_drone()
    drone.motor_thrusts[:] = [4.0, 1.0, 4.0, 1.0, 0.0, 0.0]
    drone.apply_propulsion()
    assert drone.body.torque_accumulator[1] > 0.0
    assert drone.body.torque_accumulator[0] == pytest.approx(0.0, abs=1e-12)
    assert drone.body.torque_accumulator[2] == pytest.approx(0.0, abs=1e-12)


def test_side_thrusters_generate_opposing_yaw_when_individually_fired() -> None:
    drone = make_drone()
    drone.motor_thrusts[:] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    drone.apply_propulsion()
    left_yaw = drone.body.torque_accumulator[1]

    drone.body.clear_accumulators()
    drone.motor_thrusts[:] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    drone.apply_propulsion()
    right_yaw = drone.body.torque_accumulator[1]

    assert left_yaw > 0.0
    assert right_yaw < 0.0
    assert abs(left_yaw) == pytest.approx(abs(right_yaw), rel=1e-12)
