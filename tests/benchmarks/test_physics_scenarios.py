import numpy as np
import pytest

from env import DroneEnv
from tests.benchmarks.run import run_scenario, scenarios


@pytest.mark.benchmark
def test_long_hover_has_no_numerical_drift() -> None:
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=43)
    env.drone.motor_thrusts[:4].fill(env.drone.body.mass * 9.81 / 4.0)
    env.drone.motor_thrusts[4:].fill(0.0)
    start = env.drone.body.position.copy()
    for _ in range(2_000):
        env.step(env.drone.neutral_commands)
    assert np.linalg.norm(env.drone.body.position - start) < 1e-6
    assert abs(np.linalg.norm(env.drone.body.orientation) - 1.0) < 1e-12
    env.close()


@pytest.mark.benchmark
def test_control_scenarios_have_expected_rotation_axes() -> None:
    actions = scenarios()
    pitch = run_scenario("pitch", actions["pitch"], 20)
    roll = run_scenario("roll", actions["roll"], 20)
    yaw = run_scenario("yaw", actions["yaw"], 20)
    assert pitch["angular_speed"] > 0.01
    assert roll["angular_speed"] > 0.01
    assert yaw["angular_speed"] > 0.01
    assert (
        max(
            pitch["max_ground_penetration"],
            roll["max_ground_penetration"],
            yaw["max_ground_penetration"],
        )
        <= 0.00201
    )


@pytest.mark.benchmark
def test_free_fall_crashes_without_non_finite_state() -> None:
    result = run_scenario("free_fall", scenarios()["free_fall"], 600)
    assert result["terminated"] is True
    assert result["done_reason"] == "ground_contact"
    assert result["quaternion_norm_error"] < 1e-12
    assert result["max_ground_penetration"] <= 0.00201


@pytest.mark.benchmark
def test_headless_benchmark_reports_positive_throughput() -> None:
    result = run_scenario("hover", scenarios()["hover"], 100)
    assert result["physics_steps_per_second"] > 0.0
