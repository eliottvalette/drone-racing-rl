import numpy as np
import pytest

import config
from env import ControlMode, DroneEnv, resolve_playback_checkpoint, toggle_control_mode


def test_reset_is_deterministic_and_observation_has_public_shape() -> None:
    env = DroneEnv(rendering=False, headless=True)
    first = env.reset(seed=43)
    env.step(np.ones(4) * 0.3)
    second = env.reset(seed=43)
    assert first.shape == (31,)
    assert first.dtype == np.float32
    np.testing.assert_allclose(first[-4:], np.full(4, env.hover_command), atol=1e-7)
    np.testing.assert_array_equal(first, second)
    env.close()


def test_step_returns_finite_gymnasium_style_contract() -> None:
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=1)
    observation, reward, terminated, truncated, info = env.step(np.ones(4) * env.hover_command)
    assert observation.shape == (31,)
    assert np.all(np.isfinite(observation))
    assert np.isfinite(reward)
    assert terminated is False
    assert truncated is False
    assert info["done_reason"] == "running"
    env.close()


def test_invalid_action_is_rejected() -> None:
    env = DroneEnv(rendering=False, headless=True)
    with pytest.raises(ValueError):
        env.step(np.ones(3))
    with pytest.raises(ValueError):
        env.step(np.array([0.0, 0.0, np.nan, 0.0]))
    env.close()


def test_equal_hover_commands_keep_level_drone_nearly_stationary() -> None:
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=43)
    env.drone.motor_thrusts.fill(env.drone.body.mass * 9.81 / 4.0)
    start = env.drone.body.position.copy()
    for _ in range(120):
        observation, _, terminated, _, _ = env.step(np.ones(4) * env.hover_command)
        assert not terminated
    assert np.linalg.norm(env.drone.body.position - start) < 1e-8
    np.testing.assert_allclose(observation[21:24], [0.0, 1.0, 0.0], atol=1e-8)
    env.close()


def test_observation_is_a_normalized_relative_three_gate_chain() -> None:
    env = DroneEnv(rendering=False, headless=True)
    observation = env.reset(seed=43)
    body = env.drone.body
    rotation = body.rotation_matrix
    current = env.course.target_gate
    following = env.course.next_gate
    future = env.course.next_next_gate

    np.testing.assert_allclose(
        observation[0:3],
        rotation.T @ (current.center - body.position) / config.OBSERVATION_POSITION_SCALE,
    )
    np.testing.assert_allclose(observation[3:6], rotation.T @ current.normal)
    np.testing.assert_allclose(
        observation[6:9],
        rotation.T @ (following.center - current.center)
        / config.OBSERVATION_POSITION_SCALE,
    )
    np.testing.assert_allclose(observation[9:12], rotation.T @ following.normal)
    np.testing.assert_allclose(
        observation[12:15],
        rotation.T @ (future.center - following.center)
        / config.OBSERVATION_POSITION_SCALE,
    )
    np.testing.assert_allclose(observation[15:18], rotation.T @ future.normal)
    np.testing.assert_allclose(
        observation[18:21],
        rotation.T @ body.linear_velocity / config.OBSERVATION_LINEAR_SPEED_SCALE,
    )
    world_up = -config.GRAVITY / np.linalg.norm(config.GRAVITY)
    np.testing.assert_allclose(observation[21:24], rotation.T @ world_up)
    np.testing.assert_allclose(
        observation[24:27],
        rotation.T @ body.angular_velocity / config.OBSERVATION_ANGULAR_SPEED_SCALE,
    )
    np.testing.assert_allclose(
        observation[27:31], env.drone.motor_thrusts / env.drone.max_thrust
    )
    env.close()


def test_observation_does_not_change_under_global_translation() -> None:
    env = DroneEnv(rendering=False, headless=True)
    original = env.reset(seed=43)
    translation = np.array([31.0, -7.0, 19.0])

    env.drone.body.position += translation
    for gate in env.course.gates:
        gate.center[:] += translation

    translated = env._observation()
    np.testing.assert_allclose(translated, original, atol=1e-7)
    env.close()


def test_termination_reasons_are_explicit() -> None:
    env = DroneEnv(rendering=False, headless=True)
    env.drone.body.position[0] = 21.0
    assert env._termination() == (True, "out_of_bounds")
    env.reset()
    env.inverted_steps = 15
    assert env._termination() == (True, "inverted")
    env.reset()
    env.drone.body.position[0] = np.nan
    assert env._termination() == (True, "non_finite")
    env.close()


def test_reverse_gate_crossing_terminates_episode_with_penalty() -> None:
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=43)
    gate = env.course.target_gate
    env.drone.body.position[:] = gate.center + gate.normal * 0.02
    env.drone.body.linear_velocity[:] = -gate.normal * 2.0

    _, reward, terminated, truncated, info = env.step(
        np.full(config.ACTION_SIZE, env.hover_command)
    )

    assert terminated
    assert not truncated
    assert info["done_reason"] == "reverse_crossing"
    assert info["invalid_crossings"] == 1
    assert info["target_gate"] == 0
    assert reward <= config.TERMINAL_PENALTY
    env.close()


def test_time_limit_sets_truncation_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    import config

    monkeypatch.setattr(config, "MAX_EPISODE_STEPS", 1)
    env = DroneEnv(rendering=False, headless=True)
    _, _, terminated, truncated, info = env.step(np.full(4, env.hover_command))
    assert not terminated
    assert truncated
    assert info["done_reason"] == "time_limit"
    env.close()


def test_reward_remains_finite_for_extreme_but_finite_motion() -> None:
    env = DroneEnv()
    env.drone.body.position[1] = 9.0
    env.drone.body.linear_velocity[:] = 100.0
    env.drone.body.angular_velocity[:] = 100.0
    reward = env._reward(np.ones(4), upright=-1.0, terminated=False)
    assert np.isfinite(reward)
    env.close()


def test_reset_randomization_is_seeded_and_curriculum_scaled() -> None:
    env = DroneEnv()
    exact = env.reset(seed=7, randomize=True, difficulty=0.0)
    first = env.reset(seed=7, randomize=True, difficulty=1.0)
    repeated = env.reset(seed=7, randomize=True, difficulty=1.0)
    different = env.reset(seed=8, randomize=True, difficulty=1.0)
    np.testing.assert_array_equal(first, repeated)
    assert not np.array_equal(first, different)
    assert not np.array_equal(first, exact)
    env.close()


def test_reward_favors_progress_and_valid_gates_over_hovering() -> None:
    env = DroneEnv()
    action = np.full(4, env.hover_command)
    hover_reward = env._reward(action, upright=1.0, terminated=False)
    env.step_progress = 0.5
    progress_reward = env._reward(action, upright=1.0, terminated=False)
    env.step_valid_crossings = 1
    gate_reward = env._reward(action, upright=1.0, terminated=False)
    assert hover_reward < progress_reward < gate_reward
    env.close()


def test_playback_checkpoint_prefers_best_and_falls_back_to_latest(tmp_path) -> None:
    best = tmp_path / "best.pt"
    latest = tmp_path / "latest.pt"
    latest.touch()
    assert resolve_playback_checkpoint(best, latest) == latest
    best.touch()
    assert resolve_playback_checkpoint(best, latest) == best
    best.unlink()
    latest.unlink()
    with pytest.raises(FileNotFoundError, match="No trained drone checkpoint"):
        resolve_playback_checkpoint(best, latest)


def test_live_control_mode_toggles_between_policy_and_manual() -> None:
    assert toggle_control_mode(ControlMode.POLICY) is ControlMode.MANUAL
    assert toggle_control_mode(ControlMode.MANUAL) is ControlMode.POLICY
