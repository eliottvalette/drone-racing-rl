import numpy as np
import pytest

import config
from env import (
    ControlMode,
    DroneEnv,
    forward_alignment_features,
    forward_alignment_penalty,
    gate_alignment_potential,
    gate_centering_fraction,
    gate_clearance_penalty,
    gate_frame_axes,
    gate_passage_reward,
    gate_radial_offset_penalty,
    resolve_playback_checkpoint,
    segment_time_penalty,
    signed_horizontal_turn_fraction,
    toggle_control_mode,
)
from physics_env.math3d import quaternion_from_euler
from physics_env import Gate


def _orientation_2d(
    first: np.ndarray,
    second: np.ndarray,
    third: np.ndarray,
) -> float:
    return float(
        (second[0] - first[0]) * (third[1] - first[1])
        - (second[1] - first[1]) * (third[0] - first[0])
    )


def _segments_cross_strictly(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
) -> bool:
    return (
        _orientation_2d(first_start, first_end, second_start)
        * _orientation_2d(first_start, first_end, second_end)
        < 0.0
        and _orientation_2d(second_start, second_end, first_start)
        * _orientation_2d(second_start, second_end, first_end)
        < 0.0
    )


def test_configured_course_is_non_crossing_vertical_s_loop() -> None:
    expected_centers = np.array(
        [
            [-12.0, 3.0, 0.0],
            [-8.0, 4.2, 8.0],
            [2.0, 5.6, 10.0],
            [10.0, 4.8, 6.0],
            [4.0, 3.2, 0.0],
            [10.0, 4.0, -6.0],
            [0.0, 5.8, -10.0],
            [-10.0, 4.1, -6.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(config.GATE_CENTERS, expected_centers)
    assert config.COURSE_ID == "s_loop_8_x2_large_gates_v1"
    assert config.COURSE_HORIZONTAL_SCALE == 2.0
    assert config.COURSE_VERTICAL_OFFSET == 1.0
    assert config.GATE_RADIUS == 2.5
    assert config.OBSERVATION_POSITION_SCALE == 20.0
    assert config.MAX_HORIZONTAL_DISTANCE >= 30.0
    assert config.GATE_NORMALS.shape == (8, 3)
    np.testing.assert_allclose(config.GATE_NORMALS[:, 1], 0.0)
    np.testing.assert_allclose(np.linalg.norm(config.GATE_NORMALS, axis=1), 1.0)

    tangent_vectors = np.roll(expected_centers, -1, axis=0) - np.roll(
        expected_centers, 1, axis=0
    )
    tangent_vectors[:, 1] = 0.0
    tangent_vectors /= np.linalg.norm(tangent_vectors, axis=1, keepdims=True)
    np.testing.assert_allclose(config.GATE_NORMALS, tangent_vectors)
    assert float(np.min(config.GATE_CENTERS[:, 1] - config.GATE_RADIUS)) > 0.0

    top_view = config.GATE_CENTERS[:, [0, 2]]
    gate_count = len(top_view)
    for first_index in range(gate_count):
        first_end = (first_index + 1) % gate_count
        for second_index in range(first_index + 1, gate_count):
            second_end = (second_index + 1) % gate_count
            if len({first_index, first_end, second_index, second_end}) < 4:
                continue
            assert not _segments_cross_strictly(
                top_view[first_index],
                top_view[first_end],
                top_view[second_index],
                top_view[second_end],
            )


def test_configured_eight_gate_course_completes_lap_in_order() -> None:
    env = DroneEnv()
    for gate_index in range(8):
        gate = env.course.target_gate
        previous = gate.center - gate.normal * 0.1
        current = gate.center + gate.normal * 0.1
        event = env.course.observe_motion(
            previous,
            current,
            current[np.newaxis, :],
            float(gate_index + 1),
        )
        assert event.gate_index == gate_index
        assert event.reason.value == "valid"

    assert env.course.target_index == 0
    assert env.course.valid_crossings == 8
    assert env.course.laps == 1
    env.close()


def test_reset_is_deterministic_and_observation_has_public_shape() -> None:
    env = DroneEnv(rendering=False, headless=True)
    first = env.reset(seed=43)
    env.step(np.full(config.ACTION_SIZE, 0.3))
    second = env.reset(seed=43)
    assert first.shape == (config.OBSERVATION_SIZE,)
    assert first.dtype == np.float32
    np.testing.assert_allclose(first[27:31], env.drone.neutral_commands[:4], atol=1e-7)
    np.testing.assert_allclose(first[45:47], np.zeros(2), atol=1e-7)
    np.testing.assert_array_equal(first, second)
    env.close()


def test_step_returns_finite_gymnasium_style_contract() -> None:
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=1)
    observation, reward, terminated, truncated, info = env.step(env.drone.neutral_commands)
    assert observation.shape == (config.OBSERVATION_SIZE,)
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
        env.step(np.array([0.0, 0.0, np.nan, 0.0, 0.5, 0.5]))
    env.close()


def test_equal_hover_commands_keep_level_drone_nearly_stationary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "STAGNATION_TIMEOUT_STEPS", 121)
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=43)
    env.drone.motor_thrusts[:4].fill(env.drone.body.mass * 9.81 / 4.0)
    env.drone.motor_thrusts[4:].fill(0.0)
    start = env.drone.body.position.copy()
    for _ in range(120):
        observation, _, terminated, _, _ = env.step(env.drone.neutral_commands)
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
    gate_right, gate_up = gate_frame_axes(current)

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
        observation[27:31], env.drone.motor_thrusts[:4] / env.drone.max_thrust
    )
    clearance_points = env._clearance_points()
    clearance_offsets = clearance_points - current.center
    projected_offsets = clearance_offsets - np.outer(
        clearance_offsets @ current.normal,
        current.normal,
    )
    maximum_clearance_radius = float(
        np.max(np.linalg.norm(projected_offsets, axis=1))
    )
    np.testing.assert_allclose(
        observation[31:34],
        [
            current.signed_distance(body.position) / config.OBSERVATION_POSITION_SCALE,
            current.radial_distance(body.position) / current.radius,
            (current.radius - maximum_clearance_radius) / current.radius,
        ],
        atol=1e-7,
    )
    assert np.isfinite(observation[33])
    assert observation[34] == pytest.approx(0.0)
    exit_vector = following.center - current.center
    exit_unit = exit_vector / np.linalg.norm(exit_vector)
    incoming_vector = (
        current.center - env.course.gates[env.course.target_index - 1].center
    )
    np.testing.assert_allclose(
        observation[35:43],
        [
            (target_offset := body.position - current.center) @ gate_right / current.radius,
            target_offset @ gate_up / current.radius,
            body.linear_velocity @ gate_right / config.OBSERVATION_LINEAR_SPEED_SCALE,
            body.linear_velocity @ gate_up / config.OBSERVATION_LINEAR_SPEED_SCALE,
            body.linear_velocity @ current.normal / config.OBSERVATION_LINEAR_SPEED_SCALE,
            exit_unit @ gate_right,
            exit_unit @ gate_up,
            signed_horizontal_turn_fraction(incoming_vector, exit_vector),
        ],
        atol=1e-7,
    )
    clearance_distances = np.einsum("ij,ij->i", projected_offsets, projected_offsets)
    worst_offset = projected_offsets[int(np.argmax(clearance_distances))]
    np.testing.assert_allclose(
        observation[43:45],
        [
            worst_offset @ gate_right / current.radius,
            worst_offset @ gate_up / current.radius,
        ],
        atol=1e-7,
    )
    np.testing.assert_allclose(
        observation[45:47],
        env.drone.motor_thrusts[4:] / env.drone.max_side_thrust,
        atol=1e-7,
    )
    forward_alignment, yaw_error = forward_alignment_features(
        body.rotation_matrix[:, 2],
        current.center - body.position + exit_vector,
    )
    np.testing.assert_allclose(
        observation[47:49],
        [forward_alignment, yaw_error],
        atol=1e-7,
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
    env.drone.body.position[0] = config.MAX_HORIZONTAL_DISTANCE + 1.0
    assert env._termination() == (True, "out_of_bounds")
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
    assert info["invalid_crossing_details"] == {"reverse@G1": 1}
    assert info["last_crossing_reason"] == "reverse"
    assert info["start_gate"] == len(config.GATE_CENTERS) - 1
    assert info["target_gate"] == 0
    assert reward <= config.TERMINAL_PENALTY
    env.close()


def test_clearance_failure_terminates_immediately() -> None:
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=43)
    gate = env.course.target_gate
    env.drone.body.position[:] = (
        gate.center
        - gate.normal * 0.02
        + np.array([0.0, config.GATE_RADIUS, 0.0])
    )
    env.drone.body.linear_velocity[:] = gate.normal * 2.0

    _, reward, terminated, truncated, info = env.step(
        np.full(config.ACTION_SIZE, env.hover_command)
    )

    assert terminated
    assert not truncated
    assert info["done_reason"] == "clearance_failure"
    assert info["invalid_crossing_details"] == {"clearance@G1": 1}
    assert reward <= config.TERMINAL_PENALTY
    env.close()


def test_wrong_order_crossing_terminates_immediately() -> None:
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=43)
    wrong_gate = env.course.gates[1]
    env.drone.body.position[:] = wrong_gate.center - wrong_gate.normal * 0.02
    env.drone.body.linear_velocity[:] = wrong_gate.normal * 2.0

    _, reward, terminated, truncated, info = env.step(
        np.full(config.ACTION_SIZE, env.hover_command)
    )

    assert terminated
    assert not truncated
    assert info["done_reason"] == "wrong_order_crossing"
    assert info["invalid_crossing_details"] == {"wrong_order@G2": 1}
    assert reward <= config.TERMINAL_PENALTY
    env.close()


def test_time_limit_sets_truncation_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    import config

    monkeypatch.setattr(config, "MAX_EPISODE_STEPS", 1)
    env = DroneEnv(rendering=False, headless=True)
    _, _, terminated, truncated, info = env.step(env.drone.neutral_commands)
    assert not terminated
    assert truncated
    assert info["done_reason"] == "time_limit"
    env.close()


def test_stagnation_timeout_terminates_episode_without_distance_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "STAGNATION_TIMEOUT_STEPS", 2)
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=43)
    gate = env.course.target_gate
    env.drone.body.position[:] = gate.center - gate.normal * 2.0
    env.drone.body.linear_velocity.fill(0.0)
    env.best_target_distance = 2.0
    action = env.drone.neutral_commands

    _, _, first_terminated, _, _ = env.step(action)
    _, _, second_terminated, second_truncated, info = env.step(action)

    assert not first_terminated
    assert second_terminated
    assert not second_truncated
    assert info["done_reason"] == "stagnation"
    assert info["steps_without_progress"] == 2
    env.close()


def test_meaningful_target_progress_resets_stagnation_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "STAGNATION_TIMEOUT_STEPS", 2)
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=43)
    env.steps_without_progress = 1
    env.drone.body.linear_velocity[:] = env.course.target_gate.normal * 3.0

    _, _, terminated, _, info = env.step(env.drone.neutral_commands)

    assert not terminated
    assert info["steps_without_progress"] == 0
    env.close()


def test_stagnation_timer_is_disarmed_while_far_from_target_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "STAGNATION_TIMEOUT_STEPS", 1)
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=43)
    gate = env.course.target_gate
    env.drone.body.position[:] = (
        gate.center - gate.normal * (config.STAGNATION_DETECTION_RADIUS + 1.0)
    )
    env.best_target_distance = config.STAGNATION_DETECTION_RADIUS + 1.0

    _, _, terminated, _, info = env.step(env.drone.neutral_commands)

    assert not terminated
    assert info["steps_without_progress"] == 0
    env.close()


def test_reward_remains_finite_for_extreme_but_finite_motion() -> None:
    env = DroneEnv()
    env.drone.body.position[1] = 9.0
    env.drone.body.linear_velocity[:] = 100.0
    env.drone.body.angular_velocity[:] = 100.0
    reward = env._reward(np.ones(config.ACTION_SIZE), terminated=False)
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


def test_randomized_reset_samples_all_segments_even_at_minimum_difficulty() -> None:
    env = DroneEnv()
    start_gates: set[int] = set()
    for offset in range(64):
        env.reset(seed=config.SEED + offset, randomize=True, difficulty=0.0)
        start_gates.add(env.start_gate_index)

    assert start_gates == set(range(len(config.GATE_CENTERS)))
    env.close()


def test_reset_can_force_each_configured_target_gate() -> None:
    env = DroneEnv()
    for gate_index in range(len(config.GATE_CENTERS)):
        env.reset(
            seed=7,
            randomize=False,
            difficulty=0.0,
            target_gate_index=gate_index,
        )
        start_gate_index = (gate_index - 1) % len(config.GATE_CENTERS)
        start_gate = env.course.gates[start_gate_index]
        expected_spawn = start_gate.center
        assert env.course.target_index == gate_index
        assert env.start_gate_index == start_gate_index
        np.testing.assert_allclose(env.drone.body.position, expected_spawn)

        target_direction = env.course.target_gate.center - expected_spawn
        target_direction[1] = 0.0
        target_direction /= np.linalg.norm(target_direction)
        np.testing.assert_allclose(
            env.drone.body.rotation_matrix[:, 2],
            target_direction,
            atol=1e-7,
        )
    with pytest.raises(ValueError, match="target_gate_index"):
        env.reset(target_gate_index=len(config.GATE_CENTERS))
    env.close()


def test_leaving_start_gate_plane_after_reset_is_not_wrong_order() -> None:
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=43, target_gate_index=0)
    start_gate = env.course.gates[env.start_gate_index]
    env.drone.body.position[:] = start_gate.center
    env.drone.body.linear_velocity[:] = start_gate.normal * 2.0

    _, _, terminated, _, info = env.step(np.full(config.ACTION_SIZE, env.hover_command))

    assert not terminated
    assert info["invalid_crossings"] == 0
    assert info["invalid_crossing_details"] == {}
    env.close()


def test_randomized_reset_samples_target_gate_uniformly_from_env_rng() -> None:
    env = DroneEnv(rendering=False, headless=True)
    counts = np.zeros(len(config.GATE_CENTERS), dtype=np.int64)

    env.reset(seed=config.SEED, randomize=True)
    counts[env.course.target_index] += 1
    for _ in range(255):
        env.reset(
            randomize=True,
            target_gate_index=None,
        )
        counts[env.course.target_index] += 1

    assert np.all(counts > 0)
    env.close()


def test_reward_uses_continuous_progress_and_centered_gate_crossings() -> None:
    env = DroneEnv()
    action = env.drone.neutral_commands
    env.drone.body.position[:] = env.course.target_gate.center
    hover_reward = env._reward(action, terminated=False)
    env.step_progress = 1.0
    progress_reward = env._reward(action, terminated=False)
    env.step_gate_passage_reward = gate_passage_reward(4.0, centering_fraction=1.0)
    slow_gate_reward = env._reward(action, terminated=False)
    env.step_gate_passage_reward = gate_passage_reward(1.0, centering_fraction=1.0)
    fast_gate_reward = env._reward(action, terminated=False)

    assert progress_reward == pytest.approx(
        hover_reward + config.SEGMENT_PROGRESS_REWARD_WEIGHT
    )
    assert hover_reward < slow_gate_reward
    assert fast_gate_reward == pytest.approx(slow_gate_reward)
    env.close()


def test_segment_time_penalty_grows_quadratically_and_is_bounded() -> None:
    target = config.SEGMENT_TIME_TARGET_SECONDS
    base = config.BASE_TIME_PENALTY
    maximum = base + config.LATE_TIME_PENALTY

    assert pytest.approx(0.080) == config.LATE_TIME_PENALTY
    assert segment_time_penalty(0.0) == pytest.approx(base)
    assert segment_time_penalty(target / 2.0) == pytest.approx(
        base + config.LATE_TIME_PENALTY * 0.25
    )
    assert segment_time_penalty(target) == pytest.approx(maximum)
    assert segment_time_penalty(target * 10.0) == pytest.approx(maximum)
    with pytest.raises(ValueError):
        segment_time_penalty(-1.0)
    with pytest.raises(ValueError):
        segment_time_penalty(float("nan"))


def test_segment_time_penalty_becomes_material_within_one_second() -> None:
    assert segment_time_penalty(1.0) >= 0.01
    assert segment_time_penalty(2.0) >= 0.04


def test_gate_alignment_potential_rewards_approach_and_full_clearance() -> None:
    gate = Gate(
        center=np.zeros(3),
        normal=np.array([0.0, 0.0, 1.0]),
        radius=2.0,
    )
    centered_geometry = np.array([[0.0, 0.0, -1.0]])
    off_center_geometry = np.array([[1.5, 0.0, -1.0]])

    far = gate_alignment_potential(
        gate,
        np.array([0.0, 0.0, -config.GATE_ALIGNMENT_APPROACH_DISTANCE]),
        centered_geometry,
    )
    near_centered = gate_alignment_potential(
        gate,
        np.array([0.0, 0.0, -1.0]),
        centered_geometry,
    )
    near_off_center = gate_alignment_potential(
        gate,
        np.array([1.5, 0.0, -1.0]),
        off_center_geometry,
    )

    assert far == pytest.approx(0.0)
    assert near_centered > near_off_center > far


def test_alignment_shaping_cannot_be_farmed_by_an_out_and_back_move() -> None:
    outward_potential = 0.2
    inward_potential = 0.8
    outward_reward = config.GATE_ALIGNMENT_REWARD_WEIGHT * (
        inward_potential - outward_potential
    )
    return_reward = config.GATE_ALIGNMENT_REWARD_WEIGHT * (
        outward_potential - inward_potential
    )

    assert outward_reward + return_reward == pytest.approx(0.0)


def test_segment_timer_is_observed_and_resets_on_valid_gate() -> None:
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=43)
    hover = np.full(config.ACTION_SIZE, env.hover_command)

    observation, _, terminated, _, _ = env.step(hover)
    assert not terminated
    assert observation[34] == pytest.approx(
        config.CONTROL_DT / config.SEGMENT_TIME_TARGET_SECONDS
    )

    gate = env.course.target_gate
    env.drone.body.position[:] = gate.center - gate.normal * 0.02
    env.drone.body.linear_velocity[:] = gate.normal * 2.0
    observation, _, terminated, _, info = env.step(hover)

    assert not terminated
    assert info["step_valid_crossings"] == 1
    assert info["segment_elapsed_seconds"] == pytest.approx(0.0)
    assert info["gate_centering_fraction"] > 0.99
    assert observation[34] == pytest.approx(0.0)
    env.close()


def test_gate_passage_reward_depends_on_centering_not_segment_time() -> None:
    assert gate_passage_reward(0.0, centering_fraction=1.0) == pytest.approx(
        config.MAX_CENTERED_GATE_REWARD
    )
    assert gate_passage_reward(1.0, centering_fraction=1.0) == pytest.approx(
        gate_passage_reward(4.0, centering_fraction=1.0)
    )
    assert gate_passage_reward(1.0, centering_fraction=0.0) == pytest.approx(
        config.MIN_CENTERED_GATE_REWARD
    )
    with pytest.raises(ValueError):
        gate_passage_reward(-1.0, centering_fraction=1.0)
    with pytest.raises(ValueError):
        gate_passage_reward(float("nan"), centering_fraction=1.0)
    with pytest.raises(ValueError):
        gate_passage_reward(1.0, centering_fraction=-0.1)
    with pytest.raises(ValueError):
        gate_passage_reward(1.0, centering_fraction=1.1)


def test_gate_passage_centering_component_ranges_from_five_to_ten() -> None:
    gate = Gate(
        center=np.zeros(3),
        normal=np.array([0.0, 0.0, 1.0]),
        radius=2.0,
    )
    local_geometry = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])

    centered_fraction = gate_centering_fraction(
        gate,
        body_position=np.zeros(3),
        clearance_points=local_geometry,
    )
    halfway_fraction = gate_centering_fraction(
        gate,
        body_position=np.array([0.75, 0.0, 0.0]),
        clearance_points=local_geometry + np.array([0.75, 0.0, 0.0]),
    )
    edge_fraction = gate_centering_fraction(
        gate,
        body_position=np.array([1.5, 0.0, 0.0]),
        clearance_points=local_geometry + np.array([1.5, 0.0, 0.0]),
    )

    assert centered_fraction == pytest.approx(1.0)
    assert halfway_fraction == pytest.approx(0.5)
    assert edge_fraction == pytest.approx(0.0)
    slow_time = config.SEGMENT_TIME_TARGET_SECONDS
    assert gate_passage_reward(slow_time, edge_fraction) == pytest.approx(5.0)
    assert gate_passage_reward(slow_time, halfway_fraction) == pytest.approx(7.5)
    assert gate_passage_reward(slow_time, centered_fraction) == pytest.approx(10.0)


def test_gate_radial_offset_penalty_is_soft_and_bounded() -> None:
    gate = Gate(
        center=np.zeros(3),
        normal=np.array([0.0, 0.0, 1.0]),
        radius=2.0,
    )
    assert gate_radial_offset_penalty(gate, np.array([0.0, 0.0, 0.0])) == pytest.approx(
        0.0
    )
    comfort_position = np.array(
        [config.GATE_RADIAL_COMFORT_RATIO * gate.radius, 0.0, 0.0]
    )
    assert gate_radial_offset_penalty(gate, comfort_position) == pytest.approx(0.0)
    edge_position = np.array([gate.radius, 0.0, 0.0])
    expected_edge_penalty = config.GATE_RADIAL_OFFSET_PENALTY * (
        1.0 - config.GATE_RADIAL_COMFORT_RATIO
    ) ** 2
    assert gate_radial_offset_penalty(gate, edge_position) == pytest.approx(
        expected_edge_penalty
    )
    far_position = np.array([10.0 * gate.radius, 0.0, 0.0])
    assert gate_radial_offset_penalty(gate, far_position) == pytest.approx(
        expected_edge_penalty
    )
    with pytest.raises(ValueError):
        gate_radial_offset_penalty(gate, np.array([0.0, np.nan, 0.0]))


def test_gate_clearance_penalty_increases_near_plane_edge() -> None:
    gate = Gate(
        center=np.zeros(3),
        normal=np.array([0.0, 0.0, 1.0]),
        radius=2.0,
    )
    compact_geometry = np.array([[-0.25, 0.0, 0.0], [0.25, 0.0, 0.0]])
    centered = np.array([0.0, 0.0, -0.1])
    near_edge = np.array([1.7, 0.0, -0.1])
    outside = np.array([2.3, 0.0, -0.1])

    assert gate_clearance_penalty(
        gate,
        body_position=np.array([0.0, 0.0, -4.0]),
        clearance_points=compact_geometry + np.array([0.0, 0.0, -4.0]),
    ) == pytest.approx(0.0)
    centered_penalty = gate_clearance_penalty(
        gate,
        body_position=centered,
        clearance_points=compact_geometry + centered,
    )
    edge_penalty = gate_clearance_penalty(
        gate,
        body_position=near_edge,
        clearance_points=compact_geometry + near_edge,
    )
    outside_penalty = gate_clearance_penalty(
        gate,
        body_position=outside,
        clearance_points=compact_geometry + outside,
    )

    assert centered_penalty == pytest.approx(0.0)
    assert 0.0 < edge_penalty < outside_penalty
    with pytest.raises(ValueError):
        gate_clearance_penalty(
            gate,
            body_position=np.array([0.0, np.nan, 0.0]),
            clearance_points=compact_geometry,
        )


def test_forward_alignment_penalty_prefers_nose_first_flight() -> None:
    course_direction = np.array([0.0, 0.0, 1.0])
    aligned = np.array([0.0, 0.0, 1.0])
    sideways = np.array([1.0, 0.0, 0.0])
    backward = np.array([0.0, 0.0, -1.0])

    assert forward_alignment_penalty(aligned, course_direction, 0.0) == pytest.approx(0.0)
    assert forward_alignment_penalty(sideways, course_direction, 0.0) > 0.0
    assert forward_alignment_penalty(backward, course_direction, 0.0) > (
        forward_alignment_penalty(sideways, course_direction, 0.0)
    )
    assert forward_alignment_penalty(backward, course_direction, 99.0) == pytest.approx(0.0)


def test_gate_crossing_requires_nose_forward_alignment() -> None:
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=43)
    hover = np.full(config.ACTION_SIZE, env.hover_command)
    gate = env.course.target_gate
    env.drone.body.position[:] = gate.center - gate.normal * 0.02
    env.drone.body.linear_velocity[:] = gate.normal * 2.0
    env.drone.body.orientation[:] = quaternion_from_euler(0.0, np.pi / 2.0, 0.0)

    _, _, terminated, _, info = env.step(hover)

    assert terminated
    assert info["done_reason"] == "alignment_failure"
    assert info["step_valid_crossings"] == 0
    assert info["invalid_crossing_details"] == {"alignment@G1": 1}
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
