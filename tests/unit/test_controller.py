import numpy as np

import config
from controller import racing_motor_action, teacher_lookahead_target
from env import DroneEnv


def test_teacher_accelerates_toward_the_first_gate() -> None:
    env = DroneEnv()
    observation = env.reset(seed=43)
    motors = racing_motor_action(observation, env.hover_command)
    assert motors.shape == (4,)
    assert np.all(np.isfinite(motors))
    assert np.all((motors >= 0.0) & (motors <= 1.0))
    assert np.linalg.norm(motors - env.hover_command) > 0.01
    env.close()


def _centered_gate_state(next_gate_offset: np.ndarray) -> np.ndarray:
    state = np.zeros(config.OBSERVATION_SIZE, dtype=np.float32)
    state[0:3] = np.array([0.0, 0.0, 0.25]) / config.OBSERVATION_POSITION_SCALE
    state[3:6] = [0.0, 0.0, 1.0]
    state[6:9] = next_gate_offset / config.OBSERVATION_POSITION_SCALE
    state[9:12] = [0.0, 0.0, 1.0]
    state[31] = -0.25 / config.OBSERVATION_POSITION_SCALE
    state[32] = 0.0
    state[33] = 1.0
    return state


def test_teacher_anticipates_the_next_gate_when_centered_and_near() -> None:
    straight_state = _centered_gate_state(np.array([0.0, 0.0, 10.0]))
    right_turn_state = _centered_gate_state(np.array([10.0, 0.0, 10.0]))

    straight_target = teacher_lookahead_target(straight_state)
    right_turn_target = teacher_lookahead_target(right_turn_state)

    assert right_turn_target[0] > straight_target[0] + 0.5
    assert right_turn_target[2] > 0.0


def test_teacher_prioritizes_current_gate_when_badly_centered() -> None:
    left_state = _centered_gate_state(np.array([-10.0, 0.0, 10.0]))
    right_state = _centered_gate_state(np.array([10.0, 0.0, 10.0]))
    left_state[32] = 1.0
    right_state[32] = 1.0

    np.testing.assert_allclose(
        teacher_lookahead_target(left_state),
        teacher_lookahead_target(right_state),
        atol=1e-7,
    )
