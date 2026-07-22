import numpy as np

from controller import racing_motor_action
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
