import pytest

import config
from controller import racing_motor_action
from env import DroneEnv


@pytest.mark.benchmark
def test_teacher_completes_directional_gates_without_invalid_crossings() -> None:
    for seed in range(config.EVAL_SEED, config.EVAL_SEED + 10):
        env = DroneEnv(max_episode_steps=int(config.EVAL_SECONDS * config.CONTROL_HZ))
        observation = env.reset(seed=seed, randomize=True, difficulty=1.0)
        for _ in range(int(config.EVAL_SECONDS * config.CONTROL_HZ)):
            action = racing_motor_action(observation, env.hover_command)
            observation, _, terminated, truncated, info = env.step(action)
            assert not terminated
            if truncated:
                break
        assert int(info["valid_crossings"]) >= 8
        assert int(info["invalid_crossings"]) == 0
        env.close()
