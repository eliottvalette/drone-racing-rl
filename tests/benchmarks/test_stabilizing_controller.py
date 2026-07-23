import numpy as np
import pytest

import config
from controller import racing_motor_action
from env import DroneEnv


@pytest.mark.benchmark
def test_teacher_covers_most_seeded_full_course_segments() -> None:
    segment_steps = 10 * config.CONTROL_HZ
    completed_segments = 0
    for gate_index in range(len(config.GATE_CENTERS)):
        env = DroneEnv(max_episode_steps=segment_steps)
        observation = env.reset(
            seed=config.EVAL_SEED + gate_index,
            randomize=True,
            difficulty=1.0,
            target_gate_index=gate_index,
        )
        for _ in range(segment_steps):
            action = racing_motor_action(observation, env.hover_command)
            assert action.shape == (config.ACTION_SIZE,)
            assert np.all(np.isfinite(action))
            observation, _, terminated, truncated, info = env.step(action)
            if int(info["valid_crossings"]) >= 1 or truncated:
                break
            if terminated:
                break
        completed_segments += int(int(info["valid_crossings"]) >= 1)
        env.close()

    assert completed_segments >= len(config.GATE_CENTERS) - 1
