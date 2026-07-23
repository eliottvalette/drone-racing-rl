import pytest

import config
from controller import racing_motor_action
from env import DroneEnv


@pytest.mark.benchmark
def test_teacher_completes_each_gate_from_its_seeded_approach() -> None:
    local_approach_steps = 10 * config.CONTROL_HZ
    for gate_index in range(len(config.GATE_CENTERS)):
        env = DroneEnv(max_episode_steps=local_approach_steps)
        observation = env.reset(
            seed=config.EVAL_SEED + gate_index,
            randomize=True,
            difficulty=1.0,
            target_gate_index=gate_index,
        )
        for _ in range(local_approach_steps):
            action = racing_motor_action(observation, env.hover_command)
            observation, _, terminated, truncated, info = env.step(action)
            assert not terminated
            if int(info["valid_crossings"]) >= 1 or truncated:
                break
        assert int(info["valid_crossings"]) >= 1
        assert int(info["invalid_crossings"]) == 0
        env.close()
