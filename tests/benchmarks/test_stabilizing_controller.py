import pytest
import torch

import config
from controller import racing_latent_action
from env import DroneEnv
from physics_env.control import mix_control_actions


@pytest.mark.benchmark
def test_teacher_completes_directional_gates_without_invalid_crossings() -> None:
    for seed in range(config.EVAL_SEED, config.EVAL_SEED + 10):
        env = DroneEnv(max_episode_steps=int(config.EVAL_SECONDS * config.CONTROL_HZ))
        observation = env.reset(seed=seed, randomize=True, difficulty=1.0)
        for _ in range(int(config.EVAL_SECONDS * config.CONTROL_HZ)):
            latent = racing_latent_action(observation, env.hover_command)
            action = (
                mix_control_actions(
                    torch.as_tensor(latent).unsqueeze(0),
                    env.hover_command,
                    config.MAX_COLLECTIVE_ADJUSTMENT,
                    config.MAX_DIFFERENTIAL_THRUST,
                )
                .squeeze(0)
                .numpy()
            )
            observation, _, terminated, truncated, info = env.step(action)
            assert not terminated
            if truncated:
                break
        assert int(info["valid_crossings"]) >= 8
        assert int(info["invalid_crossings"]) == 0
        env.close()
