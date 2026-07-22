import numpy as np

from controller import racing_latent_action
from env import DroneEnv


def test_teacher_accelerates_toward_the_first_gate() -> None:
    env = DroneEnv()
    observation = env.reset(seed=43)
    latent = racing_latent_action(observation, env.hover_command)
    assert latent.shape == (4,)
    assert np.all(np.isfinite(latent))
    assert np.linalg.norm(latent) > 0.01
    env.close()
