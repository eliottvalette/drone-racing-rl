"""Small importable runtime probes for non-rendering training hotspots."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

import config
from agent import PPOAgent
from env import DroneEnv


def _elapsed_seconds(work: Callable[[], None], iterations: int) -> float:
    if iterations < 1:
        raise ValueError("iterations must be positive")
    start = time.perf_counter()
    for _ in range(iterations):
        work()
    return time.perf_counter() - start


def collect_runtime_hotspots(iterations: int = 200) -> dict[str, float]:
    """Measure the hot non-rendering calls without modifying training state."""
    env = DroneEnv(rendering=False, headless=True, max_episode_steps=max(iterations + 1, 2))
    observation = env.reset(seed=config.SEED)
    agent = PPOAgent(
        config.OBSERVATION_SIZE,
        config.ACTION_SIZE,
        env.hover_command,
        "cpu",
    )
    action = np.full(config.ACTION_SIZE, env.hover_command, dtype=np.float32)
    try:
        act_seconds = _elapsed_seconds(
            lambda: agent.act(observation, deterministic=False),
            iterations,
        )

        env.reset(seed=config.SEED)
        step_seconds = _elapsed_seconds(lambda: env.step(action), iterations)

        env.reset(seed=config.SEED)
        env.drone.motor_thrusts[:4].fill(env.drone.body.mass * 9.81 / 4.0)
        env.drone.motor_thrusts[4:].fill(0.0)
        propulsion_seconds = _elapsed_seconds(env.drone.apply_propulsion, iterations)

        return {
            "iterations": float(iterations),
            "agent_act_seconds": act_seconds,
            "env_step_seconds": step_seconds,
            "drone_apply_propulsion_seconds": propulsion_seconds,
            "agent_act_calls_per_second": iterations / max(act_seconds, 1e-12),
            "env_step_calls_per_second": iterations / max(step_seconds, 1e-12),
            "drone_apply_propulsion_calls_per_second": iterations
            / max(propulsion_seconds, 1e-12),
        }
    finally:
        env.close()
