"""Run deterministic physical scenarios and emit verifiable JSON metrics."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from typing import Any

import numpy as np

import config
from env import DroneEnv


def run_scenario(
    name: str,
    action_factory: Callable[[DroneEnv, int], np.ndarray],
    steps: int,
) -> dict[str, Any]:
    env = DroneEnv(rendering=False, headless=True)
    env.reset(seed=config.SEED)
    if name == "free_fall":
        env.drone.motor_commands.fill(0.0)
        env.drone.motor_thrusts.fill(0.0)
    if name == "hover":
        env.drone.motor_thrusts.fill(env.drone.body.mass * 9.81 / 4.0)
    start_position = env.drone.body.position.copy()
    start = time.perf_counter()
    terminated = False
    reason = "running"
    executed = 0
    try:
        for index in range(steps):
            _, _, terminated, truncated, info = env.step(action_factory(env, index))
            executed += 1
            reason = str(info["done_reason"])
            if terminated or truncated:
                break
        elapsed = time.perf_counter() - start
        body = env.drone.body
        return {
            "scenario": name,
            "steps": executed,
            "terminated": terminated,
            "done_reason": reason,
            "elapsed_seconds": elapsed,
            "physics_steps_per_second": executed * config.PHYSICS_SUBSTEPS / max(elapsed, 1e-12),
            "position_delta": (body.position - start_position).tolist(),
            "linear_speed": float(np.linalg.norm(body.linear_velocity)),
            "angular_speed": float(np.linalg.norm(body.angular_velocity)),
            "quaternion_norm_error": abs(float(np.linalg.norm(body.orientation)) - 1.0),
            "max_ground_penetration": max(0.0, -float(body.world_vertices()[:, 1].min())),
        }
    finally:
        env.close()


def scenarios() -> dict[str, Callable[[DroneEnv, int], np.ndarray]]:
    return {
        "free_fall": lambda env, step: np.zeros(config.ACTION_SIZE),
        "hover": lambda env, step: env.drone.neutral_commands,
        "pitch": lambda env, step: np.array([0.65, 0.65, 0.35, 0.35, 0.5, 0.5]),
        "roll": lambda env, step: np.array([0.35, 0.65, 0.65, 0.35, 0.5, 0.5]),
        "yaw": lambda env, step: np.array([0.5, 0.5, 0.5, 0.5, 0.75, 0.75]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=["all", *scenarios()], default="all", nargs="?")
    parser.add_argument("--steps", type=int, default=600)
    arguments = parser.parse_args()
    selected = scenarios()
    if arguments.scenario != "all":
        selected = {arguments.scenario: selected[arguments.scenario]}
    payload = [
        run_scenario(name, action_factory, arguments.steps)
        for name, action_factory in selected.items()
    ]
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
