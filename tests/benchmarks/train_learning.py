"""Seeded end-to-end learning benchmark with a measurable success threshold."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import torch

import config
import train as train_module
from agent import PPOAgent
from env import DroneEnv
from train import evaluate_agent


def run_learning_benchmark(
    episodes: int = 20,
    evaluation_episodes: int = 5,
    max_steps: int = 600,
    minimum_gates_per_minute: float = 4.0,
) -> dict[str, float | bool]:
    if episodes < 1 or evaluation_episodes < 1 or max_steps < 1:
        raise ValueError("Benchmark dimensions must be positive")
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="drone_learning_benchmark_") as directory:
        root = Path(directory)
        config.LOAD_MODEL = False
        config.CHECKPOINT_PATH = root / "latest.pt"
        config.BEST_CHECKPOINT_PATH = root / "best.pt"
        config.VISUALIZATION_DIR = root / "visualizations"
        config.RENDER_TRAINING = False
        config.MAX_EPISODE_STEPS = max_steps
        config.EVAL_SECONDS = max_steps / config.CONTROL_HZ
        config.EVAL_EPISODES = evaluation_episodes
        config.EVAL_INTERVAL = max(1, episodes // 4)
        config.SAVE_INTERVAL = episodes
        config.PLOT_INTERVAL = episodes
        train_module.choose_device = lambda: torch.device("cpu")
        train_module.train(episodes=episodes)

        histories = json.loads(
            (config.VISUALIZATION_DIR / "training_metrics.json").read_text(encoding="utf-8")
        )
        initial_gate_rate = float(histories["eval_valid_gates_per_minute"][0])
        env = DroneEnv(max_episode_steps=max_steps)
        agent = PPOAgent(
            config.OBSERVATION_SIZE,
            config.ACTION_SIZE,
            env.hover_command,
            "cpu",
        )
        agent.load(config.BEST_CHECKPOINT_PATH)
        final_metrics = evaluate_agent(agent, env)
        env.close()
        final_gate_rate = final_metrics["eval_valid_gates_per_minute"]
        return {
            "initial_gates_per_minute": initial_gate_rate,
            "best_gates_per_minute": final_gate_rate,
            "best_eval_reward": final_metrics["eval_reward"],
            "best_invalid_crossings_per_minute": final_metrics["eval_invalid_crossings_per_minute"],
            "minimum_gates_per_minute": minimum_gates_per_minute,
            "passed": final_gate_rate >= minimum_gates_per_minute
            and final_gate_rate >= initial_gate_rate,
            "elapsed_seconds": time.perf_counter() - started,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--minimum-gates-per-minute", type=float, default=4.0)
    arguments = parser.parse_args()
    result = run_learning_benchmark(
        episodes=arguments.episodes,
        evaluation_episodes=arguments.eval_episodes,
        max_steps=arguments.max_steps,
        minimum_gates_per_minute=arguments.minimum_gates_per_minute,
    )
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
