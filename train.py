"""Executable orchestration for reproducible drone PPO training."""

from __future__ import annotations

import cProfile
import io
import pstats
from pathlib import Path

import numpy as np
import torch

import config
from agent import PPOAgent, choose_device
from controller import racing_motor_action
from env import DroneEnv
from visualization import (
    TRACK_QUARTERS_PER_SEGMENT,
    DataCollector,
    track_speed_metric_name,
)


class AdaptiveSegmentSampler:
    """Bias training resets toward weak segments while retaining exploration."""

    def __init__(self, segment_count: int) -> None:
        if segment_count < 2:
            raise ValueError("segment_count must be at least 2")
        if config.SPAWN_MAX_PROBABILITY * segment_count < 1.0:
            raise ValueError("SPAWN_MAX_PROBABILITY is too small for the segment count")
        self.segment_count = segment_count
        self.attempts = np.zeros(segment_count, dtype=np.int64)
        self.success_rates = np.full(segment_count, 0.5, dtype=np.float64)

    def record(self, segment_index: int, success: bool) -> None:
        if not 0 <= segment_index < self.segment_count:
            raise ValueError("segment_index is outside the course")
        outcome = float(bool(success))
        alpha = config.SPAWN_SUCCESS_EMA_ALPHA
        self.success_rates[segment_index] = (
            (1.0 - alpha) * self.success_rates[segment_index] + alpha * outcome
        )
        self.attempts[segment_index] += 1

    def probabilities(self) -> np.ndarray:
        warming_up = self.attempts < config.SPAWN_WARMUP_ATTEMPTS
        if np.any(warming_up):
            probabilities = warming_up.astype(np.float64)
            return probabilities / probabilities.sum()

        failure_weights = np.maximum(1.0 - self.success_rates, 1e-6) ** (
            config.SPAWN_FAILURE_WEIGHT_POWER
        )
        adaptive = failure_weights / failure_weights.sum()
        uniform = np.full(self.segment_count, 1.0 / self.segment_count)
        mixed = (
            config.SPAWN_UNIFORM_MIX * uniform
            + (1.0 - config.SPAWN_UNIFORM_MIX) * adaptive
        )
        return self._cap_and_redistribute(mixed)

    def sample(self, rng: np.random.Generator) -> tuple[int, float]:
        probabilities = self.probabilities()
        segment_index = int(rng.choice(self.segment_count, p=probabilities))
        return segment_index, float(probabilities[segment_index])

    def _cap_and_redistribute(self, weights: np.ndarray) -> np.ndarray:
        result = np.zeros(self.segment_count, dtype=np.float64)
        active = np.ones(self.segment_count, dtype=bool)
        remaining = 1.0
        while np.any(active):
            active_weights = weights[active]
            proposed = remaining * active_weights / active_weights.sum()
            over_cap = proposed > config.SPAWN_MAX_PROBABILITY
            if not np.any(over_cap):
                result[active] = proposed
                break
            active_indices = np.flatnonzero(active)
            capped_indices = active_indices[over_cap]
            result[capped_indices] = config.SPAWN_MAX_PROBABILITY
            active[capped_indices] = False
            remaining -= config.SPAWN_MAX_PROBABILITY * len(capped_indices)
        return result / result.sum()


def format_gate_label(gate_index: int) -> str:
    """Format a zero-based gate index with its world-space center."""
    center = config.GATE_CENTERS[gate_index]
    coordinates = ",".join(f"{float(value):g}" for value in center)
    return f"G{gate_index + 1}({coordinates})"


def format_invalid_crossing_details(details: dict[str, int]) -> str:
    """Format per-cause crossing counts deterministically for one-line logs."""
    if not details:
        return "none"
    return ",".join(f"{key}:{count}" for key, count in sorted(details.items()))


def rollout_is_ready(buffer_size: int, target_steps: int) -> bool:
    """Return whether PPO has a complete rollout, independent of episode ends."""
    if target_steps < 1:
        raise ValueError("target_steps must be at least 1")
    return buffer_size >= target_steps


def curriculum_difficulty(episode: int) -> float:
    """Grow reset perturbations from the easy distribution to the full task."""
    if config.CURRICULUM_EPISODES <= 0:
        return 1.0
    progress = min(max(episode / config.CURRICULUM_EPISODES, 0.0), 1.0)
    return (
        config.CURRICULUM_START_DIFFICULTY + (1.0 - config.CURRICULUM_START_DIFFICULTY) * progress
    )


def teacher_regularization_coefficient(episode: int) -> float:
    if config.TEACHER_REGULARIZATION_EPISODES <= 0:
        return 0.0
    progress = min(max(episode / config.TEACHER_REGULARIZATION_EPISODES, 0.0), 1.0)
    return config.TEACHER_REGULARIZATION_START * (1.0 - progress)


def collect_teacher_dataset(
    env: DroneEnv,
    episodes: int,
    steps_per_episode: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect deterministic expert trajectories for supervised initialization."""
    if episodes < 1 or steps_per_episode < 1:
        raise ValueError("Teacher dataset dimensions must be positive")
    observations: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for episode in range(episodes):
        observation = env.reset(
            seed=config.SEED + 200_000 + episode,
            randomize=True,
            difficulty=1.0,
        )
        for _ in range(steps_per_episode):
            motor_action = racing_motor_action(observation, env.hover_command)
            observations.append(observation.copy())
            targets.append(motor_action.copy())
            observation, _, terminated, truncated, _ = env.step(motor_action)
            if terminated or truncated:
                break
    return np.asarray(observations, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def collect_student_teacher_dataset(
    agent: PPOAgent,
    env: DroneEnv,
    episodes: int,
    steps_per_episode: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Label states visited by the current deterministic student with the teacher."""
    if episodes < 1 or steps_per_episode < 1:
        raise ValueError("DAgger dataset dimensions must be positive")
    observations: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for episode in range(episodes):
        observation = env.reset(
            seed=config.SEED + 300_000 + episode,
            randomize=True,
            difficulty=1.0,
        )
        for step in range(steps_per_episode):
            observations.append(observation.copy())
            targets.append(racing_motor_action(observation, env.hover_command))
            motor_action, _ = agent.act(observation, deterministic=True)
            observation, _, terminated, truncated, _ = env.step(motor_action)
            if terminated or truncated:
                observation = env.reset(
                    seed=config.SEED + 400_000 + episode * steps_per_episode + step,
                    randomize=True,
                    difficulty=1.0,
                )
    return np.asarray(observations, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def track_quarter_index(
    position: np.ndarray,
    target_gate_index: int,
    gate_centers: np.ndarray,
) -> int:
    """Map a position to one of four quarters on the current gate-to-gate segment."""
    if not 0 <= target_gate_index < len(gate_centers):
        raise ValueError("target_gate_index is outside the course")
    current_position = np.asarray(position, dtype=np.float64)
    centers = np.asarray(gate_centers, dtype=np.float64)
    if current_position.shape != (3,) or centers.ndim != 2 or centers.shape[1] != 3:
        raise ValueError("Track speed binning requires finite 3D positions")
    if not np.all(np.isfinite(current_position)) or not np.all(np.isfinite(centers)):
        raise ValueError("Track speed binning requires finite 3D positions")
    start = centers[(target_gate_index - 1) % len(centers)]
    end = centers[target_gate_index]
    segment = end - start
    segment_length_squared = float(segment @ segment)
    if segment_length_squared <= 1e-12:
        raise ValueError("Track segment length must be positive")
    progress = float(
        np.clip(
            ((current_position - start) @ segment) / segment_length_squared,
            0.0,
            1.0,
        )
    )
    return min(int(progress * TRACK_QUARTERS_PER_SEGMENT), TRACK_QUARTERS_PER_SEGMENT - 1)


def add_track_speed_sample(
    speed_sums: np.ndarray,
    speed_counts: np.ndarray,
    info: dict[str, object],
    gate_centers: np.ndarray,
) -> None:
    """Accumulate one speed sample in the matching track segment quarter."""
    target_gate_index = int(info["target_gate"])
    quarter_index = track_quarter_index(
        np.asarray(info["position"], dtype=np.float64),
        target_gate_index,
        gate_centers,
    )
    speed = float(info["linear_speed"])
    if not np.isfinite(speed):
        raise ValueError("linear_speed must be finite")
    speed_sums[target_gate_index, quarter_index] += speed
    speed_counts[target_gate_index, quarter_index] += 1


def track_speed_episode_metrics(
    speed_sums: np.ndarray,
    speed_counts: np.ndarray,
) -> dict[str, float]:
    """Return per-quarter episode mean speeds for bins visited at least once."""
    if speed_sums.shape != speed_counts.shape or speed_sums.ndim != 2:
        raise ValueError("Track speed accumulators must have the same 2D shape")
    metrics: dict[str, float] = {}
    for segment_index in range(speed_sums.shape[0]):
        for quarter_index in range(speed_sums.shape[1]):
            count = speed_counts[segment_index, quarter_index]
            if count > 0:
                metrics[track_speed_metric_name(segment_index, quarter_index)] = float(
                    speed_sums[segment_index, quarter_index] / count
                )
    return metrics


def evaluate_agent(
    agent: PPOAgent,
    env: DroneEnv,
    episodes: int | None = None,
    max_steps: int | None = None,
) -> dict[str, float]:
    """Evaluate deterministic recovery on a fixed suite of perturbed resets."""
    episode_count = config.EVAL_EPISODES if episodes is None else episodes
    step_limit = int(config.EVAL_SECONDS * config.CONTROL_HZ) if max_steps is None else max_steps
    if episode_count < 1:
        raise ValueError("Evaluation requires at least one episode")
    rewards: list[float] = []
    lengths: list[float] = []
    gate_rates: list[float] = []
    invalid_rates: list[float] = []
    lap_counts: list[float] = []
    segment_times: list[float] = []
    survivors = 0
    for episode in range(episode_count):
        observation = env.reset(
            seed=config.EVAL_SEED + episode,
            randomize=True,
            difficulty=1.0,
        )
        total_reward = 0.0
        terminated = False
        episode_length = 0
        info: dict[str, object] = {}
        for _ in range(step_limit):
            action, _ = agent.act(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            episode_length += 1
            if terminated or truncated:
                break
        survived = not terminated
        evaluation_minutes = (step_limit / config.CONTROL_HZ) / 60.0
        rewards.append(total_reward)
        lengths.append(float(episode_length))
        gate_rates.append(float(info["valid_crossings"]) / evaluation_minutes)
        invalid_rates.append(float(info["invalid_crossings"]) / evaluation_minutes)
        lap_counts.append(float(info["laps"]))
        segment_times.extend(env.course.segment_times)
        survivors += int(survived)
    return {
        "eval_reward": float(np.mean(rewards)),
        "eval_episode_length": float(np.mean(lengths)),
        "eval_survival_rate": float(survivors / episode_count),
        "eval_valid_gates_per_minute": float(np.mean(gate_rates)),
        "eval_invalid_crossings_per_minute": float(np.mean(invalid_rates)),
        "eval_laps": float(np.mean(lap_counts)),
        "eval_mean_segment_seconds": float(
            np.mean(segment_times) if segment_times else step_limit / config.CONTROL_HZ
        ),
    }


def evaluation_score(metrics: dict[str, float]) -> tuple[float, ...]:
    """Rank race throughput before secondary safety and shaping metrics."""
    return (
        metrics["eval_valid_gates_per_minute"],
        -metrics["eval_mean_segment_seconds"],
        -metrics["eval_invalid_crossings_per_minute"],
        metrics["eval_survival_rate"],
        metrics["eval_reward"],
    )


def evaluation_is_due(episode_number: int, enabled: bool, interval: int) -> bool:
    if not enabled:
        return False
    if interval < 1:
        raise ValueError("evaluation interval must be at least 1")
    return episode_number % interval == 0


def should_render_episode(
    episode_index: int,
    enabled: bool,
    every_n_episodes: int,
) -> bool:
    """Render the first episode, then one complete episode per interval."""
    if every_n_episodes < 1:
        raise ValueError("every_n_episodes must be at least 1")
    return enabled and episode_index % every_n_episodes == 0


def load_pretrained_model(
    agent: PPOAgent,
    enabled: bool,
    source: Path,
) -> bool:
    if not enabled:
        return False
    if not source.is_file():
        raise FileNotFoundError(f"Pretrained model not found: {source}")
    agent.load(source)
    return True


def train(episodes: int = config.TRAIN_EPISODES) -> None:
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    env = DroneEnv(rendering=config.RENDER_TRAINING, headless=not config.RENDER_TRAINING)
    eval_env = DroneEnv(
        rendering=False,
        headless=True,
        max_episode_steps=int(config.EVAL_SECONDS * config.CONTROL_HZ),
    )
    device = choose_device()
    agent = PPOAgent(
        config.OBSERVATION_SIZE,
        config.ACTION_SIZE,
        env.hover_command,
        device,
    )
    pretrained_loaded = load_pretrained_model(
        agent,
        config.LOAD_MODEL,
        config.LOAD_MODEL_PATH,
    )
    collector = DataCollector(config.VISUALIZATION_DIR)
    if pretrained_loaded:
        print(f"loaded_pretrained_model_from={config.LOAD_MODEL_PATH} training_starts_at=0")

    if config.PRETRAIN_ENABLED and not pretrained_loaded:
        teacher_observations, teacher_targets = collect_teacher_dataset(
            env,
            config.PRETRAIN_EPISODES,
            config.PRETRAIN_STEPS_PER_EPISODE,
        )
        pretrain_metrics = agent.pretrain(
            teacher_observations,
            teacher_targets,
            epochs=config.PRETRAIN_EPOCHS,
            learning_rate=config.PRETRAIN_LEARNING_RATE,
        )
        collector.add(**pretrain_metrics)
        print(
            f"pretrain_samples={len(teacher_observations)} "
            f"pretrain_loss={pretrain_metrics['pretrain_loss']:.6f}"
        )
        replay_observations = teacher_observations
        replay_targets = teacher_targets
        for dagger_round in range(config.PRETRAIN_DAGGER_ROUNDS):
            student_observations, student_targets = collect_student_teacher_dataset(
                agent,
                env,
                config.PRETRAIN_DAGGER_EPISODES,
                config.PRETRAIN_DAGGER_STEPS,
            )
            replay_observations = np.concatenate((replay_observations, student_observations))
            replay_targets = np.concatenate((replay_targets, student_targets))
            pretrain_metrics = agent.pretrain(
                replay_observations,
                replay_targets,
                epochs=config.PRETRAIN_DAGGER_EPOCHS,
                learning_rate=config.PRETRAIN_LEARNING_RATE,
            )
            collector.add(**pretrain_metrics)
            print(
                f"dagger_round={dagger_round + 1}/{config.PRETRAIN_DAGGER_ROUNDS} "
                f"samples={len(replay_observations)} "
                f"loss={pretrain_metrics['pretrain_loss']:.6f}"
            )
    best_evaluation_score: tuple[float, ...] | None = None
    if config.EVAL_ENABLED:
        initial_evaluation = evaluate_agent(agent, eval_env)
        initial_evaluation_score = evaluation_score(initial_evaluation)
        if pretrained_loaded and config.BEST_CHECKPOINT_PATH.is_file():
            best_agent = PPOAgent(
                config.OBSERVATION_SIZE,
                config.ACTION_SIZE,
                env.hover_command,
                device,
            )
            best_agent.load(config.BEST_CHECKPOINT_PATH)
            best_evaluation = evaluate_agent(best_agent, eval_env)
            best_evaluation_score = evaluation_score(best_evaluation)
            if (
                config.RESTORE_BEST_ACTOR_ON_REGRESSION
                and initial_evaluation_score < best_evaluation_score
            ):
                agent.load_actor(config.BEST_CHECKPOINT_PATH)
                initial_evaluation = best_evaluation
                initial_evaluation_score = best_evaluation_score
                print("initial_policy_regressed; best actor restored")
        else:
            best_evaluation_score = initial_evaluation_score
            agent.save(config.BEST_CHECKPOINT_PATH)
        initial_evaluation["eval_actor_rollback"] = 0.0
        collector.add(**initial_evaluation)
        print(
            f"baseline_eval_reward={initial_evaluation['eval_reward']:.2f} "
            f"gates_per_min={initial_evaluation['eval_valid_gates_per_minute']:.2f}"
        )
    else:
        print("evaluation_disabled")

    spawn_sampler = AdaptiveSegmentSampler(len(config.GATE_CENTERS))
    spawn_rng = np.random.default_rng(config.SEED + 500_000)
    next_episode = 0
    try:
        for episode in range(episodes):
            difficulty = curriculum_difficulty(episode)
            actor_training_episode = max(0, episode - config.CRITIC_WARMUP_EPISODES)
            teacher_coefficient = teacher_regularization_coefficient(actor_training_episode)
            render_episode = should_render_episode(
                episode,
                config.RENDER_TRAINING,
                config.RENDER_EVERY_N_EPISODES,
            )
            spawn_target_gate, spawn_probability = spawn_sampler.sample(spawn_rng)
            observation = env.reset(
                seed=config.SEED + episode,
                randomize=True,
                difficulty=difficulty,
                target_gate_index=spawn_target_gate,
            )
            episode_reward = 0.0
            episode_length = 0
            update_metrics: dict[str, float] = {}
            track_speed_sums = np.zeros(
                (len(config.GATE_CENTERS), TRACK_QUARTERS_PER_SEGMENT),
                dtype=np.float64,
            )
            track_speed_counts = np.zeros_like(track_speed_sums, dtype=np.int64)
            for _ in range(config.MAX_EPISODE_STEPS):
                attempted_segment = env.course.target_index
                action, action_info = agent.act(observation)
                next_observation, reward, terminated, truncated, info = env.step(action)
                add_track_speed_sample(
                    track_speed_sums,
                    track_speed_counts,
                    info,
                    config.GATE_CENTERS,
                )
                segment_succeeded = int(info["step_valid_crossings"]) > 0
                if segment_succeeded:
                    spawn_sampler.record(attempted_segment, success=True)
                elif terminated or truncated:
                    spawn_sampler.record(attempted_segment, success=False)
                agent.store(
                    observation,
                    action_info,
                    reward,
                    terminated,
                    truncated,
                    reference_action=racing_motor_action(observation, env.hover_command),
                )
                episode_reward += reward
                episode_length += 1
                if rollout_is_ready(len(agent.buffer), config.ROLLOUT_STEPS):
                    bootstrap = 0.0 if terminated else agent.value(next_observation)
                    update_metrics = agent.update(
                        bootstrap,
                        teacher_coefficient,
                        train_actor=episode >= config.CRITIC_WARMUP_EPISODES,
                    ) or {}
                    if update_metrics:
                        collector.add(**update_metrics)
                if render_episode:
                    env.render(auto_track=config.TRAIN_CAMERA_AUTO_TRACK)
                observation = next_observation
                if terminated or truncated:
                    break

            collector.add(
                episode_reward=episode_reward,
                episode_length=float(episode_length),
                final_position_error=float(
                    np.linalg.norm(env.course.target_gate.center - np.asarray(info["position"]))
                ),
                final_upright=float(info["upright"]),
                curriculum_difficulty=difficulty,
                valid_crossings=float(info["valid_crossings"]),
                invalid_crossings=float(info["invalid_crossings"]),
                laps=float(info["laps"]),
                teacher_coefficient=teacher_coefficient,
                spawn_target_gate=float(spawn_target_gate),
                spawn_target_probability=spawn_probability,
                **track_speed_episode_metrics(track_speed_sums, track_speed_counts),
            )
            next_episode = episode + 1
            evaluation: dict[str, float] | None = None
            if evaluation_is_due(
                next_episode,
                config.EVAL_ENABLED,
                config.EVAL_INTERVAL,
            ):
                evaluation = evaluate_agent(agent, eval_env)
                current_evaluation_score = evaluation_score(evaluation)
                actor_rollback = False
                if (
                    best_evaluation_score is None
                    or current_evaluation_score > best_evaluation_score
                ):
                    best_evaluation_score = current_evaluation_score
                    agent.save(config.BEST_CHECKPOINT_PATH)
                elif (
                    config.RESTORE_BEST_ACTOR_ON_REGRESSION
                    and current_evaluation_score < best_evaluation_score
                ):
                    agent.load_actor(config.BEST_CHECKPOINT_PATH)
                    actor_rollback = True
                evaluation["eval_actor_rollback"] = float(actor_rollback)
                collector.add(**evaluation)
            invalid_details = format_invalid_crossing_details(
                info["invalid_crossing_details"]
            )
            print(
                f"episode={next_episode:04d}/{episodes} reward={episode_reward:9.2f} "
                f"steps={episode_length:4d} difficulty={difficulty:.2f} "
                f"gates={info['valid_crossings']} laps={info['laps']} "
                f"start={format_gate_label(int(info['start_gate']))} "
                f"spawn_target={format_gate_label(spawn_target_gate)} "
                f"spawn_p={spawn_probability:.2f} "
                f"target={format_gate_label(int(info['target_gate']))} "
                f"invalid={info['invalid_crossings']} "
                f"invalid_details={invalid_details} "
                f"stalled={float(info['steps_without_progress']) / config.CONTROL_HZ:.1f}s "
                f"reason={info['done_reason']}"
            )
            if evaluation is not None:
                print(
                    f"  eval_reward={evaluation['eval_reward']:.2f} "
                    f"gates_per_min={evaluation['eval_valid_gates_per_minute']:.2f} "
                    f"segment={evaluation['eval_mean_segment_seconds']:.2f}s "
                    f"invalid_per_min={evaluation['eval_invalid_crossings_per_minute']:.2f}"
                )
                if evaluation["eval_actor_rollback"]:
                    print("  evaluation_regressed; best actor restored, critic preserved")
            if next_episode % config.PLOT_INTERVAL == 0:
                collector.save()
            if next_episode % config.SAVE_INTERVAL == 0:
                agent.save(config.CHECKPOINT_PATH)
        if len(agent.buffer):
            bootstrap = 0.0 if terminated else agent.value(observation)
            final_metrics = agent.update(
                bootstrap,
                teacher_regularization_coefficient(episodes),
                train_actor=True,
            )
            if final_metrics:
                collector.add(**final_metrics)
        agent.save(config.CHECKPOINT_PATH)
        collector.save()
    except KeyboardInterrupt:
        if (
            config.EVAL_ENABLED
            and config.RESTORE_BEST_ACTOR_ON_REGRESSION
            and config.BEST_CHECKPOINT_PATH.is_file()
        ):
            agent.load_actor(config.BEST_CHECKPOINT_PATH)
        agent.save(config.CHECKPOINT_PATH)
        collector.save()
        print("training interrupted; best actor + current critic saved as latest")
    finally:
        env.close()
        eval_env.close()


def run_training_with_optional_profile() -> None:
    if not config.PROFILE:
        train()
        return

    profiler = cProfile.Profile()
    try:
        profiler.enable()
        train()
    finally:
        profiler.disable()
        config.VISUALIZATION_DIR.mkdir(parents=True, exist_ok=True)
        profile_path = config.VISUALIZATION_DIR / "snakeviz_training_profile.prof"
        summary_path = config.VISUALIZATION_DIR / "snakeviz_training_profile.txt"
        profiler.dump_stats(profile_path)
        stream = io.StringIO()
        (
            pstats.Stats(profiler, stream=stream)
            .strip_dirs()
            .sort_stats("cumtime")
            .print_stats(80)
        )
        summary_path.write_text(stream.getvalue(), encoding="utf-8")
        print(
            f"profile_saved={profile_path} profile_summary={summary_path} "
            f"open_with='snakeviz {profile_path}'"
        )


if __name__ == "__main__":
    run_training_with_optional_profile()
