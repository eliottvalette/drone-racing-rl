from pathlib import Path

import numpy as np
import pytest
import torch

import config
from agent import CHECKPOINT_FORMAT_VERSION, PPOAgent, choose_device
from env import DroneEnv
from train import (
    AdaptiveSegmentSampler,
    add_track_speed_sample,
    collect_student_teacher_dataset,
    collect_teacher_dataset,
    curriculum_difficulty,
    evaluate_agent,
    evaluation_is_due,
    evaluation_score,
    format_gate_label,
    format_invalid_crossing_details,
    load_pretrained_model,
    rollout_is_ready,
    should_render_episode,
    teacher_regularization_coefficient,
    track_quarter_index,
    track_speed_episode_metrics,
    train,
)
from visualization import track_speed_metric_name


def test_adaptive_spawn_sampler_starts_uniform_then_prioritizes_failures() -> None:
    sampler = AdaptiveSegmentSampler(segment_count=8)
    np.testing.assert_allclose(sampler.probabilities(), np.full(8, 1.0 / 8.0))

    for segment_index in range(8):
        for _ in range(config.SPAWN_WARMUP_ATTEMPTS):
            sampler.record(segment_index, success=segment_index != 4)

    probabilities = sampler.probabilities()
    assert probabilities[4] > probabilities[0]
    assert probabilities[4] <= config.SPAWN_MAX_PROBABILITY
    assert np.all(probabilities > 0.0)
    assert probabilities.sum() == pytest.approx(1.0)


def test_adaptive_spawn_sampler_warmup_targets_under_sampled_segments() -> None:
    sampler = AdaptiveSegmentSampler(segment_count=8)
    for _ in range(config.SPAWN_WARMUP_ATTEMPTS):
        sampler.record(0, success=True)

    probabilities = sampler.probabilities()
    assert probabilities[0] == 0.0
    np.testing.assert_allclose(probabilities[1:], np.full(7, 1.0 / 7.0))


def test_adaptive_spawn_sampler_updates_success_with_ema() -> None:
    sampler = AdaptiveSegmentSampler(segment_count=8)
    initial = sampler.success_rates.copy()

    sampler.record(0, success=False)

    expected = initial[0] * (1.0 - config.SPAWN_SUCCESS_EMA_ALPHA)
    assert sampler.success_rates[0] == pytest.approx(expected)
    assert sampler.attempts.tolist() == [1, 0, 0, 0, 0, 0, 0, 0]


def test_training_log_gate_diagnostics_are_human_readable() -> None:
    assert format_gate_label(3) == "G4(10,4.8,6)"
    assert format_invalid_crossing_details({}) == "none"
    assert (
        format_invalid_crossing_details({"reverse@G4": 1, "clearance@G4": 2})
        == "clearance@G4:2,reverse@G4:1"
    )


def test_track_speed_metrics_bin_samples_by_segment_quarter() -> None:
    centers = np.array(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 0.0, 4.0],
        ],
        dtype=np.float64,
    )
    assert track_quarter_index(np.array([1.0, 0.0, 0.0]), 1, centers) == 1
    assert track_quarter_index(np.array([4.0, 0.0, 3.9]), 2, centers) == 3

    speed_sums = np.zeros((3, 4), dtype=np.float64)
    speed_counts = np.zeros((3, 4), dtype=np.int64)
    add_track_speed_sample(
        speed_sums,
        speed_counts,
        {"target_gate": 1, "position": np.array([1.0, 0.0, 0.0]), "linear_speed": 6.0},
        centers,
    )
    add_track_speed_sample(
        speed_sums,
        speed_counts,
        {"target_gate": 1, "position": np.array([1.2, 0.0, 0.0]), "linear_speed": 8.0},
        centers,
    )

    assert track_speed_episode_metrics(speed_sums, speed_counts) == {
        track_speed_metric_name(1, 1): 7.0
    }


def test_ppo_update_is_finite_and_checkpoint_round_trips(tmp_path: Path) -> None:
    env = DroneEnv(rendering=False, headless=True)
    observation = env.reset(seed=43)
    agent = PPOAgent(
        observation_size=config.OBSERVATION_SIZE,
        action_size=config.ACTION_SIZE,
        hover_command=env.hover_command,
        device="cpu",
    )

    for index in range(16):
        action, action_info = agent.act(observation)
        next_observation, reward, terminated, truncated, _ = env.step(action)
        agent.store(observation, action_info, reward, terminated, truncated)
        observation = next_observation
        if terminated or truncated:
            observation = env.reset(seed=43 + index)

    metrics = agent.update(last_value=agent.value(observation))
    assert metrics is not None
    assert all(np.isfinite(value) for value in metrics.values())

    checkpoint = tmp_path / "agent.pt"
    agent.save(checkpoint)
    restored = PPOAgent(
        observation_size=config.OBSERVATION_SIZE,
        action_size=config.ACTION_SIZE,
        hover_command=env.hover_command,
        device="cpu",
    )
    restored.load(checkpoint)
    first, _ = agent.act(observation, deterministic=True)
    second, _ = restored.act(observation, deterministic=True)
    np.testing.assert_allclose(first, second)
    env.close()


def test_empty_update_and_invalid_observation_are_handled() -> None:
    agent = PPOAgent(
        observation_size=config.OBSERVATION_SIZE,
        action_size=config.ACTION_SIZE,
        hover_command=0.49,
        device="cpu",
    )
    assert agent.update(last_value=0.0) is None
    with np.testing.assert_raises(ValueError):
        agent.act(np.zeros(18))
    with np.testing.assert_raises(ValueError):
        agent.act(np.full(config.OBSERVATION_SIZE, np.nan))


def test_agent_outputs_direct_motor_targets_and_stores_only_internal_logits() -> None:
    env = DroneEnv()
    observation = env.reset(seed=43)
    agent = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, env.hover_command, "cpu")
    motor_action, action_info = agent.act(observation, deterministic=True)
    agent.store(observation, action_info, 1.0, False, False)
    np.testing.assert_allclose(motor_action, env.drone.neutral_commands, atol=1e-4)
    expected_logits = np.concatenate(
        (
            np.full(4, np.log(env.hover_command / (1.0 - env.hover_command))),
            np.zeros(2),
        )
    )
    np.testing.assert_allclose(
        agent.buffer.action_logits[0],
        expected_logits,
        atol=1e-4,
    )
    env.close()


def test_device_selection_uses_configured_training_device(monkeypatch) -> None:
    monkeypatch.setattr(config, "TRAIN_DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert choose_device() == torch.device("cpu")


def test_auto_device_selection_can_use_mps(monkeypatch) -> None:
    monkeypatch.setattr(config, "TRAIN_DEVICE", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert choose_device() == torch.device("mps")


def test_device_selection_keeps_cuda_support(monkeypatch) -> None:
    monkeypatch.setattr(config, "TRAIN_DEVICE", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert choose_device() == torch.device("cuda")


def test_deterministic_evaluation_reports_episode_metrics() -> None:
    env = DroneEnv()
    agent = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, env.hover_command, "cpu")
    metrics = evaluate_agent(agent, env, episodes=1, max_steps=2)
    assert metrics["eval_episode_length"] == 2.0
    assert metrics["eval_survival_rate"] == 1.0
    assert metrics["eval_valid_gates_per_minute"] == 0.0
    assert np.isfinite(metrics["eval_reward"])
    env.close()


def test_training_render_interval_is_counted_in_episodes() -> None:
    assert should_render_episode(episode_index=0, enabled=True, every_n_episodes=10)
    assert not should_render_episode(episode_index=1, enabled=True, every_n_episodes=10)
    assert not should_render_episode(episode_index=9, enabled=True, every_n_episodes=10)
    assert should_render_episode(episode_index=10, enabled=True, every_n_episodes=10)
    assert not should_render_episode(episode_index=10, enabled=False, every_n_episodes=10)
    with np.testing.assert_raises(ValueError):
        should_render_episode(episode_index=0, enabled=True, every_n_episodes=0)


def test_curriculum_and_teacher_dataset_are_deterministic() -> None:
    assert curriculum_difficulty(0) == config.CURRICULUM_START_DIFFICULTY
    assert curriculum_difficulty(300) < 0.25
    assert curriculum_difficulty(config.CURRICULUM_EPISODES) == 1.0
    assert config.CRITIC_WARMUP_EPISODES == 0
    assert teacher_regularization_coefficient(0) == config.TEACHER_REGULARIZATION_START
    assert teacher_regularization_coefficient(config.TEACHER_REGULARIZATION_EPISODES) == 0.0
    env = DroneEnv()
    observations, targets = collect_teacher_dataset(env, episodes=2, steps_per_episode=3)
    repeated_observations, repeated_targets = collect_teacher_dataset(
        env, episodes=2, steps_per_episode=3
    )
    assert observations.shape == (6, config.OBSERVATION_SIZE)
    assert targets.shape == (6, config.ACTION_SIZE)
    np.testing.assert_array_equal(observations, repeated_observations)
    np.testing.assert_array_equal(targets, repeated_targets)
    agent = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, env.hover_command, "cpu")
    student_observations, student_targets = collect_student_teacher_dataset(
        agent, env, episodes=2, steps_per_episode=3
    )
    assert student_observations.shape == (6, config.OBSERVATION_SIZE)
    assert student_targets.shape == (6, config.ACTION_SIZE)
    env.close()


def test_ppo_rollout_waits_for_target_size_across_episode_boundaries() -> None:
    assert not rollout_is_ready(200, target_steps=512)
    assert not rollout_is_ready(511, target_steps=512)
    assert rollout_is_ready(512, target_steps=512)
    assert rollout_is_ready(700, target_steps=512)
    with pytest.raises(ValueError):
        rollout_is_ready(0, target_steps=0)


def test_best_checkpoint_score_prioritizes_gate_throughput() -> None:
    fast = {
        "eval_valid_gates_per_minute": 8.0,
        "eval_mean_segment_seconds": 6.0,
        "eval_invalid_crossings_per_minute": 1.0,
        "eval_survival_rate": 1.0,
        "eval_reward": 10.0,
    }
    slow_exploiter = {**fast, "eval_valid_gates_per_minute": 4.0, "eval_reward": 1_000.0}
    assert evaluation_score(fast) > evaluation_score(slow_exploiter)


def test_evaluation_can_be_disabled_independently_of_its_interval() -> None:
    assert evaluation_is_due(episode_number=10, enabled=True, interval=10)
    assert not evaluation_is_due(episode_number=9, enabled=True, interval=10)
    assert not evaluation_is_due(episode_number=10, enabled=False, interval=10)


def test_pretrained_model_loading_is_configurable(tmp_path: Path) -> None:
    source = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, 0.49, "cpu")
    source.actor.mean_head.weight.data.fill_(0.125)
    checkpoint = tmp_path / "pretrained.pt"
    source.save(checkpoint)

    initialized = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, 0.49, "cpu")
    assert load_pretrained_model(initialized, enabled=True, source=checkpoint)
    np.testing.assert_allclose(
        initialized.actor.mean_head.weight.detach().numpy(),
        np.full_like(initialized.actor.mean_head.weight.detach().numpy(), 0.125),
    )
    assert not load_pretrained_model(initialized, enabled=False, source=tmp_path / "missing.pt")
    with np.testing.assert_raises(FileNotFoundError):
        load_pretrained_model(initialized, enabled=True, source=tmp_path / "missing.pt")


def test_actor_rollback_restores_policy_but_keeps_trained_critic(tmp_path: Path) -> None:
    best = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, 0.49, "cpu")
    best.actor.mean_head.weight.data.fill_(0.125)
    best.critic.network[-1].weight.data.fill_(0.25)
    checkpoint = tmp_path / "best.pt"
    best.save(checkpoint)

    current = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, 0.49, "cpu")
    current.actor.mean_head.weight.data.fill_(-0.5)
    current.critic.network[-1].weight.data.fill_(0.75)
    critic_before = current.critic.network[-1].weight.detach().clone()
    observation = np.zeros(config.OBSERVATION_SIZE, dtype=np.float32)
    _, action_info = current.act(observation)
    current.store(observation, action_info, 0.0, False, False)

    current.load_actor(checkpoint)

    np.testing.assert_allclose(
        current.actor.mean_head.weight.detach().numpy(),
        np.full_like(current.actor.mean_head.weight.detach().numpy(), 0.125),
    )
    torch.testing.assert_close(current.critic.network[-1].weight, critic_before)
    assert current.actor_optimizer.state == {}
    assert len(current.buffer) == 0


def test_legacy_checkpoint_is_rejected_with_clear_message(tmp_path: Path) -> None:
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"actor": {}}, checkpoint)
    agent = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, 0.49, "cpu")
    with pytest.raises(ValueError, match="incompatible checkpoint format"):
        agent.load(checkpoint)


def test_training_entrypoint_runs_a_tiny_episode(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import train as train_module

    monkeypatch.setattr(config, "MAX_EPISODE_STEPS", 2)
    monkeypatch.setattr(config, "ROLLOUT_STEPS", 2)
    monkeypatch.setattr(config, "PPO_EPOCHS", 1)
    monkeypatch.setattr(config, "PPO_MINIBATCH_SIZE", 2)
    monkeypatch.setattr(config, "SAVE_INTERVAL", 1)
    monkeypatch.setattr(config, "PLOT_INTERVAL", 1)
    monkeypatch.setattr(config, "EVAL_INTERVAL", 1)
    monkeypatch.setattr(config, "EVAL_EPISODES", 1)
    monkeypatch.setattr(config, "EVAL_ENABLED", True)
    monkeypatch.setattr(config, "CHECKPOINT_PATH", tmp_path / "tiny.pt")
    monkeypatch.setattr(config, "BEST_CHECKPOINT_PATH", tmp_path / "tiny_best.pt")
    monkeypatch.setattr(config, "VISUALIZATION_DIR", tmp_path / "plots")
    monkeypatch.setattr(config, "LOAD_MODEL", False)
    monkeypatch.setattr(config, "PRETRAIN_ENABLED", False)
    monkeypatch.setattr(config, "RENDER_TRAINING", False)
    monkeypatch.setattr(train_module, "choose_device", lambda: train_module.torch.device("cpu"))
    train(episodes=1)
    assert (tmp_path / "tiny.pt").exists()
    assert (tmp_path / "tiny_best.pt").exists()
    assert (tmp_path / "plots" / "training_metrics.png").exists()
    assert (tmp_path / "plots" / "training_metrics.json").exists()
    restored_env = DroneEnv()
    restored = PPOAgent(config.OBSERVATION_SIZE, config.ACTION_SIZE, restored_env.hover_command, "cpu")
    restored.load(tmp_path / "tiny.pt")
    checkpoint = torch.load(tmp_path / "tiny.pt", map_location="cpu", weights_only=False)
    assert checkpoint["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert (
        checkpoint["training_config"]["COURSE_ID"]
        == "s_loop_8_x2_large_gates_v1"
    )
    forbidden_state = {
        "actor_optimizer",
        "critic_optimizer",
        "training_state",
        "numpy_rng_state",
        "torch_rng_state",
    }
    assert forbidden_state.isdisjoint(checkpoint)
    restored_env.close()
