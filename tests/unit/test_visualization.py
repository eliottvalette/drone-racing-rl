import json
from pathlib import Path

from visualization import DataCollector, track_speed_metric_name


def test_data_collector_ignores_non_finite_values_and_writes_plot(tmp_path: Path) -> None:
    collector = DataCollector(tmp_path)
    for index in range(12):
        collector.add(
            episode_reward=float(index),
            episode_length=10.0,
            final_altitude=1.5,
            final_upright=1.0,
            actor_loss=0.1,
            critic_loss=0.2,
            ignored=float("nan"),
        )
    destination = collector.plot()
    assert destination == tmp_path / "training_metrics.png"
    assert destination.exists()
    assert "ignored" not in collector.metrics


def test_metrics_can_be_restored_and_persisted_as_json(tmp_path: Path) -> None:
    collector = DataCollector(tmp_path)
    collector.restore({"episode_reward": [1.0, 2.0], "eval_valid_gates_per_minute": [8.0]})
    destination = collector.save()
    metrics_path = tmp_path / "training_metrics.json"
    assert destination.exists()
    assert json.loads(metrics_path.read_text()) == {
        "episode_reward": [1.0, 2.0],
        "eval_valid_gates_per_minute": [8.0],
    }


def test_training_dashboard_plots_track_speed_instead_of_laps(tmp_path: Path) -> None:
    collector = DataCollector(tmp_path)
    for index in range(20):
        collector.add(
            episode_reward=float(index),
            valid_crossings=1.0,
            invalid_crossings=0.0,
            eval_valid_gates_per_minute=2.0,
            eval_mean_segment_seconds=3.0,
            laps=99.0,
            **{
                track_speed_metric_name(0, 0): float(index),
                track_speed_metric_name(0, 1): float(index + 1),
            },
        )
    destination = collector.plot()
    assert destination.exists()
    assert collector._track_speed_windows() == ([0.0, 1.0], [19.0, 20.0], ["S1.1", "S1.2"])
