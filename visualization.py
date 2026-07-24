"""Training metric storage and deterministic plot generation."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TRACK_SPEED_METRIC_PREFIX = "track_mean_speed_segment_"
TRACK_QUARTERS_PER_SEGMENT = 4
SCATTER_RAW_METRICS = frozenset(
    {
        "episode_reward",
        "valid_crossings",
        "invalid_crossings",
    }
)


class DataCollector:
    """Collect scalar episode metrics and render a compact training dashboard."""

    def __init__(self, output_directory: Path) -> None:
        self.output_directory = output_directory
        self.metrics: dict[str, list[float]] = defaultdict(list)

    def add(self, **metrics: float) -> None:
        for name, value in metrics.items():
            if np.isfinite(value):
                self.metrics[name].append(float(value))

    def restore(self, metrics: dict[str, list[float]]) -> None:
        """Restore finite scalar histories embedded in a training checkpoint."""
        restored: dict[str, list[float]] = defaultdict(list)
        for name, values in metrics.items():
            restored[name] = [float(value) for value in values if np.isfinite(value)]
        self.metrics = restored

    def save(self) -> Path:
        """Persist both machine-readable metrics and the visual dashboard."""
        self.output_directory.mkdir(parents=True, exist_ok=True)
        destination = self.output_directory / "training_metrics.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(dict(self.metrics), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(destination)
        return self.plot()

    def plot(self) -> Path:
        self.output_directory.mkdir(parents=True, exist_ok=True)
        destination = self.output_directory / "training_metrics.png"
        self._apply_dark_curve_style()
        plot_names = (
            "episode_reward",
            "valid_crossings",
            "mean_speed_on_track",
            "eval_valid_gates_per_minute",
            "eval_mean_segment_seconds",
            "invalid_crossings",
        )
        figure, axes = plt.subplots(2, 3, figsize=(15, 8))
        for axis, name in zip(axes.flat, plot_names, strict=False):
            if name == "mean_speed_on_track":
                self._plot_mean_speed_on_track(axis)
                continue
            values = self.metrics.get(name, [])
            axis.set_title(name.replace("_", " ").title())
            if values:
                if name in SCATTER_RAW_METRICS:
                    axis.scatter(
                        range(len(values)),
                        values,
                        s=9,
                        alpha=0.55,
                        color="#7BDFF2",
                        linewidths=0,
                    )
                else:
                    axis.plot(values, linewidth=1.0, alpha=0.8, color="#7BDFF2")
                if len(values) >= 10:
                    kernel = np.ones(10) / 10.0
                    smoothed = np.convolve(values, kernel, mode="valid")
                    axis.plot(
                        range(9, len(values)),
                        smoothed,
                        linewidth=2.0,
                        color="#FFD166",
                    )
            axis.grid(alpha=0.25, color="#2a3340")
            axis.set_facecolor("#0e1117")
        figure.tight_layout()
        figure.savefig(destination, dpi=160)
        plt.close(figure)
        return destination

    def _apply_dark_curve_style(self) -> None:
        plt.style.use("dark_background")
        plt.rcParams.update(
            {
                "axes.facecolor": "#0e1117",
                "figure.facecolor": "#0e1117",
                "figure.edgecolor": "#0e1117",
                "savefig.facecolor": "#0e1117",
                "savefig.edgecolor": "#0e1117",
                "axes.edgecolor": "#55606e",
                "axes.labelcolor": "#dddddd",
                "axes.titlecolor": "#f2f4f8",
                "text.color": "#dddddd",
                "xtick.color": "#bbbbbb",
                "ytick.color": "#bbbbbb",
                "grid.color": "#2a3340",
            }
        )

    def _plot_mean_speed_on_track(self, axis: plt.Axes) -> None:
        early_values, late_values, labels = self._track_speed_windows()
        axis.set_title("Mean Speed On Track")
        if not labels:
            axis.text(
                0.5,
                0.5,
                "No track speed data",
                ha="center",
                va="center",
                color="#bbbbbb",
                transform=axis.transAxes,
            )
            axis.grid(alpha=0.25, color="#2a3340")
            axis.set_facecolor("#0e1117")
            return
        x = np.arange(len(labels), dtype=np.float64)
        axis.plot(
            x,
            early_values,
            linewidth=2.2,
            label="First 5%",
            color="#60A5FA",
        )
        axis.plot(
            x,
            late_values,
            linewidth=2.2,
            label="Last 5%",
            color="#80ED99",
        )
        axis.fill_between(x, early_values, alpha=0.12, color="#60A5FA")
        axis.fill_between(x, late_values, alpha=0.12, color="#80ED99")
        axis.set_ylabel("m/s")
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=65, ha="right", fontsize=7)
        for boundary in range(TRACK_QUARTERS_PER_SEGMENT, len(labels), TRACK_QUARTERS_PER_SEGMENT):
            axis.axvline(
                boundary - 0.5,
                color="#FFD166",
                linewidth=0.8,
                alpha=0.45,
            )
        axis.legend(facecolor="#0e1117", edgecolor="#55606e")
        axis.grid(axis="y", alpha=0.25, color="#2a3340")
        axis.set_facecolor("#0e1117")

    def _track_speed_windows(self) -> tuple[list[float], list[float], list[str]]:
        early_values: list[float] = []
        late_values: list[float] = []
        labels: list[str] = []
        for name in sorted(self.metrics, key=_track_speed_sort_key):
            if not name.startswith(TRACK_SPEED_METRIC_PREFIX):
                continue
            values = self.metrics[name]
            if not values:
                continue
            window_size = max(1, int(np.ceil(len(values) * 0.05)))
            early_values.append(float(np.mean(values[:window_size])))
            late_values.append(float(np.mean(values[-window_size:])))
            labels.append(_track_speed_label(name))
        return early_values, late_values, labels


def track_speed_metric_name(segment_index: int, quarter_index: int) -> str:
    if segment_index < 0:
        raise ValueError("segment_index must be non-negative")
    if not 0 <= quarter_index < TRACK_QUARTERS_PER_SEGMENT:
        raise ValueError("quarter_index is outside the segment")
    return f"{TRACK_SPEED_METRIC_PREFIX}{segment_index:02d}_q{quarter_index + 1}"


def _track_speed_label(metric_name: str) -> str:
    segment, quarter = _parse_track_speed_metric(metric_name)
    return f"S{segment + 1}.{quarter + 1}"


def _track_speed_sort_key(metric_name: str) -> tuple[int, int, str]:
    if not metric_name.startswith(TRACK_SPEED_METRIC_PREFIX):
        return (10**9, 10**9, metric_name)
    segment, quarter = _parse_track_speed_metric(metric_name)
    return (segment, quarter, metric_name)


def _parse_track_speed_metric(metric_name: str) -> tuple[int, int]:
    remainder = metric_name.removeprefix(TRACK_SPEED_METRIC_PREFIX)
    segment_text, quarter_text = remainder.split("_q", maxsplit=1)
    return int(segment_text), int(quarter_text) - 1
