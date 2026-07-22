"""Training metric storage and deterministic plot generation."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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
        plot_names = (
            "episode_reward",
            "valid_crossings",
            "laps",
            "eval_valid_gates_per_minute",
            "eval_mean_segment_seconds",
            "invalid_crossings",
        )
        figure, axes = plt.subplots(2, 3, figsize=(15, 8))
        for axis, name in zip(axes.flat, plot_names, strict=False):
            values = self.metrics.get(name, [])
            axis.set_title(name.replace("_", " ").title())
            if values:
                axis.plot(values, linewidth=1.0, alpha=0.8)
                if len(values) >= 10:
                    kernel = np.ones(10) / 10.0
                    smoothed = np.convolve(values, kernel, mode="valid")
                    axis.plot(range(9, len(values)), smoothed, linewidth=2.0)
            axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(destination, dpi=160)
        plt.close(figure)
        return destination
