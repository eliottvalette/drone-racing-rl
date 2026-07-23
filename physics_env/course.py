"""Directional non-solid race gates and deterministic course progress tracking."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from .math3d import as_vector3


class CrossingKind(str, Enum):
    NONE = "none"
    VALID = "valid"
    INVALID = "invalid"
    REVERSE = "reverse"


class CrossingReason(str, Enum):
    NONE = "none"
    VALID = "valid"
    WRONG_ORDER = "wrong_order"
    CLEARANCE = "clearance"
    REVERSE = "reverse"


@dataclass(frozen=True)
class Gate:
    center: NDArray[np.float64]
    normal: NDArray[np.float64]
    radius: float

    def __post_init__(self) -> None:
        center = as_vector3(self.center)
        normal = as_vector3(self.normal)
        normal_length = float(np.linalg.norm(normal))
        if normal_length <= 1e-12:
            raise ValueError("Gate normal cannot be zero")
        if self.radius <= 0.0 or not np.isfinite(self.radius):
            raise ValueError("Gate radius must be finite and positive")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "normal", normal / normal_length)
        object.__setattr__(self, "radius", float(self.radius))

    def signed_distance(self, point: NDArray[np.floating]) -> float:
        return float((as_vector3(point) - self.center) @ self.normal)

    def radial_distance(self, point: NDArray[np.floating]) -> float:
        offset = as_vector3(point) - self.center
        in_plane = offset - (offset @ self.normal) * self.normal
        return float(np.linalg.norm(in_plane))

    def contains_all(self, points: NDArray[np.floating]) -> bool:
        return self.clearance_margin(points) >= 0.0

    def clearance_margin(self, points: NDArray[np.floating]) -> float:
        """Return positive radial room when every supplied point fits in the gate."""
        geometry = np.asarray(points, dtype=np.float64)
        if geometry.ndim != 2 or geometry.shape[1] != 3 or not np.all(np.isfinite(geometry)):
            raise ValueError("Clearance geometry must have finite shape (N, 3)")
        offsets = geometry - self.center
        projected = offsets - np.outer(offsets @ self.normal, self.normal)
        maximum_radius = float(np.max(np.linalg.norm(projected, axis=1)))
        return self.radius - maximum_radius


@dataclass(frozen=True)
class CrossingEvent:
    kind: CrossingKind = CrossingKind.NONE
    gate_index: int | None = None
    segment_time: float | None = None
    completed_lap: bool = False
    reason: CrossingReason = CrossingReason.NONE


class Course:
    """Track cyclic ordered progress through a fixed collection of gates."""

    def __init__(self, gates: tuple[Gate, ...], miss_margin: float) -> None:
        if len(gates) < 2:
            raise ValueError("A course requires at least two gates")
        if miss_margin < 0.0 or not np.isfinite(miss_margin):
            raise ValueError("miss_margin must be finite and non-negative")
        self.gates = gates
        self.miss_margin = float(miss_margin)
        self.reset()

    @property
    def target_gate(self) -> Gate:
        return self.gates[self.target_index]

    @property
    def next_gate(self) -> Gate:
        return self.gates[(self.target_index + 1) % len(self.gates)]

    @property
    def next_next_gate(self) -> Gate:
        return self.gates[(self.target_index + 2) % len(self.gates)]

    def reset(self, target_index: int = 0) -> None:
        if not 0 <= target_index < len(self.gates):
            raise ValueError("target_index is outside the course")
        self.target_index = target_index
        self.valid_crossings = 0
        self.invalid_crossings = 0
        self.laps = 0
        self.segment_times: list[float] = []
        self.last_valid_time = 0.0

    def observe_motion(
        self,
        previous_center: NDArray[np.floating],
        current_center: NDArray[np.floating],
        clearance_points: NDArray[np.floating],
        simulation_time: float,
    ) -> CrossingEvent:
        previous = as_vector3(previous_center)
        current = as_vector3(current_center)
        for gate_index, gate in enumerate(self.gates):
            previous_distance = gate.signed_distance(previous)
            current_distance = gate.signed_distance(current)
            forward = previous_distance < 0.0 <= current_distance
            reverse = previous_distance > 0.0 >= current_distance
            if not (forward or reverse):
                continue
            if gate.radial_distance(current) > gate.radius + self.miss_margin:
                if forward and gate_index == self.target_index:
                    self.invalid_crossings += 1
                    return CrossingEvent(
                        kind=CrossingKind.INVALID,
                        gate_index=gate_index,
                        reason=CrossingReason.CLEARANCE,
                    )
                continue
            if reverse:
                self.invalid_crossings += 1
                return CrossingEvent(
                    kind=CrossingKind.REVERSE,
                    gate_index=gate_index,
                    reason=CrossingReason.REVERSE,
                )
            if gate_index != self.target_index:
                self.invalid_crossings += 1
                return CrossingEvent(
                    kind=CrossingKind.INVALID,
                    gate_index=gate_index,
                    reason=CrossingReason.WRONG_ORDER,
                )
            if not gate.contains_all(clearance_points):
                self.invalid_crossings += 1
                return CrossingEvent(
                    kind=CrossingKind.INVALID,
                    gate_index=gate_index,
                    reason=CrossingReason.CLEARANCE,
                )

            segment_time = max(0.0, float(simulation_time) - self.last_valid_time)
            self.last_valid_time = float(simulation_time)
            self.segment_times.append(segment_time)
            self.valid_crossings += 1
            completed_lap = self.valid_crossings % len(self.gates) == 0
            self.laps += int(completed_lap)
            self.target_index = (self.target_index + 1) % len(self.gates)
            return CrossingEvent(
                kind=CrossingKind.VALID,
                gate_index=gate_index,
                segment_time=segment_time,
                completed_lap=completed_lap,
                reason=CrossingReason.VALID,
            )
        return CrossingEvent()
