"""Minimal perspective camera for the Pygame viewer."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


class Camera3D:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.position = np.array([-3.2, 2.5, -3.2], dtype=np.float64)
        self.yaw = 0.78
        self.pitch = -0.32
        self.near = 0.05
        self.focal_length = min(width, height) * 0.70

    def project(self, point_world: NDArray[np.floating]) -> tuple[int, int, float] | None:
        relative = np.asarray(point_world, dtype=np.float64) - self.position
        cos_yaw, sin_yaw = math.cos(self.yaw), math.sin(self.yaw)
        x = relative[0] * cos_yaw - relative[2] * sin_yaw
        z = relative[0] * sin_yaw + relative[2] * cos_yaw
        cos_pitch, sin_pitch = math.cos(self.pitch), math.sin(self.pitch)
        y = relative[1] * cos_pitch - z * sin_pitch
        depth = relative[1] * sin_pitch + z * cos_pitch
        if depth <= self.near:
            return None
        scale = self.focal_length / depth
        screen_x = self.width / 2.0 + x * scale
        screen_y = self.height / 2.0 - y * scale
        if not np.all(np.isfinite([screen_x, screen_y, depth])):
            return None
        return int(screen_x), int(screen_y), float(depth)

    def move(self, forward: float, right: float, vertical: float) -> None:
        forward_vector = np.array([math.sin(self.yaw), 0.0, math.cos(self.yaw)])
        right_vector = np.array([math.cos(self.yaw), 0.0, -math.sin(self.yaw)])
        self.position += forward_vector * forward + right_vector * right
        self.position[1] += vertical

    def follow(self, target: NDArray[np.floating], height: float, distance: float) -> None:
        """Keep a world-space target centered from a fixed elevated chase angle."""
        target_position = np.asarray(target, dtype=np.float64)
        if target_position.shape != (3,) or not np.all(np.isfinite(target_position)):
            raise ValueError("Camera follow target must be a finite 3-vector")
        if height <= 0.0 or distance <= 0.0:
            raise ValueError("Camera follow height and distance must be positive")
        forward = np.array([math.sin(self.yaw), 0.0, math.cos(self.yaw)])
        self.position = target_position - forward * distance
        self.position[1] += height
        self.pitch = math.atan2(-height, distance)

    def rotate(self, yaw_delta: float, pitch_delta: float) -> None:
        self.yaw += yaw_delta
        self.pitch = float(np.clip(self.pitch + pitch_delta, -1.45, 1.45))
