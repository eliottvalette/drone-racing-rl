"""Quaternion helpers using the ``[w, x, y, z]`` convention."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]


def as_vector3(value: NDArray[np.floating] | list[float] | tuple[float, ...]) -> Vector:
    """Return a defensive float64 vector and validate its shape and finiteness."""
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"Expected a 3-vector, got shape {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError("Vector values must be finite")
    return vector.copy()


def normalize_quaternion(quaternion: NDArray[np.floating]) -> Vector:
    """Normalize a quaternion, rejecting degenerate or non-finite values."""
    result = np.asarray(quaternion, dtype=np.float64)
    if result.shape != (4,):
        raise ValueError(f"Expected a quaternion of shape (4,), got {result.shape}")
    norm = float(np.linalg.norm(result))
    if not math.isfinite(norm) or norm <= 1e-15:
        raise ValueError("Quaternion must have a finite, non-zero norm")
    return result / norm


def quaternion_multiply(left: NDArray[np.floating], right: NDArray[np.floating]) -> Vector:
    """Return the Hamilton product ``left * right``."""
    w1, x1, y1, z1 = np.asarray(left, dtype=np.float64)
    w2, x2, y2, z2 = np.asarray(right, dtype=np.float64)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quaternion_from_euler(roll: float, pitch: float, yaw: float) -> Vector:
    """Build a body-to-world quaternion from intrinsic XYZ Euler angles."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return normalize_quaternion(
        np.array(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dtype=np.float64,
        )
    )


def quaternion_to_matrix(quaternion: NDArray[np.floating]) -> NDArray[np.float64]:
    """Convert a body-to-world quaternion into a rotation matrix."""
    w, x, y, z = normalize_quaternion(quaternion)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def integrate_quaternion(
    quaternion: NDArray[np.floating],
    angular_velocity_world: NDArray[np.floating],
    dt: float,
) -> Vector:
    """Integrate a body-to-world orientation using a world-frame angular velocity."""
    if dt < 0.0 or not math.isfinite(dt):
        raise ValueError("dt must be finite and non-negative")
    omega = as_vector3(angular_velocity_world)
    speed = float(np.linalg.norm(omega))
    if speed <= 1e-15 or dt == 0.0:
        return normalize_quaternion(quaternion)
    half_angle = 0.5 * speed * dt
    axis = omega / speed
    delta = np.concatenate(([math.cos(half_angle)], axis * math.sin(half_angle)))
    return normalize_quaternion(quaternion_multiply(delta, quaternion))
