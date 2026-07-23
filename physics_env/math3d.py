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


def cross3(left: NDArray[np.floating], right: NDArray[np.floating]) -> Vector:
    """Return the 3D cross product for already validated hot-path vectors."""
    return np.array(
        [
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        ],
        dtype=np.float64,
    )


def norm3(value: NDArray[np.floating]) -> float:
    """Return the Euclidean norm for an already validated 3D vector."""
    return math.sqrt(float(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]))


def normalize_quaternion_components(
    w: float,
    x: float,
    y: float,
    z: float,
) -> Vector:
    """Normalize explicit quaternion components."""
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(norm) or norm <= 1e-15:
        raise ValueError("Quaternion must have a finite, non-zero norm")
    inverse_norm = 1.0 / norm
    return np.array(
        [w * inverse_norm, x * inverse_norm, y * inverse_norm, z * inverse_norm],
        dtype=np.float64,
    )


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
    return quaternion_components_to_matrix(w, x, y, z)


def quaternion_components_to_matrix(
    w: float,
    x: float,
    y: float,
    z: float,
) -> NDArray[np.float64]:
    """Convert already normalized quaternion components into a rotation matrix."""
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


def integrate_quaternion_trusted(
    quaternion: NDArray[np.floating],
    angular_velocity_world: NDArray[np.floating],
    dt: float,
) -> Vector:
    """Integrate an already validated quaternion and 3D angular velocity."""
    speed = norm3(angular_velocity_world)
    if speed <= 1e-15 or dt == 0.0:
        return normalize_quaternion_components(
            float(quaternion[0]),
            float(quaternion[1]),
            float(quaternion[2]),
            float(quaternion[3]),
        )
    half_angle = 0.5 * speed * dt
    scale = math.sin(half_angle) / speed
    dw = math.cos(half_angle)
    dx = float(angular_velocity_world[0]) * scale
    dy = float(angular_velocity_world[1]) * scale
    dz = float(angular_velocity_world[2]) * scale
    qw, qx, qy, qz = quaternion
    return normalize_quaternion_components(
        dw * qw - dx * qx - dy * qy - dz * qz,
        dw * qx + dx * qw + dy * qz - dz * qy,
        dw * qy - dx * qz + dy * qw + dz * qx,
        dw * qz + dx * qy - dy * qx + dz * qw,
    )
