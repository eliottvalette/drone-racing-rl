"""Projection and drawing primitives for cuboids and the ground grid."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pygame
from numpy.typing import NDArray

from .camera import Camera3D

CUBOID_FACES = (
    (0, 1, 3, 2),
    (4, 6, 7, 5),
    (0, 4, 5, 1),
    (2, 3, 7, 6),
    (0, 2, 6, 4),
    (1, 5, 7, 3),
)


def draw_ground(screen: pygame.Surface, camera: Camera3D, extent: int = 20) -> None:
    visible_tiles: list[tuple[float, list[tuple[int, int]], tuple[int, int, int]]] = []
    for x in range(-extent, extent):
        for z in range(-extent, extent):
            corners = (
                np.array([x, 0.0, z], dtype=np.float64),
                np.array([x + 1, 0.0, z], dtype=np.float64),
                np.array([x + 1, 0.0, z + 1], dtype=np.float64),
                np.array([x, 0.0, z + 1], dtype=np.float64),
            )
            projected = [camera.project(corner) for corner in corners]
            if any(point is None for point in projected):
                continue
            visible = [point for point in projected if point is not None]
            depth = float(np.mean([point[2] for point in visible]))
            fade = int(np.clip(68.0 - depth * 1.3, 32.0, 66.0))
            checker_offset = 5 if (x + z) % 2 == 0 else 0
            color = (fade + checker_offset, fade + checker_offset + 4, fade + checker_offset + 7)
            visible_tiles.append((depth, [point[:2] for point in visible], color))

    for _, points, color in sorted(visible_tiles, reverse=True):
        pygame.draw.polygon(screen, color, points)
        pygame.draw.polygon(screen, (34, 39, 43), points, 1)


def draw_cuboid(
    screen: pygame.Surface,
    camera: Camera3D,
    vertices: NDArray[np.float64],
    color: tuple[int, int, int],
) -> None:
    projected = [camera.project(vertex) for vertex in vertices]
    faces: list[tuple[float, tuple[int, ...]]] = []
    for face in CUBOID_FACES:
        points = [projected[index] for index in face]
        if all(point is not None for point in points):
            depth = float(np.mean([point[2] for point in points if point is not None]))
            faces.append((depth, face))
    for _, face in sorted(faces, reverse=True):
        points_2d = [projected[index][:2] for index in face if projected[index] is not None]
        pygame.draw.polygon(screen, color, points_2d)
        pygame.draw.polygon(screen, (15, 18, 20), points_2d, 2)


def draw_polyline(
    screen: pygame.Surface,
    camera: Camera3D,
    points: Iterable[NDArray[np.float64]],
    color: tuple[int, int, int],
    width: int,
) -> None:
    projected = [camera.project(point) for point in points]
    visible = [point[:2] for point in projected if point is not None]
    if len(visible) >= 2:
        pygame.draw.lines(screen, color, False, visible, width)
