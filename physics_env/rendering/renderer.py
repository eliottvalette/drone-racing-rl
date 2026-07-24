"""Pygame scene renderer and telemetry overlay."""

from __future__ import annotations

import numpy as np
import pygame

import config
from physics_env.course import Course
from physics_env.drone import Drone

from .camera import Camera3D
from .primitives import draw_cuboid, draw_ground, draw_polyline

MOTOR_GAUGE_COLORS = (
    (255, 125, 95),
    (90, 195, 255),
    (105, 220, 145),
    (190, 135, 255),
    (255, 210, 85),
    (245, 115, 220),
)


def motor_bar_fill_height(command: float, bar_height: int) -> int:
    """Convert a normalized motor command to a clipped vertical fill height."""
    if bar_height < 1:
        raise ValueError("bar_height must be at least 1")
    return round(float(np.clip(command, 0.0, 1.0)) * bar_height)


def course_status_line(course: Course) -> str:
    """Format dynamic race progress without assuming a four-gate course."""
    return (
        f"target {course.target_index + 1}/{len(course.gates)}   "
        f"gates {course.valid_crossings}   laps {course.laps}   "
        f"invalid {course.invalid_crossings}"
    )


class DroneRenderer:
    def __init__(self, width: int, height: int, headless: bool = False) -> None:
        pygame.init()
        self.width = width
        self.height = height
        self.headless = headless
        if headless:
            self.screen = pygame.Surface((width, height))
        else:
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption("Drone RL — moteur physique 3D")
        self.camera = Camera3D(width, height)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 20)

    def _draw_motor_gauges(self, motor_commands: np.ndarray, x: int, y: int) -> None:
        commands = np.asarray(motor_commands, dtype=np.float64)
        if commands.shape != (config.ACTION_SIZE,):
            raise ValueError(
                f"Expected {config.ACTION_SIZE} motor commands, got shape {commands.shape}"
            )

        self.screen.blit(self.small_font.render("MOTORS", True, (180, 188, 195)), (x, y))
        gauge_top = y + 21
        gauge_width = 22
        gauge_height = 72
        gauge_gap = 14
        for index, (command, color) in enumerate(zip(commands, MOTOR_GAUGE_COLORS, strict=True)):
            gauge_x = x + index * (gauge_width + gauge_gap)
            outer = pygame.Rect(gauge_x, gauge_top, gauge_width, gauge_height)
            inner = outer.inflate(-4, -4)
            pygame.draw.rect(self.screen, (38, 44, 50), outer, border_radius=3)
            fill_height = motor_bar_fill_height(float(command), inner.height)
            if fill_height > 0:
                fill = pygame.Rect(
                    inner.x,
                    inner.bottom - fill_height,
                    inner.width,
                    fill_height,
                )
                pygame.draw.rect(self.screen, color, fill, border_radius=1)
            pygame.draw.line(
                self.screen,
                (92, 101, 110),
                (inner.left, inner.centery),
                (inner.right, inner.centery),
            )
            pygame.draw.rect(self.screen, (180, 188, 195), outer, width=2, border_radius=3)
            label = self.small_font.render(f"M{index + 1}", True, (220, 225, 230))
            self.screen.blit(label, (outer.centerx - label.get_width() // 2, outer.bottom + 4))

    def _draw_course(self, course: Course) -> None:
        up = np.array([0.0, 1.0, 0.0])
        for index, gate in enumerate(course.gates):
            horizontal = np.cross(up, gate.normal)
            angles = np.linspace(0.0, 2.0 * np.pi, 49)
            points = [
                gate.center + gate.radius * (np.cos(angle) * up + np.sin(angle) * horizontal)
                for angle in angles
            ]
            if index == course.target_index:
                color, width = (255, 205, 70), 5
            elif index == (course.target_index + 1) % len(course.gates):
                color, width = (80, 205, 245), 3
            else:
                color, width = (120, 130, 140), 2
            draw_polyline(self.screen, self.camera, points, color, width)
            draw_polyline(
                self.screen,
                self.camera,
                [gate.center - gate.normal * 0.65, gate.center + gate.normal * 0.65],
                color,
                width,
            )
            arrow_tip = gate.center + gate.normal * 0.65
            arrow_side = horizontal * 0.20
            arrow_back = arrow_tip - gate.normal * 0.28
            draw_polyline(
                self.screen,
                self.camera,
                [arrow_back + arrow_side, arrow_tip, arrow_back - arrow_side],
                color,
                width,
            )
            projected = self.camera.project(gate.center + up * (gate.radius + 0.25))
            if projected is not None:
                label = self.font.render(str(index + 1), True, color)
                self.screen.blit(label, (projected[0] - label.get_width() // 2, projected[1]))

    def render(
        self,
        drone: Drone,
        reward: float,
        done_reason: str,
        motor_commands: np.ndarray,
        control_mode: str | None = None,
        course: Course | None = None,
        auto_track_target: np.ndarray | None = None,
    ) -> None:
        if auto_track_target is not None:
            self.camera.follow(
                auto_track_target,
                height=config.TRAIN_CAMERA_HEIGHT,
                distance=config.TRAIN_CAMERA_DISTANCE,
            )
        self.screen.fill((22, 26, 30))
        draw_ground(self.screen, self.camera)
        if course is not None:
            self._draw_course(course)
        draw_cuboid(self.screen, self.camera, drone.body.world_vertices(), (225, 228, 232))

        rotation = drone.body.rotation_matrix
        center = drone.body.position
        rotor_points = [center + rotation @ point for point in drone.rotor_positions_body]
        for index, rotor in enumerate(rotor_points):
            center_projected = self.camera.project(center)
            rotor_projected = self.camera.project(rotor)
            if center_projected is not None and rotor_projected is not None:
                pygame.draw.line(
                    self.screen, (115, 125, 135), center_projected[:2], rotor_projected[:2], 5
                )
                radius = max(4, int(24 / max(rotor_projected[2], 0.2)))
                intensity = int(80 + 175 * motor_commands[index])
                pygame.draw.circle(
                    self.screen,
                    (intensity, 90, 255 - intensity // 2),
                    rotor_projected[:2],
                    radius,
                    3,
                )
        side_points = [
            center + rotation @ point for point in drone.side_thruster_positions_body
        ]
        side_directions = [rotation @ direction for direction in drone.side_thruster_directions_body]
        for index, (thruster, direction) in enumerate(zip(side_points, side_directions, strict=True)):
            thruster_projected = self.camera.project(thruster)
            if thruster_projected is None:
                continue
            command_index = 4 + index
            command = float(motor_commands[command_index])
            thrust_scale = (command - 0.5) * 2.0
            exhaust_end = thruster - direction * thrust_scale * 0.75
            exhaust_projected = self.camera.project(exhaust_end)
            if exhaust_projected is not None:
                pygame.draw.line(
                    self.screen,
                    MOTOR_GAUGE_COLORS[command_index],
                    thruster_projected[:2],
                    exhaust_projected[:2],
                    4,
                )
            radius = max(4, int(18 / max(thruster_projected[2], 0.2)))
            pygame.draw.circle(
                self.screen,
                MOTOR_GAUGE_COLORS[command_index],
                thruster_projected[:2],
                radius,
                3,
            )

        up = rotation[:, 1]
        speed = float(np.linalg.norm(drone.body.linear_velocity))
        lines = [
            f"reward {reward:+.3f}   state {done_reason}",
            f"position {drone.body.position.round(2)} m",
            f"speed {speed:.2f} m/s   upright {up[1]:.3f}",
        ]
        if course is not None:
            lines.append(course_status_line(course))
        if control_mode is not None:
            lines.insert(0, f"control {control_mode}   [Tab: changer]")
        for row, line in enumerate(lines):
            self.screen.blit(self.font.render(line, True, (235, 238, 240)), (18, 16 + row * 24))
        self._draw_motor_gauges(motor_commands, x=18, y=24 + len(lines) * 24)

        help_lines = (
            "1-4/9/0: augmenter moteurs | 5-8/O/P: diminuer",
            "Tab: agent/manuel | H: neutre | C: couper | Espace: reset | Échap: quitter",
            "Caméra Z/S Q/D A/E | flèches: tourner",
        )
        for row, line in enumerate(help_lines):
            text = self.small_font.render(line, True, (180, 188, 195))
            self.screen.blit(text, (18, self.height - 72 + row * 20))

        if not self.headless:
            pygame.display.flip()

    def close(self) -> None:
        pygame.quit()
