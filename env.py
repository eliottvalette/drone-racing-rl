"""RL environment and executable free-flight Pygame runner."""

from __future__ import annotations

import argparse
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pygame
from numpy.typing import NDArray

import config
from physics_env import (
    Course,
    CrossingEvent,
    CrossingKind,
    CrossingReason,
    Drone,
    Gate,
    GroundContactSolver,
    PhysicsWorld,
    RigidBody,
)
from physics_env.math3d import quaternion_from_euler
from physics_env.rendering import DroneRenderer


class ControlMode(str, Enum):
    POLICY = "AGENT"
    MANUAL = "MANUEL"


class MotorPolicy(Protocol):
    def act(self, observation: NDArray[np.floating]) -> NDArray[np.float32]: ...


def toggle_control_mode(mode: ControlMode) -> ControlMode:
    if mode is ControlMode.POLICY:
        return ControlMode.MANUAL
    return ControlMode.POLICY


def gate_passage_reward(segment_time: float, centering_fraction: float) -> float:
    """Reward a valid gate crossing from centering quality only."""
    if not np.isfinite(segment_time) or segment_time < 0.0:
        raise ValueError("segment_time must be finite and non-negative")
    if not np.isfinite(centering_fraction) or not 0.0 <= centering_fraction <= 1.0:
        raise ValueError("centering_fraction must be finite and inside [0, 1]")
    centering_reward = config.MIN_CENTERED_GATE_REWARD + centering_fraction * (
        config.MAX_CENTERED_GATE_REWARD - config.MIN_CENTERED_GATE_REWARD
    )
    return float(centering_reward)


def gate_radial_offset_penalty(
    gate: Gate,
    body_position: NDArray[np.floating],
) -> float:
    """Penalize living near the radial edge of the target gate."""
    body_center = np.asarray(body_position, dtype=np.float64)
    if body_center.shape != (3,) or not np.all(np.isfinite(body_center)):
        raise ValueError("Body position must be a finite 3D vector")
    offset = body_center - gate.center
    signed_distance = float(offset @ gate.normal)
    in_plane = offset - signed_distance * gate.normal
    radial_ratio = float(np.sqrt(in_plane @ in_plane) / gate.radius)
    bounded_ratio = min(radial_ratio, 1.0)
    excess = max(0.0, bounded_ratio - config.GATE_RADIAL_COMFORT_RATIO)
    return float(config.GATE_RADIAL_OFFSET_PENALTY * excess * excess)


def gate_clearance_penalty(
    gate: Gate,
    body_position: NDArray[np.floating],
    clearance_points: NDArray[np.floating],
) -> float:
    """Penalize low target-gate clearance before the terminal crossing failure."""
    body_center = np.asarray(body_position, dtype=np.float64)
    geometry = np.asarray(clearance_points, dtype=np.float64)
    if (
        body_center.shape != (3,)
        or geometry.ndim != 2
        or geometry.shape[1] != 3
        or not np.all(np.isfinite(body_center))
        or not np.all(np.isfinite(geometry))
    ):
        raise ValueError("Clearance penalty inputs must be finite 3D values")
    if config.GATE_CLEARANCE_APPROACH_DISTANCE <= 0.0:
        raise ValueError("GATE_CLEARANCE_APPROACH_DISTANCE must be positive")
    if config.GATE_CLEARANCE_MARGIN_TARGET_RATIO < 0.0:
        raise ValueError("GATE_CLEARANCE_MARGIN_TARGET_RATIO must be non-negative")

    offset = body_center - gate.center
    signed_distance = float(offset @ gate.normal)
    approach_weight = float(
        np.clip(
            1.0 + signed_distance / config.GATE_CLEARANCE_APPROACH_DISTANCE,
            0.0,
            1.0,
        )
    )
    if approach_weight <= 0.0:
        return 0.0

    in_plane = offset - signed_distance * gate.normal
    radial_ratio = float(np.sqrt(in_plane @ in_plane) / gate.radius)
    radial_excess = max(0.0, radial_ratio - config.GATE_RADIAL_COMFORT_RATIO)
    clearance_ratio = gate.clearance_margin_trusted(geometry) / gate.radius
    clearance_shortfall = max(
        0.0,
        config.GATE_CLEARANCE_MARGIN_TARGET_RATIO - clearance_ratio,
    )
    return float(
        approach_weight
        * (
            config.GATE_CLEARANCE_RADIAL_PENALTY * radial_excess * radial_excess
            + config.GATE_CLEARANCE_MARGIN_PENALTY
            * clearance_shortfall
            * clearance_shortfall
        )
    )


def forward_alignment_penalty(
    body_forward: NDArray[np.floating],
    course_direction: NDArray[np.floating],
    signed_distance: float,
) -> float:
    if not np.isfinite(signed_distance):
        raise ValueError("signed_distance must be finite")
    alignment, _ = forward_alignment_features(body_forward, course_direction)
    approach_weight = float(
        np.clip(
            1.0 - abs(signed_distance) / config.FORWARD_ALIGNMENT_APPROACH_DISTANCE,
            0.0,
            1.0,
        )
    )
    return float(config.FORWARD_ALIGNMENT_REWARD_WEIGHT * approach_weight * (1.0 - alignment))


def gate_frame_axes(gate: Gate) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return stable right/up axes spanning the gate plane."""
    gravity_norm = float(np.linalg.norm(config.GRAVITY))
    if gravity_norm <= 1e-12:
        raise RuntimeError("Gate frame requires non-zero gravity")
    world_up = -config.GRAVITY / gravity_norm
    right = np.cross(world_up, gate.normal)
    right_norm = float(np.linalg.norm(right))
    if right_norm <= 1e-12:
        raise RuntimeError("Gate normal cannot be parallel to world up")
    right /= right_norm
    up = np.cross(gate.normal, right)
    up_norm = float(np.linalg.norm(up))
    if up_norm <= 1e-12:
        raise RuntimeError("Gate frame up axis is degenerate")
    return right, up / up_norm


def signed_horizontal_turn_fraction(
    incoming: NDArray[np.floating],
    outgoing: NDArray[np.floating],
) -> float:
    """Return the signed horizontal turn angle normalized to [-1, 1]."""
    entry = np.asarray(incoming, dtype=np.float64).copy()
    exit_direction = np.asarray(outgoing, dtype=np.float64).copy()
    if entry.shape != (3,) or exit_direction.shape != (3,):
        raise ValueError("Turn vectors must be 3D")
    if not np.all(np.isfinite(entry)) or not np.all(np.isfinite(exit_direction)):
        raise ValueError("Turn vectors must be finite")
    entry[1] = 0.0
    exit_direction[1] = 0.0
    entry_norm = float(np.linalg.norm(entry))
    exit_norm = float(np.linalg.norm(exit_direction))
    if entry_norm <= 1e-12 or exit_norm <= 1e-12:
        return 0.0
    entry /= entry_norm
    exit_direction /= exit_norm
    signed_cross_y = float(entry[2] * exit_direction[0] - entry[0] * exit_direction[2])
    dot = float(np.clip(entry @ exit_direction, -1.0, 1.0))
    return float(np.arctan2(signed_cross_y, dot) / np.pi)


def forward_alignment_features(
    body_forward: NDArray[np.floating],
    course_direction: NDArray[np.floating],
) -> tuple[float, float]:
    """Return forward/course dot and signed yaw error around world up."""
    forward = np.asarray(body_forward, dtype=np.float64).copy()
    direction = np.asarray(course_direction, dtype=np.float64).copy()
    if forward.shape != (3,) or direction.shape != (3,):
        raise ValueError("Alignment vectors must be 3D")
    if not np.all(np.isfinite(forward)) or not np.all(np.isfinite(direction)):
        raise ValueError("Alignment vectors must be finite")
    forward[1] = 0.0
    direction[1] = 0.0
    forward_norm = float(np.linalg.norm(forward))
    direction_norm = float(np.linalg.norm(direction))
    if forward_norm <= 1e-12 or direction_norm <= 1e-12:
        return 1.0, 0.0
    forward /= forward_norm
    direction /= direction_norm
    dot = float(np.clip(forward @ direction, -1.0, 1.0))
    signed_cross_y = float(forward[2] * direction[0] - forward[0] * direction[2])
    yaw_error = float(np.arctan2(signed_cross_y, dot) / np.pi)
    return dot, yaw_error


def segment_time_penalty(segment_time: float) -> float:
    """Return a bounded per-step cost that grows as the current segment ages."""
    if not np.isfinite(segment_time) or segment_time < 0.0:
        raise ValueError("segment_time must be finite and non-negative")
    time_fraction = min(segment_time / config.SEGMENT_TIME_TARGET_SECONDS, 1.0)
    return float(
        config.BASE_TIME_PENALTY
        + config.LATE_TIME_PENALTY * time_fraction * time_fraction
    )


def gate_alignment_potential(
    gate: Gate,
    body_position: NDArray[np.floating],
    clearance_points: NDArray[np.floating],
) -> float:
    """Score bounded progress toward reaching the gate plane with full clearance."""
    body_center = np.asarray(body_position, dtype=np.float64)
    geometry = np.asarray(clearance_points, dtype=np.float64)
    approach_progress = np.clip(
        1.0
        + float((body_center - gate.center) @ gate.normal)
        / config.GATE_ALIGNMENT_APPROACH_DISTANCE,
        0.0,
        1.0,
    )
    normalized_clearance = np.clip(
        gate.clearance_margin_trusted(geometry) / gate.radius,
        -1.0,
        1.0,
    )
    return float(approach_progress * normalized_clearance)


def gate_centering_fraction(
    gate: Gate,
    body_position: NDArray[np.floating],
    clearance_points: NDArray[np.floating],
) -> float:
    """Return 0 at the valid clearance boundary and 1 at geometric center."""
    geometry = np.asarray(clearance_points, dtype=np.float64)
    body_center = np.asarray(body_position, dtype=np.float64)
    if (
        geometry.ndim != 2
        or geometry.shape[1] != 3
        or body_center.shape != (3,)
        or not np.all(np.isfinite(geometry))
        or not np.all(np.isfinite(body_center))
    ):
        raise ValueError("Centering geometry and body position must be finite 3D values")
    local_offsets = geometry - body_center
    projected_local_offsets = local_offsets - np.outer(
        local_offsets @ gate.normal,
        gate.normal,
    )
    drone_radius = float(
        np.sqrt(np.max(np.einsum("ij,ij->i", projected_local_offsets, projected_local_offsets)))
    )
    maximum_clearance = gate.radius - drone_radius
    if maximum_clearance <= 1e-12:
        return 0.0
    return float(
        np.clip(gate.clearance_margin_trusted(geometry) / maximum_clearance, 0.0, 1.0)
    )


def resolve_playback_checkpoint(best: Path, latest: Path) -> Path:
    """Prefer the best evaluation checkpoint, then fall back to the latest one."""
    if best.is_file():
        return best
    if latest.is_file():
        return latest
    raise FileNotFoundError(
        f"No trained drone checkpoint found at {best} or {latest}. Run `python train.py` first."
    )


class DroneEnv:
    """A deterministic continuous-control quadrotor environment."""

    def __init__(
        self,
        rendering: bool = False,
        headless: bool = True,
        max_episode_steps: int | None = None,
    ) -> None:
        self.rendering = rendering
        self.headless = headless
        self.max_episode_steps = (
            config.MAX_EPISODE_STEPS if max_episode_steps is None else max_episode_steps
        )
        if self.max_episode_steps < 1:
            raise ValueError("max_episode_steps must be at least 1")
        self.renderer: DroneRenderer | None = None
        if rendering:
            self.renderer = DroneRenderer(
                config.WINDOW_WIDTH, config.WINDOW_HEIGHT, headless=headless
            )
        self.rng = np.random.default_rng(config.SEED)
        self.spawn_position = config.INITIAL_POSITION.copy()
        self.course = Course(
            tuple(
                Gate(center, normal, config.GATE_RADIUS)
                for center, normal in zip(config.GATE_CENTERS, config.GATE_NORMALS, strict=True)
            ),
            config.GATE_MISS_MARGIN,
        )
        self.start_gate_index = self.course.target_index
        self.invalid_crossing_details: dict[str, int] = {}
        self.step_count = 0
        self.previous_action = np.zeros(config.ACTION_SIZE, dtype=np.float64)
        self.last_reward = 0.0
        self.last_done_reason = "running"
        self.last_crossing = CrossingEvent()
        self.step_progress = 0.0
        self.step_gate_passage_reward = 0.0
        self.step_gate_centering_fraction = 0.0
        self.step_valid_crossings = 0
        self.step_invalid_crossings = 0
        self.step_completed_laps = 0
        self.step_alignment_reward = 0.0
        self.steps_since_valid_gate = 0
        self.steps_without_progress = 0
        self.drone: Drone
        self.world: PhysicsWorld
        self._clearance_geometry = np.empty((14, 3), dtype=np.float64)
        self._build_world()
        self.best_target_distance = float(
            np.linalg.norm(self.course.target_gate.center - self.drone.body.position)
        )

    def _build_world(
        self,
        position: NDArray[np.floating] | None = None,
        orientation: NDArray[np.floating] | None = None,
        linear_velocity: NDArray[np.floating] | None = None,
        angular_velocity: NDArray[np.floating] | None = None,
    ) -> None:
        body = RigidBody(
            mass=config.BODY_MASS,
            size=config.BODY_SIZE,
            position=self.spawn_position if position is None else position,
            orientation=orientation,
            linear_velocity=linear_velocity,
            angular_velocity=angular_velocity,
        )
        self.drone = Drone(
            body=body,
            arm_offset=config.ARM_OFFSET,
            rotor_height=config.ROTOR_HEIGHT,
            max_thrust=config.MAX_THRUST,
            side_thruster_offset=config.SIDE_THRUSTER_OFFSET,
            max_side_thrust=config.MAX_SIDE_THRUST,
            motor_time_constant=config.MOTOR_TIME_CONSTANT,
            yaw_torque_coefficient=config.YAW_TORQUE_COEFFICIENT,
        )
        self.drone.motor_commands[:] = self.drone.neutral_commands
        self.drone.motor_thrusts[:4].fill(self.drone.hover_command * self.drone.max_thrust)
        self.drone.motor_thrusts[4:].fill(0.0)
        contact_solver = GroundContactSolver(
            friction=config.GROUND_FRICTION,
            restitution=config.GROUND_RESTITUTION,
            slop=config.CONTACT_SLOP,
            iterations=config.CONTACT_ITERATIONS,
            contact_threshold=config.CONTACT_THRESHOLD,
        )
        self.world = PhysicsWorld(
            body=body,
            contact_solver=contact_solver,
            dt=config.PHYSICS_DT,
            gravity=config.GRAVITY,
            linear_drag=config.LINEAR_DRAG,
            angular_drag=config.ANGULAR_DRAG,
        )

    @property
    def hover_command(self) -> float:
        return self.drone.hover_command

    def reset(
        self,
        seed: int | None = None,
        randomize: bool = False,
        difficulty: float = 1.0,
        target_gate_index: int | None = None,
    ) -> NDArray[np.float32]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if not 0.0 <= difficulty <= 1.0:
            raise ValueError("difficulty must be inside [0, 1]")
        if target_gate_index is not None and not (
            0 <= target_gate_index < len(self.course.gates)
        ):
            raise ValueError("target_gate_index is outside the course")
        target_index = 0 if target_gate_index is None else target_gate_index
        if target_gate_index is None and randomize:
            target_index = int(self.rng.integers(len(self.course.gates)))
        self.course.reset(target_index)
        self.start_gate_index = (target_index - 1) % len(self.course.gates)
        self.invalid_crossing_details = {}
        start_gate = self.course.gates[self.start_gate_index]
        self.spawn_position = start_gate.center.copy()
        target_direction = self.course.target_gate.center - self.spawn_position
        heading = float(np.arctan2(target_direction[0], target_direction[2]))
        if randomize and difficulty > 0.0:
            position = self.spawn_position.copy()
            tilt_x, tilt_z = self.rng.uniform(
                -config.RESET_TILT_JITTER, config.RESET_TILT_JITTER, 2
            )
            heading_jitter = self.rng.uniform(-config.RESET_YAW_JITTER, config.RESET_YAW_JITTER)
            orientation = quaternion_from_euler(
                float(tilt_x * difficulty),
                float(heading + heading_jitter * difficulty),
                float(tilt_z * difficulty),
            )
            linear_velocity = self.rng.uniform(-1.0, 1.0, 3)
            linear_velocity *= config.RESET_LINEAR_VELOCITY_JITTER * difficulty
            angular_velocity = self.rng.uniform(-1.0, 1.0, 3)
            angular_velocity *= config.RESET_ANGULAR_VELOCITY_JITTER * difficulty
            self._build_world(position, orientation, linear_velocity, angular_velocity)
        else:
            orientation = quaternion_from_euler(0.0, heading, 0.0)
            self._build_world(self.spawn_position, orientation)
        self.step_count = 0
        self.previous_action[:] = self.drone.neutral_commands
        self.last_reward = 0.0
        self.last_done_reason = "running"
        self.last_crossing = CrossingEvent()
        self.step_progress = 0.0
        self.step_gate_passage_reward = 0.0
        self.step_gate_centering_fraction = 0.0
        self.step_valid_crossings = 0
        self.step_invalid_crossings = 0
        self.step_completed_laps = 0
        self.step_alignment_reward = 0.0
        self.steps_since_valid_gate = 0
        self.steps_without_progress = 0
        self.best_target_distance = float(
            np.linalg.norm(self.course.target_gate.center - self.drone.body.position)
        )
        return self._observation()

    def _validate_action(self, action: NDArray[np.floating]) -> NDArray[np.float64]:
        action_array = np.asarray(action, dtype=np.float64)
        if action_array.shape != (config.ACTION_SIZE,):
            raise ValueError(
                f"Action must have shape ({config.ACTION_SIZE},), got {action_array.shape}"
            )
        if not np.all(np.isfinite(action_array)):
            raise ValueError("Action must contain only finite values")
        return np.clip(action_array, 0.0, 1.0)

    def step(
        self,
        action: NDArray[np.floating],
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        clipped_action = self._validate_action(action)
        self.drone.set_motor_commands(clipped_action)
        target_before_step = self.course.target_gate
        alignment_before = gate_alignment_potential(
            target_before_step,
            self.drone.body.position,
            self._clearance_points(),
        )
        distance_before = float(
            np.linalg.norm(target_before_step.center - self.drone.body.position)
        )
        self.step_valid_crossings = 0
        self.step_invalid_crossings = 0
        self.step_completed_laps = 0
        self.step_gate_passage_reward = 0.0
        self.step_gate_centering_fraction = 0.0
        self.step_alignment_reward = 0.0
        self.last_crossing = CrossingEvent()
        for substep in range(config.PHYSICS_SUBSTEPS):
            previous_center = self.drone.body.position.copy()
            self.drone.update_motors(config.PHYSICS_DT)
            self.drone.apply_propulsion()
            self.world.step()
            simulation_time = (
                self.step_count * config.PHYSICS_SUBSTEPS + substep + 1
            ) * config.PHYSICS_DT
            clearance_points: NDArray[np.float64] | None = None

            def clearance_points_for_crossing() -> NDArray[np.float64]:
                nonlocal clearance_points
                if clearance_points is None:
                    clearance_points = self._clearance_points()
                return clearance_points

            def reject_misaligned_crossing(gate_index: int) -> CrossingReason | None:
                gate = self.course.gates[gate_index]
                forward_alignment, _ = forward_alignment_features(
                    self.drone.body.rotation_matrix[:, 2],
                    gate.normal,
                )
                if forward_alignment < config.GATE_FORWARD_ALIGNMENT_MIN_DOT:
                    return CrossingReason.ALIGNMENT
                return None

            event = self.course.observe_motion_lazy(
                previous_center,
                self.drone.body.position,
                clearance_points_for_crossing,
                simulation_time,
                reject_misaligned_crossing,
            )
            if event.kind is CrossingKind.VALID:
                self.step_valid_crossings += 1
                self.step_completed_laps += int(event.completed_lap)
                self.last_crossing = event
                if event.segment_time is None:
                    raise RuntimeError("Valid crossing is missing its segment time")
                self.step_gate_centering_fraction = gate_centering_fraction(
                    target_before_step,
                    self.drone.body.position,
                    clearance_points_for_crossing(),
                )
                self.step_gate_passage_reward += gate_passage_reward(
                    event.segment_time,
                    self.step_gate_centering_fraction,
                )
            elif event.kind in (CrossingKind.INVALID, CrossingKind.REVERSE):
                if (
                    self.course.valid_crossings == 0
                    and event.gate_index == self.start_gate_index
                ):
                    self.course.invalid_crossings -= 1
                    continue
                self.step_invalid_crossings += 1
                self.last_crossing = event
                if event.gate_index is not None:
                    detail = f"{event.reason.value}@G{event.gate_index + 1}"
                    self.invalid_crossing_details[detail] = (
                        self.invalid_crossing_details.get(detail, 0) + 1
                    )
                break
        alignment_after = gate_alignment_potential(
            target_before_step,
            self.drone.body.position,
            self._clearance_points(),
        )
        self.step_alignment_reward = config.GATE_ALIGNMENT_REWARD_WEIGHT * (
            alignment_after - alignment_before
        )
        if self.step_valid_crossings:
            self.steps_since_valid_gate = 0
        else:
            self.steps_since_valid_gate += 1
        target_distance = float(
            np.linalg.norm(self.course.target_gate.center - self.drone.body.position)
        )
        if self.step_valid_crossings:
            self.best_target_distance = target_distance
            self.steps_without_progress = 0
        elif target_distance > config.STAGNATION_DETECTION_RADIUS:
            self.best_target_distance = min(self.best_target_distance, target_distance)
            self.steps_without_progress = 0
        elif target_distance <= (
            self.best_target_distance - config.STAGNATION_PROGRESS_EPSILON
        ):
            self.best_target_distance = target_distance
            self.steps_without_progress = 0
        else:
            self.steps_without_progress += 1
        self.step_count += 1
        distance_after = float(np.linalg.norm(target_before_step.center - self.drone.body.position))
        self.step_progress = float(np.clip(distance_before - distance_after, -1.0, 1.0))

        upright = float(self.drone.body.rotation_matrix[1, 1])

        terminated, reason = self._termination()
        truncated = self.step_count >= self.max_episode_steps
        if truncated and not terminated:
            reason = "time_limit"
        reward = self._reward(clipped_action, terminated)
        self.previous_action = clipped_action.copy()
        self.last_reward = reward
        self.last_done_reason = reason
        observation = self._observation()
        info = self._info(reason, upright)
        return observation, reward, terminated, truncated, info

    def _termination(self) -> tuple[bool, str]:
        body = self.drone.body
        if not body.is_finite():
            return True, "non_finite"
        if self.last_crossing.kind is CrossingKind.REVERSE:
            return True, "reverse_crossing"
        if self.last_crossing.reason is CrossingReason.CLEARANCE:
            return True, "clearance_failure"
        if self.last_crossing.reason is CrossingReason.ALIGNMENT:
            return True, "alignment_failure"
        if self.last_crossing.reason is CrossingReason.WRONG_ORDER:
            return True, "wrong_order_crossing"
        if self.steps_without_progress >= config.STAGNATION_TIMEOUT_STEPS:
            return True, "stagnation"
        if self.step_count > config.GROUND_GRACE_STEPS and len(
            self.world.contact_solver.active_contact_indices
        ):
            return True, "ground_contact"
        horizontal_distance = float(np.linalg.norm(body.position[[0, 2]]))
        if (
            horizontal_distance > config.MAX_HORIZONTAL_DISTANCE
            or body.position[1] > config.MAX_ALTITUDE
        ):
            return True, "out_of_bounds"
        return False, "running"

    def _reward(self, action: NDArray[np.float64], terminated: bool) -> float:
        body = self.drone.body
        reward = self.step_gate_passage_reward
        reward += self.step_alignment_reward
        reward += config.SEGMENT_PROGRESS_REWARD_WEIGHT * self.step_progress
        reward += config.LAP_REWARD * self.step_completed_laps
        reward -= config.INVALID_CROSSING_PENALTY * self.step_invalid_crossings
        reward -= segment_time_penalty(self.segment_elapsed_seconds)
        reward -= gate_radial_offset_penalty(self.course.target_gate, body.position)
        reward -= gate_clearance_penalty(
            self.course.target_gate,
            body.position,
            self._clearance_points(),
        )
        course_direction = self.course.target_gate.center - body.position
        next_direction = self.course.next_gate.center - self.course.target_gate.center
        if np.linalg.norm(next_direction) > 1e-12:
            course_direction = course_direction + next_direction
        reward -= forward_alignment_penalty(
            body.rotation_matrix[:, 2],
            course_direction,
            self.course.target_gate.signed_distance(body.position),
        )
        reward -= config.ANGULAR_SPEED_PENALTY * min(
            float(body.angular_velocity @ body.angular_velocity), 25.0
        )
        action_delta = action - self.previous_action
        reward -= config.ACTION_CHANGE_PENALTY * float(action_delta @ action_delta)
        if terminated:
            reward += config.TERMINAL_PENALTY
        return float(reward)

    def _clearance_points(self) -> NDArray[np.float64]:
        body = self.drone.body
        rotation = body.rotation_matrix
        body.write_world_vertices_trusted(self._clearance_geometry[:8])
        self._clearance_geometry[8:12] = (
            self.drone.rotor_positions_body @ rotation.T + body.position
        )
        self._clearance_geometry[12:] = (
            self.drone.side_thruster_positions_body @ rotation.T + body.position
        )
        return self._clearance_geometry

    @property
    def segment_elapsed_seconds(self) -> float:
        return self.steps_since_valid_gate * config.CONTROL_DT

    def _observation(self) -> NDArray[np.float32]:
        body = self.drone.body
        rotation = body.rotation_matrix
        target = self.course.target_gate
        following = self.course.next_gate
        future = self.course.next_next_gate
        clearance_points = self._clearance_points()
        target_clearance_margin = target.clearance_margin_trusted(clearance_points)
        target_offset = body.position - target.center
        target_signed_distance = float(target_offset @ target.normal)
        target_in_plane = target_offset - target_signed_distance * target.normal
        target_radial_distance = float(np.sqrt(target_in_plane @ target_in_plane))
        gate_right, gate_up = gate_frame_axes(target)
        exit_vector = following.center - target.center
        exit_unit = exit_vector / float(np.linalg.norm(exit_vector))
        incoming_vector = target.center - self.course.gates[
            (self.course.target_index - 1) % len(self.course.gates)
        ].center
        projected_clearance_offsets = clearance_points - target.center
        projected_clearance_offsets -= np.outer(
            projected_clearance_offsets @ target.normal,
            target.normal,
        )
        clearance_distances = np.einsum(
            "ij,ij->i",
            projected_clearance_offsets,
            projected_clearance_offsets,
        )
        worst_clearance_offset = projected_clearance_offsets[
            int(np.argmax(clearance_distances))
        ]
        gravity_norm = float(np.linalg.norm(config.GRAVITY))
        if gravity_norm <= 1e-12:
            raise RuntimeError("Observation requires non-zero gravity")
        world_up = -config.GRAVITY / gravity_norm
        course_direction = target.center - body.position + exit_vector
        forward_alignment, yaw_error = forward_alignment_features(
            rotation[:, 2],
            course_direction,
        )
        observation = np.concatenate(
            [
                rotation.T @ (target.center - body.position)
                / config.OBSERVATION_POSITION_SCALE,
                rotation.T @ target.normal,
                rotation.T @ (following.center - target.center)
                / config.OBSERVATION_POSITION_SCALE,
                rotation.T @ following.normal,
                rotation.T @ (future.center - following.center)
                / config.OBSERVATION_POSITION_SCALE,
                rotation.T @ future.normal,
                rotation.T @ body.linear_velocity / config.OBSERVATION_LINEAR_SPEED_SCALE,
                rotation.T @ world_up,
                rotation.T @ body.angular_velocity / config.OBSERVATION_ANGULAR_SPEED_SCALE,
                self.drone.motor_thrusts[:4] / self.drone.max_thrust,
                np.array(
                    [
                        target_signed_distance / config.OBSERVATION_POSITION_SCALE,
                        target_radial_distance / target.radius,
                        target_clearance_margin / target.radius,
                        min(
                            self.segment_elapsed_seconds
                            / config.SEGMENT_TIME_TARGET_SECONDS,
                            1.0,
                        ),
                    ],
                    dtype=np.float64,
                ),
                np.array(
                    [
                        (target_offset @ gate_right) / target.radius,
                        (target_offset @ gate_up) / target.radius,
                        (body.linear_velocity @ gate_right)
                        / config.OBSERVATION_LINEAR_SPEED_SCALE,
                        (body.linear_velocity @ gate_up)
                        / config.OBSERVATION_LINEAR_SPEED_SCALE,
                        (body.linear_velocity @ target.normal)
                        / config.OBSERVATION_LINEAR_SPEED_SCALE,
                        exit_unit @ gate_right,
                        exit_unit @ gate_up,
                        signed_horizontal_turn_fraction(incoming_vector, exit_vector),
                        (worst_clearance_offset @ gate_right) / target.radius,
                        (worst_clearance_offset @ gate_up) / target.radius,
                    ],
                    dtype=np.float64,
                ),
                self.drone.motor_thrusts[4:] / self.drone.max_side_thrust,
                np.array([forward_alignment, yaw_error], dtype=np.float64),
            ]
        ).astype(np.float32)
        if observation.shape != (config.OBSERVATION_SIZE,):
            raise RuntimeError(f"Internal observation shape mismatch: {observation.shape}")
        return observation

    def _info(self, reason: str, upright: float) -> dict[str, Any]:
        body = self.drone.body
        return {
            "done_reason": reason,
            "step": self.step_count,
            "position": body.position.copy(),
            "linear_speed": float(np.linalg.norm(body.linear_velocity)),
            "angular_speed": float(np.linalg.norm(body.angular_velocity)),
            "upright": upright,
            "motor_commands": self.drone.motor_commands.copy(),
            "motor_thrusts": self.drone.motor_thrusts.copy(),
            "contact_count": len(self.world.contact_solver.active_contact_indices),
            "start_gate": self.start_gate_index,
            "target_gate": self.course.target_index,
            "valid_crossings": self.course.valid_crossings,
            "invalid_crossings": self.course.invalid_crossings,
            "laps": self.course.laps,
            "last_crossing": self.last_crossing.kind.value,
            "last_crossing_reason": self.last_crossing.reason.value,
            "invalid_crossing_details": dict(self.invalid_crossing_details),
            "last_segment_time": self.last_crossing.segment_time,
            "gate_centering_fraction": self.step_gate_centering_fraction,
            "step_valid_crossings": self.step_valid_crossings,
            "segment_elapsed_seconds": self.segment_elapsed_seconds,
            "alignment_reward": self.step_alignment_reward,
            "steps_without_progress": self.steps_without_progress,
            "progress": self.step_progress,
        }

    def render(
        self,
        control_mode: ControlMode | None = None,
        auto_track: bool = False,
    ) -> None:
        if self.renderer is None:
            self.renderer = DroneRenderer(
                config.WINDOW_WIDTH, config.WINDOW_HEIGHT, headless=self.headless
            )
        self.renderer.render(
            drone=self.drone,
            reward=self.last_reward,
            done_reason=self.last_done_reason,
            motor_commands=self.drone.motor_commands,
            control_mode=control_mode.value if control_mode is not None else None,
            course=self.course,
            auto_track_target=self.drone.body.position if auto_track else None,
        )

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def play(self) -> None:
        if self.renderer is None or self.headless:
            self.close()
            self.headless = False
            self.renderer = DroneRenderer(config.WINDOW_WIDTH, config.WINDOW_HEIGHT, headless=False)
        commands = self.drone.neutral_commands.copy()
        self.reset(seed=config.SEED, randomize=True)
        running = True
        increase_keys = (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_9, pygame.K_0)
        decrease_keys = (pygame.K_5, pygame.K_6, pygame.K_7, pygame.K_8, pygame.K_o, pygame.K_p)
        try:
            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        running = False
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                        self.reset(randomize=True)
                        commands = self.drone.neutral_commands.copy()
                keys = pygame.key.get_pressed()
                commands = self._update_manual_commands(
                    keys,
                    commands,
                    increase_keys,
                    decrease_keys,
                )
                self._move_camera(keys)
                _, _, terminated, truncated, _ = self.step(commands)
                self.render(ControlMode.MANUAL)
                self.renderer.clock.tick(config.RENDER_FPS)
                if terminated or truncated:
                    self.reset(randomize=True)
                    commands = self.drone.neutral_commands.copy()
        finally:
            self.close()

    def play_policy(self, policy: MotorPolicy) -> None:
        """Render an endless sequence of episodes controlled by a trained policy."""
        if self.renderer is None or self.headless:
            self.close()
            self.headless = False
            self.renderer = DroneRenderer(config.WINDOW_WIDTH, config.WINDOW_HEIGHT, headless=False)
        observation = self.reset(seed=config.SEED, randomize=True)
        control_mode = ControlMode.POLICY
        commands = self.drone.motor_commands.copy()
        running = True
        episode_steps = 0
        increase_keys = (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_9, pygame.K_0)
        decrease_keys = (pygame.K_5, pygame.K_6, pygame.K_7, pygame.K_8, pygame.K_o, pygame.K_p)
        try:
            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        running = False
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                        observation = self.reset(randomize=True)
                        commands = self.drone.neutral_commands.copy()
                        episode_steps = 0
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
                        control_mode = toggle_control_mode(control_mode)
                        if control_mode is ControlMode.MANUAL:
                            commands = self.drone.motor_commands.copy()
                        print(f"control mode: {control_mode.value}")
                if not running:
                    break

                keys = pygame.key.get_pressed()
                self._move_camera(keys)
                if control_mode is ControlMode.MANUAL:
                    commands = self._update_manual_commands(
                        keys,
                        commands,
                        increase_keys,
                        decrease_keys,
                    )
                    action = commands
                else:
                    action = policy.act(observation)
                next_observation, _, terminated, truncated, info = self.step(action)
                episode_steps += 1
                self.render(control_mode)
                if self.renderer is not None:
                    self.renderer.clock.tick(config.RENDER_FPS)

                if terminated or truncated:
                    print(
                        f"episode finished: steps={episode_steps} " f"reason={info['done_reason']}"
                    )
                    observation = self.reset(randomize=True)
                    commands = self.drone.neutral_commands.copy()
                    episode_steps = 0
                else:
                    observation = next_observation
        finally:
            self.close()

    def _update_manual_commands(
        self,
        keys: pygame.key.ScancodeWrapper,
        commands: NDArray[np.float64],
        increase_keys: tuple[int, ...],
        decrease_keys: tuple[int, ...],
    ) -> NDArray[np.float64]:
        updated = commands.copy()
        for index, key in enumerate(increase_keys):
            if keys[key]:
                updated[index] += config.MANUAL_MOTOR_RATE * config.CONTROL_DT
        for index, key in enumerate(decrease_keys):
            if keys[key]:
                updated[index] -= config.MANUAL_MOTOR_RATE * config.CONTROL_DT
        if keys[pygame.K_h]:
            updated = self.drone.neutral_commands.copy()
        if keys[pygame.K_c]:
            updated.fill(0.0)
        return np.clip(updated, 0.0, 1.0)

    def _move_camera(self, keys: pygame.key.ScancodeWrapper) -> None:
        if self.renderer is None:
            return
        forward = config.CAMERA_MOVE_SPEED * (float(keys[pygame.K_z]) - float(keys[pygame.K_s]))
        right = config.CAMERA_MOVE_SPEED * (float(keys[pygame.K_d]) - float(keys[pygame.K_q]))
        vertical = config.CAMERA_MOVE_SPEED * (float(keys[pygame.K_e]) - float(keys[pygame.K_a]))
        self.renderer.camera.move(forward, right, vertical)
        yaw = config.CAMERA_ROTATION_SPEED * (
            float(keys[pygame.K_RIGHT]) - float(keys[pygame.K_LEFT])
        )
        pitch = config.CAMERA_ROTATION_SPEED * (
            float(keys[pygame.K_UP]) - float(keys[pygame.K_DOWN])
        )
        self.renderer.camera.rotate(yaw, pitch)


def main() -> None:
    from agent import DronePolicyPlayer

    parser = argparse.ArgumentParser(description="Play the trained drone policy live")
    parser.add_argument(
        "--manual",
        action="store_true",
        help="use manual motor controls instead of the trained policy",
    )
    args = parser.parse_args()
    env = DroneEnv(rendering=True, headless=False)
    if args.manual:
        env.play()
        return

    checkpoint = resolve_playback_checkpoint(
        config.BEST_CHECKPOINT_PATH,
        config.CHECKPOINT_PATH,
    )
    if checkpoint != config.BEST_CHECKPOINT_PATH:
        print(f"Best checkpoint absent; using latest checkpoint: {checkpoint}")
    else:
        print(f"Playing best checkpoint: {checkpoint}")
    policy = DronePolicyPlayer.from_checkpoint(
        checkpoint,
        observation_size=config.OBSERVATION_SIZE,
        action_size=config.ACTION_SIZE,
        hover_command=env.hover_command,
    )
    env.play_policy(policy)


if __name__ == "__main__":
    main()
