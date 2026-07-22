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
        self.step_count = 0
        self.inverted_steps = 0
        self.previous_action = np.zeros(config.ACTION_SIZE, dtype=np.float64)
        self.last_reward = 0.0
        self.last_done_reason = "running"
        self.last_crossing = CrossingEvent()
        self.step_progress = 0.0
        self.step_valid_crossings = 0
        self.step_invalid_crossings = 0
        self.step_completed_laps = 0
        self.drone: Drone
        self.world: PhysicsWorld
        self._build_world()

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
            motor_time_constant=config.MOTOR_TIME_CONSTANT,
            yaw_torque_coefficient=config.YAW_TORQUE_COEFFICIENT,
        )
        self.drone.motor_commands.fill(self.drone.hover_command)
        self.drone.motor_thrusts.fill(self.drone.hover_command * self.drone.max_thrust)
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
    ) -> NDArray[np.float32]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if not 0.0 <= difficulty <= 1.0:
            raise ValueError("difficulty must be inside [0, 1]")
        target_index = 0
        if randomize and self.rng.random() < difficulty:
            target_index = int(self.rng.integers(len(self.course.gates)))
        self.course.reset(target_index)
        gate = self.course.target_gate
        self.spawn_position = gate.center - gate.normal * config.GATE_SPAWN_DISTANCE
        heading = float(np.arctan2(gate.normal[0], gate.normal[2]))
        if randomize and difficulty > 0.0:
            position = (
                self.spawn_position
                + self.rng.uniform(
                    -config.RESET_POSITION_JITTER,
                    config.RESET_POSITION_JITTER,
                )
                * difficulty
            )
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
        self.inverted_steps = 0
        self.previous_action.fill(self.hover_command)
        self.last_reward = 0.0
        self.last_done_reason = "running"
        self.last_crossing = CrossingEvent()
        self.step_progress = 0.0
        self.step_valid_crossings = 0
        self.step_invalid_crossings = 0
        self.step_completed_laps = 0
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
        distance_before = float(
            np.linalg.norm(target_before_step.center - self.drone.body.position)
        )
        self.step_valid_crossings = 0
        self.step_invalid_crossings = 0
        self.step_completed_laps = 0
        self.last_crossing = CrossingEvent()
        for substep in range(config.PHYSICS_SUBSTEPS):
            previous_center = self.drone.body.position.copy()
            self.drone.update_motors(config.PHYSICS_DT)
            self.drone.apply_propulsion()
            self.world.step()
            simulation_time = (
                self.step_count * config.PHYSICS_SUBSTEPS + substep + 1
            ) * config.PHYSICS_DT
            event = self.course.observe_motion(
                previous_center,
                self.drone.body.position,
                self._clearance_points(),
                simulation_time,
            )
            if event.kind is CrossingKind.VALID:
                self.step_valid_crossings += 1
                self.step_completed_laps += int(event.completed_lap)
                self.last_crossing = event
            elif event.kind in (CrossingKind.INVALID, CrossingKind.REVERSE):
                self.step_invalid_crossings += 1
                self.last_crossing = event
                if event.kind is CrossingKind.REVERSE:
                    break
        self.step_count += 1
        distance_after = float(np.linalg.norm(target_before_step.center - self.drone.body.position))
        self.step_progress = float(np.clip(distance_before - distance_after, -1.0, 1.0))

        upright = float(self.drone.body.rotation_matrix[1, 1])
        if upright < 0.0:
            self.inverted_steps += 1
        else:
            self.inverted_steps = 0

        terminated, reason = self._termination()
        truncated = self.step_count >= self.max_episode_steps
        if truncated and not terminated:
            reason = "time_limit"
        reward = self._reward(clipped_action, upright, terminated)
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
        if self.step_count > config.GROUND_GRACE_STEPS and len(
            self.world.contact_solver.active_contact_indices
        ):
            return True, "ground_contact"
        if self.inverted_steps >= config.INVERTED_GRACE_STEPS:
            return True, "inverted"
        horizontal_distance = float(np.linalg.norm(body.position[[0, 2]]))
        if (
            horizontal_distance > config.MAX_HORIZONTAL_DISTANCE
            or body.position[1] > config.MAX_ALTITUDE
        ):
            return True, "out_of_bounds"
        return False, "running"

    def _reward(self, action: NDArray[np.float64], upright: float, terminated: bool) -> float:
        body = self.drone.body
        reward = config.PROGRESS_REWARD_WEIGHT * self.step_progress
        reward += config.GATE_REWARD * self.step_valid_crossings
        reward += config.LAP_REWARD * self.step_completed_laps
        reward -= config.INVALID_CROSSING_PENALTY * self.step_invalid_crossings
        reward -= config.TIME_PENALTY
        reward -= config.UPRIGHT_REWARD_WEIGHT * (1.0 - upright)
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
        rotor_points = self.drone.rotor_positions_body @ body.rotation_matrix.T + body.position
        return np.vstack((body.world_vertices(), rotor_points))

    def _observation(self) -> NDArray[np.float32]:
        body = self.drone.body
        rotation = body.rotation_matrix
        target = self.course.target_gate
        following = self.course.next_gate
        future = self.course.next_next_gate
        gravity_norm = float(np.linalg.norm(config.GRAVITY))
        if gravity_norm <= 1e-12:
            raise RuntimeError("Observation requires non-zero gravity")
        world_up = -config.GRAVITY / gravity_norm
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
                self.drone.motor_thrusts / self.drone.max_thrust,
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
            "contact_count": int(len(self.world.contact_solver.active_contact_indices)),
            "target_gate": self.course.target_index,
            "valid_crossings": self.course.valid_crossings,
            "invalid_crossings": self.course.invalid_crossings,
            "laps": self.course.laps,
            "last_crossing": self.last_crossing.kind.value,
            "last_segment_time": self.last_crossing.segment_time,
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
        commands = np.full(4, self.hover_command, dtype=np.float64)
        self.reset(seed=config.SEED)
        running = True
        increase_keys = (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4)
        decrease_keys = (pygame.K_5, pygame.K_6, pygame.K_7, pygame.K_8)
        try:
            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        running = False
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                        self.reset(seed=config.SEED)
                        commands.fill(self.hover_command)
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
                    self.reset(seed=config.SEED)
                    commands.fill(self.hover_command)
        finally:
            self.close()

    def play_policy(self, policy: MotorPolicy) -> None:
        """Render an endless sequence of episodes controlled by a trained policy."""
        if self.renderer is None or self.headless:
            self.close()
            self.headless = False
            self.renderer = DroneRenderer(config.WINDOW_WIDTH, config.WINDOW_HEIGHT, headless=False)
        observation = self.reset(seed=config.SEED)
        control_mode = ControlMode.POLICY
        commands = self.drone.motor_commands.copy()
        running = True
        episode_steps = 0
        increase_keys = (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4)
        decrease_keys = (pygame.K_5, pygame.K_6, pygame.K_7, pygame.K_8)
        try:
            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        running = False
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                        observation = self.reset(seed=config.SEED)
                        commands.fill(self.hover_command)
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
                    observation = self.reset(seed=config.SEED)
                    commands.fill(self.hover_command)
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
            updated.fill(self.hover_command)
        if keys[pygame.K_0]:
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
        collective_scale=config.MAX_COLLECTIVE_ADJUSTMENT,
        differential_scale=config.MAX_DIFFERENTIAL_THRUST,
    )
    env.play_policy(policy)


if __name__ == "__main__":
    main()
