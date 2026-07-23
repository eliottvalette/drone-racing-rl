from collections import defaultdict

import numpy as np
import pygame

from env import DroneEnv
from physics_env.rendering.camera import Camera3D
from physics_env.rendering.primitives import draw_polyline
from physics_env.rendering.renderer import course_status_line, motor_bar_fill_height


def test_camera_projection_movement_and_rotation() -> None:
    camera = Camera3D(640, 480)
    visible = camera.project(np.array([0.0, 1.0, 0.0]))
    assert visible is not None
    previous_position = camera.position.copy()
    camera.move(forward=1.0, right=0.5, vertical=-0.25)
    assert not np.array_equal(previous_position, camera.position)
    camera.rotate(yaw_delta=0.1, pitch_delta=99.0)
    assert camera.pitch == 1.45
    assert camera.project(camera.position - np.array([0.0, 0.0, 1.0])) is None


def test_training_camera_follows_drone_from_above() -> None:
    camera = Camera3D(640, 480)
    target = np.array([4.0, 2.0, -3.0])
    camera.follow(target, height=7.0, distance=10.0)

    projected = camera.project(target)
    assert projected is not None
    assert projected[:2] == (320, 240)
    assert camera.position[1] == 9.0
    first_offset = target - camera.position

    moved_target = target + np.array([2.0, 1.0, 3.0])
    camera.follow(moved_target, height=7.0, distance=10.0)
    np.testing.assert_allclose(moved_target - camera.position, first_offset)


def test_motor_bar_fill_height_clips_normalized_commands() -> None:
    assert motor_bar_fill_height(-0.2, bar_height=80) == 0
    assert motor_bar_fill_height(0.5, bar_height=80) == 40
    assert motor_bar_fill_height(1.2, bar_height=80) == 80


def test_course_status_uses_dynamic_gate_count() -> None:
    env = DroneEnv()
    env.course.target_index = 6
    env.course.valid_crossings = 13
    env.course.laps = 1
    env.course.invalid_crossings = 2

    assert course_status_line(env.course) == (
        "target 7/8   gates 13   laps 1   invalid 2"
    )
    env.close()


def test_headless_renderer_draws_complete_scene() -> None:
    env = DroneEnv(rendering=True, headless=True)
    env.reset(seed=43)
    assert env.renderer is not None
    free_camera_position = env.renderer.camera.position.copy()
    env.render()
    np.testing.assert_array_equal(env.renderer.camera.position, free_camera_position)
    before = pygame.surfarray.array3d(env.renderer.screen).sum()
    pixels = pygame.surfarray.array3d(env.renderer.screen)
    background = np.array([22, 26, 30], dtype=np.uint8)
    lower_half = pixels[:, env.renderer.height // 2 :, :]
    ground_coverage = np.mean(np.any(lower_half != background, axis=2))
    draw_polyline(
        env.renderer.screen,
        env.renderer.camera,
        [np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])],
        (255, 0, 0),
        2,
    )
    after = pygame.surfarray.array3d(env.renderer.screen).sum()
    assert before > 0
    assert ground_coverage > 0.25
    assert after >= before
    env.close()
    assert env.renderer is None


def test_environment_training_render_tracks_drone() -> None:
    import config

    env = DroneEnv(rendering=True, headless=True)
    env.drone.body.position[:] = [3.0, 2.5, -1.0]
    env.render(auto_track=True)
    assert env.renderer is not None
    assert env.renderer.camera.position[1] == 2.5 + config.TRAIN_CAMERA_HEIGHT
    projected = env.renderer.camera.project(env.drone.body.position)
    assert projected is not None
    assert projected[:2] == (config.WINDOW_WIDTH // 2, config.WINDOW_HEIGHT // 2)
    env.close()


def test_up_arrow_increases_camera_pitch_and_down_arrow_decreases_it() -> None:
    env = DroneEnv(rendering=True, headless=True)
    assert env.renderer is not None
    initial_pitch = env.renderer.camera.pitch

    up_keys = defaultdict(int)
    up_keys[pygame.K_UP] = 1
    env._move_camera(up_keys)
    raised_pitch = env.renderer.camera.pitch

    down_keys = defaultdict(int)
    down_keys[pygame.K_DOWN] = 1
    env._move_camera(down_keys)

    assert raised_pitch > initial_pitch
    assert env.renderer.camera.pitch == initial_pitch
    env.close()
