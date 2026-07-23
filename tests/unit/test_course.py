import numpy as np

from physics_env.course import Course, CrossingKind, CrossingReason, Gate


def square_course() -> Course:
    return Course(
        gates=(
            Gate(np.array([-4.0, 2.0, -4.0]), np.array([-1.0, 0.0, 0.0]), 1.25),
            Gate(np.array([-4.0, 2.0, 4.0]), np.array([0.0, 0.0, 1.0]), 1.25),
            Gate(np.array([4.0, 2.0, 4.0]), np.array([1.0, 0.0, 0.0]), 1.25),
            Gate(np.array([4.0, 2.0, -4.0]), np.array([0.0, 0.0, -1.0]), 1.25),
        ),
        miss_margin=1.0,
    )


def compact_drone_points(center: np.ndarray) -> np.ndarray:
    offsets = np.array(
        [[x, y, z] for x in (-0.25, 0.25) for y in (-0.04, 0.04) for z in (-0.25, 0.25)]
        + [[-0.25, 0.06, 0.25], [0.25, 0.06, 0.25], [0.25, 0.06, -0.25], [-0.25, 0.06, -0.25]]
    )
    return center + offsets


def test_valid_crossing_advances_order_and_completes_lap() -> None:
    course = square_course()
    for gate_index in range(4):
        gate = course.target_gate
        previous = gate.center - gate.normal * 0.1
        current = gate.center + gate.normal * 0.1
        event = course.observe_motion(previous, current, compact_drone_points(current), 1.0)
        assert event.kind is CrossingKind.VALID
        assert event.gate_index == gate_index
    assert course.target_index == 0
    assert course.valid_crossings == 4
    assert course.laps == 1


def test_reverse_wrong_order_and_insufficient_clearance_are_invalid() -> None:
    course = square_course()
    target = course.target_gate
    reverse = course.observe_motion(
        target.center + target.normal * 0.1,
        target.center - target.normal * 0.1,
        compact_drone_points(target.center),
        0.1,
    )
    assert reverse.kind is CrossingKind.REVERSE
    assert reverse.reason is CrossingReason.REVERSE
    assert course.target_index == 0

    wrong = course.gates[1]
    wrong_event = course.observe_motion(
        wrong.center - wrong.normal * 0.1,
        wrong.center + wrong.normal * 0.1,
        compact_drone_points(wrong.center),
        0.2,
    )
    assert wrong_event.kind is CrossingKind.INVALID
    assert wrong_event.reason is CrossingReason.WRONG_ORDER

    wide_points = compact_drone_points(target.center)
    wide_points[0, 1] = target.center[1] + 1.3
    missed = course.observe_motion(
        target.center - target.normal * 0.1,
        target.center + target.normal * 0.1,
        wide_points,
        0.3,
    )
    assert missed.kind is CrossingKind.INVALID
    assert missed.reason is CrossingReason.CLEARANCE
    assert course.invalid_crossings == 3


def test_crossing_target_plane_far_from_ring_is_clearance_failure() -> None:
    course = square_course()
    gate = course.target_gate
    previous = gate.center - gate.normal * 0.1 + np.array([0.0, 5.0, 0.0])
    current = gate.center + gate.normal * 0.1 + np.array([0.0, 5.0, 0.0])
    event = course.observe_motion(previous, current, compact_drone_points(current), 0.1)

    assert event.kind is CrossingKind.INVALID
    assert event.reason is CrossingReason.CLEARANCE
    assert event.gate_index == course.target_index
    assert course.invalid_crossings == 1


def test_crossing_non_target_plane_far_from_ring_is_not_an_event() -> None:
    course = square_course()
    gate = course.gates[1]
    previous = gate.center - gate.normal * 0.1 + np.array([0.0, 5.0, 0.0])
    current = gate.center + gate.normal * 0.1 + np.array([0.0, 5.0, 0.0])
    event = course.observe_motion(previous, current, compact_drone_points(current), 0.1)

    assert event.kind is CrossingKind.NONE
    assert course.invalid_crossings == 0


def test_course_reset_can_start_at_any_gate() -> None:
    course = square_course()
    course.reset(target_index=3)
    assert course.target_index == 3
    assert course.next_gate is course.gates[0]
    assert course.next_next_gate is course.gates[1]
    assert course.valid_crossings == 0


def test_future_gates_are_roles_relative_to_the_current_target() -> None:
    course = square_course()
    assert course.target_gate is course.gates[0]
    assert course.next_gate is course.gates[1]
    assert course.next_next_gate is course.gates[2]

    target = course.target_gate
    current = target.center + target.normal * 0.1
    course.observe_motion(
        target.center - target.normal * 0.1,
        current,
        compact_drone_points(current),
        1.0,
    )

    assert course.target_gate is course.gates[1]
    assert course.next_gate is course.gates[2]
    assert course.next_next_gate is course.gates[3]
