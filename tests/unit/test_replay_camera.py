import numpy as np

from tools.replay_camera import FollowCamera


def _clear_ray(_origin, _unit_direction, max_distance):
    return max_distance


def _wall_raycast(center, half_size):
    lower = center - half_size
    upper = center + half_size

    def ray_distance(origin, unit_direction, max_distance):
        entry, exit_ = 0.0, max_distance
        for start, direction, low, high in zip(origin, unit_direction, lower, upper):
            if abs(direction) < 1e-9:
                if not low <= start <= high:
                    return max_distance
                continue
            first, last = sorted(((low - start) / direction, (high - start) / direction))
            entry = max(entry, first)
            exit_ = min(exit_, last)
            if entry > exit_:
                return max_distance
        return entry

    return ray_distance


def _boom_is_clear(eye, pivot, ray_distance, clearance=0.0):
    boom = eye - pivot
    distance = np.linalg.norm(boom)
    assert np.isfinite(boom).all() and distance > 0
    limit = distance + clearance
    return ray_distance(pivot, boom / distance, limit) >= limit - 1e-8


def test_follow_camera_damps_translation_then_converges_and_resets():
    camera = FollowCamera()
    start = np.zeros(3)
    destination = np.array([0.8, 0.3, 0.0])
    starting_eye, starting_pivot = camera.update(start, 0.0, 0.0, _clear_ray)
    starting_eye = starting_eye.copy()
    starting_pivot = starting_pivot.copy()
    desired_eye, desired_pivot = FollowCamera().update(destination, 0.0, 0.0, _clear_ray)
    np.testing.assert_allclose(desired_eye - starting_eye, destination, atol=1e-8)

    eye, _ = camera.update(destination, 0.0, 0.05, _clear_ray)
    initial_error = np.linalg.norm(desired_eye - starting_eye)
    assert 0 < np.linalg.norm(desired_eye - eye) < initial_error

    for _ in range(50):
        eye, pivot = camera.update(destination, 0.0, 0.1, _clear_ray)
    np.testing.assert_allclose(eye, desired_eye, atol=0.003)
    np.testing.assert_allclose(pivot, desired_pivot, atol=0.003)

    camera.reset()
    eye, pivot = camera.update(start, 0.0, 0.0, _clear_ray)
    np.testing.assert_allclose(eye, starting_eye, atol=1e-8)
    np.testing.assert_allclose(pivot, starting_pivot, atol=1e-8)


def test_follow_camera_selects_clear_alternative_to_a_wall():
    base = np.zeros(3)
    eye, pivot = FollowCamera().update(base, 0.0, 0.0, _clear_ray)
    center = (eye + pivot) / 2
    axis = int(np.argmax(np.abs((eye - pivot)[:2])))
    half_size = np.array([0.22, 0.22, 2.0])
    half_size[axis] = 0.05
    wall = _wall_raycast(center, half_size)
    assert not _boom_is_clear(eye, pivot, wall)

    adjusted_eye, adjusted_pivot = FollowCamera().update(base, 0.0, 0.0, wall)

    assert _boom_is_clear(adjusted_eye, adjusted_pivot, wall, clearance=0.01)
    assert abs(adjusted_eye[1 - axis] - eye[1 - axis]) > half_size[1 - axis] / 2


def test_follow_camera_can_look_over_low_furniture():
    base = np.zeros(3)
    desired_eye, desired_pivot = FollowCamera().update(base, 0.0, 0.0, _clear_ray)
    furniture = _wall_raycast(desired_pivot, np.array([0.5, 0.5, 0.18]))

    eye, pivot = FollowCamera().update(base, 0.0, 0.0, furniture)

    assert pivot[2] > desired_pivot[2]
    assert _boom_is_clear(eye, pivot, furniture, clearance=0.01)
    assert np.linalg.norm(eye - pivot) > np.linalg.norm(desired_eye - desired_pivot) / 2


def test_follow_camera_checks_rendered_pose_when_interpolation_would_hit_a_wall():
    base = np.zeros(3)
    camera = FollowCamera()
    initial_eye, initial_pivot = camera.update(base, 0.0, 0.0, _clear_ray)
    boom_xy = (initial_eye - initial_pivot)[:2]
    lateral = np.array([-boom_xy[1], boom_xy[0], 0.0])
    destination = 2.0 * lateral / np.linalg.norm(lateral)

    unobstructed = FollowCamera()
    unobstructed.update(base, 0.0, 0.0, _clear_ray)
    damped_eye, damped_pivot = unobstructed.update(destination, 0.0, 0.05, _clear_ray)
    desired_eye, desired_pivot = FollowCamera().update(destination, 0.0, 0.0, _clear_ray)
    center = damped_pivot + 0.7 * (damped_eye - damped_pivot)
    wall = _wall_raycast(center, np.array([0.07, 0.07, 2.0]))
    assert not _boom_is_clear(damped_eye, damped_pivot, wall)
    assert _boom_is_clear(desired_eye, desired_pivot, wall)

    eye, pivot = camera.update(destination, 0.0, 0.05, wall)
    assert _boom_is_clear(eye, pivot, wall, clearance=0.01)

    gap = np.linalg.norm(desired_eye - eye)
    assert gap > 0
    eye, _ = camera.update(destination, 0.0, 0.05, _clear_ray)
    assert 0 < np.linalg.norm(desired_eye - eye) < gap


def test_follow_camera_heading_remains_continuous_at_yaw_wrap():
    camera = FollowCamera()
    base = np.zeros(3)
    initial_eye, pivot = camera.update(base, np.pi - 0.02, 0.0, _clear_ray)
    initial_eye = initial_eye.copy()
    boom_length = np.linalg.norm(initial_eye - pivot)

    for _ in range(20):
        eye, _ = camera.update(base, -np.pi + 0.02, 0.05, _clear_ray)
        assert np.linalg.norm(eye - initial_eye) < boom_length * 0.1

    for _ in range(50):
        eye, _ = camera.update(base, -np.pi / 2, 0.1, _clear_ray)
    assert np.linalg.norm(eye - initial_eye) > boom_length * 0.5
