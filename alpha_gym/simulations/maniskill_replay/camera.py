"""World-space third-person camera for the live Fetch dashboard."""

from collections.abc import Callable
from math import atan2, cos, expm1, pi, radians, sin

import numpy as np

_PIVOT_HEIGHT = 0.92
_BOOM_LENGTH = 2.65
_ELEVATION = radians(30)
_SHOULDER = radians(32)
_DEAD_ZONE = radians(18)
_ALTERNATE_ANGLES = tuple(map(radians, (40, -40, 80, -80, 125, -125, 180)))
_CAMERA_RADIUS = 0.12
_WALL_GAP = 0.10
_MIN_WIDE_SHOT = 0.85
_VISIBLE_FRACTION = 0.01

RayDistance = Callable[[np.ndarray, np.ndarray, float], float]


def _angle_delta(target: float, current: float) -> float:
    return (target - current + pi) % (2 * pi) - pi


def _safe_distance(pivot: np.ndarray, eye: np.ndarray, ray_distance: RayDistance) -> float:
    boom = eye - pivot
    length = float(np.linalg.norm(boom))
    if length < 1e-6:
        return 0.0
    direction = boom / length
    sideways = np.array((-direction[1], direction[0], 0.0))
    horizontal = np.hypot(*sideways[:2])
    if horizontal < 1e-6:
        sideways = np.array((1.0, 0.0, 0.0))
    else:
        sideways /= horizontal
    sideways *= _CAMERA_RADIUS
    vertical = np.cross(direction, sideways)
    # Sample the center and four sides of the camera's clearance radius.
    limit = length + _WALL_GAP
    hit = min(
        ray_distance(start, direction, limit)
        for start in (pivot, pivot + sideways, pivot - sideways, pivot + vertical, pivot - vertical)
    )
    return max(0.0, min(length, hit - _WALL_GAP))


def _boom(azimuth: float) -> np.ndarray:
    return np.array((cos(_ELEVATION) * cos(azimuth), cos(_ELEVATION) * sin(azimuth), sin(_ELEVATION)))


class FollowCamera:
    """Damp the camera in world space, then resolve the boom against the scene."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._heading: float | None = None
        self._eye: np.ndarray | None = None
        self._view_hold = 0.0

    def use_eye(self, eye: np.ndarray) -> None:
        self._eye = eye
        self._view_hold = 0.65

    def alternate_eyes(
        self,
        eye: np.ndarray,
        pivot: np.ndarray,
        ray_distance: RayDistance,
    ) -> list[np.ndarray]:
        delta = eye - pivot
        azimuth = atan2(delta[1], delta[0])
        options = []
        for offset in _ALTERNATE_ANGLES:
            direction = _boom(azimuth + offset)
            distance = _safe_distance(pivot, pivot + _BOOM_LENGTH * direction, ray_distance)
            if distance >= _MIN_WIDE_SHOT:
                options.append((distance - 0.16 * abs(offset), pivot + distance * direction))
        options.sort(key=lambda option: option[0], reverse=True)
        return [candidate for _, candidate in options[:3]]

    def _choose_boom(
        self,
        pivot: np.ndarray,
        azimuth: float,
        ray_distance: RayDistance,
    ) -> tuple[np.ndarray, float]:
        direction = _boom(azimuth)
        distance = _safe_distance(pivot, pivot + _BOOM_LENGTH * direction, ray_distance)
        if distance >= _BOOM_LENGTH - 0.05:
            return direction, distance

        previous_angle = azimuth
        if self._eye is not None:
            delta = self._eye - pivot
            previous_angle = atan2(delta[1], delta[0])
        score = distance - 0.35 * abs(_angle_delta(azimuth, previous_angle))
        for offset in _ALTERNATE_ANGLES:
            angle = azimuth + offset
            alternate = _boom(angle)
            reach = _safe_distance(pivot, pivot + _BOOM_LENGTH * alternate, ray_distance)
            # Favor a wide shot, then continuity with the previous shot and the preferred shoulder.
            alternate_score = reach - 0.16 * abs(offset) - 0.35 * abs(_angle_delta(angle, previous_angle))
            if alternate_score > score:
                direction, distance, score = alternate, reach, alternate_score
        return direction, distance

    def update(
        self,
        base_position: np.ndarray,
        yaw: float,
        elapsed: float,
        ray_distance: RayDistance,
    ) -> tuple[np.ndarray, np.ndarray]:
        pivot = np.asarray(base_position, dtype=float) + (0.0, 0.0, _PIVOT_HEIGHT)
        if self._heading is None:
            self._heading = yaw
        else:
            turn = _angle_delta(yaw, self._heading)
            outside_dead_zone = turn - np.clip(turn, -_DEAD_ZONE, _DEAD_ZONE)
            self._heading += outside_dead_zone * -expm1(-elapsed / 0.42)

        azimuth = self._heading + pi + _SHOULDER
        if self._view_hold > 0 and self._eye is not None:
            self._view_hold -= elapsed
            delta = self._eye - pivot
            azimuth = atan2(delta[1], delta[0])
        direction, distance = self._choose_boom(pivot, azimuth, ray_distance)
        if distance < _MIN_WIDE_SHOT:
            # Look over low furniture when every angle around the torso has a short boom.
            raised_pivot = pivot + (0.0, 0.0, 0.38)
            raised_direction, raised_distance = self._choose_boom(raised_pivot, azimuth, ray_distance)
            if raised_distance > distance + 0.30:
                pivot, direction, distance = raised_pivot, raised_direction, raised_distance

        goal = pivot + distance * direction
        eye = goal
        if self._eye is not None:
            damping = -expm1(-elapsed / 0.34)
            damped = self._eye + damping * (goal - self._eye)
            clear = _safe_distance(pivot, damped, ray_distance)
            displacement = damped - pivot
            length = float(np.linalg.norm(displacement))
            # A damped path can cross a wall even when the destination is clear.
            # Use the new angle immediately if the old angle would force a very tight shot.
            if clear > 0.02 and (clear >= _MIN_WIDE_SHOT or distance < clear + 0.45):
                eye = pivot + displacement * (clear / length)

        if np.linalg.norm(eye - pivot) < 0.02:
            # A pivot embedded in geometry has no usable boom. Keep the last view if available.
            eye = self._eye if self._eye is not None else pivot + 0.03 * direction
        if np.linalg.norm((eye - pivot)[:2]) < 1e-6:
            eye = eye + 0.001 * direction
        self._eye = eye
        return eye, pivot


class ReplicaCADCamera:
    """Drive the unmounted room render camera with live PhysX clearance queries."""

    def __init__(self, env) -> None:
        from mani_skill.utils.sapien_utils import look_at

        self._env = env
        self._look_at = look_at
        self._follow = FollowCamera()
        self.reset()

    def reset(self) -> None:
        self._follow.reset()
        self._elapsed = 0.0
        self._robot_ids = {link._objs[0].entity.per_scene_id for link in self._env.agent.robot.links}
        self._robot_labels = np.array(sorted(self._robot_ids))

    def advance(self) -> None:
        self._elapsed += self._env.control_timestep

    def _ray_distance(self, origin: np.ndarray, direction: np.ndarray, distance: float) -> float:
        traveled = 0.0
        while traveled < distance:
            hit = self._env.scene.px.raycast(origin + traveled * direction, direction, distance - traveled)
            if hit is None:
                return distance
            if hit.component.entity.per_scene_id not in self._robot_ids:
                return traveled + hit.distance
            # PhysX reports distance zero while the ray starts inside a robot link.
            traveled += hit.distance + 0.02
        return distance

    def _set_camera_pose(self, camera, eye: np.ndarray, pivot: np.ndarray) -> None:
        camera.set_local_pose(self._look_at(eye, pivot).sp)
        # Keep more of Fetch in view when the room forces a shorter boom.
        fovy = 2 * atan2(0.95, np.linalg.norm(eye - pivot))
        camera.set_fovy(float(np.clip(fovy, 1.0, 1.65)))

    def _capture(self, eye: np.ndarray, pivot: np.ndarray):
        scene = self._env.scene
        sensor = scene.human_render_cameras["render_camera"]
        self._set_camera_pose(sensor.camera, eye, pivot)
        scene.update_render(update_sensors=False, update_human_render_cameras=True)
        sensor.capture()
        observation = sensor.get_obs(depth=False, position=False, segmentation=True)
        labels = observation["segmentation"].cpu().numpy()
        visible = np.count_nonzero(np.isin(labels, self._robot_labels)) / labels.size
        return observation["rgb"], visible

    def render(self):
        base = self._env.agent.base_link.pose[0].sp
        w, x, y, z = base.q
        yaw = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        eye, pivot = self._follow.update(base.p, yaw, self._elapsed, self._ray_distance)
        self._elapsed = 0.0
        frame, visible = self._capture(eye, pivot)
        if visible < _VISIBLE_FRACTION:
            # A visual mesh can block the shot even when its collision proxy leaves it clear.
            best_eye = eye
            last_eye = eye
            for candidate in self._follow.alternate_eyes(eye, pivot, self._ray_distance):
                alternate, fraction = self._capture(candidate, pivot)
                last_eye = candidate
                if fraction > visible:
                    best_eye, frame, visible = candidate, alternate, fraction
                if visible >= _VISIBLE_FRACTION:
                    break
            if best_eye is not eye:
                self._follow.use_eye(best_eye)
            if best_eye is not last_eye:
                camera = self._env.scene.human_render_cameras["render_camera"].camera
                self._set_camera_pose(camera, best_eye, pivot)
        return frame
