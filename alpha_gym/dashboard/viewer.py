"""Per-episode camera selection, navigation and JPEG caching for the simulator worker."""

from __future__ import annotations

import io
import logging

from alpha_gym.control.native import AUTOLIFE, CommandError

log = logging.getLogger(__name__)

TASK_VIEW_CAMERA = "task_topdown"
HOME_VIEW = {"panX": 0.0, "panY": 0.0, "zoom": 1.0}
CAMERA_ACTIONS = ("camera", "camera_view", "camera_retry")


class Viewer:
    """Own the current view independently of recording and control ownership."""

    def __init__(self, env, *, enabled):
        self.env = env
        self.enabled = enabled
        self.camera = env.default_camera
        self.frames: dict[str, bytes] = {}
        self.error: str | None = None
        self.last_frame: tuple[str, int] | None = None
        self.view = HOME_VIEW.copy()

    @property
    def cameras(self):
        if self.enabled and getattr(self.env, "viewer_camera", False):
            return (TASK_VIEW_CAMERA, *self.env.camera_names)
        return self.env.camera_names

    @property
    def mode(self):
        if self.camera == TASK_VIEW_CAMERA:
            return "native"
        if self.camera == "topdown_rgb":
            return "fixed"
        return "onboard"

    @property
    def ready(self):
        return self.error is None and self.camera in self.frames

    def metadata(self):
        result = {"cameras": self.cameras, "camera": self.camera}
        if self.error is not None:
            result["cameraError"] = self.error
        if self.enabled:
            result["viewer"] = {"mode": self.mode, "view": self.view}
        return result

    def reset(self):
        self.invalidate()
        self.error = None
        self.view = HOME_VIEW.copy()
        if self.enabled and TASK_VIEW_CAMERA in self.cameras:
            self.camera = TASK_VIEW_CAMERA
        elif self.enabled and "topdown_rgb" in self.cameras:
            self.camera = "topdown_rgb"
        elif self.enabled or self.camera is None:
            self.camera = self.env.default_camera

    def invalidate(self):
        """A simulator tick invalidates every camera, including agent observations."""
        self.last_frame = None
        self.frames.clear()

    def command(self, command):
        action = command["action"]
        if action == "camera":
            camera = command.get("camera")
            if camera not in self.cameras:
                raise CommandError("Choose a camera available in this environment.")
            self.camera = camera
        elif action == "camera_view":
            self._change_view(command)
        elif action == "camera_retry":
            if not self.enabled:
                raise CommandError("Camera retry is available in the task viewer.")
            self.frames.pop(self.camera, None)
        else:
            raise CommandError("Unknown camera command.")
        self.error = None

    def _change_view(self, command):
        if self.mode != "native":
            raise CommandError("This camera has a fixed viewpoint.")
        view = {key: command.get(key) for key in HOME_VIEW}
        for key, minimum, maximum in (("panX", -1, 1), ("panY", -1, 1), ("zoom", 0.65, 4)):
            value = view[key]
            if type(value) not in (int, float) or not minimum <= value <= maximum:
                raise CommandError("The requested camera view is outside its supported range.")
        if self.view != view:
            self.view = view
            self.frames.pop(TASK_VIEW_CAMERA, None)

    def _capture(self, camera):
        from PIL import Image

        if camera == TASK_VIEW_CAMERA:
            observation = self.env.render_view(self.view["panX"], self.view["panY"], self.view["zoom"])
        else:
            observation = self.env.render(camera)
        image = Image.fromarray(observation["rgb"]).convert("RGB")
        image.thumbnail((960, 960))
        with io.BytesIO() as output:
            image.save(output, format="JPEG", quality=85)
            return output.getvalue()

    def render(self, step, *, camera=None):
        """Return the requested JPEG without changing the active camera for agent reads."""
        selected = self.camera if camera is None else camera
        if selected is None:
            if self.enabled:
                self.error = (
                    "Start the Autolife worker with --topdown-camera to view the task."
                    if self.env.action_spec.contract == AUTOLIFE
                    else "This environment did not provide a camera."
                )
            return None
        if selected not in self.cameras:
            raise CommandError("Choose a camera available in this environment.")
        if selected not in self.frames:
            try:
                self.frames[selected] = self._capture(selected)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError) as error:
                if self.enabled:
                    if camera is not None:
                        raise CommandError("The requested camera frame is unavailable.") from error
                    log.warning("Simulator camera unavailable: %s", error)
                    self.error = "The task camera frame is unavailable. Use Retry camera."
                    return None
                if self.env.action_spec.contract != AUTOLIFE:
                    raise
                from alpha_gym.remote.client import RemoteError

                if (
                    not isinstance(error, RemoteError)
                    or error.code != "UNAVAILABLE"
                    or not str(error).startswith("UNAVAILABLE: CAMERA_FRAME_UNAVAILABLE:")
                ):
                    raise
                if selected == self.camera:
                    self.camera = None
                    self.error = "Isaac did not return a fresh RGB image."
                return None
        self.last_frame = selected, step
        if selected == self.camera:
            self.error = None
        return self.frames[selected]
