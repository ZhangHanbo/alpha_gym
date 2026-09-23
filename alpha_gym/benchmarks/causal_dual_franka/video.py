"""Video recorder for closed-loop dual-Franka demonstrations."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from alpha_gym.benchmarks.causal_dual_franka.env import CausalDualFrankaEnv


class DemoVideoRecorder:
    def __init__(
        self,
        env: CausalDualFrankaEnv,
        *,
        capture_every: int = 2,
        chapter_title: str = "Closed-loop reasoning",
    ) -> None:
        self.env = env
        self.capture_every = max(1, int(capture_every))
        self.chapter_title = str(chapter_title)
        self.frames: list[np.ndarray] = []
        self._calls = 0

    @staticmethod
    def _resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        import cv2

        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    @classmethod
    def _contain(
        cls,
        image: np.ndarray,
        size: tuple[int, int],
        *,
        background: tuple[int, int, int] = (20, 28, 36),
    ) -> np.ndarray:
        """Aspect-preserving resize used for portrait UMI wrist frames."""

        target_width, target_height = size
        source_height, source_width = image.shape[:2]
        scale = min(target_width / source_width, target_height / source_height)
        resized_width = max(1, round(source_width * scale))
        resized_height = max(1, round(source_height * scale))
        resized = cls._resize(image, (resized_width, resized_height))
        canvas = np.empty((target_height, target_width, 3), dtype=np.uint8)
        canvas[:] = background
        x0 = (target_width - resized_width) // 2
        y0 = (target_height - resized_height) // 2
        canvas[y0 : y0 + resized_height, x0 : x0 + resized_width] = resized
        return canvas

    def capture(self, phase: str, detail: str, force: bool = False) -> None:
        self._calls += 1
        if not force and self._calls % self.capture_every:
            return
        import cv2

        base = self.env.render("base_0_rgb").rgb
        left = self.env.render("left_wrist_0_rgb").rgb
        right = self.env.render("right_wrist_0_rgb").rgb
        canvas = np.empty((432, 768, 3), dtype=np.uint8)
        canvas[:] = (20, 28, 36)
        canvas[:, :576] = self._resize(base, (576, 432))
        canvas[24:216, 576:] = self._contain(left, (192, 192))
        canvas[240:432, 576:] = self._contain(right, (192, 192))
        cv2.rectangle(canvas, (575, 0), (767, 431), (70, 88, 102), 1)
        cv2.line(canvas, (576, 216), (767, 216), (70, 88, 102), 1)
        banner = (38, 104, 52) if phase == "verify_success" else (18, 22, 28)
        if phase == "failure":
            banner = (38, 38, 150)
        cv2.rectangle(canvas, (0, 0), (575, 62), banner, -1)
        cv2.putText(
            canvas,
            f"{self.chapter_title}: {phase}",
            (16, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        if detail:
            cv2.putText(
                canvas,
                detail[:92],
                (16, 51),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (190, 224, 255),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            canvas,
            "LEFT WRIST / UMI FISHEYE",
            (582, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.31,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "RIGHT WRIST / UMI FISHEYE",
            (582, 233),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.31,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"control {self.env.world.control_step} | physics {self.env.world.physics_step}",
            (16, 420),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        self.frames.append(canvas)

    def add_hold(self, *, count: int = 12) -> None:
        if self.frames:
            self.frames.extend([self.frames[-1].copy() for _ in range(int(count))])

    def write(self, path: str | Path, *, fps: int = 10) -> Path:
        if not self.frames:
            raise RuntimeError("cannot write an empty video")
        import imageio.v2 as imageio

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(
            path,
            np.stack(self.frames),
            fps=int(fps),
            codec="libx264",
            quality=8,
            macro_block_size=None,
            ffmpeg_log_level="warning",
        )
        return path


__all__ = ["DemoVideoRecorder"]
