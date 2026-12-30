"""Replay a verified TAMP trace in its native interpreter. No tool or model invocations."""

from __future__ import annotations

import sys
from multiprocessing.connection import Connection
from pathlib import Path

from alpha_gym.dashboard.viewer import Viewer
from alpha_gym.data_engine.datasets.verify import verify
from alpha_gym.data_engine.evaluation.replay import _Comparison as _Comparison
from alpha_gym.data_engine.evaluation.replay import native_steps


def replay(episode: Path, expected_digest: str):
    result = verify(episode)
    if result["digest"] != expected_digest:
        raise ValueError("Episode changed before replay.")
    viewer = None
    for env, step, comparison, _ in native_steps(episode, result):
        if viewer is None:
            viewer = Viewer(env, enabled=False)
        else:
            viewer.invalidate()
        images = {camera: viewer.render(step, camera=camera) for camera in env.camera_names}
        yield dict(step=step, images=images, divergence=comparison.first, maxError=comparison.maximum)


def main():
    with Connection(int(sys.argv[1])) as pipe:
        try:
            episode, expected = pipe.recv()
            for update in replay(Path(episode), expected):
                pipe.send(update)
                if pipe.recv() != "next":
                    return
            pipe.send(None)
        except Exception as exc:
            pipe.send(dict(error=str(exc) or type(exc).__name__))


if __name__ == "__main__":
    main()
