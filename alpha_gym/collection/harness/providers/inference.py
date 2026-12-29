"""Optional model clients. Only public pixels, proprioception and language cross this boundary."""

from __future__ import annotations

import base64
import io
import json
import urllib.request
import uuid

import numpy as np
from PIL import Image


def segment(rgb, prompt, config):
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    payload = {"image_base64": base64.b64encode(buffer.getvalue()).decode(), "text_prompt": prompt}
    request = urllib.request.Request(
        config["url"].rstrip("/") + "/segment",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        items = json.load(response)["results"]
    masks = []
    for item in items:
        if tuple(item["shape"]) != rgb.shape[:2] or not 0 <= item["score"] <= 1:
            raise ValueError("Unaligned model output")
        raw = base64.b64decode(item["mask_base64"], validate=True)
        masks.append(np.frombuffer(raw, np.bool_).reshape(rgb.shape[:2]))
    return dict(
        status="success" if items else "uncertain",
        masks=masks,
        boxes=[x["box"] for x in items],
        scores=[x["score"] for x in items],
        model_digest=config["sha256"],
    )


def policy_input(obs):
    state = obs["proprioception"]
    q = state["robot0_eef_quat"]
    s = float(np.linalg.norm(q[:3]))
    rot = q[:3] * (2 * np.arctan2(s, q[3]) / s if s > 1e-8 else 0)

    def frame(camera):
        # Classic already made the vertical OpenGL -> OpenCV flip.
        im = obs["cameras"][camera]["rgb"][:, ::-1]
        return np.array(Image.fromarray(im).resize((256, 256), Image.Resampling.BILINEAR))

    return dict(
        image=frame("agentview"),
        wrist_image=frame("robot0_eye_in_hand"),
        state=np.r_[state["robot0_eef_pos"], rot, state["robot0_gripper_qpos"]].astype(np.float32),
        prompt=obs["instruction"],
    )


def _array(item):
    if isinstance(item, np.ndarray):
        return {b"__ndarray__": True, b"data": item.tobytes(), b"dtype": item.dtype.str, b"shape": item.shape}
    raise TypeError(type(item))


def _decode(item):
    if b"__ndarray__" not in item:
        return item
    dtype = np.dtype(item[b"dtype"])
    if dtype.kind != "f" or tuple(item[b"shape"]) != (10, 7):
        raise ValueError("Expected a floating point LIBERO action chunk")
    return np.frombuffer(item[b"data"], dtype=dtype).reshape((10, 7))


class LiberoPolicy:
    """A single episode owns a raw OpenPI stream. Never retry a dropped request."""

    def __init__(self, config):
        import msgpack
        from websockets.sync.client import connect

        self.session = uuid.uuid4().hex
        self.socket = connect(config["url"], proxy=None, compression=None, open_timeout=20, close_timeout=1)
        self.metadata = msgpack.unpackb(self.socket.recv(timeout=30))
        required = dict(
            checkpoint_sha256=config["sha256"],
            schema="hive.learned/v1",
            action_contract="libero.normalized_delta7/v1",
            output_mode="raw_chunk",
            preprocess="openpi.libero.rgb256.state8/v1",
            predict_horizon=10,
            control_hz=20,
        )
        if any(self.metadata.get(k) != v for k, v in required.items()):
            self.socket.close()
            raise ValueError("Policy identity or action contract mismatch")

        self.metadata = required

    def predict(self, obs, tick):
        import msgpack

        inputs = policy_input(obs)
        request = dict(
            inputs, episode_id=self.session, trial_id=self.session, skill_call_id="policy", control_step=tick
        )
        self.socket.send(msgpack.packb(request, default=_array))
        response = self.socket.recv(timeout=120)
        if not isinstance(response, bytes):
            raise ValueError("Policy inference failed")
        actions = msgpack.unpackb(response, object_hook=_decode)["actions"]
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise ValueError("Invalid model output")
        return dict(status="success", model_input=inputs, actions=actions, model=self.metadata)

    def close(self):
        self.socket.close()
