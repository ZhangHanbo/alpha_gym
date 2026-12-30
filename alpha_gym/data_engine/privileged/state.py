"""Host-only diagnostics. These readers are never passed to public tools."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ..util import digest


def state(env, info=None):
    backend = env._backend
    name = env.case.env_id
    if name == "dual_franka":
        runtime = backend._runtime
        world = runtime.world
        return dict(
            robots={n: asdict(runtime.robot_state(n)) for n in runtime.robot_names},
            objects={n: asdict(runtime.entity_state(n)) for n in world.object_names},
            contacts=world.p.getContactPoints(physicsClientId=world.client),
            progress=runtime.progress.report(),
        )
    if name == "behavior_1k":
        from .radio import validate

        return validate(env.case, info or {})
    if name == "robocasa365":
        sim = backend._sim
    else:
        from .libero import _sim

        sim = _sim(env)
    d = getattr(sim.data, "_data", sim.data)
    values: dict[str, object] = {
        k: np.asarray(getattr(d, k)).copy()
        for k in (
            "qpos",
            "qvel",
            "act",
            "ctrl",
            "xpos",
            "xquat",
            "mocap_pos",
            "mocap_quat",
            "qacc_warmstart",
            "sensordata",
        )
        if hasattr(d, k)
    }
    contacts = [(int(c.geom1), int(c.geom2), float(c.dist), list(c.pos)) for c in d.contact[: d.ncon]]
    if "qpos" not in values:
        raise RuntimeError("Missing physics state")
    if name == "robocasa365" and env.case.task_id == "AdjustWaterTemperature":
        # Flow is a condition on the whole trajectory. Keep its native
        # reading on the private side, including the reset observation.
        native = backend._native.unwrapped.env
        values["water_on"] = bool(native.sink.get_handle_state(native)["water_on"])
    return dict(time=float(d.time), contacts=contacts, **values)


def audit(env, obs, world):
    case = env.case
    if case.env_id.startswith("libero"):
        from .libero import audit as check

        result = check(env)
    elif case.env_id == "dual_franka":
        xy = sorted(tuple(np.round(v["pose_wxyz"][:2], 4)) for v in world["objects"].values())
        result = dict(
            fingerprint=digest(xy),
            safe=case.split == "train",
            scope="historical_train",
            # Private, in metres. Retain precision for distance-based split audits.
            object_xy_m=sorted(tuple(v["pose_wxyz"][:2]) for v in world["objects"].values()),
        )
    elif case.env_id == "robocasa365":
        result = dict(
            fingerprint=digest(np.round(world["qpos"], 5)),
            safe=case.split == "pretrain",
            scope="training_kitchen_and_nonprotocol_seed",
        )
    else:
        from .radio import audit_radio

        result = audit_radio(case, world)
    result["physical_digest"] = digest(world)
    return result


def sensors(env, obs, profile):
    """Explicit sensor projection before IPC, also for lazy cameras."""
    from ..execution.observations import CAMERAS, proprioception

    prop = proprioception(env.case.env_id, obs["proprioception"])
    if set(env.camera_names) != set(CAMERAS[env.case.env_id]):
        raise ValueError("Policy camera contract mismatch")
    frames = {}
    calibration = {}
    for name in env.camera_names:
        frame = obs["cameras"].get(name) or env.render(name)
        extra = {
            k: frame[k] for k in ("depth", "depth_valid", "intrinsics", "extrinsics", "frame") if k in frame
        }
        if env.case.env_id == "robocasa365" and extra.get("frame") == "world":
            from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

            base = np.eye(4)
            base[:3, :3] = Rotation.from_quat(prop["base_rotation"]).as_matrix()
            base[:3, 3] = prop["base_position"]
            extra["extrinsics"] = np.linalg.solve(base, extra["extrinsics"])
            extra["frame"] = "robot_base"
        if env.case.env_id == "behavior_1k" and extra.get("frame") == "world":
            # Undo the driver's world projection; do not send global localization as a camera pose.
            measurement = env._backend._mobile_sample
            extra["extrinsics"] = np.linalg.solve(measurement["world_from_base"], extra["extrinsics"])
            extra["frame"] = "base"
        if (
            profile == "robot_rgbd"
            and env.case.env_id in ("behavior_1k", "robocasa365")
            and extra.get("frame") not in ("base", "robot_base")
        ):
            raise ValueError("Mobile camera must use a robot-relative frame")
        calibration[name] = extra
        if profile == "robot_rgbd" and not {"depth", "intrinsics", "extrinsics"} <= extra.keys():
            raise ValueError("Missing calibrated depth")
        frames[name] = {"rgb": frame["rgb"], **(extra if profile == "robot_rgbd" else {})}
    if env.case.env_id == "robocasa365":
        # Keep the same base-relative convention for pure RGB. The global pose
        # is only needed above, when the host projects world camera calibration.
        prop["base_position"] = np.zeros(3)
        prop["base_rotation"] = np.array([0.0, 0.0, 0.0, 1.0])
    return dict(instruction=obs["instruction"], proprioception=prop, cameras=frames), calibration
