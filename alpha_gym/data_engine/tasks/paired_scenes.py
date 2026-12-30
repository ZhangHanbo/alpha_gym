"""Training-only native reset bindings for the paired scene schedule."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np

from ..verification import Verifier
from .pairs import paired_task, validate_pair


def paired_blocks(recipe):
    """Exchange two xy slots, preserving every object's size, yaw and identity."""
    from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import make_composition_scene

    scene = make_composition_scene(recipe["seed"])
    i = int(np.argmax(scene.half_extents_m))
    xyz = list(scene.initial_positions)
    sources = list(scene.initial_sources)
    # Normalize both members to the same left-side member before swapping right.
    zones = (0,) if recipe["largest_side"] == "left" else (0, 2)
    for zone in zones:
        other = next(
            k
            for k, source in enumerate(sources)
            if source == zone and scene.legacy_colors[k] == scene.legacy_colors[i]
        )
        a, b = xyz[i], xyz[other]
        xyz[i], xyz[other] = (*b[:2], a[2]), (*a[:2], b[2])
        sources[i], sources[other] = sources[other], sources[i]
    return replace(scene, initial_positions=tuple(xyz), initial_sources=tuple(sources))


def _bind_franka(env, recipe):
    from alpha_gym.benchmarks.franka_dual_pnp_compose.episode import get_composition_episode_plan
    from alpha_gym.benchmarks.franka_dual_pnp_compose.runtime import CompositionProgramEnv
    from alpha_gym.playground.presets import _NativePlayground

    if env._backend._runtime is not None or env.case.protocol_id or env.case.split != "train":
        raise ValueError("A paired scene requires an unused training environment")
    plan = get_composition_episode_plan("train_atomic_18")
    scene = paired_blocks(recipe)

    class TrainingFranka(_NativePlayground):
        def reset(self, *, seed=None):
            # Env resolves the parent task's v2 identity; the pair recipe owns
            # the actual seed. Never launch or advertise the historical layout.
            if seed != plan.scene_seed:
                raise ValueError("Unexpected parent composition")
            self.close()  # Bullet warm resets can retain solver contacts.
            return super().reset(seed=scene.seed)

    env._backend = TrainingFranka(
        build=lambda _: CompositionProgramEnv(
            scene=scene, program=plan.program, instruction=plan.task_name_en
        ),
        action_spec=env.action_spec,
        camera_names=env.camera_names,
        cameras=None,
        seed=scene.seed,
        seeded_scene=False,
        frozen_seed=True,
        goal=True,
        physics_hz=240,
        reset_identity={"program_id": plan.task_id, "split": "train"},
    )


def _set_drawer(env, recipe):
    """Set only the named slide after native settling, then refresh every camera."""
    backend = env._backend
    native = backend.native
    sim = native.sim
    joint = sim.model.get_joint_qpos_addr("wooden_cabinet_1_top_level")
    if abs(sim.data.qpos[joint]) > 1e-6:
        raise ValueError("Expected closed native starting state")
    sim.data.qpos[joint] = recipe["top_drawer_joint_m"]
    backend.raw = native.set_init_state(native.get_sim_state())
    if native.check_success():
        raise ValueError("The initial bowl must be outside the drawer")
    env._latest = backend._observation()
    return env.observe()


class PairedScene:
    def __init__(self, env, row):
        if env.case != validate_pair(row) or env.case.protocol_id or env._reset:
            raise ValueError("Mismatch or active paired case")
        self.env = env
        self.task = paired_task(row["task_ref"])
        self.recipe = dict(row["intervention"])
        self.paired_drawer = env.case.env_id == "libero_classic"
        if not self.paired_drawer:
            _bind_franka(env, self.recipe)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _check(self, info):
        success = bool(info["success"])
        facts = {"native": success}
        if self.paired_drawer:
            scene = self.env._backend.native.env
            drawer = scene.object_states_dict["wooden_cabinet_1_top_region"]
            pos = scene.object_states_dict["akita_black_bowl_1"].get_geom_state()["pos"]
            facts.update(
                {
                    "inside(object,drawer)": success,  # native BDDL /3 has exactly one In predicate
                    "open(drawer)": bool(drawer.is_open()),
                    "intact(object)": bool(
                        np.isfinite(pos).all() and pos[2] > scene.workspace_offset[2] - 0.05
                    ),
                    "safe": all(c.dist >= -0.01 for c in scene.sim.data.contact[: scene.sim.data.ncon]),
                }
            )
        else:
            progress = info.get("program", {})
            facts.update(
                {
                    "safe": progress.get("failure_code") is None,
                    "placed(object)": bool(
                        progress.get("ordered_coverage_complete") and progress.get("final_released_stable")
                    ),
                }
            )
        verdict = self.verifier.check(facts)
        metrics = dict(
            info.get("native_metrics") or {},
            native_success=success,
            facts=facts,
            training_task=asdict(verdict),
        )
        return dict(info, success=verdict.success, native_metrics=metrics)

    def _project(self, obs):
        return dict(obs, instruction=self.task["instruction"])

    def reset(self, *, seed=None):
        if seed is not None and seed != self.env.case.seed:
            raise ValueError("No seed overrides for registered scene pairs")
        self.verifier = Verifier(self.task)
        obs, info = self.env.reset()
        if self.paired_drawer:
            obs = _set_drawer(self.env, self.recipe)
        info = self._check(info)
        facts = info["native_metrics"]["facts"]
        if self.paired_drawer and facts["open(drawer)"] != (self.recipe["top_drawer_joint_m"] < 0):
            raise ValueError("Drawer did not reach registered starting condition")
        if not (self.verifier.valid and self.verifier.safe):
            raise ValueError("Invalid paired task initial state")
        identity = dict(
            info.get("identity", {}), training_scene=dict(self.recipe, template=self.task["scene_template"])
        )
        return self._project(obs), dict(info, identity=identity)

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        return self._project(obs), reward, term, trunc, self._check(info)

    def observe(self):
        return self._project(self.env.observe())


def measure_pair(env, world, check):
    """Compare measured state after removing only the randomized treatment."""
    from ..util import digest

    if env.paired_drawer:
        joint = env._backend.native.sim.model.get_joint_qpos_addr("wooden_cabinet_1_top_level")
        if not np.isclose(world["qpos"][joint], env.recipe["top_drawer_joint_m"]):
            raise ValueError("Unexpected measured slide opening")
        matched = digest([np.delete(world["qpos"], joint), world["qvel"]])
    else:
        scene = env._backend._runtime.composition_scene
        largest = int(np.argmax(scene.half_extents_m))
        poses = np.array([world["objects"][f"block_{i}"]["pose_wxyz"] for i in range(9)])
        expected = np.array(scene.initial_positions)
        sign = -1 if env.recipe["largest_side"] == "left" else 1
        if poses[largest, 0] * sign < 0.25 or not np.allclose(poses[:, :2], expected[:, :2], atol=0.001):
            raise ValueError("Unexpected measured block arrangement")
        # Positions ignore block identity. Preserve object-specific sizes and
        # orientations, and require equal robot configurations across members.
        matched = digest(
            [
                sorted(tuple(x) for x in poses[:, :2].round(3)),
                scene.half_extents_m,
                scene.initial_yaws,
                [np.asarray(robot["qpos"]).round(6) for robot in world["robots"].values()],
            ]
        )
    return dict(check, base_layout=check["fingerprint"], matched_state=matched)
