"""Live domain-randomization handlers for the ManiSkill backend.

`ManiSkillDRMixin` provides the ``_dr_<axis>`` handlers the dispatcher in
``alpha_gym.simulations.domain_randomization`` routes to, plus the machinery
that makes repeated application safe:

- **originals cache** — multiplicative axes (mass, friction, lighting) always
  compute ``target = original × k``, never ``current × k``, so re-applying
  the same spec after every reset is idempotent (no compounding).
- **re-apply on reset** — several ManiSkill tasks reconfigure (full scene
  rebuild) every episode at num_envs=1, and even non-reconfiguring tasks
  re-place the table each reset; `ManiSkillBackend.reset` re-applies the
  active spec and clears the cache when the scene was rebuilt.
- **fresh object resolution** — sapien handles die on reconfigure, so task
  objects are re-resolved from ``env.unwrapped`` at every application.

Axis support (COLOSSEUM 14): 12 apply live on CPU sim; ``object_size``
requires a scene rebuild (collision geometry is bake-time) and honestly
raises `DRSkip`; ``distractor_count`` spawns/removes real cubes (CPU only).
GPU-initialized sims cannot mutate mass/friction/actor count → `DRSkip`.

All sapien/mani_skill API paths verified against sapien 3.0.2 +
mani_skill 3.0.0b22. PhysX materials are SHARED between actors — handlers
must clone-and-swap (`PhysxMaterial(...)` + ``set_physical_material``),
never mutate in place (an in-place edit leaks to the ground plane).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from alpha_gym.simulations.domain_randomization import DRSkip

log = logging.getLogger(__name__)

# Task objects to randomize per env id; anything else falls back to
# "all non-infrastructure actors in the scene".
_TASK_OBJECT_ATTRS: dict[str, tuple[str, ...]] = {
    "PickCube-v1": ("cube",),
    "StackCube-v1": ("cubeA", "cubeB"),
    "PegInsertionSide-v1": ("peg",),
    "OpenCabinetDoor-v1": ("cabinet",),
    "OpenCabinetDrawer-v1": ("cabinet",),
    "TurnFaucet-v1": ("faucet",),
}

_INFRA_ACTOR_NAMES = {"ground", "table", "table-workspace", "goal_site", "goal_region"}


def _is_articulation(obj: Any) -> bool:
    return hasattr(obj, "links")


class ManiSkillDRMixin:
    """``_dr_*`` handlers + state. Mixed into `ManiSkillBackend`."""

    # ── state (initialized lazily so the mixin needs no __init__) ──────────

    _dr_spec: dict[str, Any] | None = None
    _dr_report: Any = None

    def _dr_state_init(self) -> None:
        if not hasattr(self, "_dr_originals"):
            self._dr_originals: dict[tuple[str, str, int], Any] = {}
            self._dr_obs_noise: dict[str, float] = {}
            self._dr_distractors: list[Any] = []
            self._dr_spawn_counter = 0
            self._dr_rng = np.random.default_rng(0)
            self._dr_torch_gen = None

    def _dr_on_reset(self, *, seed: int | None, reconfigured: bool) -> None:
        """Called by the backend after every env reset, before re-apply."""
        self._dr_state_init()
        if seed is not None:
            import torch

            self._dr_rng = np.random.default_rng(seed)
            self._dr_torch_gen = torch.Generator().manual_seed(int(seed))
        if reconfigured:
            # Scene was rebuilt: cached handles and spawned actors are gone.
            self._dr_originals.clear()
            self._dr_distractors.clear()

    # ── resolution helpers ─────────────────────────────────────────────────

    @property
    def _dr_u(self):
        return self._env.unwrapped

    def _dr_require_cpu_sim(self, what: str) -> None:
        scene = self._dr_u.scene
        if getattr(scene, "gpu_sim_enabled", False):
            raise DRSkip(f"{what} immutable after GPU sim init")

    def _dr_task_objects(self) -> list[Any]:
        u = self._dr_u
        # Owned SceneSpec scenes: task objects are the spec's dynamic
        # entities, resolved by NAME — no per-env-id table needed.
        scene_spec = getattr(self, "_scene_spec", None)
        if scene_spec is not None:
            objs = []
            for entity in scene_spec.entities:
                if entity.type == "site" or entity.body != "dynamic":
                    continue
                handle = u.scene.actors.get(entity.name) or u.scene.articulations.get(entity.name)
                if handle is not None:
                    objs.append(handle)
            # URDF articulations (cabinets/faucets) are DR targets even when
            # fixed-root: their joints/materials are what gets randomized.
            for entity in scene_spec.entities:
                if entity.type == "urdf":
                    handle = u.scene.articulations.get(entity.name)
                    if handle is not None and handle not in objs:
                        objs.append(handle)
            if not objs:
                raise DRSkip("scene spec declares no randomizable task objects")
            return objs
        attrs = _TASK_OBJECT_ATTRS.get(self._env_id)
        objs = []
        if attrs:
            for a in attrs:
                obj = getattr(u, a, None)
                if obj is not None:
                    objs.append(obj)
        if not objs:
            hidden = {a.name for a in getattr(u, "_hidden_objects", [])}
            robot_name = getattr(getattr(u, "agent", None), "robot", None)
            robot_name = getattr(robot_name, "name", None)
            for name, actor in getattr(u.scene, "actors", {}).items():
                if name in _INFRA_ACTOR_NAMES or name in hidden or name == robot_name:
                    continue
                if name.startswith("__dr_distractor"):
                    continue
                objs.append(actor)
        if not objs:
            raise DRSkip("no task objects resolvable in this scene")
        return objs

    def _dr_original(self, axis: str, obj_key: str, idx: int, current_fn):
        """First-seen original value for (axis, object, index)."""
        key = (axis, obj_key, idx)
        if key not in self._dr_originals:
            self._dr_originals[key] = current_fn()
        return self._dr_originals[key]

    @staticmethod
    def _dr_entities(obj: Any) -> list[Any]:
        """sapien entities of an Actor or all links of an Articulation."""
        if _is_articulation(obj):
            ents = []
            for link in obj.links:
                ents.extend(link._objs)
            return ents
        return list(obj._objs)

    @staticmethod
    def _dr_bodies(obj: Any) -> list[Any]:
        """PhysX rigid-body components of an Actor / Articulation links."""
        if _is_articulation(obj):
            bodies = []
            for link in obj.links:
                bodies.extend(link._bodies)
            return bodies
        return list(obj._bodies)

    @staticmethod
    def _dr_render_materials(entity: Any) -> list[Any]:
        import sapien.render as sr

        mats: list[Any] = []
        comp = entity.find_component_by_type(sr.RenderBodyComponent)
        if comp is None:
            return mats
        for shape in comp.render_shapes:
            parts = getattr(shape, "parts", None)
            if parts:
                mats.extend(p.material for p in parts)
            elif getattr(shape, "material", None) is not None:
                mats.append(shape.material)
        return mats

    def _dr_table_builder(self):
        u = self._dr_u
        builder = getattr(u, "table_scene", None) or getattr(u, "scene_builder", None)
        if builder is not None and getattr(builder, "table", None) is not None:
            return builder
        # Owned SceneSpec scenes: the workspace table is a kinematic actor
        # named "table"; wrap it in a builder-shaped namespace.
        table = getattr(u.scene, "actors", {}).get("table")
        if table is not None:
            from types import SimpleNamespace

            return SimpleNamespace(table=table, ground=u.scene.actors.get("ground"))
        raise DRSkip("no table in this env")

    # ── physics axes ───────────────────────────────────────────────────────

    def _dr_object_mass(self, k: Any) -> None:
        k = float(k)
        self._dr_require_cpu_sim("object mass")
        touched = 0
        for obj in self._dr_task_objects():
            if not _is_articulation(obj) and getattr(obj, "px_body_type", "dynamic") != "dynamic":
                continue
            name = getattr(obj, "name", str(id(obj)))
            for i, body in enumerate(self._dr_bodies(obj)):
                if not hasattr(body, "set_mass"):
                    continue
                orig = self._dr_original("object_mass", name, i, lambda b=body: float(b.mass))
                body.set_mass(orig * k)
                touched += 1
        if touched == 0:
            raise DRSkip("no dynamic bodies to re-mass")

    def _dr_scale_materials(self, axis: str, objs: list[Any], k: float) -> int:
        """Clone-and-swap collision materials at original_friction × k."""
        import sapien.physx as physx

        touched = 0
        for obj in objs:
            name = getattr(obj, "name", str(id(obj)))
            for i, body in enumerate(self._dr_bodies(obj)):
                for j, shape in enumerate(body.get_collision_shapes()):
                    old = shape.get_physical_material()
                    orig = self._dr_original(
                        axis, name, i * 1000 + j,
                        lambda m=old: (float(m.static_friction), float(m.dynamic_friction)),
                    )
                    shape.set_physical_material(
                        physx.PhysxMaterial(orig[0] * k, orig[1] * k, float(old.restitution))
                    )
                    touched += 1
        return touched

    def _dr_object_friction(self, k: Any) -> None:
        k = float(k)
        self._dr_require_cpu_sim("collision materials")
        objs = self._dr_task_objects()
        touched = self._dr_scale_materials("object_friction", objs, k)
        # Articulated task objects (cabinet, faucet): joint friction dominates
        # the interaction — scale it from originals as well.
        for obj in objs:
            if not _is_articulation(obj):
                continue
            name = getattr(obj, "name", str(id(obj)))
            for i, joint in enumerate(getattr(obj, "active_joints", []) or []):
                try:
                    orig = self._dr_original(
                        "object_friction_joint", name, i,
                        lambda j=joint: float(np.asarray(j.friction).reshape(-1)[0]),
                    )
                    joint.friction = orig * k
                    touched += 1
                except Exception:  # noqa: BLE001 — joint may not expose friction
                    continue
        if touched == 0:
            raise DRSkip("no collision shapes to re-friction")

    def _dr_table_friction(self, k: Any) -> None:
        k = float(k)
        self._dr_require_cpu_sim("collision materials")
        builder = self._dr_table_builder()
        targets = [builder.table]
        ground = getattr(builder, "ground", None) or getattr(self._dr_u, "ground", None)
        if ground is not None:
            targets.append(ground)
        if self._dr_scale_materials("table_friction", targets, k) == 0:
            raise DRSkip("table/ground have no collision shapes")

    def _dr_table_height(self, dz: Any) -> None:
        import sapien

        dz = float(dz)
        builder = self._dr_table_builder()
        table = builder.table
        name = getattr(table, "name", "table")
        orig_p, orig_q = self._dr_original(
            "table_height", name, 0,
            lambda t=table: (
                np.array(t.pose.sp.p, dtype=np.float64),
                np.array(t.pose.sp.q, dtype=np.float64),
            ),
        )
        table.set_pose(sapien.Pose(p=orig_p + np.array([0.0, 0.0, dz]), q=orig_q))

    # ── appearance axes ────────────────────────────────────────────────────

    def _dr_object_color(self, rgb: Any) -> None:
        r, g, b = (float(x) for x in rgb)
        touched = 0
        for obj in self._dr_task_objects():
            for ent in self._dr_entities(obj):
                for mat in self._dr_render_materials(ent):
                    mat.set_base_color([r, g, b, 1.0])
                    touched += 1
        if touched == 0:
            raise DRSkip("no render materials on task objects (render disabled?)")

    def _dr_lighting_intensity(self, k: Any) -> None:
        self._dr_lighting_scale(float(k), (1.0, 1.0, 1.0))

    def _dr_lighting_color(self, rgb: Any) -> None:
        self._dr_lighting_scale(1.0, tuple(float(x) for x in rgb))

    def _dr_lighting_scale(self, k: float, tint: tuple[float, float, float]) -> None:
        import sapien.render as sr

        scene = self._dr_u.scene
        if not scene.can_render():
            raise DRSkip("rendering disabled — no lights")
        tint_arr = np.asarray(tint, dtype=np.float64)

        orig_ambient = self._dr_original(
            "lighting_ambient", "scene", 0,
            lambda: np.array(scene.ambient_light, dtype=np.float64),
        )
        scene.set_ambient_light((orig_ambient * k * tint_arr).tolist())

        light_types = (
            sr.RenderPointLightComponent,
            sr.RenderDirectionalLightComponent,
            sr.RenderSpotLightComponent,
        )
        touched = 0
        for sub in scene.sub_scenes[:1]:
            for ent in sub.entities:
                for comp in ent.components:
                    if isinstance(comp, light_types):
                        orig = self._dr_original(
                            "lighting_light", ent.name, touched,
                            lambda c=comp: np.array(c.color, dtype=np.float64),
                        )
                        comp.set_color(orig * k * tint_arr)
                        touched += 1

    def _dr_camera_pose(self, jitter: Any) -> None:
        import sapien

        dx, dy, dyaw = (float(x) for x in jitter)
        sensors = getattr(self._dr_u, "_sensors", None)
        if not sensors:
            raise DRSkip("no camera sensors in this env")
        yaw_q = np.array([np.cos(dyaw / 2), 0.0, 0.0, np.sin(dyaw / 2)])
        for name, sensor in sensors.items():
            cam = getattr(sensor, "camera", None)
            if cam is None:
                continue
            orig_p, orig_q = self._dr_original(
                "camera_pose", name, 0,
                lambda c=cam: (
                    np.array(c.get_local_pose().sp.p, dtype=np.float64),
                    np.array(c.get_local_pose().sp.q, dtype=np.float64),
                ),
            )
            base = sapien.Pose(p=orig_p, q=orig_q)
            new = sapien.Pose(
                p=orig_p + np.array([dx, dy, 0.0]),
                q=(base * sapien.Pose(q=yaw_q)).q,
            )
            cam.set_local_pose(new)

    def _dr_camera_intrinsics(self, k: Any) -> None:
        k = float(k)
        sensors = getattr(self._dr_u, "_sensors", None)
        if not sensors:
            raise DRSkip("no camera sensors in this env")
        for name, sensor in sensors.items():
            cam = getattr(sensor, "camera", None)
            if cam is None or not hasattr(cam, "set_fovy"):
                continue
            orig = self._dr_original(
                "camera_intrinsics", name, 0, lambda c=cam: float(np.asarray(c.fovy).reshape(-1)[0])
            )
            cam.set_fovy(orig * k, compute_x=True)

    # ── texture axes ───────────────────────────────────────────────────────

    @staticmethod
    def _dr_make_texture_array(kind: str, rng: np.random.Generator, size: int = 64) -> np.ndarray:
        xx, yy = np.meshgrid(np.arange(size), np.arange(size))
        if kind == "checkerboard":
            tile = (((xx // 8) + (yy // 8)) % 2).astype(np.float32)
            rgb = np.stack([tile * 0.9 + 0.05] * 3, axis=-1)
        elif kind == "marble":
            base = np.sin(xx / 6.0 + 3.0 * np.sin(yy / 9.0)) * 0.5 + 0.5
            rgb = np.stack([base * 0.8 + 0.15, base * 0.75 + 0.2, base * 0.7 + 0.25], axis=-1)
        elif kind == "wood":
            rings = (np.sin(xx / 4.0) * 0.5 + 0.5) * 0.4 + 0.35
            rgb = np.stack([rings + 0.25, rings * 0.7 + 0.15, rings * 0.4 + 0.05], axis=-1)
        elif kind == "white_noise":
            rgb = rng.uniform(0.0, 1.0, size=(size, size, 3)).astype(np.float32)
        else:
            raise DRSkip(f"unknown texture kind {kind!r}")
        rgba = np.concatenate(
            [np.clip(rgb, 0, 1), np.ones((size, size, 1), dtype=np.float32)], axis=-1
        )
        return (rgba * 255).astype(np.uint8)

    def _dr_build_texture(self, kind: str):
        import sapien.render as sr

        arr = self._dr_make_texture_array(kind, self._dr_rng)
        try:
            return sr.RenderTexture2D(arr, format="R8G8B8A8Unorm", srgb=True)
        except Exception:  # noqa: BLE001 — array ctor signature varies; use file path
            import tempfile

            import imageio.v3 as iio

            f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            iio.imwrite(f.name, arr)
            return sr.RenderTexture2D(filename=f.name, srgb=True)

    def _dr_apply_texture(self, axis: str, mats: list[Any], kind: str) -> int:
        touched = 0
        for i, mat in enumerate(mats):
            orig_tex = self._dr_original(
                axis, "mat", id(mat) % (10**9) + i, lambda m=mat: m.base_color_texture)
            if kind == "nominal":
                mat.base_color_texture = orig_tex
            else:
                mat.base_color_texture = self._dr_build_texture(kind)
            touched += 1
        return touched

    def _dr_object_texture(self, kind: Any) -> None:
        kind = str(kind)
        mats: list[Any] = []
        for obj in self._dr_task_objects():
            for ent in self._dr_entities(obj):
                mats.extend(self._dr_render_materials(ent))
        if not mats:
            raise DRSkip("no render materials on task objects (render disabled?)")
        self._dr_apply_texture("object_texture", mats, kind)

    def _dr_background_texture(self, kind: Any) -> None:
        kind = str(kind)
        u = self._dr_u
        targets = []
        builder = getattr(u, "table_scene", None) or getattr(u, "scene_builder", None)
        for cand in (
            getattr(builder, "ground", None) if builder else None,
            getattr(u, "ground", None),
            getattr(u.scene, "actors", {}).get("ground"),
            getattr(builder, "table", None) if builder else None,
        ):
            if cand is not None and cand not in targets:
                targets.append(cand)
        mats: list[Any] = []
        for obj in targets:
            for ent in self._dr_entities(obj):
                mats.extend(self._dr_render_materials(ent))
        if not mats:
            raise DRSkip("no background surfaces with render materials")
        self._dr_apply_texture("background_texture", mats, kind)

    # ── observation-noise axes (post-processing, not scene mutation) ───────

    def _dr_rgb_noise(self, sigma: Any) -> None:
        self._dr_state_init()
        self._dr_obs_noise["rgb"] = float(sigma)

    def _dr_depth_noise(self, sigma_m: Any) -> None:
        self._dr_state_init()
        self._dr_obs_noise["depth"] = float(sigma_m)

    def _dr_postprocess_obs(self, obs: Any) -> Any:
        """Inject Gaussian sensor noise (called by backend step/reset)."""
        noise = getattr(self, "_dr_obs_noise", None)
        if not noise or not isinstance(obs, dict) or "sensor_data" not in obs:
            return obs
        import torch

        gen = self._dr_torch_gen
        for cam_data in obs["sensor_data"].values():
            sig_rgb = noise.get("rgb", 0.0)
            if sig_rgb > 0 and "rgb" in cam_data:
                rgb = cam_data["rgb"]
                n = torch.randn(rgb.shape, generator=gen, dtype=torch.float32)
                cam_data["rgb"] = (
                    (rgb.float() + n * sig_rgb * 255.0).clamp(0, 255).to(torch.uint8)
                )
            sig_d = noise.get("depth", 0.0)
            if sig_d > 0 and "depth" in cam_data:
                depth = cam_data["depth"]
                n = torch.randn(depth.shape, generator=gen, dtype=torch.float32)
                cam_data["depth"] = (
                    (depth.float() + n * sig_d * 1000.0).clamp(min=0).to(depth.dtype)
                )
        return obs

    # ── scene-composition axes ─────────────────────────────────────────────

    def _dr_distractor_count(self, n: Any) -> None:
        n = int(n)
        self._dr_require_cpu_sim("actor count")
        u = self._dr_u
        scene = u.scene
        # Remove previously spawned distractors (stale handles are cleared on
        # reconfigure by _dr_on_reset, so everything here is live).
        for actor in self._dr_distractors:
            try:
                scene.remove_actor(actor)
            except AttributeError:
                # mani_skill 3.0.0b22 bug: remove_actor does
                # `actor._objs[0].entity`, but builder-built actors store
                # sapien Entities directly in _objs. Remove manually.
                try:
                    obj = actor._objs[0]
                    scene.sub_scenes[0].remove_entity(getattr(obj, "entity", obj))
                    scene.actors.pop(actor.name, None)
                except Exception:  # noqa: BLE001 — already gone
                    pass
            except Exception:  # noqa: BLE001 — already gone
                pass
        self._dr_distractors.clear()
        if n == 0:
            return
        try:
            import sapien
            from mani_skill.utils.building import actors as ms_actors
        except ImportError as exc:  # pragma: no cover
            raise DRSkip(f"builder utils unavailable: {exc}")

        try:
            self._dr_table_builder()  # raises DRSkip when the env has no table
        except DRSkip:
            raise DRSkip("no table to scatter distractors on") from None
        rng = self._dr_rng
        for _ in range(n):
            half = float(rng.uniform(0.015, 0.025))
            xy = rng.uniform([-0.10, -0.35], [0.35, 0.35])
            color = list(rng.uniform(0.1, 0.9, size=3)) + [1.0]
            # Monotonic names: ManiSkill keeps name-uniqueness state that can
            # outlive our manual removal, so indices are never reused.
            self._dr_spawn_counter += 1
            actor = ms_actors.build_cube(
                scene,
                half_size=half,
                color=color,
                name=f"__dr_distractor_{self._dr_spawn_counter}",
                initial_pose=sapien.Pose(p=[float(xy[0]), float(xy[1]), half + 0.001]),
            )
            self._dr_distractors.append(actor)
        # NOTE: spawned actors are absent from the env's cached segmentation
        # id map and from get_state() — acceptable for perturbation evals.

    def _dr_object_size(self, scale: Any) -> None:
        raise DRSkip(
            "object_size requires a scene rebuild (collision geometry is "
            "bake-time; render-only scaling would desync physics)"
        )

    # ── legacy-key aliases ─────────────────────────────────────────────────

    def _dr_lighting(self, params: Any) -> None:
        if isinstance(params, dict):
            self._dr_lighting_scale(
                float(params.get("intensity", 1.0)),
                tuple(params.get("color", (1.0, 1.0, 1.0))),
            )
        else:
            self._dr_lighting_intensity(params)

    def _dr_texture(self, params: Any) -> None:
        self._dr_background_texture(params)

    def _dr_dynamics(self, params: Any) -> None:
        if not isinstance(params, dict):
            raise DRSkip("legacy 'dynamics' expects {mass_scale, friction_scale}")
        if "mass_scale" in params:
            self._dr_object_mass(params["mass_scale"])
        if "friction_scale" in params:
            self._dr_object_friction(params["friction_scale"])

    def _dr_camera_extrinsics(self, params: Any) -> None:
        self._dr_camera_pose(params)


__all__ = ["ManiSkillDRMixin"]
