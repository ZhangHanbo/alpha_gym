"""Dual-Panda CPU PhysX runtime; independent of data playback and video writers."""

import numpy as np
from scipy.spatial.transform import Rotation

from .cartesian_controller import PandaKinematics
from .tabletop_scene import TabletopScene


class PhysxScene(TabletopScene):
    def build_robots(self, usd, panda, manifest):
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

        self.robot_paths, self.link_paths, self.kinematics = {}, {}, []
        for spec in manifest["episodes"][0]["scene_spec"]["robots"]:
            name, base = spec["name"], spec["base_pose"]
            path = f"/World/{name}"
            robot = self.stage.DefinePrim(path, "Xform")
            robot.GetReferences().AddReference(str(usd))
            xform = UsdGeom.Xformable(robot)
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(Gf.Vec3d(*base[:3]))
            xform.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
                Gf.Quatd(base[3], Gf.Vec3d(*base[4:]))
            )
            roots = []
            for prim in Usd.PrimRange(robot):
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                    roots.append(str(prim.GetPath()))
                    api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
                    api.CreateEnabledSelfCollisionsAttr(True)
                    api.CreateSolverPositionIterationCountAttr(150)
                    api.CreateSolverVelocityIterationCountAttr(8)
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    self.link_paths[f"{name}__{prim.GetName()}"] = str(prim.GetPath())
                    api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                    api.CreateLinearDampingAttr(0.0)
                    api.CreateAngularDampingAttr(0.0)
                if prim.IsA(UsdPhysics.FixedJoint):
                    joint = UsdPhysics.FixedJoint(prim)
                    if not joint.GetBody0Rel().GetTargets():
                        joint.CreateLocalPos0Attr(Gf.Vec3f(*base[:3]))
                        joint.CreateLocalRot0Attr(Gf.Quatf(base[3], Gf.Vec3f(*base[4:])))
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                    api.CreateContactOffsetAttr(0.001)
                    api.CreateRestOffsetAttr(0.0)
            if len(roots) != 1:
                raise RuntimeError(f"expected one articulation root, got {roots}")
            self.robot_paths[name] = roots[0]
            self.kinematics.append(PandaKinematics(panda / "panda.urdf", base))

    def setup_physics(self, record, data):
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim, SingleArticulation, SingleRigidPrim
        from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

        self.episode(record)
        self.world = World(
            physics_dt=1 / 240, rendering_dt=1 / 20, stage_units_in_meters=1.0, backend="numpy", device="cpu"
        )
        physics = self.world.get_physics_context()
        physics.enable_gpu_dynamics(False)
        physics.set_broadphase_type("MBP")
        physics.set_solver_type("TGS")
        assert physics.device == "cpu" and not physics.use_gpu_sim
        self.world.get_physics_context().set_gravity(-9.81)

        def material(path, friction):
            mat = UsdShade.Material.Define(self.stage, path)
            api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            api.CreateStaticFrictionAttr(friction)
            api.CreateDynamicFrictionAttr(friction)
            api.CreateRestitutionAttr(0.0)
            physx = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
            physx.CreateFrictionCombineModeAttr("multiply")
            return mat

        def bind(prim, mat):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")

        table_mat = material("/World/PhysicsMaterials/table", 0.9)
        object_mat = material("/World/PhysicsMaterials/objects", 1.2)
        finger_mat = material("/World/PhysicsMaterials/fingers", 2.0)
        for name in ("table", "ground"):
            prim = self.stage.GetPrimAtPath(f"/World/{name}")
            UsdPhysics.CollisionAPI.Apply(prim)
            bind(prim, table_mat)
        for name in ("left", "right"):
            for key in ("panda_leftfinger", "panda_rightfinger"):
                for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self.link_paths[f"{name}__{key}"])):
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        bind(prim, finger_mat)
        self.bodies = []
        entities = [e for e in record["scene_spec"]["entities"] if e["type"] == "box"]
        for entity in entities:
            prim = self.stage.GetPrimAtPath(f"/World/{entity['name']}")
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(entity["mass"]))
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            api.CreateLinearDampingAttr(float(entity["linear_damping"]))
            api.CreateAngularDampingAttr(float(entity["angular_damping"]))
            api.CreateSolverPositionIterationCountAttr(150)
            api.CreateSolverVelocityIterationCountAttr(8)
            collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            collision.CreateContactOffsetAttr(0.001)
            collision.CreateRestOffsetAttr(0.0)
            bind(prim, object_mat)
            self.bodies.append(
                self.world.scene.add(SingleRigidPrim(prim_path=str(prim.GetPath()), name=entity["name"]))
            )
        self.robots = [
            self.world.scene.add(SingleArticulation(prim_path=self.robot_paths[name], name=name))
            for name in ("left", "right")
        ]
        self.contact_view = self.world.scene.add(
            RigidPrim(
                prim_paths_expr="/World/block_*",
                name="block_contacts",
                track_contact_forces=True,
                reset_xform_properties=False,
            )
        )
        self.world.reset()
        self.indices = []
        for arm, robot in enumerate(self.robots):
            indices = [robot.get_dof_index(f"panda_joint{i}") for i in range(1, 8)]
            indices += [robot.get_dof_index(f"panda_finger_joint{i}") for i in (1, 2)]
            self.indices.append(np.asarray(indices))
            gains = np.zeros(robot.num_dof)
            damping = gains.copy()
            forces = gains.copy()
            gains[indices] = [1000000.0] * 7 + [100000.0] * 2
            damping[indices] = [3000.0] * 7 + [100.0] * 2
            forces[indices] = np.r_[self.kinematics[arm].effort, [20.0, 20.0]]
            robot.get_articulation_controller().set_gains(kps=gains, kds=damping)
            robot._articulation_view.set_max_efforts(forces[None, :])
            robot.set_joint_positions(
                np.r_[data["arm_qpos"][0, arm], [data["gripper_width_m"][0, arm] / 2] * 2],
                joint_indices=self.indices[arm],
            )
            robot.set_joint_velocities(
                np.r_[data["arm_qvel"][0, arm], [0.0, 0.0]], joint_indices=self.indices[arm]
            )
        for i, body in enumerate(self.bodies):
            pose = data["object_pose_wxyz"][0, i]
            body.set_world_pose(pose[:3], pose[3:])
            body.set_linear_velocity(data["object_velocity"][0, i, :3])
            body.set_angular_velocity(data["object_velocity"][0, i, 3:])
        self.links = {}
        for name in ("left", "right"):
            for link in ("panda_hand", "panda_grasptarget"):
                key = f"{name}__{link}"
                body = SingleRigidPrim(self.link_paths[key], name=key)
                body.initialize()
                self.links[key] = body
        self.initial_step = self.world.current_time_step_index
        self.initial_time = self.world.current_time
        self.initial_state_writes = 1
        initial = self.snapshot()
        for arm in range(2):
            expected, _ = self.kinematics[arm].forward(initial["arm_qpos"][arm])
            if np.linalg.norm(expected[:3, 3] - initial["ee_pose_wxyz"][arm, :3]) > 1e-4:
                raise RuntimeError("PhysX articulation differs from original URDF kinematics")
        # Save the actual physics configuration, including imported collision shapes.
        return {
            "device": physics.device,
            "gpu_dynamics": physics.use_gpu_sim,
            "solver": "TGS",
            "physics_hz": 240,
            "control_hz": 20,
            "position_iterations": 150,
            "velocity_iterations": 8,
            "robot_paths": self.robot_paths,
            "joint_names": [r.dof_names for r in self.robots],
            "arm_stiffness": 1000000.0,
            "arm_damping": 3000.0,
            "finger_force_n": 20.0,
            "finger_stiffness": 100000.0,
            "finger_damping": 100.0,
            "self_collision": True,
            "contact_offset_m": 0.001,
            "object_attachment_constraints": 0,
            "initial_state_writes": 1,
        }

    def snapshot(self):
        poses = [np.concatenate(body.get_world_pose()) for body in self.bodies]
        joints = [robot.get_joint_positions()[indices] for robot, indices in zip(self.robots, self.indices)]
        velocities = [
            robot.get_joint_velocities()[indices] for robot, indices in zip(self.robots, self.indices)
        ]
        return {
            "arm_qpos": np.asarray(joints)[:, :7],
            "arm_qvel": np.asarray(velocities)[:, :7],
            "gripper_width_m": np.asarray(joints)[:, 7:].sum(axis=1),
            "ee_pose_wxyz": np.asarray(
                [
                    np.concatenate(self.links[f"{name}__panda_grasptarget"].get_world_pose())
                    for name in ("left", "right")
                ]
            ),
            "object_pose_wxyz": np.asarray(poses),
            "object_velocity": np.asarray(
                [np.r_[b.get_linear_velocity(), b.get_angular_velocity()] for b in self.bodies]
            ),
            "object_net_contact_force": np.asarray(self.contact_view.get_net_contact_forces(dt=1 / 240)),
            "physics_step": self.world.current_time_step_index - self.initial_step,
            "simulation_time": self.world.current_time - self.initial_time,
        }

    def execute(self, action):
        before = self.snapshot()
        targets, reports = [], []
        for arm in range(2):
            target, report = self.kinematics[arm].delta_target(
                before["arm_qpos"][arm], action[arm * 7 : arm * 7 + 7]
            )
            targets.append(target)
            reports.append(report)
        return self._drive_targets(before, targets, reports, action[[6, 13]])

    def execute_joint_targets(self, targets, widths):
        """Track explicit joint reference commands through drives, never state setters."""
        before = self.snapshot()
        targets = np.asarray(targets, dtype=float).copy()
        widths = np.asarray(widths, dtype=float)
        if targets.shape != (2, 7) or widths.shape != (2,) or not np.isfinite(targets).all():
            raise ValueError("expected finite (2, 7) joint targets and (2,) widths")
        if not np.isfinite(widths).all() or np.any(widths < 0) or np.any(widths > 0.080001):
            raise ValueError("widths must be finite and in [0, .08]")
        reports = []
        for arm, model in enumerate(self.kinematics):
            valid = bool(
                np.all(targets[arm] >= model.lower - 0.001) and np.all(targets[arm] <= model.upper + 0.001)
            )
            reports.append({"valid": valid, "mode": "joint_reference"})
            cap = 0.82 * model.velocity / 20
            targets[arm] = before["arm_qpos"][arm] + np.clip(
                targets[arm] - before["arm_qpos"][arm], -cap, cap
            )
        return self._drive_targets(before, targets, reports, widths)

    def _drive_targets(self, before, targets, reports, widths):
        from isaacsim.core.utils.types import ArticulationAction

        # One atomic dual-arm command; failed validation holds both arms/fingers.
        valid = all(report["valid"] for report in reports)
        if not valid:
            targets = before["arm_qpos"]
        widths = np.clip(widths, 0.0, 0.08) if valid else before["gripper_width_m"]
        self.timeline.play()
        self.timeline.commit()
        for step in range(1, 13):
            fraction = step / 12
            for arm, robot in enumerate(self.robots):
                q = before["arm_qpos"][arm] + fraction * (targets[arm] - before["arm_qpos"][arm])
                width = before["gripper_width_m"][arm] + fraction * (
                    widths[arm] - before["gripper_width_m"][arm]
                )
                robot.apply_action(
                    ArticulationAction(
                        joint_positions=np.r_[q, [width / 2] * 2], joint_indices=self.indices[arm]
                    )
                )
            self.world.step(render=False, update_fabric=True)
        after = self.snapshot()
        if after["physics_step"] != before["physics_step"] + 12:
            raise RuntimeError(
                f"incorrect physics substep count: {before['physics_step']} -> {after['physics_step']}"
            )
        if not all(np.isfinite(v).all() for v in after.values()):
            raise RuntimeError("nonfinite PhysX state")
        return after, reports, np.asarray(targets)

    def capture(self, *, validate=True):
        for name in ("left", "right"):
            position, orientation = self.links[f"{name}__panda_hand"].get_world_pose()
            rotation = Rotation.from_quat(orientation[[1, 2, 3, 0]]).as_matrix()
            eye = position + self.mount_z * rotation[:, 2]
            self.look_at(self.cameras[f"{name}_wrist_0_rgb"], eye, eye + rotation[:, 2], rotation[:, 1])
        from omni.physx import get_physx_interface

        # Publish the actual PhysX buffers to USD, including the initial state.
        get_physx_interface().update_transformations(False, True, True, False)
        before = self.world.current_time_step_index, self.world.current_time
        self.timeline.pause()
        images = super().capture(validate=validate)
        if before != (self.world.current_time_step_index, self.world.current_time):
            raise RuntimeError("rendering advanced physics")
        return images

    def audit_render_transforms(self):
        """Independently compare rendered USD transforms with measured PhysX poses."""
        from pxr import Usd

        errors = []
        for body in [*self.bodies, *self.links.values()]:
            actual_position, _ = body.get_world_pose()
            transform = self.UsdGeom.Xformable(self.stage.GetPrimAtPath(body.prim_path))
            rendered = transform.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
            errors.append(float(np.linalg.norm(np.asarray(rendered) - actual_position)))
        maximum = max(errors)
        if maximum > 1e-5:
            raise RuntimeError(f"rendered and simulated poses differ by {maximum} m")
        return maximum
