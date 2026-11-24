"""Kinematic recorded-state visualization; never used as a physics base class."""

import xml.etree.ElementTree as ET

import numpy as np

from .tabletop_scene import TabletopScene


class ReplayRenderer(TabletopScene):
    def build_robots(self, usd, panda, manifest):
        """Build explicitly kinematic links for recorded-state visualization."""
        from pxr import Usd, UsdGeom, UsdPhysics

        self.link_ops = {}
        for name in ("left", "right"):
            robot = self.stage.DefinePrim(f"/World/{name}", "Xform")
            robot.GetReferences().AddReference(str(usd))
            for prim in Usd.PrimRange(robot):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                if prim.IsA(UsdPhysics.Joint):
                    UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
            link_names = ET.parse(panda / "panda.urdf").getroot().findall("link")
            for node in link_names:
                link = node.attrib["name"]
                matches = [p for p in Usd.PrimRange(robot) if p.GetName() == link]
                if len(matches) != 1:
                    raise RuntimeError(f"expected one imported link {name}/{link}: {matches}")
                xform = UsdGeom.Xformable(matches[0])
                xform.ClearXformOpOrder()
                xform.SetResetXformStack(True)
                self.link_ops[f"{name}__{link}"] = xform.AddTransformOp()

    def restore(self, links, objects, frame):
        for key, operation in self.link_ops.items():
            operation.Set(self.Gf.Matrix4d(links[key][frame].T.tolist()))
        for box, pose in zip(self.objects, objects[frame], strict=True):
            box[1].Set(self.Gf.Vec3d(*map(float, pose[:3])))
            box[2].Set(self.Gf.Quatf(float(pose[3]), self.Gf.Vec3f(*map(float, pose[4:]))))
        for name in ("left", "right"):
            hand = links[f"{name}__panda_hand"][frame]
            eye = hand[:3, 3] + self.mount_z * hand[:3, 2]
            self.look_at(self.cameras[f"{name}_wrist_0_rgb"], eye, eye + hand[:3, 2], hand[:3, 1])

    def audit_poses(self, links, objects, frame):
        """Read composed USD world transforms back, independently of the setters."""
        from pxr import Usd

        errors = []
        for key, operation in self.link_ops.items():
            actual = np.asarray(
                self.UsdGeom.Xformable(operation.GetAttr().GetPrim()).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
            ).T
            errors.append(float(np.max(np.abs(actual - links[key][frame]))))
        for box, pose in zip(self.objects, objects[frame], strict=True):
            actual = self.UsdGeom.Xformable(box[0]).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            errors.append(float(np.max(np.abs(np.asarray(actual.ExtractTranslation()) - pose[:3]))))
        maximum = max(errors)
        if maximum > 1e-6:
            raise RuntimeError(f"USD pose replay error at frame {frame}: {maximum}")
        return maximum
