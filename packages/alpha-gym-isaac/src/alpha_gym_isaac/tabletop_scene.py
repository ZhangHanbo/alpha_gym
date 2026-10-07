"""Shared Isaac tabletop geometry, materials and synchronized RTX cameras."""

import shutil
from pathlib import Path

import numpy as np

from .replay_data import sha256 as digest


class TabletopScene:
    def __init__(self, inputs: Path, manifest: dict, cache: Path) -> None:
        import omni.kit.commands
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from isaacsim.core.utils.extensions import enable_extension
        from isaacsim.sensors.camera import Camera
        from pxr import Gf, UsdGeom, UsdLux, UsdShade

        self.Gf, self.UsdGeom, self.UsdShade = Gf, UsdGeom, UsdShade
        self.rep = rep
        self.timeline = omni.timeline.get_timeline_interface()
        self.timeline.stop()
        enable_extension("isaacsim.asset.importer.urdf")
        cache = cache / manifest["panda_urdf_sha256"][:16]
        cache.mkdir(parents=True, exist_ok=True)
        panda = cache / "panda"
        shutil.copytree(inputs / "panda", panda, dirs_exist_ok=True)
        if digest(panda / "panda.urdf") != manifest["panda_urdf_sha256"]:
            raise ValueError("Panda asset hash mismatch")
        usd = cache / "panda_imported.usd"
        if not usd.is_file():
            _, config = omni.kit.commands.execute("URDFCreateImportConfig")
            config.merge_fixed_joints = False
            config.fix_base = True
            config.make_default_prim = True
            config.import_inertia_tensor = True
            config.parse_mimic = False
            config.distance_scale = 1.0
            status, result = omni.kit.commands.execute(
                "URDFParseAndImportFile",
                urdf_path=str(panda / "panda.urdf"),
                import_config=config,
                dest_path=str(usd),
            )
            if not status or not usd.is_file():
                raise RuntimeError(f"Isaac URDF import failed: {result}")
        omni.usd.get_context().new_stage()
        self.stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        root = UsdGeom.Xform.Define(self.stage, "/World").GetPrim()
        self.stage.SetDefaultPrim(root)
        self.build_robots(usd, panda, manifest)
        config = manifest["frozen_simulator_configuration"]
        workspace = manifest["episodes"][0]["scene_spec"]["workspace"]
        self.box(
            "table",
            workspace["table_center"],
            np.array(config["table_half_extents"]) * 2,
            config["table_rgba"],
        )
        self.box("ground", [0, 0, workspace["ground_z"]], [6, 6, 0.04], [0.29, 0.32, 0.35, 1])
        backdrop = self.box("studio_backdrop", [-1.25, 1.66, 0], [16, 0.05, 20], [0.19, 0.25, 0.30, 1])
        backdrop[0].GetPrim().GetAttribute("xformOp:orient").Set(
            Gf.Quatf(np.cos(0.654 / 2), Gf.Vec3f(0, 0, np.sin(0.654 / 2)))
        )
        for name, x, color in (("left", -0.67, [0.20, 0.36, 0.62]), ("right", 0.67, [0.66, 0.28, 0.18])):
            cylinder = UsdGeom.Cylinder.Define(self.stage, f"/World/{name}_pedestal")
            cylinder.CreateRadiusAttr(0.105)
            cylinder.CreateHeightAttr(0.20)
            cylinder.CreateAxisAttr("Z")
            cylinder.AddTranslateOp().Set(Gf.Vec3d(x, 0, -0.10))
            self.material(cylinder.GetPrim(), color)
        self.objects = []
        for i in range(9):
            self.objects.append(self.box(f"block_{i}", [0, 0, 0.03], [0.06] * 3, [0.5, 0.5, 0.5, 1]))
        for entity in manifest["episodes"][0]["scene_spec"]["entities"]:
            if entity["type"] == "site":
                # PyBullet's visual-only alpha pads act as flat table markings.
                # Use their source colors in an opaque material: RTX glass-like
                # transparency incorrectly composites these thin pads over cubes.
                self.box(
                    entity["name"],
                    entity["spawn"]["pose"][:3],
                    np.asarray(entity["half_size"]) * 2,
                    [*entity["color"], 1],
                )
        dome = UsdLux.DomeLight.Define(self.stage, "/World/Dome")
        dome.CreateIntensityAttr(700)
        light = UsdLux.DistantLight.Define(self.stage, "/World/Key")
        light.CreateIntensityAttr(700)
        UsdLux.ShadowAPI.Apply(light.GetPrim()).CreateShadowEnableAttr(False)
        UsdGeom.Xformable(light.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(25, -25, -20))
        self.cameras, self.annotators, self.products = {}, {}, []
        for name, size in (
            ("base_0_rgb", (384, 288)),
            ("left_wrist_0_rgb", (384, 384)),
            ("right_wrist_0_rgb", (384, 384)),
        ):
            camera = Camera(prim_path=f"/World/cameras/{name}", name=name, resolution=size)
            width, height = size
            fov = config["camera_fov_deg"] if name == "base_0_rgb" else config["wrist_camera_fov_deg"]
            focal = 0.1
            vertical = 2 * focal * np.tan(np.deg2rad(fov) / 2)
            camera.set_horizontal_aperture(vertical * width / height)
            camera.set_vertical_aperture(vertical)
            camera.set_focal_length(focal)
            pixels = height / (2 * np.tan(np.deg2rad(fov) / 2))
            camera.set_opencv_pinhole_properties(
                cx=(width - 1) / 2, cy=(height - 1) / 2, fx=pixels, fy=pixels, pinhole=[0] * 8
            )
            if name == "base_0_rgb":
                camera.set_clipping_range(0.05, 8.0)
                self.look_at(camera, np.array([0, -0.02, 2.05]), np.array([0, -0.02, 0]), np.array([0, 1, 0]))
            else:
                camera.set_clipping_range(config["wrist_camera_near_m"], config["wrist_camera_far_m"])
            self.cameras[name] = camera
            product = rep.create.render_product(camera.prim_path, size)
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach([product])
            self.annotators[name] = annotator
            self.products.append(product)
        self.mount_z = config["wrist_camera_mount_z_m"]
        # Match the released dataset's perspective-to-equidistant remap exactly.
        yy, xx = np.mgrid[:384, :288]
        radius = 288 * config["wrist_camera_circle_radius_ratio"]
        dx, dy = (xx - 143.5) / radius, (yy - 191.5) / radius
        rho = np.sqrt(dx * dx + dy * dy)
        half_fov = np.deg2rad(config["wrist_camera_fov_deg"] / 2)
        source_radius = np.tan(np.minimum(rho, 1) * half_fov) / np.tan(half_fov)
        scale = np.divide(source_radius, rho, out=np.zeros_like(rho), where=rho > 1e-12)
        self.map_x = (191.5 + dx * scale * 191.5).astype(np.float32)
        self.map_y = (191.5 + dy * scale * 191.5).astype(np.float32)
        self.wrist_mask = rho > 1
        rep.settings.set_render_rtx_realtime(antialiasing="FXAA")
        rep.orchestrator.set_capture_on_play(False)

    def material(self, prim, color):
        UsdShade, Gf = self.UsdShade, self.Gf
        from pxr import Sdf

        path = str(prim.GetPath()) + "/VisualMaterial"
        mat = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*self.linear_color(color))
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.65)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(
            float(color[3]) if len(color) == 4 else 1.0
        )
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
        return shader

    @staticmethod
    def linear_color(color):
        """Interpret the original renderer's RGB palette as display (sRGB) colors."""
        values = np.asarray(color[:3], dtype=float)
        return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4).tolist()

    def box(self, name, position, scale, color):
        cube = self.UsdGeom.Cube.Define(self.stage, f"/World/{name}")
        cube.CreateSizeAttr(1)
        translate = cube.AddTranslateOp()
        translate.Set(self.Gf.Vec3d(*map(float, position)))
        orient = cube.AddOrientOp()
        orient.Set(self.Gf.Quatf(1))
        scaling = cube.AddScaleOp()
        scaling.Set(self.Gf.Vec3f(*map(float, scale)))
        shader = self.material(cube.GetPrim(), color)
        return cube, translate, orient, scaling, shader

    def look_at(self, camera, eye, target, up):
        Gf = self.Gf
        rotation = (
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)), Gf.Vec3d(*map(float, up)))
            .GetInverse()
            .ExtractRotationQuat()
        )
        camera.set_world_pose(
            position=eye,
            orientation=np.r_[rotation.GetReal(), np.array(rotation.GetImaginary())],
            camera_axes="usd",
        )

    def episode(self, record):
        for entity in record["scene_spec"]["entities"]:
            if entity["type"] != "box":
                continue
            i = int(entity["name"].split("_")[-1])
            box = self.objects[i]
            box[3].Set(self.Gf.Vec3f(*([float(entity["half_size"]) * 2] * 3)))
            box[4].GetInput("diffuseColor").Set(self.Gf.Vec3f(*self.linear_color(entity["color"])))

    def capture(self, *, validate=True):
        import cv2

        before = self.timeline.get_current_time()
        self.rep.orchestrator.step(rt_subframes=1, pause_timeline=True, delta_time=0.0, wait_for_render=True)
        if self.timeline.get_current_time() != before:
            raise RuntimeError("recorded-state rendering advanced simulation time")
        images = {name: np.asarray(ann.get_data())[..., :3].copy() for name, ann in self.annotators.items()}
        for name in ("left_wrist_0_rgb", "right_wrist_0_rgb"):
            images[name] = cv2.remap(images[name], self.map_x, self.map_y, interpolation=cv2.INTER_LINEAR)
            images[name][self.wrist_mask] = 0
        if validate and (images["base_0_rgb"].shape != (288, 384, 3) or np.std(images["base_0_rgb"]) < 1):
            raise RuntimeError(
                f"invalid/blank overview frame: shape={images['base_0_rgb'].shape}, "
                f"std={np.std(images['base_0_rgb'])}"
            )
        return images

    def build_robots(self, usd, panda, manifest):
        raise NotImplementedError("select a physical or recorded-state scene")
