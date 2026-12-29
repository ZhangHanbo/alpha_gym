"""Seeded LIBERO tabletop curriculum. The scene and clock are separate from the native benchmark."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..harness.adapters.service_order import BOWLS, CHECKPOINTS, FINISH, ORDER, route
from .handoffs import Handoffs

REFERENCE = "libero_classic/libero_goal/8@service"
VERSION = "three_place_service/v1"
# Order of the supply row is measured from the robot base. Gaps allow
# independent vertical rim grasps with the fingers fully open.
_SUPPLY = {"first": (-0.285, -0.254), "second": (-0.11, -0.254), "third": (0.05, -0.254)}
_PLATE = (0.032, 0.237)
_STATIONS = {
    "red": (-0.2, -0.085, "1 0 0"),
    "green": (0.0, -0.085, "0 1 0"),
    "blue": (0.0, 0.085, "0 0 1"),
    "yellow": (-0.2, 0.085, "1 1 0"),
    "cyan": (-0.285, 0.254, "0 1 1"),
    "violet": (-0.129, 0.254, "1 0 1"),
}


def recipe(base):
    roles = {key: "movable" for key in BOWLS}
    roles.update({key: "support" for key in (*CHECKPOINTS, *FINISH)})
    return dict(
        base,
        id=REFERENCE,
        family="service",
        origin="generated",
        pilot_index=None,
        instruction=ORDER,
        scene_template=VERSION,
        verifier=VERSION,
        horizon=3300,
        roles=roles,
        initial=["!native", *(f"!on({b},{s})" for b, _, s in route())],
        constraints=["safe", *(f"intact({b})" for b in BOWLS)],
        goal=["native", *(f"on({b},{s})" for b, s in zip(BOWLS, FINISH, strict=True))],
        process=[f"on({b},{s})" for b, _, s in route()],
        scene_sha256=sha256(scene()).hexdigest(),
    )


def scene() -> bytes:
    """Only the terminal plate is scored by native LIBERO. All intermediate effects are additional."""

    def zone(name, x, y, h, rgb=None):
        color = rgb + " 1" if rgb else "0 0 0 0"
        return (
            f"({name} (:target main_table) (:ranges (({x - h} {y - h} {x + h} {y + h}))) (:rgba ({color})))"
        )

    regions = [zone(name, x, y, 0.009) for name, (x, y) in {**_SUPPLY, "plate": _PLATE}.items()]
    regions.extend(zone(name, x, y, 0.048, rgb) for name, (x, y, rgb) in _STATIONS.items())
    return f"""(define (problem LIBERO_Tabletop_Manipulation)
 (:domain robosuite)
 (:language Set three places)
 (:regions {" ".join(regions)})
 (:fixtures main_table - table)
 (:objects akita_black_bowl_1 akita_black_bowl_2 akita_black_bowl_3 - akita_black_bowl plate_1 - plate)
 (:obj_of_interest akita_black_bowl_1 akita_black_bowl_2 akita_black_bowl_3 plate_1)
 (:init (On akita_black_bowl_1 main_table_first) (On akita_black_bowl_2 main_table_second)
        (On akita_black_bowl_3 main_table_third) (On plate_1 main_table_plate))
 (:goal (And (On akita_black_bowl_3 plate_1)))
)""".encode("ascii")


class Service(Handoffs):
    """Verify a real lift, release and physical support for each ordered handoff."""

    def reset(self, **kwargs):
        case = self.env.case
        if (
            case.env_id != "libero_classic"
            or case.task_id != "libero_goal/8"
            or case.protocol_id
            or case.instance is not None
            or case.options.get("init_mode") != "seeded"
        ):
            raise ValueError("Service requires seeded Classic training")
        backend = self.env._backend
        source = backend.bddl
        if sha256(Path(source).read_bytes()).hexdigest() != backend.identity["bddl_sha256"]:
            raise ValueError("Parent scene changed")
        self._begin()
        data = scene()
        with TemporaryDirectory(prefix="alpha-service-") as tmp:
            path = Path(tmp) / "service.bddl"
            path.write_bytes(data)
            backend.bddl = path
            # The extended horizon is selected before constructing the generated scene.
            backend.horizon = self.task["horizon"]
            try:
                raw, info = self.env.reset(**kwargs)
            finally:
                backend.bddl = source
        sim = backend.native.sim
        self.model, self.data = sim.model._model, sim.data._data
        self.table = self.model.body("table").id
        self.plate = self.model.body("plate_1_main").id
        self.bodies = {b: self.model.body(f"akita_black_bowl_{i}_main").id for i, b in enumerate(BOWLS, 1)}
        self.fingers = {i for i in range(self.model.nbody) if self.model.body(i).name.startswith("gripper0_")}
        self.centres = {
            s: self.data.site_xpos[self.model.site("main_table_" + s).id].copy() for s in _STATIONS
        }
        self.floor = {b: float(self.data.xpos[idx, 2]) for b, idx in self.bodies.items()}
        if any(
            np.linalg.norm(self.data.xpos[idx, :2] - _SUPPLY[b]) > 0.032 for b, idx in self.bodies.items()
        ):
            raise ValueError("Invalid service supply placement")
        info = {
            **info,
            "identity": {
                **info["identity"],
                "training_scene": {
                    "template": VERSION,
                    "bddl_sha256": sha256(data).hexdigest(),
                    "horizon": backend.horizon,
                },
            },
        }
        checked = self._check(info)
        if not (self.verifier.valid and self.verifier.safe):
            raise ValueError("Invalid service initialization")
        return self._project(raw), checked
