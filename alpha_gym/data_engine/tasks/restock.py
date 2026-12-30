"""RoboCasa training extension adding a fixed packing jig to a pretraining kitchen."""

from __future__ import annotations

from xml.etree.ElementTree import XML, SubElement, tostring

import numpy as np

from ..harness.adapters.restock_order import BINS, ITEMS, ORDER, STATIONS, route
from ..util import digest
from .handoffs import Handoffs

REFERENCE = "robocasa365/CloseDrawer@restock"
VERSION = "spice_restock/v1"
# A free-standing table in the aisle. Leave space in front of the cabinets,
# even when the surface adjoining the requested drawer is a tall cupboard.
ANCHOR = (0.350, 0.070, 0.977)
STANDOFF = (-0.35, 0.085, 0.0)
BOARD_HALF_SIZE = (0.17, 0.229, 0.012)
WALL_MARGIN = 0.018
BOARD_ADJUSTMENT = 0.012
MAX_OFFSET = 0.078
# Nominal fixture boxes can exclude projecting handles. Include finger
# clearance, then keep the board in the same position relative to the arm.
HANDLE_MARGIN = 0.084
APPLIANCE_LIMIT = 0.19
# Keep the randomized base clear of projecting handles behind it. Limit
# forward travel of the stand independently to avoid the island toe kick.
REAR_CLEARANCE = 0.55
BASE_HEIGHT = 0.85
STAND_ADVANCE_LIMIT = 0.08
PENETRATION_LIMIT = 1e-5
DRAWER_APPROACH = 0.09
# Nominal front and lateral clearances used by native drawer placement.
DRAWER_OFFSETS = (0.30, 0.20)

COLORS = {
    "red": (1, 0.0, 0.0),
    "green": (0.0, 1, 0.0),
    "blue": (0.0, 0.0, 1),
    "yellow": (1, 1, 0),
    "cyan": (0, 1, 1),
    "purple": (1, 0, 1),
    "white": (1, 1, 1),
}
SLOTS = {
    "red": (-0.112, -0.055),
    "green": (0, -0.055),
    "blue": (0.112, -0.055),
    "yellow": (0.112, 0.055),
    "cyan": (0, 0.055),
    "purple": (-0.112, 0.055),
    "near": (-0.112, 0.17),
    "middle": (0.0, 0.17),
    "far": (0.112, 0.17),
}
SUPPLY = [(-0.112, -0.17), (0.0, -0.17), (0.112, -0.17)]


class TrainingLayoutError(ValueError):
    """The selected physical scene cannot host the requested training procedure."""


def fmt(a):
    return " ".join(f"{v:.8f}" for v in a)


def _room_offset(tree, center, rotation):
    """Reserve the board and working volume before adding a single free body.

    Native room walls are static boxes directly under worldbody. Project their
    half extents into the packing table axes. The wall can be in front of the
    base even when the drawer is clear, for instance at an inside corner.
    """
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    dx, dy, dz = BOARD_HALF_SIZE
    offset = 0.0
    for body in tree.findall("body"):
        if not body.get("name", "").startswith("wall_"):
            continue
        origin = np.fromstring(body.get("pos", "0 0 0"), sep=" ")
        frame = Rotation.from_quat(np.roll(np.fromstring(body.get("quat", "1 0 0 0"), sep=" "), -1))
        for geom in body.findall("geom"):
            if geom.get("type") != "box" or geom.get("contype") == "0":
                continue
            point = origin + frame.apply(np.fromstring(geom.get("pos", "0 0 0"), sep=" "))
            local = np.fromstring(geom.get("quat", "1 0 0 0"), sep=" ")
            axes = rotation.inv() * frame * Rotation.from_quat(np.roll(local, -1))
            a, b, c = np.abs(axes.as_matrix()) @ np.fromstring(geom.get("size", ""), sep=" ")
            x, y, z = rotation.inv().apply(point - center)
            if abs(y) > dy + b + WALL_MARGIN or z + c < -2 * dz or z - c > 0.21 or x + a < -dx:
                continue
            offset = max(offset, dx + WALL_MARGIN - (x - a))
    if offset > MAX_OFFSET:
        raise TrainingLayoutError("Packing surface cannot clear the wall within the arm workspace")
    return offset


def _bounds(fixture, center, rotation):
    corners = np.asarray(fixture.get_bbox_points(), dtype=float)
    if corners.shape != (8, 3) or not np.isfinite(corners).all():
        raise ValueError("Invalid appliance bounds")
    local = rotation.inv().apply(corners - center)
    return local.min(0), local.max(0)


def _base_advance(fixtures, anchor, rotation):
    """Compensate for a fridge to the rear before the native base is randomized."""
    advance = 0.0
    for name, fixture in fixtures.items():
        if not name.startswith("fridge") or "_housing_" in name:
            continue
        (_, left, bottom), (rear, right, top) = _bounds(fixture, anchor, rotation)
        # The native sampler can still choose a clear lateral position next to a
        # side wall. Only shift for an appliance directly across the rear axis.
        if left > 0 or right < 0 or top <= 0 or bottom >= BASE_HEIGHT:
            continue
        if rear < 0:
            advance = max(advance, REAR_CLEARANCE + float(rear))
    if advance > APPLIANCE_LIMIT:
        raise TrainingLayoutError("No rear appliance clearance within the arm workspace")
    return advance


def _appliance_offset(fixtures, center, rotation):
    """Reserve room for a refrigerator or microwave before compiling the packing jig."""
    dx, dy, dz = BOARD_HALF_SIZE
    offset = 0.0
    for name, fixture in fixtures.items():
        if not name.startswith(("fridge", "microwave")) or "_housing_" in name:
            continue
        (front, left, bottom), (back, right, top) = _bounds(fixture, center, rotation)
        if left > dy + WALL_MARGIN or right < -dy - WALL_MARGIN or top < -2 * dz or bottom > 0.21:
            continue
        if back >= -dx:
            offset = max(offset, dx + HANDLE_MARGIN - float(front))
    if offset > APPLIANCE_LIMIT:
        raise TrainingLayoutError("Packing surface cannot clear the appliance within the arm workspace")
    return offset


def _check_stand(model, data, table, jars):
    """Check static pairs as well. MuJoCo can suppress contacts between welded bodies."""
    from importlib import import_module

    mj = import_module("mujoco")
    frames = data.geom_xmat.reshape(-1, 3, 3)
    bounds = np.asarray(model.geom_aabb)
    centers = data.geom_xpos + np.einsum("ijk,ik->ij", frames, bounds[:, :3])
    radii = np.einsum("ijk,ik->ij", np.abs(frames), bounds[:, 3:])
    external = ~np.isin(model.geom_bodyid, [table, *jars])
    for name in ("service_post", "service_surface"):
        g = model.geom(name).id
        overlap = np.all(np.abs(centers[g] - centers) <= radii[g] + radii, axis=1)
        mask = (model.geom_contype[g] & model.geom_conaffinity) | (
            model.geom_conaffinity[g] & model.geom_contype
        )
        for other in np.flatnonzero(external & overlap & (mask != 0)):
            distance = mj.mj_geomDistance(model, data, g, int(other), 0.02, None)
            if not np.isfinite(distance):
                raise ValueError("Non-finite fixture separation")
            if distance < -PENETRATION_LIMIT:
                body = model.body(int(model.geom_bodyid[other])).name or "world"
                raise TrainingLayoutError(f"Packing {name} intersects {body} by {-distance:.6f} m")


def _drawer_goal(drawer, slide):
    # The upstream door fraction uses the depth of the fixture. The slide
    # joint's full range is longer and would leave the last part unchecked.
    span = 0.55 * float(drawer.size[1])
    goal = -0.05 * span
    if not np.isfinite(span) or span <= 0 or not slide.range[0] <= goal <= slide.range[1]:
        raise ValueError("Invalid native drawer travel")
    return goal


def _check_drawer_travel(model, data, drawer):
    """Reject a native drawer blocked by a rigid room wall before a long rollout.

    Only a clash on the required one-dimensional travel is conclusive. The
    scratch state does not change the live drawer or authorize any success.
    Movable clutter and all other contacts remain the rollout's responsibility.
    """
    from importlib import import_module

    mj = import_module("mujoco")
    slide = model.joint(drawer.name + "_slidejoint")
    index = int(slide.qposadr[0])
    goal = _drawer_goal(drawer, slide)
    initial = data.qpos[index]
    scratch = mj.MjData(model)
    scratch.qpos[:] = data.qpos
    names = [model.body(i).name for i in model.geom_bodyid]
    moving = {int(model.jnt_bodyid[slide.id])}
    for body, parent in enumerate(model.body_parentid):
        if parent in moving:
            moving.add(body)
    for value in np.linspace(initial, goal, 17)[1:]:
        scratch.qpos[index] = value
        mj.mj_fwdPosition(model, scratch)
        for contact in scratch.contact[: scratch.ncon]:
            # A narrow corner can lock the drawer with less than 0.5 mm
            # overlap. Count rigid intersections exceeding 10 micrometres.
            if contact.dist >= -PENETRATION_LIMIT:
                continue
            a, b = contact.geom
            if model.geom_bodyid[b] in moving:
                a, b = b, a
            if model.geom_bodyid[a] in moving and names[b].startswith("wall_"):
                raise TrainingLayoutError(
                    f"Native drawer blocked by {names[b]} at {abs(value - initial):.3f} m of travel"
                )


def _face_drawer(tree, k, side):
    """Resolve an island's ambiguous nearest edge before compiling the scene.

    RoboCasa parks the base away from the room and applies the inverse
    anchor heading to its mobile joints. The parked frame and the reset
    anchor must turn together. Leave aligned kitchens byte-for-byte alone.
    """
    from scipy.spatial.transform import Rotation

    drawer = k.drawer
    yaw = float(drawer.rot + np.pi / 2)
    delta = yaw - float(k.init_robot_base_ori_anchor[2])
    if not np.isfinite(delta):
        raise TrainingLayoutError("Invalid drawer heading")
    if np.cos(delta) > 1 - 1e-6:
        return
    base = tree.find("./body[@name='robot0_base']")
    if base is None or base.find(".//joint[@name='mobilebase0_joint_mobile_forward']") is None:
        raise TrainingLayoutError("Missing mobile base frame for drawer alignment")
    front, lateral = DRAWER_OFFSETS
    offset = [drawer.depth / 2 + front, -side * (drawer.width / 2 + lateral), 0]
    position = drawer.pos - Rotation.from_euler("z", yaw).apply(offset)
    position[2] = k.init_robot_base_pos_anchor[2]
    if not np.isfinite(position).all() or k.check_fxtr_contact(position) or k._point_outside_scene(position):
        raise TrainingLayoutError("No clear approach facing the drawer")
    parked = Rotation.from_quat(np.roll(np.fromstring(base.get("quat", "1 0 0 0"), sep=" "), -1))
    base.set("quat", fmt(np.roll((Rotation.from_euler("z", delta) * parked).as_quat(), 1)))
    k.init_robot_base_pos_anchor = position
    k.init_robot_base_ori_anchor = np.array([0.0, 0.0, yaw])


def _augment(xml, k):
    from scipy.spatial.transform import Rotation

    world = XML(xml)
    tree = world.find("worldbody")
    if tree is None or tree.find(".//body[@name='service_board']") is not None:
        raise ValueError("Missing world or duplicate training fixture")
    s = 1 if k.drawer_side == "right" else -1
    _face_drawer(tree, k, s)
    r = Rotation.from_euler("z", float(k.init_robot_base_ori_anchor[2]))
    # This processor runs on each fresh hard reset, after native _place_robot
    # chooses a side but before native pose randomization and contact checks.
    k.init_robot_base_pos_anchor = k.init_robot_base_pos_anchor + r.apply(np.array(STANDOFF) * [1, -s, 1])
    advance = _base_advance(k.fixtures, k.init_robot_base_pos_anchor, r)
    k.init_robot_base_pos_anchor += r.apply([advance, 0, 0])
    pos = k.init_robot_base_pos_anchor + r.apply(np.array(ANCHOR) * [1, s, 1])
    pos -= r.apply([max(0, advance - STAND_ADVANCE_LIMIT), 0, 0])
    appliance = _appliance_offset(k.fixtures, pos, r)
    offset = max(_room_offset(tree, pos, r), appliance)
    pos -= r.apply([offset, 0, 0])
    if appliance > MAX_OFFSET:
        # Keep the post clear of the base and approach the drawer laterally.
        # No robot or object is teleported after native initialization.
        k.init_robot_base_pos_anchor -= r.apply([offset, s * DRAWER_APPROACH, 0])
    else:
        k.init_robot_base_pos_anchor -= r.apply([max(0, offset - BOARD_ADJUSTMENT), 0, 0])

    def world_point(x, y, z):
        return fmt(pos + r.apply([x, y, z]))

    rot = fmt(np.roll(r.as_quat(), 1))
    board = SubElement(tree, "body", name="service_board", pos=fmt(pos), quat=rot)
    post_height = float(pos[2]) - 0.024
    SubElement(
        board,
        "geom",
        name="service_post",
        type="cylinder",
        group="1",
        size=fmt([0.035, post_height / 2]),
        pos=fmt([0.11, 0, -0.024 - post_height / 2]),
        rgba="0.23 0.25 0.27 1",
    )
    SubElement(
        board,
        "geom",
        name="service_surface",
        group="1",
        type="box",
        size=fmt(BOARD_HALF_SIZE),
        pos="0 0 -.012",
        rgba=".28 .28 .3 1",
        friction="1 .005 .0001",
    )
    for name, (x, y) in SLOTS.items():
        SubElement(
            board,
            "geom",
            name="pad_" + name,
            type="box",
            size=".044 .041 .0005",
            pos=fmt([x, y, 0.00052]),
            rgba=fmt([*COLORS.get(name, COLORS["white"]), 1]),
            contype="0",
            conaffinity="0",
            mass="0",
            group="1",
        )
    for i, (x, y) in enumerate(SUPPLY):
        body = SubElement(tree, "body", name=f"spice{i}", pos=world_point(x, y, 0.034), quat=rot)
        SubElement(body, "joint", type="free", name=f"spice_free_{i}", damping=".002")
        SubElement(
            body,
            "geom",
            name=f"jar_{i}",
            type="cylinder",
            size=".021 .031",
            mass=".070",
            friction="1.5 .015 .001",
            rgba="1 .35 0 1",
            condim="4",
        )
        SubElement(
            body,
            "geom",
            name=f"jar_shell_{i}",
            type="cylinder",
            size=".021 .031",
            pos="0 0 0",
            mass="0",
            contype="0",
            conaffinity="0",
            rgba="1 .35 0 1",
            group="1",
        )
    return tostring(world, encoding="unicode")


def recipe(parent):
    roles = {i: "movable" for i in ITEMS}
    roles.update({s: "support" for s in (*STATIONS, *BINS)})
    return dict(
        parent,
        id=REFERENCE,
        family="restock",
        origin="generated",
        pilot_index=None,
        instruction=ORDER + "Close the open drawer.",
        scene_template=VERSION,
        verifier=VERSION,
        horizon=2600,
        roles=roles,
        initial=["!native", *(f"!on({i},{s})" for i, _, s in route())],
        constraints=["safe", *(f"intact({i})" for i in ITEMS)],
        goal=["native", *(f"on({i},{s})" for i, s in zip(ITEMS, BINS, strict=True))],
        process=[*(f"on({i},{s})" for i, _, s in route()), "native"],
        fixture_sha256=digest(
            [
                ANCHOR,
                STANDOFF,
                SLOTS,
                SUPPLY,
                COLORS,
                BOARD_HALF_SIZE,
                WALL_MARGIN,
                BOARD_ADJUSTMENT,
                MAX_OFFSET,
                HANDLE_MARGIN,
                APPLIANCE_LIMIT,
                REAR_CLEARANCE,
                BASE_HEIGHT,
                STAND_ADVANCE_LIMIT,
                PENETRATION_LIMIT,
                DRAWER_APPROACH,
                DRAWER_OFFSETS,
            ]
        ),
    )


class Restock(Handoffs):
    def __init__(self, env, task):
        super().__init__(env, task)
        case = env.case
        if (
            case.env_id != "robocasa365"
            or case.task_id != "CloseDrawer"
            or case.protocol_id
            or case.instance is not None
            or case.split != "pretrain"
        ):
            raise ValueError("Packing requires a pretraining kitchen")
        backend = env._backend
        native = backend._native.unwrapped.env
        if not native.hard_reset or not native.ignore_done:
            raise ValueError("Expected the pinned RoboCasa rebuild and horizon contract")
        # A per-instance, pre-compilation transform. No global registration,
        # live state edits, object welding or intervention after reset.
        native.set_xml_processor(lambda xml: _augment(xml, native))
        backend._horizon = task["horizon"]

    def _project(self, obs):
        return {**obs, "instruction": ORDER + obs["instruction"]}

    def reset(self, **kwargs):
        self._begin()
        raw, info = self.env.reset(**kwargs)
        backend = self.env._backend
        self.model = backend._sim.model._model
        self.data = backend._sim.data._data
        m, d = self.model, self.data
        _check_drawer_travel(m, d, backend._native.unwrapped.env.drawer)
        self.table = m.body("service_board").id
        self.bodies = {item: m.body(f"spice{i}").id for i, item in enumerate(ITEMS)}
        self.centres = {s: d.geom_xpos[m.geom("pad_" + s).id].copy() for s in SLOTS}
        self.fingers = {i for i in range(m.nbody) if m.body(i).name.startswith("gripper")}
        self.floor = {item: float(d.xpos[idx, 2]) for item, idx in self.bodies.items()}
        for i, idx in enumerate(self.bodies.values()):
            local = (d.xpos[idx] - d.xpos[self.table]) @ d.xmat[self.table].reshape(3, 3)
            if np.linalg.norm(local - [*SUPPLY[i], 0.031]) > 0.008:
                raise TrainingLayoutError("Unstable jar at reset")
        _check_stand(m, d, self.table, self.bodies.values())
        if not self.fingers or backend._native.unwrapped.env._check_success():
            raise ValueError("Drawer initially closed or invalid robot model")
        info = {
            **info,
            "identity": {
                **info["identity"],
                "training_scene": {
                    "template": VERSION,
                    "fixture_sha256": self.task["fixture_sha256"],
                    "horizon": backend._horizon,
                },
            },
        }
        checked = self._check(info)
        if not checked["native_metrics"]["facts"]["safe"]:
            raise TrainingLayoutError("Unsafe penetration in initial kitchen geometry")
        if not (self.verifier.valid and self.verifier.safe):
            raise ValueError("Invalid restock initialization")
        return self._project(raw), checked
