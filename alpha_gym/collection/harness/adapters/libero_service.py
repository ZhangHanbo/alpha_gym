"""Public service skill. All positions come from the observation history of this execution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .libero_spatial import rims
from .libero_vision import _back_project, locate
from .service_order import BOWLS, between, route, valid_path

COLORS = ("red", "green", "yellow", "blue", "violet", "cyan")
LAYOUT = "supply row and service stations"


def _measure(camera, initial):
    cloud, table = _back_project(camera)
    rgb = np.asarray(camera["rgb"], dtype=float)
    if rgb.shape != cloud.shape:
        raise ValueError("unaligned_frame")
    bowls: list[np.ndarray] = []
    for p, radius, _ in sorted(rims(cloud, rgb, table), key=lambda a: -a[2]):
        if (
            0.046 < radius < 0.062
            and 0.038 < p[2] - table < 0.062
            and all(np.linalg.norm(p - q) > 0.025 for q in bowls)
        ):
            bowls.append(p)
    stations: dict[str, np.ndarray] = {}
    if not initial:
        return bowls, stations
    for bits, name in enumerate(COLORS, 1):
        channel = (np.array([1, 2, 4]) & bits) > 0
        color = (rgb[..., channel].min(-1) > 93) & (rgb[..., ~channel].max(-1) < 54)
        points = cloud[color & (abs(cloud[..., 2] - table) < 0.010)]
        if len(points) < 25 or np.ptp(points[:, :2], axis=0).max() > 0.13:
            raise ValueError("ambiguous_station")
        stations[name] = np.r_[points[:, :2].mean(0), table]
    plate = locate(camera, "plate")
    if plate["status"] != "success":
        raise ValueError("plate_not_visible")
    stations["plate"] = np.asarray(plate["position"])
    return bowls, stations


@dataclass
class _Interrupted:
    """One observed loss between two stations, valid until the next action."""

    bowl: str
    source: str
    target: str
    step: int
    pick: np.ndarray | None = None

    @property
    def query(self):
        return between(self.bowl, self.source, self.target)

    def resolve(self, bowls, last, destination):
        # Account for the two untouched bowls against their last measured
        # positions. A single visible rim does not establish identity.
        if len(bowls) != 3 or set(last) != set(BOWLS) or not np.isfinite(bowls).all():
            raise ValueError("incomplete_bowl_set")
        remaining = set(range(len(bowls)))
        for name in BOWLS:
            if name == self.bowl:
                continue
            near = [i for i, p in enumerate(bowls) if np.linalg.norm(p - last[name]) < 0.034]
            if len(near) != 1 or near[0] not in remaining:
                raise ValueError("other_bowl_unaccounted")
            remaining.remove(near[0])
        (index,) = remaining
        point = bowls[index]
        start = last[self.bowl]
        path = destination[:2] - start[:2]
        length = np.linalg.norm(path)
        if not length > 0.10:
            raise ValueError("short_transfer")
        along = np.dot(point[:2] - start[:2], path / length)
        cross = point[:2] - start[:2] - along * path / length
        if not (
            0.05 < along < length - 0.05
            and np.linalg.norm(cross) < 0.034
            and abs(point[2] - start[2]) < 0.01
            and all(np.linalg.norm(point[:2] - p[:2]) > 0.13 for i, p in enumerate(bowls) if i != index)
        ):
            raise ValueError("unconfirmed_transfer_path")
        self.pick = point.copy()
        return dict(
            status="success",
            frame="world",
            position=point.tolist(),
            method="bowl_on_path",
            observation_ref=self.step,
        )


class ServiceMap:
    """The supply order and unoccupied stations must be observed before the first pickup."""

    def __init__(self):
        self.stations = {}
        self.last: dict[str, np.ndarray] = {}
        self.interrupted: _Interrupted | None = None

    def _plate(self, camera, profile):
        """Only the destination plate can move. Reobserve before the final pickup."""
        if "plate" not in self.stations:
            raise ValueError("unmapped_station")
        if profile == "robot_rgbd":
            estimate = locate(camera, "plate")
            if estimate["status"] != "success":
                raise ValueError("plate_not_visible")
            center = np.asarray(estimate["position"])
        elif profile == "benchmark_rgb":
            from .service_rgb import plate_position

            center = plate_position(camera["rgb"])
        else:
            return dict(status="unsupported", reason="service_perception_unavailable")
        if not np.linalg.norm(center - self.stations["plate"]) < 0.06:
            raise ValueError("ambiguous_plate")
        self.stations["plate"] = center
        return dict(status="success", position=center.tolist(), frame="world")

    def locate(self, camera, query, profile, *, step=None):
        # Only the immediate follow-up can resolve a loss. Expire any
        # previous measurement even if this query fails before measurement.
        loss, self.interrupted = self.interrupted, None
        initial = query == LAYOUT
        if initial:
            self.stations = {}
            self.last.clear()
        try:
            if query == "plate":
                return self._plate(camera, profile)
            if profile == "benchmark_rgb":
                from .service_rgb import measure

                bowls, stations = measure(camera["rgb"], initial)
            elif profile == "robot_rgbd":
                bowls, stations = _measure(camera, initial)
            else:
                return dict(status="unsupported", reason="service_perception_unavailable")
            if initial:
                ordered = sorted(bowls, key=lambda p: p[0])
                if len(ordered) != 3 or min(np.diff([p[0] for p in ordered])) < 0.105:
                    raise ValueError("ambiguous_supply_order")
                stations.update(zip(BOWLS, ordered, strict=True))
                self.stations = stations
                self.last = {name: stations[name].copy() for name in BOWLS}
                return dict(
                    status="success", frame="world", stations={k: p.tolist() for k, p in stations.items()}
                )
            if loss and query == loss.query:
                if loss.step != step or loss.pick is not None:
                    raise ValueError("expired_transfer")
                found = loss.resolve(bowls, self.last, self.stations[loss.target])
                self.interrupted = loss
                return found
            if not query.startswith("bowl at ") or query[8:] not in self.stations:
                raise ValueError("unmapped_station")
            origin = self.stations[query[8:]]
            nearby = [p for p in bowls if np.linalg.norm(p[:2] - origin[:2]) < 0.05]
            if len(nearby) != 1:
                raise ValueError("ambiguous_or_missing_bowl")
            return dict(status="success", position=nearby[0].tolist(), frame="world")
        except (KeyError, ValueError, np.linalg.LinAlgError) as error:
            return dict(status="uncertain", reason=str(error))

    def transfer(self, robot, request, target, *, retry):
        loss, self.interrupted = self.interrupted, None
        if loss and request == loss.query:
            if not retry or target != loss.target or loss.pick is None or robot.ctx.tick != loss.step:
                return dict(status="refused", reason="unverified_retry")
            bowl, source, origin = loss.bowl, loss.source, loss.pick
        else:
            match = next(
                (
                    (item, src)
                    for item, src, dest in route()
                    if request == f"{item} bowl from {src}" and dest == target
                ),
                None,
            )
            if not match or target not in self.stations:
                return dict(status="refused", reason="invalid_transfer")
            bowl, source = match
            current = robot.ctx.call("locate", query="bowl at " + source)
            if current["status"] != "success":
                return current
            origin = np.asarray(current["position"])
        destination = self.stations[target]
        if target == "plate":
            latest = robot.ctx.call("locate", query="plate")
            if latest["status"] != "success":
                return latest
            destination = np.asarray(latest["position"])
        offset = np.array([0, 0.047 if retry else 0.044, 0])
        # When descending at blue, an open outer finger can catch the plate.
        # Inbound fingers are closed. Keep the more reliable grip at green.
        if source == "blue":
            offset *= -1
        # At the back of the blue station the wall narrows toward the base.
        # On a retry catch the straighter part of the rim and reduce acceleration.
        shallow = retry and source == "blue"
        pick = origin + offset - [0, 0, 0.027 if shallow else 0.034]
        place = destination + offset
        # Release clear of the rim. Native placement can terminate on the very first contact.
        drop = 0.081 if target == "plate" else 0.032
        outcome = robot._run(
            [0.0, 1.0, 0.0, 0.0],
            [
                ("approach", pick + [0, 0, 0.13], "open", 42, 0.04),
                ("align", pick + [0, 0, 0.046], "open", 42, 0.04),
                ("descend", pick, "open", 42, 0.02),
                ("close", None, "closed", 11, 0),
                ("lift", pick + [0, 0, 0.126], "closed", 42, 0.014 if shallow else 0.024),
                ("transport", place + [0, 0, 0.145], "closed", 42, 0.025),
                ("lower", place + [0, 0, drop], "closed", 42, 0.023),
                ("release", None, "open", 14, 0),
                ("retreat", place + [0, 0, 0.199], "open", 42, 0.04),
                ("clear_view", np.array([-0.32, 0, place[2] + 0.272]), "open", 42, 0.05),
            ],
        )
        loss_stage = outcome.get("stage") if outcome.get("reason") == "grasp_unconfirmed" else None
        if loss_stage in ("lift", "transport"):
            # Withdraw at the point of loss. A failed lift should not drag
            # the hand through the target or consume a full transport.
            above = pick + [0, 0, 0.233] if outcome["stage"] == "lift" else place + [0, 0, 0.199]
            outcome = robot._run(
                [0.0, 1.0, 0.0, 0.0],
                [
                    ("reopen", None, "open", 14, 0),
                    ("retreat", above, "open", 42, 0.04),
                    ("clear_view", np.array([-0.32, 0, place[2] + 0.272]), "open", 42, 0.05),
                ],
            )
        if (
            outcome.get("stage") == "release"
            and outcome.get("reason") == "no_gripper_convergence"
            and outcome.get("measurements", {}).get("gripper_width_m", 0) >= 0.04
        ):
            # A partly opened finger can catch the lip of the bowl. Unload
            # vertically under the open command and verify aperture again.
            # Only the subsequent camera measurement can confirm placement.
            outcome = robot._run(
                [0.0, 1.0, 0.0, 0.0],
                [
                    ("lift_clear", place + [0, 0, drop + 0.042], "open", 32, 0.012),
                    ("reopen", None, "open", 10, 0),
                    ("retreat", place + [0, 0, 0.199], "open", 42, 0.04),
                    ("clear_view", np.array([-0.32, 0, place[2] + 0.272]), "open", 42, 0.05),
                ],
            )
        if outcome.get("stage") != "verify":
            return outcome
        check = robot.ctx.call("locate", query="bowl at " + target)
        if check["status"] == "success":
            error = np.subtract(check["position"][:2], self.stations[target][:2])
            if np.linalg.norm(error) < 0.034:
                self.last[bowl] = np.asarray(check["position"])
                return dict(status="success", station=target, offset_m=error.tolist())
        source_visible = robot.ctx.call("locate", query="bowl at " + source)["status"] == "success"
        if loss_stage == "transport" and not source_visible and not retry and set(self.last) == set(BOWLS):
            self.last[bowl] = origin
            self.interrupted = _Interrupted(bowl, source, target, robot.ctx.tick)
            return dict(
                status="uncertain", reason="placement_unverified", stage="transport", recoverable=False
            )
        return dict(
            status="uncertain", reason="placement_unverified", recoverable=source_visible and not retry
        )


def serve(ctx):
    initial = ctx.call("locate", query=LAYOUT)
    if initial["status"] != "success":
        return initial["status"]
    for bowl, source, target in route():
        args = dict(object=f"{bowl} bowl from {source}", target=target)
        result = ctx.call("carry", **args)
        if result["status"] == "uncertain" and result.get("reason") == "placement_unverified":
            if result.get("recoverable") is True:
                # The skill already verified the source in the current image.
                result = ctx.call("carry", **args, rim_radius_m=0.047)
            elif result.get("stage") == "transport" and result.get("recoverable") is False:
                query = between(bowl, source, target)
                found = ctx.call("locate", query=query)
                if not valid_path(found) or found["observation_ref"] != ctx.tick:
                    return "uncertain"
                result = ctx.call("carry", object=query, target=target, rim_radius_m=0.047)
        if result["status"] != "success":
            return result["status"]
    return "uncertain"
