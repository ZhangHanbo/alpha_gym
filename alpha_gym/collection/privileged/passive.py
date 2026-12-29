"""Distinguish a short vertical drop from an ejected LIBERO object.

A detached probe is only a prerequisite for a stationary observation
period. Recorded velocities must subsequently confirm that prediction.
"""

from __future__ import annotations

from importlib import import_module

import numpy as np

from ..harness.adapters.groceries import HOLD_STEPS as HOLD_STEPS

SCHEMA = "alpha_gym.passive_drop/v1"
# Below one metre per second permits the observed vertical descent of tall
# bottles. It only authorizes the detached probe, never a training sample.
MAX_DESCENT = 1.0


def _speeds(velocities):
    linear = np.linalg.norm(velocities[:, :3], axis=1)
    angular = np.linalg.norm(velocities[:, 3:], axis=1)
    return float(linear.max()), float(angular.max())


def _vertical(delta, velocity):
    if not np.isfinite(delta).all() or not np.isfinite(velocity).all():
        return False
    speed, spin = _speeds(velocity)
    falling = velocity[:, 2] < -0.25
    return bool(
        0.25 < speed <= MAX_DESCENT
        and spin < 0.1
        and falling.any()
        and np.linalg.norm(velocity[:, :2], axis=1).max() < 0.01
        and np.linalg.norm(delta[:, :2], axis=1).max() < 0.006
        and np.abs(delta[:, 2]).max() < 0.16
        and (delta[falling, 2] > 0.03).all()
        and velocity[:, 2].max() < 0.01
    )


def _at_rest(initial, positions, velocities):
    speed, spin = _speeds(velocities)
    shift = positions - initial
    return bool(
        speed < 0.01
        and spin < 0.15
        and np.linalg.norm(shift[:, :2], axis=1).max() < 0.003
        and np.abs(shift[:, 2]).max() < 0.16
        # A descending milk carton can be slightly into the support at
        # the last reset tick. Allow a sub-5 mm recovery along gravity.
        and shift[:, 2].max() < 0.005
    )


def _scratch(sim, mj):
    """Copy solver state and the last reset controls without writing the live data."""
    scratch = mj.MjData(sim.model._model)
    for field in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat"):
        getattr(scratch, field)[:] = getattr(sim.data, field)
    scratch.time = sim.data.time
    return scratch


def first_interval_failure(sim):
    """Catch delayed contact explosions on a detached first 20 Hz interval.

    A book can appear stationary after settling, then jump more than
    30 cm in a single physics step. Stop before a further solver reset
    can erase that displacement. No agent observes this forecast.
    """
    m = sim.model._model
    addresses = m.jnt_qposadr[m.jnt_type == 0]
    if not len(addresses):
        return None
    ids = addresses[:, None] + np.arange(3)
    start = sim.data.qpos[ids]
    ticks = round(0.05 / m.opt.timestep)
    if ticks < 1 or not np.isclose(ticks * m.opt.timestep, 0.05):
        raise ValueError("Unexpected LIBERO control interval")
    mj = import_module("mujoco")
    scratch = _scratch(sim, mj)
    for step in range(1, ticks + 1):
        previous = scratch.time
        mj.mj_step(m, scratch)
        delta = scratch.qpos[ids] - start
        if scratch.time <= previous or not np.isfinite(delta).all():
            return dict(reason="solver_reset", probe_step=step)
        distance = float(np.linalg.norm(delta, axis=1).max())
        if distance > 0.20:
            return dict(reason="uncommanded_ejection", probe_step=step, max_travel_m=distance)
    return None


def probe(sim, sampled, case, reason):
    """Check a candidate on scratch MjData. Do not advance the live reset."""
    if case.env_id != "libero_pro" or not 0.25 < reason["max_speed_m_s"] <= MAX_DESCENT:
        return None
    from .groceries import binding

    goods = binding(f"{case.env_id}/{case.task_id}")
    if not goods or goods[1] not in {"basket_1_main", "red_basket_1_main"}:
        return None
    m = sim.model._model
    free = np.flatnonzero(m.jnt_type == 0)
    if not len(free):
        return None
    q = m.jnt_qposadr[free]
    v = m.jnt_dofadr[free]
    ids = q[:, None] + np.arange(3)
    dofs = v[:, None] + np.arange(6)
    xyz = sim.data.qpos[ids]
    velocity = sim.data.qvel[dofs]
    if not _vertical(xyz - sampled[ids], velocity):
        return None
    mj = import_module("mujoco")
    scratch = _scratch(sim, mj)
    # The pinned Pro Panda uses 20 Hz control. Simulate each interval
    # with the measured reset actuator inputs. Never run an agent here.
    ticks = round(0.05 / m.opt.timestep)
    if ticks < 1 or not np.isclose(ticks * m.opt.timestep, 0.05):
        return None
    for step in range(1, HOLD_STEPS + 1):
        mj.mj_step(m, scratch, nstep=ticks)
        pos = scratch.qpos[ids]
        vel = scratch.qvel[dofs]
        if (
            not np.isfinite(pos).all()
            or not np.isfinite(vel).all()
            or np.linalg.norm(pos[:, :2] - xyz[:, :2], axis=1).max() >= 0.003
            or np.abs(pos[:, 2] - xyz[:, 2]).max() >= 0.16
        ):
            return None
        if step >= HOLD_STEPS - 1 and not _at_rest(xyz, pos, vel):
            return None
    return dict(
        schema=SCHEMA,
        measured=reason,
        hold_steps=HOLD_STEPS,
        position_offsets=q.tolist(),
        velocity_offsets=v.tolist(),
        initial_xyz=xyz.tolist(),
    )


def confirmed(proof, world):
    """Check the recorded free bodies in both branches, independent of the score."""
    if proof.get("schema") != SCHEMA or proof["hold_steps"] != HOLD_STEPS:
        return False
    q = np.asarray(proof["position_offsets"])
    v = np.asarray(proof["velocity_offsets"])
    xyz = np.asarray(proof["initial_xyz"])
    if not (
        q.ndim == 1
        and q.size
        and q.shape == v.shape
        and xyz.shape == (len(q), 3)
        and q.dtype.kind in "iu"
        and v.dtype.kind in "iu"
        and q.min() >= 0
        and v.min() >= 0
        and (np.diff(q) >= 7).all()
        and (np.diff(v) >= 6).all()
    ):
        return False
    pos = np.asarray(world["qpos"])
    vel = np.asarray(world["qvel"])
    if pos.ndim != 1 or vel.ndim != 1 or q[-1] + 7 > pos.size or v[-1] + 6 > vel.size:
        return False
    return _at_rest(xyz, pos[q[:, None] + np.arange(3)], vel[v[:, None] + np.arange(6)])
