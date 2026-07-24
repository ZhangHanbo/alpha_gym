#!/usr/bin/env python3
"""
Dual-view offline render for UplookEnv.

Left panel  : nearly top-down workspace camera
Right panel : third-person view showing the Franka arm

The arm sweeps from its rest pose to a reaching pose and back, giving
an illustrative motion over the cluttered objects.

Usage:
    python examples/dual_view_render.py
"""

import numpy as np

from alpha_gym.envs.uplook_env import UplookEnv


def make_sweep_action_fn(env: UplookEnv, n_steps: int):
    """Return an action_fn that smoothly moves the arm in three phases.

    Phase 0–40  : reach forward and down (arm extends toward workspace)
    Phase 41–80 : sweep laterally
    Phase 81+   : return toward rest
    """
    # Panda rest qpos (from TableSceneBuilder defaults)
    q_rest = np.array([0.0, np.pi/8, 0, -np.pi*5/8, 0, np.pi*3/4, np.pi/4],
                      dtype=np.float32)
    # Reaching pose: arm extended roughly above the table centre
    q_reach = np.array([0.1, 0.4, 0.0, -1.8, 0.0, 2.2, np.pi/4],
                       dtype=np.float32)
    # Sweep pose: lateral offset
    q_sweep = np.array([-0.3, 0.4, 0.0, -1.8, 0.0, 2.2, np.pi/4],
                       dtype=np.float32)

    def interp(a, b, t):
        t = float(np.clip(t, 0.0, 1.0))
        return a + t * (b - a)

    def action_fn(obs, step):
        if step < 40:
            arm = interp(q_rest, q_reach, step / 39)
        elif step < 80:
            arm = interp(q_reach, q_sweep, (step - 40) / 39)
        else:
            arm = interp(q_sweep, q_rest, (step - 80) / (n_steps - 81 + 1e-6))
        return env.build_action(arm=arm, gripper=1.0)  # gripper open

    return action_fn


def main():
    n_steps = 120

    print("Setting up scene...")
    env = UplookEnv(n_objects=8, seed=42, camera_width=640, camera_height=480)
    try:
        env.setup_scene()
        print(f"  Objects: {env._record.object_ids}")

        action_fn = make_sweep_action_fn(env, n_steps)

        print(f"Recording dual-view video ({n_steps} steps)...")
        out = env.record_dual_view(
            output_path="output/uplook_dual_view.mp4",
            n_steps=n_steps,
            fps=30,
            action_fn=action_fn,
        )
        print(f"  Saved: {out}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
