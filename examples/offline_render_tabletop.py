#!/usr/bin/env python3
"""
Offline rendering example for the Franka Panda tabletop environment.

Simulates a pick-and-place style trajectory (reach → grasp → lift → retract)
and records the camera's RGB observations into an MP4 video.
No display required — uses offscreen rendering by default.

Usage:
    python examples/offline_render_tabletop.py
"""

import numpy as np

from alpha_gym import TableEnv


def make_reach_and_grasp_fn(env: TableEnv):
    """Return an action_fn that moves the arm through a simple sequence.

    Phases (each lasts a fixed number of steps):
      0–29  : move arm toward a target above the cube
      30–59 : descend toward the cube (close gripper)
      60–89 : lift the arm
      90+   : hold position (gripper closed)
    """
    arm_joint_positions = env.get_arm_joint_positions()
    n_arm = len(arm_joint_positions)

    # Start config
    q0 = np.array(arm_joint_positions, dtype=np.float32)

    # A rough "above cube" config — joints in radians for Panda
    q_above = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8], dtype=np.float32)
    q_above = q_above[:n_arm]  # trim if needed

    # Descended / grasping config
    q_grasp = np.array([0.0, -0.3, 0.0, -2.4, 0.0, 2.1, 0.8], dtype=np.float32)
    q_grasp = q_grasp[:n_arm]

    # Lifted config
    q_lift = np.array([0.0, -0.8, 0.0, -1.8, 0.0, 1.2, 0.8], dtype=np.float32)
    q_lift = q_lift[:n_arm]

    def interp(q_start, q_end, t):
        return q_start + t * (q_end - q_start)

    def action_fn(obs, step):
        if step < 30:
            t = step / 29.0
            arm = interp(q0, q_above, t)
            gripper = 1.0  # open
        elif step < 60:
            t = (step - 30) / 29.0
            arm = interp(q_above, q_grasp, t)
            gripper = -1.0 if step >= 50 else 1.0  # close near bottom
        elif step < 90:
            t = (step - 60) / 29.0
            arm = interp(q_grasp, q_lift, t)
            gripper = -1.0  # stay closed
        else:
            arm = q_lift
            gripper = -1.0

        return env.build_action(arm=arm, gripper=gripper)

    return action_fn


def main():
    print("Initializing tabletop environment (offscreen)...")
    env = TableEnv(
        env_id="PickCube-v1",
        camera_width=640,
        camera_height=480,
    )
    try:
        env.reset(seed=42)

        action_fn = make_reach_and_grasp_fn(env)

        print("Recording trajectory (120 steps)...")
        output_path = env.record_frames(
            output_path="output/tabletop_render_output.mp4",
            n_steps=120,
            fps=30,
            action_fn=action_fn,
        )
    finally:
        env.close()
    print(f"Video saved to {output_path}")


if __name__ == "__main__":
    main()
