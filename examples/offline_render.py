#!/usr/bin/env python3
"""
Offline rendering example for the Fetch robot in ManiSkill.

Simulates a predefined sequence of waypoints (a dummy trajectory)
and records the onboard camera's RGB observations into an MP4 video.
No display required — uses offscreen rendering by default.

Usage:
    python examples/offline_render.py
"""

from alpha_gym import ManiSkillEnv


def generate_dummy_trajectory(env: ManiSkillEnv):
    """
    Generate a simple sequence of waypoints:
    [ [x, y, theta, torso, j1, j2, j3, j4, j5, j6, j7], ... ]
    """
    base_x, base_y, base_th = env.get_base_pose()
    joint_names, joint_positions = env.get_joint_states()
    jdict = dict(zip(joint_names, joint_positions))

    planning_names = [
        "torso_lift_joint",
        "shoulder_pan_joint", "shoulder_lift_joint",
        "upperarm_roll_joint", "elbow_flex_joint",
        "forearm_roll_joint", "wrist_flex_joint", "wrist_roll_joint",
    ]
    current_joints = [jdict.get(n, 0.0) for n in planning_names]

    points = []

    # Move forward slightly and raise torso
    for i in range(15):
        base_x_i = base_x + 0.05 * i
        joints_i = list(current_joints)
        joints_i[0] += 0.01 * i
        points.append([base_x_i, base_y, base_th] + joints_i)

    # Turn base slightly and lift arm
    last_base_x = points[-1][0]
    last_joints = points[-1][3:]
    for i in range(15):
        base_th_i = base_th + 0.05 * (i + 1)
        joints_i = list(last_joints)
        joints_i[2] -= 0.05 * (i + 1)
        points.append([last_base_x, base_y, base_th_i] + joints_i)

    return points


def main():
    print("Initializing environment (offscreen)...")
    # render_mode defaults to "rgb_array" (offscreen), no display needed
    env = ManiSkillEnv(
        env_id="ReplicaCAD_SceneManipulation-v1",
        robot_uids="fetch",
        camera_width=640,
        camera_height=480,
    )
    try:
        env.reset()

        # Generate and execute a sample trajectory
        print("Preparing trajectory...")
        trajectory = generate_dummy_trajectory(env)
        base_configs = [pt[:3] for pt in trajectory]
        arm_path = [pt[3:] for pt in trajectory]

        print(f"Sending {len(trajectory)} waypoints to controller...")
        env.start_whole_body_motion(arm_path, base_configs)
        env.move_head(pan=0.0, tilt=0.5, duration=1.0)

        # Record video while the trajectory executes
        output_path = env.record_frames(
            output_path="output/offline_render_output.mp4",
            duration=5.0,
            fps=30,
        )

        env.stop_whole_body_motion()
    finally:
        env.close()
    print(f"Video saved to {output_path}")


if __name__ == "__main__":
    main()
