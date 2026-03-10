#!/usr/bin/env python3
"""
Offline rendering example for the Fetch robot in ManiSkill.

Simulates a predefined sequence of waypoints (a dummy trajectory)
and records the onboard camera's RGB observations into an MP4 video.
This avoids needing a real-time on-screen viewer, making it suitable for WSL.

Usage:
    python examples/offline_render.py
"""

import math
import time
import imageio
import numpy as np

from robi_simulation import ManiSkillEnv


def generate_dummy_trajectory(env: ManiSkillEnv):
    """
    Generate a simple sequence of waypoints:
    [ [x, y, theta, torso, j1, j2, j3, j4, j5, j6, j7], ... ]
    
    If you have actual recorded trajectories (e.g., from a JSON or NPZ file),
    you can load and return them here instead.
    """
    # Start from current state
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
    
    # Trajectory 1: Move forward slightly and raise torso
    for i in range(15):
        # 0.05 meters forward each step
        base_x_i = base_x + 0.05 * i
        # raise torso 0.01 each step
        joints_i = list(current_joints)
        joints_i[0] += 0.01 * i
        points.append([base_x_i, base_y, base_th] + joints_i)

    # Trajectory 2: Turn base slightly and lift arm
    last_base_x = points[-1][0]
    last_joints = points[-1][3:]
    for i in range(15):
        base_th_i = base_th + 0.05 * (i + 1)
        joints_i = list(last_joints)
        # raise shoulder_lift_joint
        joints_i[2] -= 0.05 * (i + 1)
        points.append([last_base_x, base_y, base_th_i] + joints_i)

    return points


def main():
    print("Initializing environment in offline mode...")
    # Using render_mode=None ensures we don't try to open an onscreen window.
    # We will rely entirely on the onboard camera's sensor data (env.get_rgb())
    env = ManiSkillEnv(
        env_id="ReplicaCAD_SceneManipulation-v1",
        robot_uids="fetch",
        render_mode=None,  
        camera_width=640,
        camera_height=480,
    )
    env.reset()
    
    # Generate a sample trajectory (can be replaced with file loading)
    print("Preparing trajectory...")
    trajectory = generate_dummy_trajectory(env)
    
    # Split the trajectory into arm_path (torso + 7 joints) and base_configs (x, y, th)
    base_configs = [pt[:3] for pt in trajectory]
    arm_path = [pt[3:] for pt in trajectory]
    
    # Send the trajectory to the environment's MPC controller
    print(f"Sending trajectory of {len(trajectory)} waypoints to controller...")
    env.start_whole_body_motion(arm_path, base_configs)
    
    # Optional: adjust head to look forward/down
    env.move_head(pan=0.0, tilt=0.5, duration=1.0)
    
    frames = []
    target_steps = 150 # Provide enough time to finish trajectory
    fps = 30
    
    print("Executing motion and recording frames offline...")
    try:
        for step_idx in range(target_steps):
            # The background loop in ManiSkillEnv handles advancing the physics.
            # We just need to poll the camera at the desired FPS.
            time.sleep(1.0 / fps)
            
            frame = env.get_rgb()
            frames.append(frame)
            
            if env.is_motion_done() and step_idx > min(30, len(trajectory)):
                print("Waypoint reached, motion finished early.")
                break
                
            if step_idx > 0 and step_idx % 30 == 0:
                print(f"Recorded {step_idx} frames...")
                
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        env.stop_whole_body_motion()
        env.close()
    
    output_path = "offline_render_output.mp4"
    print(f"Saving video to {output_path} (this might take a few seconds)...")
    try:
        # Check frame format to ensure imageio saves it properly
        first_frame = frames[0]
        if first_frame.dtype != np.uint8:
            if first_frame.max() <= 1.0:
                frames = [(f * 255).astype(np.uint8) for f in frames]
            else:
                frames = [f.astype(np.uint8) for f in frames]
                
        imageio.mimsave(output_path, frames, fps=fps)
        print(f"Video successfully saved to {output_path}")
    except Exception as e:
        print(f"Failed to save video: {e}")


if __name__ == "__main__":
    main()
