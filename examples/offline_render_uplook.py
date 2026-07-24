#!/usr/bin/env python3
"""
Offline rendering example for UplookEnv (Franka + random YCB clutter).

Generates a random cluttered layout, saves the scene record, reloads it,
and records a short video.  No display required.

Usage:
    python examples/offline_render_uplook.py
"""

from alpha_gym.envs.uplook_env import UplookEnv


def main():
    print("Setting up Franka tabletop scene with random YCB objects...")
    env = UplookEnv(n_objects=8, seed=42, camera_width=640, camera_height=480)
    try:
        print("Generating clutter...")
        record = env.setup_scene()
        print(f"  Objects: {record.object_ids}")

        rgb = env.get_rgb()
        print(f"  RGB frame: {rgb.shape}")

        saved = env.save_scene("demo_scene")
        print(f"  Scene saved to: {saved}")

        print("Recording video...")
        video = env.record_frames(
            output_path="output/uplook_render_output.mp4",
            n_steps=60,
            fps=30,
        )
        print(f"  Video saved: {video}")
    finally:
        env.close()

    # Reload and verify
    print("\nReloading scene from record...")
    env2 = UplookEnv(camera_width=640, camera_height=480)
    try:
        env2.load_scene("demo_scene")
        rgb2 = env2.get_rgb()
        print(f"  Reloaded RGB: {rgb2.shape}")
    finally:
        env2.close()

    print("\nAvailable scenes:", UplookEnv().list_scenes())


if __name__ == "__main__":
    main()
