#!/usr/bin/env python3
"""
Keyboard teleop for the Fetch robot in ManiSkill.

Controls whole-body (arm + base + head + torso + gripper) using only
the robot_interface package — no planning or perception dependencies.

Usage:
    python examples/teleop.py
"""

import math
import time

from alpha_gym import ManiSkillEnv
from alpha_gym.baselines.teleop import TerminalKeyReader

HELP_TEXT = (
    "\nTeleop controls (whole-body, absolute targets):\n"
    "  Base:\n"
    "    w/s: forward/back  |  a/d: yaw left/right  |  Space: stop motion\n"
    "  Torso: i/k up/down\n"
    "  Head: z/x pan left/right  |  c/v tilt up/down\n"
    "  Arm joints (+/-):\n"
    "    q/1: shoulder pan   |  e/3: upperarm roll\n"
    "    r/4: shoulder lift  |  t/5: elbow flex\n"
    "    y/6: forearm roll   |  u/7: wrist flex\n"
    "    o/9: wrist roll\n"
    "  Gripper: [ open  |  ] close\n"
    "  p: print state  |  h: help  |  ESC/Ctrl-C: quit\n"
)


def update_base_relative(target_base, dx_body: float, dy_body: float, dth: float):
    """Move an absolute base target by a body-frame delta."""
    tx, ty, tth = target_base
    dx_w = dx_body * math.cos(tth) - dy_body * math.sin(tth)
    dy_w = dx_body * math.sin(tth) + dy_body * math.cos(tth)
    target_base[0] = tx + dx_w
    target_base[1] = ty + dy_w
    target_base[2] = tth + dth


def send_wb(env: ManiSkillEnv, target_joints, target_base):
    """Send a single absolute whole-body waypoint."""
    env.start_whole_body_motion([list(target_joints)], [list(target_base)])


def main():
    env = ManiSkillEnv(
        env_id="ReplicaCAD_SceneManipulation-v1",
        robot_uids="fetch",
        render_mode="human",
    )
    env.reset()

    # Step sizes
    STEP_FWD = 0.10    # meters
    STEP_YAW = 0.10    # radians
    STEP_TORSO = 0.02  # meters
    STEP_JOINT = 0.05  # radians
    STEP_HEAD = 0.05   # radians

    # Joint indices in the 8-DoF planning vector [torso, j1..j7]
    TORSO, J1, J2, J3, J4, J5, J6, J7 = range(8)

    # Initialize targets from current state
    planning_names = [
        "torso_lift_joint",
        "shoulder_pan_joint", "shoulder_lift_joint",
        "upperarm_roll_joint", "elbow_flex_joint",
        "forearm_roll_joint", "wrist_flex_joint", "wrist_roll_joint",
    ]
    joint_names, joint_positions = env.get_joint_states()
    jdict = dict(zip(joint_names, joint_positions))
    target_joints = [jdict.get(n, 0.0) for n in planning_names]

    bx, by, bth = env.get_base_pose()
    target_base = [bx, by, bth]

    target_head_pan = jdict.get("head_pan_joint", 0.0)
    target_head_tilt = jdict.get("head_tilt_joint", 0.0)

    print(HELP_TEXT)
    print("Press keys to control. Viewer renders; terminal captures input.\n")

    # Map: key -> (joint_index, sign)
    joint_keys = {
        "q": (J1, +1), "1": (J1, -1),
        "e": (J3, +1), "3": (J3, -1),
        "r": (J2, +1), "4": (J2, -1),
        "t": (J4, +1), "5": (J4, -1),
        "y": (J5, +1), "6": (J5, -1),
        "u": (J6, +1), "7": (J6, -1),
        "o": (J7, +1), "9": (J7, -1),
    }

    try:
        with TerminalKeyReader() as keys:
            while True:
                c = keys.read_key(timeout=0.5)
                if c is None:
                    continue

                if c in ("\x03", "\x1b"):
                    env.stop_whole_body_motion()
                    print("\nQuit")
                    break

                elif c == "h":
                    print(HELP_TEXT)

                # ── Base ─────────────────────────────────────────────
                elif c == "w":
                    update_base_relative(target_base, STEP_FWD, 0, 0)
                    send_wb(env, target_joints, target_base)
                elif c == "s":
                    update_base_relative(target_base, -STEP_FWD, 0, 0)
                    send_wb(env, target_joints, target_base)
                elif c == "a":
                    update_base_relative(target_base, 0, 0, STEP_YAW)
                    send_wb(env, target_joints, target_base)
                elif c == "d":
                    update_base_relative(target_base, 0, 0, -STEP_YAW)
                    send_wb(env, target_joints, target_base)
                elif c == " ":
                    env.stop_whole_body_motion()
                    print("Motion stopped")

                # ── Head ─────────────────────────────────────────────
                elif c == "z":
                    target_head_pan += STEP_HEAD
                    env.move_head(target_head_pan, target_head_tilt, 0.15)
                elif c == "x":
                    target_head_pan -= STEP_HEAD
                    env.move_head(target_head_pan, target_head_tilt, 0.15)
                elif c == "c":
                    target_head_tilt -= STEP_HEAD
                    env.move_head(target_head_pan, target_head_tilt, 0.15)
                elif c == "v":
                    target_head_tilt += STEP_HEAD
                    env.move_head(target_head_pan, target_head_tilt, 0.15)

                # ── Torso ────────────────────────────────────────────
                elif c == "i":
                    target_joints[TORSO] += STEP_TORSO
                    send_wb(env, target_joints, target_base)
                elif c == "k":
                    target_joints[TORSO] -= STEP_TORSO
                    send_wb(env, target_joints, target_base)

                # ── Arm joints ───────────────────────────────────────
                elif c in joint_keys:
                    idx, sign = joint_keys[c]
                    target_joints[idx] += sign * STEP_JOINT
                    send_wb(env, target_joints, target_base)

                # ── Gripper ──────────────────────────────────────────
                elif c == "[":
                    env.control_gripper(1.0)
                    print("Gripper: open")
                elif c == "]":
                    env.control_gripper(0.0)
                    print("Gripper: close")

                # ── Print state ──────────────────────────────────────
                elif c == "p":
                    bx, by, bth = env.get_base_pose()
                    names, pos = env.get_joint_states()
                    gripper = env.get_gripper_status()
                    print(f"\n  Base: x={bx:.3f} y={by:.3f} th={bth:.3f}")
                    print(f"  Gripper: {gripper['position']:.2f}")
                    jd = dict(zip(names, pos))
                    for n in planning_names:
                        print(f"    {n}: {jd.get(n, 0):.4f}")
                    print()

                else:
                    time.sleep(0.01)

    except KeyboardInterrupt:
        env.stop_whole_body_motion()
    finally:
        env.close()


if __name__ == "__main__":
    main()
