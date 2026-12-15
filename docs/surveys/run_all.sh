#!/usr/bin/env bash
# Launches the 4 alpha_gym alpha_review surveys in waves of 2. Total wall-clock 6-10 h.
# Output: /home/zhb/external/projects/alpha_gym/surveys/<name>/  (PDF, BibTeX, SQLite, logs)

set -uo pipefail

SURVEY_ROOT="/home/zhb/external/projects/alpha_gym/surveys"
CFG="${SURVEY_ROOT}/alpha_gym_survey.yaml"
ALPHA_REVIEW="/home/zhb/anaconda3/envs/alpha_research/bin/alpha-review"

# Always clear the contaminated PYTHONPATH from the user's arobot env.
unset PYTHONPATH

run_one() {
  local name="$1"
  local query="$2"
  local out="${SURVEY_ROOT}/${name}"
  local log="${SURVEY_ROOT}/${name}.log"
  echo "[$(date -Iseconds)] START ${name}" | tee -a "${SURVEY_ROOT}/run_all.log"
  "${ALPHA_REVIEW}" "${query}" \
    -o "${out}" \
    -c "${CFG}" \
    --rounds 4 --knowledge --formulation -y \
    > "${log}" 2>&1
  local rc=$?
  echo "[$(date -Iseconds)] DONE  ${name} (exit=${rc})" | tee -a "${SURVEY_ROOT}/run_all.log"
}

# Wave 1: dexterous + object_centric in parallel
run_one "dexterous_grasping" \
  "Dexterous multi-finger grasping for robotic hands: simulation benchmarks (DexArt, DexterousHands, HANDFUL, DexH2R), large-scale grasp datasets (DexGraspNet 2.0, Dex1B), learning algorithms (RL, imitation, generative grasp synthesis), and sim-to-real transfer for hands like LEAP, Allegro, Shadow on Sapien/ManiSkill, Isaac Lab, and PyBullet" &
PID1=$!

run_one "object_centric_sim2real" \
  "Object-centric robotic manipulation policy learning and sim-to-real: object-conditioned visuomotor policies, equivariant SE(3)-invariant models, diffusion and flow-matching action heads, vision-language-action models, and tabletop pick-and-place benchmarks (LIBERO, ManiSkill3, RoboCasa, Lightwheel/Arena) for parallel-gripper Franka-class arms" &
PID2=$!

wait "${PID1}"; wait "${PID2}"

# Wave 2: articulated + mobile in parallel
run_one "articulated_objects" \
  "Interactive articulated object modeling and manipulation: PartNet-Mobility, AKB-48, GAPartNet datasets, articulation parameter estimation from vision, kinematic graph inference, articulated object generation (Articulate-Anything, ArtiLatent), and policies for opening doors, drawers, cabinets in SAPIEN-based simulators" &
PID3=$!

run_one "mobile_manipulation" \
  "Long-horizon mobile manipulation: simulators (Habitat 3.0, OmniGibson/BEHAVIOR-1K, RoboCasa, RoboCasa365, HomeRobot, ARNOLD), task-and-motion planning with LLMs, hierarchical and skill-based policies, navigation-then-manipulation pipelines, and benchmarks (LAMBDA, VLABench) targeting Stretch-3, Fetch, and Tiago platforms" &
PID4=$!

wait "${PID3}"; wait "${PID4}"

echo "[$(date -Iseconds)] ALL SURVEYS COMPLETE" | tee -a "${SURVEY_ROOT}/run_all.log"
