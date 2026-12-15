# SEARCH_3/generate_queries

**Model**: `claude-sonnet-4-6`

---

## Prompt

```
Generate search queries for a literature review. This is search round 3.

Research question: What simulation benchmarks, large-scale grasp datasets, and learning algorithms currently support dexterous multi-finger grasping for anthropomorphic robotic hands, and how effectively do sim-to-real transfer methods bridge the gap between simulated environments (SAPIEN/ManiSkill, Isaac Lab, PyBullet) and physical platforms (LEAP, Allegro, Shadow)?

=== Current review status ===
Total papers: 310 (277 included)

Theme 1: Simulation Benchmarks for Dexterous Grasping — 226 papers, 16 ideas
  e.g. "DGBench: An Open-Source, Reproducible Benchmark for Dynamic Grasping" (2022)
  e.g. "Dexterous Cable Manipulation: Taxonomy, Multi-Fingered Hand Design, an" (2025)
  e.g. "DexArt: Benchmarking Generalizable Dexterous Manipulation with Articul" (2023)
Theme 2: Large-Scale Grasp Datasets — 18 papers, 18 ideas
  e.g. "DexGraspNet 2.0: Learning Generative Dexterous Grasping in Large-scale" (2024)
  e.g. "DexH2R: A Benchmark for Dynamic Dexterous Grasping in Human-to-Robot H" (2025)
  e.g. "DexGraspNet: A Large-Scale Robotic Dexterous Grasp Dataset for General" (2022)
Theme 3: Learning Algorithms for Multi-Finger Control — 15 papers, 14 ideas
  e.g. "Real Robot Challenge 2022: Learning Dexterous Manipulation from Offlin" (2023)
  e.g. "An overview of learning-based dexterous grasping: recent advances and " (2025)
  e.g. "Language-Guided Dexterous Functional Grasping by LLM Generated Grasp F" (2025)
Theme 4: Simulation Platforms and Physics Engines — 5 papers, 4 ideas
  e.g. "Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robo" (2025)
  e.g. "Heterogeneous Multi-Agent Learning in Isaac Lab: Scalable Simulation f" (2025)
  e.g. "VIRTUS-FPP: Virtual Sensor Modeling for Fringe Projection Profilometry" (2025)
Theme 5: Sim-to-Real Transfer for Dexterous Hands — 13 papers, 13 ideas
  e.g. "Dexterous Functional Grasping" (2023)
  e.g. "RobustDexGrasp: Robust Dexterous Grasping of General Objects" (2025)
  e.g. "ClutterDexGrasp: A Sim-to-Real System for General Dexterous Grasping i" (2025)
Generate queries that fill GAPS in the current collection. Focus on themes with few papers or aspects not yet covered.

Queries already used (DO NOT repeat):
- dexterous grasping ManiSkill benchmark
- large-scale grasp dataset multi-finger
- reinforcement learning anthropomorphic hand control
- SAPIEN Isaac Lab physics simulation comparison
- sim-to-real LEAP Allegro dexterous transfer
- Shadow Hand sim-to-real
- PyBullet dexterous manipulation benchmark
- tactile sensing dexterous grasping
- imitation learning dexterous manipulation
- contact-rich multi-finger grasping

Generate exactly 5 diverse search queries.
Rules:
1. SHORT (3-5 words), like what a researcher types into Google Scholar. Do NOT write long sentences.
2. Every query MUST be directly related to the research question above. Do not drift into tangential topics.
3. Each query should target a DIFFERENT gap in the current collection.
4. Include at least one core keyword from the research question in every query.

Examples of good short queries (for various topics, as style reference only):
- "conformal prediction language models"
- "robotic grasp planning deep learning"
- "federated learning privacy differential"

Output ONLY a JSON array of 5 strings.
```

## Response

```
```json
[
  "domain randomization dexterous grasping",
  "human hand retargeting dexterous robot",
  "grasp pose synthesis generative model",
  "Allegro hand reinforcement learning",
  "dexterous manipulation physics engine comparison"
]
```
```
