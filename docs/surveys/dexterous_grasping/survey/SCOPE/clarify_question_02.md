# SCOPE/clarify_question (#2)

**Model**: `claude-opus-4-6`

---

## Prompt

```
You are a research methodology expert. Given the user's request below, produce a structured research scope.

User request: "Dexterous multi-finger grasping for robotic hands: simulation benchmarks (DexArt, DexterousHands, HANDFUL, DexH2R), large-scale grasp datasets (DexGraspNet 2.0, Dex1B), learning algorithms (RL, imitation, generative grasp synthesis), and sim-to-real transfer for hands like LEAP, Allegro, Shadow on Sapien/ManiSkill, Isaac Lab, and PyBullet"

Output ONLY a JSON object:
{
  "research_question": "a precise, well-scoped research question",
  "review_type": "one of: systematic, scoping, narrative",
  "field_boundaries": ["field 1", "field 2"],
  "time_window": "e.g. 2018-2026",
  "search_terms": ["term1", "term2", ... up to 15 terms],
  "initial_themes": [
    {"name": "theme name", "description": "one-line description"},
    ... (3 to 5 themes, at most 8)
  ]
}
```

## Response

```
```json
{
  "research_question": "What simulation benchmarks, large-scale grasp datasets, and learning algorithms currently support dexterous multi-finger grasping for anthropomorphic robotic hands, and how effectively do sim-to-real transfer methods bridge the gap between simulated environments (SAPIEN/ManiSkill, Isaac Lab, PyBullet) and physical platforms (LEAP, Allegro, Shadow)?",
  "review_type": "scoping",
  "field_boundaries": ["dexterous robotic manipulation", "sim-to-real transfer for multi-finger hands", "grasp dataset and benchmark design"],
  "time_window": "2019-2026",
  "search_terms": [
    "dexterous grasping simulation benchmark",
    "DexArt DexterousHands HANDFUL DexH2R",
    "DexGraspNet large-scale grasp dataset",
    "Dex1B billion-scale dexterous grasp",
    "multi-finger grasp reinforcement learning",
    "dexterous imitation learning teleoperation",
    "generative grasp synthesis diffusion",
    "sim-to-real dexterous manipulation",
    "LEAP hand Allegro Shadow robotic hand",
    "SAPIEN ManiSkill dexterous task",
    "Isaac Lab Isaac Gym dexterous hand",
    "PyBullet multi-finger grasping",
    "domain randomization dexterous hand transfer",
    "teacher-student policy distillation manipulation",
    "tactile sim-to-real dexterous grasp"
  ],
  "initial_themes": [
    {
      "name": "Simulation Benchmarks for Dexterous Grasping",
      "description": "Comparison of benchmark suites (DexArt, DexterousHands, HANDFUL, DexH2R) across task diversity, physics fidelity, hand morphologies, and standardized evaluation protocols"
    },
    {
      "name": "Large-Scale Grasp Datasets",
      "description": "Construction methodology, scale, and coverage of datasets like DexGraspNet 2.0 and Dex1B for training and evaluating dexterous grasp policies"
    },
    {
      "name": "Learning Algorithms for Multi-Finger Control",
      "description": "RL (PPO, SAC, model-based), imitation learning from human demonstrations, and generative/diffusion-based grasp synthesis methods applied to high-DoF hands"
    },
    {
      "name": "Simulation Platforms and Physics Engines",
      "description": "Capabilities and trade-offs of SAPIEN/ManiSkill, Isaac Lab/Gym, and PyBullet for contact-rich dexterous manipulation including GPU parallelism, contact modeling, and sensor simulation"
    },
    {
      "name": "Sim-to-Real Transfer for Dexterous Hands",
      "description": "Domain randomization, system identification, teacher-student distillation, and tactile-informed methods enabling policies trained in simulation to deploy on LEAP, Allegro, and Shadow hands"
    }
  ]
}
```
```
