# SCOPE/validate_scope (#3)

**Model**: `claude-sonnet-4-6`

---

## Prompt

```
You are reviewing the scope of a literature review against pilot search results.

Current scope:
{"research_question": "What simulation benchmarks, large-scale grasp datasets, and learning algorithms currently support dexterous multi-finger grasping for anthropomorphic robotic hands, and how effectively do sim-to-real transfer methods bridge the gap between simulated environments (SAPIEN/ManiSkill, Isaac Lab, PyBullet) and physical platforms (LEAP, Allegro, Shadow)?", "review_type": "scoping", "field_boundaries": ["dexterous robotic manipulation", "sim-to-real transfer for multi-finger hands", "grasp dataset and benchmark design"], "time_window": "2019-2026"}

Pilot search returned these papers (title + abstract):
- DGBench: An Open-Source, Reproducible Benchmark for Dynamic Grasping (2022): This paper introduces DGBench, a fully reproducible open-source testing system to enable benchmarking of dynamic grasping in environments with unpredictable relative motion between robot and object. W
- Dexterous Cable Manipulation: Taxonomy, Multi-Fingered Hand Design, and Long-Horizon Manipulation (2025): Existing research that addressed cable manipulation relied on two-fingered grippers, which make it difficult to perform similar cable manipulation tasks that humans perform. However, unlike dexterous 
- DexH2R: A Benchmark for Dynamic Dexterous Grasping in Human-to-Robot Handover (2025): Handover between a human and a dexterous robotic hand is a fundamental yet challenging task in human-robot collaboration. It requires handling dynamic environments and a wide variety of objects and de
- DexGraspNet: A Large-Scale Robotic Dexterous Grasp Dataset for General Objects Based on Simulation (2022): Robotic dexterous grasping is the first step to enable human-like dexterous object manipulation and thus a crucial robotic technology. However, dexterous grasping is much more under-explored than obje
- Attribute-Based Robotic Grasping with One-Grasp Adaptation (2021): Robotic grasping is one of the most fundamental robotic manipulation tasks and has been actively studied. However, how to quickly teach a robot to grasp a novel target object in clutter remains challe
- Dexterous Grasp Transformer (2024): In this work, we propose a novel discriminative framework for dexterous grasp generation, named Dexterous Grasp TRansformer (DGTR), capable of predicting a diverse set of feasible grasp poses by proce
- FunGrasp: Functional Grasping for Diverse Dexterous Hands (2024): Functional grasping is essential for humans to perform specific tasks, such as grasping scissors by the finger holes to cut materials or by the blade to safely hand them over. Enabling dexterous robot
- DEFT: Dexterous Fine-Tuning for Real-World Hand Policies (2023): Dexterity is often seen as a cornerstone of complex manipulation. Humans are able to perform a host of skills with their hands, from making food to operating tools. In this paper, we investigate these
- DextrAH-RGB: Visuomotor Policies to Grasp Anything with Dexterous Hands (2024): One of the most important, yet challenging, skills for a dexterous robot is grasping a diverse range of objects. Much of the prior work has been limited by speed, generality, or reliance on depth maps
- Dexterous Functional Grasping (2023): While there have been significant strides in dexterous manipulation, most of it is limited to benchmark tasks like in-hand reorientation which are of limited utility in the real world. The main benefi
- DexArt: Benchmarking Generalizable Dexterous Manipulation with Articulated Objects (2023): To enable general-purpose robots, we will require the robot to operate daily articulated objects as humans do. Current robot manipulation has heavily relied on using a parallel gripper, which restrict
- DexH2R: Task-oriented Dexterous Manipulation from Human to Robots (2024): Dexterous manipulation is a critical aspect of human capability, enabling interaction with a wide variety of objects. Recent advancements in learning from human demonstrations and teleoperation have e
- Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models (2018): Model-based reinforcement learning (RL) algorithms can attain excellent sample efficiency, but often lag behind the best model-free algorithms in terms of asymptotic performance. This is especially tr
- A Wearable Robotic Hand for Hand-over-Hand Imitation Learning (2023): Dexterous manipulation through imitation learning has gained significant attention in robotics research. The collection of high-quality expert data holds paramount importance when using imitation lear
- LWA-HAND: Lightweight Attention Hand for Interacting Hand Reconstruction (2022): Recent years have witnessed great success for hand reconstruction in real-time applications such as visual reality and augmented reality while interacting with two-hand reconstruction through efficien

Given the scope and pilot search results, select ONE:

  A) ACCEPT  — scope is well-defined, pilot results are relevant
  B) NARROW  — too broad, suggest max 2 restrictions
  C) BROADEN — too narrow, suggest max 2 expansions
  D) REFRAME — fundamental framing issue, suggest 1 alternative

Reply with the letter, then your reasoning. If B/C/D, also output revised search terms as a JSON array on the last line:
["term1", "term2", ...]
```

## Response

```
**B) NARROW**

The research question is coherent, but the pilot results expose two problems:

1. **Too much noise from general manipulation.** Papers like *Attribute-Based Robotic Grasping*, *LWA-HAND* (AR/VR hand reconstruction), and the 2018 PETS/MBRL paper have no connection to the named simulators, hardware platforms, or multi-finger dexterous grasping. The scope's field boundaries aren't tight enough to filter these out at search time.

2. **Sim-to-real transfer — the most distinctive component of the research question — is entirely absent from the pilot results.** None of the 15 papers address bridging SAPIEN/Isaac Lab to LEAP/Allegro/Shadow. This suggests the search terms underweight that axis. Paradoxically, narrowing the grasping side (require "dexterous" + named hardware OR named simulator) will surface sim-to-real papers that are currently being drowned out by generic grasp-planning results.

**Recommended restrictions:**
- Require co-occurrence of a named simulator (ManiSkill, Isaac Lab, PyBullet, SAPIEN) OR named hardware platform (LEAP, Allegro, Shadow) — this drops general grasping papers while keeping the on-topic ones.
- Require "multi-finger" or "dexterous hand" (not just "dexterous manipulation") to exclude parallel-gripper and cable/tool-use papers that are drifting in.

```json
["dexterous grasping sim-to-real LEAP Allegro Shadow Hand", "ManiSkill Isaac Lab dexterous multi-finger grasp", "anthropomorphic hand grasp dataset simulation benchmark", "dexterous hand reinforcement learning sim-to-real transfer", "multi-finger grasp synthesis SAPIEN PyBullet"]
```
```
