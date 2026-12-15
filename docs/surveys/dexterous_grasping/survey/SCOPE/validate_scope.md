# SCOPE/validate_scope

**Model**: `claude-sonnet-4-6`

---

## Prompt

```
You are reviewing the scope of a literature review against pilot search results.

Current scope:
{"research_question": "What simulation benchmarks, large-scale grasp datasets, and learning algorithms currently support dexterous multi-finger grasping for anthropomorphic robotic hands, and how effectively do sim-to-real transfer methods bridge the gap between simulated environments (SAPIEN/ManiSkill, Isaac Lab, PyBullet) and physical platforms (LEAP, Allegro, Shadow)?", "review_type": "scoping", "field_boundaries": ["dexterous robotic manipulation", "sim-to-real transfer for multi-finger hands", "grasp dataset and benchmark design"], "time_window": "2019-2026"}

Pilot search returned these papers (title + abstract):
- DexGraspNet 2.0: Learning Generative Dexterous Grasping in Large-scale Synthetic Cluttered Scenes (2024): Grasping in cluttered scenes remains highly challenging for dexterous hands due to the scarcity of data. To address this problem, we present a large-scale synthetic benchmark, encompassing 1319 object
- Dexterous Functional Grasping (2023): While there have been significant strides in dexterous manipulation, most of it is limited to benchmark tasks like in-hand reorientation which are of limited utility in the real world. The main benefi
- Real Robot Challenge 2022: Learning Dexterous Manipulation from Offline Data in the Real World (2023): Experimentation on real robots is demanding in terms of time and costs. For this reason, a large part of the reinforcement learning (RL) community uses simulators to develop and benchmark algorithms. 
- DexH2R: A Benchmark for Dynamic Dexterous Grasping in Human-to-Robot Handover (2025): Handover between a human and a dexterous robotic hand is a fundamental yet challenging task in human-robot collaboration. It requires handling dynamic environments and a wide variety of objects and de
- RobustDexGrasp: Robust Dexterous Grasping of General Objects (2025): The ability to robustly grasp a variety of objects is essential for dexterous robots. In this paper, we present a framework for zero-shot dynamic dexterous grasping using single-view visual inputs, de
- ClutterDexGrasp: A Sim-to-Real System for General Dexterous Grasping in Cluttered Scenes (2025): Dexterous grasping in cluttered scenes presents significant challenges due to diverse object geometries, occlusions, and potential collisions. Existing methods primarily focus on single-object graspin
- ADG-Net: A Sim2Real Multimodal Learning Framework for Adaptive Dexterous Grasping (2025): In this article, a novel simulation-to-real (sim2real) multimodal learning framework is proposed for adaptive dexterous grasping and grasp status prediction. A two-stage approach is built upon the Isa
- An overview of learning-based dexterous grasping: recent advances and future directions (2025): 
- FunGrasp: Functional Grasping for Diverse Dexterous Hands (2025): Functional grasping is essential for humans to perform specific tasks, such as grasping scissors by the finger holes to cut materials or by the blade to safely hand them over. Enabling dexterous robot
- Language-Guided Dexterous Functional Grasping by LLM Generated Grasp Functionality and Synergy for Humanoid Manipulation (2025): Dexterous Functional Grasping (DFG) is the crucial first step for humanoid robots to perform generalized manipulation tasks. However, enabling robots to learn language-guided DFG skills in real-world 
- DGBench: An Open-Source, Reproducible Benchmark for Dynamic Grasping (2022): This paper introduces DGBench, a fully reproducible open-source testing system to enable benchmarking of dynamic grasping in environments with unpredictable relative motion between robot and object. W
- Dexterous Cable Manipulation: Taxonomy, Multi-Fingered Hand Design, and Long-Horizon Manipulation (2025): Existing research that addressed cable manipulation relied on two-fingered grippers, which make it difficult to perform similar cable manipulation tasks that humans perform. However, unlike dexterous 
- DexGraspNet: A Large-Scale Robotic Dexterous Grasp Dataset for General Objects Based on Simulation (2022): Robotic dexterous grasping is the first step to enable human-like dexterous object manipulation and thus a crucial robotic technology. However, dexterous grasping is much more under-explored than obje
- Attribute-Based Robotic Grasping with One-Grasp Adaptation (2021): Robotic grasping is one of the most fundamental robotic manipulation tasks and has been actively studied. However, how to quickly teach a robot to grasp a novel target object in clutter remains challe
- Dexterous Grasp Transformer (2024): In this work, we propose a novel discriminative framework for dexterous grasp generation, named Dexterous Grasp TRansformer (DGTR), capable of predicting a diverse set of feasible grasp poses by proce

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

The scope covers four distinct sub-problems simultaneously (benchmark design, dataset curation, learning algorithms, sim-to-real transfer), and the pilot results reflect that breadth — several retrieved papers are off-axis:

- *DexH2R* (human-to-robot handover), *Dexterous Cable Manipulation*, and *Language-Guided DFG* are downstream task papers, not benchmark/transfer papers.
- *Attribute-Based Robotic Grasping* targets novel-object grasping in clutter, not multi-finger dexterous hands.
- *FunGrasp* / *Dexterous Functional Grasping* represent a coherent but distinct sub-field (task-conditioned grasp selection) that would require its own synthesis.

The differentiating contribution of this review — the named simulators and physical platforms — is barely surfaced in results; only ADG-Net explicitly names Isaac Lab. That suggests the sim-to-real framing is underweighted in the current search terms relative to the general "dexterous grasping" signal.

Two restrictions:

1. **Drop functional/task-conditioned grasping** — exclude papers whose primary contribution is *what* to grasp or *how* to use the object post-grasp; keep only grasp pose feasibility, synthesis, and transfer.
2. **Require an explicit sim-to-real or benchmark/dataset artifact** — papers must contribute a dataset, benchmark, or a demonstrated sim→physical-hardware transfer; pure real-world skill learning and pure survey papers should be excluded unless they are the canonical overview.

```json
["dexterous grasping sim-to-real LEAP Allegro Shadow hand", "dexterous grasp dataset benchmark simulation SAPIEN ManiSkill Isaac", "multi-finger grasp synthesis transfer anthropomorphic hand reinforcement learning", "dexterous hand grasping benchmark evaluation simulation physical robot"]
```
```
