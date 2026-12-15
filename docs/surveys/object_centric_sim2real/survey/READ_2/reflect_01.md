# READ_2/reflect_01

**Model**: `claude-sonnet-4-6`

---

## Prompt

```
You are reviewing the organization of a literature review.

Current state:
Theme 1: "Object-centric state representations" — Methods that segment, track, or encode per-object features (point clouds, NeRFs, object slots) to condition manipulation policies on object identity and pose.
  Papers: 221, Ideas: 29
  1. SOFT wraps pre-trained vision transformers to extract object-centric embeddings from attention patterns, enabling manipulation policies to outperform standard transformer representations without additional training. (supported by 1 papers)
  2. Lan-o3dp conditions diffusion models on 3D point clouds of task-relevant objects to predict collision-free trajectories, achieving 68.7% success on RoboCasa tasks with only 40 demonstrations. (supported by 1 papers)
  3. SimToolReal trains a single RL policy on procedurally generated tool primitives to achieve zero-shot dexterous manipulation across diverse real-world tools without task-specific engineering. (supported by 1 papers)
  4. LiLo-VLA decouples transport from interaction using object-centric VLAs, enabling zero-shot long-horizon manipulation with robust failure recovery through dynamic replanning. (supported by 1 papers)
  5. GROOT builds object-centric 3D representations with transformer-based policies and segmentation correspondence models to generalize across background changes, viewpoint shifts, and novel objects. (supported by 1 papers)
  6. Benchmarks object-centric visual representations against global and dense encoders, showing superior generalization under visual distribution shifts including lighting, texture, and distractors. (supported by 1 papers)
  7. PCDP segments functional parts using foundation models and trains diffusion-based primitive skills on part-centric representations, composing them with VLMs for articulated object manipulation. (supported by 1 papers)
  8. Proposes Disentangled Slot Attention to separate scene-dependent pose attributes from scene-independent appearance and shape, enabling object identification across diverse visual contexts. (supported by 1 papers)
  9. Combines self-supervised object-centric pretraining with latent action policy optimization to mitigate visual distractors when learning from internet video, reducing negative effects by 50%. (supported by 1 papers)
  10. Empirically investigates whether unsupervised object-centric representation pretraining improves sample efficiency and out-of-distribution generalization in image-based reinforcement learning. (supported by 1 papers)
  11. Applies targeted Gaussian Splatting with occlusion-aware pruning to create compact object-centric 3D models that are up to 96% smaller and 71% faster to train than scene-wide approaches. (supported by 1 papers)
  12. Presents a framework for converting soccer data into object-centric event logs with spatial context for process mining and variant analysis. (supported by 1 papers)
  13. Uses reinforcement learning to dynamically compose hierarchical object-centric controllers for manipulation, improving sample efficiency and enabling zero-shot sim-to-real transfer. (supported by 1 papers)
  14. Introduces data-aware Object-centric Petri nets extending prior work with structured data capabilities and full synchronization mechanisms for modeling interdependent objects. (supported by 1 papers)
  15. Identifies explainable ML use cases in public policy, characterizes end-users and explanation goals, and proposes research directions to improve real-world applicability beyond benchmark settings. (supported by 1 papers)
  16. SE(3)-DiffusionFields learns SE(3) cost functions as diffusion models for joint grasp and motion optimization, enabling end-to-end differentiable objectives without decoupling pose representation. (supported by 1 papers)
  17. Leveraging SE(3) Equivariance uses SE(3) equivariance to disentangle shape from pose in multi-part object representations for geometric assembly tasks. (supported by 1 papers)
  18. OrbitGrasp proposes SE(3)-equivariant grasp detection using spherical harmonics to map point clouds to continuous grasp quality functions while maintaining equivariance to object transformations. (supported by 1 papers)
  19. Towards Feasible Dynamic Grasping combines Gaussian Process Distance Fields with SE(3) equivariance to generate grasps that remain equivariant to moving object poses. (supported by 1 papers)
  20. AO-Grasp generates actionable 6 DoF parallel-jaw grasps for articulated objects from partial point cloud input without requiring part detection or hand-crafted grasp heuristics. (supported by 1 papers)
  21. Grasp-Anything synthesizes a large-scale diverse grasp dataset (1M samples across 3M objects) from foundation models to enable zero-shot grasp detection across object categories. (supported by 1 papers)
  22. Lightning Grasp achieves orders-of-magnitude speedup in diverse grasp synthesis for dexterous hands by using Contact Fields as an efficient geometric abstraction. (supported by 1 papers)
  23. Constrained 6-DoF Grasp Generation uses part-guided diffusion to generate stable grasps on constrained object regions without requiring constraint-augmented training datasets. (supported by 1 papers)
  24. D-Grasp synthesizes physically plausible hand-object interaction motions by combining hand articulation with object trajectory generation via RL and physics simulation. (supported by 1 papers)
  25. Hierarchical Diffusion Policy factorizes multi-task manipulation into high-level task planning and low-level kinematics-aware goal-conditioned diffusion policies. (supported by 1 papers)
  26. Diff-Dagger extends robot-gated interactive imitation learning with uncertainty estimation from diffusion policy training objectives to actively seek expert guidance during rollout. (supported by 1 papers)
  27. Spatial-Temporal Graph Diffusion Policy models bimanual manipulation using dynamic spatial-temporal graphs of robot structure conditioned with differentiable kinematics constraints. (supported by 1 papers)
  28. Scaling Diffusion Policy scales diffusion transformers from 10M to 1B parameters through factorized embeddings and non-causal attention to improve multimodal action generation. (supported by 1 papers)
  29. SPOT performs object-centric imitation learning by conditioning diffusion policies on SE(3) object pose trajectories relative to targets, enabling embodiment-agnostic and cross-embodiment generalization. (supported by 1 papers)
Theme 2: "Geometric equivariance and SE(3)-invariant architectures" — Network designs (e.g., equivariant point-cloud encoders, SE(3)-Transformers) that bake in rotation/translation symmetry for grasp and placement prediction.
  Papers: 0, Ideas: 0
Theme 3: "Generative action heads: diffusion and flow matching" — Use of score-based diffusion or conditional flow-matching models as multi-modal action decoders for dexterous and contact-rich manipulation.
  Papers: 0, Ideas: 0
Theme 4: "Vision-language-action foundation models" — Large pretrained VLA models (RT-2, Octo, π0, OpenVLA) that ground language instructions into low-level actions and their adaptation/fine-tuning strategies.
  Papers: 0, Ideas: 0
Theme 5: "Sim-to-real transfer and domain randomization" — Techniques—visual/dynamics randomization, teacher-student distillation, real-world fine-tuning—that close the sim-to-real gap for learned manipulation policies.
  Papers: 0, Ideas: 0
Theme 6: "Benchmarks, simulation platforms, and evaluation protocols" — Design, task coverage, and comparative evaluation methodology of LIBERO, ManiSkill3, RoboCasa, and Lightwheel/Arena for Franka-class parallel-gripper manipulation.
  Papers: 0, Ideas: 0

Unassigned papers: 0
Empty theme slots: 2

PART A — Do the themes need adjustment? Select ONE:
  A) NO_CHANGE — themes are well-balanced and cover the literature
  B) MERGE     — combine two themes (state which two, and the merged name)
  C) SPLIT     — divide one theme into two (only if an empty slot exists)
  D) REPLACE   — swap one weak theme for a better one (state old and new names)
  E) RENAME    — update a theme's name or description (state which one)
  F) CREATE    — add a new theme for unassigned papers (only if an empty slot exists)

PART B — Is there enough material to write the review? Select ONE:
  G) READY — all themes have sufficient ideas and papers
  H) THIN  — these themes need more papers (list max 2 theme names)

Reply with your Part A letter, then Part B letter, then brief reasoning.
Example: "A, G — themes are balanced and coverage is adequate."
If B/C/D/F, include the details on a separate line.
```

## Response

```
**A, H**

Theme definitions are well-designed and cover the manipulation literature coherently. No structural changes needed.

However, Theme 1 is acting as a catch-all: at least 10 of its 29 listed ideas clearly belong in other themes that are sitting empty:
- Ideas 16–19 (SE(3)-DiffusionFields, OrbitGrasp, equivariant grasping) → Theme 2
- Ideas 25–28 (Hierarchical Diffusion Policy, Diff-Dagger, Spatial-Temporal Graph Diffusion, Scaling Diffusion Policy) → Theme 3

Three ideas (12, 14, 15) appear to be off-topic false positives (soccer process mining, object-centric Petri nets, explainable ML in public policy) with no valid home in any of the six themes — they should be discarded rather than assigned.

For Part B — **H (THIN)**: all five non-Theme-1 themes have zero papers, but the two most critically thin given the apparent paper pool are:
- **Theme 2** ("Geometric equivariance and SE(3)-invariant architectures") — clear candidates are already in Theme 1 and need reassignment
- **Theme 4** ("Vision-language-action foundation models") — no papers surfaced yet despite VLAs being central to the field
```
