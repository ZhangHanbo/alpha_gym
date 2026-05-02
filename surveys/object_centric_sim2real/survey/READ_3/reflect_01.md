# READ_3/reflect_01

**Model**: `claude-sonnet-4-6`

---

## Prompt

```
You are reviewing the organization of a literature review.

Current state:
Theme 1: "Object-centric state representations" — Methods that segment, track, or encode per-object features (point clouds, NeRFs, object slots) to condition manipulation policies on object identity and pose.
  Papers: 225, Ideas: 37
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
  30. Benchmarks object-centric visual representations against global and dense encoders, demonstrating superior generalization under lighting, texture, and distractor shifts. (supported by 1 papers)
  31. Learns object-centric dexterous manipulation from human motion data through hierarchical policies combining trajectory synthesis with RL-trained finger control for multi-finger robots. (supported by 1 papers)
  32. Surveys embodied learning for object-centric manipulation, categorizing work into perceptual learning, policy learning, and task-oriented learning branches. (supported by 1 papers)
  33. Augments language instructions with object location cues using multimodal LLMs to improve vision-language imitation learning for manipulation tasks. (supported by 1 papers)
  34. Integrates visuomotor policies with task-and-motion planning using object-centric motion primitives for long-horizon bimanual manipulation. (supported by 1 papers)
  35. Maintains temporally consistent object slots through state-space modeling to enable non-Markovian reasoning in sequential manipulation requiring object memory. (supported by 1 papers)
  36. Learns object-specific physical parameters via likelihood-free inference to achieve zero-shot sim-to-real transfer for deformable linear object manipulation. (supported by 1 papers)
  37. Learns object-centric manipulation policies by conditioning transformers on object proposals from pre-trained vision models for robust tabletop manipulation. (supported by 1 papers)
Theme 2: "Geometric equivariance and SE(3)-invariant architectures" — Network designs (e.g., equivariant point-cloud encoders, SE(3)-Transformers) that bake in rotation/translation symmetry for grasp and placement prediction.
  Papers: 3, Ideas: 7
  1. Uses SE(3)-equivariant flow models to generate 6-DoF grasp poses that maintain consistency under object transformations. (supported by 1 papers)
  2. Proposes a graph-based SE(3)-invariant network for 6-DoF grasp detection from single-view point clouds. (supported by 1 papers)
  3. Develops an SE(3)-equivariant multi-task transformer with spherical Fourier features and SE(3)-invariant language modulation for manipulation. (supported by 1 papers)
  4. Learns SE(3)-equivariant placement predictions by factoring into invariant task-specific representations and equivariant geometric reasoning layers. (supported by 1 papers)
  5. Proposes SIM(3)-equivariant visual representations and policies that generalize across scale, position, and orientation for deformable and articulated objects. (supported by 1 papers)
  6. Develops SE(3)-equivariant point-level affordance learning that maintains consistent manipulation strategies regardless of object pose. (supported by 1 papers)
  7. Enforces bilateral symmetry equivariance in bimanual manipulation policies to exploit intrinsic dual-arm robot morphology symmetries. (supported by 1 papers)
Theme 3: "Generative action heads: diffusion and flow matching" — Use of score-based diffusion or conditional flow-matching models as multi-modal action decoders for dexterous and contact-rich manipulation.
  Papers: 1, Ideas: 1
  1. Enhances VLA models with motion image diffusion heads that jointly predict action chunks and optical-flow dynamics for improved motion reasoning. (supported by 1 papers)
Theme 4: "Vision-language-action foundation models" — Large pretrained VLA models (RT-2, Octo, π0, OpenVLA) that ground language instructions into low-level actions and their adaptation/fine-tuning strategies.
  Papers: 8, Ideas: 8
  1. Proposes a Mamba-based language-driven grasp detection framework with hierarchical feature fusion for efficient real-time inference. (supported by 1 papers)
  2. Develops LingBot-VLA, a pragmatic VLA foundation model trained on 20,000 hours of real-world dual-arm robot data with strong cross-platform generalization. (supported by 1 papers)
  3. Extends VLA models to dexterous in-hand contact-rich manipulation through RL-trained skills and residual injection of force-tactile sensing modalities. (supported by 1 papers)
  4. Proposes VLA-Thinker with dynamic visual chain-of-thought reasoning and GRPO alignment to improve long-horizon manipulation performance. (supported by 1 papers)
  5. Introduces VLA-Adapter, a parameter-efficient paradigm that bridges vision-language representations to actions without extensive robotic pre-training. (supported by 1 papers)
  6. Achieves 30Hz real-time VLA inference on consumer GPUs through model optimization and streaming inference strategies. (supported by 1 papers)
  7. Augments VLA models with event camera data to improve robustness under dark lighting and motion blur conditions. (supported by 1 papers)
  8. Proposes a bidirectional learning framework where VLA models and human experts collaborate to improve multi-task manipulation performance. (supported by 1 papers)
Theme 5: "Sim-to-real transfer and domain randomization" — Techniques—visual/dynamics randomization, teacher-student distillation, real-world fine-tuning—that close the sim-to-real gap for learned manipulation policies.
  Papers: 3, Ideas: 3
  1. Proposes RialTo, a real-to-sim-to-real pipeline using digital twins and inverse distillation to robustify imitation learning without extensive real-world data collection. (supported by 1 papers)
  2. Learns contact-rich manipulation skills through guided policy search with iteratively refitted linear models without demonstrations or known models. (supported by 1 papers)
  3. Trains task-oriented grasp networks on procedurally generated tools for zero-shot real-world generalization across diverse tool types. (supported by 1 papers)
Theme 6: "Benchmarks, simulation platforms, and evaluation protocols" — Design, task coverage, and comparative evaluation methodology of LIBERO, ManiSkill3, RoboCasa, and Lightwheel/Arena for Franka-class parallel-gripper manipulation.
  Papers: 1, Ideas: 1
  1. Presents an approach to vision-based tabletop object rearrangement for the OCRTOC2020 competition focusing on practical challenges in cloud-based robotic challenges. (supported by 1 papers)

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
**D, H**

Theme 1 is the dominant problem: at 225 papers / 37 ideas it dwarfs every other theme and has clearly absorbed work that belongs elsewhere. Several ideas in Theme 1 are misrouted — ideas 16–24 (SE(3), grasp pose generation) belong in Theme 2, ideas 25–28 (diffusion/hierarchical policies) belong in Theme 3, and ideas 12, 14, 15 (soccer event logs, Petri nets, explainable public-policy ML) appear to be noise with no relevance to manipulation. Rather than a split (which addresses scale but not misrouting), the stronger fix is a REPLACE on Theme 6.

**REPLACE** — swap Theme 6 "Benchmarks, simulation platforms, and evaluation protocols" (1 paper, clearly underpowered and already covered by Theme 1 adjacency) with **"Task-and-motion planning and long-horizon decomposition"** — covering ideas already present in Theme 1 (ideas 4, 25, 34) plus the misrouted diffusion-hierarchy papers (25–28). This consolidates a coherent sub-area into a proper theme, trims Theme 1 to a defensible scope, and makes productive use of one empty slot. The other empty slot should absorb the truly off-topic ideas (12, 14, 15) as an exclusion pass rather than a new theme.

**H** — two themes need more papers:
- "Generative action heads: diffusion and flow matching" (1 paper / 1 idea) — this is one of the most active areas in recent manipulation literature and should anchor many more papers
- "Sim-to-real transfer and domain randomization" (3 papers / 3 ideas) — thin relative to the importance of the topic; the misrouted sim-to-real work currently buried in Theme 1 (idea 3, 36) should be moved here
```
