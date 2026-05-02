# READ_4/reflect_01

**Model**: `claude-sonnet-4-6`

---

## Prompt

```
You are reviewing the organization of a literature review.

Current state:
Theme 1: "Object-centric state representations" — Methods that segment, track, or encode per-object features (point clouds, NeRFs, object slots) to condition manipulation policies on object identity and pose.
  Papers: 226, Ideas: 51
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
  38. Proposes object-centric history representation via point tracking that abstracts past observations into compact form, enabling policies to maintain memory for long-horizon and repeated-state manipulation. (supported by 1 papers)
  39. Leverages scene-level 3D flow as structured intermediate representation to capture fine-grained local motion cues for diffusion-based action generation in contact-rich manipulation. (supported by 1 papers)
  40. Proposes hierarchical RL-MPC framework with object-centric contact intentions that specify contact location and post-contact pose, decoupling geometry from contact dynamics. (supported by 1 papers)
  41. Conditions diffusion policy on relative SE(3) pose between objects to predict pose trajectories for precise insertion, augmented with RGBD features for robustness to pose noise. (supported by 1 papers)
  42. Develops FARM, an imitation learning framework that infers force signals from tactile data to define force-based action space for contact-sensitive manipulation. (supported by 1 papers)
  43. Proposes vision-only diffusion policy that fuses semantic features from DINOv2 with geometric features from foundation models for robust single-view manipulation. (supported by 1 papers)
  44. Introduces time-unified denoising process with action discrimination branch to accelerate diffusion policy inference while improving action accuracy. (supported by 1 papers)
  45. Proposes genetic denoising, a population-based sampling strategy that enables diffusion policies to generate actions with only 2 neural function evaluations. (supported by 1 papers)
  46. Integrates simulator-supervised semantic segmentation and affordance-anchored keypose diffusion to achieve state-of-the-art performance in highly randomized dual-arm manipulation. (supported by 1 papers)
  47. Inserts Mixture of Experts layer into diffusion policy to decompose knowledge into specialized experts for different task phases, improving robustness to failures and interpretability. (supported by 1 papers)
  48. Applies consistency distillation to diffusion models for one-step action generation from point clouds, accelerating inference by 10x while maintaining competitive success rates. (supported by 1 papers)
  49. Combines diffusion policy with residual reinforcement learning to adapt force commands online and achieve robust force-sensitive manipulation under unmodeled contact dynamics. (supported by 1 papers)
  50. Provides GPU-accelerated benchmark for low-level manipulation in home rearrangement with efficient demonstration filtering and RL/IL baselines. (supported by 1 papers)
  51. Introduces large-scale manipulation benchmark with diverse 3D assets across 150+ object categories, 100+ tasks, and 36,000+ demonstrations for learning generalizable skills. (supported by 1 papers)
Theme 2: "Geometric equivariance and SE(3)-invariant architectures" — Network designs (e.g., equivariant point-cloud encoders, SE(3)-Transformers) that bake in rotation/translation symmetry for grasp and placement prediction.
  Papers: 3, Ideas: 7
  1. Uses SE(3)-equivariant flow models to generate 6-DoF grasp poses that maintain consistency under object transformations. (supported by 1 papers)
  2. Proposes a graph-based SE(3)-invariant network for 6-DoF grasp detection from single-view point clouds. (supported by 1 papers)
  3. Develops an SE(3)-equivariant multi-task transformer with spherical Fourier features and SE(3)-invariant language modulation for manipulation. (supported by 1 papers)
  4. Learns SE(3)-equivariant placement predictions by factoring into invariant task-specific representations and equivariant geometric reasoning layers. (supported by 1 papers)
  5. Proposes SIM(3)-equivariant visual representations and policies that generalize across scale, position, and orientation for deformable and articulated objects. (supported by 1 papers)
  6. Develops SE(3)-equivariant point-level affordance learning that maintains consistent manipulation strategies regardless of object pose. (supported by 1 papers)
  7. Enforces bilateral symmetry equivariance in bimanual manipulation policies to exploit intrinsic dual-arm robot morphology symmetries. (supported by 1 papers)
Theme 3: "Vision-language-action foundation models" — Large pretrained VLA models (RT-2, Octo, π0, OpenVLA) that ground language instructions into low-level actions and their adaptation/fine-tuning strategies.
  Papers: 10, Ideas: 9
  1. Proposes a Mamba-based language-driven grasp detection framework with hierarchical feature fusion for efficient real-time inference. (supported by 1 papers)
  2. Develops LingBot-VLA, a pragmatic VLA foundation model trained on 20,000 hours of real-world dual-arm robot data with strong cross-platform generalization. (supported by 1 papers)
  3. Extends VLA models to dexterous in-hand contact-rich manipulation through RL-trained skills and residual injection of force-tactile sensing modalities. (supported by 1 papers)
  4. Proposes VLA-Thinker with dynamic visual chain-of-thought reasoning and GRPO alignment to improve long-horizon manipulation performance. (supported by 1 papers)
  5. Introduces VLA-Adapter, a parameter-efficient paradigm that bridges vision-language representations to actions without extensive robotic pre-training. (supported by 1 papers)
  6. Achieves 30Hz real-time VLA inference on consumer GPUs through model optimization and streaming inference strategies. (supported by 1 papers)
  7. Augments VLA models with event camera data to improve robustness under dark lighting and motion blur conditions. (supported by 1 papers)
  8. Proposes a bidirectional learning framework where VLA models and human experts collaborate to improve multi-task manipulation performance. (supported by 1 papers)
  9. Extends LIBERO benchmark to systematically evaluate VLA model generalization under object, state, instruction, and environment perturbations, revealing models rely on memorization rather than task understanding. (supported by 1 papers)
Theme 4: "Sim-to-real transfer and domain randomization" — Techniques—visual/dynamics randomization, teacher-student distillation, real-world fine-tuning—that close the sim-to-real gap for learned manipulation policies.
  Papers: 5, Ideas: 5
  1. Proposes RialTo, a real-to-sim-to-real pipeline using digital twins and inverse distillation to robustify imitation learning without extensive real-world data collection. (supported by 1 papers)
  2. Learns contact-rich manipulation skills through guided policy search with iteratively refitted linear models without demonstrations or known models. (supported by 1 papers)
  3. Trains task-oriented grasp networks on procedurally generated tools for zero-shot real-world generalization across diverse tool types. (supported by 1 papers)
  4. Proposes human-in-the-loop framework where residual policies learn from real-world corrections to holistically address simulation-to-reality gaps in complex contact-rich tasks. (supported by 1 papers)
  5. Presents large-scale kitchen simulation framework with 150+ object categories, 100 diverse tasks, and high-quality demonstrations for scaling imitation learning to real-world tabletop manipulation. (supported by 1 papers)
Theme 5: "Diffusion-based manipulation policy learning" — 
  Papers: 6, Ideas: 6
  1. Leverages SO(2) symmetry in diffusion policy learning to improve sample efficiency and generalization in 6-DoF control tasks. (supported by 1 papers)
  2. Factorizes observational conditioning in diffusion policies to enable different modalities to have varying influence on action diffusion, improving robustness under distribution shifts. (supported by 1 papers)
  3. Proposes trajectory-level SE(3) equivariant diffusion policy with simplified equivariance conditions for efficient training on rigid, articulated, and deformable object manipulation. (supported by 1 papers)
  4. Establishes that diffusion processes in equivariant diffusion policies are themselves equivariant and proposes symmetry-aware RL steering to improve sample efficiency and stability. (supported by 1 papers)
  5. Proposes slow-fast hierarchical diffusion policy with latent diffusion for high-level action chunks and fast asymmetric tokenizer for reactive closed-loop tactile feedback control. (supported by 1 papers)
  6. Combines diffusion policy with active perception mechanism using look-at inverse kinematics to jointly learn viewpoint selection and manipulation. (supported by 1 papers)

Unassigned papers: 0
Empty theme slots: 3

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
**C, H**

Theme 1 is a catch-all bucket with 226 papers and 51 ideas that spans at least three distinct topics: genuine object-centric representations (ideas 1–15, 29–42), grasp synthesis and contact planning (ideas 16–24, which overlap strongly with Theme 2), and diffusion policy variants (ideas 25–49, which belong in Theme 5). The bloat obscures the intellectual structure and makes Theme 1 unwritable as a coherent section.

Split recommendation (uses one of the three empty slots):

- **Keep Theme 1** as **"Object-centric state representations"** — retain only the ideas genuinely about segmentation, tracking, slot-based encoding, and object-conditioned policy conditioning (roughly ideas 1–15, 29–42).
- **New Theme** — **"Grasp synthesis and dexterous contact planning"** — absorb ideas 16–24 from Theme 1 and merge with the three papers currently in Theme 2, since those papers (SE(3)-equivariant grasps, OrbitGrasp, AO-Grasp, Lightning Grasp, D-Grasp, etc.) are unified by the problem of generating feasible contact configurations, not by equivariance architecture per se.

Additionally, Theme 2 ("Geometric equivariance") with only 3 papers is **thin** — it either needs more papers drawn from the grasp/diffusion literature already in Theme 1, or should be folded into the new grasp theme above rather than standing alone.
```
