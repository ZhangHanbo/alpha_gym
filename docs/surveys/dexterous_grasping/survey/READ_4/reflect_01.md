# READ_4/reflect_01

**Model**: `claude-sonnet-4-6`

---

## Prompt

```
You are reviewing the organization of a literature review.

Current state:
Theme 1: "Simulation Benchmarks for Dexterous Grasping" — Comparison of benchmark suites (DexArt, DexterousHands, HANDFUL, DexH2R) across task diversity, physics fidelity, hand morphologies, and standardized evaluation protocols
  Papers: 230, Ideas: 34
  1. Introduces DGBench, a reproducible open-source testing system for benchmarking dynamic grasping with a multi-camera eye-in-hand perception system that improves success rates over traditional camera configurations. (supported by 1 papers)
  2. Proposes a taxonomy of dexterous cable manipulation tasks and designs a novel five-fingered hand with two symmetric thumb-index configurations and 25 DoF using teleoperated data collection. (supported by 1 papers)
  3. Introduces DexArt, a benchmark for dexterous manipulation of articulated objects using 3D representation learning with reinforcement learning to evaluate generalization on unseen objects. (supported by 1 papers)
  4. Proposes ManiSkill, a manipulation benchmark in full-physics simulation with diverse 3D assets exhibiting intra-class topological variation, ego-centric RGB-D/point cloud observation, and 36,000 demonstrations. (supported by 1 papers)
  5. Introduces the ManiSkill-ViTac Challenge 2025 focusing on contact-rich manipulation learning with tactile-vision fusion and tactile sensor design across three independent tracks. (supported by 1 papers)
  6. Proposes a flexible tactile sensor with 0.2N resolution and 1.5% repeatability error, demonstrating >95% object classification accuracy via neural network-based force decoupling for dexterous hand manipulation. (supported by 1 papers)
  7. Develops a multimodal flexible tactile sensor with ultrasensitive slip detection (0.05 mm/s) and proposes a tactile-visual fusion architecture enabling dexterous household robotic tasks including fragile object handling. (supported by 1 papers)
  8. Synthesizes findings on flexible tactile sensor technologies (conductive rubber, piezoelectric, capacitive) with slip detection via Discrete Wavelet Transform for real-time grip adjustment in dexterous manipulation. (supported by 1 papers)
  9. Introduces SpikeATac, a multimodal tactile finger with PVDF dynamic sensing and capacitive static sensing, enabling dexterous in-hand manipulation of fragile objects through reinforcement learning with tactile rewards. (supported by 1 papers)
  10. Develops a framework combining Cartesian-space arm-hand control, tactile-based 3D deformable object pose estimation, and task-specific motion design for robust in-hand sliding of deformable linear objects. (supported by 1 papers)
  11. Designs a flexible tactile sensing array with floating electrode structure for multidimensional force sensing and incipient slip detection using empirical mode decomposition with high sensitivity in normal and tangential directions. (supported by 1 papers)
  12. Introduces a fluidic soft gripper based on hemispherical shell buckling that combines passive tactile sensing with dexterous manipulation capabilities for delicate objects in confined and underwater environments. (supported by 1 papers)
  13. Proposes a dexterous hand grasping strategy combining proximity sensing for safe grasp point detection with contact-based slip signal detection using covariance matrix analysis for unknown objects. (supported by 1 papers)
  14. Develops ContactDexNet using contact semantic conditional variational autoencoder and PointNetGPD++ evaluator to generate multi-fingered grasps in cluttered scenes, achieving 81% single-object and 76.7% clutter success rates. (supported by 1 papers)
  15. Develops CuRobo, a GPU-accelerated library for collision-free motion generation achieving 50ms trajectory planning and 7000+ inverse kinematics queries per second using parallel optimization with noisy line search. (supported by 1 papers)
  16. Proposes UniDexGrasp++ combining Geometry-aware Curriculum Learning and iterative Generalist-Specialist Learning to train a universal dexterous grasping policy achieving 85.4% train and 78.2% test success across thousands of objects. (supported by 1 papers)
  17. Proposes a two-stage dexterous grasping pipeline combining grasp pose generation with goal-conditioned policy execution using state canonicalization and curriculum learning, achieving 60%+ success on thousands of object instances. (supported by 1 papers)
  18. Develops AnyGrasp with dense spatial-temporal supervision and center-of-mass awareness for parallel gripper grasping, achieving 93.3% success rate in bin clearing and dynamic grasping scenarios. (supported by 1 papers)
  19. Proposes ISAGrasp, which leverages implicit generative models to deform object meshes and demonstrated grasps for creating diverse synthetic training data enabling 79% real-world success with Allegro hand. (supported by 1 papers)
  20. Proposes domain randomization-enhanced depth simulation (DREDS) and SwinDRNet for depth restoration on specular and transparent objects, improving downstream grasping performance on real-world scenes. (supported by 1 papers)
  21. Proposes HGC-Net for predicting dense anthropomorphic hand grasp configurations in clutter from point clouds, trained on synthetic data with 179 objects and demonstrating 78%+ clearing performance. (supported by 1 papers)
  22. Proposes dynamic grasp synthesis using reinforcement learning with hierarchical decomposition into low-level grasping and high-level motion planning for generating human-like hand-object manipulation sequences. (supported by 1 papers)
  23. Proposes graspness as a geometry-based quality metric for identifying graspable areas in clutter and GSNet neural network for efficient grasp filtering, achieving 30+ AP improvement on GraspNet-1Billion benchmark. (supported by 1 papers)
  24. Proposes DepthGrasp, a GAN-based depth completion method using spectral residual blocks and self-attention for transparent objects, improving grasping performance on ClearGrasp dataset. (supported by 1 papers)
  25. Proposes a fast and differentiable force closure estimator enabling millisecond-scale grasp synthesis with diverse and physically stable grasps across arbitrary hand structures without training data. (supported by 1 papers)
  26. Proposes modeling hand-object contact consistency to encourage alignment between hand contact points and object contact regions, with self-supervised test-time adaptation for improved generalization on unseen objects. (supported by 1 papers)
  27. Proposes joint multi-task learning of grasp affordance and 3D reconstruction using implicit neural representations, achieving state-of-the-art cluttered scene grasping with 10%+ improvement. (supported by 1 papers)
  28. Proposes an end-to-end network generating 6-DoF parallel-jaw grasps by treating point cloud points as grasp contacts, achieving 90%+ success in cluttered bin clearing with 50% lower failure rate. (supported by 1 papers)
  29. DDGC proposes a fast generative multi-finger grasp sampling method using coarse-to-fine collision detection to synthesize high-quality grasps in cluttered scenes from RGB-D images. (supported by 1 papers)
  30. VGN predicts 6-DOF grasp quality, orientation, and opening width directly from TSDF volumetric representation with 10ms planning time and 92% real-world clutter clearing success. (supported by 1 papers)
  31. GraspNet-1Billion releases a large-scale grasp benchmark with 97,280 RGB-D images containing over one billion grasp poses and an analytic evaluation system aligned with real-world experiments. (supported by 1 papers)
  32. Deep Differentiable Grasp Planner presents an end-to-end differentiable algorithm for high-DOF gripper grasping using automatic differentiation of forward kinematics, collision terms, and Q1 grasp metrics. (supported by 1 papers)
  33. 6-DOF GraspNet formulates grasp generation as sampling with a VAE-based grasp sampler and refinement networks taking 3D point clouds as input, achieving 88% success rate on diverse objects. (supported by 1 papers)
  34. Multi-View Picking uses an active perception approach to select informative viewpoints based on grasp pose estimate distributions, reducing occlusion uncertainty and achieving 80% grasp success. (supported by 1 papers)
Theme 2: "Large-Scale Grasp Datasets" — Construction methodology, scale, and coverage of datasets like DexGraspNet 2.0 and Dex1B for training and evaluating dexterous grasp policies
  Papers: 24, Ideas: 24
  1. Presents a large-scale synthetic benchmark with 1,319 objects and 427 million grasps, proposes a two-stage diffusion-based method conditioned on local geometry, and demonstrates 90.7% zero-shot sim-to-real success rate. (supported by 1 papers)
  2. Introduces DexH2R, a comprehensive real-world human-to-robot handover dataset collected via teleoperation with diverse objects and motion patterns, and proposes DynamicGrasp method with baseline comparisons. (supported by 1 papers)
  3. Presents a large-scale dexterous grasp dataset with 1.32 million grasps for 5,355 objects using a differentiable force closure estimator, validated in Isaac Gym and outperforming prior datasets. (supported by 1 papers)
  4. Leverages foundation models to generate Grasp-Anything, a large-scale dataset with 1M samples across 3M+ objects enabling zero-shot grasp detection on vision-based tasks. (supported by 1 papers)
  5. Introduces AO-Grasp, a method and dataset for generating 6-DoF grasps on articulated objects without hand-designed heuristics, containing 78K synthetic grasps validated on real-world scenes. (supported by 1 papers)
  6. Introduces DG16M, a large-scale dataset of 16 million dual-arm grasps evaluated under force-closure constraints, with a benchmark of 300 objects and a Dual-Arm Grasp Classifier outperforming baselines. (supported by 1 papers)
  7. Proposes a method to generate Jacquard, a large-scale synthetic grasp dataset from ShapeNet with RGB-D images and ground truth grasp annotations demonstrating superior generalization over human-labeled data. (supported by 1 papers)
  8. Contributes GraspNet, a large-scale grasp pose detection dataset with 87K RGBD images containing 370 million grasp poses and an evaluation system that aligns with real-world experiments. (supported by 1 papers)
  9. Introduces DexVLG, a large Vision-Language-Grasp model trained on 170 million dexterous grasp poses (DexGraspNet 3.0) for instruction-aligned functional grasping with zero-shot generalization capabilities. (supported by 1 papers)
  10. Introduces ACRONYM, a dataset of 17.7 million parallel-jaw grasps across 8,872 objects from physics simulation, showing significant grasp performance improvements when used to train state-of-the-art algorithms. (supported by 1 papers)
  11. Proposes a large-scale tableware grasp dataset with 45 million grasp poses and 1 million RGBD images, and introduces RGBD-FGN, a multi-modal fusion network for stable grasping of flat objects. (supported by 1 papers)
  12. Presents REGRAD, a dataset for relational grasping with annotations of object poses, segmentations, grasps, and relationships in both 2D images and 3D point clouds for target-driven relational grasping tasks. (supported by 1 papers)
  13. Presents GraspClutter6D, a large-scale real-world dataset with 1,000 highly cluttered scenes (14.1 objects/scene, 62.6% occlusion), 9.3B feasible grasps, and benchmarks state-of-the-art segmentation and grasp detection methods. (supported by 1 papers)
  14. Introduces HILO, a large-scale dataset of 253 real-world objects and 288 diverse scenes with dual-resolution approach combining high-resolution object scans and low-resolution cluttered scenes for benchmarking grasping algorithms. (supported by 1 papers)
  15. Proposes Diffusion-Suction, reformulating suction grasp prediction as conditional generation using diffusion models, and introduces Parcel-Suction-Dataset with 25K cluttered scenes and 410M annotated suction grasp poses. (supported by 1 papers)
  16. Introduces DexGYSNet, a language-guided dexterous grasp dataset with hand-object interaction retargeting and LLM-assisted annotation, enabling generation of intent-aligned high-quality diverse grasps from natural language instructions. (supported by 1 papers)
  17. Releases Get a Grip, an open-source dataset of 3.5M grasps on 4.3K objects with RGB, point clouds, and NeRF data, demonstrating that vision-based grasp evaluators at scale outperform generative and analytic baselines. (supported by 1 papers)
  18. Presents Grasp'D-1M, a large-scale dataset of one million multi-finger grasps synthesized via differentiable simulation achieving 10-20x speedup over prior simulators and enabling substantial improvements in vision-based grasping performance. (supported by 1 papers)
  19. Presents UniDex suite with 50K robot-centric trajectories across eight dexterous hands derived from egocentric human videos, a unified action space (FAAS) for cross-hand transfer, and UniDex-VLA policy achieving 81% average task progress. (supported by 1 papers)
  20. OmniDexVLG presents a semantic-rich dexterous grasp generation framework with taxonomy-guided sampling, functional affordance contact point sampling, and multimodal Vision Language Grasping generation. (supported by 1 papers)
  21. RoboAfford introduces a dataset with 819,987 images and 1.9 million QA annotations for learning object affordance recognition, object affordance prediction, and spatial affordance localization in robot manipulation. (supported by 1 papers)
  22. AffordPose presents a large-scale dataset of 26.7K hand-object interactions with part-level affordance labels and manually adjusted hand poses revealing affordance-driven hand arrangement patterns. (supported by 1 papers)
  23. OpenEgo releases a multimodal egocentric manipulation dataset with 1107 hours of video across 290 tasks, standardized hand-pose annotations, and timestamped action primitives for dexterous manipulation learning. (supported by 1 papers)
  24. 3DAffordSplat introduces the first large-scale 3DGS-specific affordance dataset with 23,677 Gaussian instances and a novel AffordSplatNet model achieving robust generalization in affordance reasoning. (supported by 1 papers)
Theme 3: "Learning Algorithms for Multi-Finger Control" — RL (PPO, SAC, model-based), imitation learning from human demonstrations, and generative/diffusion-based grasp synthesis methods applied to high-DoF hands
  Papers: 47, Ideas: 34
  1. Describes the Real Robot Challenge 2022, a competition where participants learned dexterous manipulation tasks from offline real-robot datasets on seven TriFinger platforms, presenting winning methods and benchmarks. (supported by 1 papers)
  2. Proposes SayFuncGrasp, an LLM-based framework for language-guided dexterous functional grasping that synthesizes versatile grasp poses using inferred grasp functionality and hand synergies. (supported by 1 papers)
  3. Introduces an end-to-end learning method for attribute-based grasping using gated-attention fusion of workspace images and query text, with one-grasp adaptation capability on novel objects. (supported by 1 papers)
  4. Proposes DGTR, a transformer-based discriminative framework that formulates dexterous grasp generation as a set prediction task with dynamic-static matching training and adversarial-balanced test-time adaptation. (supported by 1 papers)
  5. Proposes DEFT, an approach combining human-driven priors executed on real robots with efficient online fine-tuning for learning dexterous manipulation on soft, deformable objects. (supported by 1 papers)
  6. Proposes PETS, a model-based reinforcement learning algorithm using uncertainty-aware dynamics models and sampling-based uncertainty propagation for sample-efficient learning matching model-free asymptotic performance. (supported by 1 papers)
  7. Presents HIRO Hand, a wearable dexterous robotic hand for collecting high-quality expert data with direct force feedback, enabling imitation learning of grasping and in-hand manipulation behaviors. (supported by 1 papers)
  8. Introduces VIHE, a method that autoregressively refines manipulation actions by conditioning on virtual in-hand rendered views from action predictions, achieving state-of-the-art on 18 RLBench tasks. (supported by 1 papers)
  9. Presents Lightning Grasp, a procedural grasp synthesis algorithm using Contact Fields that achieves orders-of-magnitude speedups and enables unsupervised grasp generation for irregular tool-like objects. (supported by 1 papers)
  10. Proposes CGDF, a diffusion-based grasp generative model using part-guided diffusion to generate dense grasps on constrained regions of complex objects without augmented datasets. (supported by 1 papers)
  11. Presents Multi-FinGAN, a fast generative coarse-to-fine multi-finger grasp sampling method that synthesizes high-quality grasps from RGB-D images in one second with 20-30x speedup over baselines. (supported by 1 papers)
  12. Proposes an efficient representation for multi-finger grasping enabling training on hundreds to thousands of real-world samples, achieving 78.64% success with 500 grasp attempts and 87% with 4500 attempts. (supported by 1 papers)
  13. Develops an optimization-based approach to transfer human grasp demonstrations to multi-fingered grippers, producing robotic grasps that mimic human hand orientation and contact patterns while preventing interpenetration. (supported by 1 papers)
  14. Proposes CP-DRL, a curriculum reinforcement learning framework that leverages approximated Structural Causal Model differences from interaction data to balance task novelty and agent learnability for efficient skill acquisition. (supported by 1 papers)
  15. Analyzes significance of retargeting objectives through comprehensive formulation and ablation studies on kinematic posture and real-world teleoperated dexterous manipulation tasks. (supported by 1 papers)
  16. Proposes data-driven retargeting learning a joint 3D motion manifold mapping human hand movements, robot actions, and object movements to bridge embodiment gaps in dexterous manipulation. (supported by 1 papers)
  17. Proposes SPIDER, a physics-based retargeting framework transforming kinematic-only human demonstrations to dynamically feasible robot trajectories using physics sampling with curriculum-style virtual contact guidance, generating 2.4M frames of robot data. (supported by 1 papers)
  18. Proposes active vision approach generating candidate dexterous grasps from partial object reconstruction, then optimizing viewpoints for surface reconstruction and grasp safety, achieving 80.4% success rate. (supported by 1 papers)
  19. Proposes GrainGrasp using per-fingertip contact maps and point-cloud-based optimization for fine-grained dexterous grasp generation without requiring complete mesh information. (supported by 1 papers)
  20. Proposes teleoperation system with 20-DoF anthropomorphic hand and optimization-based retargeting for real-time reproduction of human hand motions and high-quality demonstration data generation. (supported by 1 papers)
  21. Proposes force-aware contact representation and stability constraints for stable grasp generation with explicit contact force predictions, improving stability metrics by 20%. (supported by 1 papers)
  22. Proposes GraspLDM, a generative framework using diffusion models in VAE latent space for efficient 6-DoF grasp synthesis with task-specific fine-tuning and sim-to-real transfer. (supported by 1 papers)
  23. Proposes unified framework for task-oriented hand pose synthesis by minimizing disparity between desired Task Wrench Space and achievable Grasp Wrench Space, covering force-closure and non-prehensile tasks. (supported by 1 papers)
  24. An affordable teleoperation system using Leap Motion tracking and vibrotactile feedback demonstrates that haptic feedback improves performance and reduces cognitive load in dexterous in-hand manipulation tasks. (supported by 1 papers)
  25. Evaluation of hand-tracking systems compares accuracy of VRFree, Manus VR, and Leap Motion for capturing hand joint angles and fingertip positions across varying hand orientations and sensor distances. (supported by 1 papers)
  26. EPDG presents a low-cost imitation learning system combining Kinova Gen2 with LEAP Hand and VR teleoperation, using diffusion policy to learn dexterous grasping from limited demonstrations with systematic factor analysis. (supported by 1 papers)
  27. Bimanual teleoperation architecture with 3D-printed anthropomorphic hybrid grippers and Leap Motion tracking demonstrates effective handling of complex manipulation tasks including 5.2 kg object grasping. (supported by 1 papers)
  28. Multi-Finger Grasping with BC and SAC combines behavioral cloning from 50 teleoperated demonstrations with SAC fine-tuning in PyBullet, achieving 60%+ success on held-out objects with pose-driven control. (supported by 1 papers)
  29. DIH-Tele framework enables multiobject manipulation using a tactile dexterous hand with imitation learning based on discrete control space and fused multimodal training for in-hand counting and selective removal tasks. (supported by 1 papers)
  30. Selective Contrastive Learning uses cross-perspective analysis via CLIP to identify action-associated objects and excavate part-level affordance cues from third-person demonstrations without pixel-level annotations. (supported by 1 papers)
  31. DORA leverages object affordance maps to generate semantically meaningful grasp pose candidates as RL constraints, achieving 15.4% average improvement in task success across cube grasping, jug grasping, and hammer use. (supported by 1 papers)
  32. GAAF-Dex learns granularity-aware affordance features from weakly supervised human-object interactions to locate functional affordance regions and predict dexterous grasp gestures for tool-based manipulation. (supported by 1 papers)
  33. DemoFunGrasp factorizes functional grasping into grasping style and affordance components and reformulates RL as one-step demonstration editing, enabling generalization to unseen object-affordance-style combinations. (supported by 1 papers)
  34. GIFT discovers visual affordances from goal-directed interactions with procedurally generated tools using sampling-based contact data, then trains self-supervised prediction models for novel tool instances. (supported by 1 papers)
Theme 4: "Sim-to-Real Transfer for Dexterous Hands" — Domain randomization, system identification, teacher-student distillation, and tactile-informed methods enabling policies trained in simulation to deploy on LEAP, Allegro, and Shadow hands
  Papers: 16, Ideas: 15
  1. Proposes a modular approach combining affordance learning from human data with low-level policies trained in simulation using eigengrasps to reduce search space and achieve functional grasping. (supported by 1 papers)
  2. Presents RobustDexGrasp, a framework for zero-shot dynamic dexterous grasping using hand-centric shape representation and privileged teacher policy with mixed curriculum learning achieving 94.6% real-world success. (supported by 1 papers)
  3. Proposes ClutterDexGrasp, a two-stage teacher-student framework for closed-loop target-oriented dexterous grasping in clutter with clutter density curriculum learning enabling zero-shot sim-to-real transfer. (supported by 1 papers)
  4. Proposes ADG-Net, a sim-to-real multimodal learning framework using Isaac Gym that fuses RGB-D, joint angles, and tactile force data via attention and graph convolution achieving 92% single-object success. (supported by 1 papers)
  5. Introduces FunGrasp, a system for functional dexterous grasping using human grasp retargeting and reinforcement learning with privileged learning, system identification, and domain randomization. (supported by 1 papers)
  6. Presents DextrAH-RGB, an end-to-end RGB-based dexterous grasping system using privileged fabric-guided policy distilled into RGB-based policy with photorealistic rendering for sim-to-real transfer. (supported by 1 papers)
  7. Proposes DexH2R, a framework combining human hand motion retargeting with task-oriented residual actions and test-time guidance for novel dexterous manipulation scenarios. (supported by 1 papers)
  8. Introduces LEAP Hand, a low-cost ($2,000), anthropomorphic dexterous hand with novel kinematic structure enabling maximal dexterity, capable of visual teleoperation, learning from video, and sim-to-real transfer. (supported by 1 papers)
  9. Studies sim-to-real transfer for the TacTip optical tactile sensor using Unity physics simulation and domain randomization to predict edges with less than 1 mm error without real-world training data. (supported by 1 papers)
  10. Proposes learning transferable skill representations using spectral decomposition of MDPs for policy transfer across tasks, with skill discovery algorithm to handle sim-to-real dynamics gap. (supported by 1 papers)
  11. Proposes DexPoint, a sim-to-real framework using point cloud inputs, imagined hand augmentation, and contact-based rewards for dexterous grasping generalization with Allegro Hand on novel objects. (supported by 1 papers)
  12. Discusses challenges and desiderata for designing benchmarks for generalist robotic manipulation policies, proposing high visual-fidelity simulation, systematic task complexity evaluation, and performance alignment quantification. (supported by 1 papers)
  13. Presents an approach augmenting simulation-trained policies with sensor-driven refinement using proprioception, tactile, and force-torque feedback via cross-attention for dexterous in-hand manipulation of articulated tools. (supported by 1 papers)
  14. Suction Leap-Hand replaces force-closure grasping with integrated fingertip suction cups, fundamentally simplifying teleoperation data collection and enabling dexterous skills like one-handed paper cutting not possible for human hands. (supported by 1 papers)
  15. VPE learns low-dimensional latent variable representations of Q-functions and a master policy that quickly adapts to new environments by searching in latent space rather than full policy space. (supported by 1 papers)

Unassigned papers: 0
Empty theme slots: 4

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

**Part A — SPLIT Theme 1:**

Theme 1 is a catch-all with 230 papers but an incoherent idea list. Its stated focus is simulation benchmarks, yet ideas 6–13 are entirely about **tactile sensing hardware and perception** (flexible sensors, SpikeATac, slip detection, soft grippers), and ideas 15–34 are mostly **grasp generation/detection algorithms** that belong in or alongside Theme 3. With 4 empty slots available, the clean move is to split:

- **Keep** "Simulation Benchmarks for Dexterous Grasping" — scoped to benchmark suites, evaluation protocols, and simulation infrastructure (ideas 1–5, and overlap with ManiSkill/DexArt lineage).
- **Create** "Tactile Sensing and Perception for Dexterous Manipulation" — carving out ideas 6–13 (and their 230-paper pool likely contains many more tactile/perception papers burying the benchmark signal).

The grasp generation papers in ideas 15–34 should be audited: most belong in Theme 3 or the new tactile theme, not under "benchmarks."

**Part B — THIN:** Theme 4 (Sim-to-Real Transfer) at 16 papers is notably thin relative to the others, especially given how central domain randomization, teacher-student distillation, and sim-to-real for LEAP/Allegro/Shadow hands are to the field. It warrants more coverage before writing.
```
