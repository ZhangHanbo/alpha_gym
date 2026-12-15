# READ_3/screen_all

**Model**: `haiku`

---

## Prompt

```
research_question: What architectures, representations, and training strategies enable object-centric visuomotor policies—including equivariant/SE(3)-invariant models, diffusion- and flow-matching action heads, and vision-language-action models—to achieve robust sim-to-real transfer for parallel-gripper tabletop manipulation, and how do current benchmarks (LIBERO, ManiSkill3, RoboCasa, Lightwheel/Arena) measure their generalization?

themes (6):
  1. Object-centric state representations: Methods that segment, track, or encode per-object features (point clouds, NeRFs, object slots) to condition manipulation policies on object identity and pose.
  2. Geometric equivariance and SE(3)-invariant architectures: Network designs (e.g., equivariant point-cloud encoders, SE(3)-Transformers) that bake in rotation/translation symmetry for grasp and placement prediction.
  3. Generative action heads: diffusion and flow matching: Use of score-based diffusion or conditional flow-matching models as multi-modal action decoders for dexterous and contact-rich manipulation.
  4. Vision-language-action foundation models: Large pretrained VLA models (RT-2, Octo, π0, OpenVLA) that ground language instructions into low-level actions and their adaptation/fine-tuning strategies.
  5. Sim-to-real transfer and domain randomization: Techniques—visual/dynamics randomization, teacher-student distillation, real-world fine-tuning—that close the sim-to-real gap for learned manipulation policies.
  6. Benchmarks, simulation platforms, and evaluation protocols: Design, task coverage, and comparative evaluation methodology of LIBERO, ManiSkill3, RoboCasa, and Lightwheel/Arena for Franka-class parallel-gripper manipulation.

candidates (29):
  [2511.13247v1] "Force-Aware 3D Contact Modeling for Stable Grasp Generation" (2025) — Contact-based grasp generation plays a crucial role in various applications. Recent methods typically focus on the geometric structure of objects, producing grasps with diverse hand poses and plausibl
  [2409.14403v1] "GraspMamba: A Mamba-based Language-driven Grasp Detection Framework with Hierarchical Feature Learning" (2024) — Grasp detection is a fundamental robotic task critical to the success of many industrial applications. However, current language-driven models for this task often struggle with cluttered images, lengt
  [2412.09968v1] "GraSP: Simple yet Effective Graph Similarity Predictions" (2024) — Graph similarity computation (GSC) is to calculate the similarity between one pair of graphs, which is a fundamental problem with fruitful applications in the graph community. In GSC, graph edit dista
  [2008.10903v4] "Policy Implications of Statistical Estimates: A General Bayesian Decision-Theoretic Model for Binary Outcomes" (2020) — How should we evaluate the effect of a policy on the likelihood of an undesirable event, such as conflict? The significance test has three limitations. First, relying on statistical significance misse
  [2206.10797v1] "Imitation Learning for Generalizable Self-driving Policy with Sim-to-real Transfer" (2022) — Imitation Learning uses the demonstrations of an expert to uncover the optimal policy and it is suitable for real-world robotics tasks as well. In this case, however, the training of the agent is carr
  [2505.08712v3] "NavDP: Learning Sim-to-Real Navigation Diffusion Policy with Privileged Information Guidance" (2025) — Learning to navigate in dynamic and complex open-world environments is a critical yet challenging capability for autonomous robots. Existing approaches often rely on cascaded modular frameworks, which
  [2405.10315v3] "TRANSIC: Sim-to-Real Policy Transfer by Learning from Online Correction" (2024) — Learning in simulation and transferring the learned policy to the real world has the potential to enable generalist robots. The key challenge of this approach is to address simulation-to-reality (sim-
  [2601.18692v2] "A Pragmatic VLA Foundation Model" (2026) — Offering great potential in robotic manipulation, a capable Vision-Language-Action (VLA) foundation model is expected to faithfully generalize across tasks and platforms while ensuring cost efficiency
  [2603.08122v1] "Towards Human-Like Manipulation through RL-Augmented Teleoperation and Mixture-of-Dexterous-Experts VLA" (2026) — While Vision-Language-Action (VLA) models have demonstrated remarkable success in robotic manipulation, their application has largely been confined to low-degree-of-freedom end-effectors performing si
  [2512.03307v1] "Robust Tabular Foundation Models" (2025) — The development of tabular foundation models (TFMs) has accelerated in recent years, showing strong potential to outperform traditional ML methods for structured data. A key finding is that TFMs can b
  [2512.18007v1] "Robotic VLA Benefits from Joint Learning with Motion Image Diffusion" (2025) — Vision-Language-Action (VLA) models have achieved remarkable progress in robotic manipulation by mapping multimodal observations and instructions directly to actions. However, they typically mimic exp
  [2603.14523v1] "VLA-Thinker: Boosting Vision-Language-Action Models through Thinking-with-Image Reasoning" (2026) — Vision-Language-Action (VLA) models have shown promising capabilities for embodied intelligence, but most existing approaches rely on text-based chain-of-thought reasoning where visual inputs are trea
  [2509.09372v2] "VLA-Adapter: An Effective Paradigm for Tiny-Scale Vision-Language-Action Model" (2025) — Vision-Language-Action (VLA) models typically bridge the gap between perceptual and action spaces by pre-training a large-scale Vision-Language Model (VLM) on robotic data. While this approach greatly
  [2510.26742v1] "Running VLAs at Real-time Speed" (2025) — In this paper, we show how to run pi0-level multi-view VLA at 30Hz frame rate and at most 480Hz trajectory frequency using a single consumer GPU. This enables dynamic and real-time tasks that were pre
  [2604.04834v1] "E-VLA: Event-Augmented Vision-Language-Action Model for Dark and Blurred Scenes" (2026) — Robotic Vision-Language-Action (VLA) models generalize well for open-ended manipulation, but their perception is fragile under sensing-stage degradations such as extreme low light, motion blur, and bl
  [2503.04163v1] "VLA Model-Expert Collaboration for Bi-directional Manipulation Learning" (2025) — The emergence of vision-language-action (VLA) models has given rise to foundation models for robot manipulation. Although these models have achieved significant improvements, their generalization in m
  [2403.03949v3] "Reconciling Reality through Simulation: A Real-to-Sim-to-Real Approach for Robust Manipulation" (2024) — Imitation learning methods need significant human supervision to learn policies robust to changes in object poses, physical disturbances, and visual distractors. Reinforcement learning, on the other h
  [2310.16050v2] "EquivAct: SIM(3)-Equivariant Visuomotor Policies beyond Rigid Object Manipulation" (2023) — If a robot masters folding a kitchen towel, we would expect it to master folding a large beach towel. However, existing policy learning methods that rely on data augmentation still don't guarantee suc
  [1501.05611v2] "Learning Contact-Rich Manipulation Skills with Guided Policy Search" (2015) — Autonomous learning of object manipulation skills can enable robots to acquire rich behavioral repertoires that scale to the variety of objects found in the real world. However, current motion skill l
  [2408.01953v2] "EqvAfford: SE(3) Equivariance for Point-Level Affordance Learning" (2024) — Humans perceive and interact with the world with the awareness of equivariance, facilitating us in manipulating different objects in diverse poses. For robotic manipulation, such equivariance also exi
  [2603.08541v2] "EquiBim: Learning Symmetry-Equivariant Policy for Bimanual Manipulation" (2026) — Robotic imitation learning has achieved impressive success in learning complex manipulation behaviors from demonstrations. However, many existing robot learning methods do not explicitly account for t
  [0910.2316v2] "Arc spaces and equivariant cohomology" (2009) — We present a new geometric interpretation of equivariant cohomology in which one replaces a smooth, complex $G$-variety $X$ by its associated arc space $J_{\infty} X$, with its induced $G$-action. Thi
  [1408.2134v2] "Equivariant cohomology Chern numbers determine equivariant unitary bordism for torus groups" (2014) — This paper shows that the integral equivariant cohomology Chern numbers completely determine the equivariant geometric unitary bordism classes of closed unitary $G$-manifolds, which gives an affirmati
  [2104.07188v1] "Tabletop Object Rearrangement: Team ACRV's Entry to OCRTOC" (2021) — Open Cloud Robot Table Organization Challenge (OCRTOC) is one of the most comprehensive cloud-based robotic manipulation competitions. It focuses on rearranging tabletop objects using vision as its pr
  [https://openalex.org/W2560609797] "PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation" (2017) — Point cloud is an important type of geometric data structure. Due to its irregular format, most researchers transform such data to regular 3D voxel grids or collections of images. This, however, rende
  [https://openalex.org/W3035131925] "Category-Level Articulated Object Pose Estimation" (2020) — This paper addresses the task of category-level pose estimation for articulated objects from a single depth image. We present a novel category-level approach that correctly accommodates object instanc
  [https://openalex.org/W3091470805] "KETO: Learning Keypoint Representations for Tool Manipulation" (2020) — We aim to develop an algorithm for robots to manipulate novel objects as tools for completing different task goals. An efficient and informative representation would facilitate the effectiveness and g
  [https://openalex.org/W2970710335] "Learning task-oriented grasping for tool manipulation from simulated self-supervision" (2019) — Tool manipulation is vital for facilitating robots to complete challenging task goals. It requires reasoning about the desired effect of the task and, thus, properly grasping and manipulating the tool
  [https://openalex.org/W1999156278] "Deep learning for detecting robotic grasps" (2015) — We consider the problem of detecting robotic grasps in an RGB-D view of a scene containing objects. In this work, we apply a deep learning approach to solve this problem, which avoids time-consuming h
```

## Response

```
2511.13247v1 -> E
2409.14403v1 -> 4
2412.09968v1 -> E
2008.10903v4 -> E
2206.10797v1 -> E
2505.08712v3 -> E
2601.18692v2 -> 4
2603.08122v1 -> 4
2512.03307v1 -> E
2512.18007v1 -> 3
2603.14523v1 -> 4
2509.09372v2 -> 4
2510.26742v1 -> 4
2604.04834v1 -> 4
2503.04163v1 -> 4
2403.03949v3 -> 5
2310.16050v2 -> 2
1501.05611v2 -> 5
2408.01953v2 -> 2
2603.08541v2 -> 2
0910.2316v2 -> E
1408.2134v2 -> E
2104.07188v1 -> 6
https://openalex.org/W2560609797 -> 1
https://openalex.org/W3035131925 -> 1
https://openalex.org/W3091470805 -> 1
https://openalex.org/W2970710335 -> 5
https://openalex.org/W1999156278 -> 1
```
