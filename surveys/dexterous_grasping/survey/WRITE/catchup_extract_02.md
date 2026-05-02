# WRITE/catchup_extract_02

**Model**: `claude-haiku-4-5-20251001`

---

## Prompt

```
You are analyzing papers for a literature review.

Research question: What simulation benchmarks, large-scale grasp datasets, and learning algorithms currently support dexterous multi-finger grasping for anthropomorphic robotic hands, and how effectively do sim-to-real transfer methods bridge the gap between simulated environments (SAPIEN/ManiSkill, Isaac Lab, PyBullet) and physical platforms (LEAP, Allegro, Shadow)?

Below are the themes and their assigned papers. For each theme, identify the key ideas
(findings, methods, arguments) that emerge from its papers.

### Theme: Simulation Benchmarks for Dexterous Grasping — Comparison of benchmark suites (DexArt, DexterousHands, HANDFUL, DexH2R) across task diversity, physics fidelity, hand morphologies, and standardized evaluation protocols
Existing ideas:
  - Introduces DGBench, a reproducible open-source testing system for benchmarking dynamic grasping with a multi-camera eye-in-hand perception system that improves success rates over traditional camera configurations.
  - Proposes a taxonomy of dexterous cable manipulation tasks and designs a novel five-fingered hand with two symmetric thumb-index configurations and 25 DoF using teleoperated data collection.
  - Introduces DexArt, a benchmark for dexterous manipulation of articulated objects using 3D representation learning with reinforcement learning to evaluate generalization on unseen objects.
  - Proposes ManiSkill, a manipulation benchmark in full-physics simulation with diverse 3D assets exhibiting intra-class topological variation, ego-centric RGB-D/point cloud observation, and 36,000 demonstrations.
  - Introduces the ManiSkill-ViTac Challenge 2025 focusing on contact-rich manipulation learning with tactile-vision fusion and tactile sensor design across three independent tracks.
  - Proposes a flexible tactile sensor with 0.2N resolution and 1.5% repeatability error, demonstrating >95% object classification accuracy via neural network-based force decoupling for dexterous hand manipulation.
  - Develops a multimodal flexible tactile sensor with ultrasensitive slip detection (0.05 mm/s) and proposes a tactile-visual fusion architecture enabling dexterous household robotic tasks including fragile object handling.
  - Synthesizes findings on flexible tactile sensor technologies (conductive rubber, piezoelectric, capacitive) with slip detection via Discrete Wavelet Transform for real-time grip adjustment in dexterous manipulation.
  - Introduces SpikeATac, a multimodal tactile finger with PVDF dynamic sensing and capacitive static sensing, enabling dexterous in-hand manipulation of fragile objects through reinforcement learning with tactile rewards.
  - Develops a framework combining Cartesian-space arm-hand control, tactile-based 3D deformable object pose estimation, and task-specific motion design for robust in-hand sliding of deformable linear objects.

Papers:
  [c3e165d028fbb8832e69c455d9b608b5c0e31886] "Synthesis and Optimization of Force Closure Grasps via Sequential Semidefinite Programming" by Hongkai Dai, Anirudha Majumdar, Russ Tedrake (2015)
  [253b41369d003952874c6a47a6038277b165cfa0] "Affordances from Human Videos as a Versatile Representation for Robotics" by Shikhar Bahl, R. Mendonca, Lili Chen (2023)
    Abstract: Building a robot that can understand and learn to interact by watching humans has inspired several vision problems. However, despite some successful results on static datasets, it remains unclear how current models can be used on a robot directly. In this paper, we aim to bridge this gap by leveraging videos of human interactions in an environment centric manner. Utilizing internet videos of human behavior, we train a visual affordance model that estimates where and how in the scene a human is likely to interact. The structure of these behavioral affordances directly enables the robot to perform many complex tasks. We show how to seamlessly integrate our affordance model with four robot learning paradigms including offline imitation learning, exploration, goal-conditioned learning, and action parameterization for reinforcement learning. We show the efficacy of our approach, which we call Vision-Robotics Bridge (VRB) across 4 real world environments, over 10 different tasks, and 2 robotic platforms operating in the wild.
  [6aca520f9a226235062649eeb12928b51c69b90a] "Affordance Diffusion: Synthesizing Hand-Object Interactions" by Yufei Ye, Xueting Li, Abhi Gupta (2023)
    Abstract: Recent successes in image synthesis are powered by large-scale diffusion models. However, most methods are currently limited to either text- or image-conditioned generation for synthesizing an entire image, texture transfer or inserting objects into a user-specified region. In contrast, in this work we focus on synthesizing complex interactions (i.e., an articulated hand) with a given object. Given an RGB image of an object, we aim to hallucinate plausible images of a human hand interacting with it. We propose a two-step generative approach: a LayoutNet that samples an articulation-agnostic hand-object-interaction layout, and a ContentNet that synthesizes images of a hand grasping the object given the predicted layout. Both are built on top of a large-scale pretrained diffusion model to make use of its latent representation. Compared to baselines, the proposed method is shown to generalize better to novel objects and perform surprisingly well on out-of-distribution in-the-wild scenes of portable-sized objects. The resulting system allows us to predict descriptive affordance information, such as hand articulation and approaching orientation.
  [ba38c19d132ec29a40e64bd3734bf4d6b0059637] "Rotating without Seeing: Towards In-hand Dexterity through Touch" by Zhao-Heng Yin, Binghao Huang, Yuzhe Qin (2023)
    Abstract: Tactile information plays a critical role in human dexterity. It reveals useful contact information that may not be inferred directly from vision. In fact, humans can even perform in-hand dexterous manipulation without using vision. Can we enable the same ability for the multi-finger robot hand? In this paper, we present Touch Dexterity, a new system that can perform in-hand object rotation using only touching without seeing the object. Instead of relying on precise tactile sensing in a small region, we introduce a new system design using dense binary force sensors (touch or no touch) overlaying one side of the whole robot hand (palm, finger links, fingertips). Such a design is low-cost, giving a larger coverage of the object, and minimizing the Sim2Real gap at the same time. We train an in-hand rotation policy using Reinforcement Learning on diverse objects in simulation. Relying on touch-only sensing, we can directly deploy the policy in a real robot hand and rotate novel objects that are not presented in training. Extensive ablations are performed on how tactile information help in-hand manipulation.Our project is available at https://touchdexterity.github.io.
  [5ba2a2ab5c5569056b3a9c520706d75421cb41f2] "VideoDex: Learning Dexterity from Internet Videos" by Kenneth Shaw, Shikhar Bahl, Deepak Pathak (2022)
    Abstract: To build general robotic agents that can operate in many environments, it is often imperative for the robot to collect experience in the real world. However, this is often not feasible due to safety, time, and hardware restrictions. We thus propose leveraging the next best thing as real-world experience: internet videos of humans using their hands. Visual priors, such as visual features, are often learned from videos, but we believe that more information from videos can be utilized as a stronger prior. We build a learning algorithm, VideoDex, that leverages visual, action, and physical priors from human video datasets to guide robot behavior. These actions and physical priors in the neural network dictate the typical human behavior for a particular robot task. We test our approach on a robot arm and dexterous hand-based system and show strong results on various manipulation tasks, outperforming various state-of-the-art methods. Videos at https://video-dex.github.io
  [039cac821166586d4e9bebf1070941f3939e0d71] "Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior" by G. Margolis (2022)
    Abstract: Learned locomotion policies can rapidly adapt to diverse environments similar to those experienced during training but lack a mechanism for fast tuning when they fail in an out-of-distribution test environment. This necessitates a slow and iterative cycle of reward and environment redesign to achieve good performance on a new task. As an alternative, we propose learning a single policy that encodes a structured family of locomotion strategies that solve training tasks in different ways, resulting in Multiplicity of Behavior (MoB). Different strategies generalize differently and can be chosen in real-time for new tasks or environments, bypassing the need for time-consuming retraining. We release a fast, robust open-source MoB locomotion controller, Walk These Ways, that can execute diverse gaits with variable footswing, posture, and speed, unlocking diverse downstream tasks: crouching, hopping, high-speed running, stair traversal, bracing against shoves, rhythmic dance, and more. Video and code release: https://gmargo11.github.io/walk-these-ways/
  [c25933713708bca9a7a2c1379e9783c88a3afdd3] "Legged Locomotion in Challenging Terrains using Egocentric Vision" by Ananye Agarwal, Ashish Kumar, Jitendra Malik (2022)
    Abstract: Animals are capable of precise and agile locomotion using vision. Replicating this ability has been a long-standing goal in robotics. The traditional approach has been to decompose this problem into elevation mapping and foothold planning phases. The elevation mapping, however, is susceptible to failure and large noise artifacts, requires specialized hardware, and is biologically implausible. In this paper, we present the first end-to-end locomotion system capable of traversing stairs, curbs, stepping stones, and gaps. We show this result on a medium-sized quadruped robot using a single front-facing depth camera. The small size of the robot necessitates discovering specialized gait patterns not seen elsewhere. The egocentric camera requires the policy to remember past information to estimate the terrain under its hind feet. We train our policy in simulation. Training has two phases - first, we train a policy using reinforcement learning with a cheap-to-compute variant of depth image and then in phase 2 distill it into the final policy that uses depth using supervised learning. The resulting policy transfers to the real world and is able to run in real-time on the limited compute of the robot. It can traverse a large variety of terrain while being robust to perturbations like pushes, slippery surfaces, and rocky terrain. Videos are at https://vision-locomotion.github.io
  [c14a5239ab4e8dd2964169450e727a6b089671a2] "DeXtreme: Transfer of Agile In-hand Manipulation from Simulation to Reality" by Ankur Handa, Arthur Allshire, Viktor Makoviychuk (2022)
    Abstract: Recent work has demonstrated the ability of deep reinforcement learning (RL) algorithms to learn complex robotic behaviours in simulation, including in the domain of multi-fingered manipulation. However, such models can be challenging to transfer to the real world due to the gap between simulation and reality. In this paper, we present our techniques to train a) a policy that can perform robust dexterous manipulation on an anthropomorphic robot hand and b) a robust pose estimator suitable for providing reliable real-time information on the state of the object being manipulated. Our policies are trained to adapt to a wide range of conditions in simulation. Consequently, our vision-based policies significantly outperform the best vision policies in the literature on the same reorientation task and are competitive with policies that are given privileged state information via motion capture systems. Our work reaffirms the possibilities of sim-to-real transfer for dexterous manipulation in diverse kinds of hardware and simulator setups, and in our case, with the Allegro Hand and Isaac Gym GPU-based simulation. Furthermore, it opens up possibilities for researchers to achieve such results with commonly-available, affordable robot hands and cameras. Videos of the resulting policy and supplementary information, including experiments and demos, can be found on the website.
  [8ff58061ad2fd6bd47d56c3a757db83f76044e5b] "In-Hand Object Rotation via Rapid Motor Adaptation" by Haozhi Qi, Ashish Kumar, R. Calandra (2022)
    Abstract: Generalized in-hand manipulation has long been an unsolved challenge of robotics. As a small step towards this grand goal, we demonstrate how to design and learn a simple adaptive controller to achieve in-hand object rotation using only fingertips. The controller is trained entirely in simulation on only cylindrical objects, which then - without any fine-tuning - can be directly deployed to a real robot hand to rotate dozens of objects with diverse sizes, shapes, and weights over the z-axis. This is achieved via rapid online adaptation of the controller to the object properties using only proprioception history. Furthermore, natural and stable finger gaits automatically emerge from training the control policy via reinforcement learning. Code and more videos are available at https://haozhi.io/hora
  [cf4b91c46ee20764689e52b657e9cba2ddd2fc28] "GenDexGrasp: Generalizable Dexterous Grasping" by Puhao Li, Tengyu Liu, Yuyang Li (2022)
    Abstract: Generating dexterous grasping has been a long-standing and challenging robotic task. Despite recent progress, existing methods primarily suffer from two issues. First, most prior art focuses on a specific type of robot hand, lacking generalizable capability of handling unseen ones. Second, prior arts oftentimes fail to rapidly generate diverse grasps with a high success rate. To jointly tackle these challenges with a unified solution, we propose the GenDexGrasp, a novel hand-agnostic grasping algorithm for generalizable grasping. GenDexGrasp is trained on our proposed large-scale multi-hand grasping dataset MultiDex synthesized with force closure optimization. By leveraging the contact map as a hand-agnostic intermediate representation, GenDexGrasp efficiently generates diverse and plausible grasping poses with a high success rate and can transfer among diverse multi-fingered robotic hands. Compared with previous methods, GenDexGrasp achieves a three-way trade-off among success rate, inference speed, and diversity.
  [0db2a2e78ff0ff1829223d887ee4e691c46ae7b3] "Learning Dexterous Manipulation from Exemplar Object Trajectories and Pre-Grasps" by S. Dasari, Abhi Gupta, Vikash Kumar (2022)
    Abstract: Learning diverse dexterous manipulation behaviors with assorted objects remains an open grand challenge. While policy learning methods offer a powerful avenue to attack this problem, these approaches require extensive per-task engineering and algorithmic tuning. This paper seeks to escape these constraints, by developing a Pre-Grasp informed Dexterous Manipulation (PGDM) framework that generates diverse dexter-ous manipulation behaviors, without any task-specific reasoning or hyper-parameter tuning. At the core of PGDM is a well known robotics construct, pre-grasps (i.e. the hand-pose preparing for object interaction). This simple primitive is enough to induce efficient exploration strategies for acquiring complex dexterous manipulation behaviors. To exhaustively verify these claims, we introduce TCDM, a benchmark of 50 diverse manipulation tasks defined over multiple objects and dexterous manipulators. Tasks for TCDM are defined automatically using exemplar object trajectories from diverse sources (animators, human behaviors, etc.), without any per-task engineering and/or supervision. Our experiments validate that PGDM's exploration strategy, induced by a surprisingly simple ingredient (single pre-grasp pose), matches the performance of prior methods, which require expensive per-task feature/reward engineering, expert supervision, and hyper-parameter tuning. For animated visualizations, trained policies, and project code, please refer to https://pregrasps.github.io/.
  [7547d7dc24c30498ba5c899bef1fef273d857b28] "One-Shot Transfer of Affordance Regions? AffCorrs!" by Denis Hadjivelichkov, Sicelukwanda Zwane, M. Deisenroth (2022)
    Abstract: In this work, we tackle one-shot visual search of object parts. Given a single reference image of an object with annotated affordance regions, we segment semantically corresponding parts within a target scene. We propose AffCorrs, an unsupervised model that combines the properties of pre-trained DINO-ViT's image descriptors and cyclic correspondences. We use AffCorrs to find corresponding affordances both for intra- and inter-class one-shot part segmentation. This task is more difficult than supervised alternatives, but enables future work such as learning affordances via imitation and assisted teleoperation.

For each theme, produce:
1. A list of key IDEAS — each is a one-sentence finding or argument that could become a paragraph in the review
2. For each idea, list which papers support it (by their ID)

Rules:
- Each idea should be supported by at least 1 paper
- Merge similar findings into a single idea rather than creating duplicates
- Aim for 3-8 ideas per theme (fewer for themes with few papers)
- Ideas should be analytical claims, not paper summaries
- Focus on the most important and well-supported findings

Output ONLY a JSON object:
{
  "themes": [
    {
      "theme_name": "...",
      "ideas": [
        {"text": "one-sentence idea", "paper_ids": ["id1", "id2"]},
        ...
      ]
    },
    ...
  ]
}
```

## Response

```
```json
{
  "themes": [
    {
      "theme_name": "Simulation Benchmarks for Dexterous Grasping",
      "ideas": [
        {
          "text": "Multi-hand datasets with hand-agnostic intermediate representations (e.g., contact maps) enable grasp algorithms to generalize across diverse robot hand morphologies and establish standardized cross-morphology evaluation",
          "paper_ids": [
            "cf4b91c46ee20764689e52b657e9cba2ddd2fc28",
            "0db2a2e78ff0ff1829223d887ee4e691c46ae7b3"
          ]
        },
        {
          "text": "Benchmark task diversity can be automatically generated from exemplar object trajectories without per-task hand-engineering, enabling scalable construction of large evaluation suites",
          "paper_ids": [
            "0db2a2e78ff0ff1829223d887ee4e691c46ae7b3"
          ]
        },
        {
          "text": "GPU-accelerated physics simulation combined with comprehensive domain randomization achieves practical sim-to-real transfer for vision-based dexterous control, eliminating the need for privilege state information",
          "paper_ids": [
            "c14a5239ab4e8dd2964169450e727a6b089671a2"
          ]
        },
        {
          "text": "Pre-grasp poses serve as a reusable standardized manipulation primitive that enables consistent benchmark representation across heterogeneous hands and diverse manipulation tasks",
          "paper_ids": [
            "0db2a2e78ff0ff1829223d887ee4e691c46ae7b3"
          ]
        },
        {
          "text": "Tactile and proprioceptive sensing reduce simulation fidelity requirements compared to vision-only approaches, supporting direct zero-shot policy transfer from simulation to physical hands",
          "paper_ids": [
            "ba38c19d132ec29a40e64bd3734bf4d6b0059637",
            "8ff58061ad2fd6bd47d56c3a757db83f76044e5b"
          ]
        },
        {
          "text": "Affordance models trained on large-scale human video datasets generalize across diverse robot morphologies and multiple learning paradigms (imitation, exploration, RL, goal-conditioned)",
          "paper_ids": [
            "253b41369d003952874c6a47a6038277b165cfa0",
            "5ba2a2ab5c5569056b3a9c520706d75421cb41f2",
            "6aca520f9a226235062649eeb12928b51c69b90a"
          ]
        },
        {
          "text": "Online rapid proprioceptive adaptation enables policies trained on simple object distributions in simulation to generalize directly to novel physical objects with diverse sizes, shapes, and weights",
          "paper_ids": [
            "8ff58061ad2fd6bd47d56c3a757db83f76044e5b"
          ]
        },
        {
          "text": "Force closure optimization via semidefinite programming provides the mathematical foundation for systematic large-scale grasp dataset synthesis, enabling reproducible grasp benchmark generation",
          "paper_ids": [
            "c3e165d028fbb8832e69c455d9b608b5c0e31886",
            "cf4b91c46ee20764689e52b657e9cba2ddd2fc28"
          ]
        }
      ]
    }
  ]
}
```
```
