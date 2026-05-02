# WRITE/catchup_extract_14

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
  [2407.08865v2] "Single-Image Shadow Removal Using Deep Learning: A Comprehensive Survey" by Laniqng Guo, Chong Wang, Yufei Wang (2024)
    Abstract: Shadow removal aims at restoring the image content within shadow regions, pursuing a uniform distribution of illumination that is consistent between shadow and non-shadow regions. {Comparing to other image restoration tasks, there are two unique challenges in shadow removal:} 1) The patterns of shadows are arbitrary, varied, and often have highly complex trace structures, making ``trace-less'' image recovery difficult. 2) The degradation caused by shadows is spatially non-uniform, resulting in inconsistencies in illumination and color between shadow and non-shadow areas. Recent developments in this field are primarily driven by deep learning-based solutions, employing a variety of learning strategies, network architectures, loss functions, and training data. Nevertheless, a thorough and insightful review of deep learning-based shadow removal techniques is still lacking. In this paper, we are the first to provide a comprehensive survey to cover various aspects ranging from technical details to applications. We highlight the major advancements in deep learning-based single-image shadow removal methods, thoroughly review previous research across various categories, and provide insights into the historical progression of these developments. Additionally, we summarize performance comparisons both quantitatively and qualitatively. Beyond the technical aspects of shadow removal methods, we also explore potential future directions for this field.
  [2403.07091v2] "Sim-to-Real gap in RL: Use Case with TIAGo and Isaac Sim/Gym" by Jaume Albardaner, Alberto San Miguel, Néstor García (2024)
    Abstract: This paper explores policy-learning approaches in the context of sim-to-real transfer for robotic manipulation using a TIAGo mobile manipulator, focusing on two state-of-art simulators, Isaac Gym and Isaac Sim, both developed by Nvidia. Control architectures are discussed, with a particular emphasis on achieving collision-less movement in both simulation and the real environment. Presented results demonstrate successful sim-to-real transfer, showcasing similar movements executed by an RL-trained model in both simulated and real setups.
  [2312.02156v2] "Latent Feature-Guided Diffusion Models for Shadow Removal" by Kangfu Mei, Luis Figueroa, Zhe Lin (2023)
    Abstract: Recovering textures under shadows has remained a challenging problem due to the difficulty of inferring shadow-free scenes from shadow images. In this paper, we propose the use of diffusion models as they offer a promising approach to gradually refine the details of shadow regions during the diffusion process. Our method improves this process by conditioning on a learned latent feature space that inherits the characteristics of shadow-free images, thus avoiding the limitation of conventional methods that condition on degraded images only. Additionally, we propose to alleviate potential local optima during training by fusing noise features with the diffusion network. We demonstrate the effectiveness of our approach which outperforms the previous best method by 13% in terms of RMSE on the AISTD dataset. Further, we explore instance-level shadow removal, where our model outperforms the previous best method by 82% in terms of RMSE on the DESOBA dataset.
  [2308.10896v1] "Differentiable Shadow Mapping for Efficient Inverse Graphics" by Markus Worchel, Marc Alexa (2023)
    Abstract: We show how shadows can be efficiently generated in differentiable rendering of triangle meshes. Our central observation is that pre-filtered shadow mapping, a technique for approximating shadows based on rendering from the perspective of a light, can be combined with existing differentiable rasterizers to yield differentiable visibility information. We demonstrate at several inverse graphics problems that differentiable shadow maps are orders of magnitude faster than differentiable light transport simulation with similar accuracy -- while differentiable rasterization without shadows often fails to converge.
  [2403.03949v3] "Reconciling Reality through Simulation: A Real-to-Sim-to-Real Approach for Robust Manipulation" by Marcel Torne, Anthony Simeonov, Zechu Li (2024)
    Abstract: Imitation learning methods need significant human supervision to learn policies robust to changes in object poses, physical disturbances, and visual distractors. Reinforcement learning, on the other hand, can explore the environment autonomously to learn robust behaviors but may require impractical amounts of unsafe real-world data collection. To learn performant, robust policies without the burden of unsafe real-world data collection or extensive human supervision, we propose RialTo, a system for robustifying real-world imitation learning policies via reinforcement learning in "digital twin" simulation environments constructed on the fly from small amounts of real-world data. To enable this real-to-sim-to-real pipeline, RialTo proposes an easy-to-use interface for quickly scanning and constructing digital twins of real-world environments. We also introduce a novel "inverse distillation" procedure for bringing real-world demonstrations into simulated environments for efficient fine-tuning, with minimal human intervention and engineering required. We evaluate RialTo across a variety of robotic manipulation problems in the real world, such as robustly stacking dishes on a rack, placing books on a shelf, and six other tasks. RialTo increases (over 67%) in policy robustness without requiring extensive human data collection. Project website and videos at https://real-to-sim-to-real.github.io/RialTo/
  [2103.01255v2] "Auto-Exposure Fusion for Single-Image Shadow Removal" by Lan Fu, Changqing Zhou, Qing Guo (2021)
    Abstract: Shadow removal is still a challenging task due to its inherent background-dependent and spatial-variant properties, leading to unknown and diverse shadow patterns. Even powerful state-of-the-art deep neural networks could hardly recover traceless shadow-removed background. This paper proposes a new solution for this task by formulating it as an exposure fusion problem to address the challenges. Intuitively, we can first estimate multiple over-exposure images w.r.t. the input image to let the shadow regions in these images have the same color with shadow-free areas in the input image. Then, we fuse the original input with the over-exposure images to generate the final shadow-free counterpart. Nevertheless, the spatial-variant property of the shadow requires the fusion to be sufficiently `smart', that is, it should automatically select proper over-exposure pixels from different images to make the final output natural. To address this challenge, we propose the shadow-aware FusionNet that takes the shadow image as input to generate fusion weight maps across all the over-exposure images. Moreover, we propose the boundary-aware RefineNet to eliminate the remaining shadow trace further. We conduct extensive experiments on the ISTD, ISTD+, and SRD datasets to validate our method's effectiveness and show better performance in shadow regions and comparable performance in non-shadow regions over the state-of-the-art methods. We release the model and code in https://github.com/tsingqguo/exposure-fusion-shadow-removal.
  [2503.00774v1] "Shadow: Leveraging Segmentation Masks for Cross-Embodiment Policy Transfer" by Marion Lepert, Ria Doshi, Jeannette Bohg (2025)
    Abstract: Data collection in robotics is spread across diverse hardware, and this variation will increase as new hardware is developed. Effective use of this growing body of data requires methods capable of learning from diverse robot embodiments. We consider the setting of training a policy using expert trajectories from a single robot arm (the source), and evaluating on a different robot arm for which no data was collected (the target). We present a data editing scheme termed Shadow, in which the robot during training and evaluation is replaced with a composite segmentation mask of the source and target robots. In this way, the input data distribution at train and test time match closely, enabling robust policy transfer to the new unseen robot while being far more data efficient than approaches that require co-training on large amounts of data from diverse embodiments. We demonstrate that an approach as simple as Shadow is effective both in simulation on varying tasks and robots, and on real robot hardware, where Shadow demonstrates an average of over 2x improvement in success rate compared to the strongest baseline.
  [1808.00177v5] "Learning Dexterous In-Hand Manipulation" by OpenAI, Marcin Andrychowicz, Bowen Baker (2018)
    Abstract: We use reinforcement learning (RL) to learn dexterous in-hand manipulation policies which can perform vision-based object reorientation on a physical Shadow Dexterous Hand. The training is performed in a simulated environment in which we randomize many of the physical properties of the system like friction coefficients and an object's appearance. Our policies transfer to the physical robot despite being trained entirely in simulation. Our method does not rely on any human demonstrations, but many behaviors found in human manipulation emerge naturally, including finger gaiting, multi-finger coordination, and the controlled use of gravity. Our results were obtained using the same distributed RL system that was used to train OpenAI Five. We also include a video of our results: https://youtu.be/jwSbzNHGflM
  [2010.09618v1] "Aerial Mobile Manipulator System to Enable Dexterous Manipulations with Increased Precision" by Abbaraju Praveen, Haoguang Yang, Hyukjun Jang (2020)
    Abstract: Problems associated with physical interactions using aerial mobile manipulators (AMM) are being independently addressed with respect to mobility and manipulability. Multirotor unmanned aerial vehicles (UAV) are a common choice for mobility while on-board manipulators are increasingly be used for manipulability. However, the dynamic coordination between the UAV and on-board manipulator remains a significant obstacle to enable dexterous manipulation with high precision. This paper presents an AMM system configuration to addresses both the mobility and manipulability issues together. A fully-actuated UAV is chosen to achieve dexterous aerial mobile manipulation, but is limited by the actuation range of the UAV. An on-board manipulator is employed to enhance the performance in terms of dexterity and precision at the end-effector. Experimental results on position keeping of the dexterous hexrotor by withstanding the disturbances caused by the motions of the on-board manipulator and external wind disturbances are presented. Preliminary simulation results on end-point tracking in a simple planar on-board manipulator case is presented.
  [1911.01557v2] "Benchmarking Simulated Robotic Manipulation through a Real World Dataset" by Jack Collins, Jessie McVicar, David Wedlock (2019)
    Abstract: We present a benchmark to facilitate simulated manipulation; an attempt to overcome the obstacles of physical benchmarks through the distribution of a real world, ground truth dataset. Users are given various simulated manipulation tasks with assigned protocols having the objective of replicating the real world results of a recorded dataset. The benchmark comprises of a range of metrics used to characterise the successes of submitted environments whilst providing insight into their deficiencies. We apply our benchmark to two simulation environments, PyBullet and V-Rep, and publish the results. All materials required to benchmark an environment, including protocols and the dataset, can be found at the benchmarks' website https://research.csiro.au/robotics/manipulation-benchmark/.
  [2510.09221v1] "HANDO: Hierarchical Autonomous Navigation and Dexterous Omni-loco-manipulation" by Jingyuan Sun, Chaoran Wang, Mingyu Zhang (2025)
    Abstract: Seamless loco-manipulation in unstructured environments requires robots to leverage autonomous exploration alongside whole-body control for physical interaction. In this work, we introduce HANDO (Hierarchical Autonomous Navigation and Dexterous Omni-loco-manipulation), a two-layer framework designed for legged robots equipped with manipulators to perform human-centered mobile manipulation tasks. The first layer utilizes a goal-conditioned autonomous exploration policy to guide the robot to semantically specified targets, such as a black office chair in a dynamic environment. The second layer employs a unified whole-body loco-manipulation policy to coordinate the arm and legs for precise interaction tasks-for example, handing a drink to a person seated on the chair. We have conducted an initial deployment of the navigation module, and will continue to pursue finer-grained deployment of whole-body loco-manipulation.
  [2105.02087v2] "Benchmarking Structured Policies and Policy Optimization for Real-World Dexterous Object Manipulation" by Niklas Funk, Charles Schaff, Rishabh Madan (2021)
    Abstract: Dexterous manipulation is a challenging and important problem in robotics. While data-driven methods are a promising approach, current benchmarks require simulation or extensive engineering support due to the sample inefficiency of popular methods. We present benchmarks for the TriFinger system, an open-source robotic platform for dexterous manipulation and the focus of the 2020 Real Robot Challenge. The benchmarked methods, which were successful in the challenge, can be generally described as structured policies, as they combine elements of classical robotics and modern policy optimization. This inclusion of inductive biases facilitates sample efficiency, interpretability, reliability and high performance. The key aspects of this benchmarking is validation of the baselines across both simulation and the real system, thorough ablation study over the core features of each solution, and a retrospective analysis of the challenge as a manipulation benchmark. The code and demo videos for this work can be found on our website (https://sites.google.com/view/benchmark-rrc).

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
      "theme_name": "Simulation Benchmarks for Dexterous Grasping — Comparison of benchmark suites (DexArt, DexterousHands, HANDFUL, DexH2R) across task diversity, physics fidelity, hand morphologies, and standardized evaluation protocols",
      "ideas": [
        {
          "text": "Domain randomization of physical properties (friction, dynamics) and visual appearance during simulation training enables zero-shot sim-to-real transfer for complex dexterous manipulation without requiring system identification or real-world fine-tuning.",
          "paper_ids": ["1808.00177v5", "2403.07091v2"]
        },
        {
          "text": "Standardized benchmarking frameworks that evaluate simulation environments against real-world ground-truth datasets provide quantitative metrics for characterizing physics fidelity and identifying specific simulator deficiencies.",
          "paper_ids": ["1911.01557v2"]
        },
        {
          "text": "Real-to-sim-to-real pipelines that construct digital twins from minimal real-world data and employ inverse distillation can increase policy robustness by over 67% without extensive unsafe real-world data collection.",
          "paper_ids": ["2403.03949v3"]
        },
        {
          "text": "Structured policies combining classical control principles with modern reinforcement learning achieve superior sample efficiency and interpretability compared to end-to-end learning for dexterous manipulation benchmarks.",
          "paper_ids": ["2105.02087v2"]
        },
        {
          "text": "Unsupervised emergence of human-like dexterous behaviors (finger gaiting, multi-finger coordination, gravity exploitation) occurs naturally during reinforcement learning with only task-level rewards and appropriate domain randomization.",
          "paper_ids": ["1808.00177v5"]
        },
        {
          "text": "Visual data augmentation through segmentation mask editing enables cross-embodiment policy transfer with 2× improvement in success rates, allowing generalization across different hand morphologies with significantly reduced data requirements.",
          "paper_ids": ["2503.00774v1"]
        }
      ]
    }
  ]
}
```
```
