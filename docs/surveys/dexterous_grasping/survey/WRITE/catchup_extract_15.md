# WRITE/catchup_extract_15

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
  [2507.01857v1] "TypeTele: Releasing Dexterity in Teleoperation by Dexterous Manipulation Types" by Yuhao Lin, Yi-Lin Wei, Haoran Liao (2025)
    Abstract: Dexterous teleoperation plays a crucial role in robotic manipulation for real-world data collection and remote robot control. Previous dexterous teleoperation mostly relies on hand retargeting to closely mimic human hand postures. However, these approaches may fail to fully leverage the inherent dexterity of dexterous hands, which can execute unique actions through their structural advantages compared to human hands. To address this limitation, we propose TypeTele, a type-guided dexterous teleoperation system, which enables dexterous hands to perform actions that are not constrained by human motion patterns. This is achieved by introducing dexterous manipulation types into the teleoperation system, allowing operators to employ appropriate types to complete specific tasks. To support this system, we build an extensible dexterous manipulation type library to cover comprehensive dexterous postures used in manipulation tasks. During teleoperation, we employ a MLLM (Multi-modality Large Language Model)-assisted type retrieval module to identify the most suitable manipulation type based on the specific task and operator commands. Extensive experiments of real-world teleoperation and imitation learning demonstrate that the incorporation of manipulation types significantly takes full advantage of the dexterous robot's ability to perform diverse and complex tasks with higher success rates.
  [2503.17501v1] "Shear-based Grasp Control for Multi-fingered Underactuated Tactile Robotic Hands" by Christopher J. Ford, Haoran Li, Manuel G. Catalano (2025)
    Abstract: This paper presents a shear-based control scheme for grasping and manipulating delicate objects with a Pisa/IIT anthropomorphic SoftHand equipped with soft biomimetic tactile sensors on all five fingertips. These `microTac' tactile sensors are miniature versions of the TacTip vision-based tactile sensor, and can extract precise contact geometry and force information at each fingertip for use as feedback into a controller to modulate the grasp while a held object is manipulated. Using a parallel processing pipeline, we asynchronously capture tactile images and predict contact pose and force from multiple tactile sensors. Consistent pose and force models across all sensors are developed using supervised deep learning with transfer learning techniques. We then develop a grasp control framework that uses contact force feedback from all fingertip sensors simultaneously, allowing the hand to safely handle delicate objects even under external disturbances. This control framework is applied to several grasp-manipulation experiments: first, retaining a flexible cup in a grasp without crushing it under changes in object weight; second, a pouring task where the center of mass of the cup changes dynamically; and third, a tactile-driven leader-follower task where a human guides a held object. These manipulation tasks demonstrate more human-like dexterity with underactuated robotic hands by using fast reflexive control from tactile sensing.
  [2303.12076v1] "Dexterity from Touch: Self-Supervised Pre-Training of Tactile Representations with Robotic Play" by Irmak Guzey, Ben Evans, Soumith Chintala (2023)
    Abstract: Teaching dexterity to multi-fingered robots has been a longstanding challenge in robotics. Most prominent work in this area focuses on learning controllers or policies that either operate on visual observations or state estimates derived from vision. However, such methods perform poorly on fine-grained manipulation tasks that require reasoning about contact forces or about objects occluded by the hand itself. In this work, we present T-Dex, a new approach for tactile-based dexterity, that operates in two phases. In the first phase, we collect 2.5 hours of play data, which is used to train self-supervised tactile encoders. This is necessary to bring high-dimensional tactile readings to a lower-dimensional embedding. In the second phase, given a handful of demonstrations for a dexterous task, we learn non-parametric policies that combine the tactile observations with visual ones. Across five challenging dexterous tasks, we show that our tactile-based dexterity models outperform purely vision and torque-based models by an average of 1.7X. Finally, we provide a detailed analysis on factors critical to T-Dex including the importance of play data, architectures, and representation learning.
  [2407.07885v2] "Learning In-Hand Translation Using Tactile Skin With Shear and Normal Force Sensing" by Jessica Yin, Haozhi Qi, Jitendra Malik (2024)
    Abstract: Recent progress in reinforcement learning (RL) and tactile sensing has significantly advanced dexterous manipulation. However, these methods often utilize simplified tactile signals due to the gap between tactile simulation and the real world. We introduce a sensor model for tactile skin that enables zero-shot sim-to-real transfer of ternary shear and binary normal forces. Using this model, we develop an RL policy that leverages sliding contact for dexterous in-hand translation. We conduct extensive real-world experiments to assess how tactile sensing facilitates policy adaptation to various unseen object properties and robot hand orientations. We demonstrate that our 3-axis tactile policies consistently outperform baselines that use only shear forces, only normal forces, or only proprioception. Website: https://jessicayin.github.io/tactile-skin-rl/
  [1409.4972v2] "Inferring Object Properties with a Tactile Sensing Array Given Varying Joint Stiffness and Velocity" by Tapomayukh Bhattacharjee, James M. Rehg, Charles C. Kemp (2014)
    Abstract: Whole-arm tactile sensing enables a robot to sense contact and infer contact properties across its entire arm. Within this paper, we demonstrate that using data-driven methods, a humanoid robot can infer mechanical properties of objects from contact with its forearm during a simple reaching motion. A key issue is the extent to which the performance of data-driven methods can generalize to robot actions that differ from those used during training. To investigate this, we developed an idealized physics-based lumped element model of a robot with a compliant joint making contact with an object. Using this physics-based model, we performed experiments with varied robot, object and environment parameters. We also collected data from a tactile-sensing forearm on a real robot as it made contact with various objects during a simple reaching motion with varied arm velocities and joint stiffnesses. The robot used one nearest neighbor classifiers (1-NN), hidden Markov models (HMMs), and long short-term memory (LSTM) networks to infer two object properties (hard vs. soft and moved vs. unmoved) based on features of time-varying tactile sensor data (maximum force, contact area, and contact motion). We found that, in contrast to 1-NN, the performance of LSTMs (with sufficient data availability) and multivariate HMMs successfully generalized to new robot motions with distinct velocities and joint stiffnesses. Compared to single features, using multiple features gave the best results for both experiments with physics-based models and a real-robot.
  [2505.16062v1] "WaveTouch: Active Tactile Sensing Using Vibro-Feedback for Classification of Variable Stiffness and Infill Density Objects" by Danissa Sandykbayeva, Valeriya Kostyukova, Aditya Shekhar Nittala (2025)
    Abstract: The perception and recognition of the surroundings is one of the essential tasks for a robot. With preliminary knowledge about a target object, it can perform various manipulation tasks such as rolling motion, palpation, and force control. Minimizing possible damage to the sensing system and testing objects during manipulation are significant concerns that persist in existing research solutions. To address this need, we designed a new type of tactile sensor based on the active vibro-feedback for object stiffness classification. With this approach, the classification can be performed during the gripping process, enabling the robot to quickly estimate the appropriate level of gripping force required to avoid damaging or dropping the object. This contrasts with passive vibration sensing, which requires to be triggered by object movement and is often inefficient for establishing a secure grip. The main idea is to observe the received changes in artificially injected vibrations that propagate through objects with different physical properties and molecular structures. The experiments with soft subjects demonstrated higher absorption of the received vibrations, while the opposite is true for the rigid subjects that not only demonstrated low absorption but also enhancement of the vibration signal.
  [2502.20367v1] "The Role of Tactile Sensing for Learning Reach and Grasp" by Boya Zhang, Iris Andrussow, Andreas Zell (2025)
    Abstract: Stable and robust robotic grasping is essential for current and future robot applications. In recent works, the use of large datasets and supervised learning has enhanced speed and precision in antipodal grasping. However, these methods struggle with perception and calibration errors due to large planning horizons. To obtain more robust and reactive grasping motions, leveraging reinforcement learning combined with tactile sensing is a promising direction. Yet, there is no systematic evaluation of how the complexity of force-based tactile sensing affects the learning behavior for grasping tasks. This paper compares various tactile and environmental setups using two model-free reinforcement learning approaches for antipodal grasping. Our findings suggest that under imperfect visual perception, various tactile features improve learning outcomes, while complex tactile inputs complicate training.
  [2306.05902v1] "Augmenting Off-the-Shelf Grippers with Tactile Sensing" by Remko Proesmans, Francis wyffels (2023)
    Abstract: The development of tactile sensing and its fusion with computer vision is expected to enhance robotic systems in handling complex tasks like deformable object manipulation. However, readily available industrial grippers typically lack tactile feedback, which has led researchers to develop and integrate their own tactile sensors. This has resulted in a wide range of sensor hardware, making it difficult to compare performance between different systems. We highlight the value of accessible open-source sensors and present a set of fingertips specifically designed for fine object manipulation, with readily interpretable data outputs. The fingertips are validated through two difficult tasks: cloth edge tracing and cable tracing. Videos of these demonstrations, as well as design files and readout code can be found at https://github.com/RemkoPr/icra-2023-workshop-tactile-fingertips.
  [2312.09863v2] "Proprioceptive State Estimation for Amphibious Tactile Sensing" by Ning Guo, Xudong Han, Shuqiao Zhong (2023)
    Abstract: This paper presents a novel vision-based proprioception approach for a soft robotic finger that can estimate and reconstruct tactile interactions in both terrestrial and aquatic environments. The key to this system lies in the finger's unique metamaterial structure, which facilitates omni-directional passive adaptation during grasping, protecting delicate objects across diverse scenarios. A compact in-finger camera captures high-framerate images of the finger's deformation during contact, extracting crucial tactile data in real-time. We present a volumetric discretized model of the soft finger and use the geometry constraints captured by the camera to find the optimal estimation of the deformed shape. The approach is benchmarked using a motion capture system with sparse markers and a haptic device with dense measurements. Both results show state-of-the-art accuracies, with a median error of 1.96 mm for overall body deformation, corresponding to 2.1% of the finger's length. More importantly, the state estimation is robust in both on-land and underwater environments as we demonstrate its usage for underwater object shape sensing. This combination of passive adaptation and real-time tactile sensing paves the way for amphibious robotic grasping applications.
  [1907.09656v1] "Grasping Using Tactile Sensing and Deep Calibration" by Masoud Baghbahari, Aman Behal (2019)
    Abstract: Tactile perception is an essential ability of intelligent robots in interaction with their surrounding environments. This perception as an intermediate level acts between sensation and action and has to be defined properly to generate suitable action in response to sensed data. In this paper, we propose a feedback approach to address robot grasping task using force-torque tactile sensing. While visual perception is an essential part for gross reaching, constant utilization of this sensing modality can negatively affect the grasping process with overwhelming computation. In such case, human being utilizes tactile sensing to interact with objects. Inspired by, the proposed approach is presented and evaluated on a real robot to demonstrate the effectiveness of the suggested framework. Moreover, we utilize a deep learning framework called Deep Calibration in order to eliminate the effect of bias in the collected data from the robot sensors.
  [2210.15658v3] "All the Feels: A dexterous hand with large-area tactile sensing" by Raunaq Bhirangi, Abigail DeFranco, Jacob Adkins (2022)
    Abstract: High cost and lack of reliability has precluded the widespread adoption of dexterous hands in robotics. Furthermore, the lack of a viable tactile sensor capable of sensing over the entire area of the hand impedes the rich, low-level feedback that would improve learning of dexterous manipulation skills. This paper introduces an inexpensive, modular, robust, and scalable platform -- the DManus -- aimed at resolving these challenges while satisfying the large-scale data collection capabilities demanded by deep robot learning paradigms. Studies on human manipulation point to the criticality of low-level tactile feedback in performing everyday dexterous tasks. The DManus comes with ReSkin sensing on the entire surface of the palm as well as the fingertips. We demonstrate effectiveness of the fully integrated system in a tactile aware task -- bin picking and sorting. Code, documentation, design files, detailed assembly instructions, trained models, task videos, and all supplementary materials required to recreate the setup can be found on https://sites.google.com/view/roboticsbenchmarks/platforms/dmanus.
  [2204.12490v2] "From One Hand to Multiple Hands: Imitation Learning for Dexterous Manipulation from Single-Camera Teleoperation" by Yuzhe Qin, Hao Su, Xiaolong Wang (2022)
    Abstract: We propose to perform imitation learning for dexterous manipulation with multi-finger robot hand from human demonstrations, and transfer the policy to the real robot hand. We introduce a novel single-camera teleoperation system to collect the 3D demonstrations efficiently with only an iPad and a computer. One key contribution of our system is that we construct a customized robot hand for each user in the physical simulator, which is a manipulator resembling the same kinematics structure and shape of the operator's hand. This provides an intuitive interface and avoid unstable human-robot hand retargeting for data collection, leading to large-scale and high quality data. Once the data is collected, the customized robot hand trajectories can be converted to different specified robot hands (models that are manufactured) to generate training demonstrations. With imitation learning using our data, we show large improvement over baselines with multiple complex manipulation tasks. Importantly, we show our learned policy is significantly more robust when transferring to the real robot. More videos can be found in the https://yzqin.github.io/dex-teleop-imitation .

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
          "text": "Tactile feedback with fine force resolution enables robust and dexterous control of delicate objects by providing real-time contact force information for closed-loop grasp adjustment.",
          "paper_ids": ["2503.17501v1", "2407.07885v2", "2210.15658v3", "1907.09656v1"]
        },
        {
          "text": "Self-supervised representation learning on unstructured robotic play data effectively bootstraps tactile encoders that significantly improve few-shot learning of complex dexterous tasks.",
          "paper_ids": ["2303.12076v1"]
        },
        {
          "text": "Multimodal tactile-visual fusion substantially outperforms unimodal sensing approaches in dexterous manipulation, particularly for contact-rich tasks and scenarios with hand-object occlusion.",
          "paper_ids": ["2303.12076v1", "2407.07885v2", "2503.17501v1"]
        },
        {
          "text": "Deep learning models such as LSTMs generalize tactile-based object property inference across variable robot velocities, joint stiffnesses, and unseen object properties.",
          "paper_ids": ["1409.4972v2", "1907.09656v1", "2312.09863v2"]
        },
        {
          "text": "Open-source, modular tactile sensor designs and integrated hardware platforms reduce research barriers and enable large-scale dexterous manipulation benchmarking and data collection.",
          "paper_ids": ["2306.05902v1", "2210.15658v3"]
        },
        {
          "text": "Manipulation type-guided teleoperation systems that abstract away human kinematic constraints enable robots to execute diverse skills beyond human motion patterns.",
          "paper_ids": ["2507.01857v1"]
        },
        {
          "text": "Single-camera teleoperation with customized hand morphology retargeting enables efficient cross-hand policy learning and large-scale imitation data collection across different dexterous hand designs.",
          "paper_ids": ["2204.12490v2"]
        },
        {
          "text": "Careful tactile feature selection is critical for RL-based grasping; excessive tactile dimensionality can impede convergence without appropriate preprocessing and feature engineering.",
          "paper_ids": ["2502.20367v1"]
        }
      ]
    }
  ]
}
```
```
