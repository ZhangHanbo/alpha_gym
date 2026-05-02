# WRITE/catchup_extract_11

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
  [b9837461ecde5f6b169cb372b6e394bfc7352f3e] "ITOMP: Incremental Trajectory Optimization for Real-Time Replanning in Dynamic Environments" by Chonhyon Park, Jia Pan, Dinesh Manocha (2012)
    Abstract: 
 
 We present a novel optimization-based algorithm for motion planning in dynamic environments. Our approach uses a stochastic trajectory optimization framework to avoid collisions and satisfy smoothness and dynamics constraints. Our algorithm does not require a priori knowledge about global motion or trajectories of dynamic obstacles. Rather, we compute a conservative local bound on the position or trajectory of each obstacle over a short time and use the bound to compute a collision-free trajectory for the robot in an incremental manner. Moreover, we interleave planning and execution of the robot in an adaptive manner to balance between the planning horizon and responsiveness to obstacle. We highlight the performance of our planner in a simulated dynamic environment with the 7-DOF PR2 robot arm and dynamic obstacles.
 

  [8c63606dc2d2e02eeb80a1800c62bb38af72fa47] "Human preferences for robot-human hand-over configurations" by M. Cakmak, S. Srinivasa, Min Kyung Lee (2011)
    Abstract: Handing over objects to humans is an essential capability for assistive robots. While there are infinite ways to hand an object, robots should be able to choose the one that is best for the human. In this paper we focus on choosing the robot and object configuration at which the transfer of the object occurs, i.e. the hand-over configuration. We advocate the incorporation of user preferences in choosing hand-over configurations. We present a user study in which we collect data on human preferences and a human-robot interaction experiment in which we compare hand-over configurations learned from human examples against configurations planned using a kinematic model of the human. We find that the learned configurations are preferred in terms of several criteria, however planned configurations provide better reachability. Additionally, we find that humans prefer hand-overs with default orientations of objects and we identify several latent variables about the robot's arm that capture significant human preferences. These findings point towards planners that can generate not only optimal but also preferable hand-over configurations for novel objects.
  [1db11ee17692eaba6ae86df7294c179a98284238] "Spatial reasoning for human robot interaction" by E. A. Sisbot, L. Marín-Urías, R. Alami (2007)
  [8458412282496da39f71c9f80b266a173e26027e] "A Method for Registration of 3-D Shapes" by P. Besl, Neil D. McKay (1992)
  [27eb683ad7539be982b7ae43a71b28711d8fca7f] "Reactive Human-to-Robot Dexterous Handovers for Anthropomorphic Hand" by Haonan Duan, Peng Wang, Yifan Yang (2025)
    Abstract: Human-robot object handovers are essential for robots to effectively serve human needs in various domains of human–robot interaction and collaboration, yet remain a significant challenge. Remarkable progress has been made by parallel-jaw gripper robots in grasp generation and motion planning for handovers, while few studies address this issue using anthropomorphic hands, necessitating the ability to handle higher collision probabilities and lower approaching space under occluded situations. In this article, we present a reactive human-to-robot dexterous handover framework for anthropomorphic hands. The closed-loop framework employs an effective collision detection and grasp selection approach to ensure safe and smooth motion in unstructured environments. We implement a handover system using a UR5 robot arm and a Schunk SVH Hand based on the presented framework, which can react to human motion during the handover process, generalize to diverse objects with different 6-DoF poses, and execute suitable grasp configurations. The generalizability, reliability, and efficiency of our method are demonstrated through the handover of 30 novel objects, a system ablation study for submodule evaluation, and a user study assessment involving eight participants.
  [ee112c3b2b89bb9763bf5a801036cdaf0922ead3] "Robotics and Autonomous Systems a Survey of Bio-inspired Robotics Hands Implementation: New Directions in Dexterous Manipulation" by E. Mattar (0)
  [d50a6b10f4d115a137c3933fb79a49790f503206] "ManipTrans: Efficient Dexterous Bimanual Manipulation Transfer via Residual Learning" by Kailin Li, Puhao Li, Tengyu Liu (2025)
    Abstract: Human hands play a central role in interacting, motivating increasing research in dexterous robotic manipulation. Data-Driven embodied AI algorithms demand precise, large-scale, human-like manipulation sequences, which are challenging to obtain with conventional reinforcement learning or real-world teleoperation. To address this, we introduce ManipTrans, a novel two-stage method for efficiently transferring human bimanual skills to dexterous robotic hands in simulation. ManipTrans first pre-trains a generalist trajectory imitator to mimic hand motion, then fine-tunes a specific residual module under interaction constraints, enabling efficient learning and accurate execution of complex bimanual tasks. Experiments show that ManipTrans surpasses state-of-the-art methods in success rate, fidelity, and efficiency. Leveraging ManipTrans, we transfer multiple hand-object datasets to robotic hands, creating DexManipNet, a large-scale dataset featuring previously unexplored tasks like pen capping and bottle unscrewing. DexManipNet comprises 3.3K episodes of robotic manipulation and is easily extensible, facilitating further policy training for dexterous hands and enabling real-world deployments.
  [db0f446a03c7cda8bb812a8ccf53ddee53055e85] "DexGraspVLA: A Vision-Language-Action Framework Towards General Dexterous Grasping" by Yifan Zhong, Xuchuan Huang, Ruochong Li (2025)
    Abstract: Dexterous grasping remains a fundamental yet challenging problem in robotics. A general-purpose robot must be capable of grasping diverse objects in arbitrary scenarios. However, existing research typically relies on restrictive assumptions, such as single-object settings or limited environments, showing constrained generalization. We present DexGraspVLA, a hierarchical framework for robust generalization in language-guided general dexterous grasping and beyond. It utilizes a pre-trained Vision-Language model as the high-level planner and learns a diffusion-based low-level Action controller. The key insight to achieve generalization lies in iteratively transforming diverse language and visual inputs into domain-invariant representations via foundation models, where imitation learning can be effectively applied due to the alleviation of domain shift. Notably, our method achieves a 90+% dexterous grasping success rate under thousands of challenging unseen cluttered scenes. Empirical analysis confirms the consistency of internal model behavior across environmental variations, validating our design. DexGraspVLA also, for the first time, simultaneously demonstrates free-form long-horizon prompt execution, robustness to adversarial objects and human disturbance, and failure recovery. Extended application to nonprehensile grasping further proves its generality.
  [67169f440ac467aa419f60dc24281f3162ba8e06] "AnyDexGrasp: General Dexterous Grasping for Different Hands with Human-level Learning Efficiency" by Haoshu Fang, Hengxu Yan, Zhenyu Tang (2025)
    Abstract: We introduce an efficient approach for learning dexterous grasping with minimal data, advancing robotic manipulation capabilities across different robotic hands. Unlike traditional methods that require millions of grasp labels for each robotic hand, our method achieves high performance with human-level learning efficiency: only hundreds of grasp attempts on 40 training objects. The approach separates the grasping process into two stages: first, a universal model maps scene geometry to intermediate contact-centric grasp representations, independent of specific robotic hands. Next, a unique grasp decision model is trained for each robotic hand through real-world trial and error, translating these representations into final grasp poses. Our results show a grasp success rate of 75-95\% across three different robotic hands in real-world cluttered environments with over 150 novel objects, improving to 80-98\% with increased training objects. This adaptable method demonstrates promising applications for humanoid robots, prosthetics, and other domains requiring robust, versatile robotic manipulation.
  [8de671b0d93900fe59c4dc27cc11e40b68accb01] "DexTrack: Towards Generalizable Neural Tracking Control for Dexterous Manipulation from Human References" by Xueyi Liu, Jianibieke Adalibieke, Qianwei Han (2025)
    Abstract: We address the challenge of developing a generalizable neural tracking controller for dexterous manipulation from human references. This controller aims to manage a dexterous robot hand to manipulate diverse objects for various purposes defined by kinematic human-object interactions. Developing such a controller is complicated by the intricate contact dynamics of dexterous manipulation and the need for adaptivity, generalizability, and robustness. Current reinforcement learning and trajectory optimization methods often fall short due to their dependence on task-specific rewards or precise system models. We introduce an approach that curates large-scale successful robot tracking demonstrations, comprising pairs of human references and robot actions, to train a neural controller. Utilizing a data flywheel, we iteratively enhance the controller's performance, as well as the number and quality of successful tracking demonstrations. We exploit available tracking demonstrations and carefully integrate reinforcement learning and imitation learning to boost the controller's performance in dynamic environments. At the same time, to obtain high-quality tracking demonstrations, we individually optimize per-trajectory tracking by leveraging the learned tracking controller in a homotopy optimization method. The homotopy optimization, mimicking chain-of-thought, aids in solving challenging trajectory tracking problems to increase demonstration diversity. We showcase our success by training a generalizable neural controller and evaluating it in both simulation and real world. Our method achieves over a 10% improvement in success rates compared to leading baselines. The project website with animated results is available at https://meowuu7.github.io/DexTrack/.
  [42a2f90923bbc8470fb7c828e0f67aa1a29e42ca] "UniGraspTransformer: Simplified Policy Distillation for Scalable Dexterous Robotic Grasping" by Wenbo Wang, Fangyun Wei, Lei Zhou (2024)
    Abstract: We introduce UniGraspTransformer, a universal Transformer-based network for dexterous robotic grasping that simplifies training while enhancing scalability and performance. Unlike prior methods such as UniDexGrasp++, which require complex, multi-step training pipelines, UniGraspTransformer follows a streamlined process: first, dedicated policy networks are trained for individual objects using reinforcement learning to generate successful grasp trajectories; then, these trajectories are distilled into a single, universal network. Our approach enables UniGraspTransformer to scale effectively, incorporating up to 12 self-attention blocks for handling thousands of objects with diverse poses. Additionally, it generalizes well to both idealized and real-world inputs, evaluated in state-based and vision-based settings. Notably, UniGraspTransformer generates a broader range of grasping poses for objects in various shapes and orientations, resulting in more diverse grasp strategies. Experimental results demonstrate significant improvements over state-of-the-art, UniDexGrasp++, across various object categories, achieving success rate gains of 3.5%, 7.7%, and 10.1% on seen objects, unseen objects within seen categories, and completely unseen objects, respectively, in the vision-based setting. Project page: https://dexhand.github.io/UniGraspTransformer/.
  [f2abed2c4021c04f5f34ba612b097f02c3b97036] "Object-Centric Dexterous Manipulation from Human Motion Data" by Yuanpei Chen, Chen Wang, Yaodong Yang (2024)
    Abstract: Manipulating objects to achieve desired goal states is a basic but important skill for dexterous manipulation. Human hand motions demonstrate proficient manipulation capability, providing valuable data for training robots with multi-finger hands. Despite this potential, substantial challenges arise due to the embodiment gap between human and robot hands. In this work, we introduce a hierarchical policy learning framework that uses human hand motion data for training object-centric dexterous robot manipulation. At the core of our method is a high-level trajectory generative model, learned with a large-scale human hand motion capture dataset, to synthesize human-like wrist motions conditioned on the desired object goal states. Guided by the generated wrist motions, deep reinforcement learning is further used to train a low-level finger controller that is grounded in the robot's embodiment to physically interact with the object to achieve the goal. Through extensive evaluation across 10 household objects, our approach not only demonstrates superior performance but also showcases generalization capability to novel object geometries and goal states. Furthermore, we transfer the learned policies from simulation to a real-world bimanual dexterous robot system, further demonstrating its applicability in real-world scenarios. Project website: https://cypypccpy.github.io/obj-dex.github.io/.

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
      "theme_name": "Simulation Benchmarks for Dexterous Grasping — Comparison of benchmark suites across task diversity, physics fidelity, hand morphologies, and standardized evaluation protocols",
      "ideas": [
        {
          "text": "Effective benchmarks must test generalization to unseen objects and diverse object categories, not just in-distribution performance on training objects.",
          "paper_ids": [
            "42a2f90923bbc8470fb7c828e0f67aa1a29e42ca",
            "db0f446a03c7cda8bb812a8ccf53ddee53055e85",
            "67169f440ac467aa419f60dc24281f3162ba8e06"
          ]
        },
        {
          "text": "Cross-morphology evaluation across multiple hand designs is essential to distinguish general manipulation algorithms from hand-specific solutions.",
          "paper_ids": [
            "67169f440ac467aa419f60dc24281f3162ba8e06"
          ]
        },
        {
          "text": "Sample efficiency and learning speed are critical benchmark metrics alongside success rate, measuring practical feasibility for real-world deployment.",
          "paper_ids": [
            "67169f440ac467aa419f60dc24281f3162ba8e06",
            "d50a6b10f4d115a137c3933fb79a49790f503206"
          ]
        },
        {
          "text": "Large-scale robotic manipulation datasets with thousands of episodes across diverse tasks enable training of general policies that transfer across objects and embodiments.",
          "paper_ids": [
            "d50a6b10f4d115a137c3933fb79a49790f503206"
          ]
        },
        {
          "text": "Human motion data serves as a valuable supervision signal in benchmarks, providing efficient imitation learning sources that outperform purely learned representations.",
          "paper_ids": [
            "d50a6b10f4d115a137c3933fb79a49790f503206",
            "f2abed2c4021c04f5f34ba612b097f02c3b97036"
          ]
        },
        {
          "text": "Real-world deployment benchmarks should evaluate reactive collision handling and dynamic grasp adaptation in unstructured environments with anthropomorphic hands.",
          "paper_ids": [
            "27eb683ad7539be982b7ae43a71b28711d8fca7f"
          ]
        },
        {
          "text": "Hierarchical evaluation protocols decomposing high-level trajectory planning from low-level interaction control improve both benchmark interpretability and algorithm modularity.",
          "paper_ids": [
            "f2abed2c4021c04f5f34ba612b097f02c3b97036",
            "8de671b0d93900fe59c4dc27cc11e40b68accb01"
          ]
        },
        {
          "text": "Foundation models (vision-language) provide domain-invariant feature representations that improve benchmark-to-deployment transferability and reduce benchmarking overhead.",
          "paper_ids": [
            "db0f446a03c7cda8bb812a8ccf53ddee53055e85"
          ]
        }
      ]
    }
  ]
}
```
```
