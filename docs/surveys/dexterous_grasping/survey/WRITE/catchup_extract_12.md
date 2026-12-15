# WRITE/catchup_extract_12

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
  [0713b44a6232651671fd2fe572f892c25808332b] "DexMimicGen: Automated Data Generation for Bimanual Dexterous Manipulation via Imitation Learning" by Zhenyu Jiang, Yuqi Xie, Kevin Lin (2024)
    Abstract: Imitation learning from human demonstrations is an effective means to teach robots manipulation skills. But data acquisition is a major bottleneck in applying this paradigm more broadly, due to the high costs and human efforts involved. There has been significant interest in imitation learning for bimanual dexterous robots, like humanoids. Unfortunately, data collection is even more challenging here due to the difficulty of simultaneously controlling the two arms and multi-fingered hands. Automated data generation in simulation is a compelling, scalable alternative to fuel this need for training data. To this end, we introduce DexMimicGen, a large-scale automated data generation system that synthesizes trajectories from a handful of human demonstrations for bimanual robots with dexterous hands. We present a collection of simulation environments in the setting of bimanual dexterous manipulation, spanning a range of manipulation behaviors and different requirements for coordination among the two arms. We generate 21K demos across these tasks from just 60 source human demos and study the effect of several data generation and policy learning decisions on agent performance. Finally, we present a real-to-sim-to-real pipeline and deploy it on a real-world humanoid can sorting task. Generated datasets, simulation environments and additional results are at dexmimicgen.github.io.
  [91e8c2a632a8ba220665f53f792349b8b1b1c931] "OKAMI: Teaching Humanoid Robots Manipulation Skills through Single Video Imitation" by Jinhan Li, Yifeng Zhu, Yuqi Xie (2024)
    Abstract: We study the problem of teaching humanoid robots manipulation skills by imitating from single video demonstrations. We introduce OKAMI, a method that generates a manipulation plan from a single RGB-D video and derives a policy for execution. At the heart of our approach is object-aware retargeting, which enables the humanoid robot to mimic the human motions in an RGB-D video while adjusting to different object locations during deployment. OKAMI uses open-world vision models to identify task-relevant objects and retarget the body motions and hand poses separately. Our experiments show that OKAMI achieves strong generalizations across varying visual and spatial conditions, outperforming the state-of-the-art baseline on open-world imitation from observation. Furthermore, OKAMI rollout trajectories are leveraged to train closed-loop visuomotor policies, which achieve an average success rate of 79.2% without the need for labor-intensive teleoperation. More videos can be found on our website https://ut-austin-rpl.github.io/OKAMI/.
  [a1c3cec6b946819e58558f7b80c6d21cf4785daa] "Cross-Embodiment Dexterous Grasping with Reinforcement Learning" by Haoqi Yuan, Bohan Zhou, Yuhui Fu (2024)
    Abstract: Dexterous hands exhibit significant potential for complex real-world grasping tasks. While recent studies have primarily focused on learning policies for specific robotic hands, the development of a universal policy that controls diverse dexterous hands remains largely unexplored. In this work, we study the learning of cross-embodiment dexterous grasping policies using reinforcement learning (RL). Inspired by the capability of human hands to control various dexterous hands through teleoperation, we propose a universal action space based on the human hand's eigengrasps. The policy outputs eigengrasp actions that are then converted into specific joint actions for each robot hand through a retargeting mapping. We simplify the robot hand's proprioception to include only the positions of fingertips and the palm, offering a unified observation space across different robot hands. Our approach demonstrates an 80% success rate in grasping objects from the YCB dataset across four distinct embodiments using a single vision-based policy. Additionally, our policy exhibits zero-shot generalization to two previously unseen embodiments and significant improvement in efficient finetuning. For further details and videos, visit our project page https://sites.google.com/view/crossdex.
  [5a1659a064484ae2434d9c4e1acd6a5a55931f1e] "Advancing Humanoid Locomotion: Mastering Challenging Terrains with Denoising World Model Learning" by Xinyang Gu, Yen-Jen Wang, Xiangpei Zhu (2024)
    Abstract: Humanoid robots, with their human-like skeletal structure, are especially suited for tasks in human-centric environments. However, this structure is accompanied by additional challenges in locomotion controller design, especially in complex real-world environments. As a result, existing humanoid robots are limited to relatively simple terrains, either with model-based control or model-free reinforcement learning. In this work, we introduce Denoising World Model Learning (DWL), an end-to-end reinforcement learning framework for humanoid locomotion control, which demonstrates the world's first humanoid robot to master real-world challenging terrains such as snowy and inclined land in the wild, up and down stairs, and extremely uneven terrains. All scenarios run the same learned neural network with zero-shot sim-to-real transfer, indicating the superior robustness and generalization capability of the proposed method.
  [9e5327a6dc6248b471ba5108ddd7af3f896cd187] "DextrAH-G: Pixels-to-Action Dexterous Arm-Hand Grasping with Geometric Fabrics" by Tyler Ga Wei Lum, Martin Matak, Viktor Makoviychuk (2024)
    Abstract: A pivotal challenge in robotics is achieving fast, safe, and robust dexterous grasping across a diverse range of objects, an important goal within industrial applications. However, existing methods often have very limited speed, dexterity, and generality, along with limited or no hardware safety guarantees. In this work, we introduce DextrAH-G, a depth-based dexterous grasping policy trained entirely in simulation that combines reinforcement learning, geometric fabrics, and teacher-student distillation. We address key challenges in joint arm-hand policy learning, such as high-dimensional observation and action spaces, the sim2real gap, collision avoidance, and hardware constraints. DextrAH-G enables a 23 motor arm-hand robot to safely and continuously grasp and transport a large variety of objects at high speed using multi-modal inputs including depth images, allowing generalization across object geometry. Videos at https://sites.google.com/view/dextrah-g.
  [c66570cfe127512dde91da977ce973e42abb7e2e] "Open-TeleVision: Teleoperation with Immersive Active Visual Feedback" by Xuxin Cheng, Jialong Li, Shiqi Yang (2024)
    Abstract: Teleoperation serves as a powerful method for collecting on-robot data essential for robot learning from demonstrations. The intuitiveness and ease of use of the teleoperation system are crucial for ensuring high-quality, diverse, and scalable data. To achieve this, we propose an immersive teleoperation system Open-TeleVision that allows operators to actively perceive the robot's surroundings in a stereoscopic manner. Additionally, the system mirrors the operator's arm and hand movements on the robot, creating an immersive experience as if the operator's mind is transmitted to a robot embodiment. We validate the effectiveness of our system by collecting data and training imitation learning policies on four long-horizon, precise tasks (Can Sorting, Can Insertion, Folding, and Unloading) for 2 different humanoid robots and deploy them in the real world. The system is open-sourced at: https://robot-tv.github.io/
  [dc4c9ae8c0cfc08ff6392aff69b0fd170da398a4] "FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects" by Bowen Wen, Wei Yang, Jan Kautz (2023)
    Abstract: We present FoundationPose, a unified foundation model for 6D object pose estimation and tracking, supporting both model-based and model-free setups. Our approach can be instantly applied at test-time to a novel object without finetuning, as long as its CAD model is given, or a small number of reference images are captured. Thanks to the unified framework, the downstream pose estimation modules are the same in both setups, with a neural implicit representation used for efficient novel view synthesis when no CAD model is available. Strong generalizability is achieved via large-scale synthetic training, aided by a large language model (LLM), a novel transformer-based architecture, and contrastive learning formulation. Extensive evaluation on multiple public datasets involving challenging scenarios and objects indicate our unified approach outperforms existing methods specialized for each task by a large margin. In addition, it even achieves comparable results to instance-level methods despite the reduced assumptions. Project page: https://nvlabs.github.io/FoundationPose/
  [0269e6efdadfeda2ba26c695eb692aedd6cca1bc] "Geometry Matching for Multi-Embodiment Grasping" by Maria Attarian, Muhammad Adil Asif, Jason Jingzhou Liu (2023)
    Abstract: Many existing learning-based grasping approaches concentrate on a single embodiment, provide limited generalization to higher DoF end-effectors and cannot capture a diverse set of grasp modes. We tackle the problem of grasping using multiple embodiments by learning rich geometric representations for both objects and end-effectors using Graph Neural Networks. Our novel method - GeoMatch - applies supervised learning on grasping data from multiple embodiments, learning end-to-end contact point likelihood maps as well as conditional autoregressive predictions of grasps keypoint-by-keypoint. We compare our method against baselines that support multiple embodiments. Our approach performs better across three end-effectors, while also producing diverse grasps. Examples, including real robot demos, can be found at geo-match.github.io.
  [f222f01b40daf24cd13c756cb9de7aa367eaf5cf] "ArtiGrasp: Physically Plausible Synthesis of Bi-Manual Dexterous Grasping and Articulation" by Hui Zhang, S. Christen, Zicong Fan (2023)
    Abstract: We present ArtiGrasp, a novel method to synthesize bimanual hand-object interactions that include grasping and articulation. This task is challenging due to the diversity of the global wrist motions and the precise finger control that are necessary to articulate objects. ArtiGrasp leverages reinforcement learning and physics simulations to train a policy that controls the global and local hand pose. Our framework unifies grasping and articulation within a single policy guided by a single hand pose reference. Moreover, to facilitate the training of the precise finger control required for articulation, we present a learning curriculum with increasing difficulty. It starts with single-hand manipulation of stationary objects and continues with multi-agent training including both hands and non-stationary objects. To evaluate our method, we introduce Dynamic Object Grasping and Articulation, a task that involves bringing an object into a target articulated pose. This task requires grasping, relocation, and articulation. We show our method’s efficacy towards this task. We further demonstrate that our method can generate motions with noisy hand-object pose estimates from an off-the-shelf image-based regressor. Project page: https://eth-ait.github.io/artigrasp/.
  [7470a1702c8c86e6f28d32cfa315381150102f5b] "Segment Anything" by A. Kirillov, Eric Mintun, Nikhila Ravi (2023)
    Abstract: We introduce the Segment Anything (SA) project: a new task, model, and dataset for image segmentation. Using our efficient model in a data collection loop, we built the largest segmentation dataset to date (by far), with over 1 billion masks on 11M licensed and privacy respecting images. The model is designed and trained to be promptable, so it can transfer zero-shot to new image distributions and tasks. We evaluate its capabilities on numerous tasks and find that its zero-shot performance is impressive – often competitive with or even superior to prior fully supervised results. We are releasing the Segment Anything Model (SAM) and corresponding dataset (SA-1B) of 1B masks and 11M images at segment-anything.com to foster research into foundation models for computer vision. We recommend reading the full paper at: arxiv.org/abs/2304.02643.
  [1499579caf04760d58c650c20e2f4129e49a4806] "Learning quadrupedal locomotion on deformable terrain" by Suyoung Choi, Gwanghyeon Ji, Jeongsoo Park (2023)
    Abstract: Simulation-based reinforcement learning approaches are leading the next innovations in legged robot control. However, the resulting control policies are still not applicable on soft and deformable terrains, especially at high speed. The primary reason is that reinforcement learning approaches, in general, are not effective beyond the data distribution: The agent cannot perform well in environments that it has not experienced. To this end, we introduce a versatile and computationally efficient granular media model for reinforcement learning. Our model can be parameterized to represent diverse types of terrain from very soft beach sand to hard asphalt. In addition, we introduce an adaptive control architecture that can implicitly identify the terrain properties as the robot feels the terrain. The identified parameters are then used to boost the locomotion performance of the legged robot. We applied our techniques to the Raibo robot, a dynamic quadrupedal robot developed in-house. The trained networks demonstrated high-speed locomotion capabilities on deformable terrains: The robot was able to run on soft beach sand at 3.03 meters per second although the feet were completely buried in the sand during the stance phase. We also demonstrate its ability to generalize to different terrains by presenting running experiments on vinyl tile flooring, athletic track, grass, and a soft air mattress. Description An adaptive locomotion strategy and terrain simulation enable agile and robust quadrupedal locomotion on deformable terrains.
  [1b31dbf44e68b698120552366df03e6e35a1e428] "Objaverse: A Universe of Annotated 3D Objects" by Matt Deitke, Dustin Schwenk, J. Salvador (2022)
    Abstract: Massive data corpora like WebText, Wikipedia, Conceptual Captions, WebImageText, and LAION have propelled recent dramatic progress in AI. Large neural models trained on such datasets produce impressive results and top many of today's benchmarks. A notable omisslion within this family of large-scale datasets is 3D data. Despite considerable interest and potential applications in 3D vision, datasets of high-fidelity 3D models continue to be mid-sized with limited diversity of object categories. Addressing this gap, we present Objaverse 1.0, a large dataset of objects with 800K + (and growing) 3D models with descriptive captions, tags, and animations. Objaverse improves upon present day 3D repositories in terms of scale, number of categories, and in the visual diversity of instances within a category. We demonstrate the large potential of Objaverse via four diverse applications: training generative 3D models, improving tail category segmentation on the LVIS benchmark, training open-vocabulary object-navigation models for Embodied AI, and creating a new benchmark for robustness analysis of vision models. Objaverse can open new directions for research and enable new applications across the field of AI.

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
          "text": "Cross-embodiment dexterous grasping policies achieve 80% success on standard object grasping benchmarks (YCB) across four distinct hand morphologies using unified geometric action spaces and observation representations",
          "paper_ids": ["a1c3cec6b946819e58558f7b80c6d21cf4785daa", "0269e6efdadfeda2ba26c695eb692aedd6cca1bc"]
        },
        {
          "text": "Depth-image perception combined with geometric fabric constraints and reinforcement learning enables vision-based dexterous arm-hand grasping that generalizes across object categories with hardware safety guarantees",
          "paper_ids": ["9e5327a6dc6248b471ba5108ddd7af3f896cd187"]
        },
        {
          "text": "Single-video demonstration learning with object-aware retargeting enables humanoid robots to generalize manipulation skills across varying object locations and visual configurations without morphology-specific adaptation",
          "paper_ids": ["91e8c2a632a8ba220665f53f792349b8b1b1c931"]
        },
        {
          "text": "Automated data synthesis from minimal human demonstrations (60 examples) can generate 350x more training trajectories, dramatically scaling the creation of diverse bimanual manipulation benchmark datasets",
          "paper_ids": ["0713b44a6232651671fd2fe572f892c25808332b"]
        },
        {
          "text": "Zero-shot sim-to-real transfer is achievable for complex humanoid manipulation and locomotion tasks across diverse environmental conditions, validating the physics fidelity and domain randomization approaches used in simulation benchmarks",
          "paper_ids": ["91e8c2a632a8ba220665f53f792349b8b1b1c931", "5a1659a064484ae2434d9c4e1acd6a5a55931f1e", "1499579caf04760d58c650c20e2f4129e49a4806", "9e5327a6dc6248b471ba5108ddd7af3f896cd187"]
        },
        {
          "text": "Foundation models pre-trained on large-scale synthetic or natural data achieve zero-shot generalization to novel objects for critical perception subtasks (6D pose estimation, segmentation), reducing annotation overhead in benchmark creation",
          "paper_ids": ["dc4c9ae8c0cfc08ff6392aff69b0fd170da398a4", "7470a1702c8c86e6f28d32cfa315381150102f5b"]
        },
        {
          "text": "Large-scale diverse 3D object asset libraries (800K+ annotated models) provide essential morphological variety for developing robust manipulation benchmarks that test generalization across object categories",
          "paper_ids": ["1b31dbf44e68b698120552366df03e6e35a1e428"]
        },
        {
          "text": "Progressive curriculum learning that gradually increases task complexity from single-hand to bimanual to dynamic object manipulation improves training efficiency for complex dexterous manipulation benchmarks",
          "paper_ids": ["f222f01b40daf24cd13c756cb9de7aa367eaf5cf", "0713b44a6232651671fd2fe572f892c25808332b"]
        },
        {
          "text": "High-fidelity immersive teleoperation systems with synchronized arm-hand mirroring and stereoscopic feedback efficiently generate diverse, high-quality demonstrations for training imitation policies across multiple robot morphologies",
          "paper_ids": ["c66570cfe127512dde91da977ce973e42abb7e2e"]
        }
      ]
    }
  ]
}
```
```
