# WRITE/catchup_extract_03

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
  [1e2bae2f616428c10cfc54d2d416fc2ddec431fc] "Grasp'D: Differentiable Contact-rich Grasp Synthesis for Multi-fingered Hands" by Dylan Turpin, Liquang Wang, Eric Heiden (2022)
    Abstract: The study of hand-object interaction requires generating viable grasp poses for high-dimensional multi-finger models, often relying on analytic grasp synthesis which tends to produce brittle and unnatural results. This paper presents Grasp'D, an approach for grasp synthesis with a differentiable contact simulation from both known models as well as visual inputs. We use gradient-based methods as an alternative to sampling-based grasp synthesis, which fails without simplifying assumptions, such as pre-specified contact locations and eigengrasps. Such assumptions limit grasp discovery and, in particular, exclude high-contact power grasps. In contrast, our simulation-based approach allows for stable, efficient, physically realistic, high-contact grasp synthesis, even for gripper morphologies with high-degrees of freedom. We identify and address challenges in making grasp simulation amenable to gradient-based optimization, such as non-smooth object surface geometry, contact sparsity, and a rugged optimization landscape. Grasp'D compares favorably to analytic grasp synthesis on human and robotic hand models, and resultant grasps achieve over 4x denser contact, leading to significantly higher grasp stability. Video and code available at https://graspd-eccv22.github.io/.
  [821652026a20d9af2dfe8063c07af3e440877ae6] "Learning Continuous Grasping Function With a Dexterous Hand From Human Demonstrations" by Jianglong Ye, Jiashun Wang, Binghao Huang (2022)
    Abstract: We propose to learn to generate grasping motion for manipulation with a dexterous hand using implicit functions. With continuous time inputs, the model can generate a continuous and smooth grasping plan. We name the proposed model Continuous Grasping Function (CGF). CGF is learned via generative modeling with a Conditional Variational Autoencoder using 3D human demonstrations. We will first convert the large-scale human-object interaction trajectories to robot demonstrations via motion retargeting, and then use these demonstrations to train CGF. During inference, we perform sampling with CGF to generate different grasping plans in the simulator and select the successful ones to transfer to the real robot. By training on diverse human data, our CGF allows generalization to manipulate multiple objects. Compared to previous planning algorithms, CGF is more efficient and achieves significant improvement on success rate when transferred to grasping with the real Allegro Hand.
  [35ddd30024c4390d8e8f363d1a1e8c0e74654643] "ARCTIC: A Dataset for Dexterous Bimanual Hand-Object Manipulation" by Zicong Fan, Omid Taheri, Dimitrios Tzionas (2022)
    Abstract: Humans intuitively understand that inanimate objects do not move by themselves, but that state changes are typically caused by human manipulation (e.g., the opening of a book). This is not yet the case for machines. In part this is because there exist no datasets with ground-truth 3D annotations for the study of physically consistent and synchronised motion of hands and articulated objects. To this end, we introduce ARCTIC - a dataset of two hands that dexterously manipulate objects, containing 2 .1M video frames paired with accurate 3D hand and object meshes and detailed, dynamic contact information. It contains bi-manual articulation of objects such as scissors or laptops, where hand poses and object states evolve jointly in time. We propose two novel articulated hand-object interaction tasks: (1) Consistent motion reconstruction: Given a monocular video, the goal is to reconstruct two hands and articulated objects in 3D, so that their motions are spatio-temporally consistent. (2) Interaction field estimation: Dense relative hand-object distances must be estimated from images. We introduce two baselines ArcticNet and InterField, respectively and evaluate them qualitatively and quantitatively on ARCTIC. Our code and data are available at https://arctic.is.tue.mpg.de.
  [11d8aa488878e3612918421456c196fa858d7a30] "Fine motor skills during early childhood predict visuospatial deductive reasoning in adolescence." by Robert A. Cortes, Adam E. Green, R. Barr (2022)
    Abstract: Extensive evidence and theory suggest that the development of motor skills during infancy and early childhood initiates a "developmental cascade" for cognitive abilities, such as reading and math. Motor skills are closely connected with the development of spatial cognition, an ability that supports deductive reasoning. Despite the linkage between motor skills and spatial cognition, and spatial cognition with deductive reasoning, no research has explored the developmental connection between early motor skills and reasoning ability, a plausible pathway through which the developmental cascade operates. Drawing data from the 1970 British Cohort Study (N = 1,233; 95% British, 5% other race/ethnicity; 54% male, 46% female; 7% low income, 80% middle income, 12% high income), this study investigated whether there was a relationship between gross and fine motor skills in infancy (22 months of age) and early childhood (42 months of age) and visuospatial deductive reasoning in adolescence (at 10 and 16 years of age). Results indicated that fine but not gross motor skills during early childhood positively predicted reasoning in adolescence. Critically, the fine motor-reasoning association mediated the previously observed link between early fine motor skills and adolescent reading and math ability. These results deepen our understanding of developmental cascade theory and mental model theory by identifying visuospatial reasoning (i.e., mental modeling) as a potential mechanism through which motor skills initiate cognitive development and academic success in reading and math. These findings also highlight the importance of early intervention programs targeting motor skills and illuminate the impact of those interventions on later cognitive and academic skills. (PsycInfo Database Record (c) 2022 APA, all rights reserved).
  [c35831b0adef60e4497815fae077ff31137c73e1] "Dexterous Imitation Made Easy: A Learning-Based Framework for Efficient Dexterous Manipulation" by Sridhar Pandian Arunachalam, S. Silwal, Ben Evans (2022)
    Abstract: Optimizing behaviors for dexterous manipulation has been a longstanding challenge in robotics, with a variety of methods from model-based control to model-free reinforcement learning having been previously explored in literature. Such prior work often require extensive trial-and-error training along with task-specific tuning of reward functions, which makes applying dexterous manipulation for general purpose problems quite impractical. A sample-efficient and practical alternate to trial-and-error learning is imitation learning. However, collecting and learning from demonstrations in dexterous manipulation is quite challenging due to the high-dimensional action-space involved with multi-finger control. In this work, we propose ‘Dexterous Imitation Made Easy’ (DIME) a new imitation learning framework for dexterous manipulation. DIME only requires a single RGB camera that observes a human operator to teleoperate a robotic hand. Once demonstrations are collected, DIME employs state-of-the-art imitation learning methods to train dexterous manipulation policies. On real robot benchmarks we demonstrate that DIME can be used to solve complex, in-hand manipulation tasks such as ‘flipping’, ‘spinning’, and ‘rotating’ objects with just 30 demonstrations and no additional robot training. Our code, pre-collected demonstrations, and robot videos are publicly available at: https://nyu-robot-learning.github.io/dime.
  [5da5c2167a85ecb5d1ea22656ae36fdf995df0f2] "Learning robust perceptive locomotion for quadrupedal robots in the wild" by Takahiro Miki, Joonho Lee, Jemin Hwangbo (2022)
    Abstract: Legged robots that can operate autonomously in remote and hazardous environments will greatly increase opportunities for exploration into underexplored areas. Exteroceptive perception is crucial for fast and energy-efficient locomotion: Perceiving the terrain before making contact with it enables planning and adaptation of the gait ahead of time to maintain speed and stability. However, using exteroceptive perception robustly for locomotion has remained a grand challenge in robotics. Snow, vegetation, and water visually appear as obstacles on which the robot cannot step or are missing altogether due to high reflectance. In addition, depth perception can degrade due to difficult lighting, dust, fog, reflective or transparent surfaces, sensor occlusion, and more. For this reason, the most robust and general solutions to legged locomotion to date rely solely on proprioception. This severely limits locomotion speed because the robot has to physically feel out the terrain before adapting its gait accordingly. Here, we present a robust and general solution to integrating exteroceptive and proprioceptive perception for legged locomotion. We leverage an attention-based recurrent encoder that integrates proprioceptive and exteroceptive input. The encoder is trained end to end and learns to seamlessly combine the different perception modalities without resorting to heuristics. The result is a legged locomotion controller with high robustness and speed. The controller was tested in a variety of challenging natural and urban environments over multiple seasons and completed an hour-long hike in the Alps in the time recommended for human hikers. Description A legged locomotion controller achieves high robustness and speed in the wild by combining multimodal information.
  [86b42cac364985919987789795be7c3a577ee3de] "Detecting Twenty-thousand Classes using Image-level Supervision" by Xingyi Zhou, Rohit Girdhar, Armand Joulin (2022)
    Abstract: Current object detectors are limited in vocabulary size due to the small scale of detection datasets. Image classifiers, on the other hand, reason about much larger vocabularies, as their datasets are larger and easier to collect. We propose Detic, which simply trains the classifiers of a detector on image classification data and thus expands the vocabulary of detectors to tens of thousands of concepts. Unlike prior work, Detic does not need complex assignment schemes to assign image labels to boxes based on model predictions, making it much easier to implement and compatible with a range of detection architectures and backbones. Our results show that Detic yields excellent detectors even for classes without box annotations. It outperforms prior work on both open-vocabulary and long-tail detection benchmarks. Detic provides a gain of 2.4 mAP for all classes and 8.3 mAP for novel classes on the open-vocabulary LVIS benchmark. On the standard LVIS benchmark, Detic obtains 41.7 mAP when evaluated on all classes, or only rare classes, hence closing the gap in performance for object categories with few samples. For the first time, we train a detector with all the twenty-one-thousand classes of the ImageNet dataset and show that it generalizes to new datasets without finetuning. Code is available at \url{https://github.com/facebookresearch/Detic}.
  [e77c484af99fc1eb3d3c36699ac81822e98cb74d] "Image Segmentation Using Text and Image Prompts" by Timo Lüddecke, Alexander S. Ecker (2021)
    Abstract: Image segmentation is usually addressed by training a model for a fixed set of object classes. Incorporating additional classes or more complex queries later is expensive as it requires re-training the model on a dataset that encompasses these expressions. Here we propose a system that can generate image segmentations based on arbitrary prompts at test time. A prompt can be either a text or an image. This approach enables us to create a unified model (trained once) for three common segmentation tasks, which come with distinct challenges: referring expression segmentation, zero-shot segmentation and one-shot segmentation. We build upon the CLIP model as a backbone which we extend with a transformer-based decoder that enables dense prediction. After training on an extended version of the PhraseCut dataset, our system generates a binary segmentation map for an image based on a free-text prompt or on an additional image expressing the query. We analyze different variants of the latter image-based prompts in detail. This novel hybrid input allows for dynamic adaptation not only to the three segmentation tasks mentioned above, but to any binary segmentation task where a text or image query can be formulated. Finally, we find our system to adapt well to generalized queries involving affordances or properties. Code is available at https://eckerlab.org/code/CLIPSeg
  [69ee9b3a915951cc84b74599a3a2699a66d4004f] "CLIPort: What and Where Pathways for Robotic Manipulation" by Mohit Shridhar, Lucas Manuelli, D. Fox (2021)
    Abstract: How can we imbue robots with the ability to manipulate objects precisely but also to reason about them in terms of abstract concepts? Recent works in manipulation have shown that end-to-end networks can learn dexterous skills that require precise spatial reasoning, but these methods often fail to generalize to new goals or quickly learn transferable concepts across tasks. In parallel, there has been great progress in learning generalizable semantic representations for vision and language by training on large-scale internet data, however these representations lack the spatial understanding necessary for fine-grained manipulation. To this end, we propose a framework that combines the best of both worlds: a two-stream architecture with semantic and spatial pathways for vision-based manipulation. Specifically, we present CLIPort, a language-conditioned imitation-learning agent that combines the broad semantic understanding (what) of CLIP [1] with the spatial precision (where) of Transporter [2]. Our end-to-end framework is capable of solving a variety of language-specified tabletop tasks from packing unseen objects to folding cloths, all without any explicit representations of object poses, instance segmentations, memory, symbolic states, or syntactic structures. Experiments in simulated and real-world settings show that our approach is data efficient in few-shot settings and generalizes effectively to seen and unseen semantic concepts. We even learn one multi-task policy for 10 simulated and 9 real-world tasks that is better or comparable to single-task policies.
  [b95b3d49086ec84df6d81075fbaf502292046132] "FrankMocap: A Monocular 3D Whole-Body Pose Estimation System via Regression and Integration" by Yu Rong, Takaaki Shiratori, H. Joo (2021)
    Abstract: 3D human pose estimation can facilitate various applications, such as assistive technologies and AR/VR. Most existing monocular 3D pose estimation approaches only focus on a single body part, neglecting the fact that the essential nuance of human motion is conveyed through a concert of subtle movements of face, hands, and body. In this paper, we present FrankMocap, a fast and accurate whole-body 3D pose estimation system that can produce 3D face, hands, and body simultaneously from in-the-wild monocular images. The idea of FrankMocap is its modular design: We first run 3D pose regression methods for face, hands, and body independently, followed by composing the regression outputs via an integration module. The separate regression modules allow us to take full advantage of their state-of-the-art performances without compromising the original accuracy and reliability in practice. We develop three different integration modules that trade off between latency and accuracy. All of them are capable of providing simple yet effective solutions to unify the separate outputs into seamless whole-body pose estimation results. We quantitatively and qualitatively demonstrate that our modularized system outperforms both the optimization-based and end-to-end methods of estimating whole-body pose.
  [93230bed6246400949ac514df46fc1c56af80ec2] "DexMV: Imitation Learning for Dexterous Manipulation from Human Videos" by Yuzhe Qin, Yueh-Hua Wu, Shaowei Liu (2021)
    Abstract: . While significant progress has been made on understanding hand-object interactions in computer vision, it is still very challenging for robots to perform complex dexterous manipulation. In this paper, we propose a new platform and pipeline DexMV ( Dex terous M anipulation from V ideos) for imitation learning. We design a platform with: (i) a simulation system for complex dexterous manipulation tasks with a multi-finger robot hand and (ii) a computer vision system to record large-scale demonstrations of a human hand conducting the same tasks. In our novel pipeline, we extract 3D hand and object poses from videos, and propose a novel demonstration translation method to convert human motion to robot demonstrations. We then apply and benchmark multiple imitation learning algorithms with the demonstrations. We show that the demonstrations can indeed improve robot learning by a large margin and solve the complex tasks which reinforcement learning alone cannot solve. More details can be found in the project page.
  [1ca5ff6555d9fc634d3858d1fda9b3de2a91b13a] "RMA: Rapid Motor Adaptation for Legged Robots" by Ashish Kumar, Zipeng Fu, Deepak Pathak (2021)
    Abstract: Successful real-world deployment of legged robots would require them to adapt in real-time to unseen scenarios like changing terrains, changing payloads, wear and tear. This paper presents Rapid Motor Adaptation (RMA) algorithm to solve this problem of real-time online adaptation in quadruped robots. RMA consists of two components: a base policy and an adaptation module. The combination of these components enables the robot to adapt to novel situations in fractions of a second. RMA is trained completely in simulation without using any domain knowledge like reference trajectories or predefined foot trajectory generators and is deployed on the A1 robot without any fine-tuning. We train RMA on a varied terrain generator using bioenergetics-inspired rewards and deploy it on a variety of difficult terrains including rocky, slippery, deformable surfaces in environments with grass, long vegetation, concrete, pebbles, stairs, sand, etc. RMA shows state-of-the-art performance across diverse real-world as well as simulation experiments. Video results at https://ashish-kmr.github.io/rma-legged-robots/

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
          "text": "Differentiable contact-rich grasp synthesis using gradient-based optimization achieves physically realistic, stable grasps with 4× denser contact than analytic methods for high-DOF multi-fingered hands.",
          "paper_ids": ["1e2bae2f616428c10cfc54d2d416fc2ddec431fc"]
        },
        {
          "text": "Learning from large-scale human demonstrations via motion retargeting and generative models enables successful sim-to-real transfer of dexterous manipulation policies to real anthropomorphic hands.",
          "paper_ids": ["821652026a20d9af2dfe8063c07af3e440877ae6", "93230bed6246400949ac514df46fc1c56af80ec2"]
        },
        {
          "text": "Imitation learning with minimal demonstrations (30 examples) is sufficient to learn complex in-hand manipulation tasks (flipping, spinning, rotating) without additional robot training.",
          "paper_ids": ["c35831b0adef60e4497815fae077ff31137c73e1"]
        },
        {
          "text": "Large-scale video datasets with synchronized 3D annotations for hands, objects, and contact information provide the ground truth needed to train dexterous manipulation models.",
          "paper_ids": ["35ddd30024c4390d8e8f363d1a1e8c0e74654643"]
        },
        {
          "text": "Multi-modal architectures combining semantic understanding with spatial precision generalize across diverse manipulation tasks and enable transfer from simulation to real-world settings.",
          "paper_ids": ["69ee9b3a915951cc84b74599a3a2699a66d4004f"]
        },
        {
          "text": "Accurate monocular 3D hand pose estimation is a critical prerequisite for automatic extraction and retargeting of human manipulation demonstrations for robot learning.",
          "paper_ids": ["b95b3d49086ec84df6d81075fbaf502292046132", "93230bed6246400949ac514df46fc1c56af80ec2"]
        },
        {
          "text": "Vision-based demonstration extraction pipelines that recover hand and object poses from video enable large-scale collection of manipulation training data without specialized capture hardware.",
          "paper_ids": ["93230bed6246400949ac514df46fc1c56af80ec2"]
        }
      ]
    }
  ]
}
```
```
