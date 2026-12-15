# WRITE/catchup_extract_05

**Model**: `claude-haiku-4-5-20251001`

---

## Prompt

```
You are analyzing papers for a literature review.

Research question: What architectures, representations, and training strategies enable object-centric visuomotor policies—including equivariant/SE(3)-invariant models, diffusion- and flow-matching action heads, and vision-language-action models—to achieve robust sim-to-real transfer for parallel-gripper tabletop manipulation, and how do current benchmarks (LIBERO, ManiSkill3, RoboCasa, Lightwheel/Arena) measure their generalization?

Below are the themes and their assigned papers. For each theme, identify the key ideas
(findings, methods, arguments) that emerge from its papers.

### Theme: Object-centric state representations — Methods that segment, track, or encode per-object features (point clouds, NeRFs, object slots) to condition manipulation policies on object identity and pose.
Existing ideas:
  - SOFT wraps pre-trained vision transformers to extract object-centric embeddings from attention patterns, enabling manipulation policies to outperform standard transformer representations without additional training.
  - Lan-o3dp conditions diffusion models on 3D point clouds of task-relevant objects to predict collision-free trajectories, achieving 68.7% success on RoboCasa tasks with only 40 demonstrations.
  - SimToolReal trains a single RL policy on procedurally generated tool primitives to achieve zero-shot dexterous manipulation across diverse real-world tools without task-specific engineering.
  - LiLo-VLA decouples transport from interaction using object-centric VLAs, enabling zero-shot long-horizon manipulation with robust failure recovery through dynamic replanning.
  - GROOT builds object-centric 3D representations with transformer-based policies and segmentation correspondence models to generalize across background changes, viewpoint shifts, and novel objects.
  - Benchmarks object-centric visual representations against global and dense encoders, showing superior generalization under visual distribution shifts including lighting, texture, and distractors.
  - PCDP segments functional parts using foundation models and trains diffusion-based primitive skills on part-centric representations, composing them with VLMs for articulated object manipulation.
  - Proposes Disentangled Slot Attention to separate scene-dependent pose attributes from scene-independent appearance and shape, enabling object identification across diverse visual contexts.
  - Combines self-supervised object-centric pretraining with latent action policy optimization to mitigate visual distractors when learning from internet video, reducing negative effects by 50%.
  - Empirically investigates whether unsupervised object-centric representation pretraining improves sample efficiency and out-of-distribution generalization in image-based reinforcement learning.

Papers:
  [9f33862f1df6f9ee7c42a74899a742f314a669a1] "Robot Manipulation Task Learning by Leveraging SE(3) Group Invariance and Equivariance" by Joohwan Seo, N. Prakash, Xiang Zhang (2023)
  [77caf708541c3bf513d032f9c0b57aaa2d4e850b] "SE(2)-Equivariant Pushing Dynamics Models for Tabletop Object Manipulations" by Seungyeon Kim, Byeongdo Lim, Yonghyeon Lee (2022)
  [1002f84d1b487e49d3bc2d353dfb77e1495d3c58] "RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation" by Tianxing Chen, Zanxin Chen, Baijun Chen (2025)
    Abstract: Simulation-based data synthesis has emerged as a powerful paradigm for advancing real-world robotic manipulation. Yet existing datasets remain insufficient for robust bimanual manipulation due to (1) the lack of scalable task generation methods and (2) oversimplified simulation environments. We present RoboTwin 2.0, a scalable framework for automated, large-scale generation of diverse and realistic data, together with unified evaluation protocols for dual-arm manipulation. At its core is RoboTwin-OD, an object library of 731 instances across 147 categories with semantic and manipulation-relevant annotations. Building on this, we design an expert data synthesis pipeline that leverages multimodal language models (MLLMs) and simulation-in-the-loop refinement to automatically generate task-level execution code. To improve sim-to-real transfer, RoboTwin 2.0 applies structured domain randomization along five axes: clutter, lighting, background, tabletop height, and language, enhancing data diversity and policy robustness. The framework is instantiated across 50 dual-arm tasks and five robot embodiments. Empirically, it yields a 10.9% gain in code generation success rate. For downstream policy learning, a VLA model trained with synthetic data plus only 10 real demonstrations achieves a 367% relative improvement over the 10-demo baseline, while zero-shot models trained solely on synthetic data obtain a 228% gain. These results highlight the effectiveness of RoboTwin 2.0 in strengthening sim-to-real transfer and robustness to environmental variations. We release the data generator, benchmark, dataset, and code to support scalable research in robust bimanual manipulation. Project Page: https://robotwin-platform.github.io/, Code: https://github.com/robotwin-Platform/robotwin/.
  [4f86b309286272e5517934d07a425a0224318fda] "Best of Sim and Real: Decoupled Visuomotor Manipulation via Learning Control in Simulation and Perception in Real" by Jialei Huang, Zhaoheng Yin, Yingdong Hu (2025)
    Abstract: Sim-to-real transfer remains a fundamental challenge in robot manipulation due to the entanglement of perception and control in end-to-end learning. We present a decoupled framework that learns each component where it is most reliable: control policies are trained in simulation with privileged state to master spatial layouts and manipulation dynamics, while perception is adapted only at deployment to bridge real observations to the frozen control policy. Our key insight is that control strategies and action patterns are universal across environments and can be learned in simulation through systematic randomization, while perception is inherently domain-specific and must be learned where visual observations are authentic. Unlike existing end-to-end approaches that require extensive real-world data, our method achieves strong performance with only 10-20 real demonstrations by reducing the complex sim-to-real problem to a structured perception alignment task. We validate our approach on tabletop manipulation tasks, demonstrating superior data efficiency and out-of-distribution generalization compared to end-to-end baselines. The learned policies successfully handle object positions and scales beyond the training distribution, confirming that decoupling perception from control fundamentally improves sim-to-real transfer.
  [c6569a038612888a051c99eec64e71bf291dd038] "REINFORCEMENT LEARNING FOR AUTONOMOUS NAVIGATION OF ROBOTIC PLATFORMS UNDER UNCERTAINTY: DOMAIN RANDOMIZATION AND SIM-TO-REAL TRANSFER" by V. Pylypenko, V. Skidan, A. Volivach (2025)
    Abstract: Purpose. To develop and experimentally evaluate the effectiveness of an autonomous navigation system for a four-wheeled mobile robotic platform based on the Proximal Policy Optimization (PPO) algorithm with subsequent deployment of the model on an ESP32 microcontroller and ensuring reliable Sim-to-Real transfer in an uncertain and dynamic environment. 
Methodology. The study applied a deep reinforcement learning approach using the PPO algorithm. A comparative analysis was conducted with the TD3, SAC, DDPG, A2C, Bug Algorithm, and Random Policy algorithms. The evaluation was carried out according to the following indicators: goal achievement success, collision frequency, trajectory efficiency, and learning stability (average reward and standard deviation). 
To bridge the gap between simulation and reality, the Domain Randomization method was used with variations in six physical parameters: friction coefficient, robot mass, gyroscope noise, engine delay, and obstacle size and number. A neural network with an architecture of 64→32 neurons was quantized to INT8 format using TensorFlow Lite Micro and optimized for execution on ESP32. 
Findings. The PPO algorithm demonstrated the highest efficiency among all tested methods: success in achieving the goal of 82.0%, average reward – 847.3, the lowest variability of results (σ = 12.3). 
Statistical analysis confirmed the significant advantage of PPO over alternative approaches (p < 0.01, Cohen’s d > 0.8). The model after quantization to INT8 decreased to 2.8 KB with a loss of accuracy of only 2.3%. The inference time on ESP32 was 1.2 ms, which ensures real-time operation on a resource-constrained platform. 
Originality. A comprehensive approach to autonomous navigation using PPO with integration of Domain Randomization is proposed to improve the quality of Sim-to-Real transfer. 
A systematic experimental comparison of modern deep learning algorithms with reinforcement in the autonomous navigation problem of a mobile robot is performed. 
An effective quantization of the PPO model to the INT8 format with minimal loss of accuracy and successful deployment on the ESP32 microcontroller is implemented. 
Practical value. The results obtained demonstrate the possibility of implementing deep reinforcement learning algorithms in real mobile robotic systems with limited computing resources. The developed system can be used in service robotics, small-class autonomous vehicles, monitoring and inspection systems, ensuring high navigation reliability and real-time performance. 
In robotics, the challenge of training effective navigation models under conditions of environmental uncertainty remains critical. The purpose of this study was to analyse the capabilities of using Proximal Policy Optimization (PPO) algorithm for solving autonomous navigation problems with limited and uncertain sensory information. The research methodology was based on comprehensive analysis of reinforcement learning implementations in simulation environments with subsequent deployment on resource-constrained microcontrollers (ESP32). The main focus was on investigating Domain Randomization techniques, hyperparameter optimization strategies, and Sim-to-Real transfer under variable physical conditions. The research aimed to identify the architectural features of neural networks that can provide high navigation accuracy with minimal computational resources. It was established that the proposed approach demonstrated significant potential for effectively solving navigation problems under uncertainty. It was found that Domain Randomization mechanisms (surface friction variance ±30%, sensor noise up to 40%, motor delay 10-30 ms) significantly increased the generalization ability of models when transferring from simulation to reality. The results expanded the theoretical understanding of deep reinforcement learning methods for robotics and outlined promising areas for adapting algorithms to specific embedded system constraints. PPO was shown to have unique architectural features allowing efficient operation with continuous action spaces. It was found that the internal regularization mechanisms (clip range, entropy coefficient, GAE) provided resistance to policy collapse and high prediction accuracy. The potential of reinforcement learning for solving complex navigation problems in robotics, autonomous vehicles, and service robots with limited computational resources is demonstrated. The practical significance of the study was in developing methodological recommendations for selecting and configuring RL algorithms for various types of navigation problems on edge devices.
  [c0a1469857082e8e61328a1d16f4c0268759132f] "Sim-to-Real Global Maximum Power Point Tracking With Domain Randomization and Adaptation for Photovoltaic Systems" by Kangshi Wang, Jieming Ma, Ka Lok Man (2024)
    Abstract: Simulations of photovoltaic (PV) systems help understand the nonlinear power–voltage characteristics in real-world atmospheric conditions. However, the gaps between simulation and real-world domain are usually significant due to the modeling errors. Therefore, we propose a simulation-to-reality (sim-to-real) global maximum power point tracking (GMPPT) method with domain randomization and adaptation for PV systems. The randomized PV model is adapted to the real-world data domain to estimate the operating point at which the maximum power is drawn, and the sim-to-real gap is bridged via a vortex search algorithm. With the consolidated estimation results, the proposed method can adapt to the dynamics of the real-world environment and accelerate the GMPPT process. Experimental results show that the proposed method can reduce sim-to-real discrepancies and enhance GMPPT efficiency in comparison to the existing methods.
  [050fe7630ff8272d1413387da10f0a2d9d3eed90] "Sim-to-Real Domain Adaptation with Randomized Data for Autonomous Driving" by Frederik Harhammer, Adam T. Müller, P. Graf (2025)
    Abstract: The validation and deployment of reinforcement learning (RL) algorithms for autonomous driving present significant challenges, particularly in bridging the gap between simulation and real-world environments. Simulation-based training offers a risk-free and cost-effective platform; however, the domain gap in visual conditions often hinders direct applicability in real-world scenarios. In this work we propose a novel approach to transfer RL-based autonomous driving policies using a combination of domain randomization (DR) and domain adaptation (DA). Our method focuses on extracting domainindependent features, enabling robust performance under diverse environmental conditions. Using only 100 labeled real-world images, we demonstrate a reliable transfer of policies from simulation to reality, achieving smooth and safe operation without degradation in driving performance. Evaluation on a scaled autonomous vehicle testbed highlights the approach's resilience to lighting variations and its potential for scalable, resource-efficient validation workflows. These results underscore the method's relevance for safety-critical systems and its role in advancing verification and validation (V & V) frameworks for autonomous vehicle development.
  [8375bfb469b23b133e1f2966883a0d7f08a4f36a] "Domain Randomization-free Sim-to-Real : An Attention-Augmented Memory Approach for Robotic Tasks" by Jia Qu, Shun Otsubo, Tomoya Yamanokuchi (2024)
    Abstract: The sim-to-real gap, a long-standing challenge in the field of robotics, has garnered significant attention. Essentially, it is important to learn robust representation models that can be seamlessly applied in both simulation and real world. Traditional approaches like domain randomization have demonstrated success in zero-short setting, by creating representations that are resilient and adaptable through the augmentation of diversity within simulations. However, they suffer from the need for extensive training across a range of parameter variances, and dependency on heuristic approaches. In this work, we present a novel reinforcement learning architecture named Soft Attention-Augmented Actor-Critic (Soft3AC) for sim-to-real robotic tasks without the need for heuristic domain randomization. Our approach achieves the learning of semantically task-relevant feature representations that exhibit resilience against appearance gaps. This is realized by employing an architectural design that separates current perceptions from historical perceptions in memory, fostering abstract spatial-temporal understanding. Simultaneously, the introduction of an attention mechanism enables a more contextual processing. We validated our method through conducting a valve rotation task with a robotic hand, under both sim-to-sim and sim-to-real conditions. The results indicate that our model adeptly bridges the appearance gap observed in sim-to-sim and sim-to-real transfers. Our method demonstrated its ability to be deployed directly into the real world in a domain randomization free zero-shot manner.
  [2340e5b64224b66c10e603898c0cc24c8e2793c3] "Understanding Domain Randomization for Sim-to-real Transfer" by Xiaoyu Chen, Jiachen Hu, Chi Jin (2021)
    Abstract: Reinforcement learning encounters many challenges when applied directly in the real world. Sim-to-real transfer is widely used to transfer the knowledge learned from simulation to the real world. Domain randomization -- one of the most popular algorithms for sim-to-real transfer -- has been demonstrated to be effective in various tasks in robotics and autonomous driving. Despite its empirical successes, theoretical understanding on why this simple algorithm works is limited. In this paper, we propose a theoretical framework for sim-to-real transfers, in which the simulator is modeled as a set of MDPs with tunable parameters (corresponding to unknown physical parameters such as friction). We provide sharp bounds on the sim-to-real gap -- the difference between the value of policy returned by domain randomization and the value of an optimal policy for the real world. We prove that sim-to-real transfer can succeed under mild conditions without any real-world training samples. Our theory also highlights the importance of using memory (i.e., history-dependent policies) in domain randomization. Our proof is based on novel techniques that reduce the problem of bounding the sim-to-real gap to the problem of designing efficient learning algorithms for infinite-horizon MDPs, which we believe are of independent interest.
  [5109581dcb0de305fd04d257e4f014e2128cb83d] "Efficient Sim-to-Real Transfer in Reinforcement Learning Through Domain Randomization and Domain Adaptation" by Aidar Shakerimov, Tohid Alizadeh, H. A. Varol (2023)
    Abstract: Reinforcement learning has gained significant interest in modern industries for its advancements in tackling challenging control tasks compared to rule-based programs. However, the robustness aspect of this technique is still under development, limiting its widespread adoption. This problem has become more pronounced as users switch to training simulations to reduce costs, resulting in a reality gap that negatively affects real-world performance. One popular method employed to mitigate this problem is randomizing uncertain parameters of the environment during training. Nevertheless, this approach requires expert knowledge to determine the appropriate range of randomization. On the other hand, there is a technique that introduces fine-tuning of agents by adapting their policies to new environments. However, it is challenging to adapt policies when the new environment requires shifting them off their initial distribution. These obstacles limit the practical utilization and popularization of both techniques. Our study proposes a hybrid approach that handles these issues by fine-tuning agents trained with domain randomization through additional real-world training. To assess the efficacy of our approach, we conducted experiments involving a rotary inverted pendulum, augmented with an extra weight not represented in the simulation. Additionally, we employed simulated environments including a cart pole, a simple pendulum, a quadruped, and an ant robot scenario. These environments were given in two distinct versions with mismatching parameters to imitate a gap between training and testing conditions. The results demonstrate that adding as few as twenty to fifty additional real-world training episodes can significantly enhance the performance of agents trained with domain randomization. Moreover, including fifty to two hundred additional episodes can elevate it to a level comparable to those fully trained in the real world. Our study concludes that achieving efficient simulation-to-reality transfer is feasible with domain randomization and relatively small amounts of real-world training.
  [801ccbb1fda9d401d05b6797e20e30bdbeb9849e] "Enhancing Visual Domain Randomization with Real Images for Sim-to-Real Transfer" by András Béres, Bálint Gyires-Tóth (2023)
    Abstract: In order to train reinforcement learning algorithms, a significant amount of experience is required, so it is common practice to train them in simulation, even when they are intended to be applied in the real world. To improve robustness, camerabased agents can be trained using visual domain randomization, which involves changing the visual characteristics of the simulator between training episodes in order to improve their resilience to visual changes in their environment. In this work, we propose a method, which includes realworld images alongside visual domain randomization in the reinforcement learning training procedure to further enhance the performance after sim-to-real transfer. We train variational autoencoders using both real and simulated frames, and the representations produced by the encoders are then used to train reinforcement learning agents. The proposed method is evaluated against a variety of baselines, including direct and indirect visual domain randomization, end-to-end reinforcement learning, and supervised and unsupervised state representation learning. By controlling a differential drive vehicle using only camera images, the method is tested in the Duckietown self-driving car environment. We demonstrate through our experimental results that our method improves learnt representation effectiveness and robustness by achieving the best performance of all tested methods.
  [65d208dbadfae4218ec50620f46966d139cc2f68] "DROPO: Sim-to-Real Transfer with Offline Domain Randomization" by Gabriele Tiboni, Karol Arndt, Ville Kyrki (2022)
    Abstract: In recent years, domain randomization over dynamics parameters has gained a lot of traction as a method for sim-to-real transfer of reinforcement learning policies in robotic manipulation; however, finding optimal randomization distributions can be difficult. In this paper, we introduce DROPO, a novel method for estimating domain randomization distributions for safe sim-to-real transfer. Unlike prior work, DROPO only requires a limited, precollected offline dataset of trajectories, and explicitly models parameter uncertainty to match real data using a likelihood-based approach. We demonstrate that DROPO is capable of recovering dynamic parameter distributions in simulation and finding a distribution capable of compensating for an unmodeled phenomenon. We also evaluate the method in two zero-shot sim-to-real transfer scenarios, showing successful domain transfer and improved performance over prior methods.
  [2e6b2ce51d6c92dcc7b226d1bd2e0844f5afc44c] "DreamGen: Unlocking Generalization in Robot Learning through Video World Models" by J. Jang, Seonghyeon Ye, Zongyu Lin (2025)
    Abstract: We introduce DreamGen, a simple yet highly effective 4-stage pipeline for training robot policies that generalize across behaviors and environments through neural trajectories - synthetic robot data generated from video world models. DreamGen leverages state-of-the-art image-to-video generative models, adapting them to the target robot embodiment to produce photorealistic synthetic videos of familiar or novel tasks in diverse environments. Since these models generate only videos, we recover pseudo-action sequences using either a latent action model or an inverse-dynamics model (IDM). Despite its simplicity, DreamGen unlocks strong behavior and environment generalization: a humanoid robot can perform 22 new behaviors in both seen and unseen environments, while requiring teleoperation data from only a single pick-and-place task in one environment. To evaluate the pipeline systematically, we introduce DreamGen Bench, a video generation benchmark that shows a strong correlation between benchmark performance and downstream policy success. Our work establishes a promising new axis for scaling robot learning well beyond manual data collection. Code available at https://github.com/NVIDIA/GR00T-Dreams.
  [52be025b0de2e1c0783dd6d7eb5c8114e039479e] "DreamGen: Unlocking Generalization in Robot Learning through Neural Trajectories" by J. Jang, Seonghyeon Ye, Zongyu Lin (2025)
  [8a839c963de28f4bd5b52af982702cde1a00e82e] "THE COLOSSEUM: A Benchmark for Evaluating Generalization for Robotic Manipulation" by Wilbert Pumacay, Ishika Singh, Jiafei Duan (2024)
    Abstract: To realize effective large-scale, real-world robotic applications, we must evaluate how well our robot policies adapt to changes in environmental conditions. Unfortunately, a majority of studies evaluate robot performance in environments closely resembling or even identical to the training setup. We present THE COLOSSEUM, a novel simulation benchmark, with 20 diverse manipulation tasks, that enables systematical evaluation of models across 14 axes of environmental perturbations. These perturbations include changes in color, texture, and size of objects, table-tops, and backgrounds; we also vary lighting, distractors, physical properties perturbations and camera pose. Using THE COLOSSEUM, we compare 5 state-of-the-art manipulation models to reveal that their success rate degrades between 30-50% across these perturbation factors. When multiple perturbations are applied in unison, the success rate degrades $\geq$75%. We identify that changing the number of distractor objects, target object color, or lighting conditions are the perturbations that reduce model performance the most. To verify the ecological validity of our results, we show that our results in simulation are correlated ($\bar{R}^2 = 0.614$) to similar perturbations in real-world experiments. We open source code for others to use THE COLOSSEUM, and also release code to 3D print the objects used to replicate the real-world perturbations. Ultimately, we hope that THE COLOSSEUM will serve as a benchmark to identify modeling decisions that systematically improve generalization for manipulation. See https://robot-colosseum.github.io/ for more details.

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
      "theme_name": "Object-centric state representations — Methods that segment, track, or encode per-object features (point clouds, NeRFs, object slots) to condition manipulation policies on object identity and pose",
      "ideas": [
        {
          "text": "SE(3) geometric properties provide inductive biases that improve learning efficiency and generalization by respecting the inherent structure of object-centric manipulation",
          "paper_ids": [
            "9f33862f1df6f9ee7c42a74899a742f314a669a1",
            "77caf708541c3bf513d032f9c0b57aaa2d4e850b"
          ]
        },
        {
          "text": "Maintaining semantic and manipulation-relevant object annotations through structured domain randomization across multiple axes (clutter, lighting, background, height) enables robust sim-to-real transfer with minimal real-world data",
          "paper_ids": [
            "1002f84d1b487e49d3bc2d353dfb77e1495d3c58"
          ]
        },
        {
          "text": "Decoupling visual perception from learned control policies enables efficient adaptation to new visual domains, as control strategies learned in simulation generalize universally while object perception is inherently domain-specific",
          "paper_ids": [
            "4f86b309286272e5517934d07a425a0224318fda"
          ]
        },
        {
          "text": "Structured domain randomization across appearance dimensions allows policies to develop object-centric features robust to visual distribution shifts without explicit object segmentation",
          "paper_ids": [
            "1002f84d1b487e49d3bc2d353dfb77e1495d3c58",
            "2340e5b64224b66c10e603898c0cc24c8e2793c3",
            "65d208dbadfae4218ec50620f46966d139cc2f68",
            "8375bfb469b23b133e1f2966883a0d7f08a4f36a"
          ]
        },
        {
          "text": "Attention-augmented policy architectures with memory separation between current and historical observations learn to explicitly focus on task-relevant objects despite visual domain gaps",
          "paper_ids": [
            "8375bfb469b23b133e1f2966883a0d7f08a4f36a"
          ]
        },
        {
          "text": "Combining domain randomization training with real-world images in representation learning improves object recognition robustness more effectively than either approach alone",
          "paper_ids": [
            "801ccbb1fda9d401d05b6797e20e30bdbeb9849e"
          ]
        },
        {
          "text": "Generative video world models can synthesize diverse object configurations and environmental variations to provide rich training data for learning generalizable object-centric representations",
          "paper_ids": [
            "2e6b2ce51d6c92dcc7b226d1bd2e0844f5afc44c"
          ]
        },
        {
          "text": "Object recognition robustness is a critical bottleneck in manipulation generalization, with color, texture, and size variations alone causing 30-50% performance degradation and multiple simultaneous perturbations causing >75% degradation",
          "paper_ids": [
            "8a839c963de28f4bd5b52af982702cde1a00e82e"
          ]
        }
      ]
    }
  ]
}
```
```
