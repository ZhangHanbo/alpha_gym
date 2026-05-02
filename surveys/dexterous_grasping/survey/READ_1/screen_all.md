# READ_1/screen_all

**Model**: `haiku`

---

## Prompt

```
research_question: What simulation benchmarks, large-scale grasp datasets, and learning algorithms currently support dexterous multi-finger grasping for anthropomorphic robotic hands, and how effectively do sim-to-real transfer methods bridge the gap between simulated environments (SAPIEN/ManiSkill, Isaac Lab, PyBullet) and physical platforms (LEAP, Allegro, Shadow)?

themes (5):
  1. Simulation Benchmarks for Dexterous Grasping: Comparison of benchmark suites (DexArt, DexterousHands, HANDFUL, DexH2R) across task diversity, physics fidelity, hand morphologies, and standardized evaluation protocols
  2. Large-Scale Grasp Datasets: Construction methodology, scale, and coverage of datasets like DexGraspNet 2.0 and Dex1B for training and evaluating dexterous grasp policies
  3. Learning Algorithms for Multi-Finger Control: RL (PPO, SAC, model-based), imitation learning from human demonstrations, and generative/diffusion-based grasp synthesis methods applied to high-DoF hands
  4. Simulation Platforms and Physics Engines: Capabilities and trade-offs of SAPIEN/ManiSkill, Isaac Lab/Gym, and PyBullet for contact-rich dexterous manipulation including GPU parallelism, contact modeling, and sensor simulation
  5. Sim-to-Real Transfer for Dexterous Hands: Domain randomization, system identification, teacher-student distillation, and tactile-informed methods enabling policies trained in simulation to deploy on LEAP, Allegro, and Shadow hands

candidates (89):
  [86e8d3a19a8a871d21d8561d2bc85449cf32d124] "DexGraspNet 2.0: Learning Generative Dexterous Grasping in Large-scale Synthetic Cluttered Scenes" (2024) — Grasping in cluttered scenes remains highly challenging for dexterous hands due to the scarcity of data. To address this problem, we present a large-scale synthetic benchmark, encompassing 1319 object
  [ec1e88003d1a5de1aab0151414b69735fc6705ff] "Dexterous Functional Grasping" (2023) — While there have been significant strides in dexterous manipulation, most of it is limited to benchmark tasks like in-hand reorientation which are of limited utility in the real world. The main benefi
  [5b44681e25da5ae1e6fe2dbb63dc196040b97a7a] "Real Robot Challenge 2022: Learning Dexterous Manipulation from Offline Data in the Real World" (2023) — Experimentation on real robots is demanding in terms of time and costs. For this reason, a large part of the reinforcement learning (RL) community uses simulators to develop and benchmark algorithms. 
  [f89b6fdb879fcd055a86da37caa342a2738744cb] "DexH2R: A Benchmark for Dynamic Dexterous Grasping in Human-to-Robot Handover" (2025) — Handover between a human and a dexterous robotic hand is a fundamental yet challenging task in human-robot collaboration. It requires handling dynamic environments and a wide variety of objects and de
  [f02c1e8f8a35f76870d68946fccf54a39c0de125] "RobustDexGrasp: Robust Dexterous Grasping of General Objects" (2025) — The ability to robustly grasp a variety of objects is essential for dexterous robots. In this paper, we present a framework for zero-shot dynamic dexterous grasping using single-view visual inputs, de
  [65db207ffd13ffc25fc9628367354915f7dfa186] "ClutterDexGrasp: A Sim-to-Real System for General Dexterous Grasping in Cluttered Scenes" (2025) — Dexterous grasping in cluttered scenes presents significant challenges due to diverse object geometries, occlusions, and potential collisions. Existing methods primarily focus on single-object graspin
  [9f279b717e1cb1b82fdc85f35654052d2001e8c3] "ADG-Net: A Sim2Real Multimodal Learning Framework for Adaptive Dexterous Grasping" (2025) — In this article, a novel simulation-to-real (sim2real) multimodal learning framework is proposed for adaptive dexterous grasping and grasp status prediction. A two-stage approach is built upon the Isa
  [1cd8ed62bb4a1ee4040ac84e8ebacbc5cc8a5b64] "An overview of learning-based dexterous grasping: recent advances and future directions" (2025) — 
  [4d1487a5b9334909fd4146da90f657b11b04764e] "FunGrasp: Functional Grasping for Diverse Dexterous Hands" (2025) — Functional grasping is essential for humans to perform specific tasks, such as grasping scissors by the finger holes to cut materials or by the blade to safely hand them over. Enabling dexterous robot
  [d472f2cce93b044241bc0418d2bdaa3a0dfa3e45] "Language-Guided Dexterous Functional Grasping by LLM Generated Grasp Functionality and Synergy for Humanoid Manipulation" (2025) — Dexterous Functional Grasping (DFG) is the crucial first step for humanoid robots to perform generalized manipulation tasks. However, enabling robots to learn language-guided DFG skills in real-world 
  [2204.13879v2] "DGBench: An Open-Source, Reproducible Benchmark for Dynamic Grasping" (2022) — This paper introduces DGBench, a fully reproducible open-source testing system to enable benchmarking of dynamic grasping in environments with unpredictable relative motion between robot and object. W
  [2502.00396v2] "Dexterous Cable Manipulation: Taxonomy, Multi-Fingered Hand Design, and Long-Horizon Manipulation" (2025) — Existing research that addressed cable manipulation relied on two-fingered grippers, which make it difficult to perform similar cable manipulation tasks that humans perform. However, unlike dexterous 
  [2210.02697v2] "DexGraspNet: A Large-Scale Robotic Dexterous Grasp Dataset for General Objects Based on Simulation" (2022) — Robotic dexterous grasping is the first step to enable human-like dexterous object manipulation and thus a crucial robotic technology. However, dexterous grasping is much more under-explored than obje
  [2104.02271v1] "Attribute-Based Robotic Grasping with One-Grasp Adaptation" (2021) — Robotic grasping is one of the most fundamental robotic manipulation tasks and has been actively studied. However, how to quickly teach a robot to grasp a novel target object in clutter remains challe
  [2404.18135v1] "Dexterous Grasp Transformer" (2024) — In this work, we propose a novel discriminative framework for dexterous grasp generation, named Dexterous Grasp TRansformer (DGTR), capable of predicting a diverse set of feasible grasp poses by proce
  [2310.19797v2] "DEFT: Dexterous Fine-Tuning for Real-World Hand Policies" (2023) — Dexterity is often seen as a cornerstone of complex manipulation. Humans are able to perform a host of skills with their hands, from making food to operating tools. In this paper, we investigate these
  [2412.01791v2] "DextrAH-RGB: Visuomotor Policies to Grasp Anything with Dexterous Hands" (2024) — One of the most important, yet challenging, skills for a dexterous robot is grasping a diverse range of objects. Much of the prior work has been limited by speed, generality, or reliance on depth maps
  [2305.05706v1] "DexArt: Benchmarking Generalizable Dexterous Manipulation with Articulated Objects" (2023) — To enable general-purpose robots, we will require the robot to operate daily articulated objects as humans do. Current robot manipulation has heavily relied on using a parallel gripper, which restrict
  [2411.04428v2] "DexH2R: Task-oriented Dexterous Manipulation from Human to Robots" (2024) — Dexterous manipulation is a critical aspect of human capability, enabling interaction with a wide variety of objects. Recent advancements in learning from human demonstrations and teleoperation have e
  [1805.12114v2] "Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models" (2018) — Model-based reinforcement learning (RL) algorithms can attain excellent sample efficiency, but often lag behind the best model-free algorithms in terms of asymptotic performance. This is especially tr
  [2309.14860v1] "A Wearable Robotic Hand for Hand-over-Hand Imitation Learning" (2023) — Dexterous manipulation through imitation learning has gained significant attention in robotics research. The collection of high-quality expert data holds paramount importance when using imitation lear
  [2208.09815v3] "LWA-HAND: Lightweight Attention Hand for Interacting Hand Reconstruction" (2022) — Recent years have witnessed great success for hand reconstruction in real-time applications such as visual reality and augmented reality while interacting with two-hand reconstruction through efficien
  [2109.03783v1] "Egocentric View Hand Action Recognition by Leveraging Hand Surface and Hand Grasp Type" (2021) — We introduce a multi-stage framework that uses mean curvature on a hand surface and focuses on learning interaction between hand and object by analyzing hand grasp type for hand action recognition in 
  [2404.05414v1] "Two Hands Are Better Than One: Resolving Hand to Hand Intersections via Occupancy Networks" (2024) — 3D hand pose estimation from images has seen considerable interest from the literature, with new methods improving overall 3D accuracy. One current challenge is to address hand-to-hand interaction whe
  [2201.02610v1] "Embodied Hands: Modeling and Capturing Hands and Bodies Together" (2022) — Humans move their hands and bodies together to communicate and solve tasks. Capturing and replicating such coordinated activity is critical for virtual characters that behave realistically. Surprising
  [2403.11461v2] "VIHE: Virtual In-Hand Eye Transformer for 3D Robotic Manipulation" (2024) — In this work, we introduce the Virtual In-Hand Eye Transformer (VIHE), a novel method designed to enhance 3D manipulation capabilities through action-aware view rendering. VIHE autoregressively refine
  [2309.09818v1] "Grasp-Anything: Large-scale Grasp Dataset from Foundation Models" (2023) — Foundation models such as ChatGPT have made significant strides in robotic tasks due to their universal representation of real-world domains. In this paper, we leverage foundation models to tackle gra
  [2405.19595v1] "The RSNA Abdominal Traumatic Injury CT (RATIC) Dataset" (2024) — The RSNA Abdominal Traumatic Injury CT (RATIC) dataset is the largest publicly available collection of adult abdominal CT studies annotated for traumatic injuries. This dataset includes 4,274 studies 
  [2310.15928v4] "AO-Grasp: Articulated Object Grasp Generation" (2023) — We introduce AO-Grasp, a grasp proposal method that generates 6 DoF grasps that enable robots to interact with articulated objects, such as opening and closing cabinets and appliances. AO-Grasp consis
  [2506.09162v1] "The RSNA Lumbar Degenerative Imaging Spine Classification (LumbarDISC) Dataset" (2025) — The Radiological Society of North America (RSNA) Lumbar Degenerative Imaging Spine Classification (LumbarDISC) dataset is the largest publicly available dataset of adult MRI lumbar spine examinations 
  [2511.07418v1] "Lightning Grasp: High Performance Procedural Grasp Synthesis with Contact Fields" (2025) — Despite years of research, real-time diverse grasp synthesis for dexterous hands remains an unsolved core challenge in robotics and computer graphics. We present Lightning Grasp, a novel high-performa
  [2404.04643v2] "Constrained 6-DoF Grasp Generation on Complex Shapes for Improved Dual-Arm Manipulation" (2024) — Efficiently generating grasp poses tailored to specific regions of an object is vital for various robotic manipulation tasks, especially in a dual-arm setup. This scenario presents a significant chall
  [2503.08358v3] "DG16M: A Large-Scale Dataset for Dual-Arm Grasping with Force-Optimized Grasps" (2025) — Dual-arm robotic grasping is crucial for handling large objects that require stable and coordinated manipulation. While single-arm grasping has been extensively studied, datasets tailored for dual-arm
  [1803.11469v2] "Jacquard: A Large Scale Dataset for Robotic Grasp Detection" (2018) — Grasping skill is a major ability that a wide number of real-life applications require for robotisation. State-of-the-art robotic grasping methods perform prediction of object grasp locations based on
  [1912.13470v2] "GraspNet: A Large-Scale Clustered and Densely Annotated Dataset for Object Grasping" (2019) — Object grasping is critical for many applications, which is also a challenging computer vision problem. However, for the clustered scene, current researches suffer from the problems of insufficient tr
  [57ce2d44094fe90cd77dd118ffe843f0d3bfa3a1] "DexVLG: Dexterous Vision-Language-Grasp Model at Scale" (2025) — As large models gain traction, vision-language-action (VLA) systems are enabling robots to tackle increasingly complex tasks. However, limited by the difficulty of data collection, progress has mainly
  [ff0282b34d758a4aaad524ea554f6545852e3c68] "ACRONYM: A Large-Scale Grasp Dataset Based on Simulation" (2020) — We introduce ACRONYM, a dataset for robot grasp planning based on physics simulation. The dataset contains 17.7M parallel-jaw grasps, spanning 8872 objects from 262 different categories, each labeled 
  [52fbdc281d8367d614329e1f4c1017f982f25b5d] "RGBD Fusion Grasp Network with Large-Scale Tableware Grasp Dataset" (2023) — This paper proposes a novel approach to address the technical challenges of stable object grasping, particularly in the context of handling tableware in a home environment. Handling tableware is parti
  [6aa3b89a6919a71f1d309a44e6fdffce3ee2bf71] "REGRAD: A Large-Scale Relational Grasp Dataset for Safe and Object-Specic Robotic Grasping in Clutter" (2021) — Despite the impressive progress achieved in robotic grasping, robots are not skilled in sophisticated tasks (e.g. search and grasp a specied target in clutter). Such tasks involve not only grasping bu
  [839cd390d5a549384292ab15f4bd6e244e7c4591] "GraspClutter6D: A Large-Scale Real-World Dataset for Robust Perception and Grasping in Cluttered Scenes" (2025) — Robust grasping in cluttered environments remains an open challenge in robotics. While benchmark datasets have significantly advanced deep learning methods, they mainly focus on simplistic scenes with
  [bed0b857c11a0c27f78e6c8d86df518e3f9604cb] "HILO: A Large-Scale Heterogeneous Object Dataset for Benchmarking Robotic Grasping Approaches" (2025) — Robust object manipulation is essential for robotics applications in real-world environments, especially when handling diverse and complex everyday objects. To facilitate this research, we present HIL
  [b84574ed29c853398e504c0ff0431807e8ad95fd] "Diffusion Suction Grasping with Large-Scale Parcel Dataset" (2025) — While recent advances in suction grasping have shown remarkable progress, significant challenges persist particularly in cluttered and complex parcel handling scenarios. Current approaches are limited
  [cc6aa4157cea38d9af9907c10321a009389dba6b] "Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning" (2025) — We present Isaac Lab, the natural successor to Isaac Gym, which extends the paradigm of GPU-native robotics simulation into the era of large-scale multi-modal learning. Isaac Lab combines high-fidelit
  [862b21e160e75500618f0098b080a3918b3eebfb] "Heterogeneous Multi-Agent Learning in Isaac Lab: Scalable Simulation for Robotic Collaboration" (2025) — Multi-Agent Reinforcement Learning (MARL) plays a crucial role in robotic coordination and control, yet existing simulation environments often lack the fidelity and scalability needed for real-world a
  [63532df10c8e40543a715f82488c11d687462f23] "AR Lab/Practical Simulation Book for Physics Chemistry & Computer Science" (2022) — Practical / Lab AR Simulation book for physics, chemistry and computer science is an important part for practical simulation learning. For the development of the system/framework/Application on AR Sim
  [dfc3fe8b7bc3c6ab01c1fd6827a110628b37d8f1] "VIRTUS-FPP: Virtual Sensor Modeling for Fringe Projection Profilometry in NVIDIA Isaac Sim" (2025) — Fringe projection profilometry (FPP) has been established as a high-accuracy 3D reconstruction method capable of achieving sub-pixel accuracy. However, this technique faces significant constraints due
  [39e79857e1ee382d3bf62f603aaff8959ce2f748] "Comparison of Simulation and Hands-on Labs in Helping High School Students Learn Physics Concepts" (2019) — The purpose of the research was to determine whether PhET simulation labs or hands-on labs were more effective in helping students learn physics concepts. This measure was done by comparing quiz score
  [2ac68f4d49b35c8107d9b11ef7c88d7dabfda8b8] "MPD Data Lab: Towards the Modern Data Analysis Framework for the MPD Experiment" (2024) — 
  [7e92be881c524a1930a63a2adc63b69306b00db7] "Los Alamos and Lawrence Livermore National Laboratories Code-to-Code Comparison of Inter Lab Test Problem 1 for Asteroid Impact Hazard Mitigation" (2016) — 
  [c666ed9966885c5c082e64b3f8d7e51e7c7653e0] "Review of physics-based models for coronary stenotic pressure losses: a comparative study with in vitro experiments and clinical data" (2025) — 
 
 
 The Fractional Flow Reserve (FFR) is the gold standard for functional assessment of coronary stenosis severity through invasive measurements (FFRinv). While coronary angiography-derived physiolo
  [8a549ef56cfcdcd65cdb5223082612484e89f6c1] "Numerical simulation along with the experimental work for an underdamped oscillator using fourth order Runge–Kutta method. An undergraduate experiment" (2023) — Experiments based on oscillatory motion are an essential part of the curricula for students of physics and engineering in their undergraduate studies, such as the determination of spring constant for 
  [a791f2cf2d7a4cfb24fd5278aac10f75bd891551] "Assessing Students‟ Approaches and Perceptions to Learning in Physics Experiments Based on Simulations and At-Home Lab Kits" (2022) — 
  [2107.14483v5] "ManiSkill: Generalizable Manipulation Skill Benchmark with Large-Scale Demonstrations" (2021) — Object manipulation from 3D visual inputs poses many challenges on building generalizable perception and policy models. However, 3D assets in existing benchmarks mostly lack the diversity of 3D shapes
  [2411.12503v1] "ManiSkill-ViTac 2025: Challenge on Manipulation Skill Learning With Vision and Tactile Sensing" (2024) — This article introduces the ManiSkill-ViTac Challenge 2025, which focuses on learning contact-rich manipulation skills using both tactile and visual sensing. Expanding upon the 2024 challenge, ManiSki
  [2405.19291v2] "Grasp as You Say: Language-guided Dexterous Grasp Generation" (2024) — This paper explores a novel task "Dexterous Grasp as You Say" (DexGYS), enabling robots to perform dexterous grasping based on human commands expressed in natural language. However, the development of
  [2012.09696v2] "Multi-FinGAN: Generative Coarse-To-Fine Sampling of Multi-Finger Grasps" (2020) — While there exists many methods for manipulating rigid objects with parallel-jaw grippers, grasping with multi-finger robotic hands remains a quite unexplored research topic. Reasoning and planning co
  [2410.23701v1] "Get a Grip: Multi-Finger Grasp Evaluation at Scale Enables Robust Sim-to-Real Transfer" (2024) — This work explores conditions under which multi-finger grasping algorithms can attain robust sim-to-real transfer. While numerous large datasets facilitate learning generative models for multi-finger 
  [2408.02455v1] "A Surprisingly Efficient Representation for Multi-Finger Grasping" (2024) — The problem of grasping objects using a multi-finger hand has received significant attention in recent years. However, it remains challenging to handle a large number of unfamiliar objects in real and
  [2306.08132v1] "Fast-Grasp'D: Dexterous Multi-finger Grasp Generation Through Differentiable Simulation" (2023) — Multi-finger grasping relies on high quality training data, which is hard to obtain: human data is hard to transfer and synthetic data relies on simplifying assumptions that reduce grasp quality. By m
  [2301.00049v1] "Multi-Finger Haptics: Analysis of Human Hand Grasp towards a Tripod Three-Finger Haptic Grasp model" (2022) — Grasping is an incredible ability of animals using their arms and limbs in their daily life. The human hand is an especially astonishing multi-fingered tool for precise grasping, which helped humans t
  [2211.07304v1] "Multi-Finger Grasping Like Humans" (2022) — Robots with multi-fingered grippers could perform advanced manipulation tasks for us if we were able to properly specify to them what to do. In this study, we take a step in that direction by making a
  [2602.12375v1] "Value Bonuses using Ensemble Errors for Exploration in Reinforcement Learning" (2026) — Optimistic value estimates provide one mechanism for directed exploration in reinforcement learning (RL). The agent acts greedily with respect to an estimate of the value plus what can be seen as a va
  [2111.04153v2] "Data-Efficient Deep Reinforcement Learning for Attitude Control of Fixed-Wing UAVs: Field Experiments" (2021) — Attitude control of fixed-wing unmanned aerial vehicles (UAVs) is a difficult control problem in part due to uncertain nonlinear dynamics, actuator constraints, and coupled longitudinal and lateral mo
  [1911.09615v1] "Sample-Efficient Reinforcement Learning with Maximum Entropy Mellowmax Episodic Control" (2019) — Deep networks have enabled reinforcement learning to scale to more complex and challenging domains, but these methods typically require large quantities of training data. An alternative is to use samp
  [1712.00006v2] "Comparing Deep Reinforcement Learning and Evolutionary Methods in Continuous Control" (2017) — Reinforcement Learning and the Evolutionary Strategy are two major approaches in addressing complicated control problems. Both are strong contenders and have their own devotee communities. Both groups
  [1911.09560v1] "Memory-Efficient Episodic Control Reinforcement Learning with Dynamic Online k-means" (2019) — Recently, neuro-inspired episodic control (EC) methods have been developed to overcome the data-inefficiency of standard deep reinforcement learning approaches. Using non-/semi-parametric models to es
  [2507.02910v1] "Causal-Paced Deep Reinforcement Learning" (2025) — Designing effective task sequences is crucial for curriculum reinforcement learning (CRL), where agents must gradually acquire skills by training on intermediate tasks. A key challenge in CRL is to id
  [1807.05037v1] "Exploring Hierarchy-Aware Inverse Reinforcement Learning" (2018) — We introduce a new generative model for human planning under the Bayesian Inverse Reinforcement Learning (BIRL) framework which takes into account the fact that humans often plan using hierarchical st
  [2406.04896v2] "Stabilizing Extreme Q-learning by Maclaurin Expansion" (2024) — In offline reinforcement learning, in-sample learning methods have been widely used to prevent performance degradation caused by evaluating out-of-distribution actions from the dataset. Extreme Q-lear
  [2412.01103v1] "FRIDAY: Real-time Learning DNN-based Stable LQR controller for Nonlinear Systems under Uncertain Disturbances" (2024) — Linear Quadratic Regulator (LQR) is often combined with feedback linearization (FBL) for nonlinear systems that have the nonlinearity additive to the input. Conventional approaches estimate and cancel
  [1809.09501v1] "Anderson Acceleration for Reinforcement Learning" (2018) — Anderson acceleration is an old and simple method for accelerating the computation of a fixed point. However, as far as we know and quite surprisingly, it has never been applied to dynamic programming
  [2511.04831v1] "Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning" (2025) — We present Isaac Lab, the natural successor to Isaac Gym, which extends the paradigm of GPU-native robotics simulation into the era of large-scale multi-modal learning. Isaac Lab combines high-fidelit
  [2112.10849v2] "The Synthesis of Optimal Control Laws Using Isaacs' Method for the Solution of Differential Games" (2021) — In this paper we advocate for Isaacs' method for the solution of differential games to be applied to the solution of optimal control problems. To make the argument, the vehicle employed is Pontryagin'
  [2108.10470v2] "Isaac Gym: High Performance GPU-Based Physics Simulation For Robot Learning" (2021) — Isaac Gym offers a high performance learning platform to train policies for wide variety of robotics tasks directly on GPU. Both physics simulation and the neural network policy training reside on GPU
  [1910.11775v2] "Physics Briefing Book" (2019) — The European Particle Physics Strategy Update (EPPSU) process takes a bottom-up approach, whereby the community is first invited to submit proposals (also called inputs) for projects that it would lik
  [9605011v1] "Physics and Technology of the Next Linear Collider: A Report Submitted to Snowmass '96" (1996) — We present the current expectations for the design and physics program of an e+e- linear collider of center of mass energy 500 GeV -- 1 TeV. We review the experiments that would be carried out at this
  [1506.02967v1] "Quantitative comparisons to promote inquiry in the introductory physics lab" (2015) — In a recent report, the American Association of Physics Teachers has developed an updated set of recommendations for curriculum of undergraduate physics labs.1 This document focuses on six major theme
  [0706.1985v2] "Examining the Location of the Magnetopause in an Undergraduate Lab" (2007) — Integrating areas of current research into undergraduate physics labs can be a difficult task. The location of the magnetopause is one problem that can be examined with no prior exposure to space phys
  [1407.7613v1] "A model for including Arduino microcontroller programming in the introductory physics lab" (2014) — The paper describes a curricular framework for introducing microcontroller programming in the University Physics lab. The approach makes use of Modeling Instruction, an effective approach for teaching
  [2107.11742v1] "MHD analysis on the physical designs of CFETR and HFRC" (2021) — The China Fusion Engineering Test Reactor (CFETR) and the Huazhong Field Reversed Configuration (HFRC), currently both under intensive physical and engineering designs in China, are the two major proj
  [1706.04293v1] "Impact of Detector Simulation in Particle Physics Collider Experiments" (2017) — Through the last three decades, accurate simulation of the interactions of particles with matter and modeling of detector geometries has proven to be of critical importance to the success of the inter
  [2309.06440v1] "LEAP Hand: Low-Cost, Efficient, and Anthropomorphic Hand for Robot Learning" (2023) — Dexterous manipulation has been a long-standing challenge in robotics. While machine learning techniques have shown some promise, results have largely been currently limited to simulation. This can be
  [2511.06465v1] "Sim-to-Real Transfer in Deep Reinforcement Learning for Bipedal Locomotion" (2025) — This chapter addresses the critical challenge of simulation-to-reality (sim-to-real) transfer for deep reinforcement learning (DRL) in bipedal locomotion. After contextualizing the problem within vari
  [2004.00136v1] "Sim-to-Real Transfer for Optical Tactile Sensing" (2020) — Deep learning and reinforcement learning methods have been shown to enable learning of flexible and complex robot controllers. However, the reliance on large amounts of training data often requires da
  [2404.05051v1] "Skill Transfer and Discovery for Sim-to-Real Learning: A Representation-Based Viewpoint" (2024) — We study sim-to-real skill transfer and discovery in the context of robotics control using representation learning. We draw inspiration from spectral decomposition of Markov decision processes. The sp
  [2211.09423v2] "DexPoint: Generalizable Point Cloud Reinforcement Learning for Sim-to-Real Dexterous Manipulation" (2022) — We propose a sim-to-real framework for dexterous manipulation which can generalize to new objects of the same category in the real world. The key of our framework is to train the manipulation policy w
  [2508.11117v1] "Robot Policy Evaluation for Sim-to-Real Transfer: A Benchmarking Perspective" (2025) — Current vision-based robotics simulation benchmarks have significantly advanced robotic manipulation research. However, robotics is fundamentally a real-world problem, and evaluation for real-world ap
  [2509.23075v3] "In-Hand Manipulation of Articulated Tools with Dexterous Robot Hands with Sim-to-Real Transfer" (2025) — Reinforcement learning (RL) and sim-to-real transfer have advanced rigid-object manipulation. However, policies remain brittle for articulated mechanisms due to contact-rich dynamics that require both
  [2310.01410v1] "LEAP: Liberate Sparse-view 3D Modeling from Camera Poses" (2023) — Are camera poses necessary for multi-view 3D modeling? Existing approaches predominantly assume access to accurate camera poses. While this assumption might hold for dense views, accurately estimating
```

## Response

```
86e8d3a19a8a871d21d8561d2bc85449cf32d124 -> 2
ec1e88003d1a5de1aab0151414b69735fc6705ff -> 5
5b44681e25da5ae1e6fe2dbb63dc196040b97a7a -> 3
f89b6fdb879fcd055a86da37caa342a2738744cb -> 2
f02c1e8f8a35f76870d68946fccf54a39c0de125 -> 5
65db207ffd13ffc25fc9628367354915f7dfa186 -> 5
9f279b717e1cb1b82fdc85f35654052d2001e8c3 -> 5
1cd8ed62bb4a1ee4040ac84e8ebacbc5cc8a5b64 -> 3
4d1487a5b9334909fd4146da90f657b11b04764e -> 5
d472f2cce93b044241bc0418d2bdaa3a0dfa3e45 -> 3
2204.13879v2 -> 1
2502.00396v2 -> 1
2210.02697v2 -> 2
2104.02271v1 -> 3
2404.18135v1 -> 3
2310.19797v2 -> 3
2412.01791v2 -> 5
2305.05706v1 -> 1
2411.04428v2 -> 5
1805.12114v2 -> 3
2309.14860v1 -> 3
2208.09815v3 -> E
2109.03783v1 -> E
2404.05414v1 -> E
2201.02610v1 -> E
2403.11461v2 -> 3
2309.09818v1 -> 2
2405.19595v1 -> E
2310.15928v4 -> 2
2506.09162v1 -> E
2511.07418v1 -> 3
2404.04643v2 -> 3
2503.08358v3 -> 2
1803.11469v2 -> 2
1912.13470v2 -> 2
57ce2d44094fe90cd77dd118ffe843f0d3bfa3a1 -> 2
ff0282b34d758a4aaad524ea554f6545852e3c68 -> 2
52fbdc281d8367d614329e1f4c1017f982f25b5d -> 2
6aa3b89a6919a71f1d309a44e6fdffce3ee2bf71 -> 2
839cd390d5a549384292ab15f4bd6e244e7c4591 -> 2
bed0b857c11a0c27f78e6c8d86df518e3f9604cb -> 2
b84574ed29c853398e504c0ff0431807e8ad95fd -> 2
cc6aa4157cea38d9af9907c10321a009389dba6b -> 4
862b21e160e75500618f0098b080a3918b3eebfb -> 4
63532df10c8e40543a715f82488c11d687462f23 -> E
dfc3fe8b7bc3c6ab01c1fd6827a110628b37d8f1 -> 4
39e79857e1ee382d3bf62f603aaff8959ce2f748 -> E
2ac68f4d49b35c8107d9b11ef7c88d7dabfda8b8 -> E
7e92be881c524a1930a63a2adc63b69306b00db7 -> E
c666ed9966885c5c082e64b3f8d7e51e7c7653e0 -> E
8a549ef56cfcdcd65cdb5223082612484e89f6c1 -> E
a791f2cf2d7a4cfb24fd5278aac10f75bd891551 -> E
2107.14483v5 -> 1
2411.12503v1 -> 1
2405.19291v2 -> 2
2012.09696v2 -> 3
2410.23701v1 -> 2
2408.02455v1 -> 3
2306.08132v1 -> 2
2301.00049v1 -> E
2211.07304v1 -> 3
2602.12375v1 -> E
2111.04153v2 -> E
1911.09615v1 -> E
1712.00006v2 -> E
1911.09560v1 -> E
2507.02910v1 -> 3
1807.05037v1 -> E
2406.04896v2 -> E
2412.01103v1 -> E
1809.09501v1 -> E
2511.04831v1 -> 4
2112.10849v2 -> E
2108.10470v2 -> 4
1910.11775v2 -> E
9605011v1 -> E
1506.02967v1 -> E
0706.1985v2 -> E
1407.7613v1 -> E
2107.11742v1 -> E
1706.04293v1 -> E
2309.06440v1 -> 5
2511.06465v1 -> E
2004.00136v1 -> 5
2404.05051v1 -> 5
2211.09423v2 -> 5
2508.11117v1 -> 5
2509.23075v3 -> 5
2310.01410v1 -> E
```
