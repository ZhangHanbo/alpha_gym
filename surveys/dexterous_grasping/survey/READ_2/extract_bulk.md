# READ_2/extract_bulk

**Model**: `claude-haiku-4-5-20251001`

---

## Prompt

```
You are summarizing papers for a literature review.

Research question: What simulation benchmarks, large-scale grasp datasets, and learning algorithms currently support dexterous multi-finger grasping for anthropomorphic robotic hands, and how effectively do sim-to-real transfer methods bridge the gap between simulated environments (SAPIEN/ManiSkill, Isaac Lab, PyBullet) and physical platforms (LEAP, Allegro, Shadow)?

Below are the themes and their assigned papers. For each paper, write ONE
concise sentence capturing what the paper does or finds, relevant to its theme.
Do NOT synthesize across papers — each entry describes exactly one paper.

### Theme: Simulation Benchmarks for Dexterous Grasping — Comparison of benchmark suites (DexArt, DexterousHands, HANDFUL, DexH2R) across task diversity, physics fidelity, hand morphologies, and standardized evaluation protocols
Existing ideas:
  1. Introduces DGBench, a reproducible open-source testing system for benchmarking dynamic grasping with a multi-camera eye-in-hand perception system that improves success rates over traditional camera configurations. (supported by 1 papers)
  2. Proposes a taxonomy of dexterous cable manipulation tasks and designs a novel five-fingered hand with two symmetric thumb-index configurations and 25 DoF using teleoperated data collection. (supported by 1 papers)
  3. Introduces DexArt, a benchmark for dexterous manipulation of articulated objects using 3D representation learning with reinforcement learning to evaluate generalization on unseen objects. (supported by 1 papers)
  4. Proposes ManiSkill, a manipulation benchmark in full-physics simulation with diverse 3D assets exhibiting intra-class topological variation, ego-centric RGB-D/point cloud observation, and 36,000 demonstrations. (supported by 1 papers)
  5. Introduces the ManiSkill-ViTac Challenge 2025 focusing on contact-rich manipulation learning with tactile-vision fusion and tactile sensor design across three independent tracks. (supported by 1 papers)

Papers:
  [fefd3bfef9b8642eba9e3c576ff3411ba10cdc2a] "A High-Repeatability Three-Dimensional Force Tactile Sensing System for Robotic Dexterous Grasping and Object Recognition" by Yaoguang Shi, Xiaozhou Lü, Wenran Wang (2024)
    Abstract: Robotic devices with integrated tactile sensors can accurately perceive the contact force, pressure, sliding, and other tactile information, and they have been widely used in various fields, including human–robot interaction, dexterous manipulation, and object recognition. To address the challenges associated with the initial value drift, and to improve the durability and accuracy of the tactile detection for a robotic dexterous hand, in this study, a flexible tactile sensor is designed with high repeatability by introducing a supporting layer for pre-separation. The proposed tactile sensor has a detection range of 0–5 N with a resolution of 0.2 N, and the repeatability error is as relatively small as 1.5%. In addition, the response time of the proposed tactile sensor under loading and unloading conditions are 80 ms and 160 ms, respectively. Moreover, a three-dimensional force decoupling detection method is developed by distributing tactile sensor units on a non-coplanar robotic fingertip. Finally, using a backpropagation neural network, the classification and recognition processes of nine types of objects with different shapes and categories are realized, achieving an accuracy higher than 95%. The results show that the proposed three-dimensional force tactile sensing system could be beneficial for the delicate manipulation and recognition for robotic dexterous hands.
  [983d8e6865405645a444423a3c4bc3877323d7c2] "Development of robotic hand tactile sensing system for distributed contact force sensing in robotic dexterous multimodal grasping" by Congcong Mu, Yan-cheng Wang, Deqing Mei (2022)
  [01c84ad444664197412657fedc40f9ffafeee010] "Multimodal tactile sensing fused with vision for dexterous robotic housekeeping" by Q. Mao, Zijian Liao, Jinfeng Yuan (2024)
    Abstract: As robots are increasingly participating in our daily lives, the quests to mimic human abilities have driven the advancements of robotic multimodal senses. However, current perceptual technologies still unsatisfied robotic needs for home tasks/environments, particularly facing great challenges in multisensory integration and fusion, rapid response capability, and highly sensitive perception. Here, we report a flexible tactile sensor utilizing thin-film thermistors to implement multimodal perceptions of pressure, temperature, matter thermal property, texture, and slippage. Notably, the tactile sensor is endowed with an ultrasensitive (0.05 mm/s) and ultrafast (4 ms) slip sensing that is indispensable for dexterous and reliable grasping control to avoid crushing fragile objects or dropping slippery objects. We further propose and develop a robotic tactile-visual fusion architecture that seamlessly encompasses multimodal sensations from the bottom level to robotic decision-making at the top level. A series of intelligent grasping strategies with rapid slip feedback control and a tactile-visual fusion recognition strategy ensure dexterous robotic grasping and accurate recognition of daily objects, handling various challenging tasks, for instance grabbing a paper cup containing liquid. Furthermore, we showcase a robotic desktop-cleaning task, the robot autonomously accomplishes multi-item sorting and cleaning desktop, demonstrating its promising potential for smart housekeeping. The authors report a multimodal tactile sensor with perceptions of pressure, temperature, material thermal property, texture, slippage, and a robotic decision-making tactile-visual fusion architecture which allows robots for dexterous housekeeping.
  [3cfb174181f975091e3453368a0939ea787a4ad3] "Advancements in Flexible Tactile Sensors for Robotic Dexterous Grasping" by Kefeng Zhang (2025)
    Abstract: This paper examines the application of flexible tactile sensors in robotic dexterous grasping, focusing on improving grasping accuracy and stability through distributed tactile sensing and slip detection. The study synthesizes findings from multiple research efforts, highlighting the use of flexible materials like conductive rubber, piezoelectric elements, and capacitive sensors. These technologies enable three-axis force detection and slip prevention during complex grasping tasks by providing real-time feedback on applied pressure and surface interactions. Techniques such as Discrete Wavelet Transform (DWT) further enhance slip detection accuracy. Experimental results show that flexible tactile sensors are highly effective in preventing slippage and adjusting grip strength in real time, particularly for fragile or irregularly shaped objects. This research contributes to the development of more intelligent and adaptable robotic systems, offering valuable insights into future sensor design and implementation. The sensors reviewed offer practical solutions for enhancing robotic dexterity, making them invaluable for industrial and service robots that require fine manipulation capabilities. Potential applications range from precision manufacturing to advanced healthcare robotics.
  [a218cc57140b31531d1eb0f9ec12f14871614a04] "SpikeATac: A Multimodal Tactile Finger with Taxelized Dynamic Sensing for Dexterous Manipulation" by Eric T. Chang, Peter Ballentine, Zhanpeng He (2025)
    Abstract: In this work, we introduce SpikeATac, a multimodal tactile finger combining a taxelized and highly sensitive dynamic response (PVDF) with a static transduction method (capacitive) for multimodal touch sensing. Named for its `spiky'response, SpikeATac's 16-taxel PVDF film sampled at 4 kHz provides fast, sensitive dynamic signals to the very onset and breaking of contact. We characterize the sensitivity of the different modalities, and show that SpikeATac provides the ability to stop quickly and delicately when grasping fragile, deformable objects. Beyond parallel grasping, we show that SpikeATac can be used in a learning-based framework to achieve new capabilities on a dexterous multifingered robot hand. We use a learning recipe that combines reinforcement learning from human feedback with tactile-based rewards to fine-tune the behavior of a policy to modulate force. Our hardware platform and learning pipeline together enable a difficult dexterous and contact-rich task that has not previously been achieved: in-hand manipulation of fragile objects. Videos are available at https://roamlab.github.io/spikeatac/ .
  [530a1e0985536d0001d41fda9b9a19d43c7d3940] "In-Hand Following of Deformable Linear Objects Using Dexterous Fingers with Tactile Sensing" by Mingrui Yu, Boyuan Liang, Xiang Zhang (2024)
    Abstract: Most research on deformable linear object (DLO) manipulation assumes rigid grasping. However, beyond rigid grasping and re-grasping, in-hand following is also an essential skill that humans use to dexterously manipulate DLOs, which requires continuously changing the grasp point by in-hand sliding while holding the DLO to prevent it from falling. Achieving such a skill is very challenging for robots without using specially designed but not versatile end-effectors. Previous works have attempted using generic parallel grippers, but their robustness is unsatisfactory owing to the conflict between following and holding, which is hard to balance with a one-degree-of-freedom gripper. In this work, inspired by how humans use fingers to follow DLOs, we explore the usage of a generic dexterous hand with tactile sensing to imitate human skills and achieve robust in-hand DLO following. To enable the hardware system to function in the real world, we develop a framework that includes Cartesian-space arm-hand control, tactile-based in-hand 3-D DLO pose estimation, and task-specific motion design. Experimental results demonstrate the significant superiority of our method over using parallel grippers, as well as its great robustness, generalizability, and efficiency.
  [2efb9822a968cd97db866306a47b4a1e17f17c2f] "Design of a 3-D Tactile Sensing Array for Incipient Slip Detection in Robotic Dexterous Manipulation" by Jianping Yu, Shengjie Yao, Xin Li (2024)
    Abstract: Fully reconfigurable tactile information sensing is indispensable of intelligent robotics intended for varieties of human-machine interactive applications. Current focus of the existing tactile sensors is still mostly on determining contact forces with high sensitivity or large measuring range, yet other tactile information especially the occurrence of incipient slip is equally noteworthy for stable grasping. Herein this article, a tactile sensing array consisted of four separate sensing units of similar pattern is proposed, which allows different areas of the gripper-object interface to change individually. A seesaw-like prototype based on floating electrode structure is introduced into the design of each sensing unit, drastically reducing unexpected coupling induced by the coupled response between in-plane stretch and out-of-plane pressure. The fabricated prototype of the tactile sensing array is of great flexibility and has displayed excellent multidimensional force sensing capability in terms of high sensitivity (2.38 kPa−1 for normal direction and 0.199 kPa−1 for tangential directions) and large measuring range (265 kPa for normal direction and 90 kPa for tangential directions). A feasible scheme based on empirical mode decomposition (EMD) was applied for validation of incipient slippage. Detected vibration component of first intrinsic mode function (IMF1) signals as well as real-time variation of stationary tangential force-to-normal force ratio were both taken into consideration to further divide actual incipient slip from possible regrasping. During extensive in-hand experiments, distinguished features were all successfully confirmed of incipient slippage than possible regrasping circumstances, implying full capability of detecting multidimensional contact forces and dividing incipient slippage simultaneously of this presented sensing array.
  [1bd95a7200bfde708d7eed0f437edefd55f4444a] "Tactile Sensing and Grasping Through Thin‐Shell Buckling" by Kieran J. Barvenik, Zachary Coogan, Gabriele Librandi (2024)
    Abstract: Soft and lightweight grippers have greatly enhanced the performance of robotic manipulators in handling complex objects with varying shape, texture, and stiffness. However, the combination of universal grasping with passive sensing capabilities still presents challenges. To overcome this limitation, a fluidic soft gripper is introduced based on the buckling of soft, thin hemispherical shells. Leveraging a single fluidic pressure input, the soft gripper can grasp slippery and delicate objects while passively providing information on this physical interaction. Guided by analytical, numerical, and experimental tools, the novel grasping principle of this mechanics‐based soft gripper is explored. First, the buckling behavior of a free hemisphere is characterized as a function of its geometric parameters. Inspired by the free hemisphere's two‐lobe mode shape ideal for grasping purposes, it is demonstrated that the gripper can perform dexterous manipulation and gentle gripping of fragile objects in confined spaces and underwater environments. Last, the soft gripper's embedded capability of detecting contact, grasping, and release conditions during the interaction with an unknown object is proved. This simple buckling‐based soft gripper opens new avenues for the design of adaptive gripper morphologies with tactile sensing capabilities for applications ranging from medical and agricultural robotics to space and underwater exploration.
  [bb6a5bce97e3d4f3e3fd2f4cc57bb71b8d3b5ae0] "An Adaptive Grasping Strategy for Dexterous Hands Based on Proximity-Contact Sensing" by Pengwen Xiong, Yifan Yin, Junjie Liao (2023)
    Abstract: In this paper, we propose a dexterous hand grasping strategy based on proximity sensing sensors and contact sensors. The strategy does not need make any assumptions about the properties and surface features of objects. This sensing system consists of two parts: a pose detector to construct the surface near dexterous hand and a slip signal detector to calculate the slip amplitude. These two sensing components are integrated to form a new sensor PT-Tip. When grasping an unknown object, the dexterous hand uses proximity sensors to sense the surrounding environment and find a safe grasping point, then the contact sensor is used to measure the grasping contact process. The covariance matrix of feedback information from tactile sensor is calculated to determine whether the object slips or not. The strategy for three-finger grasping experiments is verified on two objects with different shapes.
  [99fb3d60ee44ad396171818e9a0888bca309f2b4] "ContactDexNet: Multi-fingered Robotic Hand Grasping in Cluttered Environments through Hand-Object Contact Semantic Mapping" by Lei Zhang, Kaixin Bai, Guowen Huang (2024)
    Abstract: The deep learning models has significantly advanced dexterous manipulation techniques for multi-fingered hand grasping. However, the contact information-guided grasping in cluttered environments remains largely underexplored. To address this gap, we have developed ContactDexNet, a method for generating multi-fingered hand grasp samples in cluttered settings through contact semantic map. We introduce a contact semantic conditional variational autoencoder network (CoSe-CVAE) for creating comprehensive contact semantic map from object point cloud. We utilize grasp detection method to estimate hand grasp poses from the contact semantic map. Finally, an unified grasp evaluation model PointNetGPD++ is designed to assess grasp quality and collision probability, substantially improving the reliability of identifying optimal grasps in cluttered scenarios. Our grasp generation method has demonstrated remarkable success, outperforming state-of-the-art (SOTA) methods by at least 4.7%, with 81.0% average grasping success rate in real-world single-object grasping using a known hand, and by at least 9.0% when using an unknown hand. Moreover, in cluttered scenes, our method attains a 76.7% success rate, outperforming the SOTA method by 6.3%. We also proposed the multi-modal multi-fingered grasping dataset generation method. Our multi-fingered hand grasping dataset outperforms previous datasets in scene diversity, modality diversity. More details and supplementary materials can be found at https://sites.google.com/view/contact-dexnet.
  [8b10742cea517bb7bf3a0b079823ef134c4a6c24] "CuRobo: Parallelized Collision-Free Minimum-Jerk Robot Motion Generation" by Balakumar Sundaralingam, S. Hari, Adam Fishman (2023)
    Abstract: This paper explores the problem of collision-free motion generation for manipulators by formulating it as a global motion optimization problem. We develop a parallel optimization technique to solve this problem and demonstrate its effectiveness on massively parallel GPUs. We show that combining simple optimization techniques with many parallel seeds leads to solving difficult motion generation problems within 50ms on average, 60x faster than state-of-the-art (SOTA) trajectory optimization methods. We achieve SOTA performance by combining L-BFGS step direction estimation with a novel parallel noisy line search scheme and a particle-based optimization solver. To further aid trajectory optimization, we develop a parallel geometric planner that plans within 20ms and also introduce a collision-free IK solver that can solve over 7000 queries/s. We package our contributions into a state of the art GPU accelerated motion generation library, CuRobo and release it to enrich the robotics community. Additional details are available at https://curobo.org
  [5d5024fae7223a0f8a8b86e1fdf5c5f4b7a9d9c6] "UniDexGrasp++: Improving Dexterous Grasping Policy Learning via Geometry-aware Curriculum and Iterative Generalist-Specialist Learning" by Haoran Geng, Yun Liu (2023)
    Abstract: We propose a novel, object-agnostic method for learning a universal policy for dexterous object grasping from realistic point cloud observations and proprioceptive information under a table-top setting, namely UniDexGrasp++. To address the challenge of learning the vision-based policy across thousands of object instances, we propose Geometry-aware Curriculum Learning (GeoCurriculum) and Geometry-aware iterative Generalist-Specialist Learning (GiGSL) which leverage the geometry feature of the task and significantly improve the generalizability. With our proposed techniques, our final policy shows universal dexterous grasping on thousands of object instances with 85.4% and 78.2% success rate on the train set and test set which outperforms the state-of-the-art baseline UniDexGrasp by 11.7% and 11.3%, respectively.

### Theme: Large-Scale Grasp Datasets — Construction methodology, scale, and coverage of datasets like DexGraspNet 2.0 and Dex1B for training and evaluating dexterous grasp policies
Existing ideas:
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

Papers:
  [839cd390d5a549384292ab15f4bd6e244e7c4591] "GraspClutter6D: A Large-Scale Real-World Dataset for Robust Perception and Grasping in Cluttered Scenes" by Seunghyeok Back, Joosoon Lee, Kangmin Kim (2025)
    Abstract: Robust grasping in cluttered environments remains an open challenge in robotics. While benchmark datasets have significantly advanced deep learning methods, they mainly focus on simplistic scenes with light occlusion and insufficient diversity, limiting their applicability to practical scenarios. We present GraspClutter6D, a large-scale real-world grasping dataset featuring: (1) 1,000 highly cluttered scenes with dense arrangements (14.1 objects/scene, 62.6% occlusion), (2) comprehensive coverage across 200 objects in 75 environment configurations (bins, shelves, and tables) captured using four RGB-D cameras from multiple viewpoints, and (3) rich annotations including 736 K 6D object poses and 9.3B feasible robotic grasps for 52 K RGB-D images. We benchmark state-of-the-art segmentation, object pose estimation, and grasp detection methods to provide key insights into challenges in cluttered environments. Additionally, we validate the dataset's effectiveness as a training resource, demonstrating that grasping networks trained on GraspClutter6D significantly outperform those trained on existing datasets in both simulation and real-world experiments.
  [bed0b857c11a0c27f78e6c8d86df518e3f9604cb] "HILO: A Large-Scale Heterogeneous Object Dataset for Benchmarking Robotic Grasping Approaches" by Xinchao Song, Sean Banerjee, N. Banerjee (2025)
    Abstract: Robust object manipulation is essential for robotics applications in real-world environments, especially when handling diverse and complex everyday objects. To facilitate this research, we present HILO, a large-scale dataset of 253 real-world everyday objects and 288 diverse scenes. HILO bridges a crucial gap in existing manipulation datasets through its heterogeneity and dual-resolution approach, combining high-resolution individual object scans with low-resolution scans of cluttered scenes. This provides both the precise geometric data needed for grasp planning and realistic environmental context. The dataset's comprehensive representations enable rigorous benchmarking of robotic grasping algorithms. Our evaluation of three leading grasping algorithms-Contact-GraspNet, GraspNet Baseline, and DexNet 4.0-reveals critical trade-offs between grasp quantity and quality, demonstrating the dataset's value in advancing robotic grasping research. HILO's rich object diversity and dual-resolution methodology provide a foundation for developing more versatile robotic systems capable of reliable real-world robotic manipulation. Our dataset is available at https://terascale-all-sensing-research-studio.github.io/hilo_dataset/.
  [b84574ed29c853398e504c0ff0431807e8ad95fd] "Diffusion Suction Grasping with Large-Scale Parcel Dataset" by Ding-Tao Huang, Xinyi He, Debei Hua (2025)
    Abstract: While recent advances in suction grasping have shown remarkable progress, significant challenges persist particularly in cluttered and complex parcel handling scenarios. Current approaches are limited by (1) the lack of comprehensive parcel-specific suction grasp datasets and (2) poor adaptability to diverse object properties, including size, geometry, and texture. We address these challenges through two main contributions. Firstly, we introduce the Parcel-Suction-Dataset, a large-scale synthetic dataset containing 25 thousand cluttered scenes with 410 million precision-annotated suction grasp poses, generated via our novel geometric sampling algorithm. Secondly, we propose Diffusion-Suction, a framework that innovatively reformulates suction grasp prediction as a conditional generation task using denoising diffusion probabilistic models. Our method iteratively refines random noise into suction grasping score through visual-conditioned guidance from point cloud observations, effectively learning spatial point-wise affordances from our synthetic dataset. Extensive experiments demonstrate that the simple yet efficient Diffusion-Suction achieves new state-of-the-art performance compared to previous models on both Parcel-Suction-Dataset and the public SuctionNet-1Billion benchmark. This work provides a robust foundation for advancing automated parcel handling systems in real-world applications.
  [2405.19291v2] "Grasp as You Say: Language-guided Dexterous Grasp Generation" by Yi-Lin Wei, Jian-Jian Jiang, Chengyi Xing (2024)
    Abstract: This paper explores a novel task "Dexterous Grasp as You Say" (DexGYS), enabling robots to perform dexterous grasping based on human commands expressed in natural language. However, the development of this field is hindered by the lack of datasets with natural human guidance; thus, we propose a language-guided dexterous grasp dataset, named DexGYSNet, offering high-quality dexterous grasp annotations along with flexible and fine-grained human language guidance. Our dataset construction is cost-efficient, with the carefully-design hand-object interaction retargeting strategy, and the LLM-assisted language guidance annotation system. Equipped with this dataset, we introduce the DexGYSGrasp framework for generating dexterous grasps based on human language instructions, with the capability of producing grasps that are intent-aligned, high quality and diversity. To achieve this capability, our framework decomposes the complex learning process into two manageable progressive objectives and introduce two components to realize them. The first component learns the grasp distribution focusing on intention alignment and generation diversity. And the second component refines the grasp quality while maintaining intention consistency. Extensive experiments are conducted on DexGYSNet and real world environments for validation.
  [2410.23701v1] "Get a Grip: Multi-Finger Grasp Evaluation at Scale Enables Robust Sim-to-Real Transfer" by Tyler Ga Wei Lum, Albert H. Li, Preston Culbertson (2024)
    Abstract: This work explores conditions under which multi-finger grasping algorithms can attain robust sim-to-real transfer. While numerous large datasets facilitate learning generative models for multi-finger grasping at scale, reliable real-world dexterous grasping remains challenging, with most methods degrading when deployed on hardware. An alternate strategy is to use discriminative grasp evaluation models for grasp selection and refinement, conditioned on real-world sensor measurements. This paradigm has produced state-of-the-art results for vision-based parallel-jaw grasping, but remains unproven in the multi-finger setting. In this work, we find that existing datasets and methods have been insufficient for training discriminitive models for multi-finger grasping. To train grasp evaluators at scale, datasets must provide on the order of millions of grasps, including both positive and negative examples, with corresponding visual data resembling measurements at inference time. To that end, we release a new, open-source dataset of 3.5M grasps on 4.3K objects annotated with RGB images, point clouds, and trained NeRFs. Leveraging this dataset, we train vision-based grasp evaluators that outperform both analytic and generative modeling-based baselines on extensive simulated and real-world trials across a diverse range of objects. We show via numerous ablations that the key factor for performance is indeed the evaluator, and that its quality degrades as the dataset shrinks, demonstrating the importance of our new dataset. Project website at: https://sites.google.com/view/get-a-grip-dataset.
  [2306.08132v1] "Fast-Grasp'D: Dexterous Multi-finger Grasp Generation Through Differentiable Simulation" by Dylan Turpin, Tao Zhong, Shutong Zhang (2023)
    Abstract: Multi-finger grasping relies on high quality training data, which is hard to obtain: human data is hard to transfer and synthetic data relies on simplifying assumptions that reduce grasp quality. By making grasp simulation differentiable, and contact dynamics amenable to gradient-based optimization, we accelerate the search for high-quality grasps with fewer limiting assumptions. We present Grasp'D-1M: a large-scale dataset for multi-finger robotic grasping, synthesized with Fast- Grasp'D, a novel differentiable grasping simulator. Grasp'D- 1M contains one million training examples for three robotic hands (three, four and five-fingered), each with multimodal visual inputs (RGB+depth+segmentation, available in mono and stereo). Grasp synthesis with Fast-Grasp'D is 10x faster than GraspIt! and 20x faster than the prior Grasp'D differentiable simulator. Generated grasps are more stable and contact-rich than GraspIt! grasps, regardless of the distance threshold used for contact generation. We validate the usefulness of our dataset by retraining an existing vision-based grasping pipeline on Grasp'D-1M, and showing a dramatic increase in model performance, predicting grasps with 30% more contact, a 33% higher epsilon metric, and 35% lower simulated displacement. Additional details at https://dexgrasp.github.io.

### Theme: Learning Algorithms for Multi-Finger Control — RL (PPO, SAC, model-based), imitation learning from human demonstrations, and generative/diffusion-based grasp synthesis methods applied to high-DoF hands
Existing ideas:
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

Papers:
  [2408.02455v1] "A Surprisingly Efficient Representation for Multi-Finger Grasping" by Hengxu Yan, Hao-Shu Fang, Cewu Lu (2024)
    Abstract: The problem of grasping objects using a multi-finger hand has received significant attention in recent years. However, it remains challenging to handle a large number of unfamiliar objects in real and cluttered environments. In this work, we propose a representation that can be effectively mapped to the multi-finger grasp space. Based on this representation, we develop a simple decision model that generates accurate grasp quality scores for different multi-finger grasp poses using only hundreds to thousands of training samples. We demonstrate that our representation performs well on a real robot and achieves a success rate of 78.64% after training with only 500 real-world grasp attempts and 87% with 4500 grasp attempts. Additionally, we achieve a success rate of 84.51% in a dynamic human-robot handover scenario using a multi-finger hand.
  [2211.07304v1] "Multi-Finger Grasping Like Humans" by Yuming Du, Philippe Weinzaepfel, Vincent Lepetit (2022)
    Abstract: Robots with multi-fingered grippers could perform advanced manipulation tasks for us if we were able to properly specify to them what to do. In this study, we take a step in that direction by making a robot grasp an object like a grasping demonstration performed by a human. We propose a novel optimization-based approach for transferring human grasp demonstrations to any multi-fingered grippers, which produces robotic grasps that mimic the human hand orientation and the contact area with the object, while alleviating interpenetration. Extensive experiments with the Allegro and BarrettHand grippers show that our method leads to grasps more similar to the human demonstration than existing approaches, without requiring any gripper-specific tuning. We confirm these findings through a user study and validate the applicability of our approach on a real robot.
  [2507.02910v1] "Causal-Paced Deep Reinforcement Learning" by Geonwoo Cho, Jaegyun Im, Doyoon Kim (2025)
    Abstract: Designing effective task sequences is crucial for curriculum reinforcement learning (CRL), where agents must gradually acquire skills by training on intermediate tasks. A key challenge in CRL is to identify tasks that promote exploration, yet are similar enough to support effective transfer. While recent approach suggests comparing tasks via their Structural Causal Models (SCMs), the method requires access to ground-truth causal structures, an unrealistic assumption in most RL settings. In this work, we propose Causal-Paced Deep Reinforcement Learning (CP-DRL), a curriculum learning framework aware of SCM differences between tasks based on interaction data approximation. This signal captures task novelty, which we combine with the agent's learnability, measured by reward gain, to form a unified objective. Empirically, CP-DRL outperforms existing curriculum methods on the Point Mass benchmark, achieving faster convergence and higher returns. CP-DRL demonstrates reduced variance with comparable final returns in the Bipedal Walker-Trivial setting, and achieves the highest average performance in the Infeasible variant. These results indicate that leveraging causal relationships between tasks can improve the structure-awareness and sample efficiency of curriculum reinforcement learning. We provide the full implementation of CP-DRL to facilitate the reproduction of our main results at https://github.com/Cho-Geonwoo/CP-DRL.

### Theme: Sim-to-Real Transfer for Dexterous Hands — Domain randomization, system identification, teacher-student distillation, and tactile-informed methods enabling policies trained in simulation to deploy on LEAP, Allegro, and Shadow hands
Existing ideas:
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

Papers:
  [2509.23075v3] "In-Hand Manipulation of Articulated Tools with Dexterous Robot Hands with Sim-to-Real Transfer" by Soofiyan Atar, Daniel Huang, Florian Richter (2025)
    Abstract: Reinforcement learning (RL) and sim-to-real transfer have advanced rigid-object manipulation. However, policies remain brittle for articulated mechanisms due to contact-rich dynamics that require both stable grasping and simultaneous free in-hand articulation. Furthermore, articulated objects and robot hands exhibit under-modeled joint phenomena such as friction, stiction, and backlash in real life that can increase the sim-to-real gap, and robot hands still fall short of idealized tactile sensing, both in terms of coverage, sensitivity, and specificity. In this paper, we present an original approach to learning dexterous in-hand manipulation of articulated tools that has reduced articulation and kinematic redundancy relative to the human hand. Our approach augments a simulation-trained base policy with a sensor-driven refinement learned from hardware demonstrations. This refinement conditions on proprioception and target articulation states while fusing whole-hand tactile and force-torque feedback with the policy's action intent through cross-attention. The resulting controller adapts online to instance-specific articulation properties, stabilizes contact interactions, and regulates internal forces under perturbations. We validate our method across diverse real-world tools, including scissors, pliers, minimally invasive surgical instruments, and staplers, demonstrating robust sim-to-real transfer, improved disturbance resilience, and generalization across structurally related articulated tools without precise physical modeling.

Rules:
- One summary per paper (NOT per theme); keep it to a single sentence
- Each entry's paper_ids must contain EXACTLY ONE id — the paper being summarized
- Describe the paper in its own terms (what it does / shows / proposes)
- Do not merge papers, compare papers, or make cross-paper claims
- If an abstract is empty or uninformative, omit that paper rather than guess

Output ONLY a JSON object (schema matches the deep-extract pass):
{
  "themes": [
    {
      "theme_name": "...",
      "ideas": [
        {"text": "one-sentence summary of paper X", "paper_ids": ["X"]},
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
          "text": "Proposes a flexible tactile sensor with 0.2N resolution and 1.5% repeatability error, demonstrating >95% object classification accuracy via neural network-based force decoupling for dexterous hand manipulation.",
          "paper_ids": ["fefd3bfef9b8642eba9e3c576ff3411ba10cdc2a"]
        },
        {
          "text": "Develops a multimodal flexible tactile sensor with ultrasensitive slip detection (0.05 mm/s) and proposes a tactile-visual fusion architecture enabling dexterous household robotic tasks including fragile object handling.",
          "paper_ids": ["01c84ad444664197412657fedc40f9ffafeee010"]
        },
        {
          "text": "Synthesizes findings on flexible tactile sensor technologies (conductive rubber, piezoelectric, capacitive) with slip detection via Discrete Wavelet Transform for real-time grip adjustment in dexterous manipulation.",
          "paper_ids": ["3cfb174181f975091e3453368a0939ea787a4ad3"]
        },
        {
          "text": "Introduces SpikeATac, a multimodal tactile finger with PVDF dynamic sensing and capacitive static sensing, enabling dexterous in-hand manipulation of fragile objects through reinforcement learning with tactile rewards.",
          "paper_ids": ["a218cc57140b31531d1eb0f9ec12f14871614a04"]
        },
        {
          "text": "Develops a framework combining Cartesian-space arm-hand control, tactile-based 3D deformable object pose estimation, and task-specific motion design for robust in-hand sliding of deformable linear objects.",
          "paper_ids": ["530a1e0985536d0001d41fda9b9a19d43c7d3940"]
        },
        {
          "text": "Designs a flexible tactile sensing array with floating electrode structure for multidimensional force sensing and incipient slip detection using empirical mode decomposition with high sensitivity in normal and tangential directions.",
          "paper_ids": ["2efb9822a968cd97db866306a47b4a1e17f17c2f"]
        },
        {
          "text": "Introduces a fluidic soft gripper based on hemispherical shell buckling that combines passive tactile sensing with dexterous manipulation capabilities for delicate objects in confined and underwater environments.",
          "paper_ids": ["1bd95a7200bfde708d7eed0f437edefd55f4444a"]
        },
        {
          "text": "Proposes a dexterous hand grasping strategy combining proximity sensing for safe grasp point detection with contact-based slip signal detection using covariance matrix analysis for unknown objects.",
          "paper_ids": ["bb6a5bce97e3d4f3e3fd2f4cc57bb71b8d3b5ae0"]
        },
        {
          "text": "Develops ContactDexNet using contact semantic conditional variational autoencoder and PointNetGPD++ evaluator to generate multi-fingered grasps in cluttered scenes, achieving 81% single-object and 76.7% clutter success rates.",
          "paper_ids": ["99fb3d60ee44ad396171818e9a0888bca309f2b4"]
        },
        {
          "text": "Develops CuRobo, a GPU-accelerated library for collision-free motion generation achieving 50ms trajectory planning and 7000+ inverse kinematics queries per second using parallel optimization with noisy line search.",
          "paper_ids": ["8b10742cea517bb7bf3a0b079823ef134c4a6c24"]
        },
        {
          "text": "Proposes UniDexGrasp++ combining Geometry-aware Curriculum Learning and iterative Generalist-Specialist Learning to train a universal dexterous grasping policy achieving 85.4% train and 78.2% test success across thousands of objects.",
          "paper_ids": ["5d5024fae7223a0f8a8b86e1fdf5c5f4b7a9d9c6"]
        }
      ]
    },
    {
      "theme_name": "Large-Scale Grasp Datasets",
      "ideas": [
        {
          "text": "Presents GraspClutter6D, a large-scale real-world dataset with 1,000 highly cluttered scenes (14.1 objects/scene, 62.6% occlusion), 9.3B feasible grasps, and benchmarks state-of-the-art segmentation and grasp detection methods.",
          "paper_ids": ["839cd390d5a549384292ab15f4bd6e244e7c4591"]
        },
        {
          "text": "Introduces HILO, a large-scale dataset of 253 real-world objects and 288 diverse scenes with dual-resolution approach combining high-resolution object scans and low-resolution cluttered scenes for benchmarking grasping algorithms.",
          "paper_ids": ["bed0b857c11a0c27f78e6c8d86df518e3f9604cb"]
        },
        {
          "text": "Proposes Diffusion-Suction, reformulating suction grasp prediction as conditional generation using diffusion models, and introduces Parcel-Suction-Dataset with 25K cluttered scenes and 410M annotated suction grasp poses.",
          "paper_ids": ["b84574ed29c853398e504c0ff0431807e8ad95fd"]
        },
        {
          "text": "Introduces DexGYSNet, a language-guided dexterous grasp dataset with hand-object interaction retargeting and LLM-assisted annotation, enabling generation of intent-aligned high-quality diverse grasps from natural language instructions.",
          "paper_ids": ["2405.19291v2"]
        },
        {
          "text": "Releases Get a Grip, an open-source dataset of 3.5M grasps on 4.3K objects with RGB, point clouds, and NeRF data, demonstrating that vision-based grasp evaluators at scale outperform generative and analytic baselines.",
          "paper_ids": ["2410.23701v1"]
        },
        {
          "text": "Presents Grasp'D-1M, a large-scale dataset of one million multi-finger grasps synthesized via differentiable simulation achieving 10-20x speedup over prior simulators and enabling substantial improvements in vision-based grasping performance.",
          "paper_ids": ["2306.08132v1"]
        }
      ]
    },
    {
      "theme_name": "Learning Algorithms for Multi-Finger Control",
      "ideas": [
        {
          "text": "Proposes an efficient representation for multi-finger grasping enabling training on hundreds to thousands of real-world samples, achieving 78.64% success with 500 grasp attempts and 87% with 4500 attempts.",
          "paper_ids": ["2408.02455v1"]
        },
        {
          "text": "Develops an optimization-based approach to transfer human grasp demonstrations to multi-fingered grippers, producing robotic grasps that mimic human hand orientation and contact patterns while preventing interpenetration.",
          "paper_ids": ["2211.07304v1"]
        },
        {
          "text": "Proposes CP-DRL, a curriculum reinforcement learning framework that leverages approximated Structural Causal Model differences from interaction data to balance task novelty and agent learnability for efficient skill acquisition.",
          "paper_ids": ["2507.02910v1"]
        }
      ]
    },
    {
      "theme_name": "Sim-to-Real Transfer for Dexterous Hands",
      "ideas": [
        {
          "text": "Presents an approach augmenting simulation-trained policies with sensor-driven refinement using proprioception, tactile, and force-torque feedback via cross-attention for dexterous in-hand manipulation of articulated tools.",
          "paper_ids": ["2509.23075v3"]
        }
      ]
    }
  ]
}
```
```
