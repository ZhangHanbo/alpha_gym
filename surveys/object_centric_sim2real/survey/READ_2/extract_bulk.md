# READ_2/extract_bulk

**Model**: `claude-haiku-4-5-20251001`

---

## Prompt

```
You are summarizing papers for a literature review.

Research question: What architectures, representations, and training strategies enable object-centric visuomotor policies—including equivariant/SE(3)-invariant models, diffusion- and flow-matching action heads, and vision-language-action models—to achieve robust sim-to-real transfer for parallel-gripper tabletop manipulation, and how do current benchmarks (LIBERO, ManiSkill3, RoboCasa, Lightwheel/Arena) measure their generalization?

Below are the themes and their assigned papers. For each paper, write ONE
concise sentence capturing what the paper does or finds, relevant to its theme.
Do NOT synthesize across papers — each entry describes exactly one paper.

### Theme: Object-centric state representations — Methods that segment, track, or encode per-object features (point clouds, NeRFs, object slots) to condition manipulation policies on object identity and pose.
Existing ideas:
  1. SOFT wraps pre-trained vision transformers to extract object-centric embeddings from attention patterns, enabling manipulation policies to outperform standard transformer representations without additional training. (supported by 1 papers)
  2. Lan-o3dp conditions diffusion models on 3D point clouds of task-relevant objects to predict collision-free trajectories, achieving 68.7% success on RoboCasa tasks with only 40 demonstrations. (supported by 1 papers)
  3. SimToolReal trains a single RL policy on procedurally generated tool primitives to achieve zero-shot dexterous manipulation across diverse real-world tools without task-specific engineering. (supported by 1 papers)
  4. LiLo-VLA decouples transport from interaction using object-centric VLAs, enabling zero-shot long-horizon manipulation with robust failure recovery through dynamic replanning. (supported by 1 papers)
  5. GROOT builds object-centric 3D representations with transformer-based policies and segmentation correspondence models to generalize across background changes, viewpoint shifts, and novel objects. (supported by 1 papers)
  6. Benchmarks object-centric visual representations against global and dense encoders, showing superior generalization under visual distribution shifts including lighting, texture, and distractors. (supported by 1 papers)
  7. PCDP segments functional parts using foundation models and trains diffusion-based primitive skills on part-centric representations, composing them with VLMs for articulated object manipulation. (supported by 1 papers)
  8. Proposes Disentangled Slot Attention to separate scene-dependent pose attributes from scene-independent appearance and shape, enabling object identification across diverse visual contexts. (supported by 1 papers)
  9. Combines self-supervised object-centric pretraining with latent action policy optimization to mitigate visual distractors when learning from internet video, reducing negative effects by 50%. (supported by 1 papers)
  10. Empirically investigates whether unsupervised object-centric representation pretraining improves sample efficiency and out-of-distribution generalization in image-based reinforcement learning. (supported by 1 papers)
  11. Applies targeted Gaussian Splatting with occlusion-aware pruning to create compact object-centric 3D models that are up to 96% smaller and 71% faster to train than scene-wide approaches. (supported by 1 papers)
  12. Presents a framework for converting soccer data into object-centric event logs with spatial context for process mining and variant analysis. (supported by 1 papers)
  13. Uses reinforcement learning to dynamically compose hierarchical object-centric controllers for manipulation, improving sample efficiency and enabling zero-shot sim-to-real transfer. (supported by 1 papers)
  14. Introduces data-aware Object-centric Petri nets extending prior work with structured data capabilities and full synchronization mechanisms for modeling interdependent objects. (supported by 1 papers)
  15. Identifies explainable ML use cases in public policy, characterizes end-users and explanation goals, and proposes research directions to improve real-world applicability beyond benchmark settings. (supported by 1 papers)

Papers:
  [2209.03855v4] "SE(3)-DiffusionFields: Learning smooth cost functions for joint grasp and motion optimization through diffusion" by Julen Urain, Niklas Funk, Jan Peters (2022)
    Abstract: Multi-objective optimization problems are ubiquitous in robotics, e.g., the optimization of a robot manipulation task requires a joint consideration of grasp pose configurations, collisions and joint limits. While some demands can be easily hand-designed, e.g., the smoothness of a trajectory, several task-specific objectives need to be learned from data. This work introduces a method for learning data-driven SE(3) cost functions as diffusion models. Diffusion models can represent highly-expressive multimodal distributions and exhibit proper gradients over the entire space due to their score-matching training objective. Learning costs as diffusion models allows their seamless integration with other costs into a single differentiable objective function, enabling joint gradient-based motion optimization. In this work, we focus on learning SE(3) diffusion models for 6DoF grasping, giving rise to a novel framework for joint grasp and motion optimization without needing to decouple grasp selection from trajectory generation. We evaluate the representation power of our SE(3) diffusion models w.r.t. classical generative models, and we showcase the superior performance of our proposed optimization framework in a series of simulated and real-world robotic manipulation tasks against representative baselines.
  [2309.06810v2] "Leveraging SE(3) Equivariance for Learning 3D Geometric Shape Assembly" by Ruihai Wu, Chenrui Tie, Yushi Du (2023)
    Abstract: Shape assembly aims to reassemble parts (or fragments) into a complete object, which is a common task in our daily life. Different from the semantic part assembly (e.g., assembling a chair's semantic parts like legs into a whole chair), geometric part assembly (e.g., assembling bowl fragments into a complete bowl) is an emerging task in computer vision and robotics. Instead of semantic information, this task focuses on geometric information of parts. As the both geometric and pose space of fractured parts are exceptionally large, shape pose disentanglement of part representations is beneficial to geometric shape assembly. In our paper, we propose to leverage SE(3) equivariance for such shape pose disentanglement. Moreover, while previous works in vision and robotics only consider SE(3) equivariance for the representations of single objects, we move a step forward and propose leveraging SE(3) equivariance for representations considering multi-part correlations, which further boosts the performance of the multi-part assembly. Experiments demonstrate the significance of SE(3) equivariance and our proposed method for geometric shape assembly. Project page: https://crtie.github.io/SE-3-part-assembly/
  [2407.03531v3] "OrbitGrasp: $SE(3)$-Equivariant Grasp Learning" by Boce Hu, Xupeng Zhu, Dian Wang (2024)
    Abstract: While grasp detection is an important part of any robotic manipulation pipeline, reliable and accurate grasp detection in $SE(3)$ remains a research challenge. Many robotics applications in unstructured environments such as the home or warehouse would benefit a lot from better grasp performance. This paper proposes a novel framework for detecting $SE(3)$ grasp poses based on point cloud input. Our main contribution is to propose an $SE(3)$-equivariant model that maps each point in the cloud to a continuous grasp quality function over the 2-sphere $S^2$ using spherical harmonic basis functions. Compared with reasoning about a finite set of samples, this formulation improves the accuracy and efficiency of our model when a large number of samples would otherwise be needed. In order to accomplish this, we propose a novel variation on EquiFormerV2 that leverages a UNet-style encoder-decoder architecture to enlarge the number of points the model can handle. Our resulting method, which we name $\textit{OrbitGrasp}$, significantly outperforms baselines in both simulation and physical experiments.
  [2311.02576v3] "Towards Feasible Dynamic Grasping: Leveraging Gaussian Process Distance Field, SE(3) Equivariance and Riemannian Mixture Models" by Ho Jin Choi, Nadia Figueroa (2023)
    Abstract: This paper introduces a novel approach to improve robotic grasping in dynamic environments by integrating Gaussian Process Distance Fields (GPDF), SE(3) equivariant networks, and Riemannian Mixture Models. The aim is to enable robots to grasp moving objects effectively. Our approach comprises three main components: object shape reconstruction, grasp sampling, and implicit grasp pose selection. GPDF accurately models the shape of objects, which is essential for precise grasp planning. SE(3) equivariance ensures that the sampled grasp poses are equivariant to the object's pose changes, enhancing robustness in dynamic scenarios. Riemannian Gaussian Mixture Models are employed to assess reachability, providing a feasible and adaptable grasping strategies. Feasible grasp poses are targeted by novel task or joint space reactive controllers formulated using Gaussian Mixture Models and Gaussian Processes. This method resolves the challenge of discrete grasp pose selection, enabling smoother grasping execution. Experimental validation confirms the effectiveness of our approach in generating feasible grasp poses and achieving successful grasps in dynamic environments. By integrating these advanced techniques, we present a promising solution for enhancing robotic grasping capabilities in real-world scenarios.
  [2310.15928v4] "AO-Grasp: Articulated Object Grasp Generation" by Carlota Parés Morlans, Claire Chen, Yijia Weng (2023)
    Abstract: We introduce AO-Grasp, a grasp proposal method that generates 6 DoF grasps that enable robots to interact with articulated objects, such as opening and closing cabinets and appliances. AO-Grasp consists of two main contributions: the AO-Grasp Model and the AO-Grasp Dataset. Given a segmented partial point cloud of a single articulated object, the AO-Grasp Model predicts the best grasp points on the object with an Actionable Grasp Point Predictor. Then, it finds corresponding grasp orientations for each of these points, resulting in stable and actionable grasp proposals. We train the AO-Grasp Model on our new AO-Grasp Dataset, which contains 78K actionable parallel-jaw grasps on synthetic articulated objects. In simulation, AO-Grasp achieves a 45.0 % grasp success rate, whereas the highest performing baseline achieves a 35.0% success rate. Additionally, we evaluate AO-Grasp on 120 real-world scenes of objects with varied geometries, articulation axes, and joint states, where AO-Grasp produces successful grasps on 67.5% of scenes, while the baseline only produces successful grasps on 33.3% of scenes. To the best of our knowledge, AO-Grasp is the first method for generating 6 DoF grasps on articulated objects directly from partial point clouds without requiring part detection or hand-designed grasp heuristics. Project website: https://stanford-iprl-lab.github.io/ao-grasp
  [2309.09818v1] "Grasp-Anything: Large-scale Grasp Dataset from Foundation Models" by An Dinh Vuong, Minh Nhat Vu, Hieu Le (2023)
    Abstract: Foundation models such as ChatGPT have made significant strides in robotic tasks due to their universal representation of real-world domains. In this paper, we leverage foundation models to tackle grasp detection, a persistent challenge in robotics with broad industrial applications. Despite numerous grasp datasets, their object diversity remains limited compared to real-world figures. Fortunately, foundation models possess an extensive repository of real-world knowledge, including objects we encounter in our daily lives. As a consequence, a promising solution to the limited representation in previous grasp datasets is to harness the universal knowledge embedded in these foundation models. We present Grasp-Anything, a new large-scale grasp dataset synthesized from foundation models to implement this solution. Grasp-Anything excels in diversity and magnitude, boasting 1M samples with text descriptions and more than 3M objects, surpassing prior datasets. Empirically, we show that Grasp-Anything successfully facilitates zero-shot grasp detection on vision-based tasks and real-world robotic experiments. Our dataset and code are available at https://grasp-anything-2023.github.io.
  [2511.07418v1] "Lightning Grasp: High Performance Procedural Grasp Synthesis with Contact Fields" by Zhao-Heng Yin, Pieter Abbeel (2025)
    Abstract: Despite years of research, real-time diverse grasp synthesis for dexterous hands remains an unsolved core challenge in robotics and computer graphics. We present Lightning Grasp, a novel high-performance procedural grasp synthesis algorithm that achieves orders-of-magnitude speedups over state-of-the-art approaches, while enabling unsupervised grasp generation for irregular, tool-like objects. The method avoids many limitations of prior approaches, such as the need for carefully tuned energy functions and sensitive initialization. This breakthrough is driven by a key insight: decoupling complex geometric computation from the search process via a simple, efficient data structure - the Contact Field. This abstraction collapses the problem complexity, enabling a procedural search at unprecedented speeds. We open-source our system to propel further innovation in robotic manipulation.
  [1007.3780v2] "Equivariant pretheories and invariants of torsors" by Stefan Gille, Kirill Zainoulline (2010)
    Abstract: In the present paper we introduce and study the notion of an equivariant pretheory: basic examples include equivariant Chow groups, equivariant K-theory and equivariant algebraic cobordism. To extend this set of examples we define an equivariant (co)homology theory with coefficients in a Rost cycle module and provide a version of Merkurjev's (equivariant K-theory) spectral sequence for such a theory. As an application we generalize the theorem of Karpenko-Merkurjev on G-torsors and rational cycles; to every G-torsor E and a G-equivariant pretheory we associate a graded ring which serves as an invariant of E. In the case of Chow groups this ring encodes the information concerning the motivic J-invariant of E and in the case of Grothendieck's K_0 -- indexes of the respective Tits algebras.
  [2404.04643v2] "Constrained 6-DoF Grasp Generation on Complex Shapes for Improved Dual-Arm Manipulation" by Gaurav Singh, Sanket Kalwar, Md Faizal Karim (2024)
    Abstract: Efficiently generating grasp poses tailored to specific regions of an object is vital for various robotic manipulation tasks, especially in a dual-arm setup. This scenario presents a significant challenge due to the complex geometries involved, requiring a deep understanding of the local geometry to generate grasps efficiently on the specified constrained regions. Existing methods only explore settings involving table-top/small objects and require augmented datasets to train, limiting their performance on complex objects. We propose CGDF: Constrained Grasp Diffusion Fields, a diffusion-based grasp generative model that generalizes to objects with arbitrary geometries, as well as generates dense grasps on the target regions. CGDF uses a part-guided diffusion approach that enables it to get high sample efficiency in constrained grasping without explicitly training on massive constraint-augmented datasets. We provide qualitative and quantitative comparisons using analytical metrics and in simulation, in both unconstrained and constrained settings to show that our method can generalize to generate stable grasps on complex objects, especially useful for dual-arm manipulation settings, while existing methods struggle to do so.
  [2112.03028v2] "D-Grasp: Physically Plausible Dynamic Grasp Synthesis for Hand-Object Interactions" by Sammy Christen, Muhammed Kocabas, Emre Aksan (2021)
    Abstract: We introduce the dynamic grasp synthesis task: given an object with a known 6D pose and a grasp reference, our goal is to generate motions that move the object to a target 6D pose. This is challenging, because it requires reasoning about the complex articulation of the human hand and the intricate physical interaction with the object. We propose a novel method that frames this problem in the reinforcement learning framework and leverages a physics simulation, both to learn and to evaluate such dynamic interactions. A hierarchical approach decomposes the task into low-level grasping and high-level motion synthesis. It can be used to generate novel hand sequences that approach, grasp, and move an object to a desired location, while retaining human-likeness. We show that our approach leads to stable grasps and generates a wide range of motions. Furthermore, even imperfect labels can be corrected by our method to generate dynamic interaction sequences.
  [https://openalex.org/W4402727783] "Hierarchical Diffusion Policy for Kinematics-Aware Multi-Task Robotic Manipulation" by Xiao Ma, Sumit Patidar, I. Haughton (2024)
    Abstract: This paper introduces Hierarchical Diffusion Policy (HDP), a hierarchical agent for multi-task robotic manipulation. HDP factorises a manipulation policy into a hierarchical structure: a high-level task-planning agent which predicts a distant next-best end-effector pose (NBP), and a low-level goal-conditioned diffusion policy which generates optimal motion trajectories. The factorised policy representation allows HDP to tackle both long-horizon task planning while generating fine-grained low-level actions. To generate context-aware motion trajectories while satisfying robot kinematics constraints, we present a novel kinematics-aware goal-conditioned control agent, Robot Kinematics Diffuser (RK-Diffuser). Specifically, RK-Diffuser learns to generate both the end-effector pose and joint position trajectories, and distill the accurate but kinematics-unaware end-effector pose diffuser to the kinematics-aware but less accurate joint position diffuser via differentiable kinematics. Empirically, we show that HDP achieves a significantly higher success rate than the state-of-the-art methods in both simulation and real-world.<sup xmlns:mml="http://www.w3.org/1998/Math/MathML" xmlns:xlink="http://www.w3.org/1999/xlink">1</sup><sup xmlns:mml="http://www.w3.org/1998/Math/MathML" xmlns:xlink="http://www.w3.org/1999/xlink">1</sup>Code and videos are available in our project page.
  [https://openalex.org/W4413926164] "Diff-Dagger: Uncertainty Estimation With Diffusion Policy for Robotic Manipulation" by Sungwook Lee, Xuhui Kang, Yen‐Ling Kuo (2025)
    Abstract: Recently, diffusion policy has shown impressive results in handling multi-modal tasks in robotic manipulation. However, it has fundamental limitations in out-of-distribution failures that persist due to compounding errors and its limited capability to extrapolate. One way to address these limitations is robot-gated DAgger, an interactive imitation learning with a robot query system to actively seek expert help during policy rollout. While robot-gated DAgger has high potential for learning at scale, existing methods like Ensemble-DAgger struggle with highly expressive policies: They often misinterpret policy disagreements as uncertainty at multi-modal decision points. To address this problem, we introduce Diff-DAgger, an efficient robot-gated DAgger algorithm that leverages the training objective of diffusion policy. We evaluate Diff-DAgger across different robot tasks including stacking, pushing, and plugging, and show that Diff-DAgger improves the task failure prediction by 39.0 %, the task completion rate by 20.6 %, and reduces the wall-clock time by a factor of 7.8. We hope that this work opens up a path for efficiently incorporating expressive yet data-hungry policies into interactive robot learning settings. The project website is available at: https://diffdagger.github.io.
  [https://openalex.org/W4413146181] "Spatial-Temporal Graph Diffusion Policy with Kinematic Modeling for Bimanual Robotic Manipulation" by Qi Lv, Hao Li, Xiang Deng (2025)
    Abstract: Despite the significant success of imitation learning in robotic manipulation, its application to bimanual tasks remains highly challenging. Existing approaches mainly learn a policy to predict a distant next-best end-effector pose (NBP) and then compute the corresponding joint rotation angles for motion using inverse kinematics. However, they suffer from two important issues: (1) rarely considering the physical robotic structure, which may cause self-collisions or interferences, and (2) overlooking the kinematics constraint, which may result in the predicted poses not conforming to the actual limitations of the robot joints. In this paper, we propose Kinematics enhanced Spatial-TemporAl gRaph Diffuser (KStar Diffuser). Specifically, (1) to incorporate the physical robot structure information into action prediction, KStar Diffuser maintains a dynamic spatial-temporal graph according to the physical bimanual joint motions at continuous timesteps. This dynamic graph serves as the robot-structure condition for denoising the actions; (2) to make the NBP learning objective consistent with kinematics, we introduce the differentiable kinematics to provide the reference for optimizing KStar Diffuser. This module regularizes the policy to predict more reliable and kinematics-aware next end-effector poses. Experimental results show that our method effectively leverages the physical structural information and generates kinematics-aware actions in both simulation and real-world.
  [https://openalex.org/W4413926128] "Scaling Diffusion Policy in Transformer to 1 Billion Parameters for Robotic Manipulation" by Minjie Zhu, Yichen Zhu, Jinming Li (2025)
    Abstract: Diffusion Policy is a powerful technique tool for learning end-to-end visuomotor robot control. It is expected that Diffusion Policy possesses scalability, a key attribute for deep neural networks, typically suggesting that increasing model size would lead to enhanced performance. However, our observations indicate that Diffusion Policy in transformer architecture (DP-T) struggles to scale effectively; even minor additions of layers can deteriorate training outcomes. To address this issue, we introduce Scalable Diffusion Transformer Policy for visuomotor learning. Our proposed method, namely ScaleDP, introduces two modules that improve the training dynamic of Diffusion Policy and allow the network to better handle multimodal action distribution. First, we identify that DPT suffers from large gradient issues, making the optimization of Diffusion Policy unstable. To resolve this issue, we factorize the feature embedding of observation into multiple affine layers, and integrate it into the transformer blocks. Additionally, our utilize non-causal attention which allows the policy network to “see” future actions during prediction, helping to reduce compounding errors. We demonstrate that our proposed method successfully scales the Diffusion Policy from 10 million to 1 billion parameters. This new model, named ScaleDP, can effectively scale up the model size with improved performance and generalization. We benchmark ScaleDP across 50 different tasks from MetaWorld and find that our largest ScaleDP outperforms DP-T with an average improvement of 21.6%. Across 7 real-world robot tasks, our ScaleDP demonstrates an average improvement of 36. 25% over DP-T on four single-arm tasks and 75% on three bimanual tasks. We believe our work paves the way for scaling up models for visuomotor learning. The project page is available at https://scaling-diffusion-policy.github.io/.
  [480dd850710a752583d389da5c4ae9300df30c7b] "SPOT: SE(3) Pose Trajectory Diffusion for Object-Centric Manipulation" by Cheng-Chun Hsu, Bowen Wen, Jie Xu (2024)
    Abstract: We introduce SPOT, an object-centric imitation learning framework. The key idea is to capture each task by an object-centric representation, specifically the SE(3) object pose trajectory relative to the target. This approach decouples embodiment actions from sensory inputs, facilitating learning from various demonstration types, including both action-based and action-less human hand demonstrations, as well as crossembodiment generalization. Additionally, object pose trajectories inherently capture planning constraints from demonstrations without the need for manually-crafted rules. To guide the robot in executing the task, the object trajectory is used to condition a diffusion policy. We systematically evaluate our method on simulation and real-world tasks. In real-world evaluation, using only eight demonstrations shot on an iPhone, our approach completed all tasks while fully complying with task constraints. Project page: https://nvlabs.github.io/object_centric_diffusion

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
      "theme_name": "Object-centric state representations — Methods that segment, track, or encode per-object features (point clouds, NeRFs, object slots) to condition manipulation policies on object identity and pose.",
      "ideas": [
        {
          "text": "SE(3)-DiffusionFields learns SE(3) cost functions as diffusion models for joint grasp and motion optimization, enabling end-to-end differentiable objectives without decoupling pose representation.",
          "paper_ids": ["2209.03855v4"]
        },
        {
          "text": "Leveraging SE(3) Equivariance uses SE(3) equivariance to disentangle shape from pose in multi-part object representations for geometric assembly tasks.",
          "paper_ids": ["2309.06810v2"]
        },
        {
          "text": "OrbitGrasp proposes SE(3)-equivariant grasp detection using spherical harmonics to map point clouds to continuous grasp quality functions while maintaining equivariance to object transformations.",
          "paper_ids": ["2407.03531v3"]
        },
        {
          "text": "Towards Feasible Dynamic Grasping combines Gaussian Process Distance Fields with SE(3) equivariance to generate grasps that remain equivariant to moving object poses.",
          "paper_ids": ["2311.02576v3"]
        },
        {
          "text": "AO-Grasp generates actionable 6 DoF parallel-jaw grasps for articulated objects from partial point cloud input without requiring part detection or hand-crafted grasp heuristics.",
          "paper_ids": ["2310.15928v4"]
        },
        {
          "text": "Grasp-Anything synthesizes a large-scale diverse grasp dataset (1M samples across 3M objects) from foundation models to enable zero-shot grasp detection across object categories.",
          "paper_ids": ["2309.09818v1"]
        },
        {
          "text": "Lightning Grasp achieves orders-of-magnitude speedup in diverse grasp synthesis for dexterous hands by using Contact Fields as an efficient geometric abstraction.",
          "paper_ids": ["2511.07418v1"]
        },
        {
          "text": "Constrained 6-DoF Grasp Generation uses part-guided diffusion to generate stable grasps on constrained object regions without requiring constraint-augmented training datasets.",
          "paper_ids": ["2404.04643v2"]
        },
        {
          "text": "D-Grasp synthesizes physically plausible hand-object interaction motions by combining hand articulation with object trajectory generation via RL and physics simulation.",
          "paper_ids": ["2112.03028v2"]
        },
        {
          "text": "Hierarchical Diffusion Policy factorizes multi-task manipulation into high-level task planning and low-level kinematics-aware goal-conditioned diffusion policies.",
          "paper_ids": ["https://openalex.org/W4402727783"]
        },
        {
          "text": "Diff-Dagger extends robot-gated interactive imitation learning with uncertainty estimation from diffusion policy training objectives to actively seek expert guidance during rollout.",
          "paper_ids": ["https://openalex.org/W4413926164"]
        },
        {
          "text": "Spatial-Temporal Graph Diffusion Policy models bimanual manipulation using dynamic spatial-temporal graphs of robot structure conditioned with differentiable kinematics constraints.",
          "paper_ids": ["https://openalex.org/W4413146181"]
        },
        {
          "text": "Scaling Diffusion Policy scales diffusion transformers from 10M to 1B parameters through factorized embeddings and non-causal attention to improve multimodal action generation.",
          "paper_ids": ["https://openalex.org/W4413926128"]
        },
        {
          "text": "SPOT performs object-centric imitation learning by conditioning diffusion policies on SE(3) object pose trajectories relative to targets, enabling embodiment-agnostic and cross-embodiment generalization.",
          "paper_ids": ["480dd850710a752583d389da5c4ae9300df30c7b"]
        }
      ]
    }
  ]
}
```
```
