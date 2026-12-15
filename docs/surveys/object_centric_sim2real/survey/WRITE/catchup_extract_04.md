# WRITE/catchup_extract_04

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
  [dacee2c7bb2fadf47f0362d73f99cb9b2ab0799f] "DRACO: Depth-Assisted Robot ACtOr with Language-Conditioned 3D Flow Matching Policy" by Trapoom Ukarapol, Xinghang Li, Huaping Liu (2025)
    Abstract: Vision Language Models (VLMs) offer promising solutions for robots to learn on both visual and linguistic data and adapt to dynamic real-world environments. However, the integration of depth information which is crucial for comprehensive scene understanding remains underexplored. We propose DRACO, a simple yet effective model designed to learn language-conditioned robot manipulation from multimodal data incorporating depth information, including multi-view RGB-D images, proprioceptive states, and language instructions. DRACO employs a Transformer-based Flow Matching as its backbone. To integrate depth modality, we simply feed the real-world positions of each pixel w.r.t. the camera coordinate frame into the modified PointNet encoder. The policy learns to predict an action trajectory end-to-end via Imitation Behavioral Cloning (BC) method. We evaluate DRACO's performance on the CALVIN benchmark. Our findings demonstrate that integrating depth modality enhances both performance and data efficiency, while maintaining low memory requirements of 2.8 GB of GPU VRAM during inference.
  [fea221e58323e8f5847e5b634049883a87c44e3e] "Riemannian Flow Matching Policy for Robot Motion Learning" by Max Braun, Noémie Jaquier, L. Rozo (2024)
    Abstract: We introduce Riemannian Flow Matching Policies (RFMP), a novel model for learning and synthesizing robot visuomotor policies. RFMP leverages the efficient training and inference capabilities of flow matching methods. By design, RFMP inherits the strengths of flow matching: the ability to encode high-dimensional multimodal distributions, commonly encountered in robotic tasks, and a very simple and fast inference process. We demonstrate the applicability of RFMP to both state-based and vision-conditioned robot motion policies. Notably, as the robot state resides on a Riemannian manifold, RFMP inherently incorporates geometric awareness, which is crucial for realistic robotic tasks. To evaluate RFMP, we conduct two proof-of-concept experiments, comparing its performance against Diffusion Policies. Although both approaches successfully learn the considered tasks, our results show that RFMP provides smoother action trajectories with significantly lower inference times.
  [b7bc0819f3a361138c9cca52d7fd29328dff0489] "Streaming Flow Policy: Simplifying diffusion/flow-matching policies by treating action trajectories as flow trajectories" by Sunshine Jiang, Xiaolin Fang, Nicholas Roy (2025)
    Abstract: Recent advances in diffusion$/$flow-matching policies have enabled imitation learning of complex, multi-modal action trajectories. However, they are computationally expensive because they sample a trajectory of trajectories: a diffusion$/$flow trajectory of action trajectories. They discard intermediate action trajectories, and must wait for the sampling process to complete before any actions can be executed on the robot. We simplify diffusion$/$flow policies by treating action trajectories as flow trajectories. Instead of starting from pure noise, our algorithm samples from a narrow Gaussian around the last action. Then, it incrementally integrates a velocity field learned via flow matching to produce a sequence of actions that constitute a single trajectory. This enables actions to be streamed to the robot on-the-fly during the flow sampling process, and is well-suited for receding horizon policy execution. Despite streaming, our method retains the ability to model multi-modal behavior. We train flows that stabilize around demonstration trajectories to reduce distribution shift and improve imitation learning performance. Streaming flow policy outperforms prior methods while enabling faster policy execution and tighter sensorimotor loops for learning-based robot control. Project website: https://streaming-flow-policy.github.io/
  [e7c148f93e1449b8252c12a473bb6a1299d45ed6] "Affordance-based Robot Manipulation with Flow Matching" by Fan Zhang, Michael Gienger (2024)
    Abstract: We present a framework for assistive robot manipulation, which focuses on two fundamental challenges: first, efficiently adapting large-scale models to downstream scene affordance understanding tasks, especially in daily living scenarios where gathering multi-task data involving humans requires strenuous effort; second, effectively learning robot action trajectories by grounding the visual affordance model. We tackle the first challenge by employing a parameter-efficient prompt tuning method that prepends learnable text prompts to the frozen vision model to predict manipulation affordances in multi-task scenarios. Then we propose to learn robot action trajectories guided by affordances in a supervised flow matching method. Flow matching represents a robot visuomotor policy as a conditional process of flowing random waypoints to desired robot action trajectories. Finally, we introduce a real-world dataset with 10 tasks across Activities of Daily Living to test our framework. Our extensive evaluation highlights that the proposed prompt tuning method for learning manipulation affordance achieves competitive performance and even outperforms some other finetuning protocols across data scales, while satisfying parameter efficiency. Learning multi-task robot action trajectories with flow matching leads to consistently favorable results in several robot manipulation benchmarks than some alternative behavior cloning methods. This includes more stable training and evaluation, and noticeably faster inference, while maintaining comparable generalization performance to diffusion policy, where flow matching performs marginally better in most cases. Our framework seamlessly unifies affordance learning and action generation with flow matching for robot manipulation.
  [af13682020d41da4aa527c481e370a9ba142cf46] "ManiFlow: A General Robot Manipulation Policy via Consistency Flow Training" by Ge Yan, Jiyue Zhu, Yuquan Deng (2025)
    Abstract: This paper introduces ManiFlow, a visuomotor imitation learning policy for general robot manipulation that generates precise, high-dimensional actions conditioned on diverse visual, language and proprioceptive inputs. We leverage flow matching with consistency training to enable high-quality dexterous action generation in just 1-2 inference steps. To handle diverse input modalities efficiently, we propose DiT-X, a diffusion transformer architecture with adaptive cross-attention and AdaLN-Zero conditioning that enables fine-grained feature interactions between action tokens and multi-modal observations. ManiFlow demonstrates consistent improvements across diverse simulation benchmarks and nearly doubles success rates on real-world tasks across single-arm, bimanual, and humanoid robot setups with increasing dexterity. The extensive evaluation further demonstrates the strong robustness and generalizability of ManiFlow to novel objects and background changes, and highlights its strong scaling capability with larger-scale datasets. Our website: maniflow-policy.github.io.
  [02791dcc5938c9af228ae9b6d4cb1bccea992fc9] "Fast and Robust Visuomotor Riemannian Flow Matching Policy" by Haoran Ding, Noémie Jaquier, Jan Peters (2024)
    Abstract: Diffusion-based visuomotor policies excel at learning complex robotic tasks by effectively combining visual data with high-dimensional, multimodal action distributions. However, diffusion models often suffer from slow inference due to costly denoising processes or require complex sequential training arising from recent distilling approaches. This article introduces Riemannian flow matching policy (RFMP), a model that inherits the easy training and fast inference capabilities of flow matching. Moreover, RFMP inherently incorporates geometric constraints commonly found in realistic robotic applications, as the robot state resides on a Riemannian manifold. To enhance the robustness of RFMP, we propose stable RFMP (SRFMP), which leverages LaSalle’s invariance principle to equip the dynamics of FM with stability to the support of a target Riemannian distribution. Rigorous evaluation on ten simulated and real-world tasks show that RFMP successfully learns and synthesizes complex sensorimotor policies on Euclidean and Riemannian spaces with efficient training and inference phases, outperforming diffusion policies and consistency policies.
  [f02af24d2d79b049756770818ae531e3a73fcd39] "Learning Robotic Manipulation Policies from Point Clouds with Conditional Flow Matching" by Eugenio Chisari, Nick Heppert, Max Argus (2024)
    Abstract: Learning from expert demonstrations is a promising approach for training robotic manipulation policies from limited data. However, imitation learning algorithms require a number of design choices ranging from the input modality, training objective, and 6-DoF end-effector pose representation. Diffusion-based methods have gained popularity as they enable predicting long-horizon trajectories and handle multimodal action distributions. Recently, Conditional Flow Matching (CFM) (or Rectified Flow) has been proposed as a more flexible generalization of diffusion models. In this paper, we investigate the application of CFM in the context of robotic policy learning and specifically study the interplay with the other design choices required to build an imitation learning algorithm. We show that CFM gives the best performance when combined with point cloud input observations. Additionally, we study the feasibility of a CFM formulation on the SO(3) manifold and evaluate its suitability with a simplified example. We perform extensive experiments on RLBench which demonstrate that our proposed PointFlowMatch approach achieves a state-of-the-art average success rate of 67.8% over eight tasks, double the performance of the next best method.
  [f17c4db9b618aa94930e34721f8dbd9347777043] "Contact-Rich SE(3)-Equivariant Robot Manipulation Task Learning via Geometric Impedance Control" by Joohwan Seo, N. Prakash, Xiang Zhang (2023)
    Abstract: This letter presents a differential geometric control approach that leverages SE(3) group invariance and equivariance to increase transferability in learning robot manipulation tasks that involve interaction with the environment. Specifically, we employ a control law and a learning representation framework that remain invariant under arbitrary SE(3) transformations of the manipulation task definition. Furthermore, the control law and learning representation framework are shown to be SE(3) equivariant when represented relative to the spatial frame. The proposed approach is based on utilizing a recently presented geometric impedance control (GIC) combined with a learning variable impedance control framework, where the gain scheduling policy is trained in a supervised learning fashion from expert demonstrations. A geometrically consistent error vector (GCEV) is fed to a neural network to achieve a gain scheduling policy that remains invariant to arbitrary translation and rotations. A comparison of our proposed control and learning framework with a well-known Cartesian space learning impedance control, equipped with a Cartesian error vector-based gain scheduling policy, confirms the significantly superior learning transferability of our proposed approach. A hardware implementation on a peg-in-hole task is conducted to validate the learning transferability and feasibility of the proposed approach.
  [f45952885de0d338c4fd19145b5bf7981a64b6e7] "Multi-Dimensional Deformable Object Manipulation Using Equivariant Models" by Tianyu Fu, Yang Tang, Tianyu Wu (2023)
    Abstract: Manipulating deformable objects, such as ropes (1D), fabrics (2D), and bags (3D), poses a significant challenge in robotics research due to their high degree of freedom in physical state and nonlinear dynamics. Compared with single-dimensional deformable objects, multi-dimensional object manipulation suffers from the difficulty in recognizing the characteristics of the object correctly and making an accurate action decision on the deformable object of various dimensions. Some methods are proposed to use neural networks to rearrange deformable objects in all dimensions, but their approaches are not accurate in predicting the motion of the robot as they just consider the equivariance in the picking objects. To address this problem, we present a novel Transporter Network encoded and decoded with equivariance to generalize to different picking and placing positions. Additionally, we propose an equivariant goal-conditioned model to enable the robot to manipulate deformable objects into flexible configurations without relying on artificially marked visual anchors for the target position. Finally, experiments conducted in both Deformable-Ravens and the real world demonstrate that our equivariant models are more sample efficient than the traditional Transporter Network. The video is available at https://youtu.be/5_q5ff9c9FU.
  [80d29b985f148d700ef8781bdf3894dade8dc80a] "EquiBot: SIM(3)-Equivariant Diffusion Policy for Generalizable and Data Efficient Learning" by Jingyun Yang, Zi-ang Cao, Congyue Deng (2024)
    Abstract: Building effective imitation learning methods that enable robots to learn from limited data and still generalize across diverse real-world environments is a long-standing problem in robot learning. We propose Equibot, a robust, data-efficient, and generalizable approach for robot manipulation task learning. Our approach combines SIM(3)-equivariant neural network architectures with diffusion models. This ensures that our learned policies are invariant to changes in scale, rotation, and translation, enhancing their applicability to unseen environments while retaining the benefits of diffusion-based policy learning such as multi-modality and robustness. We show on a suite of 6 simulation tasks that our proposed method reduces the data requirements and improves generalization to novel scenarios. In the real world, with 10 variations of 6 mobile manipulation tasks, we show that our method can easily generalize to novel objects and scenes after learning from just 5 minutes of human demonstrations in each task.
  [ddcc87e7100028c5805f946fd5298d4ace62833b] "Equivariant Adversarial Network for Image-to-image Translation" by Masoumeh Zareapoor, Jie Yang (2021)
    Abstract: Image-to-Image translation aims to learn an image from a source domain to a target domain. However, there are three main challenges, such as lack of paired datasets, multimodality, and diversity, that are associated with these problems and need to be dealt with. Convolutional neural networks (CNNs), despite of having great performance in many computer vision tasks, they fail to detect the hierarchy of spatial relationships between different parts of an object and thus do not form the ideal representative model we look for. This article presents a new variation of generative models that aims to remedy this problem. We use a trainable transformer, which explicitly allows the spatial manipulation of data within training. This differentiable module can be augmented into the convolutional layers in the generative model, and it allows to freely alter the generated distributions for image-to-image translation. To reap the benefits of proposed module into generative model, our architecture incorporates a new loss function to facilitate an effective end-to-end generative learning for image-to-image translation. The proposed model is evaluated through comprehensive experiments on image synthesizing and image-to-image translation, along with comparisons with several state-of-the-art algorithms.
  [59dd137910b936bb48d2e7bb786d9f37d1faa438] "Manipulating 3D Molecules in a Fixed-Dimensional SE(3)-Equivariant Latent Space" by Zitao Chen, Yinjun Jia, Zitong Tian (2025)
    Abstract: Medicinal chemists often optimize drugs considering their 3D structures and designing structurally distinct molecules that retain key features, such as shapes, pharmacophores, or chemical properties. Previous deep learning approaches address this through supervised tasks like molecule inpainting or property-guided optimization. In this work, we propose a flexible zero-shot molecule manipulation method by navigating in a shared latent space of 3D molecules. We introduce a Variational AutoEncoder (VAE) for 3D molecules, named MolFLAE, which learns a fixed-dimensional, E(3)-equivariant latent space independent of atom counts. MolFLAE encodes 3D molecules using an E(3)-equivariant neural network into fixed number of latent nodes, distinguished by learned embeddings. The latent space is regularized, and molecular structures are reconstructed via a Bayesian Flow Network (BFN) conditioned on the encoder's latent output. MolFLAE achieves competitive performance on standard unconditional 3D molecule generation benchmarks. Moreover, the latent space of MolFLAE enables zero-shot molecule manipulation, including atom number editing, structure reconstruction, and coordinated latent interpolation for both structure and properties. We further demonstrate our approach on a drug optimization task for the human glucocorticoid receptor, generating molecules with improved hydrophilicity while preserving key interactions, under computational evaluations. These results highlight the flexibility, robustness, and real-world utility of our method, opening new avenues for molecule editing and optimization.
  [d4f4256015c1e1c89631497b95fb4f45e8b399f5] "Learning Equivariant Neural-Augmented Object Dynamics from Few Interactions" by Sergio Orozco, Tushar Kusnur, Brandon B. May (0)
  [090c58cc944bb5b6d5e96cdc161d456a14e37144] "On-Robot Learning With Equivariant Models" by Dian Wang, Ming Jia, Xu Zhu (2022)
    Abstract: Recently, equivariant neural network models have been shown to improve sample efficiency for tasks in computer vision and reinforcement learning. This paper explores this idea in the context of on-robot policy learning in which a policy must be learned entirely on a physical robotic system without reference to a model, a simulator, or an offline dataset. We focus on applications of Equivariant SAC to robotic manipulation and explore a number of variations of the algorithm. Ultimately, we demonstrate the ability to learn several non-trivial manipulation tasks completely through on-robot experiences in less than an hour or two of wall clock time.
  [49ff384c998c03a72186abab6e04613c73123c03] "Equivariant Q Learning in Spatial Action Spaces" by Dian Wang, R. Walters, Xu Zhu (2021)
    Abstract: Recently, a variety of new equivariant neural network model architectures have been proposed that generalize better over rotational and reflectional symmetries than standard models. These models are relevant to robotics because many robotics problems can be expressed in a rotationally symmetric way. This paper focuses on equivariance over a visual state space and a spatial action space -- the setting where the robot action space includes a subset of $\rm{SE}(2)$. In this situation, we know a priori that rotations and translations in the state image should result in the same rotations and translations in the spatial action dimensions of the optimal policy. Therefore, we can use equivariant model architectures to make $Q$ learning more sample efficient. This paper identifies when the optimal $Q$ function is equivariant and proposes $Q$ network architectures for this setting. We show experimentally that this approach outperforms standard methods in a set of challenging manipulation problems.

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
      "theme_name": "Object-centric state representations — Methods that segment, track, or encode per-object features (point clouds, NeRFs, object slots) to condition manipulation policies on object identity and pose.",
      "ideas": [
        {
          "text": "Point clouds enable object-centric geometric encoding, achieving state-of-the-art 67.8% success on RLBench; depth-augmented point encoding via PointNet further improves data efficiency in language-conditioned manipulation.",
          "paper_ids": [
            "f02af24d2d79b049756770818ae531e3a73fcd39",
            "dacee2c7bb2fadf47f0362d73f99cb9b2ab0799f"
          ]
        },
        {
          "text": "SE(3) and SIM(3) equivariant architectures preserve object identity and pose across transformations, enabling strong generalization to novel objects from minimal demonstrations while maintaining invariance to arbitrary task repositioning.",
          "paper_ids": [
            "80d29b985f158d700ef8781bdf3894dade8dc80a",
            "f17c4db9b618aa94930e34721f8dbd9347777043"
          ]
        },
        {
          "text": "Explicit 3D pose encoding via depth information—encoding per-pixel positions in camera coordinates through PointNet—improves both data efficiency and performance in object-aware manipulation.",
          "paper_ids": [
            "dacee2c7bb2fadf47f0362d73f99cb9b2ab0799f"
          ]
        },
        {
          "text": "Riemannian manifold geometry on robot state spaces encodes smooth object pose relationships, generating trajectory predictions that respect geometric constraints inherent to manipulation tasks.",
          "paper_ids": [
            "fea221e58323e8f5847e5b634049883a87c44e3e",
            "02791dcc5938c9af228ae9b6d4cb1bccea992fc9"
          ]
        },
        {
          "text": "Equivariant neural architectures improve sample efficiency by explicitly encoding rotational and reflectional symmetries, enabling complex manipulation tasks to be learned from minimal on-robot interactions without simulation.",
          "paper_ids": [
            "090c58cc944bb5b6d5e96cdc161d456a14e37144",
            "49ff384c998c03a72186abab6e04613c73123c03"
          ]
        },
        {
          "text": "Multi-modal object grounding—integrating visual features, language descriptions, and proprioceptive states—provides richer object context and improves generalization across diverse manipulation scenarios.",
          "paper_ids": [
            "af13682020d41da4aa527c481e370a9ba142cf46",
            "dacee2c7bb2fadf47f0362d73f99cb9b2ab0799f"
          ]
        },
        {
          "text": "Equivariant representations enable precise manipulation of multi-dimensional deformable objects (1D/2D/3D) by improving sample efficiency and prediction accuracy compared to standard transporter architectures.",
          "paper_ids": [
            "f45952885de0d338c4fd19145b5bf7981a64b6e7"
          ]
        }
      ]
    }
  ]
}
```
```
