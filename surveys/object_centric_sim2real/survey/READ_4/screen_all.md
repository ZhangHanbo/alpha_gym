# READ_4/screen_all

**Model**: `haiku`

---

## Prompt

```
research_question: What architectures, representations, and training strategies enable object-centric visuomotor policies—including equivariant/SE(3)-invariant models, diffusion- and flow-matching action heads, and vision-language-action models—to achieve robust sim-to-real transfer for parallel-gripper tabletop manipulation, and how do current benchmarks (LIBERO, ManiSkill3, RoboCasa, Lightwheel/Arena) measure their generalization?

themes (5):
  1. Object-centric state representations: Methods that segment, track, or encode per-object features (point clouds, NeRFs, object slots) to condition manipulation policies on object identity and pose.
  2. Geometric equivariance and SE(3)-invariant architectures: Network designs (e.g., equivariant point-cloud encoders, SE(3)-Transformers) that bake in rotation/translation symmetry for grasp and placement prediction.
  3. Vision-language-action foundation models: Large pretrained VLA models (RT-2, Octo, π0, OpenVLA) that ground language instructions into low-level actions and their adaptation/fine-tuning strategies.
  4. Sim-to-real transfer and domain randomization: Techniques—visual/dynamics randomization, teacher-student distillation, real-world fine-tuning—that close the sim-to-real gap for learned manipulation policies.
  5. Diffusion-based manipulation policy learning: 

candidates (17):
  [2405.10315v3] "TRANSIC: Sim-to-Real Policy Transfer by Learning from Online Correction" (2024) — Learning in simulation and transferring the learned policy to the real world has the potential to enable generalist robots. The key challenge of this approach is to address simulation-to-reality (sim-
  [2407.01812v3] "Equivariant Diffusion Policy" (2024) — Recent work has shown diffusion models are an effective approach to learning the multimodal distributions arising from demonstration data in behavior cloning. However, a drawback of this approach is t
  [2509.16830v1] "Factorizing Diffusion Policies for Observation Modality Prioritization" (2025) — Diffusion models have been extensively leveraged for learning robot skills from demonstrations. These policies are conditioned on several observational modalities such as proprioception, vision and ta
  [2411.03990v2] "ET-SEED: Efficient Trajectory-Level SE(3) Equivariant Diffusion Policy" (2024) — Imitation learning, e.g., diffusion policy, has been proven effective in various robotic manipulation tasks. However, extensive demonstrations are required for policy robustness and generalization. To
  [2411.11819v1] "Equivariant spatio-hemispherical networks for diffusion MRI deconvolution" (2024) — Each voxel in a diffusion MRI (dMRI) image contains a spherical signal corresponding to the direction and strength of water diffusion in the brain. This paper advances the analysis of such spatio-sphe
  [2512.11345v1] "Symmetry-Aware Steering of Equivariant Diffusion Policies: Benefits and Limits" (2025) — Equivariant diffusion policies (EDPs) combine the generative expressivity of diffusion models with the strong generalization and sample efficiency afforded by geometric symmetries. While steering thes
  [1109.2262v1] "Diffusion in LanCoIn3n+2 phases studied by perturbed angular correlation" (2011) — Jump frequencies of 111In/Cd tracer atoms were measured for a series of layered phases LanCoIn3n+2 using the technique of perturbed angular correlation of gamma rays (PAC). The frequencies were determ
  [2106.07597v4] "MLPerf Tiny Benchmark" (2021) — Advancements in ultra-low-power tiny machine learning (TinyML) systems promise to unlock an entirely new class of smart applications. However, continued progress is limited by the lack of a widely acc
  [2510.03827v1] "LIBERO-PRO: Towards Robust and Fair Evaluation of Vision-Language-Action Models Beyond Memorization" (2025) — LIBERO has emerged as a widely adopted benchmark for evaluating Vision-Language-Action (VLA) models; however, its current training and evaluation settings are problematic, often leading to inflated pe
  [2304.13998v1] "Mimic-IV-ICD: A new benchmark for eXtreme MultiLabel Classification" (2023) — Clinical notes are assigned ICD codes - sets of codes for diagnoses and procedures. In the recent years, predictive machine learning models have been built for automatic ICD coding. However, there is 
  [2505.17166v2] "ViDoRe Benchmark V2: Raising the Bar for Visual Retrieval" (2025) — The ViDoRe Benchmark V1 was approaching saturation with top models exceeding 90% nDCG@5, limiting its ability to discern improvements. ViDoRe Benchmark V2 introduces realistic, challenging retrieval s
  [2212.05680v2] "REAP: A Large-Scale Realistic Adversarial Patch Benchmark" (2022) — Machine learning models are known to be susceptible to adversarial perturbation. One famous attack is the adversarial patch, a sticker with a particularly crafted pattern that makes the model incorrec
  [2406.02523v1] "RoboCasa: Large-Scale Simulation of Everyday Tasks for Generalist Robots" (2024) — Recent advancements in Artificial Intelligence (AI) have largely been propelled by scaling. In Robotics, scaling is hindered by the lack of access to massive robot datasets. We advocate using realisti
  [2509.19282v1] "OverLayBench: A Benchmark for Layout-to-Image Generation with Dense Overlaps" (2025) — Despite steady progress in layout-to-image generation, current methods still struggle with layouts containing significant overlap between bounding boxes. We identify two primary challenges: (1) large 
  [2603.24078v1] "PosterIQ: A Design Perspective Benchmark for Poster Understanding and Generation" (2026) — We present PosterIQ, a design-driven benchmark for poster understanding and generation, annotated across composition structure, typographic hierarchy, and semantic intent. It includes 7,765 image-anno
  [2503.02881v3] "Reactive Diffusion Policy: Slow-Fast Visual-Tactile Policy Learning for Contact-Rich Manipulation" (2025) — Humans can accomplish complex contact-rich tasks using vision and touch, with highly reactive capabilities such as fast response to external changes and adaptive control of contact forces; however, th
  [2409.14615v3] "Optimizing Active Perception for Learning Simultaneous Viewpoint Selection and Manipulation with Diffusion Policy" (2024) — Robotic manipulation tasks often rely on static cameras for perception, which can limit flexibility, particularly in scenarios like robotic surgery and cluttered environments where mounting static cam
```

## Response

```
2405.10315v3 -> 4
2407.01812v3 -> 5
2509.16830v1 -> 5
2411.03990v2 -> 5
2411.11819v1 -> E
2512.11345v1 -> 5
1109.2262v1 -> E
2106.07597v4 -> E
2510.03827v1 -> 3
2304.13998v1 -> E
2505.17166v2 -> E
2212.05680v2 -> E
2406.02523v1 -> 4
2509.19282v1 -> E
2603.24078v1 -> E
2503.02881v3 -> 5
2409.14615v3 -> 5
```
