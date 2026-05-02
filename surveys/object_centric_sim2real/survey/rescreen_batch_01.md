# rescreen_batch_01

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
  5. Benchmarks, simulation platforms, and evaluation protocols: Design, task coverage, and comparative evaluation methodology of LIBERO, ManiSkill3, RoboCasa, and Lightwheel/Arena for Franka-class parallel-gripper manipulation.

candidates (1):
  [2512.18007v1] "Robotic VLA Benefits from Joint Learning with Motion Image Diffusion" (2025) — Vision-Language-Action (VLA) models have achieved remarkable progress in robotic manipulation by mapping multimodal observations and instructions directly to actions. However, they typically mimic exp
```

## Response

```
2512.18007v1 -> 3
```
