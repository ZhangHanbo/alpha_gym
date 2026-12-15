# SCOPE/clarify_question (#3)

**Model**: `claude-opus-4-6`

---

## Prompt

```
You are a research methodology expert. Given the user's request below, produce a structured research scope.

User request: "Object-centric robotic manipulation policy learning and sim-to-real: object-conditioned visuomotor policies, equivariant SE(3)-invariant models, diffusion and flow-matching action heads, vision-language-action models, and tabletop pick-and-place benchmarks (LIBERO, ManiSkill3, RoboCasa, Lightwheel/Arena) for parallel-gripper Franka-class arms"

Output ONLY a JSON object:
{
  "research_question": "a precise, well-scoped research question",
  "review_type": "one of: systematic, scoping, narrative",
  "field_boundaries": ["field 1", "field 2"],
  "time_window": "e.g. 2018-2026",
  "search_terms": ["term1", "term2", ... up to 15 terms],
  "initial_themes": [
    {"name": "theme name", "description": "one-line description"},
    ... (3 to 5 themes, at most 8)
  ]
}
```

## Response

```
```json
{
  "research_question": "What architectures, representations, and training strategies enable object-centric visuomotor policies—including equivariant/SE(3)-invariant models, diffusion- and flow-matching action heads, and vision-language-action models—to achieve robust sim-to-real transfer for parallel-gripper tabletop manipulation, and how do current benchmarks (LIBERO, ManiSkill3, RoboCasa, Lightwheel/Arena) measure their generalization?",
  "review_type": "scoping",
  "field_boundaries": [
    "Robot learning for manipulation (imitation learning, reinforcement learning)",
    "3D vision and geometric deep learning (point clouds, NeRFs, equivariant networks)",
    "Generative models for action prediction (diffusion, flow matching)",
    "Vision-language-action foundation models",
    "Sim-to-real transfer and domain randomization"
  ],
  "time_window": "2020-2026",
  "search_terms": [
    "object-centric manipulation policy",
    "equivariant grasp SE(3) invariant",
    "diffusion policy robotic manipulation",
    "flow matching action generation robot",
    "vision-language-action model",
    "sim-to-real transfer manipulation",
    "visuomotor policy learning",
    "point cloud manipulation policy",
    "LIBERO benchmark manipulation",
    "ManiSkill3 benchmark",
    "RoboCasa benchmark",
    "parallel gripper pick-and-place learning",
    "object-conditioned imitation learning",
    "3D diffusion policy",
    "domain randomization tabletop manipulation"
  ],
  "initial_themes": [
    {
      "name": "Object-centric state representations",
      "description": "Methods that segment, track, or encode per-object features (point clouds, NeRFs, object slots) to condition manipulation policies on object identity and pose."
    },
    {
      "name": "Geometric equivariance and SE(3)-invariant architectures",
      "description": "Network designs (e.g., equivariant point-cloud encoders, SE(3)-Transformers) that bake in rotation/translation symmetry for grasp and placement prediction."
    },
    {
      "name": "Generative action heads: diffusion and flow matching",
      "description": "Use of score-based diffusion or conditional flow-matching models as multi-modal action decoders for dexterous and contact-rich manipulation."
    },
    {
      "name": "Vision-language-action foundation models",
      "description": "Large pretrained VLA models (RT-2, Octo, π0, OpenVLA) that ground language instructions into low-level actions and their adaptation/fine-tuning strategies."
    },
    {
      "name": "Sim-to-real transfer and domain randomization",
      "description": "Techniques—visual/dynamics randomization, teacher-student distillation, real-world fine-tuning—that close the sim-to-real gap for learned manipulation policies."
    },
    {
      "name": "Benchmarks, simulation platforms, and evaluation protocols",
      "description": "Design, task coverage, and comparative evaluation methodology of LIBERO, ManiSkill3, RoboCasa, and Lightwheel/Arena for Franka-class parallel-gripper manipulation."
    }
  ]
}
```
```
