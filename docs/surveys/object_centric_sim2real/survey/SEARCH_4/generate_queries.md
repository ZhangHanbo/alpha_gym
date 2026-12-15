# SEARCH_4/generate_queries

**Model**: `claude-sonnet-4-6`

---

## Prompt

```
Generate search queries for a literature review. This is search round 4.

Research question: What architectures, representations, and training strategies enable object-centric visuomotor policies—including equivariant/SE(3)-invariant models, diffusion- and flow-matching action heads, and vision-language-action models—to achieve robust sim-to-real transfer for parallel-gripper tabletop manipulation, and how do current benchmarks (LIBERO, ManiSkill3, RoboCasa, Lightwheel/Arena) measure their generalization?

=== Current review status ===
Total papers: 250 (241 included)

Theme 1: Object-centric state representations — 226 papers, 37 ideas
  e.g. "Recasting Generic Pretrained Vision Transformers As Object-Centric Sce" (2024)
  e.g. "Language-Guided Object-Centric Diffusion Policy for Generalizable and " (2025)
  e.g. "SimToolReal: An Object-Centric Policy for Zero-Shot Dexterous Tool Man" (2026)
Theme 2: Geometric equivariance and SE(3)-invariant architectures — 3 papers, 7 ideas
  e.g. "EquivAct: SIM(3)-Equivariant Visuomotor Policies beyond Rigid Object M" (2023)
  e.g. "EqvAfford: SE(3) Equivariance for Point-Level Affordance Learning" (2024)
  e.g. "EquiBim: Learning Symmetry-Equivariant Policy for Bimanual Manipulatio" (2026)
Theme 3: Vision-language-action foundation models — 9 papers, 8 ideas
  e.g. "GraspMamba: A Mamba-based Language-driven Grasp Detection Framework wi" (2024)
  e.g. "A Pragmatic VLA Foundation Model" (2026)
  e.g. "Towards Human-Like Manipulation through RL-Augmented Teleoperation and" (2026)
Theme 4: Sim-to-real transfer and domain randomization — 3 papers, 3 ideas
  e.g. "Reconciling Reality through Simulation: A Real-to-Sim-to-Real Approach" (2024)
  e.g. "Learning Contact-Rich Manipulation Skills with Guided Policy Search" (2015)
  e.g. "Learning task-oriented grasping for tool manipulation from simulated s" (2019)
Theme 5: Diffusion-based manipulation policy learning — 0 papers, 0 ideas
Generate queries that fill GAPS in the current collection. Focus on themes with few papers or aspects not yet covered.

These themes especially need more papers: Geometric equivariance and SE(3)-invariant architectures, Sim-to-real transfer and domain randomization

Queries already used (DO NOT repeat):
- object-centric visuomotor manipulation policies
- SE3 equivariant robot manipulation
- diffusion policy robotic manipulation
- vision language action sim-to-real
- LIBERO ManiSkill manipulation benchmark
- flow matching robot policy
- equivariant neural network manipulation
- vision language action model
- sim-to-real domain randomization tabletop
- RoboCasa benchmark robot generalization
- SE3 invariant grasp policy
- diffusion policy sim-to-real transfer
- VLA foundation model manipulation
- ManiSkill benchmark sim-to-real
- equivariant policy tabletop manipulation

Generate exactly 5 diverse search queries.
Rules:
1. SHORT (3-5 words), like what a researcher types into Google Scholar. Do NOT write long sentences.
2. Every query MUST be directly related to the research question above. Do not drift into tangential topics.
3. Each query should target a DIFFERENT gap in the current collection.
4. Include at least one core keyword from the research question in every query.

Examples of good short queries (for various topics, as style reference only):
- "conformal prediction language models"
- "robotic grasp planning deep learning"
- "federated learning privacy differential"

Output ONLY a JSON array of 5 strings.
```

## Response

```
```json
[
  "SE3 equivariant diffusion policy",
  "sim-to-real domain randomization manipulation",
  "RoboCasa LIBERO generalization benchmark",
  "diffusion policy tabletop manipulation",
  "equivariant visuomotor sim-to-real"
]
```
```
