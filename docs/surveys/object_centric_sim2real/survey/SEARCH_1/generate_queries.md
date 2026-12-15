# SEARCH_1/generate_queries

**Model**: `claude-sonnet-4-6`

---

## Prompt

```
Generate search queries for a literature review. This is search round 1.

Research question: What architectures, representations, and training strategies enable object-centric visuomotor policies—including equivariant/SE(3)-invariant models, diffusion- and flow-matching action heads, and vision-language-action models—to achieve robust sim-to-real transfer for parallel-gripper tabletop manipulation, and how do current benchmarks (LIBERO, ManiSkill3, RoboCasa, Lightwheel/Arena) measure their generalization?

=== Current review status ===
Total papers: 41 (0 included)

Theme 1: Object-centric state representations — 0 papers, 0 ideas
Theme 2: Geometric equivariance and SE(3)-invariant architectures — 0 papers, 0 ideas
Theme 3: Generative action heads: diffusion and flow matching — 0 papers, 0 ideas
Theme 4: Vision-language-action foundation models — 0 papers, 0 ideas
Theme 5: Sim-to-real transfer and domain randomization — 0 papers, 0 ideas
Theme 6: Benchmarks, simulation platforms, and evaluation protocols — 0 papers, 0 ideas
Generate queries that fill GAPS in the current collection. Focus on themes with few papers or aspects not yet covered.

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
  "object-centric visuomotor manipulation policies",
  "SE3 equivariant robot manipulation",
  "diffusion policy robotic manipulation",
  "vision language action sim-to-real",
  "LIBERO ManiSkill manipulation benchmark"
]
```
```
