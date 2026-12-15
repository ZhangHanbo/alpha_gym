# SCOPE/validate_scope (#2)

**Model**: `claude-sonnet-4-6`

---

## Prompt

```
You are reviewing the scope of a literature review against pilot search results.

Current scope:
{"research_question": "What architectures, representations, and training strategies enable object-centric visuomotor policies\u2014including equivariant/SE(3)-invariant models, diffusion- and flow-matching action heads, and vision-language-action models\u2014to achieve robust sim-to-real transfer for parallel-gripper tabletop manipulation, and how do current benchmarks (LIBERO, ManiSkill3, RoboCasa, Lightwheel/Arena) measure their generalization?", "review_type": "scoping", "field_boundaries": ["Robot learning for manipulation (imitation learning, reinforcement learning)", "3D vision and geometric deep learning (point clouds, NeRFs, equivariant networks)", "Generative models for action prediction (diffusion, flow matching)", "Vision-language-action foundation models", "Sim-to-real transfer and domain randomization"], "time_window": "2020-2026"}

Pilot search returned these papers (title + abstract):
- Recasting Generic Pretrained Vision Transformers As Object-Centric Scene Encoders For Manipulation Policies (2024): Generic re-usable pre-trained image representation encoders have become a standard component of methods for many computer vision tasks. As visual representations for robots however, their utility has 
- Language-Guided Object-Centric Diffusion Policy for Generalizable and Collision-Aware Manipulation (2025): Learning from demonstrations faces challenges in generalizing beyond the training data and often lacks collision awareness. This paper introduces Lan-o3dp, a language-guided object-centric diffusion p
- Language-Guided Object-Centric Diffusion Policy for Generalizable and Collision-Aware Robotic Manipulation (2024): Learning from demonstrations faces challenges in generalizing beyond the training data and often lacks collision awareness. This paper introduces Lan-o3dp, a language-guided object-centric diffusion p
- SimToolReal: An Object-Centric Policy for Zero-Shot Dexterous Tool Manipulation (2026): The ability to manipulate tools significantly expands the set of tasks a robot can perform. Yet, tool manipulation represents a challenging class of dexterity, requiring grasping thin objects, in-hand
- LiLo-VLA: Compositional Long-Horizon Manipulation via Linked Object-Centric Policies (2026): General-purpose robots must master long-horizon manipulation, defined as tasks involving multiple kinematic structure changes (e.g., attaching or detaching objects) in unstructured environments. While
- Learning Generalizable Manipulation Policies with Object-Centric 3D Representations (2023): We introduce GROOT, an imitation learning method for learning robust policies with object-centric and 3D priors. GROOT builds policies that generalize beyond their initial training conditions for visi
- Object-Centric Representations Improve Policy Generalization in Robot Manipulation (2025): Visual representations are central to the learning and generalization capabilities of robotic manipulation policies. While existing methods rely on global or dense features, such representations often
- Part-Centric Diffusion Policy with Vision Language Model for Generalizable Articulated Object Manipulation (2026): Articulated object manipulation is a core challenge in robotics, but achieving generalization across diverse object categories remains difficult due to variations in geometry and manipulation sequence
- Learning Global Object-Centric Representations via Disentangled Slot Attention (2024): Humans can discern scene-independent features of objects across various environments, allowing them to swiftly identify objects amidst changing factors such as lighting, perspective, size, and positio
- Object-Centric Latent Action Learning (2025): Leveraging vast amounts of unlabeled internet video data for embodied AI is currently bottlenecked by the lack of action labels and the presence of action-correlated visual distractors. Although recen
- An Investigation into Pre-Training Object-Centric Representations for Reinforcement Learning (2023): Unsupervised object-centric representation (OCR) learning has recently drawn attention as a new paradigm of visual representation. This is because of its potential of being an effective pre-training t
- Object-Centric 2D Gaussian Splatting: Background Removal and Occlusion-Aware Pruning for Compact Object Models (2025): Current Gaussian Splatting approaches are effective for reconstructing entire scenes but lack the option to target specific objects, making them computationally expensive and unsuitable for object-spe
- Transforming Football Data into Object-centric Event Logs with Spatial Context Information (2025): Object-centric event logs expand the conventional single-case notion event log by considering multiple objects, allowing for the analysis of more complex and realistic process behavior. However, the n
- Learning to Compose Hierarchical Object-Centric Controllers for Robotic Manipulation (2020): Manipulation tasks can often be decomposed into multiple subtasks performed in parallel, e.g., sliding an object to a goal pose while maintaining contact with a table. Individual subtasks can be achie
- Object-centric Processes with Structured Data and Exact Synchronization (Extended Version) (2025): Real-world processes often involve interdependent objects that also carry data values, such as integers, reals, or strings. However, existing process formalisms fall short to combine key modeling feat

Given the scope and pilot search results, select ONE:

  A) ACCEPT  — scope is well-defined, pilot results are relevant
  B) NARROW  — too broad, suggest max 2 restrictions
  C) BROADEN — too narrow, suggest max 2 expansions
  D) REFRAME — fundamental framing issue, suggest 1 alternative

Reply with the letter, then your reasoning. If B/C/D, also output revised search terms as a JSON array on the last line:
["term1", "term2", ...]
```

## Response

```
**B — NARROW**

The pilot results contain ~3 clearly off-topic papers ("football event logs", "object-centric processes with structured data", and marginally the 2D Gaussian splatting paper). These are from the process-mining and general computer-vision literature, where "object-centric" is a common term with an entirely different meaning. That pollution rate (~20%) is low enough to work with, but more importantly the pilot results are *missing* the scope's core threads:

- No papers on equivariant / SE(3)-invariant networks for manipulation
- No diffusion policy or flow-matching action head papers (only incidental mentions)
- No papers on the named benchmarks (LIBERO, ManiSkill3, RoboCasa)
- Sim-to-real transfer is barely represented

This means "object-centric" alone is not pulling the right literature. Two restrictions fix both problems:

1. **Require a robotics co-term** — force "object-centric" to co-occur with "robot", "manipulation", or "visuomotor" to eliminate process-mining drift.
2. **Add explicit threads for the missing pillars** — run separate searches on (a) equivariant / SE(3) manipulation and (b) diffusion / flow-matching policy with sim-to-real, which the current query misses entirely.

```json
[
  "object-centric robot manipulation policy",
  "object-centric visuomotor policy sim-to-real",
  "SE(3) equivariant manipulation policy",
  "equivariant neural network robot grasping",
  "diffusion policy sim-to-real manipulation",
  "flow matching action head imitation learning manipulation",
  "vision-language-action model tabletop manipulation benchmark",
  "LIBERO ManiSkill benchmark generalization robot learning"
]
```
```
