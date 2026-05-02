# SCOPE/validate_scope (#3)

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
- SPOT: SE(3) Pose Trajectory Diffusion for Object-Centric Manipulation (2024): We introduce SPOT, an object-centric imitation learning framework. The key idea is to capture each task by an object-centric representation, specifically the SE(3) object pose trajectory relative to t
- Language-Guided Object-Centric Diffusion Policy for Collision-Aware Robotic Manipulation (2024): 
- Benchmarking Object-Centric Manipulation Using a Simulated Environment (2020): 
- Object-Centric Dexterous Manipulation from Human Motion Data (2024): Manipulating objects to achieve desired goal states is a basic but important skill for dexterous manipulation. Human hand motions demonstrate proficient manipulation capability, providing valuable dat
- A Survey of Embodied Learning for Object-centric Robotic Manipulation (2024): Embodied learning for object-centric robotic manipulation is a rapidly developing and challenging area in embodied AI. It is crucial for advancing next-generation intelligent robots and has garnered s
- Object-Centric Instruction Augmentation for Robotic Manipulation (2024): Humans interpret scenes by recognizing both the identities and positions of objects in their observations. For a robot to perform tasks such as "pick and place", understanding both what the objects ar
- Learning Global Object-Centric Representations via Disentangled Slot Attention (2024): Humans can discern scene-independent features of objects across various environments, allowing them to swiftly identify objects amidst changing factors such as lighting, perspective, size, and positio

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
**B) NARROW**

The pilot results are largely relevant but reveal two problems:

1. **Object-centric thread is over-represented and drifts out of scope.** Results include dexterous manipulation (SimToolReal, Object-Centric Dexterous), long-horizon compositional policies (LiLo-VLA), and articulated-object work — none of which target parallel-gripper tabletop manipulation specifically. The term "object-centric" is pulling in papers the scope doesn't need.

2. **Three major sub-threads are entirely absent.** SE(3)-equivariant models, flow-matching action heads, and VLA papers (π0, OpenVLA, RoboFlamingo, etc.) don't appear at all, and neither do the named benchmarks (LIBERO, ManiSkill3, RoboCasa). The research question names them prominently, but the pilot can't surface them — likely because the query vocabulary is anchored on "object-centric."

**Suggested restrictions:**
- Drop VLAs as a top-level thread unless the VLA explicitly uses object-centric or 3D-structured representations (not all VLA literature belongs here — it's its own large body of work).
- Gate sim-to-real inclusion on papers reporting physical robot experiments, not just sim results, to keep the transfer claim falsifiable.

These cuts sharpen the contribution and make the remaining threads (equivariant/SE(3), diffusion/flow-matching, 3D object representations, sim-to-real for tabletop) coherent enough to survey in depth.

```json
["SE(3)-equivariant robot manipulation", "equivariant diffusion policy manipulation", "flow matching robot action", "sim-to-real parallel gripper tabletop", "LIBERO benchmark imitation learning", "ManiSkill3 benchmark", "RoboCasa benchmark robot learning", "point cloud visuomotor policy sim-to-real", "object-centric 3D representation sim-to-real transfer"]
```
```
