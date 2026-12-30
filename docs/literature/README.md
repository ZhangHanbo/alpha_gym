# Data engine evidence index · 2026-12-20

These sources motivate controls. The proposed Alpha Gym tests are local design decisions. No cited paper measures this engine.

| Primary source and scope inspected | Relevant evidence | Test and limitation |
| --- | --- | --- |
| [Zhao et al., ACT, PDF p. 9, ablation A](https://arxiv.org/pdf/2304.13705#page=9) | The authors vary chunk length with temporal ensembling disabled to separate the two mechanisms. | E1 must compare against chunked actions and isolate feedback frequency. Use the training duration distribution for chunk scheduling. Never use test-time future tool duration. |
| [LIBERO, abstract](https://arxiv.org/abs/2306.03310) | The benchmark studies transfer across manipulation tasks in lifelong learning. | Group Classic and Pro variants of a shared goal. Current scene holdouts cannot establish transfer to unseen goals. |
| [DROID, PDF p. 5, diversity discussion](https://arxiv.org/pdf/2403.12945#page=5) | Scene, task and camera diversity address different axes of generalization. | Freeze a matrix crossing known or novel scenes with known or novel viewpoints. Hold task, demonstrations and sensor access fixed within each comparison. Hardware evidence remains necessary. |
| [Agarwal et al., abstract](https://arxiv.org/abs/2108.13264) | Point estimates can obscure uncertainty with limited training runs. | Use matched seeds and independent parent-level sensitivity analysis. A small number of parent tasks limits population inference. |

[Follow-up methods review](data-engine-controls.md) covers the retrieved LIBERO and Agarwal methods, ACT, MimicGen, IJRR dataset guidance and a Science Robotics example. It records versioned sources, scope and controls. Verification of installed adapter predicates against the original benchmark implementations remains open before confirmation.
