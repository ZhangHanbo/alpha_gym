# E0.7 · Separate the route from the proposal

## Follow-up protocol

Designed after inspecting E0.6 on the same development data and before the following trials. No label, generator, policy or outcome is selected anew. The full model reproduced its teacher on all 48 development decisions. Both feature controls chose identical sources and routes, always direct. All nine full-model target errors affected right-side targets. An inspection of the initial images showed robot shadows on the right pad. Explicit size, position correction and visual occlusion can all affect this result.

Cross two interventions on all 48 development scenes using the existing frozen RGB model at seed 17. Use all four cells including a fresh repeat of the original condition.

| Factor | Original | Intervention |
| --- | --- | --- |
| Route | Learned direct or staged | Force the direct left tool by changing only the two route logits. Preserve the full candidate score, visible source, target pad and low-level controller. |
| Rendering | Native shadows | Turn off only the TinyRenderer shadow flag for every camera read in that rollout. Keep simulation, camera geometry, lighting and all learned weights fixed. |

Require the native reference frame and physical reset receipt from acquisition before any intervention. Compare source and goal equality across route conditions for each lighting setting. The fresh original condition must reproduce the E0.6 decision and native journal. Count any mismatch, execution error or missing cell. Keep all results provisional if a check fails. Never treat the repeat or an intervention as a new layout.

The route contrast counts paired wins and losses of learned versus forced direct on identical sources. Report both target sides separately. The lighting contrast counts paired changes in first-pick correctness and native completion with the learned route fixed as a policy. Report all safety signals, zero-step refusals and errors. A direct-only policy can fail because of reachability. This is evidence about having a second executable route, with no comparison to a fixed geometric routing rule or a native action learner. Lighting is a simulator-specific diagnostic. It cannot establish real-world robustness or supply additional independent confirmation.

## Protocol correction before the complete replacement batch

The first implementation reset the same simulator twice per slot to verify each view. Exact state checks rejected many second resets. In a separate check of the first base parent the maximum XY change was 5.55 × 10⁻¹⁷ m, with identical proprioception and RGB. A byte identity test can detect a floating-point difference this small. This one check does not characterize every failed slot. Preserve the entire attempted batch. Reject it as a whole and run the full four-cell design again, using a fresh world and a single native reset per slot. Both render checks and the rollout must use this same verified state. Keep the original tolerance and avoid outcome-dependent retries. The primary E0.6 study already used one reset per slot.
