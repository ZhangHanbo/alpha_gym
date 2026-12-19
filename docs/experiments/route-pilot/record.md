# Learning a route from public RGB · development record

**Decision.** Keep direct and staged pickup as executable alternatives. Keep the learned selector as an imitation baseline. The hand-written teacher reproduced every full-feature decision, so these results do not establish a benefit of learning over a geometric rule. The larger unresolved question is whether decision-level demonstrations improve on an equal-budget native-action policy. Keep [E1](../engine-v1/analysis.md) on hold.

[Prespecified study](spec.md) · [Factorial follow-up](controls.md) · [New-family test](replication.md) · [Reproduction](reproduce.md) · [Artifact digests](pins.json)

## Population and supervision

The assignment used one instruction, moving the largest block to the left target. A left pickup can use one arm. A right pickup can stage at the midline and re-localize for the second arm. The [route adapter](../../../alpha_gym/data_engine/harness/adapters/franka_route.py) makes the route an explicit first decision. It does not relabel children of a historical script. Every program uses the same IK, feedback and native safety supervisor. This is a development interface separate from the benchmark registry.

The four training families used apex and diagonal arrangements. The two development families used left and right corners. Each family contained eight parent seeds with a base, same-colour largest-object swap and irrelevant-colour sham. All 144 native resets passed. The closest settled training and development layouts were 80.72 mm apart. The closest previous reference was 81.39 mm away. The [geometry screen](../../../alpha_gym/data_engine/cases/route_cohort.py) checked 8,640 cross-family pairs and 28,224 comparisons with prior templates, comprising 150 historical settled resets and 46 nominal development layouts, including conservative extra variants. Positions alone cannot certify visual or task independence. Within-family samples deliberately share a template.

All 96 training frames yielded a public label. The teacher selected direct 59 times and staging 37 times although the true side was balanced. It got both source and route right in 82/96 cases, including 47/48 left and 35/48 right. No ground-truth relabeling or success filtering was applied. The learner ranks detected candidates, then scores two routes at the selected candidate. The detector and the order of candidates are shared. The order-only control still needs a detector at execution. The no-size control can retain indirect clues through perspective correction, occlusion, detection count and ordering.

Each of 15 fits used 96 samples, 820 detections, 45 parameters, 200 full-batch updates, 19,200 sample visits and 6,072,000 counted dense multiply-accumulates. This excludes rendering, detection, scalar operations and native control. All five seeds produced the same vector of 48 choices within each arm. Only the prespecified seed 17 was executed. Equal training budgets do not imply equal rollout time or equal total cost.

## E0.6 · Decision accuracy and physical completion

| Policy | Both base and swap correct / 16 | Correct source and route / 48 | Completed / 48 | Both base and swap completed / 16 | Commands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Public RGB with size and rank | 9 | 39 | 36 | 8 | 9,837 |
| Size and rank masked | 0 | 10 | 10 | 0 | 4,349 |
| Candidate order only | 0 | 10 | 10 | 0 | 4,349 |
| Hand-written teacher | 9 | 39 | 36 | 8 | 9,837 |

The primary paired decision rates on the two families were 4/8 and 5/8 with full features. Both controls scored 0/8 in each family. In 26 slots the full model completed a task that the no-size model failed. The reverse never occurred. All 48 full-model decisions and native journals equalled the teacher's. The two controls also agreed on all 48 decisions and journals. Do not treat the four policies as independent evidence. The two families, 16 parent scenes, 48 variants and five training seeds are different units of analysis.

Of 12 full-model failures, nine began with a wrong right-side target choice and three had a correct first pick followed by a tracking stop. The original batch recorded 28,372 native commands in 192 scheduled rollouts with zero execution errors or recorded safety stops. Four repeated rollouts covered one specified parent condition across all arms. [Per-seed results](summary.json) contain the full denominators. Missing-outcome bounds in these files are arithmetic limits, not uncertainty intervals.

## E0.7 · What changes when the target stays fixed?

| Native rendering | Route policy | Correct first choice / 48 | Completed / 48 | Refused before motion |
| --- | --- | ---: | ---: | ---: |
| Shadows on | Learned | 39 | 36 | 0 |
| Shadows on | Direct only | 24 | 24 | 15 |
| Shadows off | Learned | 48 | 44 | 0 |
| Shadows off | Direct only | 24 | 24 | 24 |

All 96 source-and-destination comparisons were identical across the route intervention. With shadows enabled the learned policy won 12 pairs, lost none and tied 36. All 12 gains came from the right side. With shadows off it won 20 and lost none. The contrast tests access to a staged route against direct-only execution. It cannot distinguish the learned selector from the teacher's side rule.

Turning off shadows repaired nine initial choices. Nine native failures became successes, one success became a failure, and three failed in both conditions. The camera intervention changes every observation in the episode. A first-frame explanation alone cannot establish the reason for a later outcome. These results motivated a separate public-only correction under native rendering.

The first implementation's second reset failed exact state checks in 160/192 slots. The entire batch, including 32 observed slots, is retained separately and excluded. [The correction](controls.md) was fixed before a full replacement run. The accepted 192 slots include 48 exact repeats of the original full model and 31,438 native commands. All 48 repeats matched the original journals and verdicts. No execution errors or reported safety stops occurred in that replacement. [Factorial results](factorial.json) include paired wins, losses and family counts.

## Interpretation and limits

This evidence covers one rendering installation, one task, simulated contacts and a small number of intentionally designed families. The teacher and learner share a detector and an action library. The runs test data usability, callable alternatives and failure mechanisms. They do not establish general tool learning, a statistical population effect, unseen-goal transfer or real robot safety. All scenes observed here are permanently development exposures. Full native traces, assignments and model weights stay in the local private run directory. The scoring protocol requires separate custody and independent implementation checks before use in a formal study.

## E0.8 and verification

The [new-family study](replication.md) retained native shadows and changed only the live RGB preprocessing. The first-choice count improved from 37 to 48 and completion from 34 to 43 in 48 matched conditions. Keep the two raw safety terminations and five residual calibrated tracking failures in the evidence record. No benchmark-wide default changed.

The complete unit suite with the Franka pilot enabled passed 728 tests on this host. Ruff lint and format checks passed on the 23 Python changes, and mypy with `--follow-imports=silent` passed on 16 production and diagnostic modules. All 15 original artifact digests were verified. After extracting the shared execution loop, the four first-parent base repeats also matched their original decisions, traces and verdicts. This is an engineering regression check on the same installation.
