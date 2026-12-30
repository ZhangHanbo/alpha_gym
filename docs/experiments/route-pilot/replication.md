# E0.8 · Correct the image under normal shadows

Written after E0.7 and before rendering the two new families. The existing locator keeps pixels above 96% of each connected component's maximum intensity. A shadow across half a top face can therefore reduce its inferred area. In the original 96 public training frames each saturated channel had a bright dominant colour and a second common, slightly darker colour with nearly the same chromaticity.

## Fixed design

1. Calibrate on the same 96 public training images only. For each dominant channel, find the most frequent saturated RGB triple and the most frequent darker triple within 85–94% of its peak, with at most 0.02 maximum normalized-channel deviation. Require at least 1% relative frequency. Map just the darker mode to its bright counterpart. All other pixels stay unchanged. No pose, lighting metadata, segmentation, depth, simulator identifier or true object size enters correction. This is an intentionally narrow TinyRenderer diagnostic.
2. Use unchanged seed-17 RGB weights, both executable routes and the same motion controller. Compare raw versus calibrated RGB for **every** overhead read, with native shadows enabled in both arms. Each cell starts from a fresh simulator. Apply no change to the original task or controller defaults.
3. Freeze the two new layout families `offset_spine` and `upper_shelf` in that order. For i in 0–1 and j in 0–7 use seed 20266000 + 16(8i + j) + 8(j mod 2) + i. Keep base, swap and sham. First check all 48 proposed and settled scenes against the exposure inventory, including all six earlier families. Require >50 mm unordered separation across families. Freeze state, proprioception and native images before prediction. Do not replace examples or adjust calibration after scoring.
4. Compare 48 paired first-pick outcomes and native completions, wins and reversals, both sides correct per parent, per-family results and all safety events. Report 16 parents and two families. The first endpoint is the paired difference in joint source and route correctness. The second is native completion. Include failures and errors. A result is provisional on any missing slot or source mismatch. These are further single-site development data, with no claim about transfer across renderers, tasks or cameras. An exact palette correction may fail under different lighting or compression.

## Measured results

The nearest settled historical comparison was 78.52 mm away. The minimum across the two new families was 98.35 mm. The 48 conditions comprise 16 parents nested in two layout families. No scene or label was replaced. All 96 rollouts had a matching physical reset and a complete journal. The three colour mappings were inferred from the previous 96 public training images. The [frozen weights](pins.json) did not change.

| Outcome | Native RGB | Calibrated RGB |
| --- | ---: | ---: |
| Joint source and route correct | 37/48 | 48/48 |
| Both assignments correct on a parent | 10/16 | 16/16 |
| Native completion | 34/48 | 43/48 |
| Both assignments completed on a parent | 9/16 | 12/16 |
| Offset spine completion | 14/24 | 19/24 |
| Upper shelf completion | 20/24 | 24/24 |
| Native safety terminations | 2/48 | 0/48 |

There were 11 first-choice improvements and no reversals. There were nine completion improvements, 34 completions under both views, five failures under both views and no reversals. The decision benefit was confined to the right-hand target. Calibrated RGB solved all first choices, yet five motions still failed. Two of those failures come from the same parent under base and sham. The [machine-readable comparison](replication.json) includes per-family counts and the fitted palette.

## Native replay and safety

A separate [replay process](../../../tools/data_gen/audit_route_replay.py) applied the 21,994 recorded joint commands in 96 fresh worlds without the planner. All rolls matched at every recorded transition, including proprioception, completion, safety and failure flags. The camera checks covered the 129 logged controller reads, plus initial native frames at reset. These are sparse control observations on one installation. They do not represent three cameras at every step.

The two native RGB safety terminations happened on upper-shelf parents 3 and 7 in the base condition. The left finger contacted the wrong object. Maximum measured penetrations were 33.14 and 14.08 micrometres against a 10 micrometre simulator tolerance for forbidden contact. The events span four and one physics substeps respectively. Keep them as failures. Penetration in a contact solver does not establish physical impact severity. There was no robot actuation.

All five calibrated failures were tracking stops on offset spine. Four final commands were rejected for object clearance, with executed scale zero. One descent crossed the tracking threshold with full command scale and no recorded rejection. The terminal command errors were 0.118–0.132 radians for the five cases. Rejecting every trajectory with any supervisor intervention would discard 36 successful calibrated runs and 26 successful raw runs. A preventive command rejection and an actual forbidden-contact termination must remain separate labels. See the [event audit](replay.json).

**Decision.** Keep the public correction opt-in. Exact palette matches can break under compression, noise or a different rendering backend. Validate on new lighting, sensor and task families before expanding deployment. Test a clearance-aware replan against the unchanged controller and sham pauses under the same supervisor. No change to collision tolerances or benchmark scores is justified.
