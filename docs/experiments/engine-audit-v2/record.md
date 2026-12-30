# Data engine audit · 2026-12-20

**Decision** — keep the verified paired artifact for within-layout feasibility. Do not run the scene-shift learner pilot on it. Both geometric overlap and deterministic instruction labels invalidate that interpretation. No research-test policy, paid model endpoint, managed worker or physical robot was used.

[Planned checks](spec.md) · [Production protocol](feasibility.md) · [Decision boundaries](boundaries.md) · [Shifted layouts](shift.md) · [Physical simulation](dynamics.md) · [Machine-readable measurements](evidence.json)

## Measured results

| Stage | Denominator | Result and scope |
| --- | ---: | --- |
| Franka census | 3 tasks × 50 ordinals | 150 unique exact fingerprints. Of 7,704 cross-role pairs, 130 were within 1 cm, 7,638 within 2 cm and all within 5 cm. |
| Production versus research | 66 × 12 pairs | 791 of 792 were within 2 cm. The matching ignores object identity, colour, size, orientation and which object is requested. These are similar centre layouts, not proof of duplicate images or identical tasks. |
| Task 0, one RGB candidate | 4 screening + 16 validation | 3 and 10 native successes respectively. Reconstructing every raw branch reproduced the winner, 3,962 steps, 100 calls and zero provider calls. This is teacher selection evidence. |
| Locked production | 4 scheduled, 4 observed | Ordinals 28 and 29 succeeded after 177 and 159 actions. Ordinals 30 and 31 returned grasp loss after 83 and 86. Two successes, 505 attempted steps, 336 retained actions and two identical root decisions. |
| Independent local replay | All 4 attempts, 509 observations | 505 action transitions, exact world digests, both success and failure verdicts and 1,527 camera images matched. Maximum measured numeric discrepancy was zero. This is same-runtime correspondence. |
| Public-view utility | 1 trajectory fit, 1 evaluated | Normalized MAE was 0.2335 for nearest neighbour, 0.2568 for training mean and 0.1188 for oracle time. Nine of eighteen action dimensions were constant in training. [Metric and units](utility.md). |
| Matched pilot | 4 paired resets, 8 diagnostic attempts | Same actions in each pair. The argument targets varied across four first motion plans. The tool names remained predictable from ordinal. See [boundary study](boundaries.md). |
| [First pickup intervention](intervention.md) | 16 development triplets | With a fixed instruction, 13 pairs selected the correct object and arm on both sides of a size swap. All 16 shams preserved the chosen object. No motion was attempted. |
| New layouts | 3 new seeds × 3 programs | Nine static witnesses at the program–scene level. Only the three diagonal combinations received a dynamics test. Two completed, one returned uncertain after 660 steps. This is development evidence. |

Including unsuccessful attempts, the measured teacher cost was 4,467 simulator actions for two retained episodes, or 2,233.5 per retained episode. This excludes verification replays, diagnostic pilots and reset creation. The run did not meter CPU seconds, human labour or training FLOPs. Do not infer equal total costs. No learning effect, statistical significance, new-family transfer, multi-site reproducibility or physical safety claim follows.

An independent [sensor substitution test](../../../tests/unit/test_data_engine_sensor_boundary.py) held actual Franka pilot RGB and proprioception fixed while replacing hidden goal, segmentation, depth and extrinsics. Two spawned public interpreters produced identical event logs through the first requested action. No command was dispatched. This covers one reset and the IPC input projection. File access, later decisions and other adapters require separate tests.

## Reproduction

Run from the repository root with Python 3.11 and the engine and PyBullet extras. Use a fresh output directory and the same installed code throughout. The shell below passes printed digests between stages for a local replication. In a study, archive each pin separately with the evaluator *at creation time*. Recomputing an expected pin from a mutable input at verification time defeats the check.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN=$(mktemp -d)
PY=.venv/bin/python
engine() { "$PY" -m alpha_gym.data_engine "$@"; }
extract_pin() { "$PY" -c 'import json,sys; print(json.load(sys.stdin)[sys.argv[1]])' "$1"; }
for i in 0 1 2; do
  engine audit-resets --task "$i" --production-count 22 --output "$RUN/census/$i"
done
ALL=$(engine cohort "$RUN/census" --tasks 0 1 2 --production-count 22 \
  --output "$RUN/complete.json" | extract_pin digest)
engine search --task 0 --profile benchmark_rgb --branches 1 --workers 4 --output "$RUN/search"
LOCK=$(engine cohort "$RUN/census/0" --tasks 0 --production-count 22 --collect-count 4 \
  --ancestor "$RUN/complete.json" "$ALL" --freezes "$RUN/search/frozen.json" \
  --output "$RUN/private-cohort.json" | extract_pin digest)
engine collect --task 0 --role production --profile benchmark_rgb --workers 4 \
  --frozen "$RUN/search/frozen.json" --cohort "$RUN/private-cohort.json" \
  --expected-digest "$LOCK" --output "$RUN/production"
mkdir "$RUN/replays-rgb"
for episode in "$RUN"/production/episodes/*; do
  engine replay-audit "$episode" --check-rgb --output "$RUN/replays-rgb/${episode##*/}.json"
done
RELEASE=$(engine bundle "$RUN/production" --cohort "$RUN/private-cohort.json" \
  --expected-digest "$LOCK" --within-layout --replays "$RUN"/replays-rgb/*.json \
  --output "$RUN/verified-release" | extract_pin release_digest)
engine verify-bundle --release "$RUN/verified-release/learner" --expected-digest "$RELEASE"
engine utility --release "$RUN/verified-release/learner" --expected-digest "$RELEASE" \
  --output "$RUN/verified-utility.json"
"$PY" -m pytest -q tests/unit
ALPHA_GYM_FRANKA_PILOT=1 "$PY" -m pytest -q tests/unit/test_data_engine_franka.py
```

The census was collected with the equivalent Python function `reset_inventory(..., production_count=22)`. Four camera audits used concurrent independent local processes. The baseline condition uses the default geometric teacher. The first state-only bundle and the original unsuccessful layout proposal are superseded diagnostics. The stricter paired release requires full RGB audit and all trials. Legacy pilot fixtures missing layout fingerprints retain compatibility only outside frozen phases. See [replay notes](replay.md).

## Regression checks

On the recorded host the default unit suite passed 681 tests and skipped eight after the matched intervention study. A separate run with `ALPHA_GYM_FRANKA_PILOT=1` passed all 13 tests in the Franka module, including the eight skipped by default. These runs overlap. Ruff lint and format checks passed on the 30 changed Python files. Mypy with `--follow-imports=silent` passed on the 20 changed production and diagnostic modules.

## Provenance and boundaries

Base revision `f72d58f` with this audit's code. Linux x86-64 CPU, Python 3.11.15, PyBullet 3.2.7, NumPy 1.26.4 and SciPy 1.17.1. Full raw artifacts are local under `.git/engine-review/` in this checkout only. The learner directory is `verified-release/learner/`. Its sibling `private.json`, search directories, reset audits, diagnoses and replay reports stay private. For long-term archival, move private material to an approved restricted repository with independent custody and asset-license review before redistribution. No external publication was made.

Census `4bf0e52ee6fe793487e6af086e4c4eb8b8d28e2a5c3c09ac6103fc7de93060c7`. Frozen program `011f44ceeebf79151d5e7b32c51e990a0305f63bfebcb26f523f41c2324151e8`. Production cohort `310c242d7bf3429db51cc03b5bbc879828138a6fb1e93d2f52b792c8605134c6`. Verified paired release `b3939b372cd7abeec3e3c50dda93b7d69de3c4ee2fd1a043f4495ab9ef6292bf`. Raw timestamps change new episode seals. Compare assignments, coverage, actions and native verdicts separately across runs.

The local environment lacks LIBERO, RoboCasa and OmniGibson. Their simulator-specific dynamics and distribution shift remain untested. The [open list](../../todo.md) keeps research custody, unexposed layout families, equal-budget learning, hardware constraints and reproduction by another team separate from the completed software work.
