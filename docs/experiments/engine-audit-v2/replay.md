# E0.2 D · Fresh-process replay on Dual Franka

On 2026-12-20 a single diagnostic collection of pilot case `00-000` terminated successfully after 175 native actions. A second Python process reset the environment and replayed all 175 recorded actions without the planner, tools or dashboard. Reset metadata, 176 private physical-state digests, effects, instructions, measured proprioception, clocks and final verdict agreed. Maximum absolute numeric discrepancy was 0 with a tolerance of 0.0001. Private world digests require exact equality. The replay checks recorded RGB integrity through the seal. It does not compare rerendered pixels.

Local Linux x86-64 CPU, Python 3.11.15, PyBullet 3.2.7 and NumPy 1.26.4. Base `f72d58f` plus the accompanying replay changes. Source SHA-256 for [replay.py](../../../alpha_gym/data_engine/evaluation/replay.py) was `105f01868dd7a3bec74c5fca3586f25859b67e1ba0a1b2e6229b7c391d9b01fa`. The recorded episode seal was `ab6b715553954b252528ed64ef4e7face3dc2d94571c6d402a9d319c99769a61`. New collections record fresh timestamps. The original private run lives under `.git/engine-review/replay/` in this checkout, including `pilot/`, `collect.log`, `native.json` and `combined.log`.

## Reproduce in a new directory

```sh
RUN=$(mktemp -d)
.venv/bin/python -m alpha_gym.data_engine collect --task 0 --role pilot --shard 0/4 \
  --profile benchmark_rgb --diagnostic --output "$RUN/pilot"
.venv/bin/python - "$RUN" <<'PY'
import sys
from pathlib import Path
from alpha_gym.data_engine.evaluation.replay import replay_audit
from alpha_gym.data_engine.util import write
root = Path(sys.argv[1])
report = replay_audit(root / "pilot/episodes/00-000")
write(root / "native.json", report)
print(report)
raise SystemExit(int(not report["matched"]))
PY
.venv/bin/python -m pytest -q tests/unit/test_data_engine_native_replay.py tests/unit/test_data_replay.py
```

The first regression run exposed an incompatible verifier requirement for old pilot traces without a layout fingerprint. After the compatibility repair all seven checks passed, including a reproducible two-step unsuccessful episode, a resealed private-state discrepancy, and refusal to act on a mismatched reset. Treat an error or mismatch as grounds for quarantine. Inspect the first divergent observation step and its preceding action. A matched failure remains a failure.

This is one diagnostic trajectory on a single runtime, without frozen collection or learned policy. No success rate, hardware transfer, cross-machine determinism or publication readiness follows. The next audit should preselect both successes and failures from each frozen adapter, record all missing and unsupported cases and repeat on a second installation.

## Optional exact RGB replay

The original 175-action record above used the default physics audit. For a separate sensor check, call `replay_audit(episode, check_rgb=True)`. Every policy camera is rendered again at reset and after every action, including the terminal observation. Each array must have identical shape, dtype and pixel values. The report stores `rgb_comparison` (`exact` or `unchecked`), the number of camera images compared in `rgb_frames_checked`, and the first differing step and camera in `rgb_divergence`. A reset mismatch prevents rendering. Check `matched` and coverage before relying on the result. The numeric tolerance for proprioception does not apply to pixels. Deliberate sensor corruption in a stress trace can also cause a difference.

The four headless regression tests passed. On the two-step PyBullet fixture all nine images matched. After changing one channel of one terminal pixel on the right wrist and resealing the fixture, physics alone still passed. Exact replay identified `right_wrist_0_rgb` at step 2. This checks the local rendering path only. A renderer or driver change may alter pixels without changing physics.
