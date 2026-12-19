# Reproduce the matched route experiments

Use a fresh private output directory, CPU Python 3.11.15, PyBullet 3.2.7, NumPy 1.26.4 and SciPy 1.17.1. Install the engine and PyBullet extras. Start at the repository root. This script uses local processes and never dispatches hardware commands. All normal study stages refuse existing output directories or artifacts.

For the original E0.6 and E0.7 byte pins, use revision `cf4b544`. The E0.8 revision extracts the common drive loop into a function. This changes the E0.6 execution source identity and downstream pins. The original training inventory and checkpoint digest remain the same. A complete fresh run can use the latest revision throughout with its own emitted pins. Do not bypass a mismatch within one run. The original controlled double-reset failure is documented in [controls](controls.md) and preserved locally. The supported runner only uses the corrected single-reset approach.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=.venv/bin/python
RUN=$(mktemp -d)
STUDY="$RUN/routes"
for i in 0 1 2; do
  "$PY" -m alpha_gym.data_engine audit-resets --task "$i" --production-count 22 --output "$RUN/census/$i"
done
route_stage() { "$PY" -m alpha_gym.data_engine.evaluation.route_pilot "$1" "$STUDY" "${@:2}"; }
PLAN=$(route_stage plan --census "$RUN/census")
CAPTURE=$(route_stage acquire --census "$RUN/census" --expected-digest "$PLAN" --workers 10)
FIT=$(route_stage fit --expected-digest "$CAPTURE")
CHOICES=$(route_stage predict --expected-digest "$FIT")
TRIALS=$(route_stage execute --expected-digest "$CHOICES" --workers 12)
REPEATS=$(route_stage replay --expected-digest "$TRIALS" --workers 4)
REPORT=$(route_stage report --expected-digest "$REPEATS")
CONTROL=$("$PY" -m alpha_gym.data_engine.evaluation.route_controls "$STUDY" --expected-digest "$REPORT" --workers 12)
"$PY" -m alpha_gym.data_engine.evaluation.route_evidence "$STUDY" --expected-digest "$CONTROL"
```

The following independent extension uses the original frozen training bundle only. Use the E0.8 revision or later for these commands. The earlier population remains exposed. The new families use normal renderer shadows in both cells.

```bash
replicate_routes() { "$PY" -m alpha_gym.data_engine.evaluation.route_replication "$1" "$STUDY" "${@:2}"; }
FRESH=$(replicate_routes prepare --expected-digest "$FIT" --census "$RUN/census" --workers 10)
ROLLOUTS=$(replicate_routes execute --expected-digest "$FRESH" --workers 12)
SUMMARY=$("$PY" -m alpha_gym.data_engine.evaluation.route_replication_report "$STUDY" --expected-digest "$ROLLOUTS")
"$PY" -m tools.data_gen.audit_route_replay "$STUDY" --expected-digest "$SUMMARY" --workers 12
ALPHA_GYM_FRANKA_PILOT=1 "$PY" -m pytest -q tests/unit
```

The full local run is at `.git/route-pilot/` and the original census is at `.git/engine-review/census/` in the experiment checkout only. Neither is distributed by Git. Public summaries contain aggregate measurements and source identities. [Pins](pins.json) are computed over canonical JSON via `alpha_gym.data_engine.util.digest`, including the compact and pretty-printed forms. Trace files have separate byte digests. Archive each original digest with a custodian at creation time for an independent study. The script passes them locally for replication convenience. These checks detect changes relative to the expected artifact. They cannot verify an omitted prior exposure or independently certify a forged result.
