# Data integrity checks · 2026-12-20

Base revision `f3fe77f` with the changes in this record's commit. Local Linux x86-64, Python 3.11, CPU PyBullet. No learner fitting, paid inference or robot hardware. This record addresses Q0 only.

## Reproduction

From the repository root with the engine and PyBullet dependencies installed, use a new temporary directory.

```sh
RUN=$(mktemp -d)
for task in 0 1 2; do
  .venv/bin/python -m alpha_gym.data_engine audit-resets --task "$task" --output "$RUN/$task"
done
.venv/bin/python -m alpha_gym.data_engine audit-resets --task 0 --output "$RUN/repeat"
.venv/bin/python -m pytest -q tests/unit
ALPHA_GYM_FRANKA_PILOT=1 .venv/bin/python -m pytest -q tests/unit/test_data_engine_franka.py
```

Each inventory used 24 resets without executing a policy. Private files are regenerable in the specified output directories. Keep them outside public releases.

| Task | SHA-256 of case-to-fingerprint mapping |
| --- | --- |
| 0, both runs | `9db3ca78353a504207e16042b4f65957074388cfc43db40234354dab1fd76b04` |
| 1 | `486f75c4bd57762a7080fe5fe31a0a0f58e8a0a2fcab74f19f1cbfd84fc1d34c` |
| 2 | `12e530532d504dfea64d786027063488d5af25b4aa90aad8e81a112d4be45240` |

Combined inventory from tasks 0–2 contained 72 unique fingerprints for 72 assigned rows. Digest `9c0f1fe2c47e911fa517635820493fff3a0323c8703ecfbe8705f4b908034396`. The Franka fingerprint uses sorted object XY coordinates rounded to four decimals. This test cannot establish visual diversity, absence of near-duplicates, independence across parent tasks or stability across machines.

## Regression evidence

- Unit suite after compatibility repair passed 620 tests with 8 opt-in skips. Separate Franka run passed all 13 including those 8 native cases. Do not double count the 5 shared tests.
- An intermediate verifier rejected legacy receipts with omitted observation references. Eleven dashboard tests and one replay test failed in the process that had loaded the old verifier. Accepting the end step as the implicit reference restored compatibility. A new process passed all 43 tests in the dashboard catalog, replay and core engine modules. Explicit inconsistent references remain invalid.
- Tests use synthetic episodes for export and lineage checks. A real frozen training release still needs independent replay and learning evaluation. The 8 LIBERO and 8 RoboCasa native integration cases require their separate runtimes and remain unvalidated.
