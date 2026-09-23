# External code and asset dependencies

Only the following simulator/task implementations are maintained:

- Dual Franka: PyBullet 3.2.7, Panda assets from `pybullet_data`, local
  contact-based controller, safety supervisor and composition workflow.
- Dual Flexiv R1/UMI3: PyBullet 3.2.7, packaged frozen LOD model, local T08
  execution pipeline, optional MPlib/OMPL and PDDLStream/Fast Downward.

`third_party/pddlstream` is the only retained third-party source checkout.
Its exact revisions, license metadata and required isolation patch are in
`benchmarks/causal_dual_flexiv_tabletop_rearrangement/pddl/pddlstream.lock.json`.
The solver executes in a subprocess and requires a Fast Downward release
build. See [setup](SETUP.md).

Robot/material provenance is in `alpha_gym/assets/provenance.yaml` and the
Flexiv model's `manifest.json`. T08 scanned-object provenance and fallback
behavior are in its `assets.py` module.

Previous simulator integrations, placeholder task suites, dataset ingest
adapters and unimplemented hardware drivers have been removed. Historical
surveys, benchmark plans, collected datasets and review reports remain
historical artifacts; their support matrices are not the active registry.
