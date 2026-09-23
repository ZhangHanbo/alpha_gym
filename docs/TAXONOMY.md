# Task taxonomy

The `TaskSpec` taxonomy schema is unchanged. Classification vocabulary is
independent of which environment implementations are currently installed.

| Registered task | Direction | Tier | Embodiment | Backend |
|---|---|---|---|---|
| `object_centric.causal_dual_franka_v1` | object_centric | composed | dual_franka | pybullet |
| `long_horizon.causal_dual_flexiv_t08_v1` | long_horizon | long_horizon | dual_flexiv_umi3 | pybullet |

Both are fixed-base, bimanual, implemented tasks. Composition programs use
the dual-Franka runtime through their dedicated generator and validator.
There are no shipped spec_only or smoke_placeholder task registrations.

The existing enums (`direction`, `tier`, `contact_richness`, `prehensile`,
`language_conditioned`, `mobile_base`, `bimanual`, `generalization_axes`) remain
available for schema compatibility. An enum value is not a claim that a
corresponding task or robot is supported.

Example filtering:

```bash
alpha-gym-eval --filter 'bimanual=bimanual,embodiment_name=dual_franka' --episodes 1
```
