"""Per-simulator SceneSpec interpreters.

Each interpreter turns a `SceneSpec` into a live simulation scene and
returns NAMED handles the middleware state API reads. Import them lazily —
each pulls in its simulator's heavy stack:

- `alpha_gym.scenes.interpreters.maniskill` — registers `AlphaGymScene-v1`.
- `alpha_gym.scenes.interpreters.pybullet` — direct PyBullet construction.
- `alpha_gym.scenes.interpreters.isaaclab` — Isaac Lab cfg assembly
  (translation layer testable without Isaac; assembly gated).
"""
