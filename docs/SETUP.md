# SETUP

## Conda environments

alpha_gym uses two conda envs because alpha_review needs Python 3.12 and
ManiSkill needs Python 3.10 (and they don't compose cleanly).

| Env | Python | Purpose | Required packages |
|---|---|---|---|
| `alpha_research` | 3.12 | running alpha_review surveys | llmutils + mediatoolkits + alpha_review (all editable) |
| `maniskill` | 3.10 | alpha_gym sim + tests | mani_skill 3.x + alpha_gym editable + pytest |

```bash
# alpha_research env (already exists in user's setup)
conda activate alpha_research
pip install -e /home/zhb/projects/llmutils
pip install -e /home/zhb/projects/mediatoolkits
pip install -e /home/zhb/projects/alpha_review

# maniskill env
conda activate maniskill
PYTHONPATH= pip install -e ".[dev,pybullet]"
```

## PYTHONPATH gotcha

The user's shell exports
```
PYTHONPATH=/home/zhb/anaconda3/envs/arobot/lib/python3.8/site-packages:...
```
which leaks Python 3.8 site-packages into every other env. Always prefix
alpha_gym commands with `PYTHONPATH=` to mask it:

```bash
PYTHONPATH= pytest -q tests/
PYTHONPATH= python -m alpha_gym.benchmarks.evaluation.runner --episodes 5
PYTHONPATH= python -m alpha_gym.baselines.train_bc --dataset /tmp/demos --epochs 1
```

## Isaac Lab

Not installed by default. Tests using the IsaacLab backend gate on
`pytest.importorskip("isaaclab")`. Install per NVIDIA's docs at
https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/.

## Submodules

```bash
git submodule update --init --recursive
```

Submodules under `third_party/` (~400 MB total clone):
- ManiSkill (Apache-2.0)
- LEAP_Hand_Sim (MIT)
- LIBERO (MIT)
- RoboCasa (MIT)
- stretch_mujoco (Apache-2.0)

PartNet-Mobility, DexGraspNet 2.0, GAPartNet, HomeRobot are recorded in
`docs/REPO_INTEGRATION.md` and added on demand at the start of their M4
task suites.

## CUDA / GPU

ManiSkill 3 prefers a CUDA device. The eval matrix and any task with
`obs_mode="rgb+depth+state"` will fail on a CUDA-less box with
`RuntimeError: failed to find device "cuda"`. Workarounds:

1. Pass `device="cpu"` to `ManiSkillBackend(...)` — works for some envs but
   not those that hard-require CUDA renderers.
2. Use `obs_mode="state"` to avoid the renderer entirely.
3. Run on a CUDA-enabled machine (or WSL2 with NVIDIA-CUDA passthrough).

## Asset downloads

ManiSkill prompts interactively to download missing asset bundles
(YCB, RoboCasa kitchens, PartNet-Mobility). For non-interactive runs
either pre-download via `python -m mani_skill.utils.download_asset <name>`
or set `MS_ASSET_DIR=/path/to/predownloaded`.
