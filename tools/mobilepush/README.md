# MobilePush Isaac environment setup

Use native Linux x86-64 with glibc 2.35 or newer, `uv` 0.12.9 or newer, Git, and the system libraries for the pinned OpenCV wheel such as `libgl1` and `libglib2.0-0` on Ubuntu. Running Isaac also requires an NVIDIA GPU with working Vulkan, an accepted Isaac license, the BEHAVIOR assets and key, the Autolife checkout, and the original MobilePush v1 archive.

From the Alpha Gym checkout, install into a fresh prefix.

```bash
bash tools/mobilepush/install.sh --profile shared --prefix "$HOME/.conda/envs/alpha-gym-mobilepush"
```

The script creates a Python 3.11.15 virtual environment at the prefix. The default `service` profile contains BEHAVIOR, Isaac, and the Alpha Gym MobilePush service. The `shared` profile adds ManiSkill 3.0.1 and runs a render-free Panda reset and step on PhysX CPU. Both profiles install Alpha Gym with the `isaac-integration` extra. Run each simulator in its own process when using the shared prefix.

The locks include the source commits for BEHAVIOR-1K v3.9.0 and the compatible LeRobot dataset package. The installer checks the intentional websockets, packaging, Pillow, and OpenCV metadata exceptions. Within the new prefix it quarantines the Kit-bundled copies that can shadow the pinned websockets and packaging packages. [BEHAVIOR setup script](https://github.com/StanfordVL/BEHAVIOR-1K/blob/v3.9.0/setup.sh)

`--dry-run` prints the commands without creating a prefix. On a licensed GPU host add `--check-kit` to test the effective Python imports after Kit starts. The same check can be run after installation.

```bash
prefix="$HOME/.conda/envs/alpha-gym-mobilepush"
"$prefix/bin/python" -I tools/mobilepush/verify_environment.py --profile shared --kit
"$prefix/bin/python" -I tools/mobilepush/verify_environment.py --profile shared --maniskill gpu
```

Run the GPU checks separately. The Kit check tests runtime imports and the ManiSkill check tests native physics. MobilePush scene and motion acceptance uses the `alpha-gym-isaac-mobile-push` RemoteSim service and the configured benchmark assets.

## Refresh the dependency locks

Run from the Alpha Gym checkout. The service resolution uses the shared lock to preserve common dependency versions.

```bash
cd tools/mobilepush
options=(--overrides overrides.txt --excludes excludes.txt --build-constraints build-constraints.txt
         --python-version 3.11.15 --python-platform x86_64-manylinux_2_35
         --index https://pypi.nvidia.com --torch-backend cu128 --no-annotate --no-header)
uv --no-config --system-certs pip compile shared.in "${options[@]}" --output-file shared.lock
uv --no-config --system-certs pip compile service.in "${options[@]}" --constraints shared.lock --output-file service.lock
```
