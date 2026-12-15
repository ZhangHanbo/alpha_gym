# Managed Isaac workers

The dashboard can launch the selected Autolife or BEHAVIOR-1K case on a Windows workstation through a WSL SSH alias. In **Simulator**, **Load task** requests a session. Browsing tasks and filtering layouts use local indexes. **Reset** keeps the same worker. **Stop** releases the episode, SSH tunnel and session lock. A matching case can reuse an idle worker for five minutes.

## Host setup

Use a workstation with an installed, licensed Isaac Sim 5.1 runtime on GPU 0, the matching NVIDIA driver, and native Windows Python 3.11. Configure the license acceptance variable `OMNI_KIT_ACCEPT_EULA=YES` on the host after accepting the license. The launcher does not accept it on your behalf. Ensure that the Windows environment inherited from WSL includes it, along with any site-specific runtime variables. The SSH alias must support batch login, WSL interop, loopback forwarding to Windows and a known host key.

- For Autolife, install the [MobilePush environment](MOBILE_PUSH.md), its Windows graphics patch, archive and original robot assets. Supply the existing native Windows YAML configuration. The worker uses the overhead RGB camera and the archived layout for both free play and MobilePush.
- For BEHAVIOR-1K, use the [pinned upstream checkout and datasets](ENVIRONMENTS.md). Windows Git must be on PATH. Launch checks the evaluator revision and verifies the selected split and instance. The R1Pro worker exposes head and wrist cameras.

Save a private JSON file outside the repository. Use a fresh, stable owner ID from `python -c 'import secrets; print(secrets.token_hex(16))'`. Replace the sample paths with existing Windows paths. Windows Python executable paths must have drive letters and contain no spaces. Omit a simulator section if that environment is unavailable.

```json
{
  "host": "lab-5090",
  "owner": "0123456789abcdef0123456789abcdef",
  "root": "D:/ag-managed",
  "min_gpu_mib": 10000,
  "autolife": {
    "python": "D:/mobilepush/venv/Scripts/python.exe",
    "config": "D:/mobilepush/mobile-push.yaml",
    "free_play": "same_room_wainscott_living_room_1_setup_a"
  },
  "behavior": {
    "python": "C:/Miniforge3/envs/behavior/python.exe",
    "source": "D:/BEHAVIOR-1K",
    "data": "D:/behavior-data"
  }
}
```

By default the SSH helper runs under the selected simulator's Python. If WSL cannot directly execute a virtual environment on a mounted Windows drive, set the optional top-level `host_python` to an accessible Windows Python 3.11 executable. The helper uses the standard library. The simulation still runs with the selected simulator's own `python` and packages.

Use one dedicated, writable `root` for all dashboard clients sharing the workstation. Keep the same `owner` on later launches from your profile. Only sessions with that ID can replace an idle worker. Other owners see **Busy** while the worker is alive. The owner ID tracks lifecycle ownership. SSH and filesystem permissions control access. Keep this directory and the profile private.

## Start the dashboard

Install Alpha Gym with the `remote` extra. To index all 40 layouts, read the public manifest once. Use its WSL path with SSH, or omit `--ssh lab-5090` for a local manifest.

```bash
alpha-gym-index-mobile --ssh lab-5090 /mnt/d/archive-v1/manifest.json --output mobile-index.json
export ALPHA_GYM_MOBILE_PUSH_INDEX="$PWD/mobile-index.json"
alpha-gym-dashboard --managed-profile "$HOME/.config/alpha-gym/workers.json"
```

Alternatively, add top-level `mobile_manifest` (the absolute WSL path) and `mobile_sha256` (the expected SHA-256 of the manifest bytes) to the private profile. With no other archive override, select **Autolife → MobilePush → Refresh layouts**. This reads the manifest over SSH once and verifies the digest, unique identifiers and two groups of 20 before replacing the local `*.mobile-index.json` next to the profile. A failed connection leaves the current index usable. Browsing does not initiate SSH or start a simulator.

You can also set `ALPHA_GYM_MANAGED_PROFILE` to the profile path. Without `free_play`, Autolife uses the first indexed layout. An explicit `--autolife-endpoint` or `--behavior-endpoint` takes precedence for that simulator. See [manual endpoints and SSH forwarding](ENVIRONMENTS.md#autolife-over-ssh) for prestarted services.

## Launch, cancellation and recovery

1. The dashboard validates the case locally and opens an SSH control channel. The Windows helper acquires an exclusive byte-range lock on `session.lock`. A conflicting launch returns **Busy** without resetting the active session.
2. The helper checks the SHA-256 of the runtime package. Each distinct package gets a separate directory. Existing checkouts, Python installations and running jobs stay intact. A matching idle worker can be reused. An incompatible idle worker owned by this profile retires on its own simulation thread. Before starting a new worker, the helper checks disk space and available GPU memory. Adjust `min_gpu_mib` to the installed scenes' requirements.
3. The dashboard establishes a private loopback SSH forward and verifies the boot ID, runtime identity, cameras, action specification and selected case over RemoteSim. MobilePush also verifies the archive manifest hash. Wait for the first frame before interacting.
4. Use **Stop** during startup to cancel. A newly launched worker still importing Isaac can finish initializing before it sees the cancellation. It then retires while idle. A disconnected session releases the OS lock on SSH EOF. The RemoteSim episode lease protects a running episode until released or expired.
5. On **Busy**, wait for the current session to stop, release its lease, or finish shutting down. Retry from the same case. If startup fails, inspect the launch directory's `worker.log` under the managed root. A changed runtime directory fails verification. Restore a verified package in a separate directory. Never delete an active session lock or stop a process based on its PID alone.
