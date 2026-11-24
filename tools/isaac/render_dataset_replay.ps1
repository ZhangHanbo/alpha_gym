param(
    [string]$Inputs = "artifacts/isaac_dataset_replay_20261002/inputs",
    [string]$Output = "artifacts/isaac_dataset_replay_20261002/videos",
    [string]$PythonEnv = "$env:USERPROFILE\alpha-gym-isaac-remote",
    [int]$Episode = -1,
    [int]$MaxFrames = 0
)
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$DllEnv = (Select-String -Path (Join-Path $PythonEnv "pyvenv.cfg") -Pattern '^home = (.+)$').Matches[0].Groups[1].Value
$env:PATH = "$DllEnv;$DllEnv\Library\bin;$PythonEnv\Scripts;$env:PATH"
$env:PYTHONUNBUFFERED = "1"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$RenderArgs = @("-I", "-m", "alpha_gym.simulations.isaac.render_dataset_replay", "--inputs", $Inputs, "--output", $Output)
if ($Episode -ge 0) { $RenderArgs += @("--episode", $Episode) }
if ($MaxFrames -gt 0) { $RenderArgs += @("--max-frames", $MaxFrames) }
& (Join-Path $PythonEnv "Scripts/python.exe") @RenderArgs
exit $LASTEXITCODE
