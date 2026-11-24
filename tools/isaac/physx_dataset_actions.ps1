param(
    [string]$Output = "artifacts/isaac_physx_actions_20261002/videos",
    [string]$PythonEnv = "$env:USERPROFILE\alpha-gym-isaac-remote",
    [int]$Episode = 0,
    [int]$MaxActions = 0,
    [string]$Inputs = "artifacts/isaac_dataset_replay_20261002/inputs",
    [ValidateSet("cartesian-delta", "joint-reference")][string]$ControlMode = "cartesian-delta",
    [switch]$Detached
)
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$DllEnv = (Select-String -Path (Join-Path $PythonEnv "pyvenv.cfg") -Pattern '^home = (.+)$').Matches[0].Groups[1].Value
$env:PATH = "$DllEnv;$DllEnv\Library\bin;$PythonEnv\Scripts;$env:PATH"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONUTF8 = "1"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$RunArgs = @("-I", "-m", "alpha_gym.simulations.isaac.physx_dataset_actions", "--output", $Output, "--episode", $Episode, "--inputs", $Inputs, "--control-mode", $ControlMode)
if ($MaxActions -gt 0) { $RunArgs += @("--max-actions", $MaxActions) }
if ($Detached) {
    $LogDir = Join-Path (Get-Location).Path (Join-Path $Output "process_logs")
    New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
    $Process = Start-Process -FilePath (Join-Path $PythonEnv "Scripts/python.exe") -ArgumentList $RunArgs `
        -WorkingDirectory (Get-Location).Path -PassThru `
        -RedirectStandardOutput (Join-Path $LogDir "episode_$Episode.stdout.log") `
        -RedirectStandardError (Join-Path $LogDir "episode_$Episode.stderr.log")
    @{pid = $Process.Id; episode = $Episode; output = $Output} | ConvertTo-Json -Compress
    exit 0
}
& (Join-Path $PythonEnv "Scripts/python.exe") @RunArgs
exit $LASTEXITCODE
