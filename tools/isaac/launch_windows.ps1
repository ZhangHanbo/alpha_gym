param(
    [string]$PythonEnv = "$env:USERPROFILE\alpha-gym-isaac-remote",
    [int]$Port = 50051,
    [int]$Horizon = 600,
    [string]$ReadyFile = "artifacts/isaac_remote_ready.json",
    [switch]$Dual,
    [switch]$PositionForce
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
Set-Location $RepoRoot
# Reuse native DLLs from the base interpreter without importing its entire package set.
$DllEnv = $PythonEnv
$PythonExe = Join-Path $PythonEnv "python.exe"
if (Test-Path (Join-Path $PythonEnv "pyvenv.cfg")) {
    $DllEnv = (Select-String -Path (Join-Path $PythonEnv "pyvenv.cfg") -Pattern '^home = (.+)$').Matches[0].Groups[1].Value
    $PythonExe = Join-Path $PythonEnv "Scripts/python.exe"
}
$env:PATH = "$DllEnv;$DllEnv\Library\bin;$PythonEnv\Scripts;$env:PATH"
$env:PYTHONUNBUFFERED = "1"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$ServerArgs = @("-I", "-m", "alpha_gym.simulations.isaac.serve", "--port", $Port, "--horizon", $Horizon, "--ready-file", $ReadyFile)
if ($Dual) { $ServerArgs += "--dual" }
if ($PositionForce) { $ServerArgs += "--dual", "--position-force" }
& $PythonExe @ServerArgs
exit $LASTEXITCODE
