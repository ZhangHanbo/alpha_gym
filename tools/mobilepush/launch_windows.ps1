param(
    [Parameter(Mandatory=$true)][string]$PythonEnv,
    [Parameter(Mandatory=$true)][string]$Config,
    [Parameter(Mandatory=$true)][string]$Task,
    [int]$Port = 50051,
    [int]$Horizon = 360,
    [string]$ReadyFile,
    [ValidateSet("none", "base", "topdown")][string]$Camera = "none",
    [switch]$Preflight,
    [switch]$KeepAlive
)

$ErrorActionPreference = "Stop"
$PythonEnv = (Resolve-Path $PythonEnv).Path
$BaseDir = $PythonEnv
$PythonExe = Join-Path $PythonEnv "python.exe"
$VenvConfig = Join-Path $PythonEnv "pyvenv.cfg"
if (Test-Path $VenvConfig) {
    $HomeEntry = Select-String -Path $VenvConfig -Pattern '^home\s*=\s*(.+)$'
    if (!$HomeEntry) { throw "Python venv has no base interpreter path." }
    $BaseDir = $HomeEntry.Matches[0].Groups[1].Value.Trim()
    $PythonExe = Join-Path $PythonEnv "Scripts\python.exe"
}
$env:PATH = "$BaseDir;$BaseDir\Library\bin;$env:PATH"
$ServerArgs = @("-I", "-u", "-m", "alpha_gym.simulations.isaac.mobile_push.serve",
    "--config", $Config, "--task", $Task, "--port", $Port, "--horizon", $Horizon)
if ($Preflight) { $ServerArgs += "--preflight" }
if ($KeepAlive) { $ServerArgs += "--keep-alive" }
if ($ReadyFile) { $ServerArgs += @("--ready-file", $ReadyFile) }
if ($Camera -eq "base") { $ServerArgs += "--camera" }
if ($Camera -eq "topdown") { $ServerArgs += "--topdown-camera" }
& $PythonExe @ServerArgs
exit $LASTEXITCODE
