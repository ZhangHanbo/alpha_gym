param(
    [Parameter(Mandatory=$true)][string]$BasePython,
    [string]$PythonEnv = "$env:USERPROFILE\alpha-gym-isaac-remote",
    [switch]$InstallEngine,
    [switch]$AcceptNvidiaEula
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "../..")).ProviderPath
& $BasePython -c 'import sys; assert sys.version_info[:2] == (3, 11), "Isaac 5.1 requires Python 3.11"'
if ($LASTEXITCODE -ne 0) { throw "Invalid base interpreter" }
if (!(Test-Path (Join-Path $PythonEnv "Scripts/python.exe"))) {
    & $BasePython -m venv $PythonEnv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create isolated environment" }
}
$Python = Join-Path $PythonEnv "Scripts/python.exe"
# Conda interpreters require their native DLL directory, but not their
# site-packages. The BEHAVIOR environment is never modified.
$BaseDir = Split-Path $BasePython
$env:PATH = "$BaseDir;$BaseDir\Library\bin;$PythonEnv\Scripts;$env:PATH"
if ($InstallEngine) {
    if (!$AcceptNvidiaEula) { throw "Engine installation requires -AcceptNvidiaEula after reading NVIDIA's EULA" }
    $env:OMNI_KIT_ACCEPT_EULA = "YES"
    & $Python -m pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com `
        -c (Join-Path $PSScriptRoot "windows-runtime-constraints.txt")
    if ($LASTEXITCODE -ne 0) { throw "Isaac engine installation failed" }
}
# Build/install both isolated packages together; no editable/source-path assumption.
& $Python -m pip install (Join-Path $RepoRoot "packages/alpha-gym-remote") `
    ((Join-Path $RepoRoot "packages/alpha-gym-isaac") + "[render]") `
    -c (Join-Path $PSScriptRoot "windows-runtime-constraints.txt")
if ($LASTEXITCODE -ne 0) { throw "Integration installation failed" }
& $Python -m pip check
if ($LASTEXITCODE -ne 0) { throw "Dependency conflicts" }
& $Python -I -m alpha_gym_isaac.preflight
if ($LASTEXITCODE -ne 0) { throw "Preflight failed; see the precise blockers above" }
