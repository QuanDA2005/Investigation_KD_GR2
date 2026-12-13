[CmdletBinding()]
param(
    [ValidateSet('Check','Controls','Head','Search','Losses','Analyze','Tests')]
    [string]$Stage = 'Check',
    [string]$Project
)
$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($Project)) {
    $Project = Split-Path -Parent $PSScriptRoot
}
$Project = (Resolve-Path -LiteralPath $Project).ProviderPath
$python = Join-Path $Project '.venv_gpu\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Project .venv_gpu Python is missing. Pass -Project pointing to GR2_Encoder_Recovery.'
}
Push-Location $PSScriptRoot
try {
    if ($Stage -eq 'Tests') {
        & $python -m unittest test_study test_runner -v
    } elseif ($Stage -eq 'Analyze') {
        & $python (Join-Path $PSScriptRoot 'analyze_study.py') --study (Join-Path $PSScriptRoot 'runs\recovery_v2')
    } else {
        & $python (Join-Path $PSScriptRoot 'run_study.py') --project $Project --stage $Stage.ToLowerInvariant()
    }
    if ($LASTEXITCODE -ne 0) { throw "Stage failed with exit code $LASTEXITCODE." }
} finally {
    Pop-Location
}
