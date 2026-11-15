[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Run,
    [Parameter(Mandatory)][string]$Out,
    [string]$Python = 'python',
    [int]$Width = 64,
    [string]$Arm = 'relevance_flip',
    [string]$Control = 'relevance_rank'
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
& $Python (Join-Path $Root 'analyze_errors.py') --run $Run --out $Out --width $Width --arm $Arm --control $Control
if ($LASTEXITCODE -ne 0) { throw "GR2 error analysis ended with exit code $LASTEXITCODE" }

