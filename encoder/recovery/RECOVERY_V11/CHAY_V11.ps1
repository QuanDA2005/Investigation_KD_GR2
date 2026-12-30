param(
    [ValidateSet('Check','Pilot','All')]
    [string]$Stage='Check'
)
$ErrorActionPreference='Stop'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent (Split-Path -Parent $Here)
$Py = Join-Path $Root '.venv_gpu\Scripts\python.exe'
$Main = Join-Path $Here 'run.py'
if (-not (Test-Path -LiteralPath $Py -PathType Leaf)) { throw "Missing $Py. Place RECOVERY_V11 directly inside your existing recovery folder." }
Write-Host $Py
$ModeName = $Stage.ToLowerInvariant()
& $Py -B -u $Main $ModeName
if ($LASTEXITCODE -ne 0) { throw "V11 stopped. Keep runs and send the full error text." }
