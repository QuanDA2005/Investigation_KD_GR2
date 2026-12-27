[CmdletBinding()]
param([ValidateSet('check','pilot','all')][string]$Mode='check')
$ErrorActionPreference='Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $python=Join-Path (Split-Path -Parent $PSScriptRoot) '.venv_gpu\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) {throw "Expected project Python at $python. Check extraction depth."}
    Write-Host "Step 1 - Check old model, splits and CUDA"
    & $python .\run_study.py --project .. --stage check
    if ($LASTEXITCODE -ne 0) {throw 'Check failed. Training was not started.'}
    if ($Mode -eq 'check') {Write-Host 'Check passed. Use -Mode all or -Mode pilot to train.';return}
    Write-Host 'Step 2 - Controls (9 CE runs, resume matching runs)'
    & $python .\run_study.py --project .. --stage controls
    if ($LASTEXITCODE -ne 0) {throw 'Controls failed. KD was not started.'}
    Write-Host 'Step 3 - Export Controls'
    & $python .\GR2_EXPORT.py
    if ($LASTEXITCODE -ne 0) {throw 'Controls export failed. Check the error above.'}
    Write-Host "Step 4 - KD $Mode"
    & $python .\GR2_KD.py $Mode
    if ($LASTEXITCODE -ne 0) {throw 'KD failed. Check the error above.'}
    Write-Host 'Done. Send the newest GR2_KD_SEND ZIP.'
} finally {Pop-Location}
