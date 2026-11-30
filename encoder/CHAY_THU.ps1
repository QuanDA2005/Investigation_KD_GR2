param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
$ExperimentRoot = $PSScriptRoot
$GpuPython = Join-Path $ExperimentRoot '.venv_gpu\Scripts\python.exe'
$Study = 'clean_selection_ce_v1'

$NeedsSetup = $true
if (Test-Path -LiteralPath $GpuPython) {
    & $GpuPython -c "import numpy, pyarrow, requests, safetensors, transformers, torch"
    $NeedsSetup = $LASTEXITCODE -ne 0
}
if ($NeedsSetup) {
    & (Join-Path $ExperimentRoot 'setup_gpu.ps1') -Python $Python
}

& $GpuPython -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU is not available'; print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'CUDA is unavailable. Check the NVIDIA driver and the PyTorch installation.' }

& $GpuPython (Join-Path $ExperimentRoot 'fetch_assets.py') --clean --skip-papers
if ($LASTEXITCODE -ne 0) { throw 'Model or dataset download failed. Run the same command again after addressing the error.' }

$LaunchArguments = @(
    '--study', $Study, '--stage', 'all', '--seeds', '42', '--depths', '8',
    '--selectors', 'random', 'hard', 'js', 'unsigned', 'damage', '--objectives', 'ce',
    '--steps', '1000', '--warmup-steps', '3000', '--batch', '4', '--accum', '8'
)
& $GpuPython (Join-Path $ExperimentRoot 'launch_gpu.py') @LaunchArguments
if ($LASTEXITCODE -ne 0) { throw "Training stopped. See studies\$Study\launcher.log. Rerun the same command to resume." }

$StudyDirectory = Join-Path $ExperimentRoot "studies\$Study"
& $GpuPython (Join-Path $ExperimentRoot 'summarize.py') --study $StudyDirectory
if ($LASTEXITCODE -ne 0) { throw 'Report generation failed.' }
Write-Host "Results: $(Join-Path $StudyDirectory 'RESULTS.md')"
