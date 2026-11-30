param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$ExperimentRoot = $PSScriptRoot
$GpuPython = Join-Path $ExperimentRoot '.venv_gpu\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $GpuPython)) {
    & $Python -m venv (Join-Path $ExperimentRoot '.venv_gpu')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python virtual environment.' }
}
& $GpuPython -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw 'Could not install CUDA-enabled PyTorch. Check Python and the NVIDIA driver.' }
& $GpuPython -m pip install --no-cache-dir -r (Join-Path $ExperimentRoot 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Could not install the experiment dependencies.' }
& $GpuPython -c "import torch; print(torch.__version__); assert torch.cuda.is_available(), 'CUDA is unavailable; stopping before CPU fallback'; print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_properties(0).total_memory)"
if ($LASTEXITCODE -ne 0) { throw 'CUDA is unavailable. Training has not started.' }
Write-Host 'CUDA check passed. The GPU Python environment is ready.'
