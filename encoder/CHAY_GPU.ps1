param(
    [string]$Study = 'clean_pilot_v1',
    [int]$Steps = 1000,
    [int]$TaskTrainingSteps = 3000,
    [switch]$SkipSetup,
    [switch]$ContinuationControls
)
$ErrorActionPreference = 'Stop'
$ExperimentRoot = $PSScriptRoot
$GpuPython = Join-Path $ExperimentRoot '.venv_gpu\Scripts\python.exe'
if (-not $SkipSetup) {
    & (Join-Path $ExperimentRoot 'setup_gpu.ps1')
}
if (-not (Test-Path -LiteralPath $GpuPython)) { throw 'Chưa có .venv_gpu. Chạy setup_gpu.ps1 trước.' }
& $GpuPython -c "import torch; assert torch.cuda.is_available(), 'Chỉ chạy script này trên PC có NVIDIA/CUDA hoạt động'; print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'CUDA chưa hoạt động; chưa tải dữ liệu/chạy training.' }
& $GpuPython (Join-Path $ExperimentRoot 'fetch_assets.py') --clean
if ($LASTEXITCODE -ne 0) { throw 'Tải/kiểm assets chưa thành công.' }
& $GpuPython -m unittest discover -s $ExperimentRoot -p 'test_*.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Tests chưa qua; dừng trước training.' }
$LaunchArgs = @('--study',$Study,'--stage','all','--seeds','42','--depths','8',
    '--selectors','all','random','js','damage','--objectives','ce','kd',
    '--steps',"$Steps",'--warmup-steps',"$TaskTrainingSteps",'--batch','4','--accum','8')
if ($ContinuationControls) { $LaunchArgs += '--continuation-controls' }
& $GpuPython (Join-Path $ExperimentRoot 'launch_gpu.py') @LaunchArgs
if ($LASTEXITCODE -ne 0) { throw 'Study chưa hoàn tất. Xem launcher.log; chạy lại cùng lệnh để resume checkpoint.' }
& $GpuPython (Join-Path $ExperimentRoot 'summarize.py') --study (Join-Path $ExperimentRoot "studies\$Study")
if ($LASTEXITCODE -ne 0) { throw 'Chưa tạo được bảng tổng hợp.' }
Write-Host "Đã hoàn tất. Đọc studies\$Study\RESULTS.md. Không official test."
