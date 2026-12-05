[CmdletBinding()]
param(
    [ValidateSet('Check', 'Probe', 'Curve')]
    [string]$Stage = 'Check'
)

$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
$python = Join-Path $project '.venv_gpu\Scripts\python.exe'
$experiment = Join-Path $project 'experiment.py'
$source = Join-Path $project 'studies\clean_selection_ce_v1'
$data = Join-Path $source 'data'
$baseModel = Join-Path $source 'warmup_full\model'
$output = Join-Path $project 'studies\depth_recovery_curve_v1'
$required = @($python, $experiment,
    (Join-Path $source 'warmup_full\run.json'),
    (Join-Path $source 'warmup_full\result.json'),
    (Join-Path $baseModel 'config.json'),
    (Join-Path $baseModel 'model.safetensors'),
    (Join-Path $data 'MANIFEST.json'),
    (Join-Path $data 'fit.jsonl'),
    (Join-Path $data 'selector_val.jsonl'))
$missing = @($required | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })
if ($missing.Count -gt 0) {
    $missing | ForEach-Object { Write-Host "Missing: $_" }
    throw 'Place this script beside experiment.py in the completed GR2_Encoder_Recovery folder on the GPU PC.'
}

function Invoke-Experiment([string[]]$Arguments) {
    Write-Host ('Run: ' + ($Arguments -join ' '))
    & $python $experiment @Arguments
    if ($LASTEXITCODE -ne 0) { throw "experiment.py exited with code $LASTEXITCODE." }
}

function Evaluate-Selector([string]$Model, [string]$Destination, [string[]]$Pruning = @()) {
    $options = @('evaluate', '--device', 'cuda', '--data-dir', $data, '--split', 'selector_val',
        '--model', $Model, '--output', $Destination, '--batch', '4', '--max-length', '192') + $Pruning
    $finished = (Test-Path -LiteralPath (Join-Path $Destination 'metrics.json') -PathType Leaf) -and
                (Test-Path -LiteralPath (Join-Path $Destination 'predictions.jsonl') -PathType Leaf)
    if (-not $finished) { Invoke-Experiment $options }
    $selectorReports.Add((Join-Path $Destination 'metrics.json'))
}

$warmup = Get-Content -LiteralPath (Join-Path $source 'warmup_full\result.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$warmupRun = Get-Content -LiteralPath (Join-Path $source 'warmup_full\run.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$config = Get-Content -LiteralPath (Join-Path $baseModel 'config.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($warmup.completed_steps -ne 3000 -or $warmupRun.arguments.objective -ne 'ce' -or $config.num_hidden_layers -ne 12) {
    throw 'Expected the completed 3,000-step, 12-layer base model from the original GPU study.'
}
& $python -c 'import torch, sys; print(sys.executable); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None); sys.exit(int(not torch.cuda.is_available()))'
if ($LASTEXITCODE -ne 0) { throw 'Project Python cannot use CUDA.' }
if ($Stage -eq 'Check') {
    Write-Host "Inputs available. Outputs for Probe and Curve: $output"
    return
}

$selectorReports = New-Object 'System.Collections.Generic.List[string]'
Evaluate-Selector $baseModel (Join-Path $output 'full_selector')
$budgets = @(100)
if ($Stage -eq 'Curve') { $budgets += 1000 }
foreach ($rule in @('suffix', 'even')) {
    $pruning = @('--depth', '8', '--rule', $rule)
    Evaluate-Selector $baseModel (Join-Path $output "${rule}_step0_selector") $pruning
    foreach ($steps in $budgets) {
        foreach ($seed in @(42, 73, 101)) {
            $run = Join-Path $output "${rule}_step${steps}_seed$seed"
            if (-not (Test-Path -LiteralPath (Join-Path $run 'result.json') -PathType Leaf)) {
                $saveEvery = if ($steps -eq 100) { '50' } else { '250' }
                $options = @('train', '--device', 'cuda', '--data-dir', $data, '--model', $baseModel,
                    '--output', $run, '--objective', 'ce', '--select-size', '0', '--steps', "$steps", '--seed', "$seed",
                    '--batch', '4', '--accum', '8', '--max-length', '192', '--amp', '--checkpointing',
                    '--checkpoint-every', $saveEvery, '--save-model') + $pruning
                if (Test-Path -LiteralPath (Join-Path $run 'resume.pt') -PathType Leaf) { $options += '--resume' }
                Invoke-Experiment $options
            }
            Evaluate-Selector (Join-Path $run 'model') (Join-Path $run 'selector')
        }
    }
}

$report = foreach ($path in $selectorReports) {
    $file = Get-Item -LiteralPath $path
    $metrics = Get-Content -LiteralPath $file.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    $runName = if ($file.Directory.Name -eq 'selector') { $file.Directory.Parent.Name } else { $file.Directory.Name }
    foreach ($slice in (@([PSCustomObject]@{ Name = 'overall'; Value = @{ n = $metrics.examples; accuracy = $metrics.accuracy } }) + @($metrics.slices.PSObject.Properties))) {
        [PSCustomObject]@{ run = $runName; group = $slice.Name; n = $slice.Value.n; accuracy = $slice.Value.accuracy;
            parameters = $metrics.parameters; p50_ms = $metrics.batch1_tokenize_forward_p50_ms; p95_ms = $metrics.batch1_tokenize_forward_p95_ms }
    }
}
$reportFile = Join-Path $output ('selector_' + $Stage.ToLowerInvariant() + '.csv')
$report | Export-Csv -LiteralPath $reportFile -Encoding UTF8 -NoTypeInformation
Write-Host "Report: $reportFile"
