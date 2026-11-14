# Add-on for GR2. Run from ORIGINAL project root after extracting both addon ZIPs.
# Default -Phase audit is CPU-only and DOES NOT train. GPU phases are explicit.
param(
    [ValidateSet('audit','pairwise','layerdrop')][string]$Phase='audit',
    [int]$Steps=100,
    [int]$Seed=42,
    [int]$Batch=8,
    [string]$Device='cuda',
    [string]$Python='.\.venv\Scripts\python.exe'
)
$ErrorActionPreference='Stop'
if (!(Test-Path $Python) -and !(Get-Command $Python -ErrorAction SilentlyContinue)) { throw "Python missing: $Python" }
if (!(Test-Path 'scripts/common.py')) { throw 'Run from original .\retrieval project root.' }
New-Item -ItemType Directory -Force 'results/extended' | Out-Null
if ($Phase -eq 'audit') {
    & $Python scripts/20_teacher_student_audit.py
    if ($LASTEXITCODE -ne 0) { throw 'Frozen teacher/student audit failed' }
    if (Test-Path 'results/next_round/hard_negatives_fit.json') {
        & $Python scripts/21_negative_pool_audit.py
        if ($LASTEXITCODE -ne 0) { throw 'Negative pool audit failed' }
    } else { Write-Host 'Negative pool not found; run scripts/16_mine_hard_negatives.py first.' }
}
elseif ($Phase -eq 'pairwise') {
    if (!(Test-Path 'scripts/17_train_evidence_kd.py')) { throw 'Extract previous addon ZIP first.' }
    if (!(Test-Path 'results/next_round/teacher_fit.npz')) { throw 'Run scripts/16_mine_hard_negatives.py first.' }
    $base="results/next_round/sft_hard_${Steps}steps_seed${Seed}/student"
    if (!(Test-Path $base)) { throw "Matched SFT baseline missing: $base. Run run_next_round.ps1 first." }
    $models=@($base)
    foreach ($method in @('pairwise_kd','selective_pairwise')) {
        $out="results/extended/${method}_${Steps}steps_seed${Seed}"
        if (Test-Path $out) { throw "Output exists: $out" }
        & $Python scripts/24_train_pairwise_kd.py --method $method --steps $Steps --seed $Seed --batch $Batch --device $Device --out $out
        if ($LASTEXITCODE -ne 0) { throw "Training failed: $method" }
        $models+="$out/student"
    }
    $eval="results/extended/eval_pairwise_${Steps}steps_seed${Seed}.json"
    if (Test-Path $eval) { throw "Evaluation exists: $eval" }
    & $Python scripts/01_frozen.py --models $models --split train --subset dev --limit-queries 0 --device $Device --batch 8 --no-cache --out $eval
    if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
    & $Python scripts/19_compare_matched.py --eval $eval --out "results/extended/comparison_pairwise_${Steps}steps_seed${Seed}.json"
    if ($LASTEXITCODE -ne 0) { throw 'Paired comparison failed' }
    & $Python scripts/25_error_slices.py --eval $eval --out "results/extended/error_slices_pairwise_${Steps}steps_seed${Seed}"
    if ($LASTEXITCODE -ne 0) { throw 'Error-slice analysis failed' }
}
elseif ($Phase -eq 'layerdrop') {
    & $Python scripts/28_layer_drop_probe.py --device $Device --batch $Batch --keep 6 5 4 3
    if ($LASTEXITCODE -ne 0) { throw 'Layer drop failed' }
}
& $Python scripts/27_build_progress_report.py
if ($LASTEXITCODE -ne 0) { throw 'Report generation failed' }
Write-Host "Completed $Phase; see results/extended/" -ForegroundColor Green
