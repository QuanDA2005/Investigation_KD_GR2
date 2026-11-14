# Explicitly run ONE negative-pool ablation (SFT + KL with same pool).
# Requires teacher_fit.npz from 16_mine_hard_negatives.py and addon script 17.
param(
    [ValidateSet('random','bm25','hybrid')][string]$Strategy='random',
    [int]$Steps=100,
    [int]$Seed=42,
    [int]$Batch=8,
    [string]$Device='cuda',
    [string]$Python='.\.venv\Scripts\python.exe'
)
$ErrorActionPreference='Stop'
if (!(Test-Path $Python) -and !(Get-Command $Python -ErrorAction SilentlyContinue)) { throw "Python missing: $Python" }
foreach ($f in @('scripts/common.py','scripts/17_train_evidence_kd.py','scripts/23_mine_alternative_negatives.py','scripts/01_frozen.py','results/next_round/teacher_fit.npz')) {
    if (!(Test-Path $f)) { throw "Missing $f" }
}
$negativeFile="results/extended/negatives_${Strategy}_fit_seed${Seed}.json"
if (!(Test-Path $negativeFile)) {
    & $Python scripts/23_mine_alternative_negatives.py --strategy $Strategy --seed $Seed --top-k 30 --out $negativeFile
    if ($LASTEXITCODE -ne 0) { throw 'Negative miner failed' }
}
$models=@()
foreach ($method in @('sft_hard','kl_hard')) {
    $out="results/extended/${Strategy}_${method}_${Steps}steps_seed${Seed}"
    if (Test-Path $out) { throw "Run exists: $out (do not overwrite)" }
    & $Python scripts/17_train_evidence_kd.py --method $method --steps $Steps --seed $Seed --batch $Batch --device $Device --negatives $negativeFile --out $out
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $method" }
    $models+="$out/student"
}
$eval="results/extended/eval_${Strategy}_${Steps}steps_seed${Seed}.json"
if (Test-Path $eval) { throw "Eval exists: $eval" }
& $Python scripts/01_frozen.py --models $models --split train --subset dev --limit-queries 0 --device $Device --batch 8 --no-cache --out $eval
if ($LASTEXITCODE -ne 0) { throw 'Eval failed' }
& $Python scripts/19_compare_matched.py --eval $eval --out "results/extended/comparison_${Strategy}_${Steps}steps_seed${Seed}.json"
if ($LASTEXITCODE -ne 0) { throw 'Comparison failed' }
Write-Host "Negative pool result: $eval" -ForegroundColor Green
