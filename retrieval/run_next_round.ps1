# Run from .\retrieval AFTER extracting archive here.
# Does NOT overwrite existing train runs. Uses ONLY train-fit labels for training.
param(
    [int]$Steps = 100,
    [int]$Seed = 42,
    [int]$Batch = 8,
    [string]$Device = 'cuda',
    [string]$Python = '.\.venv\Scripts\python.exe'
)
$ErrorActionPreference = 'Stop'
if (!(Test-Path $Python)) { throw "Python not found: $Python. Activate your environment or pass -Python python" }
foreach ($f in @('scripts/common.py','scripts/01_frozen.py','scripts/16_mine_hard_negatives.py','scripts/17_train_evidence_kd.py','scripts/19_compare_matched.py','data/scifact/corpus.jsonl')) {
    if (!(Test-Path $f)) { throw "Missing $f. Run from ORIGINAL GR2 project root." }
}
New-Item -ItemType Directory -Force -Path 'results/next_round' | Out-Null
$neg = 'results/next_round/hard_negatives_fit.json'
$cache = 'results/next_round/teacher_fit.npz'
if (!(Test-Path $neg) -or !(Test-Path $cache)) {
    & $Python scripts/16_mine_hard_negatives.py --device $Device --batch 16 --top-k 30 --out $neg --teacher-cache $cache
    if ($LASTEXITCODE -ne 0) { throw 'Mining failed' }
}
$methods = @('sft_hard','kl_hard','selective_kl','conflict_kl','selective_conflict')
$models = @()
foreach ($method in $methods) {
    $dir = "results/next_round/${method}_${Steps}steps_seed${Seed}"
    if (Test-Path $dir) { throw "Output exists ($dir). Choose another -Seed or -Steps, or move that folder first." }
    & $Python scripts/17_train_evidence_kd.py --method $method --steps $Steps --batch $Batch --seed $Seed --device $Device --negatives $neg --teacher-cache $cache --probe-every 20 --out $dir
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $method" }
    $models += "$dir/student"
}
$evalFile = "results/next_round/eval_${Steps}steps_seed${Seed}.json"
if (Test-Path $evalFile) { throw "Evaluation exists: $evalFile" }
& $Python scripts/01_frozen.py --models $models --split train --subset dev --limit-queries 0 --device $Device --batch 8 --no-cache --out $evalFile
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
$out = "results/next_round/comparison_${Steps}steps_seed${Seed}.json"
& $Python scripts/19_compare_matched.py --eval $evalFile --out $out
if ($LASTEXITCODE -ne 0) { throw 'Matched comparison failed' }
Write-Host "Finished. See $out and matching .md" -ForegroundColor Green
