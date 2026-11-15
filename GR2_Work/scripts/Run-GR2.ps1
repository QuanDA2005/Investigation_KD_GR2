[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateSet('Check','Extract','Cache','Screen','Dev','Test')]
    [string]$Mode,
    [string]$Python = 'python',
    [string]$Data,
    [string]$Archive,
    [string]$Cache,
    [string]$MPNetCache,
    [string]$Model = 'sentence-transformers/all-MiniLM-L6-v2',
    [string]$Revision,
    [switch]$LocalOnly,
    [ValidateSet('cpu','cuda')]
    [string]$EncodeDevice = 'cuda',
    [ValidateSet('cpu','cuda')]
    [string]$ProjectDevice = 'cpu',
    [ValidateRange(1,256)]
    [int]$EncodeBatch = 16,
    [string]$Widths = '64,128',
    [string]$Seeds = '42,73,101',
    [ValidateRange(1,1000)]
    [int]$Epochs = 15,
    [string]$Out,
    [string]$Lock
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
if (!$Data) { $Data = Join-Path $Root 'runtime/scifact' }
if (!$Cache) { $Cache = Join-Path $Root 'runtime/minilm.npz' }
$Data = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Data)
$Cache = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Cache)

function Invoke-GR2Python {
    param([string[]]$Arguments)
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "GR2 ended with exit code $LASTEXITCODE" }
}

switch ($Mode) {
    'Check' {
        Push-Location $Root
        try { Invoke-GR2Python @('-m','unittest','discover','-s','tests','-v') }
        finally { Pop-Location }
        break
    }
    'Extract' {
        if (!$Archive) { throw 'Extract requires -Archive with the GR2 ZIP path.' }
        Invoke-GR2Python @((Join-Path $Root 'gr2_data.py'),'--zip',$Archive,'--out',$Data)
        break
    }
    'Cache' {
        $Arguments = @((Join-Path $Root 'cache_embeddings.py'),'--data',$Data,'--out',$Cache,
                       '--model',$Model,'--device',$EncodeDevice,'--batch',"$EncodeBatch")
        if ($Revision) { $Arguments += @('--revision',$Revision) }
        if ($LocalOnly) { $Arguments += '--local-only' }
        Invoke-GR2Python $Arguments
        break
    }
    default {
        if (!$Out) { throw 'Use -Out with a new run directory.' }
        $Arguments = @((Join-Path $Root 'run_experiment.py'),'--data',$Data,'--cache',$Cache,
                       '--out',$Out,'--device',$ProjectDevice,'--widths',$Widths,
                       '--seeds',$Seeds,'--epochs',"$Epochs")
        if ($MPNetCache) { $Arguments += @('--mpnet-cache',$MPNetCache) }
        if ($Mode -eq 'Screen') { $Arguments += '--screen' }
        if ($Mode -eq 'Test') {
            if (!$Lock) { throw 'Test requires -Lock pointing to the completed dev manifest.json.' }
            $Arguments += @('--stage','test','--lock',$Lock)
        }
        Invoke-GR2Python $Arguments
    }
}

