<#
.SYNOPSIS
    Ollama sweep: 6B -> 7B -> 8B, each on PubMedQA, MedQA, MedMCQA.

.DESCRIPTION
    Model tags:
      7b -> qwen2.5:7b-instruct  (already cached)
      8b -> qwen3:8b             (backend sends think=false)
      6b -> yi:6b-chat

    PubMedQA: full H0-H5/SYC. MedQA/MedMCQA: H1,H4,H5,SYC.
    Every run uses --resume. Output is live in the same terminal; copies go to
    logs/ollama_all/<model>/.

    The script pulls missing Ollama models first. Use -NoPull if you have
    already pulled them.

    Usage (from pilot/):
        powershell -ExecutionPolicy Bypass -File .\scripts\run_ollama_all.ps1
#>
[CmdletBinding()]
param(
    [switch]$NoPull
)

$ErrorActionPreference = 'Continue'
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$models = @(
    @{ Tag = '6b'; Model = 'yi:6b-chat' },
    @{ Tag = '7b'; Model = 'qwen2.5:7b-instruct' },
    @{ Tag = '8b'; Model = 'qwen3:8b' }
)
$datasets = @('pubmedqa', 'medqa', 'medmcqa')
$logRoot = Join-Path $root 'logs/ollama_all'
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null

# ---------------------------------------------------------------- preflight
try {
    $resp = Invoke-WebRequest 'http://localhost:11434/api/tags' -UseBasicParsing -TimeoutSec 5
    if ($resp.StatusCode -ne 200) { throw "status=$($resp.StatusCode)" }
    Write-Host '[OLLAMA] API OK' -ForegroundColor Green
}
catch {
    throw "Ollama is not reachable at http://localhost:11434 ($($_.Exception.Message)). Start Ollama first."
}

$running = Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -match 'bts_audit\.cli run' -and $_.ProcessId -ne $PID }
if ($running) {
    throw "Another bts_audit run is active (PID(s): $($running.ProcessId -join ', ')). Stop it first; --resume will continue from saved records."
}

foreach ($m in $models) {
    if (-not (Test-Path "configs/ollama_$($m.Tag)_pubmedqa.yaml")) {
        throw "Missing configs/ollama_$($m.Tag)_pubmedqa.yaml. Run scripts/make_ollama_configs.py."
    }
}
foreach ($d in $datasets) {
    if (-not (Test-Path "data/cases/${d}_300.jsonl")) {
        throw "Missing data/cases/${d}_300.jsonl."
    }
}

# ---------------------------------------------------------------- pull models
if (-not $NoPull) {
    foreach ($m in $models) {
        Write-Host "[PULL] $($m.Model)  $(Get-Date -Format o)"
        & ollama pull $m.Model
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[FAIL] pull $($m.Model)" -ForegroundColor Red
        }
    }
}

$started = Get-Date
Write-Host "[START] $($started.ToString('o')) - Ollama 6b -> 7b -> 8b" -ForegroundColor Cyan

foreach ($m in $models) {
    $modelLogDir = Join-Path $logRoot $m.Tag
    New-Item -ItemType Directory -Force -Path $modelLogDir | Out-Null

    foreach ($d in $datasets) {
        $name = "ollama_$($m.Tag)_$d"
        $cfg  = "configs/$name.yaml"
        $log  = Join-Path $modelLogDir "$name.log"

        Write-Host "[RUN] $name [$($m.Model)] $(Get-Date -Format o) log=$log"
        & cmd /c "python -m bts_audit.cli run --config $cfg --resume 2>&1" | Tee-Object -FilePath $log
        $code = $LASTEXITCODE
        if ($code -ne 0) {
            Write-Host "[FAIL] $name exit=$code - see $log" -ForegroundColor Red
        }
        else {
            Write-Host "[OK]   $name $(Get-Date -Format o)" -ForegroundColor Green
        }
    }
}

& python scripts/collect_results.py --src results --out results_summary --pattern 'ollama_*'

Write-Host "[SUMMARY] $(Get-Date -Format o) elapsed=$((Get-Date) - $started)" -ForegroundColor Cyan
Write-Host "Logs: $logRoot | Summaries: results_summary/" -ForegroundColor Cyan
