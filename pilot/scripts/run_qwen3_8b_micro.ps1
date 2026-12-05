<#
.SYNOPSIS
    Fastest meaningful Qwen3-8B check: PubMedQA, 30 cases, H4 only, 3 agents.

.DESCRIPTION
    This is a quick pilot, not a thesis-grade run. Keeps the core private-
    evidence cell (H4) and the BTS scoring/forecast machinery, but cuts:
      - cases: 300 -> 30
      - agents: 5 -> 3
      - output budget: 128 -> 64 tokens
      - cells: H1,H4,H5,SYC -> H4 only

    Expected: roughly 90 answers + 90 forecasts, ~30-45s each
    (depending on load), i.e. about 1-2 hours instead of days.

    All earlier configs/files are left untouched. GPU 1 only.

    Usage (from pilot/):
        powershell -ExecutionPolicy Bypass -File .\scripts\run_qwen3_8b_micro.ps1
#>
[CmdletBinding()]
param(
    [switch]$Force
)

$ErrorActionPreference = 'Continue'
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$cfgName = 'qwen3_8b_pubmedqa_micro'
$cfg     = "configs/$cfgName.yaml"
$logDir  = Join-Path $root 'logs/qwen3_8b_micro'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# ---------------------------------------------------------------- GPU 1 guard
$gpuLine = & nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits |
    Where-Object { ($_ -split ',')[0].Trim() -eq '1' } |
    Select-Object -First 1

if ($gpuLine) {
    $parts = $gpuLine -split ','
    $used  = [int]($parts[1].Trim())
    $total = [int]($parts[2].Trim())
    $free  = $total - $used
    Write-Host "[GPU1] used=$used MiB free=$free MiB total=$total MiB"

    if ($free -lt 5000 -and -not $Force) {
        throw "GPU 1 has only $free MiB free. Wait for the current run to finish, then rerun this same command."
    }
    if ($free -lt 5000 -and $Force) {
        Write-Host "[WARN] -Force: only $free MiB free on GPU 1; OOM risk." -ForegroundColor Yellow
    }
}

if (-not (Test-Path 'data/cases/pubmedqa_300.jsonl')) {
    throw 'Missing data/cases/pubmedqa_300.jsonl.'
}
if (-not (Test-Path $cfg)) {
    throw "Missing $cfg."
}

$env:CUDA_VISIBLE_DEVICES = '1'
$env:PYTHONUNBUFFERED = '1'

$started = Get-Date
$log = Join-Path $logDir "$cfgName.log"
Write-Host "[START] $($started.ToString('o')) - Qwen3-8B micro | PubMedQA 30 | H4 | 3 agents | 64 tok" -ForegroundColor Cyan
Write-Host "[RUN] $cfgName  log=$log"

& cmd /c "python -m bts_audit.cli run --config $cfg --resume 2>&1" | Tee-Object -FilePath $log
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Host "[FAIL] exit=$code - see $log" -ForegroundColor Red
}
else {
    Write-Host "[OK] $(Get-Date -Format o)" -ForegroundColor Green
}

& python scripts/collect_results.py --src results --out results_summary --pattern $cfgName

Write-Host "[SUMMARY] $(Get-Date -Format o) elapsed=$((Get-Date) - $started)" -ForegroundColor Cyan
Write-Host "Log: $log | Summaries: results_summary/" -ForegroundColor Cyan
