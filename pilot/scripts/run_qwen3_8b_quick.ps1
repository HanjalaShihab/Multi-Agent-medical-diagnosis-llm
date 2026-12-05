<#
.SYNOPSIS
    Quick Qwen3-8B run: PubMedQA only, 300 cases, cells H1,H4,H5,SYC, GPU 1.

.DESCRIPTION
    Single-stream launcher for the time-limited scope. Keeps the primary
    dataset and the cells that test the core private-evidence claim; drops
    H0/H2/H3 and the two support datasets for now.

    Full 7-cell config and 4B files are left untouched.

    Usage (from pilot/):
        powershell -ExecutionPolicy Bypass -File .\scripts\run_qwen3_8b_quick.ps1

    If you want to bypass the GPU-1 free-memory guard:
        powershell -ExecutionPolicy Bypass -File .\scripts\run_qwen3_8b_quick.ps1 -Force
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

$cfgName = 'qwen3_8b_pubmedqa_fast'
$cfg     = "configs/$cfgName.yaml"
$logDir  = Join-Path $root 'logs/qwen3_8b_quick'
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
        throw "GPU 1 has only $free MiB free; a 4-bit Qwen3-8B needs roughly 5000+ MiB. Wait for the current probe/run to finish, then rerun this same command."
    }
    if ($free -lt 5000 -and $Force) {
        Write-Host "[WARN] -Force: proceeding with only $free MiB free; CUDA OOM is likely." -ForegroundColor Yellow
    }
}

# ---------------------------------------------------------------- preflight
if (-not (Test-Path 'data/cases/pubmedqa_300.jsonl')) {
    throw 'Missing data/cases/pubmedqa_300.jsonl.'
}
if (-not (Test-Path $cfg)) {
    throw "Missing $cfg."
}

$env:CUDA_VISIBLE_DEVICES = '1'
$env:PYTHONUNBUFFERED = '1'
# Deliberately NOT setting HF_HUB_OFFLINE; weights are already cached, but
# leaving the Hub enabled avoids a hard failure if a shard is missing.

$started = Get-Date
$log = Join-Path $logDir "$cfgName.log"
Write-Host "[START] $($started.ToString('o')) - Qwen3-8B | PubMedQA 300 | H1,H4,H5,SYC | GPU 1" -ForegroundColor Cyan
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
