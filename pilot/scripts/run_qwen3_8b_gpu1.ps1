<#
.SYNOPSIS
    Run only Qwen3-8B on GPU 1 across the three chosen datasets.

.DESCRIPTION
    Standalone single-stream launcher. It does NOT start the 4B lane and does
    NOT stop or modify any other process. All output goes live to the current
    terminal; a copy is also written under logs/qwen3_8b_gpu1/.

    Order: pubmedqa -> medqa -> medmcqa.
    PubMedQA uses the full H0-H5/SYC ladder; MedQA/MedMCQA use H1,H4,H5,SYC.
    Every run uses --resume.

    The script checks that GPU 1 actually has room for a 4-bit Qwen3-8B before
    starting. Your currently active PubMedQA job uses device_map=auto, which
    occupies BOTH GPUs, so GPU 1 is not free right now. Wait for it to finish,
    or pass -Force to attempt the run anyway (likely CUDA OOM).

    Usage (from pilot/):
        powershell -ExecutionPolicy Bypass -File .\scripts\run_qwen3_8b_gpu1.ps1

    Override the memory guard only if you know what you are doing:
        powershell -ExecutionPolicy Bypass -File .\scripts\run_qwen3_8b_gpu1.ps1 -Force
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

$datasets = @('pubmedqa', 'medqa', 'medmcqa')
$logRoot  = Join-Path $root 'logs/qwen3_8b_gpu1'
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null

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
        throw "GPU 1 has only $free MiB free; a 4-bit Qwen3-8B needs roughly 5000+ MiB. Wait for the current run to finish, then rerun this same command (or pass -Force to risk OOM)."
    }
    if ($free -lt 5000 -and $Force) {
        Write-Host "[WARN] -Force: proceeding with only $free MiB free; CUDA OOM is likely." -ForegroundColor Yellow
    }
}

# ---------------------------------------------------------------- preflight
foreach ($d in $datasets) {
    if (-not (Test-Path "data/cases/${d}_300.jsonl")) {
        throw "Missing data/cases/${d}_300.jsonl. Prepare case files first."
    }
    if (-not (Test-Path "configs/qwen3_8b_${d}.yaml")) {
        throw "Missing configs/qwen3_8b_${d}.yaml. Run scripts/make_qwen3_configs.py first."
    }
}

$env:CUDA_VISIBLE_DEVICES = '1'
$env:PYTHONUNBUFFERED = '1'
# Deliberately NOT setting HF_HUB_OFFLINE: Qwen3-8B weights must be downloadable.

$started = Get-Date
Write-Host "[START] $($started.ToString('o')) - Qwen3-8B only on GPU 1" -ForegroundColor Cyan

foreach ($d in $datasets) {
    $name = "qwen3_8b_${d}"
    $cfg  = "configs/$name.yaml"
    $log  = Join-Path $logRoot "$name.log"

    Write-Host "[RUN] $name  $(Get-Date -Format o)  log=$log"
    & cmd /c "python -m bts_audit.cli run --config $cfg --resume 2>&1" | Tee-Object -FilePath $log
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Host "[FAIL] $name exit=$code - see $log" -ForegroundColor Red
    }
    else {
        Write-Host "[OK]   $name $(Get-Date -Format o)" -ForegroundColor Green
    }
}

& python scripts/collect_results.py --src results --out results_summary --pattern 'qwen3_8b_*'

Write-Host "[SUMMARY] $(Get-Date -Format o) elapsed=$((Get-Date) - $started)" -ForegroundColor Cyan
Write-Host "Logs: $logRoot | Summaries: results_summary/" -ForegroundColor Cyan
