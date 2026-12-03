<#
.SYNOPSIS
    Qwen2.5-7B (HF 4-bit) on GPU 0 only, three datasets, all seven cells.

.DESCRIPTION
    Runs the existing gpu_fast_7b_* configs sequentially on one GPU, never in
    parallel, so a 6 GB card is never oversubscribed:
        pubmedqa -> medqa -> medmcqa

    Each run uses --resume, so an interrupted sweep continues from the last
    saved record instead of starting over, and each is analysed immediately
    after it finishes (report.md, predictions.json, metrics.json,
    cell_metrics.csv, agent_scores.csv).

    CUDA_VISIBLE_DEVICES pins the process to one physical card, so the config's
    `device_map: cuda:0` always means that same card. GPU 1 is never touched.

    Usage (from pilot/):
        powershell -ExecutionPolicy Bypass -File .\scripts\run_gpu_7b_gpu0.ps1
        powershell -ExecutionPolicy Bypass -File .\scripts\run_gpu_7b_gpu0.ps1 -Limit 60
        powershell -ExecutionPolicy Bypass -File .\scripts\run_gpu_7b_gpu0.ps1 -Datasets pubmedqa
        powershell -ExecutionPolicy Bypass -File .\scripts\run_gpu_7b_gpu0.ps1 -Cells H0,H1,H2,H4,H5,SYC

    -Limit N applies the same case cap to every dataset in the sweep.
#>
[CmdletBinding()]
param(
    [int]$Gpu = 0,
    [string]$Datasets = 'pubmedqa,medqa,medmcqa',
    [string]$Cells = '',
    [int]$Limit = 0
)

$ErrorActionPreference = 'Continue'
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$py = Join-Path $root '.venv/Scripts/python.exe'
if (-not (Test-Path $py)) { throw "Missing $py. Create the venv and install requirements-gpu.txt first." }

$env:CUDA_VISIBLE_DEVICES = "$Gpu"
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONUNBUFFERED = '1'
# Small cards fragment badly across a long run; this keeps the cache reusable.
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'

$logDir = Join-Path $root 'logs/gpu_7b_gpu0'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$active = Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -match 'bts_audit\.cli run' -and $_.ProcessId -ne $PID }
if ($active) {
    throw "Another bts_audit run is active (PID(s): $($active.ProcessId -join ', ')). Stop it first; --resume continues afterwards."
}

$list = @($Datasets.Split(',') | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($list.Count -eq 0) { throw "No datasets given." }

foreach ($d in $list) {
    if (-not (Test-Path "data/cases/${d}_300.jsonl")) { throw "Missing data/cases/${d}_300.jsonl. Prepare the case file first." }
    if (-not (Test-Path "configs/gpu_fast_7b_$d.yaml")) { throw "Missing configs/gpu_fast_7b_$d.yaml." }
}

Write-Host "[START] $(Get-Date -Format o) - 7B 4-bit on physical GPU $Gpu only" -ForegroundColor Cyan
Write-Host "        datasets: $($list -join ' -> ')" -ForegroundColor Cyan
& cmd /c "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv 2>&1" | ForEach-Object { Write-Host "        $_" }

$summary = @()
$started = Get-Date

foreach ($d in $list) {
    $name = "gpu_fast_7b_$d"
    $cfg = "configs/$name.yaml"
    $log = Join-Path $logDir "$name.log"

    $runArgs = @('-m', 'bts_audit.cli', 'run', '--config', $cfg, '--resume')
    if ($Cells) { $runArgs += @('--cells', $Cells) }
    if ($Limit -gt 0) { $runArgs += @('--limit', "$Limit") }

    Write-Host "`n[RUN] $name  $(Get-Date -Format o)  log=$log" -ForegroundColor Cyan
    # cmd.exe merges native stderr so tqdm progress is not reported as an error.
    & cmd /c "`"$py`" $($runArgs -join ' ') 2>&1" | Tee-Object -FilePath $log
    $code = $LASTEXITCODE

    if ($code -ne 0) {
        Write-Host "[FAIL] $name exit=$code - see $log" -ForegroundColor Red
        $summary += "$name FAIL(exit=$code)"
    } else {
        Write-Host "[OK]   $name  $(Get-Date -Format o)" -ForegroundColor Green
        $summary += "$name OK"
    }
}

& cmd /c "`"$py`" scripts/collect_results.py --src results --out results_summary --pattern `"gpu_fast_7b_*`" 2>&1" | Out-Host
& cmd /c "`"$py`" scripts/check_gpu_parallel_health.py 2>&1" | Out-Host

Write-Host "`n[SUMMARY] $(Get-Date -Format o) elapsed=$((Get-Date) - $started)" -ForegroundColor Cyan
$summary | ForEach-Object { Write-Host "  $_" }
Write-Host "Logs: $logDir | Reports: results/<run>/report.md | Summaries: results_summary/" -ForegroundColor Cyan
