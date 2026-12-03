<#
.SYNOPSIS
    Run the 7B audit entirely on one GPU (default: GPU 1), batched, resumable.

.DESCRIPTION
    Pins CUDA_VISIBLE_DEVICES so the harness sees a single card as cuda:0, so
    no layer is ever split across the two GPUs. Uses the project venv (the
    system Python has no torch), streams progress to the console and to
    logs/gpu_7b_gpu1/<config>.log, and always passes --resume.

    The 128-token answers plus batched decoding are the fast profile. Raise
    -Batch until VRAM is nearly full; on CUDA OOM the backend halves the batch
    and retries, so an over-large value degrades instead of failing.

    Usage (from pilot/):
        powershell -ExecutionPolicy Bypass -File .\scripts\run_7b_gpu1.ps1
        powershell -ExecutionPolicy Bypass -File .\scripts\run_7b_gpu1.ps1 -Batch 12
        powershell -ExecutionPolicy Bypass -File .\scripts\run_7b_gpu1.ps1 -Cells H1,H4,H5,SYC -Limit 100
        powershell -ExecutionPolicy Bypass -File .\scripts\run_7b_gpu1.ps1 -Bench

    -Bench runs only the throughput/VRAM measurement and exits.
#>
[CmdletBinding()]
param(
    [string]$Config = 'gpu_7b_gpu1',
    [int]$Gpu = 1,
    [string]$Cells = '',
    [int]$Limit = 0,
    [int]$Batch = 0,
    [switch]$Bench
)

$ErrorActionPreference = 'Continue'
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$py = Join-Path $root '.venv/Scripts/python.exe'
if (-not (Test-Path $py)) {
    throw "Missing $py. Create it and install requirements-gpu.txt first."
}

$env:CUDA_VISIBLE_DEVICES = "$Gpu"
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONUNBUFFERED = '1'

$logDir = Join-Path $root 'logs/gpu_7b_gpu1'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$active = Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -match 'bts_audit\.cli run' -and $_.ProcessId -ne $PID }
if ($active) {
    throw "Another bts_audit run is active (PID(s): $($active.ProcessId -join ', ')). Stop it, then rerun; --resume continues."
}

Write-Host "[GPU] physical GPU $Gpu only (shown to Python as cuda:0)" -ForegroundColor Cyan
& cmd /c "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv 2>&1" | ForEach-Object { Write-Host "      $_" }

if ($Bench) {
    $benchLog = Join-Path $logDir 'bench.log'
    & cmd /c "`"$py`" scripts/bench_7b_batch.py --batches 1,4,8,12 2>&1" | Tee-Object -FilePath $benchLog
    Write-Host "[BENCH] log=$benchLog" -ForegroundColor Cyan
    return
}

$cfg = "configs/$Config.yaml"
if (-not (Test-Path $cfg)) {
    throw "Missing $cfg."
}

$runArgs = @('-m', 'bts_audit.cli', 'run', '--config', $cfg, '--resume')
if ($Cells) { $runArgs += @('--cells', $Cells) }
if ($Limit -gt 0) { $runArgs += @('--limit', "$Limit") }
if ($Batch -gt 0) { $runArgs += @('--batch', "$Batch") }

$log = Join-Path $logDir "$Config.log"
$started = Get-Date
Write-Host "[RUN] $Config  $($started.ToString('o'))  log=$log" -ForegroundColor Cyan
Write-Host "      python: $py" -ForegroundColor DarkGray

# cmd.exe merges stderr at the OS level so tqdm never becomes a PowerShell error.
& cmd /c "`"$py`" $($runArgs -join ' ') 2>&1" | Tee-Object -FilePath $log
$code = $LASTEXITCODE

if ($code -ne 0) {
    Write-Host "[FAIL] exit=$code - see $log" -ForegroundColor Red
    return
}
Write-Host "[OK] finished in $((Get-Date) - $started)" -ForegroundColor Green

& cmd /c "`"$py`" scripts/collect_results.py --src results --out results_summary --pattern `"gpu_7b_gpu1_*`" 2>&1" | Out-Host
Write-Host "[SUMMARY] results/$Config | results_summary/" -ForegroundColor Cyan
