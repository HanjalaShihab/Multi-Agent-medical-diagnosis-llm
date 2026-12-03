<#
.SYNOPSIS
    Run the 6B and 7B audits in parallel, one model per GPU.

.DESCRIPTION
    Parent mode (no -Stream): starts two child PowerShell processes:
      6B stream on GPU 0, 7B stream on GPU 1.
    Both children use -NoNewWindow, so their output appears live in the same
    terminal (VS Code integrated terminal included). Per-run logs are still
    written by Tee-Object under logs/gpu_parallel_all_6b7b/<model>/.
    Each stream runs three datasets sequentially (PubMedQA first) with --resume. If a stream
    is interrupted, rerun the exact same one-liner: it continues from the last
    successful answer/forecast record in that run's output directory.

    Child mode (-Stream 6b|7b): sets CUDA_VISIBLE_DEVICES for that stream and
    executes the configs. Do not call child mode directly unless debugging.

    Usage (from pilot/):
        powershell -ExecutionPolicy Bypass -File .\scripts\run_gpu_parallel_6b7b.ps1

    To use the non-fast gpu_* config family instead:
        powershell -ExecutionPolicy Bypass -File .\scripts\run_gpu_parallel_6b7b.ps1 -Profile All

    Verify real output (zero error rows) with:
        python scripts/check_gpu_parallel_health.py
#>
[CmdletBinding()]
param(
    [ValidateSet('6b', '7b')]
    [string]$Stream,

    [int]$Gpu = 0,

    [ValidateSet('All', 'Fast')]
    [string]$Profile = 'Fast'
)

$ErrorActionPreference = 'Continue'
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$prefix   = if ($Profile -eq 'Fast') { 'gpu_fast' } else { 'gpu' }
$pattern  = if ($Profile -eq 'Fast') { 'gpu_fast_[67]b_*' } else { 'gpu_[67]b_*' }
$datasets = @('pubmedqa', 'medqa', 'medmcqa')
$models   = @('6b', '7b')
$logRoot  = Join-Path $root 'logs/gpu_parallel_all_6b7b'

# ---------------------------------------------------------------- child mode
if ($Stream) {
    $env:CUDA_VISIBLE_DEVICES = "$Gpu"
    $env:HF_HUB_OFFLINE = '1'
    $env:TRANSFORMERS_OFFLINE = '1'
    $env:PYTHONUNBUFFERED = '1'

    $streamLogDir = Join-Path $logRoot $Stream
    New-Item -ItemType Directory -Force -Path $streamLogDir | Out-Null

    Write-Host "[STREAM] $Stream on GPU $Gpu - profile=$Profile - $(Get-Date -Format o)"

    foreach ($d in $datasets) {
        $name = "${prefix}_${Stream}_${d}"
        $cfg  = "configs/$name.yaml"
        $log  = Join-Path $streamLogDir "$name.log"

        if (-not (Test-Path $cfg)) {
            Write-Host "[SKIP] $name missing $cfg"
            continue
        }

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
    return
}

# ---------------------------------------------------------------- parent mode
$running = Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -match 'bts_audit\.cli run' -and $_.ProcessId -ne $PID }
if ($running) {
    throw "Another bts_audit run is still active (PID(s): $($running.ProcessId -join ', ')). Stop it first, then rerun this command; --resume will continue from the saved records."
}

foreach ($d in $datasets) {
    if (-not (Test-Path "data/cases/${d}_300.jsonl")) {
        throw "Missing data/cases/${d}_300.jsonl. Prepare the case files first."
    }
    foreach ($m in $models) {
        if (-not (Test-Path "configs/${prefix}_${m}_${d}.yaml")) {
            throw "Missing configs/${prefix}_${m}_${d}.yaml. Generate configs first."
        }
    }
}

New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
$scriptPath = Join-Path $PSScriptRoot 'run_gpu_parallel_6b7b.ps1'
$started = Get-Date
Write-Host "[START] $($started.ToString('o')) - 2 streams x 3 datasets (pubmedqa first), profile=$Profile" -ForegroundColor Cyan

$streams = @(
    @{ Model = '6b'; Gpu = 0 },
    @{ Model = '7b'; Gpu = 1 }
)

$procs = foreach ($s in $streams) {
    $argList = @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$scriptPath`"",
        '-Stream', $s.Model, '-Gpu', "$($s.Gpu)", '-Profile', $Profile
    )
    Start-Process -FilePath 'powershell.exe' -ArgumentList $argList `
        -WorkingDirectory $root -PassThru -NoNewWindow
}

$procs | Wait-Process

foreach ($p in $procs) {
    Write-Host "[DONE] stream PID=$($p.Id) exit=$($p.ExitCode)"
}

& python scripts/collect_results.py --src results --out results_summary --pattern $pattern

Write-Host "[SUMMARY] $(Get-Date -Format o) elapsed=$((Get-Date) - $started)" -ForegroundColor Cyan
Write-Host "Logs: $logRoot | Summaries: results_summary/" -ForegroundColor Cyan
