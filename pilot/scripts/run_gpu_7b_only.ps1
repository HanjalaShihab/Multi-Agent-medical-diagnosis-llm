<#
.SYNOPSIS
    Fast 7B-only sweep: PubMedQA on GPU 1, support datasets on GPU 0.

.DESCRIPTION
    Parent mode (no -Lane) starts two child PowerShell processes with
    -NoNewWindow, so both progress streams appear live in the same VS Code
    terminal. Per-run logs are also written under logs/gpu_7b_only/<lane>/.

    Lanes:
      pubmed  -> GPU 1 -> gpu_fast_7b_pubmedqa (FULL 300 cases, all 7 cells)
      support -> GPU 0 -> gpu_fast_7b_medqa, gpu_fast_7b_medmcqa
                          (pre-registered support cells H1,H4,H5,SYC)

    Every config runs with --resume. If interrupted, rerun the same one-liner.

    The old run_gpu_parallel_6b7b.ps1 is kept unchanged for the later 6B run.

    Usage (from pilot/):
        powershell -ExecutionPolicy Bypass -File .\scripts\run_gpu_7b_only.ps1
#>
[CmdletBinding()]
param(
    [ValidateSet('pubmed', 'support')]
    [string]$Lane,

    [int]$Gpu = 1,

    [ValidateSet('All', 'Fast')]
    [string]$Profile = 'Fast'
)

$ErrorActionPreference = 'Continue'
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$prefix      = if ($Profile -eq 'Fast') { 'gpu_fast' } else { 'gpu' }
$pubmedSet   = @('pubmedqa')
$supportSet  = @('medqa', 'medmcqa')
$logRoot     = Join-Path $root 'logs/gpu_7b_only'

# ---------------------------------------------------------------- child mode
if ($Lane) {
    $env:CUDA_VISIBLE_DEVICES = "$Gpu"
    $env:HF_HUB_OFFLINE = '1'
    $env:TRANSFORMERS_OFFLINE = '1'
    $env:PYTHONUNBUFFERED = '1'

    $datasets = if ($Lane -eq 'pubmed') { $pubmedSet } else { $supportSet }
    $laneLogDir = Join-Path $logRoot $Lane
    New-Item -ItemType Directory -Force -Path $laneLogDir | Out-Null

    Write-Host "[LANE] $Lane on GPU $Gpu - profile=$Profile - $(Get-Date -Format o)"

    foreach ($d in $datasets) {
        $name = "${prefix}_7b_${d}"
        $cfg  = "configs/$name.yaml"
        $log  = Join-Path $laneLogDir "$name.log"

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
    throw "Another bts_audit run is still active (PID(s): $($running.ProcessId -join ', ')). Stop it first, then rerun; --resume will continue from saved records."
}

$allDatasets = $pubmedSet + $supportSet
foreach ($d in $allDatasets) {
    if (-not (Test-Path "data/cases/${d}_300.jsonl")) {
        throw "Missing data/cases/${d}_300.jsonl. Prepare the case files first."
    }
    if (-not (Test-Path "configs/${prefix}_7b_${d}.yaml")) {
        throw "Missing configs/${prefix}_7b_${d}.yaml. Generate configs first."
    }
}

New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
$scriptPath = Join-Path $PSScriptRoot 'run_gpu_7b_only.ps1'
$started = Get-Date
Write-Host "[START] $($started.ToString('o')) - 7B only, 2 lanes, profile=$Profile" -ForegroundColor Cyan
Write-Host "  pubmed  GPU1: $($pubmedSet -join ', ') [FULL 300 cases / 7 cells]" -ForegroundColor Cyan
Write-Host "  support GPU0: $($supportSet -join ', ') [H1,H4,H5,SYC]" -ForegroundColor Cyan

$streams = @(
    @{ Lane = 'pubmed';  Gpu = 1 },
    @{ Lane = 'support'; Gpu = 0 }
)

$procs = foreach ($s in $streams) {
    $argList = @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$scriptPath`"",
        '-Lane', $s.Lane, '-Gpu', "$($s.Gpu)", '-Profile', $Profile
    )
    Start-Process -FilePath 'powershell.exe' -ArgumentList $argList `
        -WorkingDirectory $root -PassThru -NoNewWindow
}

$procs | Wait-Process

foreach ($p in $procs) {
    Write-Host "[DONE] lane PID=$($p.Id) exit=$($p.ExitCode)"
}

& python scripts/collect_results.py --src results --out results_summary --pattern "${prefix}_7b_*"

Write-Host "[SUMMARY] $(Get-Date -Format o) elapsed=$((Get-Date) - $started)" -ForegroundColor Cyan
Write-Host "Logs: $logRoot | Summaries: results_summary/" -ForegroundColor Cyan
