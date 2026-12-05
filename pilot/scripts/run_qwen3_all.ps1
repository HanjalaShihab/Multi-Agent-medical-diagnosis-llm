<#
.SYNOPSIS
    Qwen3-8B and Qwen3-4B on the three chosen datasets, one model per GPU.

.DESCRIPTION
    Parent mode starts two child PowerShell processes with -NoNewWindow, so
    progress from both models is interleaved live in the same VS Code terminal.
    Per-run copies go to logs/qwen3_all/<lane>/.

    Lane 8b  -> GPU 1 -> qwen3_8b_pubmedqa, qwen3_8b_medqa, qwen3_8b_medmcqa
    Lane 4b  -> GPU 0 -> qwen3_4b_pubmedqa, qwen3_4b_medqa, qwen3_4b_medmcqa

    PubMedQA is full (300 cases, H0-H5/SYC). MedQA/MedMCQA use H1,H4,H5,SYC.
    Every config runs with --resume. This script does NOT touch any existing
    gpu_fast_* config or result directory used by other running jobs.

    NOTE: Do not launch while another bts_audit run is active. The preflight
    below will refuse; wait for it to finish, then rerun this same one-liner.

    Usage (from pilot/):
        powershell -ExecutionPolicy Bypass -File .\scripts\run_qwen3_all.ps1
#>
[CmdletBinding()]
param(
    [ValidateSet('8b', '4b')]
    [string]$Lane,

    [int]$Gpu = 1
)

$ErrorActionPreference = 'Continue'
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$datasets = @('pubmedqa', 'medqa', 'medmcqa')
$models   = @('8b', '4b')
$logRoot  = Join-Path $root 'logs/qwen3_all'

# ---------------------------------------------------------------- child mode
if ($Lane) {
    $env:CUDA_VISIBLE_DEVICES = "$Gpu"
    $env:PYTHONUNBUFFERED = '1'
    # Deliberately NOT setting HF_HUB_OFFLINE: Qwen3 weights must be downloadable
    # on the first run.

    $laneLogDir = Join-Path $logRoot $Lane
    New-Item -ItemType Directory -Force -Path $laneLogDir | Out-Null

    Write-Host "[LANE] qwen3-$Lane on GPU $Gpu - $(Get-Date -Format o)"

    foreach ($d in $datasets) {
        $name = "qwen3_${Lane}_${d}"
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
    throw "Another bts_audit run is still active (PID(s): $($running.ProcessId -join ', ')). Wait for it to finish, then rerun this command; --resume will continue from saved records."
}

foreach ($d in $datasets) {
    if (-not (Test-Path "data/cases/${d}_300.jsonl")) {
        throw "Missing data/cases/${d}_300.jsonl. Prepare case files first."
    }
    foreach ($m in $models) {
        if (-not (Test-Path "configs/qwen3_${m}_${d}.yaml")) {
            throw "Missing configs/qwen3_${m}_${d}.yaml. Run scripts/make_qwen3_configs.py first."
        }
    }
}

New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
$scriptPath = Join-Path $PSScriptRoot 'run_qwen3_all.ps1'
$started = Get-Date
Write-Host "[START] $($started.ToString('o')) - Qwen3 8B + 4B, 3 datasets each" -ForegroundColor Cyan
Write-Host "  GPU 1: qwen3-8B (pubmedqa -> medqa -> medmcqa)" -ForegroundColor Cyan
Write-Host "  GPU 0: qwen3-4B (pubmedqa -> medqa -> medmcqa)" -ForegroundColor Cyan

$streams = @(
    @{ Lane = '8b'; Gpu = 1 },
    @{ Lane = '4b'; Gpu = 0 }
)

$procs = foreach ($s in $streams) {
    $argList = @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$scriptPath`"",
        '-Lane', $s.Lane, '-Gpu', "$($s.Gpu)"
    )
    Start-Process -FilePath 'powershell.exe' -ArgumentList $argList `
        -WorkingDirectory $root -PassThru -NoNewWindow
}

$procs | Wait-Process

foreach ($p in $procs) {
    Write-Host "[DONE] lane PID=$($p.Id) exit=$($p.ExitCode)"
}

& python scripts/collect_results.py --src results --out results_summary --pattern 'qwen3_*'

Write-Host "[SUMMARY] $(Get-Date -Format o) elapsed=$((Get-Date) - $started)" -ForegroundColor Cyan
Write-Host "Logs: $logRoot | Summaries: results_summary/" -ForegroundColor Cyan
