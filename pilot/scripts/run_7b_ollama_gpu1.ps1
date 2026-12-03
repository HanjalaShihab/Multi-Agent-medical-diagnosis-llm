<#
.SYNOPSIS
    Run the 7B audit on one GPU (default GPU 1) through a dedicated Ollama server.

.DESCRIPTION
    Starts its own `ollama serve` on a private port with CUDA_VISIBLE_DEVICES
    pinned to one card, so the model is loaded entirely on that GPU and never
    touches the other one. Waits for the server, runs the harness with --resume,
    then copies shareable metrics into results_summary/.

    The server is stopped again at the end unless -KeepServer is given. Your
    normal Ollama app on 11434 is never touched.

    Usage (from pilot/):
        powershell -ExecutionPolicy Bypass -File .\scripts\run_7b_ollama_gpu1.ps1
        powershell -ExecutionPolicy Bypass -File .\scripts\run_7b_ollama_gpu1.ps1 -Limit 100
        powershell -ExecutionPolicy Bypass -File .\scripts\run_7b_ollama_gpu1.ps1 -Bench
#>
[CmdletBinding()]
param(
    [string]$Config = 'gpu_7b_ollama_gpu1',
    [int]$Gpu = 1,
    [int]$Port = 11435,
    [string]$Cells = '',
    [int]$Limit = 0,
    [switch]$Bench,
    [switch]$KeepServer
)

$ErrorActionPreference = 'Continue'
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$py = Join-Path $root '.venv/Scripts/python.exe'
if (-not (Test-Path $py)) { throw "Missing $py." }

$ollama = (Get-Command ollama -ErrorAction SilentlyContinue).Source
if (-not $ollama) { throw "ollama is not on PATH." }

$logDir = Join-Path $root 'logs/gpu_7b_ollama_gpu1'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$env:CUDA_VISIBLE_DEVICES = "$Gpu"
$env:OLLAMA_HOST = "127.0.0.1:$Port"
$env:OLLAMA_NUM_PARALLEL = '1'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
$env:PYTHONUNBUFFERED = '1'

$active = Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -match 'bts_audit\.cli run' -and $_.ProcessId -ne $PID }
if ($active) {
    throw "Another bts_audit run is active (PID(s): $($active.ProcessId -join ', ')). Stop it, then rerun; --resume continues."
}

# ---------------------------------------------------------------- server
$server = $null
$alreadyUp = $false
try {
    Invoke-RestMethod "http://127.0.0.1:$Port/api/tags" -TimeoutSec 2 | Out-Null
    $alreadyUp = $true
    Write-Host "[SRV] reusing server on port $Port" -ForegroundColor Cyan
} catch {
    Write-Host "[SRV] starting ollama serve on port $Port, GPU $Gpu only" -ForegroundColor Cyan
    $server = Start-Process -FilePath $ollama -ArgumentList 'serve' -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logDir 'server.out.log') `
        -RedirectStandardError (Join-Path $logDir 'server.err.log')
    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 1
        try {
            Invoke-RestMethod "http://127.0.0.1:$Port/api/tags" -TimeoutSec 2 | Out-Null
            $ready = $true
            break
        } catch { }
    }
    if (-not $ready) { throw "Ollama server on port $Port did not become ready; see $logDir/server.err.log" }
}

& cmd /c "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv 2>&1" | ForEach-Object { Write-Host "      $_" }

if ($Bench) {
    $benchLog = Join-Path $logDir 'bench.log'
    & cmd /c "`"$py`" scripts/bench_ollama_7b.py --host http://127.0.0.1:$Port 2>&1" | Tee-Object -FilePath $benchLog
    if (-not $KeepServer -and $server) { Stop-Process -Id $server.Id -Force }
    return
}

# ---------------------------------------------------------------- run
$cfg = "configs/$Config.yaml"
if (-not (Test-Path $cfg)) { throw "Missing $cfg." }

$runArgs = @('-m', 'bts_audit.cli', 'run', '--config', $cfg, '--resume')
if ($Cells) { $runArgs += @('--cells', $Cells) }
if ($Limit -gt 0) { $runArgs += @('--limit', "$Limit") }

$log = Join-Path $logDir "$Config.log"
$started = Get-Date
Write-Host "[RUN] $Config  $($started.ToString('o'))  log=$log" -ForegroundColor Cyan

& cmd /c "`"$py`" $($runArgs -join ' ') 2>&1" | Tee-Object -FilePath $log
$code = $LASTEXITCODE

if (-not $KeepServer -and $server) { Stop-Process -Id $server.Id -Force }

if ($code -ne 0) {
    Write-Host "[FAIL] exit=$code - see $log" -ForegroundColor Red
    return
}
Write-Host "[OK] finished in $((Get-Date) - $started)" -ForegroundColor Green

& cmd /c "`"$py`" scripts/collect_results.py --src results --out results_summary --pattern `"gpu_7b_ollama_gpu1_*`" 2>&1" | Out-Host
Write-Host "[SUMMARY] results/$Config | results_summary/" -ForegroundColor Cyan
