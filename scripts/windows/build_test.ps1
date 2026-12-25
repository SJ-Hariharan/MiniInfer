<#
.SYNOPSIS
  Builds MiniInfer on native Windows and runs its tests. CPU by default; -Cuda builds and tests
  the NVIDIA backend. Installs nothing and changes no system setting (PATH changes are made
  only inside this PowerShell process).

.DESCRIPTION
  CPU (needs Rust via rustup and Visual Studio Build Tools with the C++ workload):
    1. cargo build --release
    2. cargo test --release                      (unit, fixture and CLI tests; no download)
    3. with -WithModel: cargo test --release -- --ignored --skip llama32_ --skip qwen25_ --skip qwen3_   (SmolLM2 tests;
       needs scripts\windows\fetch_model.ps1; the Llama-3.2 tests need -Model llama32 and
       cargo test --release --test second_model -- --ignored)

  -Cuda (additionally needs an NVIDIA driver and a CUDA 12.x toolkit; not 12.7, not 13.x):
    1. sets CUDA_COMPUTE_CAP from nvidia-smi when unset, puts %CUDA_PATH%\bin first on PATH
    2. cargo build --release --features cuda   (target dir target\cuda)
    3. cargo test --release --features cuda -- --test-threads=1   (all tests, including the CUDA
       vs CPU ones in tests\cuda.rs; needs the model)
    4. the CUDA tests again with CANDLE_DEQUANTIZE_ALL=1 (f32 weights, tight 1e-2 tolerance)
    5. one short `mininfer run --backend cuda` while nvidia-smi samples GPU utilisation, to show
       the work really runs on the GPU (a CPU fallback would show ~0% utilisation)
  A failing test step is recorded and the remaining steps still run, so one report shows every
  result; the script exits non-zero at the end if any step failed.

  Run it from a "Developer PowerShell for VS 2022" (or "x64 Native Tools") prompt so cl.exe is
  on PATH. Logs go to results\raw\<windows_cpu|windows_cuda>\build_<time>\.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\windows\build_test.ps1
  powershell -ExecutionPolicy Bypass -File scripts\windows\build_test.ps1 -WithModel
  powershell -ExecutionPolicy Bypass -File scripts\windows\build_test.ps1 -Cuda
#>
param([switch]$Cuda, [switch]$WithModel)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$envName = if ($Cuda) { 'windows_cuda' } else { 'windows_cpu' }
$logDir = Join-Path $root ("results\raw\$envName\build_" + (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ'))
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$summary = New-Object System.Collections.Generic.List[string]

$failed = New-Object System.Collections.Generic.List[string]

# -Continue: record a failure and carry on (used for test steps whose later siblings are still
# informative); otherwise stop.
function Step([string]$name, [string[]]$cargoArgs, [switch]$Continue) {
    $log = Join-Path $logDir "$name.log"
    Write-Output "== $name : cargo $($cargoArgs -join ' ')"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    # cargo writes progress to stderr; capture both streams in the log
    & cargo @cargoArgs *>&1 | Tee-Object -FilePath $log | Select-String -Pattern '^(test result|error|warning: unused|test .* FAILED)' | ForEach-Object { $_.Line }
    $code = $LASTEXITCODE
    $line = "{0,-28} exit {1}  ({2:N0} s)  log: {3}" -f $name, $code, $sw.Elapsed.TotalSeconds, (Resolve-Path -Relative $log)
    $summary.Add($line)
    if ($code -ne 0) {
        if ($Continue) { $failed.Add($name); return }
        $summary | ForEach-Object { Write-Output $_ }; throw "$name failed (exit $code); see $log"
    }
}

& (Join-Path $PSScriptRoot 'env_info.ps1') -Out (Join-Path $logDir 'environment.txt') | Out-Null
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { throw 'cargo not found: install Rust from https://rustup.rs (MSVC toolchain)' }
if (-not (Get-Command cl -ErrorAction SilentlyContinue)) {
    Write-Warning 'cl.exe is not on PATH. The tokenizers C dependency (oniguruma) and nvcc need it: run this from "Developer PowerShell for VS 2022".'
}

if (-not $Cuda) {
    Step 'build_cpu' @('build', '--release', '--locked')
    Step 'test_cpu' @('test', '--release', '--locked')
    if ($WithModel) {
        Step 'test_cpu_model' @('test', '--release', '--locked', '--', '--ignored', '--skip', 'llama32_', '--skip', 'qwen25_', '--skip', 'qwen3_', '--test-threads=1')
        $env:CANDLE_DEQUANTIZE_ALL = '1'
        try { Step 'test_cpu_model_f32' @('test', '--release', '--locked', '--', '--ignored', '--skip', 'llama32_', '--skip', 'qwen25_', '--skip', 'qwen3_', '--test-threads=1') }
        finally { Remove-Item Env:CANDLE_DEQUANTIZE_ALL }
    }
} else {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw 'nvidia-smi not found: no NVIDIA driver; CUDA cannot run here' }
    if (-not $env:CUDA_PATH) { throw 'CUDA_PATH is not set: install a CUDA 12.x toolkit (12.4-12.6, 12.8 or 12.9), then open a new prompt' }
    $env:PATH = (Join-Path $env:CUDA_PATH 'bin') + ';' + $env:PATH       # nvcc + runtime DLLs, this process only
    if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) { throw "nvcc not found under $env:CUDA_PATH\bin" }
    if (-not $env:CUDA_COMPUTE_CAP) {
        $cap = (nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim() -replace '\.', ''
        $env:CUDA_COMPUTE_CAP = $cap
        Write-Output "CUDA_COMPUTE_CAP=$cap (from nvidia-smi)"
    }
    $env:CARGO_TARGET_DIR = Join-Path $root 'target\cuda'
    $model = Join-Path $root 'models\smollm2-360m-instruct-q8_0.gguf'
    if (-not (Test-Path $model)) { throw 'model missing: run scripts\windows\fetch_model.ps1 first (the CUDA tests need it)' }
    Step 'build_cuda' @('build', '--release', '--locked', '--features', 'cuda')
    Step 'test_cuda' @('test', '--release', '--locked', '--features', 'cuda', '--', '--test-threads=1') -Continue
    $env:CANDLE_DEQUANTIZE_ALL = '1'
    try { Step 'test_cuda_f32' @('test', '--release', '--locked', '--features', 'cuda', '--test', 'cuda', '--', '--test-threads=1') -Continue }
    finally { Remove-Item Env:CANDLE_DEQUANTIZE_ALL }

    # End-to-end run on the GPU while sampling utilisation (detects a silent CPU fallback).
    $exe = Join-Path $env:CARGO_TARGET_DIR 'release\mininfer.exe'
    $samples = Join-Path $logDir 'nvidia_smi_during_run.csv'
    $smi = Start-Process -PassThru -NoNewWindow nvidia-smi -ArgumentList '--query-gpu=timestamp,utilization.gpu,memory.used', '--format=csv', '-lms', '200' -RedirectStandardOutput $samples
    try {
        & $exe run --backend cuda --model $model --tokenizer (Join-Path $root 'models\tokenizer.json') `
            --prompt 'Explain in three sentences what a KV cache is.' --max-tokens 128 --json 2>&1 |
            Tee-Object -FilePath (Join-Path $logDir 'run_cuda.log') | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "mininfer run --backend cuda failed; see $logDir\run_cuda.log" }
    } finally { Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue }
    $util = Import-Csv $samples | ForEach-Object { [int]($_.' utilization.gpu [%]' -replace '[^0-9]', '') }
    $mem = Import-Csv $samples | ForEach-Object { [int]($_.' memory.used [MiB]' -replace '[^0-9]', '') }
    $line = 'GPU during run: max utilisation {0}%, max memory used {1} MiB ({2} samples)' -f ($util | Measure-Object -Maximum).Maximum, ($mem | Measure-Object -Maximum).Maximum, $util.Count
    $summary.Add($line)
    if (($util | Measure-Object -Maximum).Maximum -lt 5) { $summary.Add('WARNING: GPU utilisation stayed below 5%: the run may not have used the GPU') }
}

Write-Output ''
Write-Output "Summary ($envName):"
$summary | ForEach-Object { Write-Output "  $_" }
$summary | Set-Content -Encoding utf8 (Join-Path $logDir 'summary.txt')
Write-Output "Logs: $logDir"
if ($failed.Count -gt 0) { throw ('failed steps: ' + ($failed -join ', ') + "; see $logDir") }
