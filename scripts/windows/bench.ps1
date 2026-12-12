<#
.SYNOPSIS
  Like-for-like MiniInfer vs llama.cpp benchmark on Windows. A thin wrapper around
  scripts\fair_bench.py (Python 3, standard library only), which writes raw JSON to
  results\raw\<windows_cpu|windows_cuda>\fair_<time>\.

.DESCRIPTION
  Prerequisites:
    * MiniInfer built by scripts\windows\build_test.ps1 (CPU: target\release\mininfer.exe;
      CUDA: target\cuda\release\mininfer.exe, and %CUDA_PATH%\bin on PATH).
    * The model: scripts\windows\fetch_model.ps1.
    * Optional comparison: llama.cpp's llama-bench.exe from an official release zip
      (https://github.com/ggml-org/llama.cpp/releases: "win-cpu-x64" for CPU, "win-cuda-12.4-x64"
      plus the matching cudart zip for CUDA). Pass its path with -LlamaBench.
  Both engines run on the same GGUF with f16 KV, ubatch 512, greedy decoding, and on CPU the
  same thread count (-Threads, default: number of physical cores).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\windows\bench.ps1
  powershell -ExecutionPolicy Bypass -File scripts\windows\bench.ps1 -LlamaBench C:\llama-cpu\llama-bench.exe
  powershell -ExecutionPolicy Bypass -File scripts\windows\bench.ps1 -Cuda -LlamaBench C:\llama-cuda\llama-bench.exe
#>
param(
    [switch]$Cuda,
    [string]$LlamaBench,
    [int]$Threads = 0,
    [string]$Prompts = '128,512,1024,2048',
    [int]$Runs = 5,
    [int]$Rounds = 2,
    [switch]$Quick
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root

$py = if (Get-Command py -ErrorAction SilentlyContinue) { 'py' } elseif (Get-Command python -ErrorAction SilentlyContinue) { 'python' } else { throw 'Python 3 not found (https://www.python.org/downloads/ or `winget install Python.Python.3.12`)' }
if ($Threads -le 0) { $Threads = (Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum }
if ($Quick) { $Prompts = '128,512'; $Runs = 3; $Rounds = 1 }

$backend = if ($Cuda) { 'cuda' } else { 'cpu' }
$exe = if ($Cuda) { 'target\cuda\release\mininfer.exe' } else { 'target\release\mininfer.exe' }
if (-not (Test-Path $exe)) { throw "$exe not found: run scripts\windows\build_test.ps1$(if ($Cuda) { ' -Cuda' }) first" }
if ($Cuda) {
    if (-not $env:CUDA_PATH) { throw 'CUDA_PATH not set' }
    $env:PATH = (Join-Path $env:CUDA_PATH 'bin') + ';' + $env:PATH
}
$engines = @('--engine', "mininfer:${backend}:$exe")
if ($LlamaBench) {
    if (-not (Test-Path $LlamaBench)) { throw "llama-bench not found at $LlamaBench" }
    $engines += @('--engine', "llamacpp:${backend}:$LlamaBench")
}
$extra = @()
if (-not $Cuda -and $LlamaBench) { $extra += '--llama-cpu-dev-none' }

& $py scripts\fair_bench.py --env "windows_$backend" @engines --threads $Threads --prompts $Prompts --runs $Runs --rounds $Rounds @extra
if ($LASTEXITCODE -ne 0) { throw "fair_bench.py failed (exit $LASTEXITCODE)" }
