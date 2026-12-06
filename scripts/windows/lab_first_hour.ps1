<# First-hour native Windows CUDA sequence. Run in Developer PowerShell for VS 2022. #>
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
$out = Join-Path $root "results\raw\windows_lab\lab_$stamp"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$env:CARGO_TARGET_DIR = Join-Path $root 'target\cuda-check'
if (-not $env:CUDA_COMPUTE_CAP -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    $cap = (nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim() -replace '\.', ''
    $env:CUDA_COMPUTE_CAP = $cap
}

& (Join-Path $PSScriptRoot 'env_info.ps1') -Out (Join-Path $out 'environment.txt') | Out-Null
$smi = if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { nvidia-smi -L 2>&1 | Out-String; nvidia-smi 2>&1 | Out-String } else { 'nvidia-smi unavailable' }
$nvcc = if (Get-Command nvcc -ErrorAction SilentlyContinue) { nvcc --version 2>&1 | Out-String } else { 'nvcc unavailable' }
$cl = if (Get-Command cl -ErrorAction SilentlyContinue) { where.exe cl 2>&1 | Out-String } else { 'cl.exe unavailable; use Developer PowerShell for VS 2022' }
$vswherePath = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vswhere = if (Test-Path $vswherePath) { & $vswherePath -latest -products '*' -property installationVersion 2>&1 | Out-String } else { 'vswhere unavailable' }
@(
    "UTC: $([DateTime]::UtcNow.ToString('o'))",
    "MiniInfer SHA: $(git rev-parse HEAD)",
    "KVCacheX lock pin:",
    (Select-String -Path Cargo.lock -Pattern 'source = "git\+https://github.com/SJ-Hariharan/KVCacheX' | Select-Object -First 1).Line,
    "Model/tokenizer hashes:",
    (Get-FileHash models\smollm2-360m-instruct-q8_0.gguf -Algorithm SHA256 | Format-List | Out-String),
    (Get-FileHash models\tokenizer.json -Algorithm SHA256 | Format-List | Out-String),
    "nvidia-smi:", $smi,
    "nvcc --version:", $nvcc,
    "rustc -V: $(rustc -V)", "cargo -V: $(cargo -V)",
    "CUDA_COMPUTE_CAP=$env:CUDA_COMPUTE_CAP", "CARGO_TARGET_DIR=$env:CARGO_TARGET_DIR",
    "where.exe cl:", $cl,
    "vswhere:", $vswhere,
    "Build env:", (Get-ChildItem Env: | Where-Object Name -Match '^(CARGO|CUDA|RUST|CANDLE|MININFER)_' | Sort-Object Name | Out-String)
) | Set-Content -Encoding utf8 (Join-Path $out 'environment.txt')

function Invoke-Logged([string]$name, [string[]]$CargoArgs) {
    "cargo $($CargoArgs -join ' ')" | Set-Content -Encoding utf8 (Join-Path $out "$name.command.txt")
    & cargo @CargoArgs *>&1 | Tee-Object -FilePath (Join-Path $out "$name.log") | Out-Null
    $rc = $LASTEXITCODE
    $rc | Set-Content -Encoding ascii (Join-Path $out "$name.exit")
    Write-Output ("{0,-42} exit {1}" -f $name, $rc)
    return $rc
}

$build = Invoke-Logged 'cuda-native-build' @('test', '--locked', '--offline', '--features', 'cuda', '--test', 'cuda', '--no-run')
if ($build -eq 0) {
    Invoke-Logged 'cuda-q8-isolated' @('test', '--locked', '--offline', '--features', 'cuda', '--test', 'cuda', 'cuda_native_cache_matches_cpu_teacher_forced', '--', '--exact', '--test-threads=1', '--nocapture') | Out-Null
    $old = $env:CANDLE_DEQUANTIZE_ALL
    $env:CANDLE_DEQUANTIZE_ALL = '1'
    try { Invoke-Logged 'cuda-f32-isolated' @('test', '--locked', '--offline', '--features', 'cuda', '--test', 'cuda', 'cuda_native_cache_matches_cpu_teacher_forced', '--', '--exact', '--test-threads=1', '--nocapture') | Out-Null }
    finally { if ($null -eq $old) { Remove-Item Env:CANDLE_DEQUANTIZE_ALL -ErrorAction SilentlyContinue } else { $env:CANDLE_DEQUANTIZE_ALL = $old } }
} else {
    'not-started: dedicated CUDA test build failed' | Set-Content (Join-Path $out 'cuda-q8-isolated.exit')
    'not-started: dedicated CUDA test build failed' | Set-Content (Join-Path $out 'cuda-f32-isolated.exit')
}

$build = Invoke-Logged 'suite-q8-build' @('test', '--locked', '--offline', '--features', 'kvcachex-cuda', '--test', 'cuda', '--no-run')
if ($build -eq 0) { Invoke-Logged 'suite-q8' @('test', '--locked', '--offline', '--features', 'kvcachex-cuda', '--test', 'cuda', '--', '--test-threads=1', '--nocapture') | Out-Null }
else { 'not-started: Q8 suite build failed' | Set-Content (Join-Path $out 'suite-q8.exit') }

$old = $env:CANDLE_DEQUANTIZE_ALL
$env:CANDLE_DEQUANTIZE_ALL = '1'
try {
    $build = Invoke-Logged 'suite-f32-build' @('test', '--locked', '--offline', '--features', 'kvcachex-cuda', '--test', 'cuda', '--no-run')
    if ($build -eq 0) { Invoke-Logged 'suite-f32' @('test', '--locked', '--offline', '--features', 'kvcachex-cuda', '--test', 'cuda', '--', '--test-threads=1', '--nocapture') | Out-Null }
    else { 'not-started: f32 suite build failed' | Set-Content (Join-Path $out 'suite-f32.exit') }
} finally { if ($null -eq $old) { Remove-Item Env:CANDLE_DEQUANTIZE_ALL -ErrorAction SilentlyContinue } else { $env:CANDLE_DEQUANTIZE_ALL = $old } }

Get-ChildItem $out -Filter '*.exit' | Sort-Object Name | ForEach-Object { "{0,-28} {1}" -f $_.BaseName, (Get-Content $_.FullName -Raw).Trim() } | Set-Content -Encoding utf8 (Join-Path $out 'status.txt')
Write-Output "Results: $out"
$failed = Get-ChildItem $out -Filter '*.exit' | Where-Object { (Get-Content $_.FullName -Raw).Trim() -match '^\d+$' -and [int](Get-Content $_.FullName -Raw) -ne 0 }
if ($failed) { exit 1 }
