<#
.SYNOPSIS
  Clean-machine CPU A/B of MiniInfer's KVCacheX paged decode (ENGINEERING_LOG.md E24-E26):
  native contiguous cache vs KVCacheX paged decode, f32 and f16 KV, rayon pool vs Candle pool.
  Installs nothing. Status of these results until run: UNTESTED.

.DESCRIPTION
  Builds `--features kvcachex` into target\kvx, then for -Rounds rounds runs, in an order rotated
  per round, one process per configuration:
    rayon-f32   MININFER_PAGED_POOL=rayon, --kv-dtype f32   (pre-E24 thread pool)
    candle-f32  MININFER_PAGED_POOL=candle, --kv-dtype f32
    candle-f16  MININFER_PAGED_POOL=candle, --kv-dtype f16  (E26)
  Each process: `mininfer bench --scenario cache-decode-ab` (native and paged alternate per round
  inside the process, prefill done once, every measured request reuses exactly n-1 tokens and
  decodes -Gen tokens). Prompt lengths must be 1 mod 16.
  Close other applications first. Raw JSON and logs: results\raw\windows_cpu\paged_decode_ab_<time>\.
  Summarise with: python scripts\eng\summarize_paged_decode_ab.py <that directory>

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\windows\bench_paged_decode_ab.ps1
  powershell -ExecutionPolicy Bypass -File scripts\windows\bench_paged_decode_ab.ps1 -Threads 8 -Rounds 5
#>
param([int]$Rounds = 3, [int]$Gen = 64, [string]$Ctx = '513,1025,1985', [int]$Threads = 0)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$model = 'models\smollm2-360m-instruct-q8_0.gguf'
if (-not (Test-Path $model)) { throw "missing ${model}: run scripts\windows\fetch_model.ps1 first" }
# Relative to the repository root (the working directory): Start-Process joins arguments
# without quoting, so absolute paths containing spaces would break.
$out = "results\raw\windows_cpu\paged_decode_ab_" + (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
New-Item -ItemType Directory -Force -Path $out | Out-Null
git rev-parse HEAD | Out-File (Join-Path $out 'commit.txt')

cargo build --release --locked --features kvcachex --target-dir target\kvx --bin mininfer
if ($LASTEXITCODE -ne 0) { throw 'build failed' }
$bin = 'target\kvx\release\mininfer.exe'
$maxCtx = ([int[]]($Ctx -split ',') | Measure-Object -Maximum).Maximum + $Gen + 16
$configs = @(
  @{ label = 'rayon-f32';  pool = 'rayon';  kv = 'f32' },
  @{ label = 'candle-f32'; pool = 'candle'; kv = 'f32' },
  @{ label = 'candle-f16'; pool = 'candle'; kv = 'f16' }
)
$threadArgs = @()
if ($Threads -gt 0) { $threadArgs = @('--threads', "$Threads") }
for ($r = 0; $r -lt $Rounds; $r++) {
  for ($j = 0; $j -lt $configs.Count; $j++) {
    $c = $configs[($j + $r) % $configs.Count]
    Write-Host "== round $r config $($c.label) $(Get-Date -Format HH:mm:ss)"
    $env:MININFER_PAGED_POOL = $c.pool
    $name = "$($c.label)_r$r"
    # stderr goes to its own file: in Windows PowerShell 5.1, `2>&1` on a native command under
    # ErrorActionPreference=Stop turns the first stderr line into a terminating error.
    $p = Start-Process -FilePath $bin -NoNewWindow -Wait -PassThru `
      -RedirectStandardOutput (Join-Path $out "$name.txt") -RedirectStandardError (Join-Path $out "$name.err") `
      -ArgumentList (@('bench', '--model', $model, '--scenario', 'cache-decode-ab', '--prompt-tokens', $Ctx,
        '--gen-tokens', "$Gen", '--runs', '3', '--warmup', '1', '--max-ctx', "$maxCtx", '--kv-dtype', $c.kv,
        '--label', $c.label, '--out', (Join-Path $out "$name.json")) + $threadArgs)
    Get-Content (Join-Path $out "$name.txt")
    if ($p.ExitCode -ne 0) { Write-Warning "$name failed (exit $($p.ExitCode)); see $name.err" }
  }
}
Remove-Item Env:MININFER_PAGED_POOL
Write-Host "wrote $out"
