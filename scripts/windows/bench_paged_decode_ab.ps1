<#
.SYNOPSIS
  Windows CPU threading A/B for MiniInfer decode (ENGINEERING_LOG.md L2, D-2026-12-08):
  native contiguous cache vs KVCacheX paged decode at several thread counts, plus one arm with a
  short Candle BarrierPool spin limit. Installs nothing. Status of these results until run: UNTESTED.

.DESCRIPTION
  Hypothesis under test: on 8P+16E cores the default thread count (all logical cores) is slower
  than fewer threads, because Candle's BarrierPool workers spin while rayon-run ops (softmax,
  RMSNorm, RoPE) want the same cores. Since 2026-12-08 the paged attention kernel always runs on
  the BarrierPool (E24 decided on an idle M1; the MININFER_PAGED_POOL switch is gone).

  Builds `--features kvcachex` into target\kvx, then for -Rounds rounds runs, in an order rotated
  per round, one process per configuration:
    t<N>        --threads N for each N in -ThreadList (0 = MiniInfer's default: all cores)
    t0-spin1k   default threads, CANDLE_BARRIER_POOL_SPIN_LIMIT=1000 (Candle default 25000)
  Each process: `mininfer bench --scenario cache-decode-ab` (native and paged alternate per round
  inside the process, prefill done once, every measured request reuses exactly n-1 tokens and
  decodes -Gen tokens). Prompt lengths must be 1 mod 16.
  Close other applications and plug in the charger first. Raw JSON and logs:
  results\raw\windows_cpu\threads_ab_<time>\.
  Summarise with: python scripts\eng\summarize_paged_decode_ab.py <that directory>
  Acceptance: a thread count is better only if its paged AND native tok/s medians beat t0 beyond
  the min-max spread of both; otherwise record "no change".

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\windows\bench_paged_decode_ab.ps1
  powershell -ExecutionPolicy Bypass -File scripts\windows\bench_paged_decode_ab.ps1 -ThreadList '0,8,12,16' -Rounds 5
#>
param([int]$Rounds = 3, [int]$Gen = 64, [string]$Ctx = '513,1025,1985', [string]$ThreadList = '0,8,16',
      [string]$Kv = 'f32')

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$model = 'models\smollm2-360m-instruct-q8_0.gguf'
if (-not (Test-Path $model)) { throw "missing ${model}: run scripts\windows\fetch_model.ps1 first" }
# Relative to the repository root (the working directory): Start-Process joins arguments
# without quoting, so absolute paths containing spaces would break.
$out = "results\raw\windows_cpu\threads_ab_" + (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
New-Item -ItemType Directory -Force -Path $out | Out-Null
git rev-parse HEAD | Out-File (Join-Path $out 'commit.txt')
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors |
  Out-File (Join-Path $out 'machine.txt')

cargo build --release --locked --features kvcachex --target-dir target\kvx --bin mininfer
if ($LASTEXITCODE -ne 0) { throw 'build failed' }
$bin = 'target\kvx\release\mininfer.exe'
$maxCtx = ([int[]]($Ctx -split ',') | Measure-Object -Maximum).Maximum + $Gen + 16
$configs = @()
foreach ($t in ([int[]]($ThreadList -split ','))) { $configs += @{ label = "t$t"; threads = $t; spin = '' } }
$configs += @{ label = 't0-spin1k'; threads = 0; spin = '1000' }
for ($r = 0; $r -lt $Rounds; $r++) {
  for ($j = 0; $j -lt $configs.Count; $j++) {
    $c = $configs[($j + $r) % $configs.Count]
    Write-Host "== round $r config $($c.label) $(Get-Date -Format HH:mm:ss)"
    if ($c.spin) { $env:CANDLE_BARRIER_POOL_SPIN_LIMIT = $c.spin } else { Remove-Item Env:CANDLE_BARRIER_POOL_SPIN_LIMIT -ErrorAction SilentlyContinue }
    $threadArgs = @()
    if ($c.threads -gt 0) { $threadArgs = @('--threads', "$($c.threads)") }
    $name = "$($c.label)_r$r"
    # stderr goes to its own file: in Windows PowerShell 5.1, `2>&1` on a native command under
    # ErrorActionPreference=Stop turns the first stderr line into a terminating error.
    $p = Start-Process -FilePath $bin -NoNewWindow -Wait -PassThru `
      -RedirectStandardOutput (Join-Path $out "$name.txt") -RedirectStandardError (Join-Path $out "$name.err") `
      -ArgumentList (@('bench', '--model', $model, '--scenario', 'cache-decode-ab', '--prompt-tokens', $Ctx,
        '--gen-tokens', "$Gen", '--runs', '3', '--warmup', '1', '--max-ctx', "$maxCtx", '--kv-dtype', $Kv,
        '--label', $c.label, '--out', (Join-Path $out "$name.json")) + $threadArgs)
    Get-Content (Join-Path $out "$name.txt")
    if ($p.ExitCode -ne 0) { Write-Warning "$name failed (exit $($p.ExitCode)); see $name.err" }
  }
}
Remove-Item Env:CANDLE_BARRIER_POOL_SPIN_LIMIT -ErrorAction SilentlyContinue
Write-Host "wrote $out"
