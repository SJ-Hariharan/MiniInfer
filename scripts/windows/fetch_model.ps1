<#
.SYNOPSIS
  Downloads the validated model files into models\ and verifies their SHA-256 (the Windows
  equivalent of scripts/fetch_model.sh). Files already present with the right hash are kept.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\windows\fetch_model.ps1
  powershell -ExecutionPolicy Bypass -File scripts\windows\fetch_model.ps1 -Model llama32
#>
param([ValidateSet('smollm2', 'llama32')][string]$Model = 'smollm2')

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is very slow with the progress bar
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$models = Join-Path $root 'models'
New-Item -ItemType Directory -Force -Path $models | Out-Null

# Same URLs and hashes as scripts/fetch_model.sh (keep the two in sync).
$files = @{
    smollm2   = @(
        @('https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf',
          'smollm2-360m-instruct-q8_0.gguf', '48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201'),
        @('https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/tokenizer.json',
          'tokenizer.json', '9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c')
    )
    llama32   = @(
        @('https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf',
          'Llama-3.2-1B-Instruct-Q8_0.gguf', '432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3'),
        @('https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/main/tokenizer.json',
          'llama-3.2-tokenizer.json', '6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b')
    )
}

foreach ($f in $files[$Model]) {
    $url, $name, $want = $f
    $dest = Join-Path $models $name
    if (Test-Path $dest) {
        $got = (Get-FileHash -Algorithm SHA256 $dest).Hash.ToLower()
        if ($got -eq $want) { Write-Output "ok (cached) $dest"; continue }
        Write-Warning "sha256 mismatch for existing $dest; re-downloading"
    }
    $part = "$dest.part"
    Invoke-WebRequest -Uri $url -OutFile $part -UseBasicParsing
    $got = (Get-FileHash -Algorithm SHA256 $part).Hash.ToLower()
    if ($got -ne $want) {
        Remove-Item $part
        throw "sha256 mismatch for ${url}: got $got, want $want"
    }
    Move-Item -Force $part $dest
    Write-Output "ok $dest"
}
