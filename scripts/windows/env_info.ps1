<#
.SYNOPSIS
  Reports what a Windows machine has for building and running MiniInfer (CPU and NVIDIA CUDA).
  Read-only: installs nothing, changes no settings, writes no file unless -Out is given.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\windows\env_info.ps1
  powershell -ExecutionPolicy Bypass -File scripts\windows\env_info.ps1 -Out results\raw\windows_cpu\environment.txt

  No user name or computer name is printed. Review the output before sharing it.
#>
param([string]$Out)

$ErrorActionPreference = 'Continue'
$lines = New-Object System.Collections.Generic.List[string]
function Say([string]$s) { $lines.Add($s); Write-Output $s }
function Section([string]$name, [scriptblock]$body) {
    Say "== $name"
    try {
        $r = & $body 2>&1 | Out-String
        if ([string]::IsNullOrWhiteSpace($r)) { Say '(none)' } else { Say $r.TrimEnd() }
    } catch { Say "unavailable: $($_.Exception.Message)" }
}
function Has([string]$cmd) { [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }

Section 'OS' {
    $os = Get-CimInstance Win32_OperatingSystem
    "$($os.Caption) $($os.Version) build $($os.BuildNumber) $($os.OSArchitecture)"
}
Section 'CPU' {
    Get-CimInstance Win32_Processor |
        ForEach-Object { "$($_.Name.Trim()): $($_.NumberOfCores) cores, $($_.NumberOfLogicalProcessors) threads" }
}
Section 'RAM' {
    $cs = Get-CimInstance Win32_ComputerSystem
    $os = Get-CimInstance Win32_OperatingSystem
    '{0:N1} GiB total, {1:N1} GiB free' -f ($cs.TotalPhysicalMemory / 1GB), ($os.FreePhysicalMemory * 1KB / 1GB)
}
Section 'NVIDIA GPU (nvidia-smi)' {
    if (Has 'nvidia-smi') {
        nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap,pstate --format=csv
        (nvidia-smi | Select-String 'CUDA Version') -replace '\s+', ' '
    } else { 'nvidia-smi not found (no NVIDIA driver on PATH)' }
}
Section 'CUDA toolkit (nvcc)' {
    if (Has 'nvcc') { nvcc --version | Select-Object -Last 2 } else { 'nvcc not on PATH' }
}
Section 'CUDA_PATH / CUDA_COMPUTE_CAP' {
    "CUDA_PATH=$env:CUDA_PATH"
    "CUDA_COMPUTE_CAP=$env:CUDA_COMPUTE_CAP"
    Get-ChildItem env: | Where-Object { $_.Name -like 'CUDA_PATH_V*' } | ForEach-Object { "$($_.Name)=$($_.Value)" }
}
Section 'CUDA runtime DLLs on PATH' {
    foreach ($dll in 'nvcuda.dll', 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll', 'curand64_10.dll', 'nvrtc64_120_0.dll') {
        $hit = (Get-Command $dll -ErrorAction SilentlyContinue | Select-Object -First 1).Source
        if ($hit) { "$dll -> found" } else { "$dll -> NOT FOUND" }
    }
}
Section 'MSVC C/C++ compiler (cl.exe)' {
    if (Has 'cl') { (cl 2>&1 | Select-Object -First 1) } else {
        'cl.exe not on PATH (use the "x64 Native Tools" / "Developer PowerShell for VS" prompt)'
    }
}
Section 'Visual Studio installations (vswhere)' {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path $vswhere) {
        & $vswhere -products * -format value -property displayName
        & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -format value -property installationVersion |
            ForEach-Object { "C++ x64 build tools: $_" }
    } else { 'vswhere not found (no Visual Studio / Build Tools installed)' }
}
Section 'Rust' {
    if (Has 'rustup') { rustup --version 2>$null; rustup show active-toolchain 2>$null } else { 'rustup not found' }
    if (Has 'rustc') { rustc -vV } else { 'rustc not found' }
    if (Has 'cargo') { cargo --version } else { 'cargo not found' }
}
Section 'Python (for scripts\fair_bench.py)' {
    if (Has 'py') { py --version } elseif (Has 'python') { python --version } else { 'python not found' }
}
Section 'llama.cpp (llama-bench)' {
    if (Has 'llama-bench') { llama-bench --version 2>&1 | Select-Object -Last 2 } else { 'llama-bench not on PATH' }
}
Section 'WSL (informational only; not required)' {
    if (Has 'wsl') { wsl --status 2>&1 | Select-Object -First 4 } else { 'wsl not installed' }
}

if ($Out) {
    $dir = Split-Path -Parent $Out
    if ($dir) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    $lines | Set-Content -Encoding utf8 $Out
    Write-Output "wrote $Out"
}
