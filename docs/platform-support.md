# Platform support

What has been built and run where, and how to set up each platform. A platform counts as
verified only when MiniInfer itself built **and ran inference** there; compiling a dependency,
or compiling MiniInfer without running it, is listed as such.

## Status (2026-12-25)

| platform | backend | build | tests | inference | evidence |
|---|---|---|---|---|---|
| macOS arm64 (M1, 8 GB) | CPU | yes | all (default + model tests, both numeric modes) | yes | developer machine; [experiment log](experiment-log.md) |
| macOS arm64 (M1, 8 GB) | Metal | yes | all, including Metal kernel/model tests | yes | developer machine |
| macOS arm64 (GitHub runner) | CPU | CI | default + model tests | yes (model tests, CLI run) | `ci.yml` |
| Linux x86_64 (GitHub runner) | CPU | CI | default + model tests | yes (model tests, CLI run) | `ci.yml` |
| Linux x86_64 (Kaggle, AMD EPYC 7B12, AVX2) | CPU | yes | at `c79570c` (c34): all, both numeric modes, with real models; `verify-reuse` exact on three models | yes | [`results/raw/kaggle-cpu-2026-12-23/`](../results/raw/kaggle-cpu-2026-12-23/README.md) |
| Linux x86_64 + Tesla T4 (Kaggle, Colab) | CUDA | yes | 2026-12-25: quantized weights 28/28, `f32` weights 27/28 (batched decode over `f16` K/V is up to 4.5e-3 off single sequences, bound 1e-3) | yes, to 128K tokens on 8B | [GPU_VALIDATION.md](../GPU_VALIDATION.md), `results/raw/colab-t4-2026-12-25b/`, `results/gpu-validation/`, `results/raw/kaggle-t4-2026-12-22/`, `results/raw/colab-t4-2026-12-17/s27` |
| Windows x86_64 (GitHub runner) | CPU | CI (MSVC) | default + model tests | yes (model tests, CLI run) | `ci.yml` (Windows job runs the PowerShell scripts) |
| Windows 11 x86_64 (i9-14900HX laptop) | CPU | yes | all (default + SmolLM2 model tests, both numeric modes) | yes | [experiment log E23](experiment-log.md), `results/raw/windows_cpu/` |
| Windows 11 x86_64 + RTX 4070 Laptop GPU | CUDA 12.8 | yes (also compile-checked in CI, `cuda-windows.yml`) | f32 mode: 5/5; quantized: 4/5 (one test 3.32 vs bound 3.0) | yes; perplexity within 0.038% of llama.cpp | E23, `results/raw/windows_cuda/` |
| Windows + WSL2 | CUDA | not attempted | not run | not run | fallback only, see below |

Metal is not exercised by CI: GitHub's macOS runners are virtual machines and are not used for
GPU compute here. CUDA is never run in CI (no GPU on hosted runners).

Rows marked "CI" are only true for a commit whose CI run is green; check the badge or the
Actions tab of the commit you are looking at.

## macOS (Apple Silicon)

```bash
# Rust: https://rustup.rs (the toolchain pinned in rust-toolchain.toml is installed on first use)
cargo build --release --locked                                       # CPU
cargo build --release --locked --features metal --target-dir target/metal   # Metal
./scripts/fetch_model.sh                                             # 390 MB, sha256-verified
cargo test --release --locked                                        # no download needed
cargo test --release --locked -- --ignored --skip llama32_ --skip qwen25_ --skip qwen3_ --test-threads 1          # real-model tests
./target/metal/release/mininfer run --backend metal \
  --model models/smollm2-360m-instruct-q8_0.gguf --tokenizer models/tokenizer.json \
  --prompt "What is a KV cache?"
```

`env.sh` is only a convenience for the developer's machine (Homebrew rustup, project-local
`CARGO_HOME`); nothing requires it.

## Windows (native, x86_64)

Prerequisites, all from their official installers; nothing else is needed for the CPU build:

1. **Rust** from https://rustup.rs with the default `x86_64-pc-windows-msvc` toolchain.
2. **Visual Studio 2022 Build Tools** (or Visual Studio 2022) with the **"Desktop development
   with C++"** workload (MSVC + Windows SDK). The tokenizer's regex library (oniguruma) is C code
   compiled with `cl.exe`.
3. Optional: **Python 3** (for `scripts\fair_bench.py` benchmarks) and llama.cpp's
   `llama-bench.exe` from an official release zip for comparisons.

Open **"Developer PowerShell for VS 2022"**, then from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\env_info.ps1      # what is installed (read-only)
powershell -ExecutionPolicy Bypass -File scripts\windows\build_test.ps1    # build + default tests
powershell -ExecutionPolicy Bypass -File scripts\windows\fetch_model.ps1   # 390 MB, sha256-verified
powershell -ExecutionPolicy Bypass -File scripts\windows\build_test.ps1 -WithModel
.\target\release\mininfer.exe run --model models\smollm2-360m-instruct-q8_0.gguf `
  --tokenizer models\tokenizer.json --prompt "What is a KV cache?"
powershell -ExecutionPolicy Bypass -File scripts\windows\bench.ps1 -LlamaBench C:\path\to\llama-bench.exe
```

Windows-specific code: peak memory is the process's peak working set
(`K32GetProcessMemoryInfo`), CPU time comes from `GetProcessTimes`, physical memory from
`GlobalMemoryStatusEx` (`src/memory.rs`). Everything else is portable Rust. The Bash scripts in
`scripts/` are not needed on Windows; the PowerShell scripts in `scripts\windows\` and the
Python scripts cover environment inspection, model download, build and test, and benchmarks.

## Windows + NVIDIA CUDA (native; experimental)

Candle 0.11.1's CUDA backend links the CUDA toolkit's import libraries at build time
(`cudarc` 0.19.10 with `dynamic-linking`) and compiles its kernels with `nvcc`, which on Windows
needs MSVC's `cl.exe`. From the vendored sources:

- **CUDA toolkit 12.4 to 12.6, 12.8 or 12.9.** cudarc 0.19.10 has no binding for 12.7 (the build
  stops with "Unsupported cuda toolkit version"). CUDA 13.x on Windows currently fails in
  Candle's kernel build (huggingface/candle#3686, fix proposed, not in 0.11.1). Use 12.8 or later
  for RTX 50-series (sm_120).
- **VS 2022 Build Tools** with the C++ workload (nvcc's host compiler). NVIDIA's own support
  matrix decides which VS versions a given nvcc accepts.
- **`CUDA_COMPUTE_CAP`**: set automatically by `build_test.ps1 -Cuda` from `nvidia-smi`
  (for example `86` for an RTX 30-series card).
- **At run time** the CUDA DLLs (cuBLAS, cuBLASLt, cuRAND, NVRTC, cudart) must be found by the
  Windows loader: keep `%CUDA_PATH%\bin` on `PATH` (the scripts do this for their own process
  only; they never change the system `PATH` or copy DLLs).

```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\env_info.ps1        # check GPU, driver, nvcc, cl.exe
powershell -ExecutionPolicy Bypass -File scripts\windows\build_test.ps1 -Cuda
powershell -ExecutionPolicy Bypass -File scripts\windows\bench.ps1 -Cuda -LlamaBench C:\llama-cuda\llama-bench.exe
```

`build_test.ps1 -Cuda` builds with `--features cuda`, runs the CUDA correctness tests (CUDA vs
CPU logits on the real model; they **fail**, never skip, without a GPU) with quantized and with
f32 weights, then runs one generation with `--backend cuda` while sampling `nvidia-smi`, and
warns if GPU utilisation stays near zero. A failing test step is recorded and the later steps
still run; the script exits non-zero at the end.

Run once so far (E23): RTX 4070 Laptop GPU, driver 621.47, CUDA 12.8.1, VS 2022 Build Tools
17.14. Everything passed except one quantized-mode CUDA-vs-CPU comparison (3.32 vs its 3.0
bound; f32 mode agrees to 3e-4). The CUDA link prints `LNK4098: defaultlib 'LIBCMT' conflicts
with use of other libs`, which was harmless there. Run the tests through the script or cargo,
which serialises them. Several threads using one Candle CUDA device at once gave wrong results in
that run (see known limitations).
MiniInfer never falls back to the CPU silently: `--backend cuda` either opens CUDA device 0 or
exits with an error. Use `CUDA_VISIBLE_DEVICES` to pick another GPU. The optional
`kvcachex-cuda` feature additionally needs NVRTC at run time and has only been run on Linux.

What CI checks for Windows CUDA (`cuda-windows.yml`): a CUDA 12.6 toolkit subset is installed
on a GPU-less Windows runner and `cargo build --features cuda --all-targets` must succeed with
MSVC. That proves the build and link steps only; inference was checked on the RTX 4070 run above.

Git for Windows may check text files out with CRLF line endings. `.gitattributes` keeps the
perplexity corpus LF; in a clone made before that file existed, delete
`eval\ppl_corpus_v1.txt` and run `git checkout -- eval` (`mininfer perplexity` warns when its
input has CRLF).

If a Windows CUDA attempt fails, report which step failed (`results\raw\windows_cuda\build_*\`
holds the logs): a missing prerequisite (no `cl.exe`, unsupported toolkit version) is not a
MiniInfer defect; a compile error in MiniInfer's own code or a wrong result is.

## WSL2 (optional fallback only)

Not required and not tested. Consider it only if native Windows CUDA is blocked by a verified
toolkit or Candle problem and WSL2 is already installed. Inside an Ubuntu WSL2 distribution
with the NVIDIA WSL driver, the Linux instructions apply (`scripts/gpu_validation.py` is the
Linux CUDA validation used on Kaggle). Results from WSL2 must be labelled as WSL2, never as
native Windows; `scripts/fair_bench.py --env wsl2_cuda` keeps them separate.

## Linux (optional)

The CPU build and tests run in CI on Ubuntu. CUDA on Linux was validated on a Kaggle Tesla T4
with `scripts/gpu_validation.py` (see GPU_VALIDATION.md). Linux is not a required platform.
