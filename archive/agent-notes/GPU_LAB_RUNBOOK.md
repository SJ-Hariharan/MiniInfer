# NVIDIA GPU lab runbook — 7 December 2026

## First hour

1. **Capture the machine and source.** In a native Developer PowerShell or Linux terminal, use the project script below. It creates a new timestamped `results/raw/...` directory with GPU/driver/toolkit, Rust/MSVC, model hashes, source and lockfile revisions, build environment, commands, raw logs and per-step exit codes plus `status.txt`. The script exits nonzero if any build or test fails.
2. **Reproduce MiniInfer's Q8_0 CUDA result, then f32.** Run `scripts/windows/lab_first_hour.ps1` or `scripts/lab/first_hour.sh`. It builds the isolated CUDA test binary first, runs `cuda_native_cache_matches_cpu_teacher_forced` alone in separate Q8_0 and `CANDLE_DEQUANTIZE_ALL=1` processes, then builds and runs the serial `kvcachex-cuda` CUDA integration suite in each mode. Build errors, test failures and not-started steps have distinct status files. It never changes tolerances. Review `*.log` for maximum logit error, argmax disagreement and non-finite counts.
3. **Run KVCacheX's CUDA host-tier correctness test** with the KVCacheX block below. The CUDA host-tier test has not yet been GPU-verified in its project evidence; preserve failures as results.

These scripts require a working CUDA build toolchain. MiniInfer's CUDA tests require the SmolLM2 model and tokenizer; KVCacheX real-model tests need its TinyStories files. Neither script downloads files or overwrites previous results.

## Source checkouts and pinned baseline

MiniInfer repository: <https://github.com/SJ-Hariharan/MiniInfer>, branch `miniinfer/gpu-lab-2026-12-07`. Starting source before lab-prep changes: `a2d329c1fe509249baa947b9e0e831325582b583`. KVCacheX repository: <https://github.com/SJ-Hariharan/KVCacheX>, branch `kvx/coherent-system`; MiniInfer's Cargo dependency remains pinned to `d873ebb7a82cda26e1c75f366011e00ef8ca7d0d` for this baseline.

Linux clean checkout:

```bash
git clone https://github.com/SJ-Hariharan/MiniInfer.git
cd MiniInfer
git fetch origin miniinfer/gpu-lab-2026-12-07
git checkout miniinfer/gpu-lab-2026-12-07
git rev-parse HEAD
source ./env.sh
cargo fetch --locked
./scripts/fetch_model.sh
./scripts/lab/first_hour.sh
```

Native Windows clean checkout (Developer PowerShell for VS 2022):

```powershell
git clone https://github.com/SJ-Hariharan/MiniInfer.git
Set-Location MiniInfer
git fetch origin miniinfer/gpu-lab-2026-12-07
git checkout miniinfer/gpu-lab-2026-12-07
git rev-parse HEAD
cargo fetch --locked
powershell -ExecutionPolicy Bypass -File scripts\windows\fetch_model.ps1
powershell -ExecutionPolicy Bypass -File scripts\windows\lab_first_hour.ps1
```

The scripts use offline Cargo mode and `target/cuda-check`. Run `source ./env.sh` on Linux; on Windows open a Developer PowerShell with `cl.exe` available and ensure `CUDA_PATH\bin` is on `PATH`. Verify the captured MiniInfer commit and `Cargo.lock` KVCacheX source before interpreting results.

## What to bring or pre-download

- MiniInfer's `models/smollm2-360m-instruct-q8_0.gguf`, SHA-256 `48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201`; `models/tokenizer.json`, SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`. Verify with `scripts/fetch_model.sh` on Linux/macOS or `scripts/windows/fetch_model.ps1` on Windows.
- KVCacheX TinyStories files from `scripts/fetch_tiny_models.sh`: `stories15M.bin` SHA-256 `cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a`; `tokenizer.bin` SHA-256 `50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361`.
- Rust toolchain pinned by each project's `rust-toolchain.toml`; Git; NVIDIA driver; CUDA Toolkit with `nvcc` and NVRTC. For native Windows also Visual Studio 2022 Build Tools with the C++ workload and Windows SDK. `where.exe cl` must work from the Developer PowerShell.
- For an offline lab, warm Cargo caches before travel (`cargo fetch --locked` in each clean checkout, including MiniInfer's pinned git dependency), or vendor dependencies in advance. Carry the matching `.cargo` cache/vendor data and model files. Keep the lockfiles and hashes with the files.

CPU tests can run without an NVIDIA driver, CUDA toolkit, or install permission. A prebuilt binary can run on a compatible NVIDIA driver without local `nvcc`, provided it was built elsewhere for a compatible CUDA runtime/GPU architecture and the driver/runtime libraries are available. Building MiniInfer's Candle CUDA feature requires `nvcc` at build time; no `nvcc` means no local CUDA build. KVCacheX standalone storage's CUDA runtime path may build without a toolkit, but the Candle CUDA integration and paged kernel still need the toolkit/NVRTC as described in its docs.

## After the reproduction

Run the full serial suites from the project's maintained validation docs. On MiniInfer, run both numerical modes with `--test-threads=1`; do not let a Q8 failure stop the f32 run. If correctness passes and time permits, use `scripts/fair_bench.py --prompts 128,2048 --kv f16` for a short paired benchmark. Keep the same model, tokenizer, KV precision, and binary; use a distinct `--env` label for Q8 and f32, and set `CANDLE_DEQUANTIZE_ALL=1` only for the f32 invocation. Do not present an invalid correctness mode as comparable performance. Compare contiguous and paged CUDA only if the feature builds and all associated checks pass. No sampler optimization or fused CUDA attention is in scope.

For KVCacheX, run storage, kernel, and Candle suites first, then storage/offload A/B and profiling. Revisit `--kv-blocks min --host-tier 0` against `--kv-blocks min --host-tier 64` under the same workload; the checked-in `scripts/kv_variants_bench.sh` uses this workload. Preserve each run in a new result directory. Do not interpret host-offload timing before its CUDA correctness test passes.

## KVCacheX block (first-hour step 3, then full suite and offload A/B)

KVCacheX branch `kvx/coherent-system`, commit **`8071990868044c5e560c800f648b07ba37fbeca1`** (implementation `f3c9c3a6ad052d9c9c10d9875f095ad513450630`; pushed). This is the host-tier revision under test; MiniInfer's own dependency pin stays `d873ebb7a82cda26e1c75f366011e00ef8ca7d0d`. Detail: KVCacheX `docs/lab-prep-2026-12-07.md`.

Its runners use `--offline` and default `CUDA_COMPUTE_CAP` to 75, so fetch crates once and set the real compute capability (`nvidia-smi --query-gpu=compute_cap --format=csv,noheader`, drop the dot, e.g. 8.9 -> 89).

Linux:

```bash
git clone https://github.com/SJ-Hariharan/KVCacheX.git && cd KVCacheX
git checkout 8071990868044c5e560c800f648b07ba37fbeca1
cargo fetch --locked && (cd integrations/candle && cargo fetch --locked)
./scripts/fetch_tiny_models.sh
DEVICE=0 CUDA_COMPUTE_CAP=89 ./scripts/run_lab_validation.sh   # host-tier test first, then storage, paged kernel vs CPU, Candle real model
```

Native Windows (Developer PowerShell for VS 2022):

```powershell
git clone https://github.com/SJ-Hariharan/KVCacheX.git; Set-Location KVCacheX
git checkout 8071990868044c5e560c800f648b07ba37fbeca1
cargo fetch --locked; Push-Location integrations\candle; cargo fetch --locked; Pop-Location
.\scripts\fetch_tiny_models.ps1
$env:CUDA_COMPUTE_CAP = "89"; .\scripts\run_lab_validation.ps1 -Device 0
```

Each step writes `results/gpu-validation/<gpu>-<utc>-<sha>/logs/<step>.log`, `steps.tsv` (exit codes) and `environment.txt`; later steps still run after a failure. Rerun only the host-tier test: `cargo test --locked -p kvcachex --features cuda --test gpu random_ops_on_device_with_host_tier_match_model -- --exact --test-threads=1 --nocapture`.

Offload A/B, only after the host-tier test passes (`revisit`, `--kv-blocks min`, `--host-tier 0` vs `64`, ABBA/BAAB order, raw JSON + log per arm with prefill latency, restored tokens, transfer bytes/time and output equality):

```bash
REPS=4 DEVICE=cuda ATTENTION=paged ./scripts/kv_variants_revisit_bench.sh
```

```powershell
.\scripts\kv_variants_revisit_bench.ps1 -Reps 4 -Device cuda -Attention paged
```

The CLI has no seed flag; the prompt trace is deterministic. Older full-suite runner: `scripts/run_gpu_validation.sh --quick|--full` (`GPU_VALIDATION.md`).

## Detailed references and evidence labels

- MiniInfer: [GPU_VALIDATION.md](../../GPU_VALIDATION.md), [known limitations](../../docs/known-limitations.md), [platform support](../../docs/platform-support.md), [experiment log](../../docs/experiment-log.md), [Windows build/test harness](../../scripts/windows/build_test.ps1), [fair benchmark](../../scripts/fair_bench.py), and the two first-hour scripts above.
- KVCacheX: [GPU_VALIDATION.md](https://github.com/SJ-Hariharan/KVCacheX/blob/kvx/coherent-system/GPU_VALIDATION.md), [Windows NVIDIA guide](https://github.com/SJ-Hariharan/KVCacheX/blob/kvx/coherent-system/docs/windows-nvidia.md), and [GPU validation script](https://github.com/SJ-Hariharan/KVCacheX/blob/kvx/coherent-system/scripts/run_gpu_validation.sh).

**Local CPU-verified:** report only CPU results reproduced on this Mac, including model tests when run. **Historical GPU evidence:** Windows RTX 4070 Laptop / CUDA 12.8 E23 and the separate MiniInfer Kaggle T4 evidence in `GPU_VALIDATION.md`; they do not validate tomorrow's machine. **Pending lab verification:** all CUDA behavior on the college GPU, including whether the 3.3196 Q8_0 failure reproduces and the KVCacheX CUDA host-tier path.
