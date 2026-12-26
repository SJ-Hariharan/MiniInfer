# GPU validation (NVIDIA CUDA)

This document describes how MiniInfer's CUDA path is validated, how to run that validation, and what
evidence a run produces.

## Purpose and rules

- NVIDIA CUDA validation is done in a Kaggle notebook on a free NVIDIA GPU, or with
  `scripts/gpu_validation.py` on any Linux host that has an NVIDIA GPU.
- CI never runs GPU code. The `cuda-compile` job in `.github/workflows/ci.yml` only compiles the CUDA
  paths inside NVIDIA's CUDA container; no GPU is attached.
- Metal or CPU results are never CUDA evidence. A benchmark or test on those backends says nothing
  about CUDA.
- Compilation alone is not a pass. Only a run that ends with `STATUS: PASS` (see "Status semantics")
  validates CUDA, and only for the hardware, driver and commit recorded in that run.

## Current status

**Latest: 2026-12-25 (Colab Tesla T4, driver 580.82.07), 2d011f5 with the changes of that day.** `tests/cuda.rs`: 28/28 with quantized weights and 27/28 with `CANDLE_DEQUANTIZE_ALL=1`: batched decoding over `f16` K/V is up to
4.5e-3 off single sequences, and the bound is 1e-3. That test failed in the same way on 2026-12-23 (s35, `results/raw/kaggle-t4-2026-12-22/s35`). Logs, scripts and planted faults: `results/raw/colab-t4-2026-12-25b/`. Not a formal
record under the rule above.

**Branch `eng/v0.5-phase3`, 2026-12-17 (s27, Colab Tesla T4, commit `b5d01e0`, driver
580.82.07, KVCacheX `c949b89`).**
- `tests/cuda.rs`: 23/23 with `CANDLE_DEQUANTIZE_ALL=0` and 23/23 with `=1`. That includes the Phase
  III kernel tests: `cuda_int8_kv_kernels_match_f64_reference`, `cuda_int8_kv_cache_matches_f16_cache`
  at the unchanged 3.0 bound, `cuda_int8_device_decode_matches_ordinary_int8_decode`, and both
  k-quant GEMV tests.
- KVCacheX reference-kernel subsets: 4/4 in both modes.
- The env-switch test.

This is evidence, not a formal record under the rule above: the counts are transcribed from the cell
output (`results/raw/colab-t4-2026-12-17/s27/cellA_notes.txt`), and the VM files were not kept.
The same-session A/Bs of the new kernels are s26 (Kaggle, `results/raw/kaggle-t4-2026-12-17/s26`).
Benchmarks: `archive/reports/phase3-report.md` §4.

**s28 (2026-12-20, Kaggle Tesla T4, commit run 385550222, MiniInfer `f4db7e3`, KVCacheX `6064bdb`).**
This run wrote its own record. It ran the KVCacheX `scripts/run_gpu_validation.sh --full`: PASS,
22 steps, 172 tests passed and 2 ignored, including `bench-formats` (108 cases). It also ran
MiniInfer long-context perplexity at 32K/64K/128K, with int8-vs-f16 agreement. Summary and source
sha256 values: `results/raw/kaggle-t4-2026-12-20/s28/README.md`. The repository copy is transcribed
from the Kaggle output; `agree.txt` is a byte copy.

**Release head of v0.2, 2026-12-11 (s18, commit `aac1c28`, KVCacheX `9baf876`): every stage passed.** Kaggle Tesla
T4, CUDA 13.0, driver 580.178.04, `scripts/kaggle/gpu_session.sh`. `tests/cuda.rs` 16/16 with
`CANDLE_DEQUANTIZE_ALL=0` and `=1`, the KVCacheX reference-kernel subsets 3/3 in both modes, the
env-switch test on the CUDA build, the speed probes, the llama.cpp comparison, an nsys decode breakdown,
KVCacheX `run_gpu_validation.sh --full` (PASS) and peak RAM/VRAM at 512/2048/4096 tokens. The files were
copied off the VM byte for byte (sha256 checked): `results/raw/kaggle-t4-2026-12-11/` (see `TRANSFER.md`).
The E36 A/B (s17) is in the same directory.

Earlier formal record: Kaggle Tesla T4 (CUDA 13.0, driver 580.178.04), 2026-11-30, commit 9e081eb: **STATUS: PASS**.
All 16 CUDA test runs pass (8 tests in Q8 and f32 modes): KVCacheX paged attention on the GPU
matches the native CUDA cache to <= 2.6e-4 logits (f32), CUDA matches CPU to <= 3.1e-4 (f32),
batched decode matches single-sequence decode token for token, and the greedy answer test passes.
Earlier runs (FAIL: link error; FAIL: model_runs_on_cuda hang, fixed in 7a30d57) are kept.
Record: results/gpu-validation/tesla-t4-20261130-053848-9e081eb3ed5c/.

CUDA support is "implemented and tested" on a Tesla T4 (one GPU model, one run).

**Later T4 sessions (2026-12-08/09, not formal records).** `scripts/kaggle/gpu_session.sh` ran on the
same Kaggle T4 model; its output was transcribed into `results/raw/kaggle-t4-2026-12-08/s1`–`s7`, and
the VM files were not retrieved. The 10 tests in `tests/cuda.rs` passed in both modes in every session
that reached the test stage. That includes `cuda_device_decode_matches_ordinary_decode` and, in s6/s7,
the current CUDA defaults (graph decode, fused projections, KVCacheX split-K). This is evidence, not a
validation record under the rule above. A `run_gpu_validation`-style record at the release commit is
still to do.

What has been checked so far:

- The CUDA code type-checks on a Mac using a stand-in `nvcc`.
- CI compiles the CUDA build in the `nvidia/cuda:12.4.1-devel-ubuntu22.04` container.

Neither step executes any CUDA kernel or touches a GPU.

## What is validated

### Build

`cargo build --release --locked --features kvcachex-cuda` enables three things (see `Cargo.toml`):

1. Candle's CUDA backend: `candle-core/cuda` and `candle-nn/cuda`, both `=0.11.1`.
2. KVCacheX device storage: K/V tensors live in KVCacheX `CudaKvStorage` on Candle's CUDA stream
   (`kvcachex` with the `cuda-api` feature).
3. KVCacheX's paged-attention kernel (`kvx-paged-attention`). The kernel source is compiled with
   NVRTC at run time, not at build time, so NVRTC must be available when the pool is created.

`kvcachex` and `kvx-paged-attention` are git dependencies on the same KVCacheX revision. The build
also needs `nvcc`. Candle's kernels are compiled for the compute capability in `CUDA_COMPUTE_CAP`,
which `scripts/gpu_validation.py` sets from `nvidia-smi`.

### Correctness tests: `tests/cuda.rs`

The file is compiled only with `--features cuda`. The module `kvx` is compiled only with
`--features kvcachex-cuda`. Tests run with `--test-threads=1`, since they share one GPU context
and the loaded models.

| Test | What it checks |
|---|---|
| `model_runs_on_cuda` | The model loads on CUDA device 0; prefill logits are produced on the CUDA device with shape `[vocab_size]`. |
| `cuda_native_cache_matches_cpu_teacher_forced` | CUDA native contiguous cache against the CPU reference, teacher-forced over 16 greedy tokens, prompt lengths 1, 17 and 130. |
| `cuda_incremental_decode_matches_uncached_reference` | Cached CUDA decode against `forward_uncached` over the full sequence (40-token prompt, 12 generated tokens). |
| `cuda_greedy_answer_is_sensible` | Greedy answer to "What is the capital of France? Answer in one sentence." (24 tokens) contains `Paris`. |
| `cuda_batched_decode_matches_single_sequence` | Batched decode (`max_batch` 3, four requests) against single-sequence greedy decode. The matching prefix length is printed; in f32 mode the token lists must be identical. Asserts that more than one sequence was active at once. |
| `kvx::cuda_kvcachex_paged_matches_native_cuda` | KVCacheX paged cache against the CUDA native cache, teacher-forced, prompt lengths 1, 15, 16, 17 and 130 (block size 16). Also asserts: no gather calls on the device path; paged-attention calls equal (generated tokens + 1) times `n_layer`; blocks used match the token count; all blocks are freed after the sequence is dropped; pool invariants hold. |
| `kvx::cuda_kvcachex_prefix_reuse_matches_fresh` | Prefix cache: a 70-token prompt is run twice; the second request must reuse 64 tokens (4 full blocks) and match the fresh run. |
| `kvx::cuda_kvcachex_batched_sequences_are_isolated` | Five requests with `max_batch` 3 on KVCacheX against the native batched run. Asserts no leaked blocks and pool invariants. |

The tests run in two numeric modes:

- Default (Q8_0 weights): `cargo test --release --locked --features kvcachex-cuda --test cuda -- --test-threads=1 --nocapture`
- f32 weights: the same command with `CANDLE_DEQUANTIZE_ALL=1` set.

### Tolerances

These are stated in the header of `tests/cuda.rs`. They were fixed before any GPU run and must not be
tuned to results.

| Mode | CUDA vs CPU reference | Same device (CUDA vs CUDA) |
|---|---|---|
| Default (quantized weights) | 3.0 logits, plus argmax agreement wherever the reference top-2 margin exceeds 3.0 | 3.0, with the same argmax rule |
| `CANDLE_DEQUANTIZE_ALL=1` (f32 weights) | 1e-2 | 1e-3 |

The quantized tolerance is the bound `tests/model_correctness.rs` uses for different evaluation orders
under Q8 activation quantization.

The tests fail, and never skip, when no CUDA device is available or when the model files are missing.
A CUDA run that silently tested nothing must not look green.

### Library unit tests

`cargo test --release --locked --features kvcachex-cuda --lib` runs the library unit tests for the same
build. These include the KVCacheX adapter tests on host storage and the paged-attention logic. They
are CPU-side tests of the CUDA build, not GPU correctness evidence on their own.

### Benchmarks

The benchmark binary is `target/release/mininfer bench --backend cuda`. Three benchmark jobs run:

| Job | Arguments (from `scripts/gpu_validation.py`) | Reports |
|---|---|---|
| `cache_ab` | `--scenario cache-ab --prompt-tokens 128,512,1024 --gen-tokens 64 --warmup 1 --max-ctx 1280` | Native cache and KVCacheX paged cache, single sequence: TTFT, prefill tok/s, decode tok/s. |
| `batch_contiguous` | `--scenario batch --cache contiguous --batch-sizes 1,2,4,8 --batch-requests 8 --prompt-tokens 128 --gen-tokens 64 --warmup 1 --max-ctx 256` | Multi-sequence decode, native contiguous cache. |
| `batch_kvcachex` | Same as above with `--cache kvcachex` | Multi-sequence decode, KVCacheX paged cache. |

Each job runs `--runs 5` rounds (`--runs 2` with `--quick`). Results are medians with min-max ranges.

Limitations recorded with the benchmark results:

- Peak GPU memory is whole-device usage sampled by `nvidia-smi` at about 10 Hz. It includes the CUDA
  context and any other process on the device, and short peaks can be missed.
- Timings include host-side sampling: one device-to-host logits copy per token, which also
  synchronizes the stream. Build time is excluded (it is in the `build-cuda` step).
- NVRTC compilation of the paged-attention kernel happens when the pool is created. The warm-up run is
  the only protection against it appearing in timed results.

## How to run on Kaggle

1. Use a Kaggle account that is phone-verified. Kaggle requires this for GPU and Internet access.
2. Create a notebook from `notebooks/kaggle_miniinfer_cuda_validation.ipynb`: use File > Import
   Notebook, or upload the file in the Kaggle notebook editor.
3. In the notebook settings, set **Accelerator** to **GPU**. The notebook uses whatever GPU Kaggle
   assigns and records its name. T4 and P100 are typical.
4. In the same settings, turn **Internet** on.
5. Choose **Run All**. The notebook runs three cells:
   - Cell 1 checks `nvidia-smi` and reachability of `github.com`, `huggingface.co`,
     `static.crates.io` and `static.rust-lang.org`. It clones the branch into `/kaggle/working/MiniInfer`
     and prints the commit.
   - Cell 2 runs `python3 -u scripts/gpu_validation.py` in the clone and streams its output.
   - Cell 3 packs `results/gpu-validation/` into a tarball.
6. The script then:
   - records the environment;
   - checks `nvcc` and the CUDA libraries;
   - downloads the model (SmolLM2-360M-Instruct Q8_0 GGUF, about 390 MB) and `tokenizer.json`, and
     verifies both sha256 sums;
   - installs rustup if `cargo` is missing, then the toolchain pinned in `rust-toolchain.toml`
     (1.99.1);
   - builds with `--features kvcachex-cuda` and builds the test binaries;
   - runs the CUDA tests in both numeric modes and the library tests;
   - runs the benchmarks.
7. A full run takes roughly 30 to 60 minutes, most of it compiling Candle's CUDA kernels.
8. When the run finishes, download `/kaggle/working/miniinfer-gpu-validation.tar.gz` from the Output
   panel. It contains `results/gpu-validation/<run directory>/`.

### Regenerating the notebook

Edit `scripts/make_kaggle_notebook.py`, not the `.ipynb`, then run:

```
python3 scripts/make_kaggle_notebook.py [--ref <branch>] [--commit <sha>]
```

- `--ref` defaults to `miniinfer/integrate-kvcachex`.
- `--repo` defaults to `https://github.com/SJ-Hariharan/MiniInfer`.
- `--commit` pins the notebook to a commit. The notebook then prints `STATUS: BLOCKED` and stops
  without running if the branch HEAD does not start with that SHA. Without `--commit`, the notebook
  accepts the tip of the ref.

## Running elsewhere

Any Linux host with:

- an NVIDIA driver (`nvidia-smi` must work);
- the CUDA toolkit, with `nvcc` and NVRTC. `libnvrtc` must be in `$CUDA_HOME/lib64`. `CUDA_HOME`
  defaults to `/usr/local/cuda`;
- Internet access to the same four hosts as above.

From the repository root:

```
python3 scripts/gpu_validation.py            # full run
python3 scripts/gpu_validation.py --quick    # 2 benchmark rounds instead of 5
python3 scripts/gpu_validation.py --skip-bench
```

The script uses only the Python standard library. With `--skip-bench` and all correctness tests
passing, the status is `PARTIAL`.

## Results layout

Each run writes to a new directory:

```
results/gpu-validation/<gpu>-<YYYYmmdd-HHMMSS>-<commit12>/
    environment.txt
    benchmark-summary.md
    benchmark-results.json
    logs/                     one log per step, e.g. build-cuda.log, test-cuda-q8.log, bench-cache_ab.log
    correctness/              cuda-tests-q8.txt, cuda-tests-f32.txt (full test output per mode)
    performance/              cache_ab.json, batch_contiguous.json, batch_kvcachex.json (raw benchmark JSON)
```

- An existing directory is never overwritten. If the name is taken, the script adds `-1`, `-2`, and so on.
- A run that is blocked before the GPU is identified is written to `unknown-gpu-<stamp>-<commit>`.
- Failed and blocked runs are kept.

### Recorded evidence

`environment.txt` and `benchmark-results.json` record:

- GPU model, memory total, memory used and free at start, driver version, CUDA driver API version
  (from `nvidia-smi`), compute capability;
- `nvcc` version;
- OS, Python version, `rustc` and `cargo` versions;
- MiniInfer commit, KVCacheX revision;
- versions and sources of `candle-core`, `candle-nn`, `cudarc`, `kvcachex`, `kvx-paged-attention` and
  `tokenizers` from `Cargo.lock`;
- model id, model sha256 and tokenizer sha256;
- precision (Q8_0 weights, f32 activations, and K/V in the default type, which was f32 for the runs recorded here and is f16 since 2d011f5, unless the run used `CANDLE_DEQUANTIZE_ALL=1`);
- per step: exit code, duration and test counts;
- correctness measurements: the `max |dlogit|` lines and the answer text printed by the tests;
- benchmark results: prompt lengths, generated tokens, TTFT, prefill and decode throughput (medians
  with min-max), aggregate and wall-clock throughput per batch size;
- peak whole-device GPU memory per benchmark job;
- limitations and errors.

## Status semantics

Each run prints exactly one final line, `STATUS: PASS`, `STATUS: FAIL`, `STATUS: PARTIAL` or
`STATUS: BLOCKED`. The rules from the docstring of `scripts/gpu_validation.py`:

- **BLOCKED**: no NVIDIA GPU or driver, no CUDA toolkit, no Internet, or the model download failed
  (nothing about MiniInfer was tested on CUDA).
- **FAIL**: the CUDA build failed, or a CUDA correctness test failed.
- **PARTIAL**: the build and every correctness test passed, but a benchmark failed.
- **PASS**: build, all correctness tests (both numeric modes) and all benchmarks succeeded.

Other conditions the script also reports as `BLOCKED`: `nvidia-smi` output that cannot be parsed,
and a missing `nvcc`. A run with `--skip-bench` reports `PARTIAL`.

The notebook prints `STATUS: BLOCKED` itself, without running the script, when GitHub is unreachable
or when the branch HEAD does not match the commit pinned with `--commit`.

## Submitting results

1. Extract the tarball into a checkout of the repository.
2. Create a branch and commit only the run directory, `results/gpu-validation/<run directory>/`.
3. Open a pull request.

Rules:

- Never commit models or tokens. `models/` is git-ignored.
- Keep failed and blocked runs in the repository, not just passing ones.
- Do not edit a run's files after it finishes. Start a new run instead.

## Known risks

Written before the first run. Runs on two T4 clouds (Kaggle, Colab) have not hit any of these;
other GPUs remain untested.

- Candle's CUDA kernel build may fail on older GPUs, for example P100 (compute capability 6.0). If it
  does, record the run as `FAIL` with the build log. Do not change dependencies to get past it.
- NVRTC must be present, with `libnvrtc` in `$CUDA_HOME/lib64`. Without it the paged-attention kernel
  cannot be compiled. The `cuda-libraries` step in the logs lists the CUDA libraries found.
- The reference paged-attention algorithm (`kvx_paged_attention::MAX_CONTEXT`) supports at most
  12288 attended positions per call, and MiniInfer refuses longer calls on it. The default split-K
  algorithm, which f16/int8 pools require, is not limited this way. The benchmark settings
  (`--max-ctx 1280` and `--max-ctx 256`) are below the limit either way.
- Whole-device memory sampling can miss short peaks.
- The GPU model is assigned by Kaggle and can differ between sessions. Record what was assigned.

## Runs

Runs of `scripts/gpu_validation.py` (formal records) are in `results/gpu-validation/`: four on a
Kaggle T4, 2026-11-29/30, the last one PASS. Later evidence comes from `scripts/kaggle/gpu_session.sh`
sessions; each is under `results/raw/`, with its own README or TRANSFER.md:

| session | date | platform | record |
|---|---|---|---|
| s18 | 2026-12-11 | Kaggle T4 | `results/raw/kaggle-t4-2026-12-11/` (byte-for-byte, PASS) |
| s19 | 2026-12-12 | Kaggle T4 | `results/raw/kaggle-t4-2026-12-12/` |
| s20–s23 | 2026-12-16 | Kaggle T4 | `results/raw/kaggle-t4-2026-12-16/` (transcribed) |
| s24–s25 | 2026-12-16 | Colab T4 | `results/raw/colab-t4-2026-12-16/` (transcribed) |
| s26 | 2026-12-17 | Kaggle T4 | `results/raw/kaggle-t4-2026-12-17/s26` |
| s27 | 2026-12-17/19 | Colab T4 | `results/raw/colab-t4-2026-12-17/s27` (transcribed per poll, with sha256) |
| s28 | 2026-12-20 | Kaggle T4 | `results/raw/kaggle-t4-2026-12-20/s28` (transcribed, source sha256 from the run manifest) |
