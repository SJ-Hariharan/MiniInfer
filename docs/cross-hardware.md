# Cross-hardware benchmark

> Start with [benchmarking-with-friends.md](benchmarking-with-friends.md): it is the
> step-by-step guide for participants (support status, setup, privacy, how to send results).
> This page is the technical reference for the script.

Purpose: let the owner of another machine run the same MiniInfer benchmark that was run here,
on the same model file and settings, and send back the results for comparison. The script is
`scripts/cross_hardware_bench.sh`.

## Consent and privacy

- The machine's owner runs the script. The script prints what it will collect and asks for a
  typed `yes`. Pass `--yes` only if the owner has already decided to run it.
- Results go only to `results/cross-hardware/<id>/` inside the local repository. The script
  does not upload anything and makes no upload request.
- The `<id>` is `<os>-<arch>-<UTC timestamp>`, for example `darwin-arm64-20261121T101500Z`.
  It contains no hostname or username.
- The script never downloads the model or tokenizer. It only prints the URLs.
- Hostname, username, serial numbers, hardware UUIDs, IP addresses and environment variables
  are not collected. The script also replaces the repository path, the home directory and the
  hostname with placeholders in logs and JSON output.
- The owner reviews every file in the results directory before sharing any of it. Sharing is
  the owner's decision.

## What is collected

- `host.json`: OS name and version, kernel, architecture, CPU model, physical, logical and
  (on Apple Silicon) performance and efficiency core counts, RAM bytes, GPU name from
  `nvidia-smi` or `system_profiler`, rustc and cargo versions, llama-bench version if present,
  MiniInfer git commit, model sha256, and benchmark settings.
- Benchmark output from `mininfer bench` and `llama-bench` (JSON), build logs, run logs, and
  `README.txt`.

## Prerequisites

Common to all platforms:

- Rust toolchain with `cargo` (https://rustup.rs).
- Repository checkout with the model and tokenizer in `models/`:

  ```
  mkdir -p models
  curl -L -o models/smollm2-360m-instruct-q8_0.gguf \
    https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf
  curl -L -o models/tokenizer.json \
    https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/tokenizer.json
  shasum -a 256 models/smollm2-360m-instruct-q8_0.gguf
  ```

  The model's sha256 must be `48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201`.
  The script aborts on a mismatch.

Per platform:

- **Apple Silicon macOS:** CPU and Metal. `system_profiler` is used for GPU details. Optional:
  `llama-bench` on PATH (for example from a llama.cpp build).
- **x86 Linux or macOS:** CPU only.
- **Linux with an NVIDIA GPU:** CPU, plus an EXPERIMENTAL CUDA build if `nvidia-smi` is on
  PATH. Optional: `llama-bench` built with CUDA.

## Commands

```
scripts/cross_hardware_bench.sh            # prints the collection summary, asks for "yes"
scripts/cross_hardware_bench.sh --yes      # skips the typed confirmation
THREADS=4 scripts/cross_hardware_bench.sh  # optional fixed CPU thread count for all CPU runs
```

Without `THREADS`, each tool uses its own default. On Apple Silicon, MiniInfer defaults to the
performance cores.

The fixed settings are: prompt tokens `128,512,1024`, 64 generated tokens, 5 measured runs,
1 warm-up run, context 2048. Engines run one at a time with a 20 s cooldown between them.
Runtime depends on the machine; the script prints each step as it starts.

## Output layout

```
results/cross-hardware/<id>/
  host.json          metadata, no hostname or username
  cpu.json           mininfer, CPU
  metal.json         mininfer, Metal (macOS arm64 only)
  cuda.json          mininfer, CUDA (EXPERIMENTAL, see below)
  llamacpp_*.json    llama-bench, CPU (-ngl 0) and GPU (-ngl 99), only if on PATH
  logs/              build and run output
  failures.txt       present only if a step failed
  README.txt        settings and the steps that ran
```

A failed step does not stop the script. Its error text is in `logs/`.

## Comparing results

- Compare only runs with the same model sha256 and the same settings (prompt lengths, generated
  tokens, runs, warm-up, context).
- Compare CPU with CPU and GPU with GPU. Metal results are not comparable with CUDA results,
  and GPU results are not comparable with CPU results.
- MiniInfer and llama-bench read the same GGUF file, so their numbers can be compared on one
  machine. Check that both used the same thread count; llama-bench uses its own default unless
  `THREADS` is set.
- MLX-LM is Apple-only and runs different weights (an MLX 8-bit conversion of the same model).
  Its numbers are not directly comparable with GGUF results. It is not part of this script.
- Single passes vary. The local competitor study saw up to 4x variation between passes on an
  8 GB M1 (see `docs/experiment-log.md`, E12). Close other applications, keep the machine
  plugged in, repeat the run, and report ranges rather than single numbers.

## CUDA caveat (untested)

MiniInfer has never been built or run with CUDA. The `cuda` feature (Candle's CUDA backend,
needs the CUDA toolkit) and `--backend cuda` exist, but no CUDA toolkit or NVIDIA GPU was
available during development, so the path is unvalidated: no correctness test has run on it.
If the build or run fails, the script records the failure in `failures.txt` and `logs/` and
continues. Treat any CUDA number as unvalidated until it has been checked against the CPU
backend's output on the same machine.
