# MiniInfer native Windows validation

Branch `miniinfer/integrate-kvcachex`, commit `f849c1a973d9f40a07b1187c01d0253097e8578e`. Native Windows x64 run on 2 December 2026.

## Environment

| Component | Observed |
|---|---|
| OS | Windows 11 Home Single Language, build 26100, x64 |
| CPU | Intel Core i9-14900HX, 24 physical cores, 32 logical processors |
| RAM | 15.6 GiB visible |
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU, 8,188 MiB VRAM, compute capability 8.9 |
| GPU driver | 621.47, NVIDIA-SMI CUDA UMD 13.5 |
| Toolkit | CUDA 12.8 Update 1, nvcc 12.8.93, SHA-256-verified NVIDIA component archives staged in the workspace |
| Compiler | Visual Studio 2022 Build Tools 17.14.37906.3, MSVC toolset 14.44.35207 (compiler 19.44.35230), Windows SDK 10.0.26100.0 |
| Rust | Rust and Cargo 1.99.1, x86_64-pc-windows-msvc |
| Python | 3.14.2 via py, 3.11.15 via python |
| llama.cpp | b12918, commit 509468d5a, official Windows x64 CPU and CUDA 12.4 binaries |
| Model | SmolLM2-360M-Instruct Q8_0 GGUF and tokenizer passed the repository SHA-256 checks |

## Validation status

| Item | Result |
|---|---|
| Windows CPU build | Pass |
| Windows CPU tests | Default 47 passed, 0 failed. SmolLM2 quantized 11 passed, 0 failed. SmolLM2 exact-weight 11 passed, 0 failed. |
| Windows CPU inference | Pass. “The capital of France is Paris.” |
| Native CUDA build | Pass with MSVC linker warning LNK4098 |
| Default CUDA-feature test command | Fail. Parallel GPU tests 1 passed, 4 failed. Single-thread retry 4 passed, 1 failed. The wrapper stopped at this step both times. |
| CUDA GPU correctness, dedicated test binary | Quantized, single-thread 4 passed, 1 failed. Exact weights, single-thread 5 passed, 0 failed. |
| CUDA inference on GPU | Yes. 85 generated tokens. GPU peak 71%, peak VRAM 3,152 MiB vs 2,436 MiB before the run, an increase of 716 MiB. Roblox contributed background GPU activity. |
| CUDA perplexity, f16 KV | MiniInfer 39.7176, llama.cpp 39.7026. MiniInfer 0.038% higher. |

## Failures and follow-up

- **Missing prerequisites at discovery.** The minimal Rust probe reported ``error: linker `link.exe` not found`` and `= note: program not found`. Discovery printed `nvcc not on PATH` and an empty `CUDA_PATH`. After approval, the pinned Rust toolchain and Visual Studio 2022 Build Tools were installed. The MSVC probe then exited 0. The CUDA component archives were staged with process-local environment variables.
- **MSVC link warning in CUDA builds.** `LINK : warning LNK4098: defaultlib 'LIBCMT' conflicts with use of other libs; use /NODEFAULTLIB:library`. The build exited 0 and the executable ran. Link flags were preserved.
- **Parallel CUDA harness failures.** `tests/cuda.rs` documents one test thread because tests share a loaded GPU model and context. The Windows wrapper's first CUDA test step uses default parallelism and exited 101 before the dedicated GPU step. The log contains `Numerical("logit 0 is NaN (of 49152 logits)")`, `model_runs_on_cuda: CUDA vs CPU prefill logits: 9.868126 > 3`, `CUDA cached decode vs uncached: non-finite logits at step 0`, and `prompt 1: CUDA native vs CPU: argmax differs at step 4` (actual 5116, expected 2). A process-local `RUST_TEST_THREADS=1` retry eliminated those four observed symptoms and exposed the remaining quantized test failure.
- **Reproduced quantized CUDA correctness failure.** `tests/cuda.rs:121` reported `prompt 1: CUDA native vs CPU: 3.3195972 > 3`. This is a numerical disagreement between the CUDA and CPU inference paths for the same quantized model. The loss of agreement reproduced with the affected test alone, so it persists outside the parallel harness. Root cause in MiniInfer versus its backend dependency remains undetermined. Minimal reproduction in the same CUDA developer environment:

  ```powershell
  $env:CARGO_TARGET_DIR = 'target/cuda'
  $env:CUDA_COMPUTE_CAP = '89'
  cargo test --release --locked --features cuda --test cuda -- cuda_native_cache_matches_cpu_teacher_forced --exact --test-threads=1 --nocapture
  ```

  The unchanged CUDA binary passed all five tests with `CANDLE_DEQUANTIZE_ALL=1`. Its maximum cross-device logit difference in the affected test was 0.0003126 against the exact-mode tolerance of 0.01. Test code, model and tolerances were preserved.
- **Corpus line endings.** Windows Git checked out the perplexity corpus with CRLF. The first command returned MiniInfer 34.6537 vs llama.cpp 39.7026. The CRLF corpus tokenized to 9,116 MiniInfer tokens. I reran both engines with a separate LF copy read directly from the Git blob, SHA-256 `1417c6b5dbfb2de0938172928c8628559880627acc61dfb6db000d29c0dbbd76`. MiniInfer then recorded the repository's documented 8,918 tokens. Both runs used f16 KV and 512-token chunks. The original logs are in `ppl_checkout_crlf/`.

## Benchmarks

The shipped harness ran CPU first and CUDA second, with matching Q8_0 GGUF, f16 KV, 512-token microbatches, prompts of 128, 512, 1,024 and 2,048 tokens, and 64 generated tokens. Each engine recorded five measured repetitions in each of two rounds. Engine order rotated across rounds. CPU runs used 24 threads in both engines. MiniInfer used its default quantized-weight path, for which the correctness limitation above applies.

The laptop was on AC power in Turbo mode for both runs. ChatGPT and Chrome remained open. Roblox relaunched after a graceful close and was present during both runs. Background GPU activity was 54% in one sample before the CPU run and 2–22% in six samples before the CUDA run. The figures describe this machine state. GPU utilisation and VRAM are device-wide, so they include background apps. The harness reports llama.cpp TTFT as prompt size divided by measured prefill throughput.

At 512 prompt tokens, CPU median decode throughput was 28.40 tok/s for MiniInfer and 65.22 tok/s for llama.cpp. CUDA median decode was 92.46 and 359.05 tok/s, respectively. MiniInfer's CUDA run had 55% median GPU utilisation in the benchmark summary and 2,495 MiB peak device memory.

### CPU

KV f16, gen 64, 5 runs x 2 rounds per engine (median, min-max over all measured runs). Peak RSS is per engine process.

| backend | prompt | engine | n | prefill tok/s | decode tok/s | TTFT ms | peak RSS MiB | peak VRAM MiB | GPU util % (median) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 128 | llamacpp | 10 | 600.3 (556.5-621.6) | 71.65 (64.29-72.83) | 213.2 (205.9-230.0) | 639 | 1651 | 10 |
| cpu | 128 | mininfer | 10 | 144.7 (140.6-158.6) | 35.71 (27.17-39.68) | 884.9 (807.2-910.3) | 797 | 1701 | 10 |
| cpu | 512 | llamacpp | 10 | 607.1 (511.7-616.1) | 65.22 (62.35-67.13) | 843.3 (831.1-1000.5) | 639 | 1651 | 10 |
| cpu | 512 | mininfer | 10 | 127.8 (120.1-129.6) | 28.40 (25.81-30.19) | 4006.8 (3951.4-4263.4) | 797 | 1701 | 10 |
| cpu | 1024 | llamacpp | 10 | 549.9 (516.2-563.5) | 62.58 (58.94-64.47) | 1862.3 (1817.1-1983.8) | 639 | 1651 | 10 |
| cpu | 1024 | mininfer | 10 | 114.9 (113.0-120.7) | 25.80 (23.50-28.07) | 8913.2 (8481.5-9064.0) | 797 | 1701 | 10 |
| cpu | 2048 | llamacpp | 10 | 476.2 (429.2-487.5) | 53.22 (48.07-54.71) | 4300.4 (4200.6-4771.9) | 639 | 1651 | 10 |
| cpu | 2048 | mininfer | 10 | 96.9 (94.7-97.6) | 20.12 (18.86-20.75) | 21136.9 (20990.7-21622.7) | 797 | 1701 | 10 |

### CUDA

KV f16, gen 64, 5 runs x 2 rounds per engine (median, min-max over all measured runs). Peak RSS is per engine process.

| backend | prompt | engine | n | prefill tok/s | decode tok/s | TTFT ms | peak RSS MiB | peak VRAM MiB | GPU util % (median) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cuda | 128 | llamacpp | 10 | 11390.9 (7427.5-12382.9) | 375.74 (349.04-387.64) | 11.2 (10.3-17.2) | 914 | 2287 | 76 |
| cuda | 128 | mininfer | 10 | 7323.2 (6458.3-7643.9) | 91.35 (78.52-96.82) | 17.5 (16.7-19.8) | 717 | 2495 | 55 |
| cuda | 512 | llamacpp | 10 | 22177.6 (15988.2-27829.6) | 359.05 (325.35-368.99) | 23.1 (18.4-32.0) | 914 | 2287 | 76 |
| cuda | 512 | mininfer | 10 | 13292.8 (11710.4-13553.7) | 92.46 (87.88-97.89) | 38.5 (37.8-43.7) | 717 | 2495 | 55 |
| cuda | 1024 | llamacpp | 10 | 30463.3 (22054.1-31863.0) | 348.03 (319.00-356.92) | 33.6 (32.1-46.4) | 914 | 2287 | 76 |
| cuda | 1024 | mininfer | 10 | 9070.4 (8020.3-9291.6) | 89.35 (78.37-92.58) | 112.9 (110.2-127.7) | 717 | 2495 | 55 |
| cuda | 2048 | llamacpp | 10 | 27093.2 (25698.4-29319.3) | 327.19 (309.95-339.08) | 75.6 (69.9-79.7) | 914 | 2287 | 76 |
| cuda | 2048 | mininfer | 10 | 5968.9 (5915.2-6120.7) | 91.96 (86.67-95.92) | 343.1 (334.6-346.2) | 717 | 2495 | 55 |

## Source diff

`git diff HEAD` was empty. All runner adjustments were local to the workspace outside the source checkout.

## Shareable results

Zip the two published folders, `results/raw/windows_cpu/` and `results/raw/windows_cuda/`. They contain the report, logs, samples and raw benchmark JSON.
