# Benchmarks

This file records the measurements for the KVCacheX integration and the multi-sequence
batch path (sections 1–6), followed by per-platform records. The current long-context CUDA record
is s27, in the T4 section below.

Sections 1–6: Every number comes from one benchmark run, `20261129-223205`, made with the code at
commit `0cf4cf0` (its `src/` is identical to `da06bba` apart from one doc comment). The raw JSON and logs are in
`results/raw/kvcachex-integration/20261129-223205/`. The older competitor tables in the README
come from different experiments and are not comparable with these numbers (see section 5).

## Methodology

**Machine.** Apple M1, 8 GB unified memory, macOS 15.5, Rust toolchain 1.99.1. CPU runs use
4 threads, which are the performance cores. Metal runs use the integrated GPU. No load
measurement was recorded with this run.

**Model.** SmolLM2-360M-Instruct, Q8_0 GGUF, sha256 prefix `48ab3034`. The model is
Llama-architecture with grouped-query attention. Weights are the reference file from
`scripts/fetch_model.sh`.

**Generation.** Greedy decoding (argmax). EOS is ignored, so each request generates the full
number of tokens: 64 in every scenario. Logits for each token are copied to the host for
sampling, which synchronizes the device. The decode time therefore includes that
synchronization.

**Ordering and warm-up.** All arms of a scenario run in one process. Within a round the arms are
interleaved, and the order is rotated between rounds, so no arm always runs first or last. One
warm-up round is run and discarded. The measured rounds are five for `cache-ab` and five for
`batch`. The `cache-ab` scenario starts a fresh session for each request.

**Statistics.** The table entries are medians over the measured rounds, with the min-max range in
parentheses. Compilation is excluded from all timings.

**Reproduce.**

```bash
./scripts/fetch_model.sh
./scripts/bench_kvcachex_integration.sh                  # full run, CPU and Metal
QUICK=1 ./scripts/bench_kvcachex_integration.sh          # 2 rounds instead of 5
WITH_METAL=0 ./scripts/bench_kvcachex_integration.sh    # skip the Metal runs
```

The script writes raw JSON and logs to `results/raw/kvcachex-integration/<timestamp>/`. The
KVCacheX adapter requires a build with `--features kvcachex`; the Metal runs require
`--features metal`. The script builds both.

## 1. Single-sequence cache comparison (CPU)

Scenario `cache-ab`. Three arms, each using the same model and prompt:

- **native contiguous**: the default `ContiguousKvCache`.
- **KVCacheX paged**: K/V stored in KVCacheX blocks; decode attention reads the blocks in place.
- **KVCacheX gather-every-step**: K/V stored in KVCacheX blocks, but the blocks are copied into a
  dense buffer before every attention call.

Median decode tokens per second (min-max in parentheses) and median time to first token (TTFT):

| prompt tokens | native contiguous | KVCacheX paged | KVCacheX gather-every-step |
|---:|---|---|---|
| 128 | 88.91 (79.62-90.13), TTFT 334.5 ms | 87.95 (86.51-89.65), TTFT 354.3 ms | 54.06 (41.29-57.70), TTFT 352.1 ms |
| 512 | 74.81 (73.52-75.63), TTFT 1584.7 ms | 64.98 (64.00-65.39), TTFT 1591.8 ms | 26.60 (25.88-29.86), TTFT 1598.5 ms |
| 1024 | 58.68 (58.32-59.15), TTFT 3526.7 ms | 47.46 (45.49-47.58), TTFT 3599.4 ms | 16.17 (16.08-16.32), TTFT 3588.8 ms |
| 1984 | 42.87 (38.21-43.12), TTFT 8193.9 ms | 31.41 (30.47-31.66), TTFT 8404.9 ms | 9.17 (9.11-9.99), TTFT 8510.6 ms |

Relative decode throughput against the native contiguous arm:

| prompt tokens | KVCacheX paged | KVCacheX gather-every-step |
|---:|---:|---:|
| 128 | -1% | -39% |
| 512 | -13% | -64% |
| 1024 | -19% | -72% |
| 1984 | -27% | -79% |

Prefill throughput is essentially equal across the three arms. At 1024 tokens it is 290.4 tok/s
for native and 284.5 tok/s for paged. The arms differ in decode only.

**Per-token attention breakdown.** These values come from the adapter counters, averaged over the
generated tokens. Columns are prompt lengths 128 / 512 / 1024 / 1984.

| quantity | 128 | 512 | 1024 | 1984 |
|---|---:|---:|---:|---:|
| paged arm: attention, ms per token | 3.23 | 7.43 | 13.02 | 22.82 |
| paged arm: of which slot lookups, ms per token | 0.09 | 0.29 | 0.53 | 1.02 |
| paged arm: prefill gather, amortised, ms per token | 0.08 | 0.31 | 0.98 | 3.45 |
| gather arm: gather, ms per token | 5.44 | 17.20 | 34.41 | 73.35 |
| gather arm: data copied, MiB per token | 12.5 | 42.5 | 83.1 | 161.2 |

Reading: the paged arm's extra cost at long context is attention time, not the lookup of blocks
(slot lookups are about 1 ms per token at 1984). The gather arm's cost is dominated by copying
K/V for every token, which grows with context length.

## 2. Per-layer microbenchmark

Program `examples/kvx_ops_bench`. It uses 32-layer storage and flushes the caches with 64 MiB
before every repetition, so each measurement starts cold. Values are the median time in
microseconds for one layer.

| context length L | write 1 position | gather (dense) | paged attention (decode) | native matmul attention (decode) |
|---:|---:|---:|---:|---:|
| 128 | 2.0 | 134.8 | 105.7 | 123.4 |
| 512 | 2.3 | 507.8 | 168.0 | 204.2 |
| 1024 | 2.4 | 1289.5 | 252.1 | 437.8 |
| 2048 | 2.2 | 2891.9 | 554.2 | 595.0 |

**Caveat: the microbenchmark does not reproduce the in-model result.** The microbenchmark uses
the default rayon pool, which has 8 threads. The model runs with 4 threads. In isolation the
paged kernel is no slower than the native matmul path, and at L = 1024 it is faster (252.1 vs
437.8 microseconds). In the model the paged path is slower: about 13 ms per token of paged
attention at 1024 tokens, against roughly 7 ms per token implied for the native path.

The cause of this gap has not been identified. These were checked and ruled out as the main
cause:

- the slot lookups (about 0.5 ms per token at 1024, too small to explain the gap);
- the split-K chunk size: 16, 64 and 256 gave 14.6, about 13 and 13.4 ms per token;
- the block layout stride, in both hot-cache and cold-cache microbenchmarks;
- the kernel structure: an earlier version with one task per query row measured 13.9 ms per token
  in the model, and the split-K version measured 13.3 ms. Both were kept as equal; the split-K
  version is the one in the code.

The open question is why the same kernel is at parity or faster in isolation and slower inside the
model. **Update 2026-12-08** (ENGINEERING_LOG.md, L2 and E24): a profile of in-model decode shows
Candle's quantized matmuls running on Candle's own `BarrierPool`, whose 3 workers spin before
parking, while this kernel ran on rayon's separate 4-thread pool, so up to 8 runnable threads
shared the 4 performance cores during attention. The microbenchmark has no matmuls, hence no
spinning pool. The kernel now runs on Candle's pool; see section 7. Until the end-to-end effect is measured on an idle machine, the microbenchmark numbers should not be used as a prediction of
end-to-end decode speed.

## 3. Multi-sequence batch

Scenario `batch`. Eight requests, each with a 128-token prompt and 64 generated tokens. The
engine runs them with batch sizes (`--max-batch`) of 1, 2, 4 and 8, with the sizes rotated
between rounds. Five measured rounds.

Three columns are reported:

- **aggregate decode tok/s**: tokens generated during the decode phase per second of decode time,
  summed over the batch;
- **generated tok/s, wall**: all generated tokens divided by total wall-clock time;
- **mean first-token ms**: time from engine start to the first token of each request, averaged
  over the eight requests.

| arm | batch size | aggregate decode tok/s, median (min-max) | generated tok/s, wall | mean first-token ms |
|---|---:|---|---:|---:|
| CPU native contiguous | 1 | 92.2 (91-92) | 61.3 | 3987 |
| CPU native contiguous | 2 | 106.9 (103-107) | 67.1 | 3368 |
| CPU native contiguous | 4 | 157.0 (156-158) | 83.6 | 2394 |
| CPU native contiguous | 8 | 169.4 (166-175) | 87.6 | 1524 |
| CPU KVCacheX paged | 1 | 91.9 (90-92) | 62.0 | 3938 |
| CPU KVCacheX paged | 2 | 105.0 (105-105) | 67.5 | 3349 |
| CPU KVCacheX paged | 4 | 150.7 (149-152) | 83.5 | 2365 |
| CPU KVCacheX paged | 8 | 168.2 (166-169) | 88.8 | 1488 |
| Metal native contiguous | 1 | 101.4 (101-102) | 86.3 | 2683 |
| Metal native contiguous | 2 | 74.8 (75-75) | 65.7 | 3052 |
| Metal native contiguous | 4 | 135.5 (135-136) | 108.5 | 1401 |
| Metal native contiguous | 8 | 244.6 (245-246) | 173.1 | 403 |

Aggregate decode throughput at batch size 8 relative to batch size 1: CPU native 1.84x, CPU
KVCacheX 1.83x, Metal native 2.41x.

Notes:

- **Metal batch size 2 is slower than batch size 1** (74.8 against 101.4 tok/s), and this held in
  every round. The cause was not investigated. A possible reason is that the quantized matmul
  kernel used for two rows differs from the one used for one row. That is a guess and has not been
  tested.
- **Wall-clock generated tok/s is lower than aggregate decode tok/s** because the prefills of the
  requests run alone, one request at a time, and stall decode for the other requests. The wall
  figure includes this time; the aggregate decode figure does not.
- **First-token time includes queueing.** It is measured from engine start, so requests that wait
  for a slot have that wait included.
- The CPU KVCacheX and CPU native arms differ by 0.3% at batch size 1, 1.8% at 2, 4.0% at 4 and
  0.7% at 8 (median aggregate decode tok/s). At batch size 4 the min-max ranges do not overlap.

## 4. Model load, warm-up and memory

| quantity | CPU | Metal |
|---|---:|---:|
| model load (GGUF read and weight placement) | 115-154 ms | 144 ms |
| warm-up (first-use repacking on CPU, pipeline compilation on Metal) | 424-511 ms | 82 ms |

Peak process RSS, as reported by the process (not per arm):

| run | peak RSS |
|---|---:|
| `cache-ab` on CPU (three arms, caches up to 2048 positions) | 2.25 GB |
| `batch` on CPU, native arm | 1.18 GB |
| `batch` on CPU, KVCacheX arm | 1.15 GB |
| `batch` on Metal, native arm | 0.57 GB |

The `cache-ab` figure covers all three arms in one process. The per-arm figures for the batch
runs are from separate processes.

## 5. What is not comparable or not measured

- **CUDA numbers come from one GPU model.** All CUDA results are from Kaggle Tesla T4 sessions
  (see "NVIDIA Tesla T4 (Kaggle), CUDA backend" below). The 2026-11-30 run and the 2026-12-11
  sessions s17 (E36 A/B) and s18 (formal record of the release head) have raw files copied off the VM;
  the 2026-12-08/10 sessions were transcribed from notebook output. The Kaggle CPU record c1
  (2026-12-11, release head) and c2b (2026-12-12, with the E41 x86 kernel) also have raw files copied off the VM (`results/raw/kaggle-cpu-2026-12-11/`, `results/raw/kaggle-cpu-2026-12-12/`). No other NVIDIA GPU, and no Windows CUDA run with the current defaults, has
  been measured.
- **Older competitor tables are not comparable.** The MiniInfer, llama.cpp and MLX-LM tables in the
  README come from experiments E12 and E14b on the same machine. They used different
  protocols (rounds, engine order, GGUF files, llama.cpp build), so their numbers must not be
  compared with the tables in this file.
- **Peak memory per arm is not isolated.** Peak RSS is a per-process value. The `cache-ab` run has
  three arms in one process, so their memory cannot be separated from these numbers.
- **KVCacheX pool allocation (zeroing)** took 0.07 to 6 ms per pool in the microbenchmark. The
  spread is large and this was not studied further.
- **Prefill throughput in the batch scenario** is not reported separately; the batch table reports
  decode and wall-clock throughput only.
- **Single machine, single model.** All results are from one M1 and one 360M-parameter model.
  No other hardware or model was measured.

## 6. Known bottlenecks

- **CPU paged decode is slower than native at long context.** The gap is 1% at 128 tokens and 27%
  at 1984 tokens (section 1). Likely causes found on 2026-12-08 by profiling (thread oversubscription with
  Candle's spinning matmul pool, plus per-position slot lookups) and changed; the effect on this
  gap is measured only under load so far (section 7).
- **Prefill gathers.** Prefill on the KVCacheX path gathers the prompt's K/V blocks into a dense
  buffer. The amortised cost is 3.45 ms per generated token at 1984 tokens. Prefill is therefore
  not zero-copy on CPU, and the paged path's decode-only zero-copy benefit does not extend to
  prompt processing.
- **Solo prefills stall batch decode.** Each new request is prefilled alone, and the other requests
  in the batch do not decode during that prefill. This is the main reason wall-clock throughput
  is below aggregate decode throughput, and it grows with the number and length of prompts. Mixed
  prefill and decode batching is not implemented.
- **Metal batch size 2** is slower than batch size 1 in this run (section 3). Not investigated.
- **Gather-every-step is much slower than the other arms** at every prompt length measured (-39% to
  -79% against native). It is kept as a reference arm to measure the cost of copying.

## NVIDIA Tesla T4 (Kaggle), CUDA backend

> **Correction (2026-12-12, E38).** The llama.cpp comparisons in this section ran on Kaggle's
> two-T4 VM with `CUDA_VISIBLE_DEVICES` unset (s15/s16 records say so; s9b and s13 used the same
> notebook and script) and `llama-bench` defaults, which split the model over both GPUs: s18's raw
> files show `split_mode: layer` and `gpu_info "Tesla T4, Tesla T4"`. MiniInfer used GPU 0, and the
> VRAM sampler read only GPU 0. The llama.cpp peak VRAM figures below (397 / 821 MiB) miss
> part of its memory and are withdrawn; the llama.cpp prefill figures at 1024–2048 tokens may include
> two-GPU pipelining. MiniInfer-only figures and same-session MiniInfer A/Bs are unaffected. The
> single-GPU re-run is s19, directly below.

### s27 (2026-12-17/19, Colab T4): long context, 5 repetitions — the current long-context record

Branch `eng/v0.5-phase3`. Protocol: `docs/benchmark-methodology.md` ("Phase III CUDA protocol").
- Same GGUF for both engines, 5 measured repetitions per side, engine order rotated.
- Exact-PID VRAM; clocks recorded (both engines at the T4's software power cap throughout).
- llama.cpp `-fa 1`, one GPU.
- Ratios are MiniInfer / llama.cpp medians, with the conservative min/max range.
- Records: `results/raw/colab-t4-2026-12-17/s27` (README there).

**f16 KV.**

| model | ctx | prefill ratio | decode ratio | MiniInfer / llama.cpp decode tok/s |
|---|---|---|---|---|
| Llama-3.1-8B Q4_K_M | 4K | 0.89 [0.86–0.92] | 1.01 [0.97–1.07], no difference established | 30.57 / 30.19 |
| | 16K | 0.87 [0.85–0.91] | 0.90 [0.89–0.96] | 19.37 / 21.43 |
| | 32K | 0.89 [0.89–0.90] | 0.87 [0.85–0.90] | 16.00 / 18.46 |
| | 64K | 0.94 [0.93–0.94] | 0.84 [0.83–0.85] | 11.85 / 14.18 |
| Llama-3.2-3B Q4_K_M | 4K | 0.86 [0.83–0.88] | 0.90 [0.88–0.94] | 57.14 / 63.71 |
| | 16K | 0.88 [0.85–0.90] | 0.81 [0.76–0.86] (unexplained anomaly) | 37.60 / 46.38 |
| | 32K | 0.89 [0.87–0.91] | 0.94 [0.93–0.96] | 28.37 / 30.19 |
| | 64K | 0.92 [0.91–0.92] | 0.84 [0.82–0.85] | 18.60 / 22.20 |

**8-bit KV, 8B.** MiniInfer int8 (absmax per token-head) vs llama.cpp q8_0: the nearest format, not
identical.

| ctx | prefill ratio | decode ratio | MiniInfer / llama.cpp decode tok/s | VRAM MiB |
|---|---|---|---|---|
| 32K | 0.90 [0.89–0.94] | 1.62 [1.58–1.65] | 17.68 / 10.91 | 7304 / 7046 |
| 64K | 0.92 [0.92–0.93] | 2.14 [2.11–2.23] | 13.39 / 6.26 | 9416 / 9268 |
| 128K (prompt 131,039; 3 reps) | 0.98 [0.98–0.99] | 2.90 [2.80–3.02] | 8.99 / 3.10 | 13608 / 13922 |

The SM clocks differ widely at a few points (8B 4K: 795 / 1110 MHz; 3B 32K and 64K, 8B 128K). They
are listed per point in `archive/reports/phase3-report.md` §4.

Multi-session results (KVCacheX vs llama-server) are in `archive/reports/phase3-report.md` §4.4. Retrieval at
64K/128K is in `docs/correctness-report.md` §6.

Earlier long-context sessions s20–s25 (2026-12-16) are single, transcribed runs, and the audit
classed them as provisional. s27 supersedes them.

### s19 (2026-12-12): one GPU per engine — the current short-context T4 record

MiniInfer `6945525`, llama.cpp b12918 (`509468d`), KVCacheX `f5d4523` for its validation stage; every
engine pinned to GPU 0 (`CUDA_VISIBLE_DEVICES=0`, recorded; llama.cpp reports `gpu_info "Tesla T4"`).
f16 KV, 64 generated tokens, medians (min–max). GPU memory is each engine process's own
(`nvidia-smi --query-compute-apps`). Raw files and transfer record:
[`results/raw/kaggle-t4-2026-12-12/`](results/raw/kaggle-t4-2026-12-12/TRANSFER.md).

| model | prompt | engine | prefill tok/s | decode tok/s | TTFT ms | GPU MiB | RSS MiB |
|---|---:|---|---:|---:|---:|---:|---:|
| SmolLM2-360M | 128 | MiniInfer | 8286 (8232–8327) | 283.39 (283.11–283.70) | 15.4 | 1060 | 455 |
| SmolLM2-360M | 128 | llama.cpp | 5460 (4545–5535) | 282.75 (276.79–283.32) | 23.4 derived | 688 | 657 |
| SmolLM2-360M | 512 | MiniInfer | 12268 (12180–12362) | 276.87 (276.56–277.25) | 41.7 | 1060 | 455 |
| SmolLM2-360M | 512 | llama.cpp | 12316 (9709–14534) | 276.50 (270.92–276.78) | 42.0 derived | 688 | 657 |
| SmolLM2-360M | 1024 | MiniInfer | 11303 (11193–11411) | 268.73 (267.29–269.65) | 90.6 | 1060 | 455 |
| SmolLM2-360M | 1024 | llama.cpp | 14385 (13583–14668) | 267.92 (263.19–268.99) | 71.2 derived | 688 | 657 |
| SmolLM2-360M | 2048 | MiniInfer | 10384 (10257–10491) | 254.68 (254.13–255.86) | 197.3 | 1060 | 455 |
| SmolLM2-360M | 2048 | llama.cpp | 13418 (13119–13531) | 251.26 (248.50–252.04) | 152.6 derived | 688 | 657 |
| Llama-3.2-1B | 128 | MiniInfer | 5745 (5728–5793) | 157.23 (157.21–157.30) | 22.3 | 2884 | 662 |
| Llama-3.2-1B | 128 | llama.cpp | 3722 (3233–3724) | 154.12 (154.06–154.18) | 34.4 derived | 1686 | 1602 |
| Llama-3.2-1B | 1024 | MiniInfer | 6070 (6027–6074) | 153.68 (153.58–153.74) | 168.7 | 2884 | 662 |
| Llama-3.2-1B | 1024 | llama.cpp | 7768 (7468–7774) | 150.60 (150.49–151.06) | 131.8 derived | 1686 | 1602 |

SmolLM2: 3 runs × 2 rounds per engine; Llama-3.2-1B: 3 runs × 1 round. MiniInfer ran GEMV `auto`,
which on this 15 GiB GPU kept the q8r copy (`cuda_q8_repacked_bytes` 384,368,640 / 1,312,980,992).

**GEMV mode A/B (E39), same session, MiniInfer only** (`memab`, 2 interleaved rounds, ratio to `auto`;
first-run tokens identical across modes and rounds at every context):

| model | ctx | `q8` GPU memory | `q8` decode | `q8r` GPU memory | `q8r` decode |
|---|---:|---:|---:|---:|---:|
| SmolLM2-360M | 512 | 0.616 (615 vs 999 MiB) | 0.968 | 1.000 | 1.000 |
| SmolLM2-360M | 2048 | 0.639 | 0.963 | 1.000 | 1.001 |
| SmolLM2-360M | 4096 | 0.688 | 0.975 | 1.000 | 0.996 |
| Llama-3.2-1B | 512 | 0.563 (1607 vs 2855 MiB) | 0.946 | 1.000 | 1.000 |
| Llama-3.2-1B | 2048 | 0.572 | 0.946 | 1.000 | 1.002 |
| Llama-3.2-1B | 4096 | 0.582 | 0.946 | 1.000 | 0.996 |

`auto` equals `q8r` on this GPU, as expected (the copy fits); prefill is within ±2.5% across modes.

**KVCacheX on the T4** (its own `run_gpu_validation.sh --full`, stories15M f32, batch 1 per forward):
PASS; paged kernel within 2.4e-6 (max abs) of the f64 reference in every case. End to end, the paged-kernel arm
ran at 1.30–1.32× the tok/s of Candle's example cache (an unfused `Tensor::cat` baseline, so most of
that gain is kernel fusion on a launch-bound model), the gather arm at 0.90–0.93×; prefix reuse
(1088 of 1388 prompt tokens cached at concurrency 4) changed throughput by 0–4%, because 64-step
decode dominates on a 15M model. Outputs equal the native path in every arm.

From the validation run of 2026-11-30 (commit 9e081eb, STATUS: PASS); full tables and caveats in
results/gpu-validation/tesla-t4-20261130-053848-9e081eb3ed5c/benchmark-summary.md.

- Single sequence, decode tok/s, native vs KVCacheX paged: 173.2 vs 191.5 (128 tokens),
  176.0 vs 137.3 (512), 167.9 vs 97.6 (1024). KVCacheX prefill is 1.4x-4.0x slower. The paged
  kernel has no split-K and keeps one score per position in shared memory; the native path uses
  cuBLAS.
- Batched decode (8 x 128-token requests), aggregate tok/s at batch 1/2/4/8: native 172/178/239/292,
  KVCacheX 186/222/310/378.
- These numbers predate the CUDA defaults of 2026-12-09 (graph decode, fused projections,
  KVCacheX split-K). They come from one T4 and one run.

### Later T4 sessions (2026-12-08/09, transcribed, not formal records)

Each session's provenance, commit and full tables are in `results/raw/kaggle-t4-2026-12-08/s1`
to `s7`. The VM files were not downloaded; numbers were transcribed from compact notebook output.
Decode tok/s, median of 3 (probe) or 6 (fair bench) runs, 64 generated tokens.

- **New defaults vs old default, same session (s7, commit `6a28e7c`, f32 KV).** SmolLM2-360M Q8_0
  decode 255.7 vs 182.0 at 128 tokens (1.40x) and 221.0 vs 172.4 at 1024 (1.28x); prefill 1.10x /
  0.98x. Llama-3.2-1B Q8_0 decode 133.8 vs 132.3 (1.01x) and 121.9 vs 119.2 (1.02x); prefill
  1.01x / 0.96x. Most of the SmolLM2 gain is the device-resident graph decode (E31); fused
  projections add 1.07x-1.15x on SmolLM2 and nothing on Llama-3.2-1B.
- **KVCacheX paged, split-K vs reference kernel (s7).** SmolLM2 decode 197.3 vs 192.4 (128) and
  182.7 vs 98.4 (1024); Llama-3.2-1B 127.1 vs 127.3 and 116.2 vs 91.0. Prefill at 1024 tokens is
  about 2x faster with split-K. The paged path is still slower than the contiguous default.
- **Grouped attention kernel (s4 to s5, commits `518eac2` and `d758262`).** nsys `mi_attn_part`
  time fell from 1224 to 1034 us per token; SmolLM2 decode loss from 128 to 1024 tokens fell from
  1.17 to 0.56 ms per token.
- **Against llama.cpp `b12918` (s7, `scripts/fair_bench.py`, same GGUF, f16 K/V in both).**

  | model | prompt | MiniInfer decode | llama.cpp decode | llama.cpp / MiniInfer |
  |---|---:|---:|---:|---:|
  | SmolLM2-360M | 128 | 242.56 | 279.38 | 1.15x |
  | SmolLM2-360M | 512 | 225.15 | 273.50 | 1.21x |
  | SmolLM2-360M | 1024 | 206.06 | 265.78 | 1.29x |
  | SmolLM2-360M | 2048 | 179.51 | 250.83 | 1.40x |
  | Llama-3.2-1B | 128 | 135.56 | 164.95 | 1.22x |
  | Llama-3.2-1B | 1024 | 125.34 | 160.92 | 1.28x |

  MiniInfer prefill is faster only at 128 tokens (SmolLM2 6734.6 vs 4741.7 tok/s; Llama-3.2-1B
  4188.6 vs 3444.3); llama.cpp prefill is 2.7x-5.7x faster at 1024-2048 tokens. The largest
  remaining decode cost measured by nsys is the Q8_0 matrix-vector path (`mmvq` about 2.17 ms plus
  `quantize_q8_1` about 0.49 ms per token on SmolLM2).
- **Against llama.cpp `b12918` again after E32 (s9b, commit `94f60d8`, q8r GEMV default).** Same
  script and settings; 6 runs (SmolLM2) or 3 (Llama) per cell. Full table, TTFT and memory:
  `results/raw/kaggle-t4-2026-12-09/s9/README.md`.

  | model | prompt | MiniInfer decode | llama.cpp decode | llama.cpp / MiniInfer | s7 ratio |
  |---|---:|---:|---:|---:|---:|
  | SmolLM2-360M | 128 | 250.10 | 279.53 | 1.12x | 1.15x |
  | SmolLM2-360M | 512 | 236.25 | 272.57 | 1.15x | 1.21x |
  | SmolLM2-360M | 1024 | 220.41 | 265.31 | 1.20x | 1.29x |
  | SmolLM2-360M | 2048 | 195.35 | 250.11 | 1.28x | 1.40x |
  | Llama-3.2-1B | 128 | 151.71 | 166.16 | 1.10x | 1.22x |
  | Llama-3.2-1B | 1024 | 142.34 | 161.62 | 1.14x | 1.28x |

  Cross-session comparison (s7 vs s9b), so the ratio column is indicative. Prefill: MiniInfer is
  faster at 128 tokens (SmolLM2 7370.8 vs 5165.8 tok/s, TTFT 17.4 vs 24.8 ms), llama.cpp is 1.2x at
  512 and 2.4x-5.5x at 1024-2048. Peak VRAM at 128 tokens: MiniInfer 1321 MiB vs 397 (SmolLM2) and
  3145 vs 821 (Llama-3.2-1B); MiniInfer's includes Candle's allocator pool and, since E32, the
  repacked Q8_0 copy (0.36 / 1.22 GiB). Peak RSS is lower for MiniInfer (536 vs 745, 671 vs 1690 MiB).

- **E33 fused prefill softmax, same session (s11, `86c1789`, 3 rounds alternating).** Prefill tok/s,
  fused / candle: SmolLM2-360M 1.03-1.04x (128, 10 runs), 1.32-1.37x (512), 1.43-1.46x (1024),
  1.68-1.72x (2048); Llama-3.2-1B 1.01-1.06x, 1.16-1.21x, 1.27-1.32x, 1.43-1.51x. SmolLM2 at 2048
  tokens: 5557-6060 vs 3303-3589 tok/s, TTFT 338-369 vs 571-620 ms. Decode unchanged. Tables:
  `results/raw/kaggle-t4-2026-12-09/s10-s12/README.md`.
- **Against llama.cpp `b12918` after E32 + E33 (s13, `9a683c3` with the fused softmax on, now the
  default).** Same script and settings as s9b. The table gives llama.cpp / MiniInfer, so a value below
  1 means MiniInfer is faster. Full table: `results/raw/kaggle-t4-2026-12-09/s13/README.md`.

  | model | prompt | prefill MiniInfer | prefill llama.cpp | prefill ratio | decode ratio |
  |---|---:|---:|---:|---:|---:|
  | SmolLM2-360M | 128 | 7622.2 | 4863.8 | 0.64x | 1.11x |
  | SmolLM2-360M | 512 | 9150.9 | 8677.4 | 0.95x | 1.16x |
  | SmolLM2-360M | 1024 | 7831.6 | 13894.3 | 1.77x | 1.21x |
  | SmolLM2-360M | 2048 | 6308.8 | 20564.8 | 3.26x | 1.28x |
  | Llama-3.2-1B | 128 | 5257.2 | 3422.2 | 0.65x | 1.10x |
  | Llama-3.2-1B | 1024 | 4770.9 | 9491.8 | 1.99x | 1.15x |

  - The prefill gap at 1024-2048 tokens narrowed from 2.4-5.5x (s9b) to 1.8-3.3x.
  - MiniInfer now prefills faster at 512 tokens on SmolLM2.
  - Decode is as in s9b.
  - Peak VRAM at 128 tokens is 1161 / 2953 MiB, against llama.cpp's 397 / 821 (s9b: 1321 / 3145).

- **E34 flash-attention prefill, same session (s15, `8622fed`, 3 rounds alternating, f16 KV,
  `--max-ctx 8192`).** Prefill tok/s, flash / matmul (the E33 path), range over rounds:

  | model | 128 | 512 | 1024 | 2048 | 4096 |
  |---|---:|---:|---:|---:|---:|
  | SmolLM2-360M | 1.07-1.09x | 1.33-1.35x | 1.40-1.43x | 1.57-1.61x | 1.92-1.97x |
  | Llama-3.2-1B | 1.05-1.09x | 1.17-1.18x | 1.22-1.23x | 1.33-1.34x | 1.56-1.60x |

  - SmolLM2 at 4096 tokens: 7836-8507 vs 4073-4399 tok/s, TTFT 482-523 vs 931-1006 ms.
  - Decode is unchanged (0.99-1.02x).
  - Peak VRAM falls from 1577 to 1287 MiB (SmolLM2) and from 3689 to 3111 MiB (Llama-1B).
  - Flash runs only with an f16 KV cache, which has been the CUDA default since 2026-12-10;
    `--kv-dtype f32` runs the E33 path.
  - Tables: `results/raw/kaggle-t4-2026-12-10/s15/README.md`, transcribed from the notebook.
- **Against llama.cpp `b12918` with E34 (s16, `8b88026`, f16 KV both, so MiniInfer's flash prefill
  runs).** Same script and settings as s13; llama.cpp / MiniInfer, below 1 means MiniInfer is faster.
  Full table: `results/raw/kaggle-t4-2026-12-10/s16/README.md` (transcribed).

  | model | prompt | prefill MiniInfer | prefill llama.cpp | prefill ratio | decode ratio |
  |---|---:|---:|---:|---:|---:|
  | SmolLM2-360M | 128 | 8319.1 | 4746.4 | 0.57x | 1.11x |
  | SmolLM2-360M | 512 | 12297.2 | 8700.2 | 0.71x | 1.15x |
  | SmolLM2-360M | 1024 | 11248.7 | 12879.4 | 1.14x | 1.21x |
  | SmolLM2-360M | 2048 | 10293.2 | 20498.3 | 1.99x | 1.28x |
  | Llama-3.2-1B | 128 | 5786.0 | 3577.4 | 0.62x | 1.10x |
  | Llama-3.2-1B | 1024 | 5984.1 | 9331.6 | 1.56x | 1.14x |

  - The prefill gap at 1024-2048 tokens narrowed from 1.8-3.3x (s13) to 1.1-2.0x; MiniInfer is now
    faster at 512 tokens too. TTFT at 2048 tokens: 199.0 vs 99.9 ms.
  - Decode is as in s13. Peak VRAM 1063 / 2887 MiB vs llama.cpp's 397 / 821.
- **E35 block-parallel partition combine (s16, same session, 3 rounds alternating): neutral, reverted.**
  Decode par / serial 0.990-1.017 at 128-4096 tokens, inside the arm-order bias. nsys at 2048 tokens:
  the combine is 0.21 ms/token; `mi_attn_part_f16` is 1.75 ms/token, as much as the Q8_0 GEMV.

## Kaggle CPU (x86-64, AVX2), CPU backend

### c34, c36, c37 (2026-12-23): the current kernels — the current x86 record

`f16` K/V, 4 threads, llama.cpp 06a0bf6, medians of prefill / decode in tokens per second. Ranges, memory and method:
[`results/raw/kaggle-cpu-2026-12-23/`](results/raw/kaggle-cpu-2026-12-23/README.md).

| CPU | model | prompt | MiniInfer | llama.cpp, default | ratio | llama.cpp, `-fa off` | ratio |
|---|---|---:|---|---|---|---|---|
| Intel Xeon 2.20 GHz (Broadwell; c36 + c37) | SmolLM2-360M Q8_0 | 512 | 126.9 / 36.1 | 116.6 / 31.8 | 1.08x / 1.17x | 96.8 / 34.2 | 1.30x / 1.08x |
| | SmolLM2-360M Q8_0 | 2048 | 100.8 / 25.2 | 98.3 / 19.5 | 1.00x / 1.29x | 72.2 / 23.9 | 1.37x / 1.06x |
| | Llama-3.2-1B Q8_0 | 512 | 57.0 / 14.6 | 41.5 / 12.9 | 1.34x / 1.09x | 40.1 / 14.0 | 1.43x / 1.05x |
| | Llama-3.2-1B Q8_0 | 2048 | 50.8 / 12.7 | 40.2 / 9.1 | 1.27x / 1.38x | 33.8 / 11.5 | 1.49x / 1.07x |
| | Llama-3.2-3B Q4_K_M | 512 | 25.3 / 8.2 | 19.0 / 6.6 | 1.33x / 1.24x | 17.9 / 7.2 | 1.41x / 1.14x |
| AMD EPYC 7B12 (Zen 2; c34) | SmolLM2-360M Q8_0 | 512 | 205.7 / 53.1 | 182.7 / 46.7 | 1.15x / 1.16x | not timed | |
| | SmolLM2-360M Q8_0 | 2048 | 163.4 / 34.2 | 149.4 / 23.8 | 1.09x / 1.42x | not timed | |
| | Llama-3.2-1B Q8_0 | 512 | 94.3 / 23.3 | 66.6 / 21.4 | 1.42x / 1.11x | not timed | |
| | Llama-3.2-1B Q8_0 | 2048 | 84.1 / 21.2 | 60.8 / 15.5 | 1.38x / 1.36x | not timed | |
| | Llama-3.2-3B Q4_K_M | 512 | 44.8 / 12.5 | 33.5 / 12.1 | 1.34x / 1.03x | not timed | |

c36 and c37 ran on the CPU type of c2b below. There MiniInfer went from 46.1 / 19.5 to 126.9 / 36.1 (SmolLM2, 512 tokens), while llama.cpp hardly changed.

### c2b (2026-12-12): the E41 kernel on real AVX2 hardware (superseded by the kernels above)

4 vCPUs, Intel Xeon @ 2.20 GHz (Broadwell: AVX2 + FMA, no VNNI), 31 GB RAM. MiniInfer `41df248`,
llama.cpp b12918 (`509468d`), KVCacheX `f5d4523`. Raw files and transfer record:
[`results/raw/kaggle-cpu-2026-12-12/`](results/raw/kaggle-cpu-2026-12-12/TRANSFER.md).

**MiniInfer vs llama.cpp** (fair_bench, SmolLM2-360M Q8_0, f16 KV, 64 generated tokens, 3 runs × 2
rounds per engine, median (min–max); llama.cpp TTFT derived from its prefill rate):

| prompt | MiniInfer prefill | MiniInfer decode | llama.cpp prefill | llama.cpp decode | prefill ratio (llama.cpp / MiniInfer) | decode ratio |
|---:|---|---|---|---|---:|---:|
| 128 | 52.9 (52.6-53.3) | 22.84 (22.04-23.59) | 137.8 (126.9-139.8) | 40.91 (38.27-41.28) | 2.60 | 1.79 |
| 512 | 46.1 (45.7-46.4) | 19.48 (18.72-20.10) | 130.6 (126.9-131.9) | 32.92 (31.65-33.95) | 2.83 | 1.69 |
| 1024 | 40.6 (39.9-40.8) | 16.50 (15.68-16.66) | 120.8 (120.2-122.2) | 28.39 (26.50-28.85) | 2.98 | 1.72 |
| 2048 | 33.2 (32.6-33.5) | 12.76 (12.41-13.19) | 106.2 (105.7-107.3) | 20.35 (19.48-20.76) | 3.20 | 1.59 |

Peak RSS: MiniInfer 560 MiB, llama.cpp 639 MiB.

**Kernel A/B** (same session, `MININFER_CPU_Q8_GEMM` = `off` / default `prefill` / `all`, 2 interleaved
rounds): prefill 1.43–1.56× (SmolLM2-360M) and 1.54–1.66× (Llama-3.2-1B) faster than Candle's
fallback; decode unchanged in the default, 6–15% slower with `all`; tokens identical; peak RSS within
0.7%. Per-arm table: ENGINEERING_LOG E41.

**Not comparable with c1 as a before/after.** With the kernel off (Candle's path, unchanged since c1),
MiniInfer ran 1.2–1.4× faster here than in c1, and llama.cpp's prefill 1.17× faster; the instance type
is the same but the sessions differ. Use the paired A/B for the kernel's effect.

**KVCacheX (CPU):** test suite 204 passed, 0 failed; reduced `kvx report` (synthetic scheduler
simulation; steps to drain vs contiguous allocation: paged 0.39× short, 0.66× long, 0.54× mixed;
memory waste 0.3–3.1% vs 23–64%). The simulation is not end-to-end inference.

## 7. Paged decode changes of 2026-12-08 (measured under heavy background load)

Changes: E24 (paged kernel on Candle's `BarrierPool` instead of rayon), E25 (KVCacheX
`read_runs`: one block-table walk per layer instead of one slot lookup per position), E26 (f16
K/V in the KVCacheX pool). New scenario `--scenario cache-decode-ab` (prefill once per arm, every
measured request reuses exactly n - 1 tokens and decodes from an identical cache; n must be
1 mod 16). Script `scripts/eng/bench_paged_decode_ab.sh`, raw results
`results/raw/eng-loop-2026-12-07/`, full tables in ENGINEERING_LOG.md.

**These runs were made while unrelated training jobs used 1-1.5 cores and most of the swap**, so
absolute speeds are 4-15x below section 1 and end-to-end decode ratios scatter too widely
(for example 0.52-2.96) to support a decode-speed claim. What the runs do show (in-model, 9
paired requests per cell, median):

| quantity | 513 | 1025 | 1985 |
|---|---:|---:|---:|
| paged attention ms/token, rayon pool (before E24) | 22.9 | 39.3 | 64.8 |
| paged attention ms/token, Candle pool (E24) | 12.3 | 24.0 | 57.5 |
| paged attention ms/token, Candle pool + spans (E24+E25), f32 KV | 11.3 | 21.4 | 50.8 |
| paged attention ms/token, same, f16 KV (E26; separate run) | 10.9 | 19.0 | 30.9 |
| slot lookup ms/token, before E25 | 0.63 | 1.24 | 2.26 |
| slot lookup ms/token, after E25 | 0.056 | 0.099 | 0.16 |

KV pool at max_ctx 2033: 160.0 MiB f32, 80.0 MiB f16 (native cache 158.8 / 79.4 MiB). Greedy
tokens of the paged arm equal the native arm's in every process. The idle-machine re-run is
section 8.

## 8. Idle-machine A/B results of 2026-12-08 (M1, paired and rotated)

Method as in section 7 and [methodology](docs/benchmark-methodology.md): one process per
configuration and round, configurations rotated per round, median [min-max]. Every directory
under `results/raw/eng-loop-2026-12-08/` has a README with the exact command, binary sha256,
commit and machine load before/after.

**Paged decode (E24-E26), `--scenario cache-decode-ab`, 3 rounds x 3 runs, 64 tokens.**
paged/native decode ratio (native = contiguous cache with matmul attention at the same dtype):

| arm | 513 | 1025 | 1985 |
|---|---|---|---|
| before (rayon pool, per-position lookups) | 0.85 [0.71-0.97] | 0.85 [0.83-0.90] | 0.81 [0.74-0.82] |
| E24 Candle pool + E25 spans, f32 KV | 1.29 [1.26-1.31] | 1.27 [1.23-1.41] | 1.23 [1.18-1.28] |
| same, f16 KV (E26) | 1.21 [1.13-1.61] | 1.11 [1.06-1.23] | 1.06 [0.97-1.26] |

Paged decode at 1985 tokens: 31.1 -> 45.1 tok/s (f32), 53.1 tok/s (f16). Tokens equal native in
all 36 pairs. Raw: `decode_ab_idle/`.

**Fused projections (E28), `--scenario single`, 4 rounds x 4 runs, f16 KV.** fused/split ratio:
decode 0.95 [0.90-1.05] / 0.99 [0.89-1.02] / 1.02 [0.99-1.03] at 128 / 512 / 1024 tokens; prefill
0.95 / 0.99 / 1.00. No CPU effect. Raw: `fusion_ab_cpu/`. On Metal (same method, 128-2048
tokens) fusion made **prefill 20-23% slower** (ratios 0.77-0.80, tight ranges) and left decode
unchanged (1.00-1.01). Fusion is therefore off by default (`MININFER_FUSED_PROJ=1` opts in). Raw:
`fusion_ab_metal/`.

**Native CPU decode through the in-place split-K kernel (E27), `--scenario single`, 4 rounds x 4
runs, f16 KV, contiguous cache.** span/matmul decode ratio, decode tok/s matmul -> span:

| prompt | 128 | 512 | 1024 | 1984 |
|---|---|---|---|---|
| ratio | 1.19 [1.16-1.20] | 1.12 [1.07-1.12] | 1.09 [1.03-1.24] | 1.06 [1.04-1.15] |
| tok/s | 89.0 -> 105.6 | 77.8 -> 86.6 | 64.6 -> 70.9 | 49.9 -> 53.3 |

Prefill ratio 0.99-1.00; tokens identical. The default contiguous cache now decodes this way;
`--cache contiguous-matmul` reproduces the old path. Raw: `e27_native_span_f16/`. The README's
llama.cpp comparison (section "Performance") predates E27 and was not re-run.

**Mixed prefill/decode scheduling (E29), `--scenario mixed-load`, 3 rounds, f16 KV.** 4 decoders
(256-token prompts, 96 tokens each) while 4 arrivals of 768 tokens come every 500 ms. Median:

| cache, prompts | schedule | decoder p99 gap ms | arrival TTFT p50 ms | generated tok/s | reused tokens |
|---|---|---:|---:|---:|---:|
| contiguous, unique | serial | 2211 | 7812 | 28.3 | - |
| contiguous, unique | chunked:128 | 503 | 9989 | 27.7 | - |
| contiguous, unique | mixed:128 | 506 | 10045 | 27.5 | - |
| contiguous, unique | chunked:32 | 184 | 14540 | 22.1 | - |
| KVCacheX, shared prefix | serial | 2236 | 2968 | 51.0 | 2208 |
| KVCacheX, shared prefix | chunked:128 | 509 | 5244 | 49.0 | 2176 |
| KVCacheX, shared prefix | mixed:128 | 506 | 5176 | 49.5 | 2176 |

Ranges and all schedules: `mixed_load_cpu/README.md`. Greedy tokens identical across schedules.

## 9. Tables from the README before 2026-12-22 (history)

Moved here unchanged. The M1 CPU and Kaggle CPU rows were measured with attention and weight kernels that have since been
replaced; the current CPU comparison is in [the README](README.md#speed-against-llamacpp). GPU rows still describe the GPU code.

### Perplexity agreement with llama.cpp

Perplexity of both engines (`llama-perplexity`, same GGUF and text, n_ctx 512):

| model | backend | KV | MiniInfer | llama.cpp | difference |
|---|---|---|---:|---:|---:|
| SmolLM2-360M Q8_0 (E17) | CPU | f32 | 39.72 | 39.68 | 0.10% |
| SmolLM2-360M Q8_0 (E17) | Metal | f32 | 39.587 | 39.588 | 0.002% |
| Llama-3.2-1B Q8_0 (E19) | CPU | f32 | 53.884 | 53.874 | 0.017% |
| Llama-3.2-1B Q8_0 (E19) | Metal | f32 | 53.848 | 53.846 | 0.002% |
| Llama-3.2-1B Q8_0 (E19) | CPU | f16 | 53.814 | 53.874 | 0.11% |
| Llama-3.2-1B Q8_0 (E19) | Metal | f16 | 53.849 | 53.846 | 0.005% |
| SmolLM2-360M Q8_0 (E23) | CUDA (Windows) | f16 | 39.718 | 39.703 | 0.038% |

The corpus is the project's own docs, so this shows implementation agreement, not model quality.

The CPU rows are from the old kernels; for the current ones see [the README](README.md#is-the-output-right).

### Performance (Apple M1, 8 GB; same GGUF, f16 KV in both engines)

Median of 10 measured runs per cell (5 runs x 2 rounds, engine order rotated), min-max in
parentheses; 64 generated tokens; CPU uses 4 performance cores in both engines; llama.cpp build
11669 (`llama-bench`, flash attention at its default). Raw data: [`results/raw/macos_m1/fair_20261201T064853Z/`](results/raw/macos_m1/fair_20261201T064853Z/).

| backend | prompt | MiniInfer prefill / decode tok/s | llama.cpp prefill / decode tok/s | peak RSS MiniInfer / llama.cpp |
|---|---:|---|---|---|
| CPU | 128 | 423 (299-475) / 89.5 (51.4-96.2) | 506 (478-541) / 102.9 (86.9-110.8) | 994 / 1014 MiB |
| CPU | 512 | 326 (290-338) / 77.1 (59.6-80.6) | 373 (346-393) / 65.4 (40.1-69.0) | |
| CPU | 1024 | 278 (258-297) / 66.0 (55.6-69.4) | 254 (229-273) / 49.1 (44.4-51.4) | |
| CPU | 2048 | 220 (209-228) / 48.9 (40.2-53.0) | 161 (146-168) / 33.2 (31.6-34.3) | |
| Metal | 128 | 1545 (1521-1558) / 93.4 (77.1-94.9) | 2155 (2093-2195) / 85.7 (83.4-90.3) | 502 / 685 MiB |
| Metal | 512 | 1584 (1526-1594) / 89.6 (88.5-91.4) | 2222 (1989-2257) / 84.7 (82.7-87.1) | |
| Metal | 1024 | 1558 (1515-1564) / 81.1 (80.5-81.4) | 2115 (2106-2137) / 82.3 (80.3-84.8) | |
| Metal | 2048 | 1471 (1463-1476) / 75.9 (75.2-79.4) | 1890 (1769-1899) / 79.0 (58.4-81.0) | |

What this supports (E22): on Metal, llama.cpp's prefill is 1.29-1.40x faster at every length;
decode is within about 10% either way (MiniInfer ahead at 128 and 512, llama.cpp ahead at 1024
and 2048 by 1-4%), and MiniInfer uses 27% less peak memory. On CPU, llama.cpp is ahead at 128
tokens (prefill +20%, decode +15%); MiniInfer's decode is ahead from 512 tokens (ranges disjoint
from 1024), and at 2048 tokens both its prefill (+37%) and decode (+48%) are ahead with disjoint
ranges: llama.cpp's CPU path slows more with context in this configuration. One machine, not idle (2.8 GB swap
in use, other applications open); not a claim about other hardware.

**Since this table (2026-12-08, E27):** CPU decode on the default cache reads K/V in place with a
split-K kernel instead of Candle's matmul attention. In a separate paired A/B on the same M1,
decode was 1.19x faster at 128 tokens (89.0 -> 105.6 tok/s), 1.12x at 512, 1.09x at 1024 and
1.06x at 1984, with identical tokens ([BENCHMARKS.md section 8](#benchmarks)). The llama.cpp
comparison above has not been re-run with it.

Earlier README tables compared MiniInfer's **f32** KV cache with llama.cpp's f16 one; they are
superseded by these like-for-like runs ([methodology](docs/benchmark-methodology.md)).

**Windows laptop (i9-14900HX, RTX 4070 Laptop GPU; E23):** same method, llama.cpp b12918.
llama.cpp is much faster there. On CUDA, it decodes 3.6-4.1x faster (MiniInfer ~90 tok/s at
every length, llama.cpp 327-376) and prefills 1.6-4.5x faster. On CPU with 24 threads, it
prefills 4-5x and decodes 2-2.6x faster. MiniInfer's CPU result on this machine is worse than on
the M1, and the cause has not been isolated. Raw data:
[`results/raw/windows_cpu/`](results/raw/windows_cpu/),
[`results/raw/windows_cuda/`](results/raw/windows_cuda/). These Windows numbers predate the CUDA
graph decode below and have not been re-measured.

**Linux, Kaggle Tesla T4 (2026-12-12, s19, one GPU per engine):** MiniInfer `6945525`, llama.cpp
b12918 (`509468d`), f16 KV in both engines, both pinned to GPU 0 (`CUDA_VISIBLE_DEVICES=0`; llama.cpp
reports one device). MiniInfer ran its CUDA defaults as recorded in each run's `settings.cuda_modes`:
graph decode, vectorized decode attention, flash-attention prefill, GEMV `auto` (which chose the q8r
copy on this 15 GB GPU). Ratios are llama.cpp / MiniInfer, so below 1 means MiniInfer is faster.

| model | prompt | MiniInfer prefill / decode tok/s | llama.cpp prefill / decode tok/s | prefill ratio | decode ratio |
|---|---:|---|---|---:|---:|
| SmolLM2-360M | 128 | 8286 / 283.4 | 5460 / 282.8 | 0.66 | 1.00 |
| SmolLM2-360M | 512 | 12268 / 276.9 | 12316 / 276.5 | 1.00 | 1.00 |
| SmolLM2-360M | 1024 | 11303 / 268.7 | 14385 / 267.9 | 1.27 | 1.00 |
| SmolLM2-360M | 2048 | 10384 / 254.7 | 13418 / 251.3 | 1.29 | 0.99 |
| Llama-3.2-1B | 128 | 5745 / 157.2 | 3722 / 154.1 | 0.65 | 0.98 |
| Llama-3.2-1B | 1024 | 6070 / 153.7 | 7768 / 150.6 | 1.28 | 0.98 |

- Decode: level on SmolLM2-360M (within 1.3%); MiniInfer 2% faster on Llama-3.2-1B in this session.
- Prefill: MiniInfer is 1.5× faster at 128 tokens, level at 512; llama.cpp is 1.27–1.29× faster at
  1024–2048 tokens.
- GPU memory (each engine's own process, nvidia-smi): MiniInfer 1060 / 2884 MiB, llama.cpp 688 /
  1686 MiB (SmolLM2 / Llama-3.2-1B). Most of the difference is the repacked q8r weight copy that
  `auto` makes when memory is spare (367 / 1252 MiB, recorded as `cuda_q8_repacked_bytes`). In the same
  session `MININFER_CUDA_GEMV=q8` (no copy) used 0.56–0.69× of `auto`'s GPU memory at 2.5–5.4% lower decode
  speed with identical tokens (E39, [BENCHMARKS.md](#benchmarks)); that mode was not run head-to-head
  with llama.cpp. Peak RSS: MiniInfer 455 / 662 MiB, llama.cpp 657 / 1602 MiB.
- Against s18 (2026-12-11, where `llama-bench` split the model over both T4s; E38), llama.cpp's
  one-GPU prefill is lower at long prompts (SmolLM2 2048: 13418 vs 20791 tok/s; Llama-3.2-1B 1024:
  7768 vs 9237), so the s18 "1.2–2.0× faster at 1024–2048 tokens" becomes 1.27–1.29×. This compares two
  sessions. The s18 llama.cpp VRAM figures (397 / 821 MiB, GPU 0 only) are withdrawn.
- One session, medians of 6 runs over 2 rounds (SmolLM2) and 3 runs in 1 round (Llama-3.2-1B);
  llama.cpp's TTFT is derived from its prefill rate, not measured. Raw files:
  [`results/raw/kaggle-t4-2026-12-12/s19/`](results/raw/kaggle-t4-2026-12-12/TRANSFER.md) (`fair_bench*/`).
  Earlier sessions are kept as history: [s18](results/raw/kaggle-t4-2026-12-11/TRANSFER.md) (two
  GPUs for llama.cpp), [s16](results/raw/kaggle-t4-2026-12-10/s16/README.md),
  [s13](results/raw/kaggle-t4-2026-12-09/s13/README.md).

**Long context on a T4 (branch `eng/v0.5-phase3`, s27, 2026-12-17/19).** Colab Tesla T4,
Llama-3.1-8B / 3.2-3B Q4_K_M, 5 repetitions per side, engine order rotated, llama.cpp `-fa 1`. Ratios
are MiniInfer / llama.cpp; above 1 means MiniInfer is faster.

| KV cache | model | 4K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| f16, decode | 8B | 1.01 (no difference established) | 0.90 | 0.87 | 0.84 | does not fit |
| f16, decode | 3B | 0.90 | 0.81 | 0.94 | 0.84 | — |
| f16, prefill | 8B / 3B | 0.89 / 0.86 | 0.87 / 0.88 | 0.89 / 0.89 | 0.94 / 0.92 | — |
| int8 vs llama.cpp q8_0, decode | 8B | — | — | **1.62** | **2.14** | 2.90 (3 reps) |
| int8 vs llama.cpp q8_0, prefill | 8B | — | — | 0.90 | 0.92 | 0.98 (3 reps) |

- **The int8 decode advantage is against llama.cpp's quantized KV path only.** Where llama.cpp's f16
  cache fits, it decodes slightly faster than MiniInfer's int8 (0.94–0.96x).
- **Both engines fit 8B at 128K** with 8-bit KV.
- **Retrieval** (passkey in prose with 4 decoys) with int8 KV: 12/12 at 64K and 128K.
- **Perplexity at long context has not been measured.**
- **KVCacheX, concurrent sessions sharing a long prefix (8B, T4, 49152-token KV budget):**
  - Against llama.cpp **b12918** it finishes in 0.61–0.71x of llama-server's time (s27). That build
    has no cross-slot prefix sharing, so its unified-KV mode could not run the workload.
  - Current llama.cpp (**b13552**, with `--kv-unified` and cross-slot prefix copy) is **faster**:
    paired in one session (s31), it finishes 8 / 16 sessions 1.40x / 1.53x faster than MiniInfer's
    Phase IV batched decode, and 1.84x / 2.30x faster than its per-sequence decode.
    Details: `archive/reports/phase4/BENCHMARK_RESULTS.md`.
  - It is slower in sequential repeated-context workloads.

Full results, caveats and release blockers: [archive/reports/phase3-report.md](archive/reports/phase3-report.md),
[docs/competitive-analysis.md](docs/competitive-analysis.md).

**Linux, Kaggle CPU (2026-12-12, c2b, `41df248`, with the E41 x86 kernel):** 4 vCPUs (Intel Xeon
2.20 GHz, Broadwell: AVX2 + FMA, no VNNI), 31 GB RAM; same method and llama.cpp build, SmolLM2-360M
Q8_0, f16 KV, 6 runs per engine. llama.cpp is 2.6–3.2× faster at prefill and 1.6–1.8× faster at
decode here; MiniInfer uses less peak RSS (560 vs 639 MiB).

| prompt | MiniInfer prefill / decode tok/s | llama.cpp prefill / decode tok/s |
|---:|---|---|
| 128 | 52.9 / 22.84 | 137.8 / 40.91 |
| 512 | 46.1 / 19.48 | 130.6 / 32.92 |
| 1024 | 40.6 / 16.50 | 120.8 / 28.39 |
| 2048 | 33.2 / 12.76 | 106.2 / 20.35 |

- **The kernel's own effect** (same session, 2 interleaved rounds, kernel off = Candle's fallback):
  prefill 1.43–1.56× faster on SmolLM2-360M and 1.54–1.66× on Llama-3.2-1B at 128–2048 tokens,
  identical tokens, peak RSS unchanged (within 0.7%). Using it for decode too (`MININFER_CPU_Q8_GEMM=all`)
  makes decode 6–15% slower than Candle, so the default uses it for prefill only.
- The narrower gap than c1's (4.7–4.8× / 1.9–2.2×, table below) is not all the kernel: with the kernel
  off, MiniInfer also ran 1.2–1.4× faster than in c1 on the same instance type, and llama.cpp's
  prefill 1.17× faster, so part of the change is session-to-session variance. Raw files:
  [`results/raw/kaggle-cpu-2026-12-12/`](results/raw/kaggle-cpu-2026-12-12/TRANSFER.md).

**Earlier: Kaggle CPU (2026-12-11, c1, the release head `aac1c28`, before E41):** 4 vCPUs (Intel Xeon 2.20 GHz,
AVX2), 31 GB RAM; same method and llama.cpp build, SmolLM2-360M Q8_0, f16 KV, 6 runs per engine.
llama.cpp is 4.7–4.8× faster at prefill and 1.9–2.2× faster at decode here; MiniInfer uses less
peak RSS (563 vs 639 MiB).

| prompt | MiniInfer prefill / decode tok/s | llama.cpp prefill / decode tok/s |
|---:|---|---|
| 128 | 24.7 / 18.19 | 117.6 / 40.86 |
| 512 | 23.3 / 16.20 | 111.2 / 33.55 |
| 1024 | 21.8 / 14.24 | 103.8 / 27.95 |
| 2048 | 19.6 / 11.13 | 91.9 / 21.00 |

The same session repeated the E37 memory A/B on Linux (3 interleaved rounds, untiled
`MININFER_CPU_PREFILL_TILE_MB=0` vs the tiled default): peak RSS with the default is 0.81× / 0.71×
of untiled at 2048 / 4096 tokens on SmolLM2-360M (634.8 vs 784.0, 803.3 vs 1127.9 MiB) and 0.83× /
0.71× on Llama-3.2-1B (1625 vs 1949, 1759 vs 2470 MiB), no change at 512, speed within 1.5%, tokens
identical. Raw files: [`results/raw/kaggle-cpu-2026-12-11/`](results/raw/kaggle-cpu-2026-12-11/TRANSFER.md).
