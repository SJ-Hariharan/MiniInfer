# Phase IV benchmark results

All runs: Kaggle Tesla T4 (cc 7.5, 15 GB, 70 W cap). Model: Llama-3.1-8B-Instruct Q4_K_M unless stated.
Raw records: `results/raw/kaggle-t4-2026-12-21/{s29,s30,s31}/README.md`. Evidence class [W] =
wall-clock GPU record. Every comparison names its session. A comparison across sessions is marked as
such and is weaker than a paired one.

## 1. Batched paged decode (P1): attention-only kernel bench (s29, 5 rounds, median ms/step)

| case | f16 per-seq → batched | int8 | f32 |
|---|---|---|---|
| shared 8K + own 256, B4 | 61.0 → 27.6 (×2.21) | ×2.23 | ×1.86 |
| shared 8K + own 256, B8 | 124.5 → 50.9 (×2.45) | ×2.40 | ×2.05 |
| shared 8K + own 256, B16 | 260.8 → 123.8 (×2.11) | ×2.14 | ×1.82 |
| distinct 8448, B8 | 139.6 → 75.4 (×1.85) | ×1.90 | ×1.40 |
| short 512, B8 | 13.6 → 3.6 (×3.77) | ×4.24 | ×2.52 |
| single 8448, B1 | 17.5 → 9.8 (×1.79) | ×1.85 | ×1.42 |
| 1B shared 2K + own 128, B8 | 30.2 → 12.7 (×2.38) | ×2.26 | ×2.33 |

The B1 row (×1.8) says part of the gain is the new kernel itself (vector loads plus a one-position
prefetch, B4 in BOTTLENECKS), not only batching. With the vector kernel, f16 and int8 pools are now
faster than f32 at long context (8448: f16 75.4, int8 73.1, f32 88.9 ms at B8). That reverses the
s28 result for the old split-K kernel.

## 2. Batched vs per-sequence, end to end (s29, 3 paired rounds, arm order rotated)

8B, f16 KVCacheX pool, budget 49152 tokens, 8448-token prompts (8192 shared + 256 own) and 128 generated tokens per session (127 decode steps), all requests at t = 0.

| workload | per-seq makespan (median) | batched | ratio | batched ≤ per-seq |
|---|---|---|---|---|
| shared-8 (8K shared prefix) | 44433 ms | 33419 ms | ×1.33 | 3/3 rounds |
| distinct-8 | 123097 ms | 115487 ms | ×1.07 | 3/3 |
| shared-8, sharing off | 123092 ms | 115543 ms | ×1.07 | 3/3 |
| shared-16 | 60678 ms | 41064 ms | ×1.48 | 1/1 (run cancelled after round 1) |

The fixed adoption criterion (batched ≤ per-seq in every paired round, every session count) holds
on every pair measured.

Outputs (128 tokens × 8 sequences, shared-8):
- Batched is deterministic across rounds.
- It matches per-seq on 6/8 sequences.
- On the other 2, the first decoded token differs, and the independent contiguous-cache path differs there too. That points to near-ties on random-token prompts (s29 README).
- The step-by-step logits evidence is the GPU test `kvx::cuda_kvcachex_batched_decode_matches_per_sequence` (passed).

Time split (shared-8 r1, B=8 at ~8.5K context):

| | prefill | decode |
|---|---|---|
| per-seq | 14.6 s | 227 ms/step |
| batched | 14.8 s | 142.5 ms/step |

Batching speeds up decode ×1.59. Prefill is unchanged and is ~45% of the batched makespan.

## 3. Against llama.cpp: shared-prefix concurrency

| session | workload | engine / arm | makespan median | tok/s |
|---|---|---|---|---|
| s30 | shared-8 | llama.cpp b13552 `kvu` (cross-slot prefix copy, #32358) | 24093 ms (r1 26187, r2 21998) | 42.8 |
| s30 | shared-8 | MiniInfer per-seq | 45895 ms (44084, 47707) | 22.3 |
| s30 | shared-8 | llama.cpp np-fit | 68680 ms | 15.0 |
| s29 | shared-8 | MiniInfer **batched** | 33419 ms | 30.6 |
| s29 | shared-8 | llama.cpp b12918 np-fit | 65895 ms | 15.5 |

- Paired in s30: current llama.cpp (`kvu`) is **×1.90 faster** than MiniInfer per-seq.
- Across sessions: llama.cpp `kvu` (s30) is about ×1.39 faster than MiniInfer batched (s29).
- The Phase III claim (E61: MiniInfer 1.51× over llama-server at 8 sessions) was measured against
  b12918, whose `kvu` could not run this workload. It does **not** hold against llama.cpp b13552.
- s31 measures MiniInfer batched and llama `kvu` in the same session: section 5.
- Rough decomposition of the remaining gap, from client TTFT and makespan:
  - llama `kvu` reaches its last first token by ~11 s (p95), against 14.8 s for MiniInfer.
  - llama decodes the remaining 127 steps in ~13 s (~100 ms/step), against 142.5 ms/step for MiniInfer batched.
  - So prefill (×1.35) and decode (×1.4) each account for about half the gap.

## 4. Long-context quality and decode (s30)

| 8B, 32K × 6 chunks | ppl | top-1 vs contiguous f16 |
|---|---|---|
| contiguous f16 | 9.4985 | — |
| contiguous int8 (sinks f16) | 9.4981 | 97.41% |
| KVCacheX paged f16 | 9.4974 | 97.56% |
| KVCacheX paged int8 (no sinks) | 9.5040 ± 0.0765 | 97.44% |

Decode per token, nsys (s30):

| ctx | total | attention | GEMV |
|---|---|---|---|
| 4K | 40.6 ms | 3.8 ms | 35.2 ms |
| 32K | 63.5 ms | 20.4 ms | 41.3 ms |

GEMV is 17% slower at 32K because the decode SM clock is 17% lower under the 70 W cap. That
attributes MiniInfer's GEMV growth with context. The 32K gap to llama.cpp (B5) stays open until both
engines are measured with the same clock log.

## 5. Paired in one session against llama.cpp b13552 (s31, 3 rounds per arm, rotated)

| sessions | MiniInfer per-seq | MiniInfer batched | llama.cpp `kvu` | llama.cpp native-share |
|---|---|---|---|---|
| 8 | 46052 ms | 35113 ms | **25084 ms** | 25852 ms |
| 16 | 63252 ms | 42170 ms | 27826 ms | **27534 ms** |

- **MiniInfer batched is ×1.40 (8 sessions) and ×1.53 (16 sessions) slower than the best llama.cpp arm.** Per-seq is ×1.84 and ×2.30 slower.
- Native explicit sharing through the C API (`llama_memory_seq_cp`) matches llama-server's cross-slot copy (within 3%). The server is not hiding a faster path.
- Batched vs per-seq decode: ×1.47 at 8 sessions, ×1.93 at 16.
- Prefill is unchanged by batching: 13.8–15.4 s at 8 sessions, 18.4–18.5 s at 16. llama.cpp reaches its p95 first token 4 s earlier at both sizes.
- VRAM: MiniInfer 11266 MiB, llama.cpp 10834–10940 MiB.
- Output tokens: batched matches per-seq on 6/8 and 13/16 sequences; each arm repeats exactly across rounds.
- Record: results/raw/kaggle-t4-2026-12-21/s31/README.md, with byte copies whose sha256 equals the run manifest.

- s32 repeated shared-8 in another session: MI batched 33801 ms vs llama.cpp `kvu` 25020 ms (×1.35).
- xInfer cannot run this workload on a T4. s31: no toolchain (fixed). s32: it builds and loads, but rejects every request (`Inputs token length 9129 exceed max_model_len 4456`). It caps each request at KV pool / max-num-seqs (35648 / 8) without counting prefix sharing, and eight 9k-token sessions need more KV than the T4 has free. Record: results/raw/kaggle-t4-2026-12-21/s32/README.md.
