# s29: Kaggle T4, run 385660123 (notebook version 6), 2026-12-21

- Commit under test: MiniInfer `eng/v0.6-phase4` (KVCacheX f36d8ee, batched decode).
- Stages: env, setup, build, kvxbatch, test, sharedpfx.
- Ended with "Canceled by request. Exit code 137" after 19149 s. I did not issue that cancel; the cause is unknown.
- Kaggle kept the output files (12.2 MB).
- Files were read in the Kaggle output viewer and transcribed here. Nothing was downloaded.
- `kvxbatch/batch_bench.log` is a byte copy: its sha256 `1c99d3179f4f25795b9887308be21c1c17ae94e5c1cdce9a873334be0a77ec38` (7041 B) equals the run's `manifest.json`.
- The run manifest predates the sharedpfx stage, so it has no hashes for the sharedpfx files. The numbers below are transcribed from `s29/sharedpfx.log` (59015 B) without a hash.

## kvxbatch (KVCacheX batched split-K decode, attention only)

- `batch_gpu` (tests/batch_gpu.rs): 4/4 pass; max |batched − single-sequence| ≤ 1.49e-7.
- `kvx-batch-bench --rounds 5`: see `kvxbatch/batch_bench.log`. ms/step medians, per-seq → batched:

| case | f16 | int8 | f32 |
|---|---|---|---|
| 8B shared 8K + own 256, B4 | 61.0 → 27.6 (×2.21) | 63.0 → 28.3 (×2.23) | 55.3 → 29.8 (×1.86) |
| 8B shared 8K + own 256, B8 | 124.5 → 50.9 (×2.45) | 128.8 → 53.7 (×2.40) | 115.8 → 56.4 (×2.05) |
| 8B shared 8K + own 256, B16 | 260.8 → 123.8 (×2.11) | 270.1 → 126.4 (×2.14) | 255.1 → 140.2 (×1.82) |
| 8B distinct 8448, B8 | 139.6 → 75.4 (×1.85) | 139.3 → 73.1 (×1.90) | 124.7 → 88.9 (×1.40) |
| 8B short 512, B8 | 13.6 → 3.6 (×3.77) | 13.7 → 3.2 (×4.24) | 12.3 → 4.9 (×2.52) |
| 8B single 8448, B1 | 17.5 → 9.8 (×1.79) | 17.6 → 9.5 (×1.85) | 16.1 → 11.4 (×1.42) |
| 1B shared 2K + own 128, B8 | 30.2 → 12.7 (×2.38) | 30.9 → 13.7 (×2.26) | 31.2 → 13.4 (×2.33) |

- The batched kernel uploads one plan per step (96 over the run), against 12288 table uploads per-seq at B8.
- Sequence-fastest block order: ×0.69–×1.05 against sequence-major; most cases ×0.99–×1.01. Rejected.

## test (tests/cuda.rs, four passes)

| pass | result |
|---|---|
| `CANDLE_DEQUANTIZE_ALL=0`, default kernels | 24/24 pass, including the new `kvx::cuda_kvcachex_batched_decode_matches_per_sequence` (its first GPU pass) |
| `=0`, `MININFER_KVX_ATTN=reference` | batched test FAILS: "F16 KVCacheX storage needs the split-K kernel". A test bug: the reference kernel refuses f16/int8 pools by design. Fixed in 654bf93 (f32 only in that pass). |
| `=1`, default | `cuda_kquant_gemv_matches_candle_qmatmul`: CUDA OOM at `q.dequantize`; batched test: OOM allocating its 80 MiB pool |
| `=1`, reference | batched test (first in the filter) HUNG until the stage timeout (5400 s), with no output. Cause unknown; diagnosed by s31 stage `dbg`. |

## sharedpfx (8B Q4_K_M, budget 49152 tokens, 8448-token prompts, 128 generated tokens per session)

Columns: peak concurrency, makespan ms, gen tok/s, TTFT p50 ms, TTFT p95 ms, reused tokens. Per-round lines from the log.

| workload | arm | r1 | r2 | r3 |
|---|---|---|---|---|
| distinct-8 | kvcachex | 5, 123241, 8.3, 51403, 110466, 0 | 5, 123097, 8.3 | 5, 122968, 8.3 |
| distinct-8 | kvcachex-batch | 5, 115485, 8.9, 51143, 105312, 0 | 5, 115582, 8.9 | 5, 115487, 8.9 |
| distinct-8 | kvcachex-noshare | 5, 123065, 8.3 | 5, 122995, 8.3 | 5, 122970, 8.3 |
| distinct-8 | kvcachex-noshare-batch | 5, 115611, 8.9 | 5, 115567, 8.9 | 5, 115434, 8.9 |
| distinct-8 | contiguous | 5, 112853, 9.1 | 5, 112654, 9.1 | 5, 112724, 9.1 |
| distinct-8 | llama np-fit | 5, 93618, 10.9 | 5, 93421, 11.0 | 5, 93435, 11.0 |
| shared-8 | kvcachex | 8, 43799, 23.4, 13038, 14592, 57344 | 8, 44433, 23.0 | 8, 44484, 23.0 |
| shared-8 | kvcachex-batch | 8, 33273, 30.8, 13249, 14820, 57344 | 8, 33420, 30.6 | 8, 33419, 30.6 |
| shared-8 | kvcachex-noshare | 5, 123132, 8.3 | 5, 123092, 8.3 | 5, 123025, 8.3 |
| shared-8 | kvcachex-noshare-batch | 5, 115669, 8.9 | 5, 115491, 8.9 | 5, 115543, 8.9 |
| shared-8 | contiguous | 5, 112731, 9.1 | 5, 112733, 9.1 | 5, 112679, 9.1 |
| shared-8 | llama np-fit | 5, 65941, 15.5, reused 24576 | 5, 65895, 15.5 | 5, 65885, 15.5 |
| shared-16 | kvcachex | 16, 60678, 33.8, 14643, 17491, 122880 | (cancelled) | |
| shared-16 | kvcachex-batch | 16, 41064, 49.9, 14790, 17666, 122880 | | |
| shared-16 | kvcachex-noshare | 5, 245611, 8.3 | | |
| shared-16 | kvcachex-noshare-batch | 5, 230482, 8.9 | | |

- Peak VRAM: MiniInfer KVCacheX arms 11266 MiB; contiguous 10500 MiB; llama np-fit 10102–10104 MiB.
- Pinned llama.cpp b12918: `kvu` failed every round ("Context size has been exceeded"), because at b12918 cross-slot sharing does not exist and the unified cache holds 49152 cells for 8 × 8.5K tokens.
- The native-share/noshare arms failed with FileNotFoundError. `build_llama_shared` was called only from `s_repctx`, not from `s_sharedpfx`; fixed in 654bf93.

### Batched vs per-sequence (the fixed adoption criterion)

Criterion, fixed before the run: batched makespan ≤ per-seq makespan in every paired round at every session count.

| workload | per-seq median | batched median | ratio | rounds where batched ≤ per-seq |
|---|---|---|---|---|
| distinct-8 (sharing on) | 123097 | 115487 | ×1.066 | 3/3 |
| distinct-8 (sharing off) | 122995 | 115567 | ×1.064 | 3/3 |
| shared-8 (sharing on) | 44433 | 33419 | ×1.330 | 3/3 |
| shared-8 (sharing off) | 123092 | 115543 | ×1.065 | 3/3 |
| shared-16 (sharing on) | 60678 | 41064 | ×1.478 | 1/1 (only round 1 ran) |
| shared-16 (sharing off) | 245611 | 230482 | ×1.066 | 1/1 |

The criterion holds on every pair measured. shared-16 has one round, because the run was cancelled.

### Output tokens (read from `mi_shared-8_*_r{1,2}.json`, `extra.raw[0].requests[].tokens`; 128 tokens per request)

| comparison (shared-8) | identical sequences | first differing token index |
|---|---|---|
| batched r2 vs batched r1 | 8/8 | none: batched is deterministic across rounds |
| batched r1 vs per-seq r1 | 6/8 | s0 at 1, s2 at 1 (the first decoded token) |
| contiguous r1 vs per-seq r1 | 5/8 | s0 at 1, s2 at 1, s7 at 0 (prefill token) |
| contiguous r1 vs batched r1 | 5/8 | s0 at 58, s2 at 1, s7 at 0 |

- The two sequences where batched differs from per-seq also differ between per-seq and the independent contiguous-cache path, at the same position.
- On s2 all three paths disagree on token 1, and on s0 batched follows contiguous for 58 tokens.
- The prompts are random token ids (`shared_prefix.py make`), so near-ties are common. This fits argmax near-ties under different summation orders, not a batched-path defect.
- Logits are not recorded here. The step-by-step logits evidence is the GPU test `kvx::cuda_kvcachex_batched_decode_matches_per_sequence` (passed).

### Where the time goes (`extra.raw[0].stats`, shared-8 r1)

| arm | prefill (10240 tok) | decode (127 steps × 8 rows) | decode ms/step |
|---|---|---|---|
| per-seq | 14591 ms | 28855 ms | 227.2 |
| batched | 14819 ms | 18098 ms | 142.5 (×1.59) |

- Prefill is ~45% of the batched makespan and does not change with batching.
- s0's 8448-token prefill reaches its first token at 11665 ms. Each 256-token suffix after a prefix hit then takes ~450 ms.
- Batched arm counters (`kvx_launch`): 127 plan uploads, 4064 batched write/decode/combine launches (32 layers × 127 steps), and 24 single-table uploads (prefill).
