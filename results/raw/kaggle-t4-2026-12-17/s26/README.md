# T4 session s26 (Kaggle commit run 384176891, 2026-12-17)

First GPU run of the Phase III changes (E57–E60). Stages `env,setup,build,test,p3ab,nsys`.

- **Code:** MiniInfer a50d06f (`eng/v0.5-phase3`, dirty=0); KVCacheX c949b89 (the pinned dependency).
- **Machine:** Tesla T4 ×2 (cc 7.5, driver 580.178.04, CUDA 13.0, nvcc 13.0.88), 4 vCPU Xeon
  @ 2.00 GHz, 31 GB RAM. One GPU per process (`CUDA_VISIBLE_DEVICES=0`, recorded in every report).
- **Models** (sha256 as recorded in each report):
  - Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c`
  - Llama-3.2-3B-Instruct-Q4_K_M.gguf `6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff`
  - Llama-3.2-1B-Instruct-Q8_0.gguf `432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3` (priming only)
- **Stage status:** env 0, setup 0, build 0 (1066 s), test 1 (see below), p3ab 0 (4293 s),
  nsys **skipped**: `SESSION_BUDGET=6600` was too small once p3ab took 4293 s. The profile moves to s27.

## Files

- `p3ab_summary.txt`: verbatim. Its sha256 (`f0b26153…`) equals the run's `manifest.json` entry.
- `p3ab_points.jsonl`: one line per p3ab report (49 = 48 A/B files + the priming run). Each line
  carries the report's sha256 and size (all 49 equal the run's `manifest.json`), the switches that
  differ between arms (`flash`, `int8_env`, `gemv_k`; the rest were the same in every file:
  decode Graph, gemv Auto, 4 int8 sink positions, auto splits, Prefetch loads), and per context:
  `[prompt_tokens, prefill_tok_s, decode_tok_s, ttft_ms, generated_tokens, kv_allocated_bytes,
  sha256(output tokens)[:16]]`. It was transcribed in the browser from the run's Output
  (`/code/out/384176891?path=s26/p3ab/...`); recomputing medians and ranges from it reproduces
  `p3ab_summary.txt` exactly. The full reports stay in that Kaggle output.

## Method (stage `p3ab`)

One priming run (1B, 512 tokens) so kernel JIT stays out of the measurements. Then three rounds;
each round runs every arm once per model, in an order rotated per round. One process per arm and
model; each process measures every context once (`runs=1`, `warmup=0`). The three per-round values
of a cell are its individual measurements: the summary's `[min-max]` with its median are all
three of them.

| group | switch | KV | contexts | generated |
|---|---|---|---|---|
| `int8pf` (E60) | `MININFER_CUDA_FLASH_KERNEL=v1\|v2` | int8 | 4096, 16384, 32768 | 8 |
| `int8dec` (E59) | `MININFER_CUDA_DECODE_INT8=off\|on` | int8 | 4096, 32768 | 64 |
| `gemvk` (E57) | `MININFER_CUDA_GEMV_K=candle\|nw1\|nw2\|nw4` | f16 | 4096, 32768 | 64 |

## Results

- **E60, int8 prefill on flash v2:** x1.002 to x1.189 over v1 (8B 32K: 457.8 → 544.4 tok/s).
  Above 1.00 at all six points; at 3B 4K the ranges overlap (noise level).
- **E59, int8 K/V on the graph decode step:** x1.007 to x1.197 (3B 32K: 25.3 → 30.3 tok/s;
  8B 32K: 16.2 → 18.3). At 4K the ranges overlap.
- **E57, k-quant GEMV:** nw1 x1.023 to x1.055 over Candle, ranges disjoint at three of four points
  (touching at 3B 32K); nw2 x1.006 to x1.013; nw4 x0.969 to x0.996 (slower).
- **Output tokens:** identical across the arms of every group, every round and every context
  (66 comparisons). This is weak evidence: the benchmark prompt is repetitive filler and the models
  continue its pattern (8B and 3B emit the same tokens). Kernel correctness rests on the tests.
- `decode_forward_ms` (in the full reports) is not comparable between `int8dec` arms: the graph
  path's fused step is counted as sampling time.

## Tests (`test.log`, both weight modes)

`tests/cuda.rs`: 22/23 with `CANDLE_DEQUANTIZE_ALL=0`, 21/23 with `=1`. Passed for the first time
on a GPU: `cuda_int8_kv_cache_matches_f16_cache` (E58 sink protection, original 3.0 bound, every
case), `cuda_int8_device_decode_matches_ordinary_int8_decode` (E59),
`cuda_kquant_gemv_decode_matches_candle` (E57, both modes), `cuda_kquant_gemv_matches_candle_qmatmul`
(E57, quantized mode: max |dy| / (|W||x|) ≤ 3.7e-8 over the tested Q4_K/Q6_K matrices). kvx 4/4 in
both modes; `env_switches` 1/1.

Failures, both in the tests, fixed in 5fadbf0 and not yet re-run on a GPU:

- `cuda_int8_kv_kernels_match_f64_reference` (both modes): the test passed K/V as
  `(1, kvh, s, d)` to `KvCache::append`, which takes `(kvh, s, d)`; it failed on its first append,
  before any kernel ran. **The f64-reference check of the int8 kernels (including E60) has
  therefore not run on a GPU.**
- `cuda_kquant_gemv_matches_candle_qmatmul` (`=1` only): CUDA out of memory on the 3B model's tied
  vocabulary head (f32 fixture models plus Candle's dequantizing reference). The test now skips the
  head in that mode; the quantized mode still covers it.
