# Experiment log

Chronological record of every measurement and decision behind MiniInfer v0.1. Raw data for
each benchmark entry is in `results/raw/` (file named per entry). Numbers here are copied
from those files or from command output in the development session of 2026-11-21; nothing is
estimated unless marked "estimate".

Machine for all entries: Apple M1 (4 performance + 4 efficiency cores), 8 GB unified memory,
macOS 15.5, Rust 1.99.1, Candle 0.11.1. The machine was not idle: other applications were
running and the system used 1.5 GB of swap during the competitor runs.
Model: `smollm2-360m-instruct-q8_0.gguf` from `HuggingFaceTB/SmolLM2-360M-Instruct-GGUF`,
sha256 `48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201`, 386,404,992 bytes,
225 Q8_0 + 65 F32 tensors, tied embeddings. Tokenizer: `tokenizer.json` from
`HuggingFaceTB/SmolLM2-360M-Instruct`.

## E1. First end-to-end run (CPU, default 8 threads)
`mininfer run --prompt "Explain how CPU cache works" --max-tokens 128`: coherent answer,
load 368 ms, prefill 35 tokens at 38.2 tok/s (cold: includes one-time weight repacking),
decode 46.35 tok/s, peak RSS 789.8 MiB.

## E2. Correctness
- Prefill logits vs Candle `quantized_llama` (same file, same ops): max |diff| = 0.0.
- With Q8_0 weights, logits from differently shaped evaluations (chunked vs single prefill,
  incremental vs uncached) differ by up to ~1.1 in absolute value but argmax agrees. Cause:
  Candle's CPU Q8_0 matmul quantizes activations to int8 per 32-element block; a 1e-7 f32
  rounding difference can flip an int8 rounding step and this amplifies over 32 layers.
- Proof: with `CANDLE_DEQUANTIZE_ALL=1` (weights dequantized to f32, all matmuls f32) the same
  comparisons give max |diff| 7.8e-5 (incremental vs uncached), 2.5e-5 (chunked(7) vs single),
  0.0 vs Candle, and greedy tokens identical to Candle's reference for 32 steps.
- Q8 mode, teacher-forced vs Candle reference over 32 greedy steps: 2 disagreements, at
  top-2 margins 0.0049 and 0.036 logits (near-ties).
- vs llama.cpp (llama-completion 0.7.0 / build 11669, `--temp 0`, same raw ChatML prompt):
  identical text for the first 161 characters, then MiniInfer (Q8 CPU) picks " The" where
  llama.cpp (CPU and Metal) picks " Here". MiniInfer's margin at that step: 0.018 logits.
  With f32-dequantized weights MiniInfer picks " Here" and continues like llama.cpp.
  MiniInfer on Metal produced llama.cpp's text for all 64 tokens compared.
- f16 KV cache vs f32: max prefill logit diff 0.649 (Q8 mode), 0.090 (f32 mode).

## E3. Thread count (CPU)
Prompt 128 / 512, 64 generated tokens, 3 runs:
- 8 threads: prefill 221 / 222 tok/s, decode 40.0 / 34.6 tok/s.
- 4 threads: prefill 223 / 194 tok/s, decode 62.7 / 47.8 tok/s.
Decision: default thread count = performance cores (`hw.perflevel0.physicalcpu`).

## E4. Prefill row alignment hypothesis (rejected)
Candle's packed NEON kernels select on `m == 1` or `m % 4 == 0`. Prompts of 125-128 tokens
prefilled at 229.8-233.7 tok/s: no measurable penalty for unaligned row counts, so no padding.

## E5. Cold start
Candle's CPU backend repacks each Q8_0 weight on first use (cached in a OnceLock); the Metal
backend compiles pipelines on first use (first Metal prefill: 19.2 s for 35 tokens).
Decision: `LlamaModel::warmup()` at load (4-token prefill + 1 decode on a throwaway cache),
reported separately. After it: CPU TTFT for a 37-token prompt 124 ms (was 762 ms),
warm-up 650 ms.

## E6. Memory attribution (CPU, max_ctx 2048, `examples/mem_phases`)
| phase | peak RSS |
|---|---|
| model loaded (weights 366.8 MiB) | 438.4 MiB |
| KV cache allocated (160 MiB) | 593.4 MiB |
| first 1-token forward | 905.0 MiB (+312: repacked weight copy) |
| 511-token prefill | 1137.8 MiB (+233: activations) |
| 16 decode steps | 1138.3 MiB |
Candle 0.11.1 keeps both the original and the repacked (Q8_0x4) blocks; there is no switch to
drop either. The estimator now includes this copy on CPU: estimate 1104.3 MiB for this
configuration (measured 1137.8 MiB). On Metal there is no repack copy: peak RSS 507-535 MiB.

## E7. Decode attention profile (`examples/attn_bench`, one layer, 5 kv heads x 3 groups, d=64)
µs per decode-step attention, CPU 4 threads:
| L | strided K view | contiguous copy | K stored transposed | q@K^T only (strided) |
|---|---|---|---|---|
| 64 | 60.6 | 66.4 | 44.6 | 16.3 |
| 512 | 204.0 | 257.2 | 131.6 | 109.7 |
| 1024 | 375.9 | 508.3 | 209.1 | 214.9 |
| 2048 | 661.5 | 1224.7 | 358.7 | 426.0 |
f16 K/V: no gain on CPU (664.9 µs at 2048). Decision: store K as `(kv_heads, head_dim, max_ctx)`
on CPU.

## E8. KV cache layouts end to end (CPU, decode tok/s, 2 interleaved repetitions)
Files: `results/raw/ctx_scaling_cpu_<layout>_rep{1,2}.json`. Prompt 64 / 1024 / 1984, 32 tokens.
| layout | 64 | 1024 | 1984 |
|---|---|---|---|
| contiguous, K transposed | 81.0 / 80.7 | 49.3 / 49.4 | 36.4 / 36.3 |
| contiguous, K row-major | 79.5 / 60.3 | 42.0 / 38.3 | 28.7 / 27.8 |
| concat (Candle quantized_llama style) | 77.1 / 68.6 | 35.2 / 31.1 | 21.3 / 19.9 |
At 1984 tokens: transposed K is +29% over row-major K and +76% over concat.

## E9. Metal
- Candle 0.11.1 Metal matmul rejects the transposed-K prefix view ("Invalid arguments",
  strided rhs). Metal therefore uses row-major K (`build_cache` picks per device).
- Files `results/raw/ctx_scaling_metal_*.json`, decode tok/s at 64 / 1024 / 1984:
  contiguous 79.9 / 66.7 / 54.8; concat 77.0 / 46.1 / 32.3. Prefill 804 / 453 / 333 tok/s.
- Metal correctness: argmax equal to CPU, max logit diff 0.564; incremental vs uncached on
  Metal 0.012 (Metal's quantized matmul does not quantize activations).

## E10. In-session prefix reuse (CPU), `results/raw/prefix_reuse_cpu.json`
Shared prefix + distinct 16-token question; arms interleaved request by request.
| prompt | no reuse TTFT p50 | reuse TTFT p50 | decode no reuse / reuse |
|---|---|---|---|
| 272 | 1189.1 ms | 121.5 ms | 66.45 / 69.17 |
| 1040 | 5848.0 ms | 144.5 ms | 47.52 / 44.15 |
Methodology finding: in a first, non-interleaved version the reuse arm always ran second and
showed 35.4 vs 45.7 tok/s decode; interleaving removed the gap (order/thermal bias on a
fanless machine).

## E11. KVCacheX integration (CPU), `results/raw/kvx_*_cpu*.json`
Arms interleaved per request; 6 measured runs after 2 warm-up runs; 32 generated tokens.
Alternating scenario (two different prefixes, A B A B ...), KVCacheX pool = 4 contexts:
| prompt | arm | reused tokens | TTFT p50 | decode tok/s | KV reserved |
|---|---|---|---|---|---|
| 528 | no-reuse | 0 | 2589.8 ms | 60.56 | 160 MiB |
| 528 | lcp-reuse | 0 | 2602.7 ms | 60.25 | 160 MiB |
| 528 | kvcachex (mirror) | 512 | 162.3 ms | 59.75 | 800 MiB |
| 528 | kvcachex (gather) | 512 | 161.3 ms | 24.70 | 640 MiB |
| 1040 | no-reuse | 0 | 5386.3 ms | 47.81 | 160 MiB |
| 1040 | lcp-reuse | 0 | 5718.2 ms | 47.54 | 160 MiB |
| 1040 | kvcachex (mirror) | 1024 | 220.9 ms | 46.00 | 800 MiB |
| 1040 | kvcachex (gather) | 1024 | 205.1 ms | 12.96 | 640 MiB |
Shared-prefix scenario (same pool): lcp-reuse TTFT 126.4 / 152.1 ms vs kvcachex 154.3 /
211.5 ms at 528 / 1040; decode equal within noise for mirror; gather 25.0 / 14.9 tok/s.
Pool = 1 context (128 blocks, 320 MiB with mirror), alternating 1040: 976 tokens reused,
35 evictions, TTFT 479.2 ms vs 5391.0 ms no-reuse, decode 48.74 vs 49.30 tok/s.
Prefix hit accounting (pool 4, alternating 1040): 384 of 520 queried blocks hit (includes
the cold first occurrence of each prefix), 0 evictions.

## E12. Competitors (3 rounds, engine order rotated, 20 s cool-down, 5 runs per cell)
Raw: `results/raw/competitors/round{1,2,3}/`, summary `results/raw/competitors/summary.md`
and `summary.csv`. 64 generated tokens; llama.cpp 0.7.0 build 11669 (`llama-bench`,
flash_attn auto); mlx-lm 0.32.2 / mlx 0.32.4. Cells: median over rounds (min-max).
llama.cpp TTFT is derived as N / prefill rate (llama-bench does not measure TTFT).

| backend | N | engine | prefill tok/s | decode tok/s |
|---|---:|---|---|---|
| cpu | 128 | MiniInfer | 236.0 (224.2-244.8) | 69.93 (63.86-73.52) |
| cpu | 128 | llama.cpp | 211.2 (201.8-211.9) | 72.51 (52.66-73.21) |
| cpu | 512 | MiniInfer | 197.5 (196.9-210.6) | 55.49 (54.04-59.30) |
| cpu | 512 | llama.cpp | 165.6 (161.4-180.8) | 42.16 (38.93-44.94) |
| cpu | 1024 | MiniInfer | 171.6 (166.1-183.4) | 43.01 (42.38-45.72) |
| cpu | 1024 | llama.cpp | 126.0 (116.1-130.5) | 31.62 (26.25-33.41) |
| metal | 128 | MiniInfer | 748.1 (496.4-776.5) | 78.36 (55.68-80.37) |
| metal | 128 | llama.cpp | 1171.6 (1158.3-1876.8) | 63.34 (57.43-63.50) |
| metal | 128 | MLX-LM* | 624.1 (545.2-626.7) | 99.63 (85.59-99.67) |
| metal | 512 | MiniInfer | 539.8 (456.3-544.5) | 70.46 (62.92-71.64) |
| metal | 512 | llama.cpp | 1286.6 (1161.3-1335.4) | 61.00 (58.08-61.31) |
| metal | 512 | MLX-LM* | 910.7 (812.9-915.5) | 75.50 (70.94-75.63) |
| metal | 1024 | MiniInfer | 440.5 (411.0-450.3) | 62.26 (55.97-63.54) |
| metal | 1024 | llama.cpp | 1254.4 (1117.1-1258.3) | 59.21 (51.84-59.37) |
| metal | 1024 | MLX-LM* | 980.0 (889.0-983.7) | 63.85 (62.79-70.02) |
*MLX-LM: different weights file (8-bit g64 conversion), directionally comparable only.

Robust (ranges do not overlap): on CPU, MiniInfer prefill and decode are higher than
llama.cpp at 512 and 1024 tokens; at 128 tokens decode is a tie. On Metal, llama.cpp prefill
is 1.6-2.8x MiniInfer's at every length; MiniInfer's Metal decode is higher than llama.cpp's
at 512 (62.9-71.6 vs 58.1-61.3); at 128 and 1024 the ranges overlap. Peak memory: MiniInfer
CPU 1201 MiB (repack copy, E6), MiniInfer Metal 514 MiB, MLX-LM 598-1081 MiB (mx peak
memory, a different measure from RSS); llama-bench reports no memory.
Not compared: LM Studio (not installed), Ollama (server not running; not started).
A first single-pass run showed llama.cpp Metal pp128 at 437 tok/s against 1075-1716 tok/s in
standalone reruns; this is why the comparison uses rotated rounds and reports ranges.
