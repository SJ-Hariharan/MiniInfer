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

## E13. Fused Metal SDPA for single-token decode (branch `exp/metal-sdpa-decode`, 2026-11-21)

**Applicability (Candle 0.11.1 source, `candle-nn/src/ops.rs` `Sdpa`, `candle-metal-kernels`
`sdpa_vector[_2pass]`).** `candle_nn::ops::sdpa(q, k, v, mask, do_causal, scale, softcap)`
exists; with `q_seq == 1` it runs `sdpa_vector` (one pass) or, from 1024 keys,
`sdpa_vector_2pass`. Supported: head_dim 32/64/72/80/96/128/256/512, f32/f16/bf16, GQA
natively (`kv_head = head / gqa_factor`, same mapping as MiniInfer), no mask needed for
decode. The kernel indexes `kv_head * stride[1] + pos * D + i`, i.e. it takes the head stride
but assumes positions are `D` apart and the last dim is contiguous. MiniInfer's Metal cache
(row-major K, E9) gives prefix views `(1, kv_heads, L, 64)` with strides `(_, max_ctx*64, 64, 1)`,
which satisfy that, so no K/V copy or replication is needed. No dependency change.

**Change.** `DecodeAttention { Matmul (default), MetalSdpa }`, CLI `--decode-attention`.
The fused call is used only when: Metal, s == 1, K not transposed, K/V views of rank 3 with
strides `[_, head_dim, 1]`, matching dtypes; otherwise the unchanged matmul path runs. Prefill
and CPU never use it; requesting it on a non-Metal device is an error. A counter
(`fused_decode_calls`) proves execution. The warm-up also compiles the two-pass pipeline
when the flag is on (first SDPA library compile: 4423 ms in one cold run).

**Correctness (`tests/metal_sdpa.rs`, run on this M1, all passed):**
- op level, SmolLM2 geometry on strided cache views, L = 1, 7, 1023, 1024, 1500, 2048:
  |fused - grouped matmul| <= 5.96e-7, |fused - explicit K/V replication| <= 3.58e-7;
- model level, teacher-forced decode, both paths on Metal: f32 max |dlogit| 1.19e-5 (48-token
  prompt, 16 steps) and 2.19e-5 (1100 tokens, 12 steps); f16 KV 1.00e-2 / 1.55e-2; zero argmax
  disagreements; prefill logits bit-identical (fused path not used for s > 1); fused kernel
  ran in every decode layer-step;
- fused decode vs the uncached full-sequence reference: 8.30e-3 (48) / 1.20e-2 (1100), argmax equal;
- greedy generation through `Session`: identical tokens for a short chat prompt ("The capital
  of France is Paris.") and 48/48 identical after a 1500-token prompt;
- gating: refused on CPU; zero fused calls with `matmul`; zero fused calls with a transposed-K
  cache (on Metal that layout already fails at prefill, E9).
- Existing suites unchanged and passing: unit 23/23, model_correctness 9/9 in both
  `CANDLE_DEQUANTIZE_ALL=0` and `=1`, kvcachex 2/2 in both modes, metal 1/1, model_correctness
  9/9 in the Metal build; clippy `-D warnings` clean for default, metal and kvcachex builds.

**A/B benchmark.** Command: `scripts/bench_metal_sdpa.sh 4 20` (same binary
`target/metal/release/mininfer`, release, `--features metal`; per process:
`bench --backend metal --decode-attention <arm> --prompt-tokens 64,1024,1984 --gen-tokens 32
--runs 3 --warmup 1 --max-ctx 2048`; 4 rounds, arm order alternating per round, 20 s
cool-down). Raw: `results/raw/metal_sdpa/round{1..4}_{matmul,metal-sdpa}.json`, summary
`results/raw/metal_sdpa/summary.md`. Cells: median over 4 rounds of each round's median
(min-max over rounds).

| context | metric | matmul (baseline) | metal-sdpa | change of medians | paired per-round changes |
|---:|---|---:|---:|---:|---|
| 64 | decode tok/s | 79.87 (74.69-93.57) | 93.33 (79.93-98.20) | +16.9% | +7.0, +11.9, +21.8, +4.9% |
| 1024 | decode tok/s | 70.62 (59.63-74.04) | 74.93 (67.24-83.55) | +6.1% | +12.8, +0.6, +11.1, +12.8% |
| 1984 | decode tok/s | 54.80 (38.33-57.24) | 66.72 (59.85-74.25) | +21.8% | +12.0, +9.4, +25.7, +93.7% |
| 64 | prefill tok/s | 763.3 (632.5-1250.6) | 1042.1 (765.2-1244.8) | +36.5% | +21.0, +8.5, +66.8, -0.5% |
| 1024 | prefill tok/s | 555.9 (397.7-659.5) | 556.2 (448.5-660.7) | +0.1% | +12.8, -0.4, +0.5, +0.1% |
| 1984 | prefill tok/s | 358.3 (326.4-416.8) | 399.6 (323.8-472.5) | +11.5% | -0.8, -1.1, +13.2, +22.5% |

Prefill runs identical code in both arms, so its spread (paired -1% to +67%, mostly in the
candidate's favour) is the noise and possible process-order/GPU-clock bias of this setup.

**Kernel microbenchmark** (`examples/metal_attn_bench`, µs per 32 attention calls = one token's
layers, median of 30 samples, 3 invocations): grouped matmul vs sdpa at L=64: 868/1480,
963/1834, 1042/1658 (sdpa 0.52-0.63x, i.e. slower); L=1024: 9005/6468, 9304/4872, 5858/8161
(0.72-1.91x); L=1984: 16083/9203, 11961/8233, 16104/9149 (1.45-1.76x).

**Verdict (process-level A/B; superseded by the paired in-process re-measurement in E13b,
which meets the bar): success bar not met.** At 1984 tokens decode improved in all 4 paired rounds
(median of medians +21.8%), consistent with the microbenchmark. At 1024 tokens the
improvement by the pre-specified metric is +6.1% (< 10%), one round was +0.6%, and the
microbenchmark is inconclusive there; the identical-code prefill moved by comparable amounts.
At 64 tokens there is no measured regression end to end, but the kernel is slower in isolation,
so the end-to-end +16.9% there is not credible as a real gain. `matmul` stays the default;
`metal-sdpa` is kept as an opt-in experimental flag (correct, measurably faster only at ~2k
context on this machine). No speedup is claimed.
Caveats: machine not idle (swap in use as in E12); 3 measured runs per process; process-level
interleaving cannot remove per-process GPU clock state.

### E13b. Paired in-process re-measurement (2026-11-21, same branch, default path unchanged)

**Why.** The process-level A/B above could not separate the decode effect from noise:
prefill, which runs identical code in both arms, moved by -1% to +67% between processes, and
separate processes can start in different GPU clock states.

**Method** (`--scenario decode-ab`, added to `src/main.rs`; the attention mode became an atomic
on `LlamaModel` so arms can switch between requests on one loaded model; no change to prefill,
CPU, dependencies, model files, KVCacheX or the default). Per context: one `Session` with
in-session prefix reuse; the prompt (exactly n tokens) is prefilled once (not measured), then
one request per arm warms both kernels at that length. Every measured request uses the
identical prompt, reuses n-1 cached tokens, recomputes the last prompt token as a single-token
step, and decodes 32 tokens (EOS ignored, greedy), so both arms do the same work from the same
cache state. A pair = one request per arm; the first arm alternates every pair (balanced:
20 pairs each way per context). Metric: decode tok/s over the 31 decode steps
(`GenStats.decode_tok_s`); per-pair ratio = sdpa / matmul. Per request the fused-call counter
is recorded (matmul: 0; sdpa: 1024 = 32 layers x 32 single-token steps) and greedy outputs are
compared with the first request.

**Command.** `scripts/bench_decode_ab.sh 40 2 2` (2 repetitions = 2 separate processes, each
`target/metal/release/mininfer bench --backend metal --scenario decode-ab --prompt-tokens
64,1024,1500,1984 --gen-tokens 32 --runs 40 --warmup 2 --max-ctx 2048`; 2 warm-up pairs per
context discarded; 40 measured pairs per context per repetition, 320 pairs in all). It was
started by a wrapper that waited until the 1-minute load average was below 3.0 (reached after
1682 s; Spotlight `mds`/`mds_stores` had been indexing the new build outputs at load ~19-23).
Raw: `results/raw/decode_ab/rep{1,2}.json`, machine conditions `conditions_rep{1,2}.txt`,
summary `summary.md` (`scripts/summarize_decode_ab.py`; bootstrap: 10,000 resamples, seed 12345).

**Machine conditions** (from the conditions files): AC power, no thermal or performance
warning recorded; load average (1/5/15 min) 2.72/9.20/11.14 before rep 1 (the 5- and 15-min
values still reflect the indexing), 1.31/4.13/8.10 after rep 2; swap in use 1.5-1.6 GB;
top processes during the runs at <= 7% CPU each (Claude app, WindowServer, a ChatGPT app,
syspolicyd). Not a fully idle machine, but no heavy background job during the measurement.

**Results** (decode tok/s; arm medians with ranges, paired ratios):

| rep | context | pairs | matmul median (range) | sdpa median (range) | ratio median | ratio range | ratio IQR | 95% CI of median ratio | pairs sdpa faster | ratio: matmul first / sdpa first |
|---|---:|---:|---|---|---:|---|---|---|---:|---|
| 1 | 64 | 40 | 93.79 (79.45-95.41) | 98.16 (65.62-100.13) | 1.050 | 0.704-1.236 | 1.045-1.054 | 1.047-1.053 | 38/40 | 1.048 / 1.052 |
| 1 | 1024 | 40 | 74.84 (74.33-76.69) | 83.47 (82.83-84.21) | 1.114 | 1.085-1.126 | 1.111-1.117 | 1.112-1.116 | 40/40 | 1.116 / 1.113 |
| 1 | 1500 | 40 | 67.33 (49.96-70.40) | 78.93 (66.97-81.87) | 1.173 | 1.092-1.554 | 1.159-1.190 | 1.167-1.185 | 40/40 | 1.170 / 1.176 |
| 1 | 1984 | 40 | 62.20 (52.52-63.76) | 75.16 (60.88-77.62) | 1.210 | 1.096-1.402 | 1.203-1.214 | 1.206-1.212 | 40/40 | 1.209 / 1.211 |
| 2 | 64 | 40 | 92.18 (83.63-94.21) | 96.68 (94.66-98.53) | 1.048 | 1.026-1.132 | 1.039-1.060 | 1.044-1.052 | 40/40 | 1.047 / 1.049 |
| 2 | 1024 | 40 | 72.76 (51.41-75.42) | 81.86 (59.43-83.52) | 1.114 | 0.851-1.609 | 1.056-1.124 | 1.100-1.121 | 34/40 | 1.115 / 1.112 |
| 2 | 1500 | 40 | 67.34 (66.49-68.66) | 78.75 (76.71-79.77) | 1.170 | 1.136-1.187 | 1.164-1.175 | 1.167-1.172 | 40/40 | 1.169 / 1.170 |
| 2 | 1984 | 40 | 61.50 (61.15-62.10) | 74.40 (73.96-75.01) | 1.210 | 1.195-1.224 | 1.206-1.214 | 1.208-1.212 | 40/40 | 1.210 / 1.210 |

Pooled (80 pairs per context): 64: 1.049 (CI 1.047-1.051, +4.9%); 1024: 1.114 (1.112-1.116,
+11.4%); 1500: 1.170 (1.168-1.175, +17.0%); 1984: 1.210 (1.208-1.211, +21.0%).
All measured requests in both arms produced identical greedy tokens; fused-call checks passed.

**Interpretation.** The effect is repeatable (the two processes agree within 0.003 on every
median ratio), has no order effect, grows monotonically with context, and the occasional
outlier pairs (ratio 0.70-1.61) are single-request disturbances that do not move the medians.
Against the success bar of E13 (>= 10% at both 1024 and 1984, no material regression at 64):
1024 +11.4% (CI lower bound +11.2%), 1984 +21.0%, 64 +4.9% faster - **met**, by paired
in-process measurement. The earlier process-level +6.1% at 1024 is explained by between-process
variance (arm medians there ranged 59.6-74.0 tok/s for the same code). No context-length
cutoff is supported: the fused path is faster at every measured length, including 64.

**Caveats.** The kernel microbenchmark (E13) showed the fused kernel slower in isolation at
L=64 (0.52-0.63x); end to end it is 4.9% faster there. Likely the fused call replaces several
dispatches (two matmuls, scale, softmax, dtype casts) per layer, which the isolated timing
does not capture, but this was not profiled. Decode was measured from a cached prompt with 32
generated tokens; prefill and TTFT were deliberately not part of this comparison. One machine
(M1, 8 GB), one model, f32 KV; swap in use. The default stays `matmul` as this task required;
making `metal-sdpa` the default is a separate decision.

**Default changed (same day, at the user's request).** `DecodeAttention::default_for(device)`:
`MetalSdpa` on Metal, `Matmul` elsewhere; `--decode-attention` is now an optional override.
CPU behaviour is unchanged (default matmul; `metal-sdpa` refused). Verified after the change:
clippy `-D warnings` clean (default, metal, kvcachex builds); unit 23/23, model_correctness 9/9,
kvcachex 2/2 in both `CANDLE_DEQUANTIZE_ALL` modes; Metal build: metal 1/1 (now on the fused
default: prefill argmax equal to CPU, incremental vs uncached 0.012, "The capital of France is
Paris."), metal_sdpa 4/4 (baselines pinned to `matmul`; new assertions: per-device defaults,
zero fused calls on CPU), model_correctness 9/9. A default Metal bench run reports
`decode_attention: metal-sdpa` with fused calls > 0; a default CPU run reports `matmul` with 0.
Earlier Metal tables (E9, E12) were measured with matmul decode and were not re-run.
