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

### E14. Fused Metal SDPA for multi-token prefill (2026-11-21, branch exp/metal-sdpa-prefill)

**Why.** Metal prefill (more than one token per step) computed attention with grouped matmul,
an additive mask and softmax, and its speed fell with context: 804 / 453 / 333 tok/s at 64 /
1024 / 1984 tokens (E9). llama.cpp was 1.6-2.8x faster on Metal prefill (E12). E13b showed that
Candle's fused SDPA kernel helps single-token decode. Its full-attention kernel (`sdpa_full`) is
the candidate for multi-token steps; this entry measures it with the same paired method.

**Change.** Branch from `main` a3749f9. No dependency changes; Candle 0.11.1 pinned.
- New `PrefillAttention { Matmul, MetalSdpa }` in `src/model.rs` (atomic on `LlamaModel`, like
  `DecodeAttention`), CLI `--prefill-attention {matmul,metal-sdpa}`, counter
  `fused_prefill_calls()`. Bench JSON settings record `prefill_attention` and
  `fused_prefill_layer_calls`.
- For s > 1 on Metal, when the K/V views are row-major with unit last stride
  (`fused_prefill_ok`), attention calls `candle_nn::ops::sdpa` on q (1, H, s, d) and on the cache
  prefix views (1, kvh, offset+s, d), in place. GQA is native (head h uses KV head h / g); there
  is no K/V copy and no K/V replication. Otherwise the matmul path runs. CPU is unchanged
  (always matmul; `metal-sdpa` is refused). The single-token decode path is unchanged (E13b).
- Pinned-source constraints (`candle-nn-0.11.1` `src/ops.rs` `Sdpa::metal_fwd`;
  `candle-metal-kernels-0.11.1` `src/kernels/sdpa.rs` `call_sdpa_full` and
  `scaled_dot_product_attention.metal`):
  - the full kernel is used when q_seq > 1; head dims 32/64/72/80/96/128/256/512 (f32 not at
    512); q, k and v dtypes must match (f32/f16/bf16);
  - GQA requires n_heads % n_kv_heads == 0;
  - a mask must have dims exactly (bs, q_heads, q_seq, k_seq) and the same dtype as q, with
    last-dim stride 1 (only batch, head and row strides are passed, so a broadcast view of an
    (s, L) mask works);
  - q, k and v pass batch, head and seq strides, with unit last stride assumed;
  - softcapping is unsupported; if a mask is given, `do_causal` is ignored;
  - in-kernel causal masking is bottom-right aligned (qL_off = kL - qL), which matches the
    meaning of MiniInfer's `causal_mask(s, offset)` for chunked prefill.
- **Candle 0.11.1 in-kernel causal bug.** With `do_causal = true` the result is wrong when the
  padded last query tile pushes `kb_lim = ceil(((ceil(s/BQ))*BQ + offset)/BK)` past the number of
  key blocks NK = ceil(L/BK). Candle does not clamp `kb_lim` to NK, so the diagonal block is left
  unmasked. Typical trigger: query length not a multiple of 32 with key length a multiple of 32
  (d = 64: BQ = BK = 32). The model test with 100-token chunks found it: at offset 700 (L = 800),
  max |dlogit| 0.53 against the uncached reference (matmul: 0.0074). At op level the kernel was
  wrong on 8 of the 12 shapes predicted unsafe (e.g. s = 4, offset 28: 0.48; s = 100, offset 700:
  0.031) and right on every shape predicted safe.
- **MiniInfer's fix.** `in_kernel_causal_is_safe(s, kv_len, head_dim)` is a conservative
  predicate that mirrors the kernel's tile sizes. If it holds: `do_causal = true` and no mask (the
  kernel skips fully masked key blocks). Otherwise MiniInfer's own `causal_mask(s, offset)`
  (s, L) is cast to the K/V dtype, reshaped to (1, 1, s, L) and broadcast to (1, H, s, L) as an
  explicit additive mask (a view, no copy; the causal meaning is unchanged). The host mask is now
  built lazily, only when some layer needs it. Warm-up compiles two f32 full-kernel variants when
  the fused prefill is selected.

**Correctness** (all on this M1; all passed). New `tests/metal_prefill.rs` (4 tests):
1. `sdpa_full_on_cache_views_equals_grouped_matmul` (op level; SmolLM2 geometry kvh = 5, g = 3,
   d = 64; strided cache views; max_ctx 2048): 16 (s, offset) shapes x {f32, f16}, including
   offset 0, nonzero offsets up to 1984, aligned and unaligned shapes, and the bug-triggering
   shapes. Expanded-mask path vs grouped matmul: f32 max |diff| <= 1.7e-6 (tolerance 1e-4); f16
   <= 1.4e-3 (tolerance 1e-2), on all shapes. In-kernel causal equals the reference on every
   shape predicted safe.
2. `fused_prefill_matches_matmul_prefill_full_and_chunked` (model, teacher-forced, chunk by
   chunk). (n, chunk) = (48, full prefill, all positions), (200, 64, all positions, offsets
   0/64/128/192), (1100, 512), (1984, 512), (1500, 100: 15 chunks). Max |dlogit| fused vs matmul:
   f32 3.0e-5 to 9.3e-5 (bound 0.1); f16 1.66e-2 to 4.05e-2 (bound 0.5). One argmax disagreement,
   f16 only, at a near-tie with margin 0.0066 (allowed below 0.1). Fused vs uncached reference
   (f32): 3.2e-5 (n = 48), 3.2e-5 (n = 200), 7.45e-3 (n = 1100); argmax equal. The fused-call
   counter equals n_layer per multi-token chunk.
3. `fused_prefill_greedy_tokens_agree`: `Session`, chunk 512, 48 greedy tokens, f32 and f16 KV.
   Short prompt ("The capital of France is Paris.") and 1500-token prompt: 48/48 tokens identical
   in both dtypes.
4. `fused_prefill_is_gated`: CPU default is matmul; `metal-sdpa` is refused on CPU; 0 fused calls
   on CPU; Metal default is `metal-sdpa`; decode steps never use it; a transposed-K cache falls
   back to matmul.

Existing suites with `CANDLE_DEQUANTIZE_ALL=0` and `=1`, after the default change: unit 23/23,
model_correctness 9/9 (CPU, metal and kvcachex builds), kvcachex 2/2, metal 1/1, metal_sdpa 4/4,
metal_prefill 4/4. clippy `-D warnings` clean on the default, metal and kvcachex builds.

**Method (paired in-process prefill A/B, `--scenario prefill-ab`).** Command:
`scripts/bench_prefill_ab.sh 20 2 2 1800`, which runs per repetition
`target/metal/release/mininfer bench --backend metal --scenario prefill-ab --prompt-tokens
64,512,1024,1984 --runs 20 --warmup 2 --max-ctx 2048 --prefill-chunk 512` (2 repetitions = 2
processes; f32 KV; decode attention at its default). One loaded model. Per context: one
unmeasured request per arm, then 2 warm-up pairs (discarded) and 20 measured pairs. The arm order
alternates every pair (10 each way). Each request uses a new `Session` (fresh preallocated cache,
no prefix reuse), the same prompt, prefills in 512-token chunks and samples one token on the host
(device sync), so prefill time = TTFT. Speedup per pair = matmul prefill ms / sdpa prefill ms.
Bootstrap: 10,000 resamples, seed 12345. Load was waited to <= 3.0 (2.50 after 30 s; later
repetitions 1.57-2.63).
Raw: `results/raw/prefill_ab/rep{1,2}.json`, `conditions_rep{1,2}.txt`, `mem_{matmul,sdpa}.json`,
`summary.md`; log `results/raw/prefill_ab_log.txt`; summariser `scripts/summarize_prefill_ab.py`.

**Machine conditions.** Apple M1 8 GB, macOS 15.5, AC power; no thermal or performance warning
recorded; swap in use 2.3-2.8 GB during the runs.

**Results.** Prefill tok/s and ms are arm medians; speedup is the median of per-pair ratios with
its 95% bootstrap CI.

| rep | context | matmul prefill ms | sdpa prefill ms | matmul tok/s | sdpa tok/s | speedup | 95% CI | sdpa faster |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | 64 | 55.1 | 49.0 | 1161 | 1307 | 1.112 | 1.094-1.133 | 20/20 |
| 1 | 512 | 730.5 | 375.5 | 702 | 1369 | 1.937 | 1.932-1.965 | 20/20 |
| 1 | 1024 | 1688.9 | 730.0 | 606 | 1403 | 2.323 | 2.316-2.330 | 20/20 |
| 1 | 1984 | 4952.9 | 1702.7 | 401 | 1165 | 2.909 | 2.897-2.919 | 20/20 |
| 2 | 64 | 54.2 | 47.8 | 1182 | 1339 | 1.133 | 1.129-1.145 | 20/20 |
| 2 | 512 | 706.5 | 362.4 | 725 | 1413 | 1.947 | 1.932-1.953 | 20/20 |
| 2 | 1024 | 1776.9 | 758.1 | 576 | 1351 | 2.334 | 2.327-2.346 | 20/20 |
| 2 | 1984 | 4985.6 | 1737.8 | 398 | 1142 | 2.909 | 2.859-2.939 | 20/20 |

Pooled (40 pairs per context):

| context | speedup | 95% CI | change | TTFT (prefill time) matmul -> sdpa |
|---:|---:|---|---:|---|
| 64 | 1.130 | 1.119-1.134 | +13.0% | 54.3 -> 48.1 ms |
| 512 | 1.942 | 1.934-1.955 | +94.2% | 707.3 -> 362.4 ms |
| 1024 | 2.329 | 2.322-2.333 | +132.9% | 1730.6 -> 742.4 ms |
| 1984 | 2.909 | 2.893-2.923 | +190.9% | 4979.0 -> 1729.2 ms |

No material order effect: the median speedup split by which arm ran first differs by at most
0.04, except rep 2 at 1984 (2.934 matmul first vs 2.841 sdpa first); both splits are far above the bar. The first sampled token was identical in every
request of both arms. Fused-call checks passed (matmul 0, sdpa > 0).
Peak RSS (separate single-arm processes, 1984-token prompt): matmul 506.2 MiB, sdpa 508.0 MiB; no
material difference (RSS may not capture all Metal allocations).

**Verdict.** Bar: correctness passes; at least +10% at 1024 and 1984 tokens; no regression above
5% at 64 or 512. **Met at every length**: pooled +13.0%, +94.2%, +132.9% and +190.9% at 64, 512,
1024 and 1984 tokens (lowest CI bound 1.119 at 64). No length is slower.

**Default decision.** `PrefillAttention::default_for`: `MetalSdpa` on Metal, `Matmul` elsewhere.
The `--prefill-attention matmul` override and the automatic fallback are kept.

**Caveats.** One machine (M1, 8 GB), one model, f32 KV for speed. f16 KV was checked for
correctness only (above), not measured for speed. The fused path was also measured at process
level in E14b, which is not a paired test.

### E14b. Refreshed Metal comparison vs llama.cpp

**Why.** The Metal rows of the README came from E12 (3 rounds, matmul attention, prompts
128/512/1024). They predate the fused decode default (E13b) and the fused prefill default (E14).
This run repeats the three-engine comparison on the current branch with the same GGUF, over 6
rounds.

**Command.** `scripts/bench_metal_final.sh 128,512,1024,1984 64 5 3`, then
`START=4 scripts/bench_metal_final.sh 128,512,1024,1984 64 5 3` (6 rounds in total; engine order
rotated each round; 20 s cool-down; load <= 3.0 before each round).

**Engines and settings.**
- MiniInfer default (prefill `metal-sdpa`, decode `metal-sdpa`):
  `bench --backend metal --gen-tokens 64 --runs 5 --warmup 1 --max-ctx 2048 --prefill-chunk 512`,
  f32 KV, greedy, EOS ignored.
- MiniInfer matmul baseline: the same plus `--prefill-attention matmul --decode-attention matmul`.
- llama.cpp: llama-bench 0.7.0, build 11669 (commit 620d2225c), Homebrew ggml 0.27.0, `-ngl 99`;
  prefill `-p N -n 0 -r 5` at depth 0; decode `-p 0 -n 64 -d N -r 5`. Reported defaults:
  n_batch 2048, n_ubatch 512, flash_attn -1 (auto), type_k f16 (MiniInfer uses f32 KV).
- Same GGUF (`smollm2-360m-instruct-q8_0.gguf`); MiniInfer 0.1.0 at this branch.

**Raw.** `results/raw/metal_final/round{1..6}/` (`mininfer_metal.json`,
`mininfer_metal_matmul.json`, `llamacpp_metal_{pp,tg}.json`, `conditions.txt`, versions);
`summary.md`, `summary.csv`; log `results/raw/metal_final_log.txt`.

**Results.** Median over 6 rounds (min-max over rounds) of each round's median; tok/s, cells
prefill / decode.

| prompt | MiniInfer default | MiniInfer matmul baseline | llama.cpp |
|---:|---|---|---|
| 128 | 947 (704-1566) / 81.9 (74.5-97.6) | 784 (757-1260) / 79.4 (78.6-92.6) | 1230 (1194-2156) / 63.9 (63.7-83.1) |
| 512 | 939 (866-1600) / 78.3 (72.2-90.9) | 551 (549-820) / 72.2 (71.8-84.1) | 1340 (1302-2236) / 61.4 (60.6-82.8) |
| 1024 | 950 (948-1557) / 64.7 (63.7-83.1) | 455 (452-662) / 63.8 (63.4-74.3) | 1282 (1238-2113) / 59.4 (59.0-80.5) |
| 1984 | 906 (892-1456) / 57.8 (57.1-74.9) | 333 (331-476) / 53.2 (53.1-62.7) | 1160 (1150-1912) / 56.6 (55.9-76.2) |

TTFT medians (ms): MiniInfer default 135 / 545 / 1078 / 2190; matmul baseline 163 / 930 / 2248 /
5958; llama.cpp (N / pp tok/s) 104 / 382 / 799 / 1711.
Peak RSS (max over rounds): MiniInfer default 525 MiB; matmul baseline 548 MiB. llama-bench does
not report memory.

**Two GPU performance states.** Each process landed in one of two states about 1.6x apart, and
the states affected all engines alike. Example: llama.cpp prefill was about 2150 tok/s in rounds
1-2 and about 1230 tok/s in rounds 3-6. MiniInfer's default was in the fast state only in round
1; the matmul baseline was fast in rounds 1-2. Rounds 3-6 had all engines in the slower state, so
the 6-round medians compare like with like. The upper end of each range is a fast-state process.
Ratios within the fast state agree: round 1, default 1456 vs llama.cpp 1911 tok/s at 1984.

**Interpretation.**
- With fused prefill, MiniInfer's Metal prefill is roughly flat across context (906-950 tok/s in
  the slower state, 128 to 1984 tokens), where the matmul baseline falls from 784 to 333 tok/s.
- Default vs matmul baseline at process level: prefill 1.21x / 1.70x / 2.09x / 2.72x at 128 /
  512 / 1024 / 1984 tokens. The paired A/B in E14 is the decision evidence for prefill.
- llama.cpp's prefill is still 1.28-1.43x faster than MiniInfer's default (E12: 1.6-2.8x).
- MiniInfer's decode median is above llama.cpp's at all four lengths (81.9 vs 63.9 at 128; 57.8
  vs 56.6 at 1984, close).
- Decode, default vs matmul baseline at process level: +3% / +8% / +1% / +9% at 128 / 512 / 1024 /
  1984. This is below the paired E13b result (+4.9% to +21.0%), which is the decode evidence.

**Caveats.** llama.cpp's attention implementation differs from MiniInfer's: flash attention (auto)
and an f16 KV cache, against Candle's fused SDPA kernels and an f32 KV cache in MiniInfer. This is
a process-level comparison on one machine (M1, 8 GB) with one model, not a paired test. MLX-LM was
not part of this run; its E12 numbers and the CPU rows (E12) were not re-run.

## E15. CPU weight memory: can MiniInfer drop Candle's repacked duplicate? (2026-11-21)

Question (roadmap item 2): E6 measured +312 MiB at the first CPU forward because Candle keeps
both the original Q8_0 blocks and a repacked (Q8_0x4) copy. Is there a safe way to avoid it?

Investigation (Candle 0.11.1 source in the project's registry; Candle `main` via the GitHub API):
- Repacking happens inside `QTensor`'s CPU matmul (`repack::try_matmul_f32`): when
  `PackedKind::select` matches (aarch64: `dotprod` for m == 1, tiled kernels for m >= 4), the
  packed blocks are built once and cached in a private `PackedCache` (`OnceLock`s) next to the
  original storage. Selection uses runtime CPU feature detection (`is_aarch64_feature_detected!`);
  there is no environment variable or API to disable it. On M1 (`dotprod`, no `i8mm`) every
  Q8_0 matmul repacks.
- `QTensor`'s storage and `repacked_qs` fields are private; `PackedStorage` is `pub(crate)`.
  There is no public way to free the original blocks after packing, to construct a `QTensor` from
  packed data, or to back the original with a memory map (`QTensor::from_data` copies into owned
  blocks).
- The original blocks are still needed: the quantized embedding lookup (`QTensor::embedding`) and
  `dequantize` read them, and the tied `token_embd` doubles as the LM head.
- Candle `main` (checked 2026-11-21) keeps the same design; the repack cache came with
  huggingface/candle#3697 (2026-09-21, "Add aarch64 quant repack kernels") and was adjusted by
  #4000 (2026-09-25, "Fix decode regression from aaarch64/x86 repack kernels").
- Alternatives inside MiniInfer were rejected: dequantizing to f16/f32 (`CANDLE_DEQUANTIZE_ALL*`)
  needs 2-4x the memory; reaching into private storage needs `unsafe` layout assumptions about
  another crate (forbidden by the project's rules); a forked or `[patch]`ed Candle is a
  dependency change with its own maintenance and correctness burden.

Status: **deferred (needs an upstream change)**. Measured cost unchanged: +312 MiB for SmolLM2
Q8_0 (E6), +58 MiB for the Q4_K_M requantization, where most tensors are Q5_0 and are not
repacked (E16). Metal does not repack (peak RSS 507-535 MiB, E6/E9). Precise next step, to be
proposed to Candle (not filed; posting needs the owner's approval): an opt-in way to keep only
one layout, e.g. pack at load time and serve `embedding`/`dequantize` from the packed layout
(or keep the original only for tensors used as embeddings), so a model loaded for CPU matmul
holds one copy. The proposal should cite E6's per-phase RSS measurement as the reproduction.

## E16. Second quantization: Q4_K_M requantized from the Q8_0 file (2026-11-21)

Roadmap item 4 asked for a Q4_K_M Llama GGUF to exercise K-quants. No new download: the
reference Q8_0 file was requantized locally with llama.cpp 0.7.0 (build 11669):
`llama-quantize --allow-requantize models/smollm2-360m-instruct-q8_0.gguf
models/smollm2-360m-instruct-q4_k_m-from-q8_0.gguf Q4_K_M 4` -> 256.35 MiB, 5.94 bits/weight,
sha256 `2b871673345859074501f9903b10651ecd1c1da661cbb2972090fcd9699abb72`.
Caveats: requantizing from Q8_0 is not an official artifact and loses slightly more quality than
quantizing from f16/bf16. SmolLM2-360M's 960-wide rows are not divisible by 256, so llama.cpp
reported "192 of 290 tensor(s) required fallback quantization": the file holds Q5_0 x176,
Q4_K x16 and Q6_K x16 (the 2560-wide `ffn_down` rows), Q8_0 x17, F32 x65. K-quants are therefore
exercised, but on 32 tensors only. The file is not committed (models are git-ignored).

Correctness (all with `MININFER_MODEL` set to this file):
- `tests/model_correctness.rs` 9/9 in both `CANDLE_DEQUANTIZE_ALL=0` and `=1`. Exact (f32) mode:
  incremental vs uncached 1.16e-4, chunked vs single 3.53e-5, 0.0 vs Candle `quantized_llama`, no
  teacher-forced disagreements. Q8 mode: 2 disagreements at margins 0.200 and 0.021.
- Metal: `tests/metal.rs`, `metal_sdpa.rs`, `metal_prefill.rs` all pass (1 + 4 + 4), after one
  test change: the end-to-end Metal answer test asserted "Paris" for "What is the capital of
  France?". On this file every engine answers with the same refusal ("I'm sorry, but as an AI, I
  don't have the ability to access real-time data ..."): MiniInfer CPU, Metal (fused and matmul
  attention) and llama.cpp CPU and Metal (`llama-completion --temp 0`). That is model behaviour,
  not a MiniInfer bug. The test now asserts the model-independent property (Metal greedy answer
  equals CPU's for >= 8 leading tokens; 32/32 here, 8/8 on Q8_0) and keeps the "Paris" check for
  the reference Q8_0 file, identified by sha256.
- Memory (`examples/mem_phases`, CPU, max_ctx 2048, 511-token prefill): loaded 332.1 MiB, first
  forward 547.8 MiB (+58.1 MiB repack copy; the estimator's upper bound is 104.6 MiB), peak 724.6
  MiB vs 1117.3 MiB for Q8_0 in the same run.
- Perplexity (E17 method): CPU f32 40.8274 vs llama.cpp 40.8702 (-0.10%); Metal f32 40.6578 vs
  40.6590; f16 KV 40.8578 (CPU) / 40.6585 (Metal). +2.7% vs Q8_0 (Metal f32 40.66 vs 39.59).

Indicative throughput (one process per engine, 3 runs, `results/raw/q4_k_m/`; not rotated rounds,
so read as direction only): MiniInfer CPU prefill 41.5 / 40.7 tok/s and decode 32.1 / 29.7 tok/s
at 128 / 512 tokens; llama.cpp CPU 273.5 / 257.3 and 73.6 / 52.1; MiniInfer Metal 794 / 872 and
49.9 / 47.6; llama.cpp Metal 1737 / 1803 and 96.1 / 93.2. MiniInfer is much slower on this file:
Candle has no repacked CPU kernel for Q5_0 (CPU prefill ~5x slower than on Q8_0), and its Metal
Q5_0 path is also behind llama.cpp's. Not profiled further.

## E17. Perplexity and agreement with llama.cpp (2026-11-21)

Roadmap item 3. New command `mininfer perplexity` (src/eval.rs) reproduces `llama-perplexity`:
whole-text tokenization (BOS only if `tokenizer.ggml.add_bos_token`; false for SmolLM2),
non-overlapping chunks of `--ctx` tokens from an empty cache, scoring only the second half of each
chunk, PPL = exp(mean NLL), uncertainty = PPL * sqrt(var(NLL) / (N - 1)).
Text: `eval/ppl_corpus_v1.txt` (31,395 bytes, sha256
`1417c6b5dbfb2de0938172928c8628559880627acc61dfb6db000d29c0dbbd76`), a frozen concatenation of four
of this project's docs. It is license-compatible and needs no download, but it is technical
Markdown, so its PPL measures agreement between implementations, not general model quality, and is
not comparable with published wikitext numbers.
Tokenization check: MiniInfer (HF `tokenizer.json`) and `llama-tokenize --ids` (GGUF vocabulary)
produced identical ids for the whole corpus (8,918 tokens). 17 chunks x 512, 4,335 scored tokens.
Command: `scripts/eval_perplexity.sh` (sequential; raw output in `results/raw/perplexity/`).

| file | backend | KV | MiniInfer PPL | llama.cpp PPL | difference |
|---|---|---|---:|---:|---:|
| Q8_0 | CPU | f32 | 39.7153 ± 2.0041 | 39.6791 ± 2.0015 | +0.09% |
| Q8_0 | CPU | f16 | 39.6639 ± 2.0013 | 39.6791 ± 2.0015 | -0.04% |
| Q8_0 | Metal | f32 | 39.5871 ± 1.9972 | 39.5877 ± 1.9973 | -0.002% |
| Q8_0 | Metal | f16 | 39.5860 ± 1.9972 | 39.5877 ± 1.9973 | -0.004% |
| Q4_K_M | CPU | f32 | 40.8274 ± 2.0685 | 40.8702 ± 2.0701 | -0.10% |
| Q4_K_M | CPU | f16 | 40.8578 ± 2.0700 | 40.8702 ± 2.0701 | -0.03% |
| Q4_K_M | Metal | f32 | 40.6578 ± 2.0579 | 40.6590 ± 2.0580 | -0.003% |
| Q4_K_M | Metal | f16 | 40.6585 ± 2.0580 | 40.6590 ± 2.0580 | -0.001% |

Findings: MiniInfer agrees with llama.cpp to <= 0.10% on CPU and <= 0.004% on Metal, far inside the
±5% statistical uncertainty. CPU is 0.2-0.5% above Metal in both runtimes (CPU int8 activation
quantization, E2). f16 vs f32 KV changes MiniInfer's PPL by -0.13% (Q8_0 CPU), +0.07% (Q4_K_M CPU)
and < 0.003% on Metal. Caveats: llama.cpp printed identical results for `-ctk/-ctv f32` and `f16`
and its log does not state the KV type used, so its own f32-vs-f16 comparison is unverified; one
corpus, one context length (512), one machine.

## E18. End-to-end test of the friend runner on the M1 (2026-11-21)

`scripts/cross_hardware_bench.sh` (the script participants will run, docs/benchmarking-with-friends.md)
had never been run end to end before this release.
- Refusal path: answering anything but `yes` printed "Not confirmed. Nothing was run and nothing was
  written." and created no files.
- Prerequisite path: in a shell without `cargo` on `PATH` it stopped with the rustup hint and wrote
  nothing (on this machine Rust comes from Homebrew's rustup via `env.sh`).
- Full run (`source ./env.sh`, then `echo yes | scripts/cross_hardware_bench.sh`; 1-minute load 2.12 at
  the start; builds already cached): all four steps completed (MiniInfer CPU and Metal, llama-bench CPU
  and Metal), 0 failures, 259 s including 3 x 20 s cool-downs. A grep of every output file for the
  home path, username and short hostname found nothing. `host.json` holds what the guide lists
  (machine model `MacBookAir10,1`, `Apple M1`, 7-core GPU, 8 GiB, macOS 15.5, tool versions, settings).
  Results copied to `results/raw/runner_validation_m1/`.

Numbers from this single pass (5 runs per cell after 1 warm-up; one process per engine, no rotated
rounds, so these are one observation, not a comparison with E12/E14b's medians):

| backend | engine | prefill 128 / 512 / 1024 tok/s | decode at depth 128 / 512 / 1024 tok/s |
|---|---|---|---|
| CPU (4 threads) | MiniInfer | 451.5 / 350.0 / 294.4 | 85.1 / 73.3 / 50.7 |
| CPU (4 threads) | llama.cpp | 537.4 / 393.8 / 270.0 | 111.8 / 70.2 / 51.8 |
| Metal | MiniInfer (fused SDPA) | 1556.4 / 1596.2 / 1548.2 | 95.8 / 90.0 / 82.7 |
| Metal | llama.cpp (f16 KV, fa auto) | 2157.3 / 2219.7 / 2104.6 | 84.6 / 82.3 / 80.3 |

Both engines ran much faster than in E12 (llama.cpp CPU prefill at 128: 537 vs 211 tok/s), which
fits the lighter system load and less swap than during E12, though that was not isolated. In this
pass llama.cpp led CPU prefill at 128 and 512 tokens and CPU decode at 128, MiniInfer led CPU prefill
at 1024, and the other CPU decode cells were within 5%. **E12's CPU result (MiniInfer ahead at 512
and 1024) is therefore not robust across machine states**; a settled CPU comparison needs rotated
rounds under controlled load. On Metal this pass agrees with E14b's direction (llama.cpp faster
prefill; MiniInfer faster decode).

## E19. Second model: Llama-3.2-1B-Instruct Q8_0, and two correctness fixes (2026-12-01)

Model: `bartowski/Llama-3.2-1B-Instruct-GGUF`, `Llama-3.2-1B-Instruct-Q8_0.gguf` (sha256
`432f310a…`, 113 Q8_0 + 34 F32 tensors, tied embeddings, 16 layers, GQA 32/8, head_dim 64, rope
theta 500000, vocab 128256); tokenizer.json from `unsloth/Llama-3.2-1B-Instruct` (all 128256
GGUF vocabulary ids match). `scripts/fetch_model.sh llama32`. Not ChatML, so `--raw`.

Two defects found on the way (both silent: the file loaded and produced fluent text):
1. **`rope_freqs.weight` was ignored.** llama.cpp stores Llama-3.x RoPE scaling as per-frequency
   divisors in this tensor and does not set `llama.rope.scaling.type`, so the validator let the
   file through and MiniInfer rotated the low-frequency dimensions up to 8x too fast. It is now
   loaded and applied (`angle / factor[i]`, as `ggml_rope_ext`); unit test of the angles and a
   fixture test (factors 1 = identity, other factors change the output). Candle's
   `quantized_llama` has the same gap, so it cannot be the reference for this model
   (docs/upstream-candle.md).
2. **BOS did not follow llama.cpp.** The file has no `tokenizer.ggml.add_bos_token`; llama.cpp
   then defaults to adding BOS for the Llama-3 BPE pre-tokenizer (`llama-tokenize` prints 128000
   first; for SmolLM2, whose file says false, it does not). MiniInfer treated "absent" as false and,
   when BOS was enabled, did not prepend it to the token stream, so chunk boundaries were one
   token off llama.cpp's. Now: explicit key if present, else llama.cpp's default (true for
   SentencePiece and Llama-3 BPE vocabularies), BOS prepended in `perplexity` and `run`.

Diagnosis (CPU, f16 KV, n_ctx 512; llama.cpp 53.874): MiniInfer before both fixes 54.849;
factors applied, no BOS 54.521; factors + BOS replacing each chunk's first token but chunks not
shifted 54.632; both fixes 53.814. Tokenization of the whole corpus is identical to
`llama-tokenize` apart from llama.cpp's leading BOS (7,804 vs 7,805 ids).

Perplexity agreement after the fixes (`TOK=models/llama-3.2-tokenizer.json THREADS=4
scripts/eval_perplexity.sh models/Llama-3.2-1B-Instruct-Q8_0.gguf llama32_1b_q8_0`; raw files
`results/raw/perplexity/llama32_1b_q8_0_*`; 15 chunks x 512, 3,825 scored tokens):

| backend | KV | MiniInfer PPL | llama.cpp PPL | difference |
|---|---|---:|---:|---:|
| CPU | f32 | 53.8836 ± 2.9252 | 53.8743 ± 2.9247 | +0.017% |
| CPU | f16 | 53.8139 ± 2.9193 | 53.8743 ± 2.9247 | -0.11% |
| Metal | f32 | 53.8475 ± 2.9228 | 53.8462 ± 2.9227 | +0.002% |
| Metal | f16 | 53.8491 ± 2.9229 | 53.8462 ± 2.9227 | +0.005% |

As in E17, llama.cpp printed the same value for `-ctk/-ctv f32` and `f16`. The agreement is the
same as for SmolLM2 (<= 0.11% CPU, <= 0.005% Metal). `tests/second_model.rs` (4 tests, quantized
mode): incremental vs uncached max |dlogit| 0.42 with argmax agreement 10/10; chunked(7) vs single
0.21; f16 vs f32 KV 0.19; greedy "The capital of France is" -> " Paris. The Eiffel Tower is
located in Paris.". In f32-weight mode (`CANDLE_DEQUANTIZE_ALL=1`, about 5 GB of weights, runs on
the 8 GB M1 with heavy swapping, 212 s) the same tests give incremental vs uncached and chunked vs
single max |dlogit| < 5e-4 (printed 0.000) and f16 vs f32 KV 0.034. Not run: Metal model tests
for this file (the perplexity run covers Metal), contexts beyond 512 in perplexity.
TinyLlama 1.1B was not downloaded (7.9 GiB free disk); it remains untested.

## E20. Candle Metal SDPA causal mask: minimal reproduction (2026-12-01)

Question: is the masking bug that E14 worked around real in the pinned Candle 0.11.1, and which
shapes does it affect? `examples/sdpa_causal_repro.rs` calls only Candle APIs:
`candle_nn::ops::sdpa(q, k, v, None, do_causal = true, ..)` on Metal against a CPU reference
with an explicit bottom-right causal mask (f32, 4 heads, head_dim 64 so BQ = BK = 32, random
inputs), for q_len in {2, 7, 17, 31, 32, 33, 34, 63, 64, 65} and k_len in {64, 96, 100, 128, 800}.

Result on the M1: **24 of 49 shapes wrong**, max |error| from 6.8e-3 (q 34, k 800) to 2.75
(q 63, k 64); every other shape agrees to <= 1.6e-6. Wrong exactly when `k_len % 32 == 0` and
`q_len % 32` is not 0 or 1 (k_len 100 is correct for every q_len). A simulation of the kernel's
index logic (by a review subagent, over q_len 2..99, offsets 0..79 and all three tile configs)
gives the same rule and two causes: `kb_lim` is not clamped to `NK`, and the masking window
`kb >= kb_lim - (BQ+BK-1)/BK - !align_K` is too narrow when `(kL - qL) % BK != 0`; a clamp alone
(huggingface/candle#3852) still leaks, the condition in the open PR huggingface/candle#4062
does not. MiniInfer's `in_kernel_causal_is_safe` accepts no leaking shape (it was already
conservative; its doc comment now states the correct causes). Upstream status and a draft
comment: docs/upstream-candle.md. Also fixed: the Metal prefill warm-up compiled the in-kernel
causal pipeline on an unsafe shape (s 4, L 9: reads K/V past the end of the buffer) and never the
explicit-mask pipeline real unaligned steps use; it now chooses exactly as `forward` does.

## E21. CPU repack memory, re-measured (2026-12-01)

`examples/mem_phases.rs`, SmolLM2 Q8_0, CPU, max_ctx 2048, 512-token prompt: peak RSS 440.1 MiB
after load, 588.7 MiB after the 160 MiB KV allocation, **903.2 MiB after the first 1-token
forward (+314.5 MiB)**, 1143.7 MiB after the prefill. Same as E6/E15 (+312 MiB). Cause confirmed
in candle-core 0.11.1 source (`QTensor { storage, repacked_qs }`, lazy `PackedCache`, original
never dropped); no public API to avoid it, so it stays a documented limitation, with a draft
upstream issue (no open issue exists; #3685, which addressed it for Q4_K, was closed unmerged).
The estimator (`cpu_repack_bytes`) no longer counts an untied embedding (never repacked) and
models x86 tile sizes; for this tied file it predicts 366.6 MiB, an upper bound on the 314.5 MiB
measured.

## E22. Like-for-like MiniInfer vs llama.cpp on the M1, f16 KV in both (2026-12-01)

Fixes the unfair part of E12/E14b (MiniInfer f32 KV vs llama.cpp f16 KV). Command:
`python3 scripts/fair_bench.py --env macos_m1 --threads 4 --llama-cpu-dev-none --runs 5
--rounds 2 --cooldown 15` with engines MiniInfer CPU, llama.cpp CPU, MiniInfer Metal, llama.cpp
Metal (order rotated per round). Same GGUF (SmolLM2 Q8_0, sha256 48ab3034…), KV f16 in both
(`--kv-dtype f16`; `-ctk f16 -ctv f16`), physical batch 512 in both, prompts 128/512/1024/2048,
64 generated tokens (llama.cpp `tg64` at depth N), MiniInfer 1 warm-up + 5 runs, llama-bench
`-r 5`. llama.cpp flash attention at its default (auto, -1), build 11669; MiniInfer Metal uses
its fused SDPA paths, CPU uses matmul attention. Machine state before/after: 2.8/2.7 GB of 4 GB
swap in use, 51-52% memory free, no thermal warnings recorded; other applications open (not idle).
Raw: `results/raw/macos_m1/fair_20261201T064853Z/` (per-run values in `fair_bench.json`, logs per engine call).

Results (median of 10 runs, min-max): see the README table. Findings:
- Metal prefill: llama.cpp 1.29-1.40x faster at all lengths (as in E14b, now with equal KV dtype).
  Both engines appear to have been in the same GPU state in every call (narrow ranges; llama.cpp
  ~2150 tok/s, the faster state of E14b).
- Metal decode: MiniInfer 93.4 vs 85.7 (128), 89.6 vs 84.7 (512); llama.cpp 82.3 vs 81.1 (1024),
  79.0 vs 75.9 (2048). Differences are 1-9%; the 128 and 2048 ranges overlap.
- CPU: llama.cpp ahead at 128 (prefill 506 vs 423, decode 102.9 vs 89.5; ranges overlap for
  decode). From 512 tokens MiniInfer decodes faster (77.1 vs 65.4) and from 1024 it also prefills
  faster (decode ranges disjoint from 1024; prefill ranges overlap at 1024); at 2048: prefill 220
  vs 161, decode 48.9 vs 33.2, ranges disjoint. This revisits E12/E18
  ("unsettled"): with equal KV dtype, the long-context CPU advantage reproduces, the short-context
  one does not. Not investigated: why llama.cpp's CPU path degrades faster with context here
  (flash attention auto on CPU is one candidate; a `-fa 0/1` sweep was not run).
- Peak RSS: CPU 994 MiB MiniInfer (including Candle's +314 MiB repack copy, E21) vs 1014 MiB
  llama.cpp; Metal 502 vs 685 MiB. llama-bench's RSS is the larger of its prefill and decode
  processes.

## E23. Native Windows: CPU and CUDA on an RTX 4070 Laptop GPU (2026-12-02)

First run on native Windows outside CI, by a second person following docs/platform-support.md at
commit f849c1a (`git diff HEAD` empty). Machine: Windows 11 (build 26100), Intel Core i9-14900HX
(8 P + 16 E cores, 32 threads), 15.6 GiB RAM, NVIDIA GeForce RTX 4070 Laptop GPU (8 GiB,
compute capability 8.9, driver 621.47), CUDA 12.8.1 (nvcc 12.8.93), VS 2022 Build Tools 17.14
(MSVC 19.44), Rust 1.99.1; llama.cpp b12918 official CPU and CUDA 12.4 binaries. On AC power,
Turbo power plan; a browser, a chat app and a game were open, and the GPU showed 2-54%
background utilisation before the benchmarks. Raw: `results/raw/windows_cpu/`,
`results/raw/windows_cuda/` (the runner's `REPORT.md`, logs, nvidia-smi samples, `fair_bench.json`).

Correctness:
- CPU (`build_test.ps1 -WithModel`): build, 47 default tests, 11 SmolLM2 tests in quantized and
  11 in f32 mode, all pass; CLI answer "The capital of France is Paris."
- CUDA build (`--features cuda`, sm_89): succeeds; the link prints `LNK4098: defaultlib 'LIBCMT'
  conflicts with use of other libs` (the static CUDA kernel library uses the static CRT, Rust the
  dynamic one). Harmless here: the binary ran and produced correct results.
- CUDA on the GPU, f32 weights (`CANDLE_DEQUANTIZE_ALL=1`): all 5 CUDA tests pass; CUDA vs CPU
  max |dlogit| 7.9e-5 to 3.1e-4 (tolerance 1e-2), cached vs uncached decode 4.6e-5 (1e-3). So the
  CUDA forward pass computes the same function as the CPU one.
- CUDA, quantized weights: 4 of 5 pass. `cuda_native_cache_matches_cpu_teacher_forced` fails for
  the 1-token prompt: max |dlogit| 3.32 vs the 3.0 bound fixed before any GPU run (the same test
  passed on the T4). The bound covers int8 activation quantization on the CPU side; Candle's CUDA
  quantized kernels round differently (Q8_1 activations for matrix-vector products, dequantized
  GEMM for larger batches), and the comparison is between two differently-rounded runs, not
  against an exact reference. Not loosened: the tolerance stays, the failure is recorded, and the
  f32-mode pass plus the perplexity result below are the evidence that the CUDA path is correct.
- Perplexity (SmolLM2 Q8_0, project corpus, n_ctx 512, f16 KV, CUDA in both engines): MiniInfer
  39.7176, llama.cpp 39.7026 (+0.038%).
- Two harness problems, both fixed in the repository after this run:
  1. Windows Git checked the corpus out with CRLF line endings. MiniInfer tokenizes bytes as
     they are (9,116 tokens instead of 8,918; PPL 34.65), while llama-perplexity on Windows
     reads in text mode and scored 39.7026 either way. Fix: `.gitattributes` keeps `eval/*.txt`
     LF on every platform, and `mininfer perplexity` warns when its input contains CRLF.
  2. `build_test.ps1 -Cuda` first ran `cargo test --features cuda` with default parallelism.
     The CUDA tests share one loaded model and device; run concurrently they produced NaN logits,
     a 9.87 CUDA-vs-CPU difference and a wrong argmax (1 of 5 passed). With one test thread these
     symptoms went away. Likely cause, from Candle's source (not yet reproduced in isolation):
     each host thread launches on its own CUDA stream, but the quantized matrix-vector path
     shares one Q8_1 scratch buffer per device, so concurrent threads can overwrite each other's
     activations (docs/upstream-candle.md, section 4). MiniInfer's own commands drive the GPU
     from one thread. Fix: the CUDA tests take a
     global lock, so parallel runs are serialised, and the script runs every step (quantized
     tests, f32-mode tests, GPU-utilisation run), records failures and exits non-zero at the end.
- GPU actually used (`mininfer run --backend cuda`, 85 tokens): peak utilisation 71% and device
  memory +716 MiB during the run (device-wide samples; the game contributed some activity).

Speed (`scripts/fair_bench.py`, same method as E22: same GGUF, f16 KV, batch 512, prompts
128/512/1024/2048, 64 generated tokens, 5 runs x 2 rotated rounds; medians):

| backend | prompt | MiniInfer prefill / decode tok/s | llama.cpp prefill / decode tok/s |
|---|---:|---|---|
| CPU, 24 threads | 128 | 145 / 35.7 | 600 / 71.7 |
| CPU, 24 threads | 512 | 128 / 28.4 | 607 / 65.2 |
| CPU, 24 threads | 1024 | 115 / 25.8 | 550 / 62.6 |
| CPU, 24 threads | 2048 | 97 / 20.1 | 476 / 53.2 |
| CUDA | 128 | 7323 / 91.4 | 11391 / 375.7 |
| CUDA | 512 | 13293 / 92.5 | 22178 / 359.1 |
| CUDA | 1024 | 9070 / 89.4 | 30463 / 348.0 |
| CUDA | 2048 | 5969 / 92.0 | 27093 / 327.2 |

Findings:
- CUDA: llama.cpp decodes 3.6-4.1x faster. MiniInfer's decode is flat at ~90 tok/s at every
  context length, which points at fixed per-token overhead (many small kernel launches and a
  host synchronisation per token; llama.cpp uses fused kernels and CUDA graphs) rather than
  attention cost. MiniInfer's prefill peaks at 512 tokens and falls at 1024-2048 (attention is
  materialised with matmuls on CUDA; there is no fused attention kernel), so llama.cpp is
  1.6-4.5x faster. Not profiled.
- CPU: llama.cpp is 4-5x faster in prefill and 2-2.6x in decode at every length, the opposite of
  E22 on the M1, and MiniInfer's 24-thread decode on this i9 (28 tok/s at 512) is slower than its
  4-thread decode on the M1 (77 tok/s). Candle selects its AVX2 kernels at run time, so missing
  compile-time CPU features is not the cause. Candidates, not tested: Candle's thread pool
  scaling badly across 24 threads on a hybrid P/E-core CPU for a 360M model (llama.cpp ran with 24
  threads too), and x86-specific kernel quality. A `--threads` sweep (for example 4, 8, 16) is
  the next measurement.
- Peak RSS: CPU 797 MiB MiniInfer vs 639 MiB llama.cpp (MiniInfer includes Candle's repack copy,
  E21); CUDA 717 vs 914 MiB host memory. GPU memory and utilisation columns in the raw summary are
  device-wide and include other applications; the CPU rows' GPU figures are background only.
- One laptop, not idle; the numbers describe this machine state only.
