# Strict path-invariance checks and first timings (M1, 2026-12-22)

> **Correction, 2026-12-24.** This file calls `-ub 60` an exact setting of llama.cpp. That holds only together with `--kv-unified` (or `q8_0` K/V, or one
> thread). Without it, one-token steps over `f16` K/V split the attention sum across threads once the cache holds more than 256 tokens, and the
> numbers change. The checks here used a unified cache and at most 200 tokens, which is why they missed it. See [`studies/llama-cpp-cpu-reuse`](../../../../studies/llama-cpp-cpu-reuse/README.md).

`kv_*`: every path is compared with a cold run in chunks of 64: stored K/V of every layer and position, final hidden
states, and logits, bit for bit. MiniInfer: `examples/path_invariance.rs`; llama.cpp: `scripts/eng/llama_path_invariance.cpp`.
SmolLM2-360M, 160-200 tokens.

- `kv_llamacpp_cpu.txt` (build 11669, `-ngl 0` with the Metal device present), `kv_llamacpp_cpuonly.txt` (same build, no GPU
  device), `kv_llamacpp_metal.txt`, `kv_llamacpp_master.txt` (06a0bf6, CPU-only build).
- In the "shared prefix" rows, a difference of 161 bytes ending at offset 1932 (113 bytes, 1356 on the 3B model) is cell metadata, not K/V.

`gate2_*`: timings with 4 threads, `f16` K/V unless named. `gate2_mi_smollm2.csv` is the old split-K kernel, `_kernel1` the first
portable version of `src/exact_attention.rs`, `_neon` the NEON version, `gate2_llama_master.txt` llama.cpp 06a0bf6.
The machine was not idle (load average up to 20): use them for direction, not as published benchmarks.

## Is any llama.cpp CPU setting path-exact? (06a0bf6, `kv_llamacpp_master_grid.txt`, `kv_llamacpp_master_q4km_*`)

`fa` = flash attention, `repack` = weight repacking (both default on), `ub` = `n_ubatch` (0 = 512). A file that prints `ctx`
after a `kv=` line could not create that context (quantized V needs flash attention); it is not an exact result.

- Q8_0 weights, `-ub 63` (or 32), flash attention and repacking on: **exact on every path, f16 and q8_0 K/V.** The CPU flash
  attention switches to a tiled kernel at 64 query rows, so ubatches below 64 always use the same kernel.
- SmolLM2 "Q4_K_M" (mostly Q5_0, see below): none of the settings tried is exact.
- Llama-3.2-3B Q4_K_M (`kv_llamacpp_master_3b.txt`): `-ub 63` and `-ub 60` are not exact; **`-ub 63` with repacking off is exact**, f16 and
  q8_0 K/V. Speed: `../compare/`.
- `g2b_smollm2.txt`: prefill tok/s, 4 threads, f16 K/V, Q8_0 weights, two interleaved rounds. llama.cpp `-ub 512` (not exact)
  653-759 / 437-452 at 512 / 2048 tokens; llama.cpp `-ub 63` (exact) 384-410 / 156-160; MiniInfer (exact) 381-394 / 269-275.
  The machine was not idle (load average 17).

## After one kernel for every CPU cache, and row-invariant weight products

- `kv_mi_25260e5_*`: strict oracle on Q8_0 weights at commit 25260e5: SmolLM2 with 1 thread (200 tokens) and 4 threads (600 tokens),
  Llama-3.2-1B with 4 threads (160 tokens). All exact.
- `kv_mi_q4km_fixed.txt`: Q4_K_M weights with `src/row_matmul.rs`. All exact (`kv_smollm2_q4km.txt` is the state before it).
- `pad_cost_q4km.txt`: `nopad` = Candle's own remainder rows, `pad` = whole tiles. Columns: arm, round, cache, n, prefill tok/s, decode tok/s.
  Padding costs about 7% of Q4_K_M decode on the M1.
- `ppl_exact_vs_matmul.txt`: first 12 000 bytes of `eval/ppl_corpus_v1.txt`, SmolLM2 Q8_0. Exact against matmul attention:
  39.8625 against 39.8624 with `f32` K/V, 39.793 against 39.827 (-0.09%) with `f16`.

## Packed K-quant weights (`src/packed.rs`)

- `kv_mi_packed_3b.txt`: Llama-3.2-3B Q4_K_M, all paths exact. `kv_mi_packed.txt`: the same at 100 tokens (its last case needs a longer
  text and panicked; superseded) and SmolLM2 "Q4_K_M".
- That SmolLM2 file is **not** a typical Q4_K_M: its width 960 is not a multiple of 256, so 176 of its tensors are Q5_0, 17 Q8_0, and only
  16 Q4_K and 16 Q6_K. Use Llama-3.2-3B (168 Q4_K, 29 Q6_K) for statements about Q4_K_M.
- `ppl_packed_3b.txt`: perplexity with Candle's kernels (`nopacked`) (38.671) and the packed ones (38.630, -0.11%), 3 chunks.

## Later on 2026-12-22

- `verify_reuse_cpu.txt`: `mininfer verify-reuse` (which replaced `examples/path_invariance.rs`) on SmolLM2 Q8_0, Llama-3.2-1B Q8_0 and
  Llama-3.2-3B Q4_K_M. All exact.
- `verify_reuse_threads.txt`: the same in separate processes with 1, 3, 4 and 8 threads. The SHA-256 of K/V, hidden states and logits is
  the same for every thread count.
- `kv_llamacpp_master_ub60.txt`: llama.cpp 06a0bf6 on SmolLM2 Q8_0: `-ub 60` exact, `-ub 64` not (f16 and q8_0 K/V). The 161 differing bytes
  in the "shared prefix" rows at `-ub 60` are cell metadata.

## 2026-12-23, at 41ba0d8

- `verify_reuse_x86_rosetta.txt`: SmolLM2 Q8_0, 128 tokens, `f16` K/V, an x86-64 build under Rosetta 2 on the M1. `force-avx2`: MiniInfer's AVX2 kernels.
  `scalar`: the packed kernels are off, so Candle's own weight products run. All paths exact in both. The two digests differ, as expected: these
  are different kernels. AVX-VNNI and AVX-512 are not covered here (CI checks what its x86 machines have, on a synthetic model).
- `verify_reuse_41ba0d8_*.txt`: `mininfer verify-reuse --cache kvcachex` on the M1, named by model, K/V format and number of tokens: SmolLM2 Q8_0 with 2200
  (`f16`) and 700 tokens (`f32`, `f16`, int8), Llama-3.2-1B Q8_0 with 1000 (`f16`) and 300 (int8), Llama-3.2-3B Q4_K_M with 300 (`f16`) and 200 (int8).
  Every path is exact.
