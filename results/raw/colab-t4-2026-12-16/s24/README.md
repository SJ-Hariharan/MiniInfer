# T4 session s24 (Google Colab, 2026-12-16): E53 GPU validation, 8B decode profile, decode-grid A/B

- **Code:** MiniInfer 66a29a2 (`eng/v0.4-longctx`, dirty=0); KVCacheX c949b89 (Cargo.lock).
- **Machine:** Colab Tesla T4, 15,360 MiB, driver 580.82.07; 2 vCPU (1 core) Xeon @ 2.00 GHz,
  12 GB RAM. rustc 1.99.1.
- **Command:** `WORK=/content/w SESSION_BUDGET=12600 NSYS_MODEL=8b NSYS_PROMPT=32768
  NSYS_MAXCTX=32896 NSYS_ARGS="--kv-dtype f16" bash scripts/kaggle/gpu_session.sh --stages
  env,setup,build,test,nsys,decsplitab --out /content/s24`, then `runtime.unassign()`.
- **Wall time:** about 1 h 10 min. Stages: env 5 s, setup 40 s, build about 40 min, test 185 s,
  nsys 260 s, decsplitab about 20 min.
- **Provenance of these numbers:** the runtime released itself at the end, which deleted the VM's
  files. The numbers below are transcribed from the notebook's printed session summary. The JSON
  reports were not kept.

## test: exit 1 (the known E47 format failure only)

| weights | cuda suite | kvx suite under `MININFER_KVX_ATTN=reference` |
|---|---|---|
| `CANDLE_DEQUANTIZE_ALL=0` (quantized) | 18/19: `cuda_int8_kv_cache_matches_f16_cache` failed, as in s21/s22/s23; E52 traces it to the int8 format | 4/4 |
| `CANDLE_DEQUANTIZE_ALL=1` (dequantized) | 19/19 | 4/4 |

env_switches passed 1/1.

The GPU decode-attention test (`cuda_vec_decode_attention_matches_f64_reference`) passed. It now
covers E53's 3-partition and `auto` grids, with a bound of 2e-5 relative to f64.

## nsys: Llama-3.1-8B Q4_K_M decode at 32K, f16 KV, E36 tile grid (before E53/E54)

The breakdown splits decode steps on the `mi_pos_inc` marker:
- 126 marker launches gave 125 intervals; 1 was left out because it holds the prefill.
- 124 decode tokens measured.
- 521 kernels per token; GPU busy 74.728 ms per token; wall 76.428 ms per token (13.1 tok/s);
  idle 2.2% of the span.
- Step wall: median 76.122 ms, min 70.415, max 85.225.

| launches/token | µs/token | share | kernel |
|---|---|---|---|
| 32 | 31163.3 | 41.7% | mi_attn_part_vec_d128_g4 |
| 128 | 25271.7 | 33.8% | mmvq_gguf_q4_k_f32_plain_cuda1 |
| 33 | 8479.1 | 11.3% | mmvq_gguf_q6_k_f32_plain_cuda1 |
| 32 | 5854.5 | 7.8% | mi_attn_combine |
| 64 | 2743.8 | 3.7% | mi_add_rmsnorm_f32 |
| 161 | 675.4 | 0.9% | mmvq_gguf_quantize_q8_1_f32 |
| 1 | 199.5 | 0.3% | fast_argmax_f32 |
| 32 | 149.9 | 0.2% | mi_silu_mul_f32 |
| 32 | 139.6 | 0.2% | mi_kv_write_f16 |
| 1 | 27.3 | 0.0% | mi_rmsnorm_f32 |

## decsplitab: E53 decode attention grid, same session, same cache

**Method:** `bench --scenario decode-split-ab --kv-dtype f16 --max-ctx 65664 --gen-tokens 64
--runs 3 --warmup 1`, arms `tiles,auto,32,128`.
- The prompt is prefilled once per context. Each request then reuses n−1 tokens, recomputes 1, and
  decodes 64.
- Arm order rotates every round. The table shows decode tok/s over the 3 measured rounds.
- In every row, every arm's greedy output matched the first request's (`same` = True).

The log reads `decode splits auto: 2 x 40 SMs x 5 blocks/SM / 8 KV heads = 50 partitions per KV
head`. The tile grid at this max-ctx has 1,026 partitions.

**Llama-3.1-8B Q4_K_M** (sha256 7b064f5842bf…):

| ctx | tiles | auto (50) | 32 | 128 |
|---|---|---|---|---|
| 4096 | 24.65 (24.05–25.39) | 24.89 (23.73–26.06) 1.010 | 25.15 (23.36–26.15) 1.020 | 24.86 (24.43–25.31) 1.008 |
| 16384 | 17.35 (16.89–17.40) | 18.04 (17.66–18.35) 1.040 | 18.60 (17.98–18.79) 1.072 | 17.92 (17.79–18.18) 1.033 |
| 32768 | 13.32 (13.25–13.49) | 14.74 (14.65–14.84) 1.107 | 14.85 (14.79–15.17) 1.115 | 14.47 (14.34–14.70) 1.086 |
| 65536 | 9.34 (9.24–9.42) | 10.96 (10.83–11.04) 1.173 | 11.12 (11.08–11.29) 1.191 | 10.72 (10.61–10.82) 1.148 |

**Llama-3.2-3B Q4_K_M** (sha256 6c1a2b411610…):

| ctx | tiles | auto (50) | 32 | 128 |
|---|---|---|---|---|
| 4096 | 48.89 (46.96–49.89) | 50.08 (47.56–50.19) 1.037 | 49.80 (47.32–50.54) 1.031 | 49.27 (45.37–50.07) 1.021 |
| 16384 | 33.37 (33.10–33.37) | 35.79 (34.69–36.28) 1.073 | 36.46 (35.59–37.26) 1.093 | 35.03 (34.62–35.59) 1.050 |
| 32768 | 23.09 (23.05–23.10) | 25.84 (25.79–26.30) 1.119 | 26.60 (26.29–26.72) 1.152 | 25.39 (25.15–25.62) 1.100 |
| 65536 | 14.17 (13.99–14.33) | 16.77 (16.76–16.78) 1.183 | 17.13 (17.00–17.31) 1.208 | 16.61 (16.50–16.68) 1.172 |

**Decision:** made by E53's rule, which was fixed before the run.
- `auto` beat `tiles` at 32K and 64K on 8B with no overlap between ranges, and lost nowhere, so it
  becomes the default.
- Fewer partitions did better: 32 beat 50, which beat 128. s25 tries 16, 24 and 32 and the E55
  prefetch loads before the heuristic is revisited.
- These are within-session ratios. The absolute tok/s use max-ctx 65,664 at every context, so they
  are not comparable with s20's ladder, where max-ctx ≈ context.
