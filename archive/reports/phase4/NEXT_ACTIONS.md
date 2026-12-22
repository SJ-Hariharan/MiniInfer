# Phase IV next actions (ordered; owner), updated 2026-12-22 after s31/s32

1. **[owner] f16/int8 criterion for the batched test.**
   * s32 shows that in dequantized mode the f16 pool's batched-vs-per-seq gap (≤ 4.5e-3) is rounding amplification: it is 10–41% of each path's own f16 error (0.5–1.7e-2 against the f32 pool), and batched is no farther from the f32 result than per-seq (ratio ≤ 1.19).
   * Proposal: for lossy pools, compare each path to the f32-pool per-sequence run and require batched error ≤ 1.5 × per-seq error + 1e-3 (the E34 form), plus the argmax rules. The f32 pool keeps the direct 1e-3 bound.
   * Not applied without your yes.
2. **[agent, after 1] Batched default.**
   * If the criterion is accepted: implement it, re-run the test on a T4 in both modes, int8 included (it has not run in mode 1 yet), then flip `MININFER_KVX_BATCH` to on for eligible batches.
   * The makespan criterion is met (s29 14/14, s31 6/6 paired rounds).
3. **[agent] Near-tie policy for bench tokens.** Add an opt-in (`MININFER_BENCH_MARGINS=1`) that
   records the top-2 logit gap at each generated token in the concurrent bench. Use it in a
   correctness-only run, never in timing arms, so the 2/8 divergences of s29 can be judged by the
   fixed policy.
4. **[agent] Gap to llama.cpp b13552 on shared-8** (confirmed in one session: ×1.40 s31, ×1.35 s32):
   * Prefill ×1.35 (10240 tokens: MI ~690 tok/s, llama ~930 tok/s). The concurrent scenario hard-codes
     `Schedule::Serial` (src/main.rs, the concurrent arm's `EngineOptions`), so the 7 suffixes
     (7 × 256 tokens after a prefix hit) prefill one forward each at ~570 tok/s. `Schedule::Mixed`
     exists (E29), but `mixed_iteration` sends every step, decode-only ones included, through
     `forward_mixed`, which bypasses the batched KVCacheX decode.
     Concrete build:
     1. `--schedule` for `--scenario concurrent`.
     2. In `mixed_iteration`, a decode-only step (empty prefill plan) goes through
        `forward_decode_batch`. Check the mixed-load scenario's token equality.
     3. A sharedpfx arm `kvcachex-batch-mixed`.
     Expected gain by arithmetic: ≤ ~1 s of the ~3.8 s prefill gap. The rest is per-token prefill
     speed: KVCacheX paged flash prefill was ~10% slower than contiguous in s29 distinct-8 (TTFT p50
     51.2 vs 46.2 s). Profile the 8448-token prefill against llama.cpp's.
   * Decode ×1.4 at B=8: nsys of one batched decode step (attention ≈51 ms of 142.5 ms; split the rest
     between candle's MMVQ GEMV at B=8, launches and host work).
5. **[agent] B5 against llama.cpp:** llama-bench tg at 4K/32K with the same nvidia-smi log, so both
   engines are compared at a known SM clock. Consider a dp4a/q8_1 decode GEMV only if MiniInfer's
   k-quant GEMV is confirmed clock-bound where llama's is not.
6. **[agent] int8 concurrent A/B** (`SHAREDPFX_KV=int8 SHAREDPFX_LKV=q8_0`) at the same budget.
7. **[owner]** Review the branches (`eng/v0.6-phase4`, `kvx/v0.4-batched`). Merging, tagging and
   releasing are yours.
