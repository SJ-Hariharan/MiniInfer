# Phase IV next actions (ordered; owner), updated 2026-12-21 after s29/s30

1. **[agent] Recover s31** (Kaggle run 386006657, notebook38ab00bb85 v8; it clones the branch head
   when it starts, so take the commit from its `git log --oneline -1` line).
   * `s31/dbg/*.log|.mem|.bt`: for each `batched_m{0,1}_{default,reference}`, record exit/TIMEOUT,
     peak MiB and, if it hung, the top frames per thread. For `m1_*`, list each test's exit and peak
     MiB. Diagnose the mode-1 OOM: which test, and how close to 15 GB.
   * `s31/sharedpfx.log` + `sharedpfx/*.json`: MI kvcachex vs kvcachex-batch vs llama `kvu` vs
     native-share vs xInfer at 8 and 16 sessions, 3 rounds. Same session, paired.
   * `sharedpfx/llama_shared_build.log` and `xinfer_build.log`: did both build?
   * Write results/raw/kaggle-t4-2026-12-21/s31/README.md (copy small logs byte-for-byte and verify
     against the run manifest), then fill BENCHMARK_RESULTS §5, CORRECTNESS, COMPUTE_LEDGER, STATE and
     FINAL_REPORT.
2. **[agent] Batched default.** Flip `MININFER_KVX_BATCH` to on for eligible batches only if s31 shows
   the batched test passes in both `CANDLE_DEQUANTIZE_ALL` modes, or that the mode-1 failure is a
   harness or memory limit of the dequantized mode unrelated to the batched path, with the evidence
   recorded. The makespan criterion is already met (s29: 14/14 paired rounds).
3. **[agent] Near-tie policy for bench tokens.** Add an opt-in (`MININFER_BENCH_MARGINS=1`) that
   records the top-2 logit gap at each generated token in the concurrent bench. Use it in a
   correctness-only run, never in timing arms, so the 2/8 divergences of s29 can be judged by the
   fixed policy.
4. **[agent] Gap to llama.cpp b13552 on shared-8** (only if s31 confirms it in one session):
   * Prefill ×1.35: profile the 8448-token prefill and the 256-token suffix-on-hit (~450 ms each)
     against llama.cpp's.
   * Decode ×1.4 at B=8: nsys of one batched decode step (attention ≈51 ms of 142.5 ms; split the rest
     between candle's MMVQ GEMV at B=8, launches and host work).
5. **[agent] B5 against llama.cpp:** llama-bench tg at 4K/32K with the same nvidia-smi log, so both
   engines are compared at a known SM clock. Consider a dp4a/q8_1 decode GEMV only if MiniInfer's
   k-quant GEMV is confirmed clock-bound where llama's is not.
6. **[agent] int8 concurrent A/B** (`SHAREDPFX_KV=int8 SHAREDPFX_LKV=q8_0`) at the same budget.
7. **[owner]** Review the branches (`eng/v0.6-phase4`, `kvx/v0.4-batched`). Merging, tagging and
   releasing are yours.
