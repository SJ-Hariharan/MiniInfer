# Phase IV next actions (ordered; owner)

1. **[agent]** Push KVCacheX `kvx/v0.4-batched`; re-pin MiniInfer (Cargo.toml + `KVCACHEX_REV`),
   push `eng/v0.6-phase4`; CI green on both (cuda-compile compiles `kernel_batch.cu` with nvcc).
2. **[user, once]** Sign in to Kaggle (and Google for Colab) in the Claude browser pane.
3. **[agent, Kaggle commit run "s29", T4, est. 3–4 h]** stages
   `env,setup,build,kvxbatch,test,sharedpfx` with
   `SHAREDPFX_CONTROL_ONLY=1` first is NOT needed (control now runs first inside sharedpfx);
   `SHAREDPFX_SESSIONS=4,8,16 SHAREDPFX_ROUNDS=3 SHAREDPFX_CONTROL=8,16`;
   default arms (MI kvcachex, kvcachex-batch, kvcachex-noshare, kvcachex-noshare-batch, contiguous;
   llama-server np-fit, kvu; native-share, native-noshare); STAGE_LIMIT_sharedpfx sized from s27
   (sharedpfx took ~2.5 h with 6 arms; 9 arms ≈ 3.5–4 h → split: s29a = kvxbatch,test + control
   workloads; s29b = shared workloads).
   Pass criteria fixed now: batch_gpu all pass; `cuda_kvcachex_batched_decode_matches_per_sequence`
   passes in both CANDLE_DEQUANTIZE_ALL modes; batched arm tokens equal per-seq arm tokens (exact in
   f32 mode; near-tie policy otherwise).
4. **[agent]** Read results; adopt batched path as default for eligible batches only if: correctness
   passes AND batched makespan ≤ per-seq makespan at every session count (paired rounds).
5. **[agent, Kaggle/Colab]** int8 concurrent: quality first (kvxquality with batched decode, paged
   int8 vs contiguous int8 with sink protection, 8B 32K ppl), then `SHAREDPFX_KV=int8
   SHAREDPFX_LKV=q8_0` concurrent A/B. Decide on paged sink protection from the numbers.
6. **[agent]** Bottleneck B5 (long-context f16 decode): ptxas -v, n_part sweep, ncu if permitted.
7. Productization + independent audit + final report (brief §16, §21–23).
