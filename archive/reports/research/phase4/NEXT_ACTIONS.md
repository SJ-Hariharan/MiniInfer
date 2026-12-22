# NEXT_ACTIONS (ordered; owner = who can do it)

1. **[user] Commit** the 15 s27 cell-F record files and `archive/reports/research/phase4/` on `eng/v0.5-phase3` (sandbox blocked the commit; nothing is committed yet).
2. **[user, GPU] s28 diagnostic cell (T4, <1 h, copy results off the VM after each step):**
   a. `-Xptxas -v` for kernels.cu attention kernels (regs, smem, spills).
   b. ncu on MiniInfer `mi_attn_part_vec_d128_g4_pf` and llama.cpp fattn at 8B/32K f16, **same metrics and method** (dram__bytes, sm__warps_active, stall reasons, pipe utilization). Replaces the invalid nsys attention comparison.
   c. n_part sweep at 32K/64K (hypothesis H1).
3. **[agent, local, needs Rust toolchain + reserve_storage]** Only after 2: implement the winning hypothesis behind a flag, validate with CPU emulation (`src/cuda_decode/emu`) against the f64/ggml reference, then queue a same-session A/B in `p3ab`.
4. **[user, GPU] E61 follow-ups:** distinct-16 control (no shared prefix), root-cause the llama-server `kvu` failures at 8/16 sessions (see research agent notes), re-run branching repctx with >=5 rounds, passkey 64K/128K (E62).
5. **[user, GPU] KVCacheX `bench-formats`** (resumable per case) and a machine-written GPU validation record.
6. Fix stale docs listed in phase3-report section 6.5 using s27 numbers; correct docs/competitive-analysis.md ("branching 1.65x" and the nsys attention numbers).
