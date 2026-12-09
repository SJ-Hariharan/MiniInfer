# Handoff (keep current; either agent resumes from here)

Last updated: 2026-12-09 (session 3, release work, T4 sessions s4–s7) by Claude. Plan: [RELEASE_PLAN.md](RELEASE_PLAN.md).
Full record: [ENGINEERING_LOG.md](ENGINEERING_LOG.md). Benchmarks: [BENCHMARKS.md](BENCHMARKS.md).

## Session 4 plan (2026-12-09, toward a v0.2 release candidate)
Brief: v0.2 draft PRs (MiniInfer #1, KVCacheX #2) to a release candidate plus a measured decode win.
Merging and tagging stay with the owner.

1. **E32, Q8_0 GEMV on the graph decode path.**
   - Hypothesis: Candle's `mmvq` (one row per 128-thread block, 2-byte loads, about 55% of T4 peak
     bandwidth) plus a separate `quantize_q8_1` launch per input (about 0.49 ms per token) leave
     about 1 ms per SmolLM2 token on the table.
   - Design: activations are quantized to q8 blocks (Candle's rounding: `d = amax/127` stored as
     f16, `q = round(x/d)`) inside the kernels that already produce them (rmsnorm, add_rmsnorm,
     attention combine, SwiGLU), so no quantize launch remains. The GEMV is a dp4a dot product,
     one warp per row.
   - Two weight layouts are built in one binary and A/B'd in the same session:
     - `q8`: Candle's Q8_0 blocks read in place. No extra memory.
     - `q8r`: weights repacked once into int8 rows plus f16 scales, read with 16-byte loads. A
       second copy of the Q8_0 weights in GPU memory.
   - Switch: `MININFER_CUDA_GEMV=candle|q8|q8r`.
   - Acceptance:
     - `tests/cuda.rs` passes, including the device-vs-ordinary token test (divergence only at
       margin < 0.05).
     - The CPU emulation harness covers the new kernels.
     - T4 A/B: 3 or more runs, decode faster at 128 and 1024 tokens on both models.
2. **E33, long-prompt CUDA prefill.**
   - nsys at 1024 and 2048 tokens.
   - Fix the dominant cost, or record a measured negative result.
3. **KVCacheX formal record.**
   - `scripts/run_gpu_validation.sh --full` on the T4.
   - Download `results/gpu-validation/<run>/` (owner permission given 2026-12-09) and commit it
     after reading it.
4. **Release prep.**
   - Versions, RELEASE_NOTES and CHANGELOG.
   - Re-pin MiniInfer to the KVCacheX head that lands on `main`.
   - CI green, then mark both PRs ready.
   - No merge or tag without the owner.

## Current state (2026-12-09)
| repo | branch | notes |
|---|---|---|
| MiniInfer | `eng/release-v0.2` (from `55e614e`) | pushed, no PR yet; CI also runs on `eng/**`; pins KVCacheX `e30eaca` |
| KVCacheX | `kvx/release-v0.2` (from `5c21127`) | pushed, no PR yet (supersedes PR #1); head `8f0db92` |

- GPU: the Kaggle notebook `sjhariharan27/miniinfer-kvcachex-gpu-session` (T4 ×2, CUDA 13.0, driver
  580.178). Cells run `scripts/kaggle/gpu_session.sh --stages … --out /kaggle/working/sN`; the clone
  is in `/tmp/w`. VM files vanish with the session, so results are transcribed into
  `results/raw/kaggle-t4-2026-12-08/sN/README.md`.
  - Kaggle stops a session after 40 minutes without interaction ("Are you still there?").
  - The browser pane stops repainting when the Claude window is covered. A viewport resize forces a
    repaint. Print compact summaries rather than scrolling long output.
- **Defaults changed on CUDA (all GPU-measured on the T4):**
  - E31 graph decode (`MININFER_CUDA_DECODE=off` disables it).
  - Fused QKV / gate-up projections (`MININFER_FUSED_PROJ=0` disables them).
  - KVCacheX split-K attention on the paged path (`MININFER_KVX_ATTN=reference` restores the old kernel).
  - E32 own Q8_0 GEMV over repacked weights in the graph decode step (`MININFER_CUDA_GEMV=candle`
    restores Candle's `mmvq`; also frees the repacked copy).
  - E33 fused causal softmax in CUDA prefill attention (`MININFER_CUDA_PREFILL_SOFTMAX=candle`
    restores Candle's scale, mask and softmax ops).
  - Metal and CPU are unchanged.
- **E30 reverted** (f16-GEMM prefill lost on Metal and CUDA).
- **Test status:**
  - T4: 10/10 CUDA tests in both modes in s5, s6 and s7; s7 (`6a28e7c`) ran all three new defaults. KVCacheX subset 3/3 with split-K and with reference.
  - KVCacheX `e30eaca` T4 suite: every step exit 0, kernel GPU tests 14/14.
  - Local M1: fmt, clippy (CPU and CUDA typecheck), `cargo test --features kvcachex` pass.
  - Metal + KVCacheX suite on the M1 at `5b01b2c`: 101 passed, 0 failed, 0 ignored (`--include-ignored`; one fewer than at `a8340ab` because the E30 revert removed its test).
- **llama.cpp on the T4 (s7, under the new defaults, f16 KV in both):** decode 1.15–1.40× faster
  on SmolLM2 (was 1.8–1.9× in s4) and 1.22–1.28× on Llama-3.2-1B; prefill 2.7–5.7× faster at
  1024–2048 tokens. Details in `results/raw/kaggle-t4-2026-12-08/s7/README.md` and BENCHMARKS.md.
- **Next:**
  1. Done (`0b0940a`): s7 recorded; README / BENCHMARKS / GPU_VALIDATION CUDA claims updated.
  2. Open draft PRs for both branches (repos are public: waiting for the owner's go-ahead).
  3. On Windows/NVIDIA (RTX 4070), `scripts\windows\build_test.ps1 -Cuda`, then the E23 fair bench.
     The E23 numbers predate E31.
  4. Next performance target: the Q8_0 GEMV path (`mmvq` + `quantize_q8_1`, ~2.7 ms of ~5.3 ms GPU
     time per SmolLM2 token), which also bounds Llama-3.2-1B.

## Session 2 record (superseded where session 3 says otherwise)

## Repositories and branches
| repo | path | branch | HEAD | on origin? |
|---|---|---|---|---|
| MiniInfer | `Desktop/claude/mininfer` | `eng/perf-2026-12-08` (from `821f6dd`) | see `git log` | yes (pushed 2026-12-08, no PR) |
| MiniInfer | same | `eng/kvx-decode-2026-12-07` (session 1) | `821f6dd` | yes |
| MiniInfer, base-binary worktree | `Desktop/claude/mininfer-base` | `tmp/bench-e24` | `39ad4de` | no (bench helper only) |
| MiniInfer, Codex worktree | `Desktop/claude/mininfer-codex` | `eng/codex-cache-decode-ab` | `19d65e0` | no (merged into session 1) |
| KVCacheX | `Desktop/claude/kvcachex` | `kvx/splitk-attention` (from `bb2663a`) | see `git log` | yes (pushed 2026-12-08, no PR) |
| KVCacheX | same | `kvx/borrowed-runs` (session 1) | `bb2663a` | yes |

Correction to the session-1 handoff: it said "nothing pushed"; `eng/kvx-decode-2026-12-07` and
`kvx/borrowed-runs` are on origin. MiniInfer `eng/perf-2026-12-08` pins KVCacheX
`38fbc1eb2925cc5c0401dcb4c2fadda131d71419` (on `kvx/splitk-attention`), so a fresh clone builds
`--features kvcachex` only once that branch is on origin. Neither branch is merged to `main`.

Never commit `mininfer/portfolio-audit.md`. Author `Hariharan <171236200+SJ-Hariharan@users.noreply.github.com>`,
no co-author trailer (user rule). No force-push; never push `main`. Untracked in KVCacheX and
left alone: `docs/audit-2026-12-01.md`, `results/candle-kv-variants/raw/`.

## Decisions this session (all MEASURED on the idle M1 unless marked)
- E24 Candle-pool paged decode: kept, switch removed. Paged/native 1.23-1.29 (was 0.84-0.90).
- E28 fused QKV / gate-up: neutral on CPU (ratios 0.95-1.02, all ranges contain 1); Metal
  prefill 0.77-0.80x (decode 1.00-1.01). **Off by default**, opt-in `MININFER_FUSED_PROJ=1` for
  the CUDA launch-count A/B (UNTESTED).
- E27 native CPU decode through the in-place split-K kernel: kept, default. Decode 1.19x at 128,
  1.12x at 512, 1.09x at 1024, 1.06x at 1984 tokens (all ranges > 1), tokens identical.
  `--cache contiguous-matmul` is the old path. Two tests were adapted (ENGINEERING_LOG E27).
- E29 mixed prefill/decode scheduling: opt-in (`Schedule::Chunked/Mixed`), serial default.
  chunked:128 cuts decoder p99 inter-token gap 2.2 s -> 0.5 s at equal throughput, +28% TTFT.
  Found and fixed: chunked/mixed admission defeated KVCacheX prefix reuse (0 tokens reused);
  after the fix shared-prefix chunked:128 reuses 2176/2208 tokens, 49 vs 28 tok/s.
- F (Windows quantized CUDA 3.32 > 3.0): CPU quantized-vs-exact error alone reaches 3.88, so
  most likely quantization noise of two implementations; new well-posed GPU test written, old
  tolerance untouched. Unconfirmed without a GPU.
- KVCacheX split-K kernel: implemented, emulated on the CPU (301 cases), never run on a GPU.

## Blocked (exact commands for the next machine with the hardware)
- NVIDIA (RTX 4070 laptop or Colab):
  - KVCacheX: `scripts/run_gpu_validation.sh --quick` then `--full` (includes `splitk_*` tests and
    Benchmark B `kvx-attn-bench --algos reference,splitk`); `python scripts/attn_baseline_torch.py`
    for the PyTorch SDPA baseline at the same shapes.
  - MiniInfer: `cargo test --release --features kvcachex-cuda --test cuda -- --test-threads=1`
    (the new `cuda_quantized_is_as_accurate_as_cpu_quantized` decides F), then the same with
    `MININFER_KVX_ATTN=splitk` for the split-K kernel end to end.
  - CUDA decode profile (B): `nsys profile -t cuda --export=sqlite -o decode mininfer bench
    --backend cuda --scenario single --prompt-tokens 512 --gen-tokens 64 --runs 1`, then
    `python3 scripts/eng/nsys_decode_breakdown.py decode.sqlite --gen-tokens 64 --runs 2`; compare with
    `llama-bench` at the same settings; A/B `MININFER_FUSED_PROJ=0/1` there.
- Windows CPU threading (D): `powershell -ExecutionPolicy Bypass -File scripts\windows\bench_paged_decode_ab.ps1`
  (thread-count sweep + short spin limit; never executed).

## Next single bounded task
One GPU session on the RTX 4070 laptop (or Colab T4/L4), in this order, each step independent:
1. KVCacheX `kvx/splitk-attention`: `scripts/run_gpu_validation.sh --quick` (correctness incl.
   `splitk_*`), then `--full` for Benchmark B (`reference` vs `splitk` vs PyTorch SDPA).
   Acceptance for split-K: every GPU test passes, and it beats the reference kernel beyond the
   spread at >= 4k positions; otherwise keep it opt-in and record the negative.
2. MiniInfer F: `cargo test --release --features kvcachex-cuda --test cuda -- --test-threads=1`
   and read `cuda_quantized_is_as_accurate_as_cpu_quantized` (bound fixed in advance).
3. MiniInfer B: the nsys capture above, then `MININFER_FUSED_PROJ=0/1` with
   `scripts/eng/bench_env_ab.sh` (BACKEND=cuda) to decide whether fusion is worth enabling there.
Without a GPU: the Windows CPU thread sweep, or Metal prefill (fusion made it 20-23% slower,
so look at what Candle's Metal qmatmul does with wider outputs before any other Metal work).
