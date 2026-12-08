# Handoff (keep current; either agent resumes from here)

Last updated: 2026-12-08 (session 2) by Claude. Full record: [ENGINEERING_LOG.md](ENGINEERING_LOG.md)
("Session 2"). Benchmarks: [BENCHMARKS.md](BENCHMARKS.md) section 8.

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
