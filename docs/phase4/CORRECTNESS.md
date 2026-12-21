# Phase IV correctness record

Rule: tolerances are fixed before a run and never loosened to pass; a failing case is recorded here
with its record path, not removed.

## Findings (validity)
| id | date | finding | impact | fix |
|---|---|---|---|---|
| C-1 | 2026-12-21 | `mininfer perplexity` ignored `--cache`: it always built the contiguous cache. `gpu_session.sh` stage `kvxquality` ran "kvcachex f16/int8" arms that therefore measured the contiguous cache. | No published claim used those arms (grep of docs: none). Any KVCacheX-pool quality claim before this fix is unsupported. | `perplexity` builds the `--cache` cache per chunk (`eval::perplexity_with`); output line and JSON record the cache. GPU test `cuda_kvcachex_perplexity_uses_the_pool`. CPU check: SmolLM2-360M, ctx 256 × 3 chunks: contiguous 74.4447 = kvcachex 74.4447 (pool path slower, 6.9 vs 5.1 s, i.e. it ran). |
| C-2 | 2026-12-21 | Independent review F1: `scripts/eng/llama_shared.cpp` (native llama.cpp arm) ran the finish check AFTER admission, so a finished request's slot was refilled one iteration late and its `finished_ms` included the prefill of requests admitted in that iteration. | Biased AGAINST llama.cpp: ~1/gen idle slot-steps per turnover (gen 128: < 1 % throughput), larger effect on completion times. s29 and s30 ran the old harness: their native-arm results carry this bias and are not used for claims without a re-run. | Finish right after every decode and after admission (gen == 1). Syntax-checked against b13552. |
| C-3 | 2026-12-21 | Review F2: native harness reserved own + gen cells per request; it uses own + gen − 1 (the last sampled token is never fed back). | Budget conservative by 1 cell per request (negligible). | `cells_of = own + max(gen − 1, 0)`. |
| C-4 | 2026-12-21 | Review F3: KVCacheX `writable_slot` checks "block not shared" only with `debug_assert`; `device_batch_write_target` did not reject two writes to one physical slot. Not reachable through the public API (fork needs a fully computed parent; append copies on write). | Latent. | KVCacheX 8f7034e: `exclusive_writable_slot` (release check) + duplicate-slot rejection; MiniInfer re-pinned to 8f7034e (75/75 CPU tests, clippy clean). |

## Local (no GPU) verification, 2026-12-21
| check | result |
|---|---|
| KVCacheX paged-attention unit tests (plan layout, short page list, bad ids) | 12/12 pass |
| KVCacheX clippy `-D warnings` (standalone, gpu-tests, all targets), core workspace tests | clean / 0 failed |
| Batched kernels, CPU emulation (`emu/emu_batch.cpp`), run 1 | 111/111 valid cases ok; worst err/mag vs f64: f32 2.72e-5, f16 3.52e-6, i8 2.25e-5; vs single-seq kernel 2.63e-5 / 1.14e-5 / 1.88e-5 (3 invalid test-case entries fixed, not kernel errors) |
| Batched kernels, CPU emulation, run 2 (adds seq-fastest order on ~half the cases; kernel sha256 6d25e8aa…) | 114/114 ok; worst err/mag vs f64: f32 1.79e-5, f16 2.92e-6, i8 2.87e-5; vs single-seq 2.65e-5 / 1.4e-6 / 2.79e-5 (KVCacheX emu/emulation-2026-12-21-batch.txt) |
| MiniInfer clippy `-D warnings`: default, `kvcachex`, `kvcachex-cuda` (stand-in nvcc type-check) | clean |
| MiniInfer CPU tests (`--features kvcachex --release`) | 75 passed, 0 failed |
| CI: KVCacheX `kvx/v0.4-batched` f36d8ee ci + cuda-compile (nvcc compute_60/75/80/90) | green |

## GPU (T4) — fixed acceptance before s29
* KVCacheX `tests/batch_gpu.rs`: batched writes bit-identical to single-sequence writes (pool
  snapshot); batched decode within 1e-4 + 1e-4·|x| of single-sequence decode for f32/f16/int8,
  shared pages, 8K shared prefix, 33000-length; stale plan rejected.
* MiniInfer `cuda_kvcachex_batched_decode_matches_per_sequence`: logits within `same_device_tol()`
  for f32/f16/int8 pools, prompts across block boundaries + a fork; launch counters exact; both
  `CANDLE_DEQUANTIZE_ALL` modes.
* Concurrent bench: batched-arm tokens equal per-seq-arm tokens (exact in f32; near-tie policy for
  f16/int8 — a divergence is accepted only where the per-seq top-2 logit gap is below the tolerance).

Results (s29 run 385660123, s30 run 385667029; records under results/raw/kaggle-t4-2026-12-21/):

| check | result | status |
|---|---|---|
| KVCacheX `batch_gpu` (4 tests) | 4/4 pass, max \|batched − single\| ≤ 1.49e-7 | PASS |
| MiniInfer `tests/cuda.rs`, `CANDLE_DEQUANTIZE_ALL=0`, default kernels | 24/24, incl. batched-vs-per-seq | PASS |
| same, `MININFER_KVX_ATTN=reference` | batched test asked for f16/int8 pools, which the reference kernel refuses by design | TEST BUG, fixed 654bf93 (f32 only in that pass); re-run in s31 |
| `CANDLE_DEQUANTIZE_ALL=1`, default | s29: CUDA OOM in two tests. s31: in its own process every other test passes, and the k-quant decode test alone peaks at 14767 MiB, so the OOM came from tests sharing one process. The **batched test FAILS on the f16 pool**: max \|Δlogit\| 2.958e-3 > 1e-3 (f32 pool 2.8e-5; KVCacheX kernel-level f16 gap ≤ 1.2e-7) | s32 diagnostics: every f16 sequence has a gap of 1.5–4.5e-3, while each path is 0.5–1.7e-2 from the f32-pool run and batched/per-seq error is 0.90–1.19. This is f16 storage rounding amplifying a ~1e-5 difference, not a kernel defect. **OPEN pending the owner's decision** on the f16/int8 criterion (proposed: E34 form, batched error vs the f32 reference ≤ 1.5 × per-seq error + 1e-3; f32 keeps 1e-3). Bound unchanged |
| `CANDLE_DEQUANTIZE_ALL=1`, reference | s29: hung for 5400 s. s31: passes in its own process (f32 pool, gap 2.2–3.1e-5); the hang did not recur | PASS (s31); the s29 hang is unexplained, probably memory pressure from the shared process |
| concurrent bench tokens, batched vs per-seq (shared-8, 8 × 128 tokens) | 6/8 identical; s0 and s2 differ at the first decoded token; the independent contiguous path also differs there; batched deterministic across rounds | NOT VERIFIED against the fixed near-tie policy: the bench records no logits, so the top-2 gap at the divergence is unknown. Supporting evidence only. s31: 6/8 at 8 sessions, 13/16 at 16; deterministic across rounds. |
| paged int8 quality, 8B 32K (perplexity, top-1 agreement) | ppl +0.058% vs contiguous f16; top-1 agreement 97.44% (paged f16 97.56%) | PASS (decision: no sink protection at 8B) |
| `kvx::cuda_kvcachex_perplexity_uses_the_pool` (C-1 fix) | s31, `CANDLE_DEQUANTIZE_ALL=1`, own process: exit 0 | PASS (dequantized mode); not yet run with dequantization off |

P1's acceptance needs the batched test to pass in **both** `CANDLE_DEQUANTIZE_ALL` modes, so batched decode stays **off by default** until s31's `dbg` clears the mode-1 failures.
