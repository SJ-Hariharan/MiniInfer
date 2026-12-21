# Phase IV final report: interim, 2026-12-21 (s31 pending)

**Status:** interim. Every number below has a run id and a record. Items that wait on s31 (Kaggle run
386006657, queued at the time of writing) are marked **pending**; none is guessed. Nothing is
merged, tagged or published.

## 1. Outcome

| repo | branch | head | merged? |
|---|---|---|---|
| MiniInfer | `eng/v0.6-phase4` | last code change 654bf93 (later commits are docs and records only); pins KVCacheX 8f7034e | no |
| KVCacheX | `kvx/v0.4-batched` | 8f7034e (CI ci + cuda-compile green) | no |

**Delivered (P1).** Batched paged attention for concurrent decode:
- One CSR plan upload per step, then per layer one batched K/V write, one batched split-K decode and one combine for the whole batch.
- New vector-load kernel with a one-position prefetch.
- [W] s29, attention only, f16: ×1.8–2.5 against the per-sequence path; up to ×4.2 at short context.
- [W] End to end at B=8: decode ×1.59 faster (227 → 142.5 ms/step). Makespan ×1.33 on shared-8, ×1.48 on shared-16 (1 round), ×1.07 on distinct prefixes.
- Batched was faster than per-seq in every paired round (14/14 paired rounds: 6 workload × sharing combinations; shared-16 has one round).

**Delivered (P2).** int8 KV reaches the concurrent path. Paged int8 without sink protection is
within noise of f16 at 8B / 32K (ppl +0.058%, top-1 97.44% vs paged f16 97.56%), so no sink
protection is needed at 8B.

**Not achieved: the specialization claim.**
- Current llama.cpp (b13552: `--kv-unified` plus cross-slot prefix copy, #32358) runs the shared-8 workload ×1.90 faster than MiniInfer per-seq (s30, paired).
- Paired in one session (s31, 3 rounds): llama.cpp is ×1.40 (8 sessions) and ×1.53 (16 sessions) faster than MiniInfer batched. Native explicit sharing through llama.cpp's C API performs the same as llama-server.
- The Phase III advantage (E61, 0.61–0.71× of llama-server's makespan) only held against b12918, which could not share prefixes across slots. The README and docs are corrected (ad5a9ee).
- The remaining gap splits about evenly: prefill is ×1.35 slower (14.8 s vs ~11 s to the last first token) and decode is ×1.4 slower (142.5 vs ~100 ms/step).

**Attributed:** MiniInfer's GEMV takes 17% longer at 32K than at 4K, explained by the SM clock under the T4's 70 W cap (B5).
The long-context gap to llama.cpp is still **open**.

## 2. Correctness

See CORRECTNESS.md.
- Passed:
  - KVCacheX `batch_gpu` 4/4
  - MiniInfer CUDA tests 24/24 with `CANDLE_DEQUANTIZE_ALL=0`, including batched-vs-per-seq
  - CPU emulation 114/114
  - CPU tests 75/75
- Open:
  - `CANDLE_DEQUANTIZE_ALL=1`:
    - The s29 OOMs were tests sharing one process (one test alone peaks at 14.8 GB). Every test passes in its own process (s31).
    - The reference-mode hang did not recur.
    - The batched test fails only on the f16 pool: gap 1.5–4.5e-3 against a 1e-3 bound.
    - s32 diagnostics: each path is 0.5–1.7e-2 from the f32-pool result, and the batched path is no farther (ratio 0.90–1.19). That is f16 rounding amplification, not a kernel defect.
    - Whether to judge lossy pools against the f32 reference is the owner's decision.
  - Token equality in the concurrent bench is 6/8 sequences. The 2 divergences are not yet checked against the fixed near-tie policy, because the bench records no logits.
- Found and fixed:
  - C-1: `perplexity --cache` was ignored.
  - C-2/C-3: native-harness bias against llama.cpp.
  - C-4: the batched write target had no release-mode exclusivity check.
  - The reference-mode test bug.
  - The native arm was never built in s29/s30.
  - xInfer dependency drift.

Batched decode stays **off by default** (`MININFER_KVX_BATCH=on` enables it). The fixed acceptance
requires both numeric modes to pass; mode 1 fails on the f16 pool by rounding amplification (s32), and
changing that criterion is the owner's decision. llama.cpp b13552 is ×1.35–1.53 faster on the
target workload either way.

## 3. Maturity scores (0–5; 5 = production-ready with evidence)

| area | score | why |
|---|---|---|
| Batched paged decode (KVCacheX kernel) | 3 | GPU-validated against single-sequence (1.5e-7), emulated, CI-compiled for 4 arches; one GPU, one model family |
| MiniInfer batched integration | 2 | passes the default mode; dequantized-mode failures open; off by default |
| int8 concurrent KV | 3 | quality measured at 8B 32K; concurrent int8 throughput A/B not yet measured |
| Benchmark harness (sharedpfx) | 3 | paired rotated rounds, per-arm JSON with tokens and phase timings; native arm never ran; no logits for the near-tie policy |
| Competitive position vs llama.cpp b13552 (shared-prefix T4) | 1 | measured and behind (×1.4–1.9) |
| Documentation and evidence trail | 4 | every claim carries a run id and record; one byte copy is hash-verified; s30 numbers are transcribed |

## 4. Compute accounting

COMPUTE_LEDGER.md:
- Colab: **0 / 140 CU**.
- Kaggle (Phase IV): **7.29 GPU-h completed**. s29 took 5.32 h; it was cancelled by a request I did not make, cause unknown. s30 took 1.97 h.
- s31 is queued (cap 6 h).
- The remaining weekly Kaggle quota was not visible in any page I read.

## 5. Usage

```bash
# build (Linux + CUDA, T4 = compute 75)
CUDA_COMPUTE_CAP=75 cargo build --release --locked --features kvcachex-cuda
# concurrent shared-prefix benchmark: per-seq vs batched arms
mininfer bench --backend cuda --model llama-3.1-8b-q4_k_m.gguf --tokenizer tokenizer.json \
  --scenario concurrent --workload wl/shared-8.json --arms kvcachex,kvcachex-batch
# batched paged decode in any concurrent run
MININFER_KVX_BATCH=on mininfer ...
# perplexity on the paged pool (C-1 fix): --cache selects the cache
mininfer perplexity --backend cuda --model ... --tokenizer ... --file eval/ppl_corpus_v1.txt \
  --ctx 32768 --chunks 6 --cache kvcachex --kv-dtype int8
# the full GPU session (Kaggle/Colab T4)
bash scripts/kaggle/gpu_session.sh --stages env,setup,build,kvxbatch,test,sharedpfx --out /kaggle/working/sNN
```

## 6. Classification

**Research prototype, with an engineering-grade batched-decode component.** It is not a release
candidate:
- The specialization target (faster than llama.cpp for many requests on one long shared context on a T4) is not met against current llama.cpp.
- One P1 acceptance item (dequantized mode) is open.

What would change the classification is in NEXT_ACTIONS.md: s31 results; then prefill and decode-GEMV
work on the B=8 shared workload, judged against llama.cpp b13552 `kvu` in the same session.
