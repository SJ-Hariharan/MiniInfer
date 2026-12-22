# Release checklist (release candidate; nothing is merged, tagged or published without the owner)

Mark each [x] with evidence (commit, run id, record path) or [waived: reason].

## Integrity
- [x] MiniInfer pins KVCacheX by SHA containing all linked changes (8f7034e since 2026-12-21; s29/s30 ran f36d8ee — the only linked difference is the C-4 write guard), Cargo.toml + KVCACHEX_REV
- [x] Cargo.lock matches the pin (`cargo metadata --locked --offline` OK at ad5a9ee; lock entries at 8f7034e); CI builds with `--locked`
- [x] No model weights, tokens, credentials, cookies or personal data in either repo (2026-12-21: no weight extensions tracked; secret-pattern git grep empty in both; largest tracked file 1.0 MB Phase III JSONL record)
- [x] Licences: no dependency added in Phase IV (Cargo.toml diff = KVCacheX rev only; KVCacheX adds a bin target only). xInfer (MIT) is built from source on the GPU host by the harness only and is not vendored.

## CI
- [x] KVCacheX `kvx/v0.4-batched` ci + cuda-compile green (f36d8ee)
- [ ] MiniInfer `eng/v0.6-phase4` ci + cuda-windows green (cuda-windows green at 654bf93; `ci` check failed on rustfmt from 654bf93 to f0c9d3c, fixed in d44ee12, confirmation pending)

## Correctness (GPU)
- [x] KVCacheX batch_gpu tests pass on T4 (s29 run 385660123: 4/4, max diff 1.49e-7)
- [ ] KVCacheX run_gpu_validation --full PASS at the pinned SHA
- [ ] MiniInfer cuda tests pass in both CANDLE_DEQUANTIZE_ALL modes, incl. batched-vs-per-seq (mode 0: 24/24 s29; mode 1: OOM + hang, s31 dbg pending)
- [ ] Batched arm tokens equal per-seq arm tokens in the concurrent bench (s29: 6/8 identical, 2 first-token divergences that the contiguous path shares; near-tie policy not checkable without logits: NEXT_ACTIONS 3)
- [x] int8 paged quality measured (ppl, top-1 agreement) and documented (s30: 8B 32K, ppl +0.058%, top-1 97.44%)

## Performance claims
- [ ] Each claim in FINAL_REPORT cites run id + record + sha256, paired rounds, ranges
- [x] Control workload (distinct prefixes) reported next to the shared-prefix result (s29 distinct-8, 3 rounds)
- [x] Current llama.cpp (≥ b13552) arm measured (s30 kvu: ×1.90 faster than MI per-seq) and the E61 claim scoped to b12918 in README/known-limitations/competitive-analysis (ad5a9ee)

## Docs
- [x] README/usage for the batched path (`MININFER_KVX_BATCH`) (ad5a9ee); usage commands in FINAL_REPORT §5
- [x] known-limitations.md updated (shared-prefix result vs b13552, batched decode)
- [ ] FINAL_REPORT, maturity scores, compute ledger totals (interim version written; final after s31)

## Review
- [x] Independent adversarial review of both branches (fresh-context reviewer, 2026-12-21; Codex attempt hit its usage limit before findings): no kernel or batched-path bug; F1–F3 fixed (CORRECTNESS C-2..C-4). Re-review after GPU results pending.
