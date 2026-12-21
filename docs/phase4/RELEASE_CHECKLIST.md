# Release checklist (release candidate; nothing is merged, tagged or published without the owner)

Mark each [x] with evidence (commit, run id, record path) or [waived: reason].

## Integrity
- [x] MiniInfer pins KVCacheX by SHA containing all linked changes (8f7034e since 2026-12-21; s29/s30 ran f36d8ee — the only linked difference is the C-4 write guard), Cargo.toml + KVCACHEX_REV
- [ ] Cargo.lock matches the pin; `cargo build --locked` on CI
- [ ] No model weights, tokens, credentials, cookies or personal data in either repo (git grep + size scan)
- [ ] Licences of new deps / copied code: none added (batched kernel is original code)

## CI
- [x] KVCacheX `kvx/v0.4-batched` ci + cuda-compile green (f36d8ee)
- [ ] MiniInfer `eng/v0.6-phase4` ci + cuda-windows green

## Correctness (GPU)
- [ ] KVCacheX batch_gpu tests pass on T4
- [ ] KVCacheX run_gpu_validation --full PASS at the pinned SHA
- [ ] MiniInfer cuda tests pass in both CANDLE_DEQUANTIZE_ALL modes, incl. batched-vs-per-seq
- [ ] Batched arm tokens equal per-seq arm tokens in the concurrent bench
- [ ] int8 paged quality measured (ppl, top-1 agreement) and documented

## Performance claims
- [ ] Each claim in FINAL_REPORT cites run id + record + sha256, paired rounds, ranges
- [ ] Control workload (distinct prefixes) reported next to the shared-prefix result
- [ ] Current llama.cpp (≥ b13552) arm measured or the claim scoped to b12918

## Docs
- [ ] README/usage for the batched path (`MININFER_KVX_BATCH`) and int8 concurrent
- [ ] known-limitations.md updated (paged int8 without sink protection, etc.)
- [ ] FINAL_REPORT, maturity scores, compute ledger totals

## Review
- [x] Independent adversarial review of both branches (fresh-context reviewer, 2026-12-21; Codex attempt hit its usage limit before findings): no kernel or batched-path bug; F1–F3 fixed (CORRECTNESS C-2..C-4). Re-review after GPU results pending.
