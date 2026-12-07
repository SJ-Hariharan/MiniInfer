# Handoff (keep current; either agent resumes from here)

Last updated: 2026-12-08 by Claude. Full record: [ENGINEERING_LOG.md](ENGINEERING_LOG.md).

## Repositories and branches (nothing pushed)
| repo | path | branch | HEAD |
|---|---|---|---|
| MiniInfer | `Desktop/claude/mininfer` | `eng/kvx-decode-2026-12-07` (from `1aa63b8`) | `17a6eef` (+ this file) |
| MiniInfer, Codex worktree | `Desktop/claude/mininfer-codex` | `eng/codex-cache-decode-ab` | `19d65e0` (merged into the branch above) |
| MiniInfer, bench helper | (worktree removed) | `tmp/bench-e24` = `c6c3397` + scenario | `39ad4de` |
| KVCacheX | `Desktop/claude/kvcachex` | `kvx/borrowed-runs` (from `kvx/coherent-system` `8071990`) | `bb2663a` (API at `05fbe49`) |

MiniInfer pins KVCacheX `05fbe490e52565bdca2d9d9c9205eebd243b050a`. **That commit exists only
locally** (and in this machine's `.cargo-home/git/db`, seeded by `git fetch` from the local
repo): a fresh clone or CI cannot build `--features kvcachex` until `kvx/borrowed-runs` is pushed
to github.com/SJ-Hariharan/KVCacheX. Push needs the owner's OK.

Never commit `mininfer/portfolio-audit.md`. Author `Hariharan <171236200+SJ-Hariharan@users.noreply.github.com>`,
no co-author trailer (user rule). No force-push; never push `main`.

## Commits this session
MiniInfer: `c6c3397` E24 Candle pool · `19d65e0` Codex cache-decode-ab · `c321a26` E25/E26 spans + f16 ·
`9391970` merge · `67f49a5` latency fix · `aed2b25` G-forwards fix + A/B scripts/results · `6f0ab22` pin + f16 results +
Windows script · `17a6eef` docs. KVCacheX: `05fbe49` read_runs · `bb2663a` progress.

## File ownership
No open assignments. Codex tasks 01/01b (bench scenario) and 02 (review) are complete.

## Verified (MEASURED pass/fail)
- KVCacheX: workspace tests, degenerate-hash tests, fmt, clippy `--all-features -D warnings`.
- MiniInfer at the pinned rev: fmt; tests + clippy `-D warnings` with no features (48 tests),
  `kvcachex` (60), `metal,kvcachex` (clippy); `kvcachex-cuda` type-checked with a stand-in nvcc.
  Real model: `tests/kvcachex.rs` 5/5 in quantized and exact modes (f16 test included).

## Must not be claimed
- Any end-to-end decode-speed change on a clean machine: all timings were taken while unrelated
  MaaduCare training used 1-3 cores and nearly all swap. Only in-model component times
  (attention, slot lookup), memory and token equality are supported.
- Anything on NVIDIA from this session (Kaggle: no token/CLI; Windows box not available).
- `scripts/windows/bench_paged_decode_ab.ps1` has never been executed (no PowerShell here).

## Next single bounded task
Clean-machine A/B (idle M1 or the Windows laptop):
`ROUNDS=3 GEN=64 scripts/eng/bench_paged_decode_ab.sh results/raw/<dir> "rayon=target/kvx/release/mininfer:MININFER_PAGED_POOL=rayon:f32" "candle=target/kvx/release/mininfer:MININFER_PAGED_POOL=candle:f32" "candle16=target/kvx/release/mininfer:MININFER_PAGED_POOL=candle:f16"`
then `python3 scripts/eng/summarize_paged_decode_ab.py results/raw/<dir>`. Acceptance: paged/native
ratio with Candle pool >= rayon pool beyond the spread at 1025/1985 (keep E24 and then delete the
`MININFER_PAGED_POOL` switch), or not (revert E24, record negative). Windows:
`powershell -ExecutionPolicy Bypass -File scripts\windows\bench_paged_decode_ab.ps1` (needs the
KVCacheX branch pushed first).
