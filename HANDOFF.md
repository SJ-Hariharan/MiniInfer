# Handoff (keep current; either agent resumes from here)

Last updated: 2026-12-07 by Claude. Full record: [ENGINEERING_LOG.md](ENGINEERING_LOG.md).

## Repositories and branches
| repo | path | branch | HEAD | pushed? |
|---|---|---|---|---|
| MiniInfer (Claude) | `Desktop/claude/mininfer` | `eng/kvx-decode-2026-12-07` (from `1aa63b8`) | `c6c3397` E24 + uncommitted E25/E26 | no |
| MiniInfer (Codex) | `Desktop/claude/mininfer-codex` (worktree) | `eng/codex-cache-decode-ab` (from `1aa63b8`) | uncommitted (Codex sandbox cannot write git metadata; Claude commits) | no |
| KVCacheX | `Desktop/claude/kvcachex` | `kvx/borrowed-runs` (from `kvx/coherent-system` `8071990`) | `05fbe49` read_runs | no |

Never commit `mininfer/portfolio-audit.md` (personal). Commit author
`Hariharan <171236200+SJ-Hariharan@users.noreply.github.com>`, no co-author trailer (user rule).
No force-push; never push `main`.

## File ownership right now
- Claude: `src/paged_attention.rs`, `src/kvx_adapter/*`, `tests/kvcachex.rs`, `Cargo.toml`
  (half dep, KVCacheX pin), `ENGINEERING_LOG.md`, `HANDOFF.md`, KVCacheX repo.
- Codex: `src/main.rs` (bench code), `tests/cli.rs`, `docs/benchmark-methodology.md`,
  `docs/dev-notes/codex-task-01-*.md` (task 01b: `--scenario cache-decode-ab`).

## Build notes
- `source ./env.sh`; `--offline`. Until KVCacheX `kvx/borrowed-runs` is pushed and pinned, MiniInfer
  builds against it with
  `--config 'patch."https://github.com/SJ-Hariharan/KVCacheX".kvcachex.path="../kvcachex/crates/kvcachex"'`
  and **without** `--locked` (the patch changes Cargo.lock; do not commit that lock change).
- Codex: `codex exec -C <worktree> -s workspace-write --add-dir <mininfer>/.cargo-home ... < /dev/null`
  (without `< /dev/null` it blocks on stdin when run in the background).

## Verified so far (see log for numbers)
- KVCacheX: full workspace tests (both hash modes), fmt, clippy all-features: pass at `05fbe49`.
- MiniInfer with E24-E26 (local KVCacheX patch): lib tests 39/39; real-model `tests/kvcachex.rs`
  4/4 in both numeric modes; f16 accuracy test passes in quantized mode (exact mode running).

## Not verified / must not be claimed
- No timing of E24, E25 or E26 yet: the machine is loaded by an unrelated training job
  (`maaducare/.../train_embed.py`, 5.5 GB RSS) and swap is nearly full. Any timing must be an
  interleaved A/B and labelled "under load".
- Nothing NVIDIA: Kaggle has no token/CLI here (UNTESTED); Windows box not available yet.
- CUDA build of MiniInfer against the new KVCacheX rev not type-checked yet (needs the fake-nvcc
  clippy recipe in memory/notes).

## Next single bounded task
Review and commit Codex's `cache-decode-ab` (diff review, fmt/clippy/tests), merge it into
Claude's branch, then run the interleaved decode A/B: binary `c6c3397`-equivalent saved at
`/private/tmp/claude-501/s/697304859130/scratchpad/mininfer-e24` with
`MININFER_PAGED_POOL=rayon` (pre-E24 behaviour) vs `candle` vs the E25 build, contexts
513/1025/1985, f32 KV; then f16 KV (E26) vs native f16. Acceptance: paged decode gap vs native
reduced beyond the run-to-run spread, identical tokens within each arm.
