# Codex task 01: CPU decode-only paired cache benchmark (`--scenario cache-decode-ab`)

Assigned by: Claude (engineering lead), 2026-12-07. Owner: Codex.
Worktree: `/Users/hariharan/Desktop/claude/mininfer-codex`, branch `eng/codex-cache-decode-ab`
(from 1aa63b8). Claude works in `/Users/hariharan/Desktop/claude/mininfer` on branch
`eng/kvx-decode-2026-12-07`. Do not edit anything in that checkout.

## Why

The KVCacheX paged decode path in MiniInfer (`--cache kvcachex`) is 13-27% slower than the
native contiguous cache at 512-1984 tokens of context (BENCHMARKS.md section 1). Claude is
changing the CPU paged attention kernel (`src/paged_attention.rs`) to fix that. To measure the
fix we need a benchmark that isolates **decode**. The existing `--scenario cache-ab` re-runs a
full prefill for every arm in every round; at 1984 tokens that is 8-17 s of prefill per arm
per round before 64 decode tokens, so most of the wall time is spent on something that is not
being compared, and the machine is currently shared with another heavy job (background load),
which makes long runs noisier. The existing Metal-only `--scenario decode-ab` already uses the
right design (prefill once, then repeat decode from an identical cache); generalise that idea to
cache comparisons on the CPU.

## What to build

A new bench scenario `cache-decode-ab` in `src/main.rs` (requires `--features kvcachex`; error
out cleanly without it, like `cache-ab`):

1. For each `--prompt-tokens` value `n`, and for each arm (native `contiguous`, `kvcachex`
   paged; the `kvcachexgather` arm is optional, include it only if it costs no extra design):
   build one `Session` per arm and prefill the same synthetic prompt **once** per arm (prefill is
   not timed for the comparison).
2. Each measured pair/round: for each arm, in an order that rotates per round, bring the cache
   back to exactly `n - 1` committed positions (truncate; it must be identical every round),
   then time a decode that recomputes the last prompt token as one single-token step and then
   generates `--gen-tokens` tokens greedily. Both arms therefore do identical work from an
   identical cache every round. `--warmup` rounds are discarded; `--runs` rounds are measured.
3. Report per arm and context: decode tok/s median and min-max over rounds, per-token decode
   latency p50 and p90 (pooled over all measured tokens of all rounds), and the KVCacheX adapter
   counters per token (`paged_attention_ns`, `slot_lookup_ns`) as `cache-ab` prints them. Write
   all per-round raw values to the `--out` JSON in the same report format (`write_report`), with
   the arm and round of every raw record.
4. Check correctness inside the benchmark: the generated token ids of every round of every arm
   must be identical to that arm's first round (decode from an identical cache is deterministic),
   and print whether the paged arm's tokens equal the native arm's tokens. Do not fail on a
   native-vs-paged mismatch (quantized mode can differ at near-ties, see docs/known-limitations.md
   "Numerics"), but report it; do fail on a within-arm mismatch across rounds.

Study how the existing code does truncation and prefix handling before choosing the API:
`Session`, `KvCache::truncate`, `KvxSeq::truncate` (src/kvx_adapter/mod.rs),
`bench_cache_ab` and the Metal `decode-ab` scenario in `src/main.rs`. If truncation of the
KVCacheX sequence cannot give an identical cache (for example because of block-granular
publication), say exactly why in your notes and use the closest correct alternative.

## Files you own

- `src/main.rs` (bench code only; do not change the existing scenarios' behaviour or output)
- `tests/cli.rs` (add a test that runs the new scenario on the synthetic fixture GGUF from
  `tests/common`, with `--features kvcachex`; look at how the existing CLI tests run `cache-ab`
  or `bench`, and gate it the same way)
- `docs/benchmark-methodology.md` (a short section for the new scenario)
- your notes file: `docs/dev-notes/codex-task-01-notes.md`

## Files you must NOT edit

`src/paged_attention.rs`, `src/kvx_adapter/*`, `src/kv_cache.rs`, `src/model.rs`,
`src/generate.rs` (Claude is changing the kernel and may touch the adapter). If you believe one
of them needs a change, write the exact proposed diff in your notes instead of applying it.

## Environment (read carefully)

- Before any cargo command: `source ./env.sh` (Homebrew rustup) and
  `export CARGO_HOME=/Users/hariharan/Desktop/claude/mininfer/.cargo-home` (pre-seeded registry;
  this worktree has no `.cargo-home` of its own). Always pass `--offline --locked`.
- Use your own target dir: `--target-dir target/codex` inside this worktree. Do not use
  `/Users/hariharan/Desktop/claude/mininfer/target`.
- Machine: M1 MacBook Air, 8 GB RAM, already under memory pressure from an unrelated job. Never
  run two cargo builds at once. Do not download anything. The model for a real run is at
  `/Users/hariharan/Desktop/claude/mininfer/models/smollm2-360m-instruct-q8_0.gguf` with
  tokenizer `/Users/hariharan/Desktop/claude/mininfer/models/tokenizer.json` (read-only).
- Tests: `cargo test --release --offline --locked --features kvcachex --target-dir target/codex`
  (default suite, no model needed) and `cargo clippy --offline --locked --features kvcachex
  --all-targets --target-dir target/codex -- -D warnings`, `cargo fmt --check`.
- One short real-model smoke run is enough (for example `--prompt-tokens 128,512 --gen-tokens 16
  --runs 2 --warmup 1 --max-ctx 1024`); do not run long benchmarks. Timings on this machine are
  currently contended; do not draw performance conclusions from them.

## Acceptance criteria

1. `cargo fmt --check`, clippy with `-D warnings` and the default test suite pass with
   `--features kvcachex` and without features.
2. The new CLI test passes and would fail if the scenario stopped producing both arms or the
   within-arm determinism check was removed.
3. The smoke run on the real model completes and its JSON contains per-round raw records for both
   arms; within-arm token determinism holds.
4. Existing scenarios' output is unchanged (diff review).
5. Commit your work on `eng/codex-cache-decode-ab` with a clear message. Git author must be
   `Hariharan <171236200+SJ-Hariharan@users.noreply.github.com>`; no co-author trailer. Do not
   push. Do not touch other branches.

## Report back (in `docs/dev-notes/codex-task-01-notes.md` and in your final message)

Commands run with their exit status, test results, the smoke-run table, the commit hash, any
design decision you made (truncation semantics), anything you could not verify, and any problem
you saw in code you were not allowed to edit.

## Stop condition

If truncation cannot give an identical cache for the KVCacheX arm without editing files you do
not own, stop after writing the proposed diff and the explanation in the notes, and commit what
works (the native arm alone is not acceptable as the finished scenario).

## Revision 01b (Claude, after reviewing your notes)

Your analysis is accepted: `KvxSeq::truncate` cannot restore an arbitrary length and prefix hits
are block-granular. You do not need truncation. Use prefix reuse and choose the context so the
block-granular hit is exactly `n - 1`:

- Require every `--prompt-tokens` value `n` to satisfy `n % block_size == 1` for this scenario
  (block size 16 by default: use for example 129, 513, 1025, 1985) and reject other values with a
  clear error that names the nearest valid lengths. Read the block size from the adapter
  (`KvxPool::block_size()` or the option that sets it), do not hard-code 16 if it is configurable.
- Per arm, one `Session` with `reuse_prefix = true` (`session_cfg(&a.m, true)`, `kvx_pool_contexts`
  as the existing scenario sets it). The first (warm-up) request prefills the whole prompt. Every
  later request uses the **same prompt token ids**: the native cache reuses the LCP (capped at
  `n - 1`, see `Session::generate`), KVCacheX reuses the `n - 1` tokens of its full published
  blocks. Both arms therefore recompute exactly the last prompt token and then decode.
- **Assert** in every measured round that `GenStats::reused_tokens == n - 1` for every arm; fail
  the benchmark otherwise (this is the check that the cache state is identical).
- Keep the rest of the task (rotation, warm-up, stats, determinism check, raw JSON, CLI test,
  methodology section). For the CLI test with the fixture model, pick a block-compatible `n`.
- Git: your sandbox cannot write the worktree's git metadata. **Do not commit.** Leave the changes
  in the working tree; Claude reviews and commits them with the required author.
