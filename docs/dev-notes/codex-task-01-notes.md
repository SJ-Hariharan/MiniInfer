# Codex task 01 notes: cache decode A/B

Status: implemented per Revision 01b. Changes are uncommitted as requested.

## Implementation and design

Added `--scenario cache-decode-ab` with contiguous and KVCacheX arms. Each arm owns one
prefix-reusing `Session`; the initial request populates its cache, then identical prompt requests
are interleaved in alternating arm order. The active KVCacheX block size is read from
`Session::cache().stats_json()`. Prompt length must be one greater than a block boundary, so the
KVCacheX prefix index can hit exactly `n - 1`; invalid lengths report the adjacent valid lengths.
Every warm-up and measured request asserts `reused_tokens == n - 1`. Every arm's token sequence is
checked against its first round, and native/paged token equality is reported without failing on a
cross-arm mismatch.

The report includes a record for each arm and round (including warm-ups), measured decode
throughput, latency summaries, adapter-counter deltas normalized per decode-work token, plus the
standard report envelope. The counters are deltas from immediately before each request because the
adapter exposes cumulative session counters. `decode` work counts the recomputed final prompt token
plus all requested generated tokens. Latency values divide each measured request's wall time by
that work-token count and pool those per-token values for p50/p90.

The CLI test uses the 17-token fixture prompt (block size 16), checks both arms, exact 16-token
reuse, and each round's within-arm determinism flag. Added scenario methodology to
`docs/benchmark-methodology.md`.

## Commands and verification

Cargo commands used the required setup (`source ./env.sh` and
`export CARGO_HOME=/Users/hariharan/Desktop/claude/mininfer/.cargo-home`) and
`--offline --locked`; builds used `--target-dir target/codex`.

| Command | Exit | Result |
|---|---:|---|
| `cargo fmt --check` | 0 | Formatting clean. |
| `cargo clippy --offline --locked --features kvcachex --all-targets --target-dir target/codex -- -D warnings` | 0 | Passed on final source. |
| `cargo clippy --offline --locked --all-targets --target-dir target/codex -- -D warnings` | 0 | Passed on final source. |
| `cargo test --release --offline --locked --features kvcachex --target-dir target/codex` | 0 | 35 library tests, 1 binary test, 6 CLI tests (including the new scenario), and 14 fixture-model tests passed. Model-dependent tests were ignored as marked. |
| `cargo test --release --offline --locked --target-dir target/codex` | 0 | 27 library tests, 1 binary test, 5 CLI tests, and 14 fixture-model tests passed. Model-dependent tests were ignored as marked. |
| `cargo build --release --offline --locked --features kvcachex --target-dir target/codex` | 0 | Feature-enabled release binary built for smoke run. |
| `./target/codex/release/mininfer bench --scenario cache-decode-ab --model /Users/hariharan/Desktop/claude/mininfer/models/smollm2-360m-instruct-q8_0.gguf --tokenizer /Users/hariharan/Desktop/claude/mininfer/models/tokenizer.json --prompt-tokens 129,513 --gen-tokens 16 --runs 2 --warmup 1 --max-ctx 1024 --out target/codex/cache-decode-smoke.json` | 0 | Completed; 12 raw records (3 rounds × 2 arms × 2 contexts), 8 measured. Both arms reused exactly `n - 1`; within-arm determinism held; native and paged output matched at both contexts. |
| Python JSON inspection of `target/codex/cache-decode-smoke.json` | 0 | Confirmed block size 16, both arms/contexts, 12 records, 8 measured, exact reuse, determinism and cross-arm equality. |

Intermediate attempts and fixes: the initial `cargo fmt --check` exited 1 before `cargo fmt` was
run; its formatting changes were applied. The first feature clippy compile exited 101 because
`GenStats` is not deserializable; the unnecessary JSON round trip was removed. A later feature
clippy exited 101 on `clippy::map_clone`; using `.cloned()` fixed it. The first feature release
test exited 101 because the CLI test expected lowercase raw arm names; raw enum names are
`Contiguous` and `Kvcachex`, and the corrected test passed in the final run. The first smoke binary
invocation exited 1 because the no-feature test run had left the release executable without
KVCacheX; an explicit feature-enabled release build fixed that, and the recorded smoke run above
then exited 0.

## Smoke results

Decode tok/s counts the recomputed prompt token and 16 generated tokens. Latency is in ms per
decode-work token. Adapter counters are ns per decode-work token; contiguous has no adapter and is
shown as zero. The host was contended, so these values are a smoke result, not a performance
conclusion.

| Prompt tokens | Arm | Decode tok/s median (min–max) | Latency p50 / p90 ms | Paged attention ns/token | Slot lookup ns/token | Native tokens equal paged |
|---:|---|---:|---:|---:|---:|---|
| 129 | contiguous | 5.70 (3.87–7.54) | 195.627 / 258.540 | 0 | 0 | yes |
| 129 | kvcachex | 6.75 (4.99–8.51) | 159.048 / 200.564 | 57,807,619 | 162,894 | yes |
| 513 | contiguous | 6.22 (5.02–7.42) | 167.027 / 199.291 | 0 | 0 | yes |
| 513 | kvcachex | 3.21 (3.06–3.36) | 312.079 / 326.339 | 131,966,155 | 675,104 | yes |

JSON output: `target/codex/cache-decode-smoke.json` (under the ignored build target directory).
Existing scenarios were not changed intentionally; I reviewed the diff and the new scenario dispatch,
but did not run a before/after output comparison for those scenarios.

## Commit

Not created, per Revision 01b. No commit hash.
