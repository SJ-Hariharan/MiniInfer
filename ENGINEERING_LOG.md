# Engineering log: KVCacheX + MiniInfer (Claude lead, Codex partner)

Started 2026-12-07. Evidence labels: **MEASURED** (numbers below, raw files named),
**OBSERVED** (seen but not quantified), **UNTESTED** (not run). Append-only; newest entry last.
The resumable summary is [HANDOFF.md](archive/agent-notes/HANDOFF.md).

## Environment

| item | value |
|---|---|
| machine | MacBook Air M1 (4P + 4E cores), 8 GB RAM, macOS 15.5 (24F74) |
| free disk at start | 31 GiB on the data volume |
| toolchain | rustc / cargo 1.99.1 (Homebrew rustup, `rust-toolchain.toml`), project-local `.cargo-home`, `--offline --locked` |
| Candle | 0.11.1 (crates.io) |
| model | `models/smollm2-360m-instruct-q8_0.gguf`, sha256 `48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201` (matches `scripts/fetch_model.sh`); `models/tokenizer.json` |
| other local models | Llama-3.2-1B-Instruct Q8_0, SmolLM2 Q4_K_M requant, an MLX SmolLM2 copy (not used here) |
| build | `cargo build --release --locked --offline --features kvcachex --target-dir target/kvx` (release profile has debuginfo) |
| threads | MiniInfer default on M1: 4 (performance cores); Candle `BarrierPool` = 3 workers + caller, rayon global pool = 4 |
| GPU, NVIDIA | none on this machine. Windows RTX 4070 laptop: available "later" per user. Kaggle: no `~/.kaggle` token, no `kaggle` CLI (UNTESTED, blocked) |
| Codex | `codex-cli 0.173.0`, logged in (ChatGPT). Invoked with `codex exec -C <worktree> -s workspace-write`. The Claude Code Codex plugin's shared broker socket was stale, so the CLI is called directly |

**Machine load (important for every timing in this log).** From the start of the session an
unrelated job was running: `maaducare/ml/muzzle/train_embed.py` (about 1.5 cores, 5.5 GB RSS,
started about 2 h before this session), plus a Docker/Virtualization VM (about 2 GB). Swap in
use: 8.0 of 9.2 GB. It is not ours and was left alone. Consequence: absolute numbers are 2-3x
worse than the clean-machine numbers in BENCHMARKS.md (for example native decode at 128 tokens:
28.8 tok/s now vs 88.9 tok/s on 2026-11-29), so only **interleaved, same-process or
same-session A/B comparisons** are used for decisions below, and they are labelled as taken
under load.

## Starting state (2026-12-07)

### MiniInfer (`Desktop/claude/mininfer`)
- Branch at start: `miniinfer/gpu-lab-2026-12-07` @ `1aa63b8` (pushed). Untracked:
  `portfolio-audit.md` (personal, never commit). Work branch: `eng/kvx-decode-2026-12-07`
  (Claude), `eng/codex-cache-decode-ab` in worktree `Desktop/claude/mininfer-codex` (Codex).
- Supports (traced in code, and per earlier measured logs E1-E23): dense `llama` GGUF only;
  own forward pass (RMSNorm, RoPE incl. llama3 `rope_freqs`, GQA without replication, SwiGLU)
  over Candle tensors and quantized matmuls; CPU, Metal (verified), CUDA (Kaggle T4, RTX 4070;
  one quantized-mode test over bound); f32/f16 contiguous KV cache with K pre-transposed on
  CPU; session prefix reuse (LCP); chunked prefill; greedy/seeded sampling; perplexity within
  0.002-0.11% of llama.cpp on two models; batch engine (iteration-level batched decode).
- Does not support: other architectures, Jinja chat templates, a server, preemption, fused CPU
  attention, CUDA graphs.

### KVCacheX (`Desktop/claude/kvcachex`)
- Branch `kvx/coherent-system` @ `8071990` (pushed); untracked `docs/audit-2026-12-01.md`,
  `results/candle-kv-variants/raw/`. Library: block pool with free/LRU queue, exact
  token-verified prefix index, sequence manager (append/fork/CoW/release), CPU storage
  (f32; on this branch also f16/bf16 and int8), CUDA storage, CPU `attend`, host offload tier.
  No model compute of its own.

### Is KVCacheX used by MiniInfer today? Yes, optionally.
- `--features kvcachex`, `--cache kvcachex`. Pinned to KVCacheX `d873ebb` (git dependency), not
  to the newer `kvx/coherent-system` branch. The adapter (`src/kvx_adapter/mod.rs`) stores every
  layer's K/V in a shared `PagedKvCache<CpuKvStorage>` (f32), reuses prefixes across requests
  through KVCacheX's prefix index, and at decode (s = 1) calls MiniInfer's own CPU paged
  attention kernel (`src/paged_attention.rs`) on zero-copy row slices
  (`PagedKvCache::read` per position per layer). Prefill attention uses a dense gather.
- Recorded effect (BENCHMARKS.md, clean machine, 2026-11-29): alternating long prefixes, TTFT
  16-24x lower than no reuse (the use case); but **decode is 13%, 19% and 27% slower than the
  native cache at 512, 1024 and 1984 tokens**, cause unknown. The per-layer microbenchmark
  showed the paged kernel at parity or faster, which did not predict the in-model result.

## Opportunity ranking (initial, 2026-12-07)

| # | opportunity | expected end-to-end benefit | risk | verifiable here? |
|---|---|---|---|---|
| 1 | Close the paged-decode gap (13-27% decode at 512-1984 tokens) | removes the main cost of the KVCacheX use case | low (kernel-local) | yes, CPU A/B |
| 2 | f16 KV storage in the KVCacheX path (KVCacheX `coherent-system` has f16 storage) | halves KV memory and attention bytes; native default fair-bench uses f16 | medium (pin bump, kernel needs f16 rows) | yes |
| 3 | Per-position slot lookups in `attend` (about 1 ms/token at 1984, 4% of attention) | small | low | yes |
| 4 | Windows CPU 24-thread slowness | large on that machine | unknown | no (UNTESTED; needs the Windows box) |
| 5 | CUDA decode per-token overhead (~90 vs ~350 tok/s llama.cpp) | large on NVIDIA | high (graphs/kernels) | no (no GPU) |

Not chosen: custom NEON intrinsics, paged prefill attention, new abstractions (no evidence they
pay off).

## Entries

### L1. Baseline attempt, `cache-ab`, unchanged 1aa63b8 (2026-12-07), aborted
Command: `target/kvx/release/mininfer bench --model models/smollm2-360m-instruct-q8_0.gguf
--scenario cache-ab --prompt-tokens 128,512,1024,1984 --gen-tokens 64 --runs 3 --warmup 1
--max-ctx 2048`. Only the 128-token cell completed before it was stopped:
native 28.80 tok/s (15.11-44.07), paged 35.53 (17.40-46.05), gather 25.15 (20.02-30.02).
Ranges overlap completely: under the background load this scenario (full prefill per arm per
round) is too slow and too noisy. Raw: `results/raw/eng-loop-2026-12-07/baseline_cache_ab_cpu.txt`.
Action: Codex task 01 builds a decode-only paired scenario (prefill once per arm, repeat decode
from an identical truncated cache).

### L2. Profile of in-model decode at 1984 tokens (OBSERVED, under load)
`sample` for 8 s on `bench --cache kvcachex|contiguous --prompt-tokens 1984 --gen-tokens 400`
(samples mostly in decode for the paged run, partly prefill). Top of stack, paged arm:
`__psynch_cvwait` 14059, `semaphore_wait_trap` 6675, **Candle `BarrierPool` worker loop 6095**,
paged-attention task closure 4421, `swtch_pri` 3706, q8_0 matmuls 2709 + 2701, `expf` 804,
`BarrierGuard::drop` 827. Native arm: BarrierPool loop 5812, q8_0 matmuls 3838 + 2237,
`swtch_pri` 1969.
Reading: Candle 0.11.1 runs quantized matmuls on its own persistent `BarrierPool`
(`candle_core::utils`, 3 workers + caller), whose workers **busy-spin 25 000 iterations**
before parking after each op (`DEFAULT_BARRIER_POOL_SPIN_LIMIT`). MiniInfer's paged kernel runs
on **rayon's global pool** (4 more workers). During paged attention up to 8 runnable threads
share 4 P-cores, and the higher `swtch_pri` count (3706 vs 1969) fits that. The native path's
attention is small Candle/gemm matmuls and is less exposed. This also explains why the isolated
microbenchmark (no BarrierPool activity, 8 threads) did not predict the in-model result.
Microbenchmark under load (`kvx_ops_bench --cold --layers 32`, 60 reps): paged 1313 us vs
contiguous 929 us at L = 2048 with 4 rayon threads, 811 vs 897 us with 8: the paged kernel
scales with threads, the native one barely does.

### E24. Run the paged kernel on Candle's BarrierPool (Claude), in progress
- Hypothesis: the paged decode gap is mostly thread oversubscription between rayon's pool and
  Candle's spinning BarrierPool. Running the split-K tasks on `barrier_pool().execute_chunked`
  (public API; the workers are already awake, no extra threads) should remove most of the gap.
- Change: `src/paged_attention.rs` only; task body unchanged; results collected through
  `OnceLock` slots (no `unsafe`). Temporary switch `MININFER_PAGED_POOL=rayon|candle` (default
  candle) for same-binary A/B; to be removed after the decision.
- Correctness: library tests (35) pass with both pools, including the dense-reference test and
  the adapter's paged-vs-gathered test.
- Acceptance: paged decode within noise of native at 512-1984 tokens, or a clear improvement of
  the paged arm vs the rayon pool in an interleaved A/B; no change in generated tokens (paged
  arm, both pools, identical cache). Rollback: if no improvement beyond the run-to-run spread,
  revert to rayon and record a negative result.
- Benchmark: Codex's `cache-decode-ab` scenario, both pools interleaved by process, after
  Codex's builds finish (no benchmark while a build runs).

### Codex task 01 (assigned 2026-12-07)
Packet: `archive/agent-notes/dev-notes/codex-task-01-cache-decode-ab.md` on branch `eng/codex-cache-decode-ab`.
Owner: Codex. Files: `src/main.rs` (bench code), `tests/cli.rs`, `docs/benchmark-methodology.md`.
Status: running.

### KVCacheX change K1: borrowed block-run reads (Claude), committed `05fbe49` on `kvx/borrowed-runs`
- Why: MiniInfer's `attend` did one `PagedKvCache::read` (slot lookup + bounds checks) per position
  per layer (L x 32 per token), and `read` is f32-only, so f16 storage could not be attended in
  place.
- Change: `SlotsRef` (borrowed f32 or F16/BF16 codes), `CpuKvStorage::read_slots_ref`,
  `PagedKvCache::<CpuKvStorage>::read_runs(seq, layer, range) -> Vec<KvRun>` (one block-table
  walk). Branch from `kvx/coherent-system` @ `8071990`.
- Tests: `crates/kvcachex/tests/read_runs.rs` (3 tests, all formats, CoW, errors); mutation
  (all runs read the first block) fails 2/3. Full workspace tests, `degenerate-hash` mode,
  fmt, clippy `--all-features -D warnings`: pass (MEASURED pass/fail).

### E25. Kernel input as block spans (Claude), implemented, tests pass, not yet timed
- `paged_attention_cpu(shape, q, spans: &[KvSpan], scale)`: spans of consecutive positions
  (`Rows::F32|F16|BF16`), split-K tasks = (KV head, group of whole spans of about 64 positions).
  Half rows converted per row (64 values) with `half`'s slice conversion (NEON fp16 on M1).
- Adapter: `attend` uses `read_runs` (one call per layer instead of L lookups).
- Tests: kernel vs f64 dense reference for span lengths {16, 1, ragged 4/16/3, 100, 63/2}, all
  three formats, trailing ignored positions (`spans_of_any_length_and_format_match_the_reference`,
  error < 1e-5); library suite 39/39; real-model `tests/kvcachex.rs` 4/4 in quantized and exact
  (`CANDLE_DEQUANTIZE_ALL=1`) modes, including teacher-forced logits and stored K/V against the
  uncached reference at prompt lengths 1, 15, 16, 17, 47, 130.

### E26. f16 KV storage in the KVCacheX path (Claude), implemented
- `--kv-dtype f16 --cache kvcachex` was rejected ("f32 K/V only"). Now host pools store F16
  (KVCacheX `CpuKvStorage::try_with_format`), halving the pool: a pool of N contexts costs half
  the bytes, i.e. twice as many cached prefixes fit the same budget. CUDA storage stays f32
  (rejected with a clear error); BF16 rejected (the native cache has no BF16 either).
  Unrepresentable values (|x| > 65504) are rejected by KVCacheX's checked encode (the write
  fails, nothing is stored) where the native f16 cache would store inf.
- Tests: adapter unit tests (f16 pool is exactly half the bytes; stored K equals the f16
  rounding of the input; paged f16 attention equals attention over the decoded gather within
  1e-5 on every layer; unrepresentable write rejected, later valid write correct; BF16 rejected).
  Real model (`f16_kvcachex_is_as_accurate_as_native_f16`, teacher-forced 20 steps): quantized
  mode, prompt 130, logit error vs the f32-KV native cache: native f16 max 0.901 / mean 0.0938,
  KVCacheX f16 max 0.943 / mean 0.0976; confident argmax agree 14/14 for both (MEASURED).
  Exact mode (`CANDLE_DEQUANTIZE_ALL=1`), prompt 130: native f16 max 0.144 / mean 0.00874,
  KVCacheX f16 max 0.0193 / mean 0.00154; argmax agree 21/21 both (MEASURED). The KVCacheX f16
  path is closer to f32 KV because it attends in f32 over the f16-rounded values, while the
  native f16 path multiplies in f16. (The 17-token case runs in the same test and passes; its
  printed line was interleaved with test-harness output and not captured.)

### Codex task 01/01b result (reviewed by Claude), commit `19d65e0` (Codex), fixes in the two commits after the merge
- 01: Codex stopped correctly at the stop condition (KVCacheX sequences cannot be truncated to
  an arbitrary length; prefix hits are block-granular) and proposed an upstream API. Claude's
  revision 01b: use prompt lengths n = 1 (mod block size) so the block-granular hit is exactly
  n - 1, with no new API. Codex implemented it (fmt, clippy, tests with and without
  `kvcachex`, real-model smoke run: exact n - 1 reuse, deterministic tokens, native = paged
  tokens at 129 and 513).
- Claude review findings, fixed by Claude: (1) per-token latency p50/p90 were the request mean
  repeated G+1 times -> real per-step timestamps from the token callback, raw
  `step_latencies_ms`; (2) Codex review P2 (below): throughput divisor.
- Process note: Codex's sandbox cannot write the worktree's git metadata, and `codex exec` in
  a background shell blocks on stdin unless given `< /dev/null` (cost one idle run).

### Codex task 02: adversarial review of E24-E26 and K1 (read-only), `archive/agent-notes/dev-notes/codex-task-02-review.md`
- P2 (confirmed by Claude in `generate.rs`): a warm request runs G forwards, not G+1, so
  `cache-decode-ab` overstated tok/s by (G+1)/G (3.1% at G = 32) and understated per-token
  counters. Fixed (divisor = generated tokens). The ratio metric was unaffected; the summary
  below rescales the earlier raw values by G/(G+1).
- Checked and found fine (by reading): span grouping/clipping, causal limits for s > 1, merge
  order determinism across pools, f16/bf16 row offsets, zero-length spans, BarrierPool
  re-entrancy (nested calls run inline) and panic propagation, f16 byte accounting, CUDA path
  untouched, `read_runs` errors/poison/boundaries/overflow, test non-tautology, benchmark
  arm fairness. Not covered: CUDA compile, bitwise cross-pool equality as an explicit test.

### E24/E25 measurement (MEASURED, under heavy background load), 2026-12-08 00:00-00:26
- Script `scripts/eng/bench_paged_decode_ab.sh` (3 rounds, configs rotated), each process
  `--scenario cache-decode-ab --prompt-tokens 513,1025,1985 --gen-tokens 32 --runs 3
  --warmup 1 --kv-dtype f32`; summary `scripts/eng/summarize_paged_decode_ab.py <dir> --legacy-g1`. Raw:
  `results/raw/eng-loop-2026-12-07/decode_ab_f32/`. Binaries: e24* = `tmp/bench-e24`
  (`c6c3397` + scenario + latency fix) with `MININFER_PAGED_POOL=rayon|candle`; e25spans =
  `eng/kvx-decode-2026-12-07` working tree (spans, Candle pool), KVCacheX `05fbe49`.
- Load during the run: two MaaduCare training processes (~1.2 cores, ~6 GB), swap 9-10 GB of
  11 GB. Absolute speeds are 4-15x below the clean-machine numbers in BENCHMARKS.md.
- Tokens: in every process, paged tokens equal native tokens at all three contexts, and each
  arm's tokens are identical across rounds.

| config | ctx | pairs | native tok/s | paged tok/s | paged/native | paged attn ms/tok | lookup ms/tok |
|---|---:|---:|---|---|---|---|---|
| e24candle | 513 | 9 | 13.11 [5.78-21.07] | 22.12 [13.65-29.45] | 1.73 [1.12-2.36] | 12.3 [8.5-16.0] | 0.661 [0.577-0.734] |
| e24rayon | 513 | 9 | 15.29 [7.51-22.26] | 16.10 [5.44-24.81] | 0.86 [0.64-1.88] | 22.9 [15.5-63.2] | 0.628 [0.513-1.486] |
| e25spans | 513 | 9 | 16.44 [15.41-21.23] | 22.10 [13.08-30.31] | 1.36 [0.85-1.63] | 11.3 [9.4-15.6] | 0.056 [0.037-0.225] |
| e24candle | 1025 | 9 | 11.67 [5.16-18.84] | 14.37 [5.51-25.53] | 1.11 [0.71-2.24] | 24.0 [17.3-37.6] | 1.297 [1.128-1.971] |
| e24rayon | 1025 | 9 | 11.00 [3.18-17.73] | 10.42 [5.84-26.54] | 0.98 [0.59-3.28] | 39.3 [21.6-62.4] | 1.240 [0.874-1.623] |
| e25spans | 1025 | 9 | 14.22 [8.18-17.28] | 17.03 [8.00-24.08] | 1.12 [0.70-1.97] | 21.4 [15.1-35.3] | 0.099 [0.052-0.140] |
| e24candle | 1985 | 9 | 5.94 [3.74-7.95] | 7.25 [4.56-18.03] | 1.29 [0.65-2.95] | 57.5 [32.5-126.8] | 2.830 [1.981-3.541] |
| e24rayon | 1985 | 9 | 7.32 [3.20-13.24] | 8.32 [4.95-13.48] | 1.20 [0.52-2.96] | 64.8 [44.3-105.3] | 2.256 [2.011-2.612] |
| e25spans | 1985 | 9 | 10.52 [4.13-13.99] | 8.94 [5.13-18.80] | 0.92 [0.66-2.16] | 50.8 [29.5-83.7] | 0.162 [0.095-0.316] |

  Reading. (a) Slot lookups: E25 removes 91-94% of lookup time (deterministic work reduction:
  one block-table walk per layer instead of one lookup per position). (b) In-model paged
  attention time per token: Candle pool vs rayon pool, medians 12.3 vs 22.9 ms (513), 24.0 vs
  39.3 ms (1025), 57.5 vs 64.8 ms (1985); the ranges overlap at 1025 and 1985. Spans + Candle
  pool: 11.3 / 21.4 / 50.8 ms. This is a component time measured inside real inference, not
  end-to-end. (c) End-to-end paged/native ratio: the spread (for example 0.52-2.96) is far too
  wide to support any decode-speed claim in either direction; under this load the paged arm is
  often faster than native, which says more about how the two paths degrade under contention
  than about a clean machine. **The clean-machine end-to-end decode gap (13-27%, 2026-11-29)
  is therefore neither confirmed closed nor reopened: UNTESTED on a clean machine.**
- Decision: keep E24 and E25. E25 is a deterministic work reduction and is required for f16
  storage (E26); E24 halves in-model attention time at 513 tokens under contention with no
  correctness cost (kernel output order is fixed, tokens identical). Keep the
  `MININFER_PAGED_POOL` switch until a clean-machine A/B is run (Windows box or idle M1), then
  remove it.

### E26 measurement: f16 vs f32 KV (MEASURED, under heavy background load), 2026-12-08
- Same script, configs `kv32` / `kv16` (span kernel, Candle pool, `--kv-dtype f32|f16`; native
  arm at the same dtype), 3 rounds rotated, G = 32 (divisor fixed). Raw:
  `results/raw/eng-loop-2026-12-07/decode_ab_f16/`.

| config | ctx | pairs | native tok/s | paged tok/s | paged/native | paged attn ms/tok | lookup ms/tok |
|---|---:|---:|---|---|---|---|---|
| kv16 | 513 | 9 | 17.33 [6.78-45.64] | 22.35 [11.80-40.30] | 1.39 [0.52-3.55] | 10.9 [6.4-15.8] | 0.041 [0.032-0.109] |
| kv32 | 513 | 9 | 14.45 [9.70-17.64] | 19.27 [12.08-28.87] | 1.52 [0.72-2.46] | 12.7 [10.4-20.5] | 0.065 [0.045-0.083] |
| kv16 | 1025 | 9 | 12.13 [5.86-27.64] | 17.54 [10.80-27.91] | 1.48 [1.01-2.80] | 19.0 [13.7-24.6] | 0.082 [0.046-0.123] |
| kv32 | 1025 | 9 | 12.08 [3.01-26.66] | 11.38 [7.26-22.79] | 1.10 [0.62-2.42] | 32.0 [14.4-39.1] | 0.131 [0.072-0.197] |
| kv16 | 1985 | 9 | 12.85 [6.72-23.53] | 15.27 [6.16-20.63] | 1.16 [0.71-1.62] | 30.9 [26.2-53.1] | 0.129 [0.098-0.221] |
| kv32 | 1985 | 9 | 8.77 [2.69-13.42] | 8.24 [5.98-12.00] | 1.21 [0.70-2.95] | 52.8 [41.2-84.0] | 0.159 [0.111-0.260] |

- KV memory (deterministic, from the bench's `kv_allocated_bytes`, max_ctx 2033): KVCacheX pool
  **80.0 MiB f16 vs 160.0 MiB f32**; native 79.4 / 158.8 MiB. Used bytes identical between
  KVCacheX and native at each context (21.25 / 41.25 / 78.75 MiB f16 at 513 / 1025 / 1985).
- Tokens: paged = native in every process at every context, f16 and f32.
- In-model paged attention per token, f16 vs f32: 10.9 vs 12.7 ms (513), 19.0 vs 32.0 ms (1025),
  30.9 vs 52.8 ms (1985); ranges disjoint at 1985 (26.2-53.1 vs 41.2-84.0). Fits the halved
  bytes per row (the kernel is memory-bound at long context). End-to-end ratios again too
  noisy for a decode-speed claim.
- Decision: keep E26. It doubles the number of cached prefixes per byte (the KVCacheX use case),
  is at least as accurate as the native f16 cache (exact mode: 7x closer to f32 KV), and does
  not slow attention.

## Status at end of session 1 (2026-12-08)
- Updated ranking: (1) clean-machine end-to-end A/B of E24-E26: blocked by machine load
  (not ours), scripts ready; (2) push KVCacheX `kvx/borrowed-runs` so the pin is fetchable:
  needs owner approval; (3) Windows CPU 24-thread slowness: new hypothesis from L2, the same
  oversubscription (Candle BarrierPool with 23 spinning workers + rayon's 24 for softmax/RMSNorm/
  RoPE ops) on 8P+16E cores; test there with `CANDLE_BARRIER_POOL_SPIN_LIMIT` and `--threads`
  sweeps (UNTESTED); (4) KVCacheX-path prefill gather (3.45 ms/token amortised at 1984): not
  started; the span kernel is not competitive with matmul for many queries, so no change is
  justified without a measurement; (5) CUDA decode per-token overhead: needs a GPU.
- Rejected/not done: no NEON intrinsics or new abstractions (no evidence they pay off before the
  clean A/B); the `MININFER_PAGED_POOL` switch stays only until that A/B decides E24.

## Session 2 (2026-12-08, Claude lead; branch `eng/perf-2026-12-08` from `821f6dd`)

Machine: the MaaduCare training jobs of session 1 had ended; the M1 was idle apart from the
Claude desktop app (load and swap are recorded beside every raw result). KVCacheX work is on
`kvx/splitk-attention` (from `bb2663a`), pinned by MiniInfer at `38fbc1e`.

### E24 decision: idle-machine paired A/B (MEASURED), 2026-12-08 10:17-10:31
- `ROUNDS=3 GEN=64 scripts/eng/bench_paged_decode_ab.sh`, four arms rotated per round, each a
  process running `--scenario cache-decode-ab` at 513/1025/1985 tokens (native contiguous vs
  KVCacheX paged, alternating inside the process, 9 pairs per cell). Raw, binaries' sha256 and
  arm definitions: `results/raw/eng-loop-2026-12-08/decode_ab_idle/` (README.md, SUMMARY.md).

| arm | paged/native 513 | 1025 | 1985 | paged attn ms/tok at 1985 |
|---|---|---|---|---|
| base (39ad4de: rayon pool, per-position lookups) | 0.85 [0.71-0.97] | 0.85 [0.83-0.90] | 0.81 [0.74-0.82] | 24.0 |
| rayon (821f6dd, `MININFER_PAGED_POOL=rayon`) | 0.90 [0.65-1.06] | 0.85 [0.78-0.97] | 0.84 [0.78-0.89] | 23.7 |
| candle (E24, f32 KV) | 1.29 [1.26-1.31] | 1.27 [1.23-1.41] | 1.23 [1.18-1.28] | 14.0 |
| candle16 (E24 + E26 f16 KV; native at f16 too) | 1.21 [1.13-1.61] | 1.11 [1.06-1.23] | 1.06 [0.97-1.26] | 10.7 |

- Absolute decode at 1985 tokens: paged 31.1 (base) -> 45.1 (candle, f32) -> 53.1 tok/s (f16);
  native 36.6 (f32) / 49.4 (f16). Slot lookups 1.07 -> 0.044 ms/token (E25).
- Tokens: paged = native in all 36 (process, context) pairs.
- Decision: **keep E24**; ranges disjoint from rayon at every context. The
  `MININFER_PAGED_POOL` switch and the rayon task pool were removed (`414d3de`). The
  13-27% paged decode deficit of 2026-11-29 is closed and reversed on this machine: the paged
  path now decodes 1.23-1.29x faster than native f32 matmul attention, because the split-K
  kernel on the already-spinning BarrierPool beats Candle's three-op attention (see E27).

### E28: fused QKV and gate/up projections (MEASURED: neutral on CPU), 2026-12-08
- Change (`384d516`): at load, Q/K/V weights (and gate/up) of the same GGML type and width are
  concatenated by rows into one `QMatMul` (raw block bytes, no requantization), and the outputs
  are narrowed. 3 -> 1 and 2 -> 1 matmul launches per layer; on CPU the same rows are computed.
  `MININFER_FUSED_PROJ` selects it (default decided below); `LoadReport.fused_projection_layers`
  reports it.
- Correctness: `fused_projections_match_separate_projections`: max |dlogit| 0 on F32 and Q8_0
  fixtures (each output element is the same dot product).
- CPU A/B (`results/raw/eng-loop-2026-12-08/fusion_ab_cpu/`, 4 rounds rotated, 4 runs each):
  decode fused/split 0.95 [0.90-1.05] (128), 0.99 [0.89-1.02] (512), 1.02 [0.99-1.03] (1024);
  prefill 0.95 / 0.99 / 1.00, every range containing 1.0. Tokens identical.
- Reading: no CPU effect, as expected (Candle's CPU qmatmul already parallelises over rows; the
  launch count matters only on GPUs). The motivation is the CUDA per-token overhead (about 37
  launches per layer on the RTX 4070, B below), which cannot be measured here.
- Metal A/B (`results/raw/eng-loop-2026-12-08/fusion_ab_metal/`, 4 rounds rotated, f16 KV, run
  outside the sandbox): **prefill 0.80 / 0.77 / 0.77 / 0.78** at 128 / 512 / 1024 / 2048 tokens
  (ranges 0.76-0.80, disjoint from 1.0), decode 1.00-1.01. Tokens identical.
- Decision: **off by default** (`MININFER_FUSED_PROJ=1` opts in). It does not help where it can
  be measured (CPU neutral, Metal prefill 20-23% slower) and its only rationale, the CUDA launch
  count, is UNTESTED. The cause of the Metal slowdown was not investigated (non-contiguous
  narrowed outputs forcing copies, or a different qmatmul kernel for the wider output).

### E29: mixed-request scheduling (MEASURED; opt-in, serial stays default)
- `BatchConfig.schedule`: `serial` (old: admit, prefill a whole prompt, then decode),
  `chunked:N` (prefill in chunks of at most N tokens between decode steps, decode-prioritised),
  `mixed:N` (one forward per iteration over all decode rows plus up to N prompt tokens:
  `LlamaModel::forward_mixed`, per-row RoPE positions, per-segment causal masks and caches; the
  prefill allowance shrinks as the decode batch grows, never below N/8).
- Correctness: `forward_mixed_matches_per_sequence_forwards` (max |dlogit| 1.9e-6 F32, 0 Q8_0);
  `chunked_and_mixed_schedules_match_serial`: tokens equal serial in exact mode. In quantized
  mode only completion is asserted and agreement printed, the same policy as the existing
  `model_correctness::chunked_prefill_matches_single_shot`: Candle's CPU Q8 path picks a
  repacked kernel by row count, so a chunked prompt is not bit-identical to a whole one.
- New bench `--scenario mixed-load` (decoder inter-token gaps p50/p99/max, arrival TTFT,
  generated tok/s over wall time, token equality across schedules).
- Measured (`results/raw/eng-loop-2026-12-08/mixed_load_cpu/`, README there): 4 decoders (256
  prompt, 96 generated) plus 4 arrivals (768 prompt) every 500 ms, f16 KV, 3 rounds rotated.
  Unique prompts: serial decoder p99 gap 2211 ms; chunked:128 / mixed:128 503 / 506 ms (4.4x
  lower) at the same throughput (27.7 / 27.5 vs 28.3 tok/s) and +28% arrival TTFT p50 (10.0 s
  vs 7.8 s); budget 32: p99 about 190 ms, but p50 gap 139 ms, -22% throughput, TTFT x1.9.
  Tokens identical across schedules (quantized mode included, for this workload).
- Two bugs found by this measurement, both fixed:
  1. The bench never enabled prefix caching for `--shared-prefix` (passed `false`), so the
     first shared-prefix run reused nothing in any schedule. Now enabled, and the bench reports
     reused prompt tokens.
  2. Chunked and mixed admitted every waiting request at once, so each arrival's prefix lookup
     ran before the previous arrival's shared blocks were computed: **0 reused tokens** (serial:
     2208). Admission is now gated on the prefill backlog (admit only while the queued prompt
     tokens are below the iteration's prefill allowance), which costs no prefill throughput
     because prefill is head-of-line anyway. Regression test
     `shared_prefixes_are_reused_under_every_schedule` (fails without the fix: reused [0, 0, 0]).
- Shared prefix on KVCacheX after the fix: chunked:128 reuses 2176 of 2208 possible tokens,
  TTFT p50 9.5 -> 5.2 s, throughput 27.7 -> 49.0 tok/s, p99 gap 509 ms (serial: 2236 ms, TTFT
  3.0 s, 51.0 tok/s). Unique-prompt results unchanged within noise by the admission rule.
- `Mixed` (one forward for decode rows and prompt chunks) vs `Chunked` (separate forwards):
  indistinguishable on the CPU in every metric; its possible value is fewer launches per
  iteration on GPUs (UNTESTED).
- Decision: keep both schedules opt-in; `Serial` stays the default (best TTFT and throughput,
  worst tail latency). For interactive serving on the CPU, `chunked:128` trades about +28%
  TTFT (unique prompts) for 4.4x lower p99 inter-token latency. A latency-targeted adaptive
  budget is not implemented.

### F: Windows quantized CUDA tolerance (3.32 > 3.0), diagnosis without a GPU, 2026-12-08
- Question: is CUDA-vs-CPU max |dlogit| 3.32 in quantized mode a CUDA bug or two quantized
  implementations disagreeing within their own error?
- Experiment (CPU, MEASURED): `tests/quant_noise.rs` (ignored; run with `--ignored
  --nocapture`) loads the real SmolLM2 Q8_0 model twice, once with dequantized weights
  (`LoadOptions::exact_weights`: `QMatMul::Tensor`, f32 matmuls), and compares logits.
  CPU quantized vs exact: up to 3.88 at prompt length 1 (step maxima 3.41, 2.69, 3.88), about
  1.0 at 17 and 0.94 at 130 tokens. The quantized CPU path alone is therefore further from the
  exact model than the CUDA path is from the CPU path.
- Reading: consistent with two different activation quantizations (Candle CPU quantizes
  activations to Q8_0 blocks, CUDA's MMVQ to q8_1) each within its own noise; not proof.
- Not done: no tolerance was changed. Added a well-posed test for the next GPU run
  (`cuda_quantized_is_as_accurate_as_cpu_quantized`, bound fixed before any run): CUDA's error
  against the exact model must be <= 1.5 x CPU's error + 0.25, and confident argmaxes (margin
  > 3) must agree with the exact model. The original 3.0 test is unchanged and still expected
  to fail on Windows until this is understood. **UNTESTED (no NVIDIA GPU).**

### KVCacheX split-K kernel wiring (C), 2026-12-08
- KVCacheX `38fbc1e` adds `Algorithm::SplitK` (see KVCacheX `progress.md`). MiniInfer pins it
  (`3250f69`); `MININFER_KVX_ATTN=splitk` selects it for the CUDA paged path (reference kernel
  stays the default), and the 12,288-position limit applies only to the reference kernel.
  Type-checked with `scripts/eng/cuda_typecheck.sh` (stand-in nvcc). **Never run on a GPU.**
- B (CUDA per-token profile) analysis from existing Windows data: decode is flat at about 90
  tok/s from 128 to 2048 tokens (about 11 ms/token) at 55% GPU utilisation, which points at
  per-token launch/host overhead (about 37 launches per layer x 32 layers) rather than
  attention. `scripts/eng/nsys_decode_breakdown.py` turns an `nsys` sqlite export into kernels
  per token, GPU busy vs wall time and top kernels (validated only on a synthetic database).

### E27: native CPU decode through the in-place split-K kernel (MEASURED, kept), 2026-12-08
- Hypothesis (from the E24 A/B): the paged path decodes 1.23-1.29x faster than native with the
  same model, so the win is the attention computation (one split-K pass over the rows on the
  spinning BarrierPool vs Candle's matmul + softmax + matmul with rayon ops in between), not
  paging. The native cache should get the same win by reading its own buffers in place.
- Change (`724271e`): `paged_attention` gains `HeadMajor` sources (V `(kvh, max_ctx, d)`, K the
  same or pre-transposed `(kvh, d, max_ctx)`; for transposed K the scores are accumulated
  dimension by dimension over contiguous position runs). Both layouts share one split-K core and
  merge order. `ContiguousKvCache` returns `KvAccess::Paged` for single-token CPU steps and
  implements `attend` over its storage (`storage_and_layout`, no copy). Default for
  `CacheKind::Contiguous` on CPU; `CacheKind::ContiguousMatmul` keeps the old decode.
- Correctness: kernel vs f64 reference for f32/f16/bf16, both K layouts, MHA/GQA/MQA, chunk
  boundaries, prefill (< 2e-5); fixture model span vs matmul decode 3.3e-6 (f32 KV); with half
  KV the kernel is closer to the f32-KV logits than matmul attention (f16 1.13e-2 vs 1.25e-2,
  bf16 3.3e-2 vs 5.4e-2: it accumulates in f32). All real-model tests pass in quantized and
  exact mode (SmolLM2 and Llama-3.2-1B).
- Expected effect: about the paged/native gap, less at long context where the kernel is
  memory-bound. Acceptance: decode ratio range above 1.0 at every context, prefill and tokens
  unchanged. Rollback: any ratio range containing 1.0 at >= 2 contexts, or a token change.
- Result (`results/raw/eng-loop-2026-12-08/e27_native_span_f16/`, 4 rounds rotated, f16 KV):
  decode 89.0 -> 105.6 tok/s at 128 tokens (1.19 [1.16-1.20]), 77.8 -> 86.6 at 512 (1.12
  [1.07-1.12]), 64.6 -> 70.9 at 1024 (1.09 [1.03-1.24]), 49.9 -> 53.3 at 1984 (1.06
  [1.04-1.15]); prefill 0.99-1.00; tokens identical. Decision: **keep**, switch removed.
- Test changes it forced (reviewed, not loosened to pass blindly):
  - `tests/batch.rs`: the gather arm runs matmul attention, so its bit-exact check now compares
    against `ContiguousMatmul` (same arithmetic) in both modes; exact mode still also checks
    both KVCacheX arms against the default cache.
  - `tests/kvcachex.rs` f16 accuracy: quantized mode gave native f16 max 0.89 vs KVCacheX 1.27
    with equal means (0.1011 / 0.1009); exact mode 0.117 vs 0.019 (KVCacheX 6x closer). The
    quantized max is set by Q8 activation noise (the same effect as F), so the 1.25x max bound
    now applies in exact mode only; the mean bound stays in both modes and an argmax-agreement
    assertion was added. The KVCacheX code path did not change.

## Status at end of session 2 (2026-12-08)
- Kept and default: E24 (paged decode on the BarrierPool), E27 (native CPU decode through the
  in-place split-K kernel). Opt-in: E28 fused projections (`MININFER_FUSED_PROJ=1`), E29
  schedules (`batch --schedule chunked:N|mixed:N`). KVCacheX split-K kernel: opt-in
  (`MININFER_KVX_ATTN=splitk`), never run on a GPU.
- Verified: fmt; clippy `-D warnings` with no features, `kvcachex`, `metal,kvcachex`, and
  `kvcachex-cuda` (stand-in nvcc); unit/fixture/CLI tests; real-model tests in quantized and
  exact modes (SmolLM2 + Llama-3.2-1B); Metal tests (10/10, run outside the sandbox).
- Blocked on hardware: everything NVIDIA (B, C on GPU, F confirmation) and Windows (D). Exact
  commands: archive/agent-notes/HANDOFF.md "Blocked".
- Not done: Metal prefill gap to llama.cpp (1.29-1.40x) was not investigated beyond E28; the
  README llama.cpp table predates E27 and was not re-run; no adaptive prefill budget.

## Session 3 (2026-12-08, Claude lead; branch `eng/release-v0.2` from `55e614e`)

Plan and product framing: `RELEASE_PLAN.md`. First real NVIDIA data: a Kaggle T4 notebook driven
through the browser pane (`scripts/kaggle/gpu_session.sh`).

### T4 session 1 (MEASURED), commit `612ae5d`, `results/raw/kaggle-t4-2026-12-08/s1/`
- CUDA build and all CUDA tests pass on a real GPU for the first time: 9/9 `tests/cuda.rs` in both
  quantized and exact modes, plus the KVCacheX subset with the split-K kernel. This closes
  "B" (KVCacheX split-K never run on a GPU) for correctness.
- Decode on the T4: SmolLM2-360M Q8_0 runs at 148/150 tok/s at 128/1024 tokens of context, with
  95% of decode wall time inside `forward()`. Llama-3.2-1B runs at 138/127 tok/s with 45% inside
  `forward()`. The 1B model has 3x the weights but decodes only 7% slower, so the 360M decode is
  dominated by per-op host cost (H1).
- nsys bounds H1. The run issues 920 kernels per token and the GPU is busy for 5.84 ms of each
  token, against 6.76 ms of wall time unprofiled, so the GPU is about 86% busy. Graphs alone
  would cap out near 171 tok/s.
- The kernels themselves (H2) matter as much as the host:
  - `rmsnorm_f32` takes 13.6 µs per call, 0.9 ms per token. Candle uses one warp per row below
    1024 columns.
  - Attention through cuBLAS, softmax, affine and copies costs about 1.1 ms per token.
  - The q8_0 matvecs take 1.98 ms per token, close to the bandwidth floor.
- Session 1 had two script errors, both fixed:
  - The paged arms asked KVCacheX CUDA storage for f16, but it is f32-only.
  - llama.cpp's CMake could not find `CUDA::cuda_driver` on the CUDA 13 image.

### E30: f16 GEMM prefill for quantized weights (MEASURED: loss on Metal and CUDA; REVERTED `862986f`)
- Hypothesis: for prefill, dequantizing a Q8_0 weight to f16 once and running a dense f16 GEMM
  (`QMatMul::forward_via_f16`) beats Candle's quantized matmul kernel. Opt-in:
  `MININFER_PREFILL_F16_ROWS=<rows>`, taken when the matmul has at least that many rows.
  Off by default.
- Correctness: `f16_gemm_prefill_is_close_to_quantized_kernel` (fixture). Max |dlogit| 0.081 at
  max |logit| 8.1. Greedy tokens were identical in the A/B.
- Metal A/B on the M1, SmolLM2-360M Q8_0, f16 KV. Three interleaved rounds per arm, each run
  with 3 runs and 16 generated tokens. Raw data: `results/raw/eng-loop-2026-12-08/e30_f16gemm_metal/`.
  The machine had 1.9–2.2 GB of swap in use, and the before/after snapshots are stored with
  the data.

  | prompt | base prefill tok/s | f16 rows>=32 | ratio |
  |---:|---:|---:|---:|
  | 128 | 1562–1582 | 131–138 | 0.09x |
  | 512 | 1580–1598 | 320–323 | 0.20x |
  | 2048 | 1454–1477 | 308–322 | 0.21x |

  Decode was unchanged, 0.98–1.01x.
- Why it loses: the per-call dequantization (a full f16 copy of each weight for every prefill
  forward) dominates, and Candle's Metal Q8_0 matmul is already competitive.
- Decision at first: kept as opt-in code because the CUDA A/B was pending (cuBLAS f16 tensor
  cores are a different trade).
- CUDA A/B (T4 session 2, `results/raw/kaggle-t4-2026-12-08/s2/`): prefill SmolLM2 0.96–0.97×,
  Llama-3.2-1B 0.61–0.89×. Loses on both backends, so it was **reverted** in `862986f`. The
  device step calls the projections directly again.

### E31: device-resident, graph-capturable CUDA greedy decode (MEASURED on a T4; DEFAULT on CUDA since `89e3682`)
- `MININFER_CUDA_DECODE=off|eager|graph`, default off. Applies to greedy requests on the
  contiguous f32/f16 cache.
- Token and position live on the device:
  - embedding and RoPE rows are gathered by a device index;
  - K/V are written at the device position;
  - attention is a fixed-grid split-K (256-token partitions; empty partitions contribute
    nothing) that reads the length from device memory;
  - one-block rmsnorm;
  - argmax writes the next token in place.
- All shapes are static, so `graph` captures step 3 once and replays it. The host reads one u32
  per token.
- Kernels: NVRTC with no headers, f16 via PTX `cvt`, compiled once per process. They pass CPU
  emulation against a float64 reference (`src/cuda_decode/emu`): 96 cases, worst relative
  error 1.4e-6.
- GPU test: `cuda_device_decode_matches_ordinary_decode` compares off, eager and graph, with f32
  and f16 KV. Tokens must match, or diverge only at a near-tie of the reference logits
  (margin < 0.05).
- T4 session 2 queued: build, tests, and probe arms eager, graph, graph with Candle's norm, and
  graph with fused projections. The nsys stage profiles graph mode. The llama.cpp baseline runs
  with the CMake fix.
- GPU results, T4 (Kaggle, sm_75, CUDA 13.0). Per-session raw notes: `results/raw/kaggle-t4-2026-12-08/s2`–`s5`.
  The probe is the median of 3 runs with 64 generated tokens. SmolLM2-360M Q8_0, f16 KV, decode
  tok/s at 128 / 1024 tokens:

  | commit (session) | change | ordinary | E31 graph | E31 graph + fused |
  |---|---|---|---|---|
  | `a8340ab` (s2) | first GPU run | 145.9 / 144.6 | 206.8 / 166.7 | not run |
  | `dc43d98` (s3) | own rmsnorm, fused add+norm, 64-position partitions | 145.5 / 147.0 | 220.0 / 175.7 | failed (offset views) |
  | `518eac2` (s4) | SwiGLU kernel, offset views, RoPE inside the attention kernels | 155.7 / 152.8 | 227.2 / 179.1 | 249.5 / 192.7 |
  | `d758262` (s5) | one attention block per KV head (query-head groups) | 153.9 / 146.2 | 223.6 / **198.9** | **240.8 / 211.0** |

  - Correctness: `cuda_device_decode_matches_ordinary_decode` and the other 9 CUDA tests passed
    in s3, s4, s5 and s6 (s6 under the new defaults).
  - Eager equals graph within noise in every session. After E31 the remaining cost is kernel
    time, not launches.
  - nsys (graph mode, prompt 512). s4: 638 kernels per token (920 in s1, before E31), GPU busy
    5.28 ms per token, `mmvq_gguf_q8_0_f32` 2.17 ms per token. s5: `mi_attn_part` 1.03 ms,
    `quantize_q8_1` 0.49 ms, add+rmsnorm 0.49 ms.
  - The s4 → s5 grouping cut the attention kernel only 16% (1224 → 1034 µs per token at about
    512 positions) but halved the 128 → 1024 slowdown (1.17 → 0.56 ms per token). Short contexts
    look latency-bound; this is not confirmed with `ncu`.
  - Llama-3.2-1B: E31 gives only 1.03–1.04× (s5: 133.4 vs 129.1, 122.8 vs 118.5). Its decode is
    bound by the quantized GEMV kernels.
- Decision (`89e3682`): **graph is the default on CUDA**; `MININFER_CUDA_DECODE=off` restores
  the ordinary path. Fused QKV / gate-up projections are the default on CUDA only
  (`LoadOptions::for_device`): on the T4 they give 1.15× ordinary decode and 1.06–1.08× on top of
  graph decode. Metal prefill loses with them (E28), so they stay off there. A model with more than
  8 query heads per KV head falls back to the ordinary path.

### KVCacheX split-K on the GPU (MEASURED, T4), default in MiniInfer since `6a28e7c`
- KVCacheX `e30eaca` on the T4: kernel GPU suite 14/14, including `splitk_*`. Benchmark B decode
  is 2.1–8.1× faster than the reference kernel at 8k–12k positions (KVCacheX
  `results/gpu/kaggle-t4-2026-12-09/`).
- End to end in MiniInfer (s5, SmolLM2, f32 KV): paged split-K 191.0 / 177.1 tok/s against the
  reference kernel's 184.2 / 97.0 at 128 / 1024 tokens.
- MiniInfer now pins KVCacheX `e30eaca` and selects split-K unless `MININFER_KVX_ATTN=reference`.
  The KVCacheX library keeps the reference kernel as its default and oracle: one GPU model only.

### llama.cpp baseline (MEASURED, T4 session 4, `518eac2`, ordinary MiniInfer decode)
- `scripts/fair_bench.py`, llama.cpp `b12918` built on the VM, same GGUF, f16 K/V in both, all
  layers on the GPU. Decode tok/s, MiniInfer vs llama.cpp:
  - SmolLM2: 147.3 vs 279.3 (128), 148.3 vs 273.4 (512), 147.3 vs 265.7 (1024). llama.cpp is
    1.80–1.90× faster.
  - Llama-3.2-1B: 137.5 vs 165.9 (128), 126.1 vs 161.7 (1024). 1.21–1.28×.
  - Prefill: MiniInfer is faster at 128 tokens (1.30×, 1.37×) and slower from 512 on (0.43× at
    1024 for SmolLM2).
- The best E31 probe arm (240–250 tok/s at 128) would close most of the SmolLM2 decode gap, but
  the probe and `llama-bench` are different harnesses. Session 7 reruns the fair bench under the
  new defaults. Raw notes: `results/raw/kaggle-t4-2026-12-08/s4/README.md`.

## Session 4 (2026-12-09, Claude lead; branch `eng/e32-gemv` from `eng/release-v0.2`)

### E32: own Q8_0 GEMV in the CUDA graph decode step (MEASURED on a T4; DEFAULT on CUDA)
- **Hypothesis.** nsys (s4/s5, SmolLM2, prompt 512) put Candle's `mmvq_gguf_q8_0_f32` at 2.17 ms
  per token and `quantize_q8_1` at 0.49 ms. That is the largest decode cost after E31. At the T4's
  320 GB/s, SmolLM2's ~385 MB of Q8_0 weights need ~1.2 ms per token. Two changes should cut the
  gap:
  - quantize activations inside the kernels that already write them, which removes the quantize
    launches;
  - read the weights with wider loads.
- **Change** (`4e3e6ef`, opt-in at first):
  - rmsnorm, add+rmsnorm, attention combine and SwiGLU also write a q8 copy of their output.
    Rounding matches Candle's `quantize_q8_1` exactly (`d = amax/127` stored as f16,
    `q = round(x/d)`).
  - New dp4a GEMV, one warp per row, in two weight layouts:
    - `q8`: Candle's 34-byte blocks read in place (2-byte loads).
    - `q8r`: a once-built repacked copy, int8 rows plus f16 scales, read with 16-byte
      `ld.global.nc` loads.
  - Matrices that are not Q8_0, and exact mode (`CANDLE_DEQUANTIZE_ALL=1`), keep Candle's path.
    Weights are built before graph capture.
  - Switch: `MININFER_CUDA_GEMV=candle|q8|q8r`.
- **Correctness:**
  - CPU emulation harness (`src/cuda_decode/emu`): 308 cases, 0 failed, worst |diff| 5.5e-7.
    The cases are the fused producers' q8 output (bit-exact against a Candle-rounding reference)
    and both GEMV layouts plus the repack over 7 shapes × 2 block sizes.
  - T4 s8a (`4e3e6ef`): all 28 CUDA tests pass, including the new
    `cuda_q8_gemv_decode_matches_ordinary_decode`. That test runs eager+q8, graph+q8 and graph+q8r,
    each with f32 and f16 KV, and any token divergence must have a reference margin < 0.05.
- **T4 A/B, s8 (Kaggle Tesla T4, 2026-12-09, `4e3e6ef`):**
  - Method: `mininfer bench`, contiguous f32 KV, graph decode and fused projections (the
    defaults), 64 generated tokens, 3 runs + 1 warmup per arm, two rounds. Each cell is the
    median decode tok/s per round.
  - Command: `PROBE_FILTER='gemv|default' scripts/kaggle/gpu_session.sh --stages probe,nsys`.

  | model | ctx | candle (Candle `mmvq`) | q8 (in place) | q8r (repacked) | q8r / candle |
  |---|---:|---:|---:|---:|---:|
  | SmolLM2-360M | 128 | 253.1, 247.6 | 244.4, 240.3 | 249.3, 249.0 | 0.98-1.01x |
  | SmolLM2-360M | 1024 | 219.0, 212.2 | 213.6, 208.8 | 220.3, 216.0 | 0.99-1.04x |
  | Llama-3.2-1B | 128 | 139.3, 130.9 | 140.4, 137.1 | 149.4, 147.1 | 1.06-1.14x |
  | Llama-3.2-1B | 1024 | 126.4, 119.5 | 129.4, 125.6 | 138.1, 135.2 | 1.07-1.16x |

  - Within a run, decode varied by at most 0.6% around the median.
  - Caveat: the arm order did not alternate. Llama always ran q8r, q8, candle. Its candle arm fell
    6% between rounds, and a later candle-default arm measured 129.6 / 118.6. The worst q8r round
    still beats the best candle round at both contexts. s9 repeats the A/B with alternating order.
- **nsys, q8r** (SmolLM2, prompt 512, graph decode, s8):
  - `mi_gemv_q8r`: 1.78 ms per token (125 launches). This replaces `mmvq` + `quantize_q8_1`, about
    2.66 ms in s4/s5 (different sessions).
  - GPU busy is 4.32 ms of a 5.47 ms span per token, so 21% of the span is idle.
  - `mi_attn_part`: 0.97 ms.
  - `mi_add_rmsnorm` (now also quantizing): 0.60 ms.
  - The GEMV runs at ~215 GB/s, 67% of peak.
- **T4 A/B, s9** (same VM, `94f60d8`, q8r now the default):
  - Method as in s8, but only candle vs q8r, in 3 rounds with the order reversed each round
    (candle first in rounds 1 and 3).
  - All 28 CUDA tests pass with q8r as the default.

  | model | ctx | candle r1, r2, r3 | q8r r1, r2, r3 | q8r / candle, per round |
  |---|---:|---:|---:|---:|
  | SmolLM2-360M | 128 | 254.1, 250.2, 246.8 | 250.8, 250.2, 248.8 | 0.99, 1.00, 1.01 |
  | SmolLM2-360M | 1024 | 220.8, 215.3, 210.7 | 222.3, 220.6, 215.9 | 1.01, 1.02, 1.02 |
  | Llama-3.2-1B | 128 | 143.7, 138.8, 135.0 | 149.7, 148.8, 146.8 | 1.04, 1.07, 1.09 |
  | Llama-3.2-1B | 1024 | 131.7, 126.3, 122.0 | 138.3, 137.3, 134.8 | 1.05, 1.09, 1.10 |

  - Both arms slow down over the session, candle more (143.7 to 135.0), so the per-round ratio
    is the fair measure.
  - With the order alternated, the Llama win holds: q8r 146.8-149.7 vs candle 135.0-143.7 at 128
    tokens.
- **nsys, candle arm** (s9, the same configuration as the s8 q8r profile):

  | per token | candle (s9) | q8r (s8) |
  |---|---:|---:|
  | `mmvq_gguf_q8_0` | 1.97 ms | — |
  | `quantize_q8_1` | 0.29 ms | — |
  | Q8_0 GEMV total | 2.25 ms | 1.78 ms (`mi_gemv_q8r`) |
  | kernels | 451 | fewer (no quantize launches) |
  | GPU busy | 4.76 ms | 4.32 ms |
  | span | 5.61 ms | 5.47 ms |
  | idle | 15% | 21% |

  - On SmolLM2 the kernel time saved goes mostly into idle gaps. SmolLM2's 32 small layers are
    bounded by per-kernel latency and gaps, not by GEMV bandwidth. Fewer, larger kernels
    (fusing the GEMVs with their producers) would be the next step there, not a faster GEMV.
  - The two profiles come from different sessions; the s9 probe A/B above is the same-session
    measurement.
- **Memory.** `q8r` keeps a second copy of every Q8_0 decode matrix:
  - SmolLM2-360M: 0.36 GiB. Llama-3.2-1B: 1.22 GiB. Both models tie the embedding to the LM
    head, so it is copied too (computed from the GGUF headers).
  - The preflight estimate now counts the copy (`MemoryEstimate::repack_copy`, formerly the
    CPU-only `cpu_repack_copy`).
  - `q8` needs no copy but loses on SmolLM2 (0.95-0.99x).
- **Decision (`5d3d717`, confirmed by s9):** `q8r` is the default on CUDA, and
  `MININFER_CUDA_GEMV=candle` restores Candle's path and frees the copy.
  - For: Llama-3.2-1B decode is 1.04-1.10× faster at 128 and 1024 tokens. SmolLM2-360M is
    0.99-1.02×, so it does not lose.
  - Unmet: the brief's goal of "both models faster at 128 and 1024" is met for Llama-3.2-1B only.
    SmolLM2 is neutral, for the reason the nsys comparison above shows.

### llama.cpp fair bench after E32 (MEASURED, T4 s9b, `94f60d8`)

- Command: `python3 scripts/fair_bench.py` as in s7 (same GGUF files, f16 K/V in both engines,
  64 generated tokens; 6 runs per cell for SmolLM2-360M, 3 for Llama-3.2-1B), llama.cpp `b12918`.
  Full table: `results/raw/kaggle-t4-2026-12-09/s9/README.md`.
- Decode, llama.cpp / MiniInfer: SmolLM2 1.12× (128), 1.15× (512), 1.20× (1024), 1.28× (2048);
  Llama-3.2-1B 1.10× (128), 1.14× (1024). s7 (before E32, cross-session): 1.15-1.40× and 1.22-1.28×.
  SmolLM2 128: MiniInfer 250.10 (245.59-250.83), llama.cpp 279.53 (272.28-280.07).
- Prefill: MiniInfer faster at 128 tokens (SmolLM2 7370.8 vs 5165.8 tok/s; Llama 5284.6 vs 3438.5);
  llama.cpp 1.2× at 512 and 2.4-5.5× at 1024-2048. TTFT follows prefill (SmolLM2 2048: 542.1 vs
  99.2 ms).
- Memory at 128 tokens: peak VRAM MiniInfer 1321 vs 397 MiB (SmolLM2), 3145 vs 821 MiB (Llama);
  peak RSS MiniInfer 536 vs 745 MiB, 671 vs 1690 MiB.
- Conclusion: the decode gap narrowed but remains; long-prompt prefill is now the largest gap (E33).

### E33 profile: long-prompt CUDA prefill (MEASURED, T4 s9b, `94f60d8`)

- nsys over 2 requests, SmolLM2-360M, f32 KV, default 512-token prefill chunks.
- 2048 tokens, 1256.1 ms of kernel time: `badd_f32` (causal mask add) 321.8 ms (25.6%),
  `softmax_f32` 225.5 ms (17.9%), `affine_f32` (score scale) 88.9 ms (7.1%): together 51%.
  Quantized matmuls (`mul_mat_q` + stream-K fixup) 234 ms, f32 `sgemm` (QK^T, PV) 182 ms.
- 1024 tokens, 500.0 ms: `badd` 108.4 ms (21.7%), `softmax` 49.0 ms, `affine` 28.6 ms (37% together).
- The non-SDPA attention path materialises the (heads, s, L) score tensor three extra times
  (scale, mask add, softmax), each a full read and write in f32. Its cost grows with s·L, which
  is why the share grows with the prompt. Fix under test: one fused causal-softmax kernel that
  scales, masks and normalises in place.

### E33: fused causal softmax for CUDA prefill (MEASURED on a T4; DEFAULT on CUDA)

- **Change** (`46e21e2`, `86c1789`, `9a683c3`, merged in `4946c58`): `mi_causal_softmax_f32` scales,
  causally masks and normalises the prefill scores in place, one 256-thread block per query row, over
  the causal prefix only (masked entries written as 0). It replaces Candle's `affine`, `broadcast_add`
  (mask) and `softmax_last_dim` on the non-SDPA attention path, CUDA only, and runs on the fresh output
  of the score matmul, so no copy. Switch: `MININFER_CUDA_PREFILL_SOFTMAX=candle|fused`.
- **Bug found on the GPU:** the first kernel had no barrier between reading the per-warp maxima and
  writing the per-warp sums into the same shared array (`86c1789` adds it). The CPU emulation did not
  expose it: host threads rarely interleave that way.
- **Tests:**
  - CPU emulation: 8 shapes including cache offsets, 32 and 256 threads, within 2e-6 of an f64 reference.
  - New `cuda_causal_softmax_kernel_matches_candle_ops`: the kernel against Candle's ops on the GPU, max
    |dp| 2.2e-8 to 3.0e-8 (bound 2e-6).
  - New `cuda_fused_prefill_softmax_matches_candle` (two-chunk prefill, offset 80): 1.5e-5 logits with
    f32 weights; 0.381 with quantized weights.
  - **Test bound changed after a GPU run; owner, please review.** The first version of the end-to-end
    test bounded the difference by 1e-3 x max |logit| (0.023) in both weight modes, and it failed with
    quantized weights (0.381). The kernel-level test shows the kernel exact to 3e-8, and f32 weights give
    1.5e-5. So the 0.381 is Q8 activation re-quantization amplifying a ~1e-5 change over 32 layers. The
    test now uses `tests/cuda.rs`'s documented same-device policy, fixed before any GPU run: 1e-3 with f32
    weights (stricter than before) and 3.0 with quantized weights, plus argmax and token equality.
  - s12 (`9a683c3`): 13/13 CUDA tests in both modes, KVCacheX reference subsets 3/3.
- **A/B (s11, `86c1789`, same session, 3 rounds alternating, prefill tok/s fused / candle):**

  | model | 128 | 512 | 1024 | 2048 |
  |---|---:|---:|---:|---:|
  | SmolLM2-360M | 1.03-1.04 (10 runs) | 1.32-1.37 | 1.43-1.46 | 1.68-1.72 |
  | Llama-3.2-1B | 1.01-1.06 | 1.16-1.21 | 1.27-1.32 | 1.43-1.51 |

  - TTFT falls by the same factors. For example, SmolLM2 at 2048 tokens went from 571-620 ms to
    338-369 ms.
  - Decode is unchanged.
  - nsys, SmolLM2 at 2048 tokens: kernel time 874 ms, down from 1256 ms. The softmax now takes 117 ms;
    mask, scale and softmax together took 636 ms before.
  - Tables: `results/raw/kaggle-t4-2026-12-09/s10-s12/README.md`.
- **Decision:** default on CUDA; `MININFER_CUDA_PREFILL_SOFTMAX=candle` restores the old path. Metal
  (SDPA) and CPU are unchanged.
- **Next prefill costs at 2048 tokens:**
  - The quantized matmuls: `mul_mat_q` plus stream-K fixup, about 268 ms.
  - The f32 score and value GEMMs: `volta_sgemm`, about 218 ms.
  - `ucopy`: 66 ms.
  - A flash-attention-style kernel would remove the score tensor entirely. That is a larger change.
- **llama.cpp fair bench after E33 (s13, `9a683c3` with fused on, which is the `cb457b9` default):**
  - Prefill ratio, llama.cpp / MiniInfer:
    - SmolLM2-360M: 0.64 at 128 tokens, 0.95 at 512, 1.77 at 1024, 3.26 at 2048.
    - Llama-3.2-1B: 0.65 at 128 tokens, 1.99 at 1024.
    - s9b, before E33: 0.70 / 1.2 / 2.4-5.5.
  - Decode ratios are unchanged: 1.10-1.28.
  - Peak VRAM fell by 160-190 MiB.
  - Details: `results/raw/kaggle-t4-2026-12-09/s13/README.md`.

## Session 5 (2026-12-10, Claude lead; branch `eng/e34-flash-prefill` from `eng/e32-gemv` `a1eafec`)

### E34: flash-attention CUDA prefill with tensor-core MMA (MEASURED on a T4; DEFAULT on CUDA with f16 KV)

- **Why:** after E33 the f32 score and value GEMMs (`volta_sgemm`, ~218 ms at 2048 tokens) and the
  score tensor itself were the largest prefill attention costs, and the score tensor grows as s·L per
  head. llama.cpp's prefill lead grew with context (1.77× at 1024, 3.26× at 2048 on SmolLM2).
- **Change** (`ded217b`, review fixes `e97bc79`, `8622fed`, test fix `8b88026`):
  `src/cuda_decode/flash_prefill.cu`, `mi_flash_prefill_f16_d{64,128}`.
  - One 128-thread block per (64-query tile, head); 4 warps × 16 query rows; 64-key tiles staged in
    shared memory (padded to avoid bank conflicts). K is read either key-major or dims-major (the
    cache's transposed-K layout), V key-major, GQA by `head / (n_head / kvh)`.
  - `mma.sync.m16n8k8` f16×f16→f32 (sm_75+) for both Q·Kᵀ and P·V; the S accumulator fragment is
    re-packed in registers as the A operand of P·V, so P never goes to shared memory.
  - Online softmax in base 2 (`scale_log2 = scale·log2 e`), causal mask `key > offset + row`, and a
    warp-uniform skip of key tiles no row of the warp can see. f32 output, `(s, n_head·D)`.
  - Rust: `cuda_decode::flash_prefill` (batch 1, f16 K/V, D ∈ {64, 128}, strided views bounds-checked);
    `Model::attention` uses it for s > 1 on CUDA when `flash_prefill_ok`. Switch
    `MININFER_CUDA_PREFILL_ATTN=matmul|flash` (default flash). With f32 KV (the CLI default) or other
    head sizes the E33 matmul path runs unchanged.
- **Tests:**
  - CPU emulation (`src/cuda_decode/emu/emu_flash.cpp`, one thread per CUDA thread with a warp-collective
    MMA emulation): 16 shapes (D 64/128, GQA, offsets, partial tiles, NaN-poisoned cache beyond the
    valid keys), worst error 1.7e-4 × max|V| against an f64 reference (bound 2e-3). Four deliberate
    mutations (swapped V halves, mask off-by-one, tile skip, GQA map) each fail it.
  - New `cuda_flash_prefill_kernel_matches_host_reference` (6 cases, f64 host reference, NaN-poisoned
    cache): **passed on the T4 (s15)** in both modes.
  - New `cuda_flash_prefill_matches_matmul_prefill` (140-token two-chunk prefill, all logits): flash and
    matmul f16-KV runs against an f32-KV matmul reference; flash's error ≤ 1.5 × matmul's + the
    same-device tolerance; asserts the flash path ran in every layer. s15 failed it before any numerics
    ran: the helper asked for 200 tokens from a ~150-token fixture. Fixed in `8b88026`; **passed in s16**.
  - s16 (`8b88026`): `tests/cuda.rs` 16/16 in both modes, KVCacheX subsets 3/3.
  - Codex reviewed `ded217b`: it found the batch dimension silently ignored and a bound that could be
    vacuous; both fixed (`e97bc79`, `8622fed`). I checked each fix and the emulation results myself.
- **A/B (s15, `8622fed`, same session, 3 rounds alternating, f16 KV, `--max-ctx 8192`, 16 decoded
  tokens; prefill tok/s flash / matmul per round):**

  | model | 128 | 512 | 1024 | 2048 | 4096 |
  |---|---:|---:|---:|---:|---:|
  | SmolLM2-360M | 1.07-1.09 | 1.33-1.35 | 1.40-1.43 | 1.57-1.61 | 1.92-1.97 |
  | Llama-3.2-1B | 1.05-1.09 | 1.17-1.18 | 1.22-1.23 | 1.33-1.34 | 1.56-1.60 |

  - TTFT falls by the same factors: SmolLM2 at 4096 tokens 931-1006 ms → 482-523 ms; Llama-1B at 4096
    1312-1440 ms → 842-900 ms.
  - Decode unchanged (0.99-1.02). Peak VRAM −290 MiB (SmolLM2, 1577 → 1287) and −578 MiB (Llama-1B,
    3689 → 3111).
  - Tables: `results/raw/kaggle-t4-2026-12-10/s15/README.md` (transcribed from the notebook).
- **Decision:** default on CUDA when the KV cache is f16. `MININFER_CUDA_PREFILL_ATTN=matmul` restores
  E33. Metal and CPU unchanged. The owner then made f16 KV the CUDA default (see below).
- **Not done:** D other than 64/128, f32 KV, batch > 1, pre-sm_75 GPUs (they keep the matmul path;
  `flash_prefill_supported` checks the compute capability).
- **Against llama.cpp `b12918` with E34 (s16, `8b88026`, `fair_bench.py`, f16 KV both):** prefill
  llama.cpp / MiniInfer SmolLM2 0.57 / 0.71 / 1.14 / 1.99 at 128 / 512 / 1024 / 2048 tokens, Llama-1B
  0.62 / 1.56 at 128 / 1024 (s13: 0.64 / 0.95 / 1.77 / 3.26 and 0.65 / 1.99). Decode ratios unchanged
  (1.10-1.28). Peak VRAM 1063 / 2887 MiB (s13 1161 / 2953). Table: `results/raw/kaggle-t4-2026-12-10/s16/README.md`.

### E35: block-parallel decode partition combine (MEASURED on a T4: neutral; REVERTED)

- **Hypothesis** (`b2cb1a9`): the decode gap to llama.cpp grows with context (s13 SmolLM2: 1.11× at 128,
  1.28× at 2048). `mi_attn_combine` runs one block per head and each thread walks all used partitions
  three times with dependent loads; a block-cooperative max/sum reduction plus a weighted sum split
  over thread groups should cut that latency. Opt-in `MININFER_CUDA_COMBINE=par`.
- **Tests:** CPU emulation of every decode case with both combines (580 cases, worst 5.5e-7); new GPU
  test `cuda_parallel_combine_matches_serial_combine` passed in s16 in both modes.
- **A/B (s16, 3 rounds alternating, f16 KV, 64 decoded tokens):** decode par / serial 0.990-1.017 at
  128-4096 tokens on both models; the arm run second in a round was ~1% faster in every cell, so the
  effect is inside the order bias. Peak VRAM identical.
- **Why:** nsys at 2048 tokens (s16) puts `mi_attn_combine` at 0.21 ms/token of a ~5.1 ms step, so even
  removing it entirely would be ~4%. The context-dependent cost is in `mi_attn_part_f16`: 1.75 ms/token,
  as much as the whole Q8_0 GEMV (1.78 ms).
- **Decision:** reverted (kernel, Rust switch, emulator flag, GPU test, `combineab` stage); the generic
  `env_ab` A/B helper from the same commit stays (flashab uses it). Code remains in `b2cb1a9`.
- **Next decode target:** `mi_attn_part_f16` at long context. It already reads each K/V element once
  per GQA group (one block per KV head). At 2048 tokens SmolLM2 moves 32 layers × 5 KV heads × 2048 × 64 × 2 B × 2 ≈ 84 MB of
  K/V per token; at 1.75 ms that is ~48 GB/s, ~15% of the T4's 320 GB/s, so the kernel is latency-bound,
  not bandwidth-bound. Each thread issues scalar 2-byte loads (K: one position, half the dims; on CUDA
  the contiguous cache stores K row-major, `(kvh, max_ctx, d)`, so those 32 dims are contiguous but a
  warp's loads are 128 bytes apart; V: a serial 32-position loop per output element), and a 64-position partition gives
  only kvh × ceil(len/64) blocks (160 at 2048 on SmolLM2, 4 per SM). Candidates, in order:
  (1) 16-byte loads of each thread's contiguous K half-row (4 instead of 32 loads), and the V tile
  staged in shared memory with 16-byte loads; (2) more keys in
  flight per block (larger partitions with the same thread count); (3) tensor-core QKᵀ/PV over the
  GQA group as in E34. Decision criterion: same-session A/B decode tok/s at 1024-4096 tokens; adopt at
  ≥ 3% on both models with no loss at 128, kernel-level GPU test against the f64 reference.

### f16 KV cache by default on CUDA (owner decision, 2026-12-10)

- **Decision (owner):** after E34, make f16 the CUDA KV default so the flash prefill runs without a flag
  (it is llama.cpp's default too, and halves KV memory and decode KV traffic).
- **Change:** `--kv-dtype` has no fixed default; `kv_cache::default_kv_dtype(backend, cache)` gives f16
  on CUDA with MiniInfer's own caches and f32 elsewhere (CPU and Metal were measured with f32; KVCacheX
  CUDA storage is f32-only). Scenarios that compare caches (`cache-ab`, `cache-decode-ab`, prefix reuse
  with `--with-kvcachex`) use one dtype for all arms: f32 when any arm is a KVCacheX cache. `batch`
  stays f32 (as before). Unit test `default_kv_dtype_is_f16_only_for_cuda_native_caches`.
- **Evidence:** s15/s16 ran every CUDA benchmark with `--kv-dtype f16` (contiguous cache, graph decode,
  flash prefill) and `tests/cuda.rs` covers f16 against f32 KV. The ablation caches
  (`contiguous-row-k`, `contiguous-matmul`, `concat`) are dtype-generic but have not run with f16 KV on a
  GPU. Numerics change for CUDA users who relied on the old f32 default; `--kv-dtype f32` restores it.

## Session 6 (2026-12-11, Claude lead; close-out of v0.2)

### E36: vectorized f16 decode attention (`mi_attn_part_vec_*`), branch `eng/e36-decode-attn-vec`

- **Hypothesis:** at long context `mi_attn_part_f16` is latency-bound, not bandwidth-bound (s16 nsys at
  2048 tokens: 1.75 ms/token, ~48 GB/s, ~15% of the T4's 320 GB/s; see E35 "Next decode target"). Each
  thread issues 32 scalar 2-byte K loads whose addresses are 128 bytes apart across the warp, and the V
  sum walks one position at a time per output element. Reading each K/V row with D / 8 lanes and one
  16-byte load per lane (a warp then reads 32 / (D / 8) whole rows per load) cuts the load instructions
  ~8x and makes every load coalesced. Expected: the kernel ~2x faster at 1024-4096 tokens, decode
  tok/s up 5-15% at 2048-4096 on both models, nothing at 128 (attention is a small share there).
  Peak VRAM unchanged (no new buffers; the partition scratch is the same).
- **Change:** `mi_attn_part_vec<D, GM>` for D = 64/128 and GM = 4/8 query heads per KV head, used by
  the device decode step when the cache is f16 with row-major K (the CUDA default since 580725f) and
  the cache views are 16-byte aligned; otherwise `mi_attn_part_*` as before. Same partitions (64
  positions), same outputs, same combine. Query elements live in registers (8 per head per lane).
  Off switch: `MININFER_CUDA_DECODE_ATTN=scalar` (read when a `DeviceStep` is created).
- **Decision rule (from E35, unchanged):** same-session A/B on the T4, arms alternating, decode tok/s at
  128-4096 tokens; adopt only if ≥ 3% faster on both models at 1024-4096 in every round with no loss at
  128; tests pass in both `CANDLE_DEQUANTIZE_ALL` modes; GPU kernel test against the f64 reference.
- **Result (T4, Kaggle session s17, commit 896b77c, raw files in `results/raw/kaggle-t4-2026-12-11/`):**
  tests pass in both `CANDLE_DEQUANTIZE_ALL` modes (`tests/cuda.rs` 16/16 each, including the new
  `cuda_vec_decode_attention_matches_f64_reference`: vec and scalar both within 2e-5 relative of an f64
  reference over 5 head shapes and 6 lengths). CPU emulator: 382 cases, worst error 5.5e-7.
  Decode tok/s, `decattnab` stage (3 rounds, arms alternating, 64 generated tokens), vec / scalar per round:

  | model | 128 | 1024 | 2048 | 4096 |
  |---|---|---|---|---|
  | SmolLM2-360M | 1.117-1.128 | 1.214-1.218 | 1.290-1.304 | 1.443-1.476 |
  | Llama-3.2-1B | 1.032-1.041 | 1.086-1.093 | 1.144-1.150 | 1.234-1.250 |

  e.g. SmolLM2 at 4096: 142.4-150.2 → 209.7-216.7 tok/s; Llama at 4096: 107.0-110.6 → 133.5-136.5.
  Peak memory (`memab` stage, one process per length and arm, 2 rounds, `/usr/bin/time -v` and
  `nvidia-smi` sampled every 100 ms): peak RSS and peak VRAM identical (ratio 1.000 at 512/2048/4096 on
  both models; VRAM 999/1063/1127 MiB SmolLM2, 2855/2919/2983 MiB Llama), prefill unchanged
  (0.99-1.005), greedy tokens identical across arms and rounds.
- **Decision: adopted.** Faster in every round on both models at every length (the rule asked for ≥ 3%
  at 1024-4096 and no loss at 128), no memory cost, tests green. Merged into `eng/release-v0.2`; the
  scalar kernels stay as the fallback and behind `MININFER_CUDA_DECODE_ATTN=scalar`.
  The gain is larger than the 5-15% predicted: the old kernel was further from its bound than the s16
  profile suggested. No nsys profile of the new kernel was taken in this session.

### E37: CPU prefill attention in query-row tiles (memory), branch `eng/e37-cpu-prefill-tiles`

- **Hypothesis:** CPU peak RSS grows with context much faster than the KV cache does. M1 baseline at
  the release head, SmolLM2-360M Q8_0, one process per length (`peak_rss_bytes` from the bench JSON):
  888 MiB at 512 tokens and 1440 MiB at 4096, of which the KV cache is 41 and 321 MiB. Weights plus
  Candle's repacked copy are ~736 MiB. The remaining ~380 MiB at 4096 is the matmul prefill attention:
  per 512-token chunk it holds an (H, 512, L) f32 score tensor (15 × 512 × 4112 × 4 B = 126 MB on
  SmolLM2) and its scaled, masked and softmaxed copies. Splitting each chunk's queries into row tiles
  so one score tensor stays under 16 MiB should cut peak RSS at 4096 tokens by ~250-350 MiB (~20%) on
  SmolLM2 and more on Llama-3.2-1B (32 heads), change nothing at 512, and leave speed unchanged within
  noise (same arithmetic; smaller tensors may even help the caches). Each query row's attention is
  independent, so the outputs should be bit-identical.
- **Change:** `matmul_attention` handles query rows `r0..r0 + t`; on the CPU, prefill steps whose
  score tensor would exceed `MININFER_CPU_PREFILL_TILE_MB` (default 16; 0 = one tile, the old path)
  run it per tile and concatenate. Metal (SDPA) and CUDA (flash prefill / fused softmax) are untouched.
- **Correctness:** new fixture test `cpu_prefill_tiles_match_untiled_attention` (1-row, 3-row and
  whole-step tiles, chunked prefill at offset > 0, then decode): max |Δlogit| = 0 for f32 and Q8_0.
- **Decision rule:** one process per (length, arm), arms rotated, 3 rounds, 512/2048/4096 tokens,
  `/usr/bin/time -l` peak RSS and peak memory footprint (`scripts/eng/bench_mem_ab.sh`). Adopt if peak
  memory drops at 2048-4096 in every round by more than run-to-run spread, prefill/decode tok/s are
  within the M1 noise (~13%) with no consistent loss, and greedy tokens are identical.
- **Result (M1, `results/raw/e37-cpu-prefill-tiles-2026-12-11/`, 3 rounds; arms: `base` = release head
  80ebb9e, `e37` = this branch at 4e82eaf, `off` = this branch with `MININFER_CPU_PREFILL_TILE_MB=0`;
  64 generated tokens, 4 threads). Medians [min-max] over rounds:

  | model | ctx | peak footprint MiB base → e37 (ratio, every round) | peak RSS MiB base → e37 (ratio) |
  |---|---:|---|---|
  | SmolLM2-360M | 512 | no tiling at this length; ratio 1.023 [0.951-1.076] | 0.981 [0.818-0.995] |
  | SmolLM2-360M | 2048 | 0.902 [0.902-0.945], lower in every round | 0.779 [0.776-0.921], lower in every round |
  | SmolLM2-360M | 4096 | 1399.6 → 1168.8, 0.790 [0.788-0.835], lower in every round | 2003.2 → 1383.8, 0.677 [0.650-0.691], lower in every round |
  | Llama-3.2-1B | 512 | 0.996 [0.991-0.997] | 0.968 [0.960-1.120] (mixed) |
  | Llama-3.2-1B | 2048 | 3179.7 → 2839.0, 0.894 [0.891-0.900], lower in every round | 0.952 [0.857-1.089] (mixed) |
  | Llama-3.2-1B | 4096 | 3695.5 → 2963.2, 0.802 [0.796-0.811], lower in every round | 1.145 [0.910-1.235] (mixed) |

  The `off` arm matches `base` (footprint 0.976-1.024), so the saving comes from the tiling. Greedy
  tokens are identical across arms and rounds at every length. Speed: SmolLM2 prefill 0.985-0.991 and
  decode 0.998-1.037 (medians), within noise. The Llama run is noisier (prefill 48-175 tok/s
  across runs of the same arm; the KVCacheX pre-push hook ran its test suite during round 1), with no
  consistent loss: prefill medians 1.016/1.103/1.057, decode 0.857/1.035/1.150, and decode does not run
  the changed code at all (one query row).
  On Llama, macOS peak RSS is not a usable signal: it counts the 1.3 GB of mmapped weight pages, whose
  residency varies run to run, so it moves ±20% between runs of the same arm. Peak physical footprint
  (`/usr/bin/time -l`, the figure macOS uses for memory pressure; excludes clean file-backed pages) is
  the stable one, and it drops in every round on both models.
- **Decision: adopted** on the footprint evidence (both models, every round, 10-21% at 2048-4096,
  tokens identical, speed within noise). Off switch: `MININFER_CPU_PREFILL_TILE_MB=0`. The Linux CPU
  run (`scripts/kaggle/cpu_session.sh`, memab stage) repeats the comparison with `/usr/bin/time -v`.

### Session 6: candidates not attempted

- **f16 K/V storage on CUDA in KVCacheX.** Not attempted: it needs new storage and kernel code in
  KVCacheX, a re-pin, and its own T4 A/B, more than this close-out allowed. KVCacheX on CUDA stays
  f32 (MiniInfer's native CUDA cache is f16 by default since 580725f).
- **CPU paged-decode slowdown.** Already resolved before this session: E24 (2026-12-08) made the
  KVCacheX paged decode 1.23-1.29x native on the M1, and E27 then moved native decode onto the
  same in-place split-K kernel. Not re-measured here.

### Session 6: final review (Codex, read-only) and what was done with it

Codex ran a read-only critique of both release branches (it ran; exit 0). Each point and its outcome:

- README status, badge and T4 numbers stale: fixed in the README truth pass.
- CHANGELOG stopped at E33 / s13: E34–E37 added; the T4 ratios now cite the formal record s18.
- E36 and E37 off switches only tested through an in-process override: `tests/env_switches.rs` now
  reads both environment variables through their real parsers (CPU in CI; the CUDA half in the
  GPU session's test stage). The switches' effect on the output was exercised by the A/B arms:
  s17's scalar arm and the E37 `TILE_MB=0` arm both ran through the environment variable.
- Transcribed figures: replaced by the raw formal records s17/s18 and the Kaggle CPU record where
  they exist; the rest are labelled transcribed.
- Personal paths in archived notes and old raw logs: redacted in the current tree. Older commits
  still contain them; removing them would need a history rewrite, which is the owner's call.

## Session 7 (2026-12-12, Claude lead, Codex reviewer; branch `eng/v0.3` from `main` `35c6640`)

Brief: revalidate every open lead after v0.2 merged, fix what the evidence supports, re-measure.

### E38: the T4 llama.cpp comparison was not single-GPU (FOUND; FIXED; re-measured in s19)

- **Finding** (Claude, confirmed independently by Codex reading the same raw files): s13–s18 ran on
  Kaggle's "GPU T4 x2" VM. `llama-bench` used its defaults, `split_mode: layer` with every visible
  device: `s18/fair_bench*/raw` records `gpu_info "Tesla T4, Tesla T4"`. MiniInfer always uses device
  0. `fair_bench.py` sampled `nvidia-smi` and kept only its first line, i.e. GPU 0.
- **Consequences:** (1) the "peak VRAM 2.7–3.5× llama.cpp" claim compared all of MiniInfer's memory
  with roughly the half of llama.cpp's weights that sat on GPU 0; it is withdrawn. (2) llama.cpp's
  prefill lead at 1024–2048 tokens may include two-GPU pipelining (llama.cpp pipelines micro-batches
  across devices for prompts longer than one `-ub 512` micro-batch); this fits the pattern that
  MiniInfer led at ≤ 512 tokens and trailed above. Decode (one token, no pipelining) is less affected
  but still crossed two devices. None of the s13–s18 llama.cpp ratios are single-GPU numbers.
- **Fix** (`f772f01`): `fair_bench.py --cuda-device` (default `CUDA_VISIBLE_DEVICES` or 0) pins every
  engine process to one GPU; the sampler keeps every device line, sums them, and records each engine
  process's own `used_memory` (`--query-compute-apps`); the summary prefers the per-process figure.
  `gpu_session.sh` exports `CUDA_VISIBLE_DEVICES=0` unless told otherwise (`all` = old behaviour).
  llama.cpp TTFT is now labelled as derived (N / prefill rate), and MiniInfer's bench settings record
  the CUDA kernel selections and the size of the repacked weight copy.
- **Re-measurement (s19, `6945525`, one GPU per engine):** decode is level (MiniInfer 0–2% ahead on
  both models). Prefill: MiniInfer 1.5× faster at 128 tokens, level at 512, llama.cpp 1.27–1.29× faster
  at 1024–2048. Against s18, llama.cpp's own one-GPU prefill is lower at long prompts (SmolLM2 2048:
  13418 vs 20791 tok/s; Llama 1024: 7768 vs 9237) and its Llama decode too (150.6 vs 161.6), so its s18
  long-prompt lead was partly the second GPU (cross-session comparison). GPU memory, each process's own:
  MiniInfer 1060 / 2884 MiB vs llama.cpp 688 / 1686 MiB with `auto` keeping the q8r copy (E39). BENCHMARKS.md, s19.

### E39: CUDA GEMV `auto`: the repacked weight copy only from spare memory (`44569d2`)

- **Problem:** E32's q8r layout duplicates every Q8_0 projection (1.22 GiB on Llama-3.2-1B, 0.36 GiB
  on SmolLM2-360M) for a decode gain of 1.04–1.10× on Llama and ~1.0× on SmolLM2 (E32, s8). That
  copy is most of MiniInfer's own VRAM excess (Llama s18: 2887 MiB peak), and as an unconditional
  default it can decide whether a model fits at all.
- **Change:** new default `MININFER_CUDA_GEMV=auto`: build the copy only if at least half of the
  device is still free afterwards (`repack_fits`, checked once per model with `cuMemGetInfo` and kept
  for the model's lifetime); otherwise run the in-place q8 kernel. `q8r`, `q8`, `candle` still force a
  layout.
- **Tests:** the rule's edge cases (pure function); the `(Graph, Auto)` arm of
  `cuda_q8_gemv_decode_matches_ordinary_decode` (resolves to q8 or q8r and stays stable).
- **Measurement (s19, 2 interleaved rounds, ctx 512 / 2048 / 4096):** on the 15 GiB T4 `auto` equals
  `q8r` (GPU memory ratio 1.000, decode 0.996–1.002), as expected. `q8` uses 0.56–0.58× of `auto`'s GPU
  memory on Llama-3.2-1B (1607 vs 2855 MiB at 512) and 0.62–0.69× on SmolLM2, at 0.946× and
  0.963–0.975× decode; prefill within ±2.5%; tokens identical across modes. The new test arm passed in
  both numeric modes. The `auto` rule itself (choosing q8 on a full GPU) was not exercised on hardware:
  no smaller card was available.

### E40: shared-prefix-aware KVCacheX admission and f16 batch KV (`00a072a`)

- **Problem:** the batch engine admitted a request against a KVCacheX pool only if its worst case
  fit, counting prefix blocks already resident (and shared) once per request, so a pool gave
  requests with a common prompt no more concurrency than separate caches. The pool also defaulted to
  `max_batch × max_ctx` positions, the same memory as contiguous caches, and the batch engine refused
  f16 KV.
- **Change:** `Admission::Shared` (default): blocks the live sequences hold (shared ones once) + the
  worst-case growth of every admitted sequence + the new request's own new blocks (KVCacheX
  `blocks_needed`, which already discounts resident prefix blocks) + 1 for the copy-on-write of a
  fully hit block-aligned prompt must fit. A running sequence still never fails to allocate.
  `--admission per-request` keeps the old rule. `BatchOptions { kv_dtype, admission }`; `mininfer batch
  --kv-dtype f16` works.
- **Tests:** in a 30-block pool, six requests sharing a ~170-token prompt run 6 at once (per-request:
  2) with identical tokens, used blocks never above the pool and pool invariants checked every step;
  f16 batched decode equals f16 single-sequence runs. Both numeric modes.
- **Result (W4, M1 CPU, SmolLM2-360M, `results/raw/w4-shared-prefix-m1-2026-12-12/`; machine not idle,
  ~2.5 cores of background load, arms interleaved, medians [min-max]):**

  | workload | arm | reps | wall s | TTFT p90 s | peak active | reused tokens | peak footprint MiB |
  |---|---|---:|---|---|---:|---:|---|
  | shared16 | contiguous | 3 | 72.40 [70.31-74.12] | 66.22 [63.99-67.83] | 8 | 0 | 1674 |
  | shared16 | KVCacheX, default pool | 3 | 8.97 [8.67-9.07] | 7.26 [7.03-7.34] | 8 | 17040 | 864 |
  | shared16 | KVCacheX, 240 blocks, per-request | 3 | 9.40 [9.23-9.95] | 8.60 [8.44-8.87] | 3 | 17040 | 878 |
  | shared16 | KVCacheX, 240 blocks, shared | 3 | 8.82 [8.76-8.93] | 7.18 [7.04-7.31] | 8 | 17040 | 877 |
  | shared16 | KVCacheX, 240 blocks, shared, f16 | 3 | 9.26 [9.21-9.35] | 7.50 [7.40-7.60] | 8 | 17040 | 793 |
  | unique16 | contiguous | 2 | 75.93 [75.85-76.01] | 68.77 | 8 | 0 | 1656 |
  | unique16 | KVCacheX, 240 blocks, per-request | 2 | 77.83 [76.65-79.01] | 71.88 | 3 | 0 | 1088 |
  | unique16 | KVCacheX, 240 blocks, shared | 2 | 78.03 [77.17-78.89] | 71.80 | 3 | 0 | 1135 |

  - **Where KVCacheX helps:** 16 requests sharing a 1150-token prefix finish 8.2× sooner than with
    contiguous caches (17,040 of 18,608 prompt tokens served from the prefix cache; on this CPU
    prompt prefill dominates), with half the peak footprint. This is cross-request reuse, which the
    contiguous batch path does not have; it is not a kernel speed-up.
  - **Shared vs per-request admission** in the same constrained pool: 8 vs 3 requests at once,
    wall 0.94×, TTFT p90 0.83×, same footprint. The gain is small here because the first request's
    6 s prefill dominates the 9 s run; it grows with decode length and with how tight the pool is.
  - **Unique prompts (control):** nothing to share, so both admissions run 3 at once; KVCacheX is
    1.02–1.03× slower than contiguous (77.8–78.0 vs 75.9 s, outside the two-rep ranges) with
    0.66–0.69× the footprint (a 240-block pool against eight 1280-position caches).
  - **f16 KV:** footprint 0.90×, wall 1.05× (slower), within the noise of this machine; not a
    recommendation either way.
  - **Tokens:** identical across reps within every arm. Across arms in quantized mode, the f32
    KVCacheX arms agree with each other; contiguous differs on 3/16 (shared16) and 7/16 (unique16)
    requests and f16 on 3/16. In exact mode (`CANDLE_DEQUANTIZE_ALL=1`, 4 unique prompts, `exact/`),
    contiguous, shared and per-request produce identical tokens, so the quantized-mode differences
    come from int8 activation rounding along different evaluation paths (known limitation), not
    from the cache or the admission policy.
- **Codex review (2026-12-12) and response:** Codex flagged a possible undercount: shared admission
  subtracts a prefilling sequence's prompt blocks as if resident, which would over-admit under
  chunked/mixed scheduling. Checked against the code: `admit_one` → `start_request` → KVCacheX
  `create_sequence(0, prompt)` takes every prompt block from the free queue at admission, so they are
  resident (`num_used` counts referenced blocks; unreferenced cached blocks count as free, so they
  cannot stall admission). Not a bug, but the test only covered the serial schedule; it now also
  runs chunked and mixed schedules (budget 32): 6 at once, no failed allocation, invariants hold
  every step, both numeric modes. Codex's second point was real: `fair_bench.py --cuda-device all`
  left an inherited `CUDA_VISIBLE_DEVICES` in place; fixed.

### E41: register-tiled AVX2 Q8_0 GEMM for x86 CPU prefill (`f091e00`, merged `6945525`; measured in c2b)

- **Finding:** on the Kaggle CPU (c1, 2-core/4-thread Xeon, AVX2+FMA, no VNNI) MiniInfer's prefill ran
  at 24.7 tok/s against 18.2 decode on SmolLM2-360M, i.e. at decode speed, while llama.cpp prefilled
  4.7× faster. Candle 0.11.1 has repacked Q8_0 kernels for aarch64 NEON and for x86 with AVX-VNNI /
  AVX512-VNNI (`repack_x86::select`) but not for plain AVX2, where it falls back to
  `k_quants::matmul`: one `vec_dot_q8_0_q8_0` per output element, so a weight block loaded from memory
  is used for one activation row only. (Read from the Candle 0.11.1 source; not a measurement.)
- **Change:** `src/cpu_q8.rs` computes y = x Wᵀ for Q8_0 weights in place (no copy): activations are
  quantized to Q8_0 exactly as Candle does, then 4×3 register tiles (4 activation rows × 3 weight rows,
  12 accumulators) run over Candle's barrier pool, column-tile major. Each 32-wide block product uses
  the operation sequence of Candle's AVX2 `vec_dot_q8_0_q8_0` (sign trick, `maddubs`, `madd`, `fmadd`
  with d_w·d_x, same horizontal sum). `MININFER_CPU_Q8_GEMM`: `prefill` (default, ≥ 2 rows), `all`,
  `off`, `force` (skip the CPU check; for testing under Rosetta). Engaged only on x86 with AVX2+FMA and
  without AVX-VNNI / AVX512-VNNI. CPU model paths route their projections through it; CUDA and the
  uncached reference forward stay on Candle. Claude wrote it; Codex's first attempt (a scalar
  placeholder, which Codex disclosed) was discarded.
- **Correctness:** scalar reference vs an f64 oracle over 189 shapes; `off` = Candle exactly; bad
  weight bytes rejected; on x86 the AVX2 kernel vs oracle, reference and Candle (1e-3 relative). Two
  mutations (sign trick removed; one column dropped) fail the kernel test. Under Rosetta (x86_64
  build on the M1, `force`): full default suite passes; with models, 8/9 `model_correctness` and 3/3
  `batch` real-model tests pass.
- **The 9th test, explained:** `matches_candle_quantized_llama_reference` (1e-4 on prefill logits)
  measured 0.88 under Rosetta. Rosetta hides AVX2 from CPUID, so the Candle reference ran its scalar
  `vec_dot_unopt`, which sums blocks sequentially; the kernel sums in 8 lanes. Every individual matmul
  agreed with Candle to ~3e-7 relative (instrumented run, all 225 calls), but SmolLM2's residual
  stream reaches ~2e4 and every layer re-quantizes activations to int8, so ulp-level differences flip
  roundings and compound over 32 layers. With the tile temporarily changed to sum in the scalar
  order (same tiles, threads and quantization; not committed), the test passed at 1e-4, greedy check
  included. On AVX2 hardware Candle takes its AVX2 path, which the kernel matches operation for
  operation, so the unchanged test is expected to pass there; c2 checks it. The tolerance was not
  touched.
- **On real AVX2 hardware (c2b, Kaggle Xeon Broadwell, no VNNI, `41df248`):** the unchanged test passes,
  as do `tests/cpu_q8.rs` 4/4 and every other test (200 passed, 0 failed, 0 ignored, both numeric
  modes). The first attempt, c2, failed `avx2_kernel_matches_oracle_reference_and_candle` under
  `CANDLE_DEQUANTIZE_ALL=1`: the test built its Candle reference with `QMatMul::from_qtensor`, which
  dequantizes in that mode, so the kernel was never called (reproduced under Rosetta with identical
  values; fixed in `f602cdc` by building the quantized `QMatMul` directly). c2's files were lost to
  Kaggle's idle timeout; c2b is a full re-run.
- **Measurement (c2b, 2 interleaved rounds, one process per run; prefill / decode tok/s):**

  | model | ctx | `candle` (off) | `default` (prefill) | `all` | prefill default/candle | decode all/candle |
  |---|---:|---|---|---|---:|---:|
  | SmolLM2-360M | 128 | 34.76 / 23.53 | 54.20 / 23.75 | 53.54 / 20.27 | 1.559 | 0.861 |
  | SmolLM2-360M | 512 | 32.99 / 20.36 | 50.34 / 19.22 | 50.20 / 17.36 | 1.526 | 0.852 |
  | SmolLM2-360M | 2048 | 28.69 / 13.31 | 40.90 / 13.14 | 41.22 / 12.52 | 1.426 | 0.941 |
  | Llama-3.2-1B | 128 | 13.07 / 9.21 | 21.30 / 8.56 | 21.50 / 7.93 | 1.630 | 0.860 |
  | Llama-3.2-1B | 512 | 12.91 / 8.54 | 21.40 / 8.61 | 21.22 / 7.46 | 1.657 | 0.874 |
  | Llama-3.2-1B | 2048 | 12.15 / 6.84 | 18.69 / 6.97 | 18.68 / 6.28 | 1.539 | 0.919 |

  Tokens identical across arms and rounds at every context; peak RSS within 0.7% of `candle`. Decode
  in `default` runs the same code as `candle` (one-row products stay on Candle); its ratios are
  0.93–1.02×, with one point (SmolLM2, 512) at 0.944 in both rounds, not explained. `all` is 6–15%
  slower at decode, so the default stays prefill-only. Likely reason (not profiled): at m = 1 both
  paths read each weight block once, so the tile's reuse buys nothing and its extra work (row-tile
  bookkeeping, a separate activation buffer) is pure cost. fair_bench in the same session: llama.cpp 2.6–3.2× faster at prefill
  (4.7–4.8× in c1) and 1.6–1.8× at decode (1.9–2.2× in c1); part of that change is session-to-session
  variance (kernel-off MiniInfer was 1.2–1.4× faster than in c1, llama.cpp prefill 1.17×), so the
  paired A/B above is the kernel's measurement. Raw files: `results/raw/kaggle-cpu-2026-12-12/`.
- **Not measured:** CPUs with AVX-VNNI / AVX-512 VNNI (the kernel stands aside there for Candle's
  repacked kernels), more than 4 vCPUs, models other than the two above. Timings under Rosetta are not
  evidence and are not reported.

## Session 8 (2026-12-16, Claude lead, Codex implementer for KVCacheX formats; branch `eng/v0.4-longctx` from `eng/v0.3` `4e8f281`)

Brief: move beyond 360M–1B / 1–2K-token benchmarks toward memory-efficient long-context inference
on consumer GPUs; find why the ladder stopped there, fix what is ours, prepare GPU experiments for
what needs hardware. Machine: M1 8 GB, idle apart from a 2 GB model download during some runs
(noted per result). Metal runs need the sandbox disabled.

### Audit: why benchmarks stayed at 360M–1B and 1–2K tokens (FOUND, 2026-12-16)

Each candidate cause from the brief, checked against the code and by running Llama-3.2-1B at
8K/16K/32K on the M1:

| cause | verdict | evidence |
|---|---|---|
| Architecture limit | **No.** Nothing in the forward pass, cache or CUDA kernels caps the context below the model's training context; flash prefill, vec decode and split-K use 64-bit offsets and size their buffers from `max_ctx`. | `src/model.rs`, `src/cuda_decode/*.cu` read; 32K ran on Metal after E42/E43 |
| CLI restriction | **Yes, by default only.** `--max-ctx` defaults to 2048 and every harness (`fair_bench.py`, `gpu_session.sh`) passed ≤ 4096. | `src/main.rs` `ModelArgs` |
| Model metadata / RoPE | **No** for Llama-3.x: `rope_freqs.weight` (llama3 scaling) is applied since v0.1; the RoPE table is the full `llama.context_length` (131072 for Llama-3.2). `llama.rope.scaling.type` ≠ none (YaRN/linear) is still rejected, which is correct until implemented. | `src/config.rs`, `rope_tables` |
| Memory-budget estimation | **Yes, the main blocker.** The pre-flight counted 3 f32 `(n_head, chunk, max_ctx)` score tensors on every backend (6.0 GiB at 32K for Llama-3.2-1B) although CPU tiles (E37), Metal SDPA and CUDA flash (E34) never hold them, and it compared against **50% of host RAM even on CUDA/Metal**. On the 8 GB M1 Llama-1B was refused at 8K (estimate 4.89 GB > 4 GB) while the measured footprint at 8K was 2.11–2.64 GB. Fixed in E43. | `src/memory.rs` |
| Duplicate weight allocations | **Yes on CUDA, already handled:** the E32 q8r copy (1.22 GiB on Llama-1B) is the bulk of the withdrawn "2.7–3.5× llama.cpp" VRAM gap (E38/E39). On CPU/aarch64 Candle keeps a repacked copy (+1.3 GB on Llama-1B). | E38, E39 |
| Allocator rounding (new) | **Yes on Metal:** Candle's Metal pool rounds every pooled buffer up to a power of two, nearly doubling the KV cache when `max_ctx` is just above one; this is what made 32K run out of memory on the M1. Fixed in E42. | below |
| Unbounded temporaries | **No** on the paths measured: prefill is chunked (512), Candle 0.11.1 CUDA uses its MMQ/MMVQ ports with grows-only workspaces (no per-call dequantized weight copies), logits only for the last row. | `candle-core/src/quantized/{cuda,fast_mmq}.rs` read |
| CUDA kernel limits | KVCacheX reference kernel: 12,160 positions (shared-memory scores); split-K (MiniInfer's selection) has none. MiniInfer E32 GEMV is Q8_0-only (other quant types fall back to Candle's MMVQ). | KVCacheX docs, `cuda_decode/mod.rs` |
| KV format | **Yes for the paged path:** KVCacheX CUDA storage is f32-only, 2× MiniInfer's f16 contiguous cache, so the prefix-sharing path is the memory-hungry one on a GPU. Delegated (E45). | `kvcachex/src/storage/cuda.rs` |
| Candle limits | Metal pool rounding (above); CUDA graph capture of Candle's MMVQ for non-Q8_0 weights untested. | |
| GPU availability / experiment design | **Yes:** only two models were ever fetched (360M Q8_0, 1B Q8_0); no Q4 model, no 3B/8B, no context ladder in any GPU session. | `scripts/fetch_model.sh`, `gpu_session.sh` |

### E42: exact-size KV allocation on Metal (MEASURED, M1)

- **Finding:** Llama-3.2-1B at a 32K prompt (`--max-ctx 32832`) failed on Metal with
  `kIOGPUCommandBufferCallbackErrorOutOfMemory` at a 5.8 GB footprint ~4K tokens into prefill.
  At 16K the footprint was 3.71 GB with 512-token chunks and 3.65 GB with 128 (so not
  chunk-driven), but **2.64 GB with `--max-ctx 16384`** (prompt 16368) on the same prompt length.
  Cause: `candle-core 0.11.1 metal_backend/device.rs` `buf_size = size.next_power_of_two()` for
  pooled buffers; each layer's K and V (16448 positions × 8 heads × 64 × 4 B = 33.7 MB) took a
  64 MiB buffer.
- **Change:** `kv_cache::zeros_exact`: on Metal the cache buffers are built on the host and
  uploaded (`new_buffer_with_data` allocates exactly); one transient host buffer per layer plane.
- **Result (M1, Metal, f32 KV, one run each, a download running in the background):**

  | prompt | max_ctx | before E42 footprint | after E42 footprint | TTFT | prefill tok/s | decode tok/s |
  |---:|---:|---:|---:|---:|---:|---:|
  | 8192 | 8256 | 2.64 GB | **2.11 GB** | 29.2 s | 280.3 | 19.09 |
  | 32768 | 32832 | OOM (5.8 GB at failure) | **3.72 GB** | 241.2 s | 135.9 | 6.77 |

  Raw: `results/raw/m1-longctx-2026-12-16/` (copied from the session scratch).

### E43: attention-path- and device-aware memory pre-flight (MEASURED against E42 runs)

- **Change:** `memory::ScoreMemory::{Materialized, Tiled, Fused}` decides the score term (CPU:
  E37 tile budget; Metal: fused SDPA for supported head dims, only the explicit mask counted;
  CUDA: flash for f16 KV at head dim 64/128 on sm_75+, else materialized). Default budget:
  CPU 50% of RAM (unchanged), Metal the device's `recommendedMaxWorkingSetSize`, CUDA the free
  device memory at start. `--max-ctx` above `llama.context_length` is now a pre-flight error.
- **Estimate vs measurement (Llama-3.2-1B, Metal, f32 KV):** 8K 1.98 GB estimated vs 2.11 GB
  measured footprint; 32K 3.64 GB vs 3.72 GB. Old estimates: 4.89 GB and 11.33 GB. The new
  estimate is 2–6% low (the Metal runtime itself is not modelled); it is a pre-flight guard,
  not a guarantee.
- **Tests:** `memory::tests::score_models_order_and_bounds` (score term per model, tile floor of
  one row, budget 0 = untiled); default suite passes.

### E44: scale-up ladder: Llama-3.2-3B Q4_K_M on the M1, Llama-3 chat format, passkey, T4 ladder launched

- **Llama-3.2-3B-Instruct Q4_K_M** (bartowski, sha256 `6c1a2b41…28ff`, 28 layers, head dim 128,
  Q4_K + Q6_K): loads and runs unchanged on Metal. **Perplexity agreement** (Metal, f16 KV,
  `eval/ppl_corpus_v1.txt`, ctx 512, 15 chunks, 3825 scored tokens): MiniInfer **41.6562** vs
  llama.cpp `llama-perplexity` **41.6560** (±2.216). Decode 13.5 tok/s on a 22-token prompt.
- **Chat format:** only ChatML was understood, so every Llama run so far used raw prompts. Added
  `ChatFormat::Llama3` (llama.cpp's built-in llama3 layout; stops `<|eot_id|>`/`<|eom_id|>`).
  1B and 3B answer "The capital of France is Paris." and stop on `<|eot_id|>`.
- **Passkey retrieval** (`scripts/eval/passkey.py`, M1 Metal, f16 KV, greedy, depths 0.1/0.5/0.9):
  Llama-3.2-1B Q8_0 **9/9** at 4K, 8K, 16K; Llama-3.2-3B Q4_K_M **9/9** at 4K, 8K, 16K
  (3B prompt wall time: ~70 s at 4K, ~100 s at 8K, ~220 s at 16K). Raw: `results/raw/m1-longctx-2026-12-16/`.
- **M1 Metal vs llama.cpp, CORRECTED.** The first comparison (one run each, MiniInfer f32 KV vs
  llama.cpp f16; llama.cpp prefill 262 / 153 tok/s, decode 17.2 / 9.2) is **WITHDRAWN**: the llama.cpp
  runs overlapped MiniInfer runs on the same machine, which roughly halved llama.cpp's numbers.
  Rerun on an idle machine with equal KV formats (Llama-3.2-1B Q8_0, f16 KV on both, llama.cpp
  build 620d2225c `-fa 1`, prefill at depth 0, decode of 32 tokens at depth = context):

  | ctx | MiniInfer prefill tok/s | llama.cpp prefill | ratio | MiniInfer decode tok/s | llama.cpp decode | ratio | MiniInfer peak footprint |
  |---|---|---|---|---|---|---|---|
  | 8192 | 571.8 (r2: 569.9 / 438.3) | 640.8 | 0.89x (0.68–0.89x) | 29.1 (r2: 28.8 / 27.6) | 35.6 | 0.78–0.82x | 1.83 GB |
  | 32768 | 354.8 | 300.9 | 1.18x | 18.1 | 22.4 | 0.81x | 2.66 GB |

  One llama.cpp run per point and 1–3 MiniInfer runs: the 8K prefill spread (438–572) shows these
  are indicative, not settled. MiniInfer decode is ~0.8x llama.cpp at both depths, so the remaining
  Metal decode gap is not specific to long contexts. Raw: `results/raw/m1-longctx-2026-12-16/`
  (`e44_metal_f16_*`, `llamacpp_rerun_*`).
- **T4 ladder launched** (Kaggle commit run 383548842, notebook `notebook38ab00bb85`, version
  "s20 E44 long-context ladder", GPU T4 x2 with one GPU per engine): `gpu_session.sh --stages
  env,setup,build,ladder,passkey,test --out /kaggle/working/s20` at `0d204e7`. Ladder: 1B Q8_0,
  3B Q4_K_M, 8B Q4_K_M × 4K–128K, MiniInfer (f16 KV) vs llama.cpp b12918 (f16 KV, -fa 1), per-process
  GPU memory; failures keep their stderr. Expected OOM points from the KV arithmetic (f16): 3B at
  128K (14 GiB KV), 8B at 128K (16 GiB). Results: notebook Output tab (`s20/`, `s20.tgz`); not yet
  read.

### E45: f16/int8 KVCacheX CUDA storage (Codex; PARTIAL, local commit only)

- KVCacheX worktree `kvcachex-v03`, branch `kvx/v0.3-kv-formats`, local commit `fc164df` (not
  pushed). Storage side done: `CudaKvFormat {F32, F16, Int8}`, typed `device_pool()`, host codecs
  shared with the CPU f16 / int8-absmax-token-head implementations, F16 D2D writes, payload+scale
  copy-on-write. **Not done:** format-aware split-K with fused dequantization, device int8 write
  kernel, emulation and GPU tests for the new formats; MiniInfer integration. Nothing GPU-run.
  Brief and Codex report: `docs/agent-briefs/` in that branch.

### E46: f16/int8 KV through KVCacheX on CUDA (fused-dequant split-K); GPU-validated (s21–s23 kvx tests on a T4)

- **KVCacheX** `kvx/v0.3-kv-formats` @ `ced47d9` (pushed; on top of Codex's storage commit, E45):
  `kvx_paged_attention_splitk_{f32,f16,i8}` from one templated body. K/V are converted in registers
  as they load (f16: `cvt.f32.f16`; int8: q × per-(position, kv head) scale). The f32 path keeps
  its instruction sequence. Device write kernels `kvx_write_kv_f16` (RNE) and `kvx_write_kv_i8`
  (int8-absmax-token-head, one warp per vector, the host codec's operations) write a step's K/V
  rows through the block table in one launch. Safe API: `KvPool`, `forward_pool`, `write_kv`
  (every index validated host-side, int8 scale count checked).
  `PagedKvCache::device_write_target` does copy-on-write and returns the table.
- **CPU emulation** (kernel source compiled as C++, `emu/emu_formats.cpp`): binary16 helpers exact
  over all 65,536 patterns; write kernels bit-exact against the host codecs, untouched elements
  still poisoned; f16 split-K matches a double reference over the decoded values at the f32
  tolerance, for every f16 case run (heads 4/4…32/8, head_dim 48–256, block 1/16, prefill, 4,500
  positions). The int8 half and the 33,000-position cases were still running at commit time.
- **GPU tests written, not run:** `tests/kernel_gpu.rs` f16/int8 write bit-exactness vs kvcachex's
  codecs, attention over the decoded values (head sweep, prefill, 4K/32K/64K), rejection paths.
- **MiniInfer:** `--kv-dtype int8` (`kv_cache::KV_INT8`, CUDA + `--cache kvcachex` only; every
  other cache rejects it), `--cache kvcachex --kv-dtype f16|int8` on CUDA. KV bytes per position:
  int8 = 2·L·Hkv·(d+4), e.g. 3B 59,136 B vs 114,688 f16 (0.52x). KVCACHEX_REV → `ced47d9`.
  Default KV for kvcachex stays f32 until the T4 run passes.
- **Kaggle stages** `kvxladder` (ladder at f16/int8 on the paged cache) and `kvxquality`
  (perplexity: contiguous f16 vs kvcachex f16 vs kvcachex int8; passkey with int8). Planned run s21.
- Expected limit: prefill on the paged cache uses the split-K decode kernel for many queries (no
  paged flash prefill yet), so long-prompt prefill will be slower than the contiguous flash path.

### E47: int8 K/V on MiniInfer's contiguous CUDA cache; GPU-run (s21–s25): 8B to 128K on a T4 (s23); the int8-vs-f16 logit test fails on the format (E52)

- **Why:** the paged (KVCacheX) int8 path has no tiled prefill: its split-K kernel handles one
  query row at a time. At 128K, attention takes about 4.5e15 FLOPs on Llama-3.1-8B, which is only
  practical on tensor cores. 8B at 128K needs int8 K/V to fit a T4: 8.9 GB int8 vs 17.2 GB f16,
  plus 4.6 GB of weights.
- **What:** `--kv-dtype int8` on the default (contiguous) cache on CUDA builds
  `cuda_decode::int8::Int8KvCache`. The format is KVCacheX's int8-absmax-token-head (one f32 scale
  per position/kv-head vector). The cache answers `KvAccess::Paged` and runs its own attention:
  - `mi_i8_kv_write`: one warp per vector, the host codec's operations.
  - `mi_flash_prefill_i8_d{64,128}`: E34's kernel. Tiles are dequantized into f16 shared memory as
    they load, so the mma inputs are f16, as in llama.cpp's FA over quantized K/V.
  - `mi_attn_part_i8_*` + `mi_attn_combine_i8`: decode in f32 on the exact decoded values, with
    E36's lane mapping.
  The kernels are their own NVRTC module, compiled only when an int8 cache is built, so the f16
  kernels and their module are byte-for-byte unchanged. The decode workspace is sized for max_ctx
  at the first decode (8B at 128K: 33 MB). The CUDA graph decode does not apply (it needs the
  f16/f32 contiguous cache).
- **CPU emulation** (`src/cuda_decode/emu/emu_int8.cpp`, 13 cases: SmolLM2/1B/3B/8B head shapes,
  MHA, partial tiles, offsets up to 300):
  - write: bit-exact against the restated kvcachex codec, untouched rows still poisoned
  - flash: worst error 1.95e-4 × max|V| (bound 2e-3, emu_flash's)
  - decode: worst 3.9e-6 relative (bound 2e-5, emu_decode's)
  **0 failures.**
- **GPU test written** (`cuda_int8_kv_cache_matches_f16_cache`): int8 vs f16 cache,
  teacher-forced, one-shot and chunked prefill. Bound 3.0 logits plus argmax agreement outside
  near-ties, fixed before any run. The int8 cache's allocation must also be smaller than f16's.
- **Kaggle:** `int8ladder` stage (contiguous int8 at 4K–128K), and a `contiguous int8` arm in
  `kvxquality` (perplexity plus passkey).

### E48: paged flash prefill in KVCacheX, used by MiniInfer's KVCacheX CUDA path; GPU-validated (KVCacheX kernel-gpu-tests, s21–s23; f32 pools left flash in E51)

- **KVCacheX** `kernel_flash.cu` (its own NVRTC module): E34's tensor-core prefill with K/V tiles
  read through the block table and converted to f16 as they load. f32 pools are rounded, f16 pools
  used as stored, int8 pools dequantized. It is opt-in per object (`set_flash_prefill`), runs only
  for calls with more than one query row and head_dim 64/128, and reuses `forward_pool`'s
  validation and table upload. Decode stays on split-K.
- **Evidence:**
  - CPU emulation `emu/emu_flash.cpp` (f32/f16/int8 pools; shuffled tables; block sizes 1/16/32;
    layer 1 of 2; offsets to 300; everything outside the sequence NaN): 33/33 cases, worst 1.81e-4 × max|V| (bound 2e-3). The f32 split-K emulation after the templating still passes 301/301 (worst 3.11e-6).
  - GPU test `flash_prefill_over_f32_f16_int8_pools_matches_the_reference` (bound 2e-3 × max|V|,
    fixed in advance, against the reference over the decoded values rounded to f16, including
    contexts to 16K).
  - Kernel benchmark `kvx-format-bench` (split-K f32/f16/int8 decode at 4K–64K; split-K vs flash
    for 512-row chunks).
  - CI `nvcc --ptx` for all three kernel files at compute_60/75/80/90.
- **MiniInfer:** the KVCacheX CUDA adapter turns it on for sm_75+ and head_dim 64/128;
  `MININFER_KVX_PREFILL=splitk` turns it off. MiniInfer CI now also runs `nvcc --ptx` over its own
  NVRTC sources (main and int8 modules).

### E48b: memory estimate counts the KVCacheX pool

- The pre-flight and `info` estimates sized the KV term for one `--max-ctx` context. A KVCacheX
  session pool holds `--kvx-pool-contexts` contexts (default 2), so the estimate was up to 2x low
  for `--cache kvcachex`, an estimation error of the kind the audit was looking for. Only the KV
  term is now scaled (scores and activations are per context). Measured on SmolLM2, max-ctx 4096:
  - contiguous: 335,544,320 B
  - kvcachex: 671,088,640 B
  - kvcachex with one pool context: 335,544,320 B
  Test: `info_estimate_counts_the_kvcachex_pool`. The Kaggle kvxladder passes
  `--kvx-pool-contexts 1` (one sequence per process).

### E49: T4 long-context ladder s20 (1B/3B/8B × 4K–128K vs llama.cpp, f16 KV, one GPU each)

Record: `results/raw/kaggle-t4-2026-12-16/s20/` (MiniInfer 0d204e7, llama.cpp 509468d, Kaggle run
383548842). All stages exited 0. CUDA tests 17/17 plus 3/3 kvx in both dequantize modes. Passkey 27/27
(1B, 3B and 8B at 4K/16K/32K, depths 0.1/0.5/0.9).

MiniInfer / llama.cpp, same GGUF, same prompt length, 32 generated tokens, 1 run:

| model | ctx | prefill | decode | VRAM peak, MiniInfer − llama.cpp |
|---|---|---|---|---|
| 1B Q8_0 | 8K / 16K / 32K / 64K | 0.71 / 0.74 / 0.77 / 0.74x | 0.95 / 0.91 / 0.87 / 0.77x | +1.04 to +1.10 GiB (the E32 q8r copy) |
| 3B Q4_K_M | 4K / 8K / 16K / 32K / 64K | 0.74 / 0.72 / 0.67 / 0.60 / 0.58x | 0.89 / 0.88 / 0.76 / 0.74 / 0.71x | −10 to −70 MiB |
| 8B Q4_K_M | 4K / 8K / 16K / 32K / 64K | 0.78 / 0.72 / 0.63 / 0.55 / 0.50x | 0.95 / 0.80 / 0.74 / 0.73 / 0.68x | +274 to +334 MiB |

- **3B and 8B at long context on a T4 now work, with memory at parity.** On the Q4_K models,
  MiniInfer's peak is within 2% of llama.cpp's at every depth. The old 2–3.5x VRAM story is gone for
  these models (it was the q8r copy, which Q4_K weights don't get, plus E38's two-GPU error).
- **The gap grows with context, in both phases.** At 4K MiniInfer is within 5–11% at decode. At 64K
  it is 0.68–0.77x at decode and 0.50–0.74x at prefill. Weight work is the same at every depth, so
  the growing part is attention.
  - Decode, 8B at 64K: 84.3 ms/token against 57.5. The f16 K/V read per token is 8 GiB, so 25 ms at
    the T4's 320 GB/s. The weights take about 14 ms at that bandwidth. MiniInfer's E36 split-K
    decode therefore reads K/V at roughly half llama.cpp's effective bandwidth. **This is an
    inference, not a profile.**
  - Prefill: E34's flash kernel runs one query head per CTA, so GQA groups (3–4 query heads per
    K/V head) load each K/V tile 3–4 times. llama.cpp's mma kernel packs the group into one CTA.
- **128K:**
  - llama.cpp: 1B ran; 3B and 8B ran out of memory allocating f16 KV (14/16 GiB).
  - MiniInfer: all three failed on a harness bug. `--max-ctx` was ctx+96, above the training
    context 131072. Fixed: the ladder now caps at `train_ctx`, so the prompt is 131040 at the cap.
- **1B 4K point is invalid:** first process of the session; kernels were JIT-compiling during decode
  (44.7 ms/token, warm-up 15.9 s). The ladder now primes once per model.

### E50: flash prefill v2 (`MININFER_CUDA_FLASH`); GPU A/B s22 (1.07–1.59x), default since E51

**Why (from E49):**
- 8B prefill is 0.78x llama.cpp at 4K, where weights dominate, and 0.50x at 64K. The attention
  part is about 2.6x slower than llama.cpp's.
- Reading E34's kernel against the T4 shows three costs:
  - one query head per block, so each K/V tile is fetched 3–4 times per GQA group;
  - every tensor-core B fragment is assembled from two 16-bit shared loads;
  - 35 KB of shared memory at head_dim 128, so a T4 SM (64 KB) holds one 4-warp block, too few
    warps to hide memory latency.

**What v2 changes:** `src/cuda_decode/flash_prefill2.cu`.
- A block serves every query head of one KV head: warp → (head, 16 rows), 3–8 warps.
- K fragments are 32-bit loads.
- V is stored transposed in shared memory, so its fragments are 32-bit loads too. Pads are chosen
  so fragment reads are bank-conflict free.
- 32-key tiles at d128 (about 19 KB, 3 blocks per SM) and 64-key tiles at d64.

The math is unchanged (f16 products, f32 accumulation, base-2 online softmax, P rounded to f16).
V2 needs key-major K (MiniInfer's CUDA cache) and G ≤ 8; otherwise V1 runs. V1 stays the default
until a same-session T4 A/B.

**Evidence:**
- CPU emulation `emu/emu_flash2.cpp`: 18/18 cases (G = 1, 2, 3, 4, 8; d64/d128; offsets to 300;
  NaN outside the sequence), worst 1.67e-4 × max|V| against a 2e-3 bound. E34's V1 measures at the
  same level.
- GPU tests extended, with bounds unchanged:
  - `cuda_flash_prefill_kernel_matches_host_reference` runs both kernels and adds key-major GQA
    3/4/8 cases. It also asserts which kernel ran.
  - `cuda_flash_prefill_matches_matmul_prefill` adds a v2 arm under E34's criterion.
- `gpu_session.sh flash2ab`: ABBA A/B at 4K/16K/32K on 1B/3B/8B.

### E51: s21/s22 recovered; v2 flash prefill becomes the default; f32 KVCacheX pools leave flash; runner bounds every stage

Records: `results/raw/kaggle-t4-2026-12-16/s21/` and `.../s22/`. Both runs hung in the `kvx` stage,
s21 for about 10 h and s22 for about 8.5 h, and I cancelled them. A cancelled Kaggle commit run
keeps no output files, so what survives is what the notebook log printed.

**s22 flash2ab (same session, ABBA, 2 rounds, prefill tok/s): v2 is faster everywhere.**

| model | 4K | 16K | 32K |
|---|---|---|---|
| Llama-3.2-1B Q8_0 | 1.07x | 1.15x | 1.23x |
| Llama-3.2-3B Q4_K_M | 1.10x | 1.29x | 1.43x |
| Llama-3.1-8B Q4_K_M | 1.11x | 1.39x | 1.59x |

- The min–max ranges of the two arms never overlap. Every record names the kernel it ran.
- The gain grows with context, which fits an attention-side change: GQA tiles read once per group,
  32-bit fragment loads, 3 blocks per SM at d128.
- **Decision:** V2 becomes the default (`MININFER_CUDA_FLASH=v1` restores E34's kernel).
  - This is conditional on the GPU correctness tests: the kernel test runs both kernels, and the
    model test compares against matmul prefill. s22's test stage printed only the tail of one run,
    so their GPU outcome is not yet known. If they fail in the next session, the default goes back.
- **Projection only, not a measurement:** s20's 8B prefill ratios (0.78 / 0.63 / 0.55x llama.cpp at
  4K / 16K / 32K) multiplied by these factors give about 0.87x at every depth. That multiplies
  results from two sessions. The next session's ladder measures it against llama.cpp in one session.

**s22 test failure, and the fix.** `cuda_kvcachex_prefix_reuse_matches_fresh` gave a max |Δlogit|
of 4.87e-3 against the 1e-3 same-device bound, and `cuda_kvcachex_paged_matches_native_cuda` also
failed.
- Cause: E48 turned KVCacheX's paged flash prefill on for **every** pool format. Over an f32 pool it
  rounds K/V to f16. MiniInfer's contiguous f32 cache, the reference for these tests, keeps f32
  attention.
- Fix: the adapter enables flash only for f16 and int8 pools, where the contiguous counterpart also
  runs f16 flash prefill. f32 pools keep exact split-K attention. The bound is unchanged.
- New GPU test `cuda_kvcachex_f16_and_int8_pools_match_contiguous_of_the_same_format`:
  - KVCacheX f16 and int8 pools against MiniInfer's contiguous cache of the same format;
  - prompts 17 and 130, chunked prefill at 48;
  - E34's criterion: at most 1.5x the contiguous cache's error against the f32 reference, plus the
    same-device bound, with argmax agreement outside near-ties;
  - it asserts that flash ran for f16/int8 and not for f32.
  Until now no GPU test ran MiniInfer through KVCacheX f16/int8 pools.

**s21 test failure:** a `CANDLE_DEQUANTIZE_ALL=0` run failed at 93f9ef6 (before E48). Which test is
unknown: only the tail of the stage log was printed, and the log was lost. The runner now prints
a failure digest for every failed stage.

**s22 nsys: invalid for decode.**
- The breakdown script treated the longest gap-free kernel runs as decode. At a 32K prompt, prefill
  flows into decode without an idle gap, so the 32K flash prefill (1.02 s) and the prefill GEMMs
  were counted as decode.
- `nsys_decode_breakdown.py` now cuts decode steps at `mi_pos_inc`, which runs once per token. It
  leaves out intervals with more than 1.5x the median kernel count, since those hold a prefill.
  Checked on a synthetic capture.
- The 8B 32K decode profile has to be re-run, so E36's decode bandwidth diagnosis (E49) is still an
  inference.

**The kvx hang:**
- s20 ran the same stage at KVCacheX 93099f3, and its whole session took 1 h 58 min.
- What changed since then: three GPU tests in `kernel_gpu.rs` (f16/int8 write bit-exactness and
  attention, long contexts to 65,537 positions, format rejection), plus the f16/int8 storage and
  the kernels they exercise.
- Reading the new kernels found nothing that could hang: grid-stride writes, per-warp-uniform
  shuffles, one unconditional `__syncthreads`, no early return. The host code also looked clean.
- **Not diagnosed here; E52 found the cause (a slow CPU reference, not a GPU hang).** Mitigation:
  - KVCacheX 7f56ad8: every `run_gpu_validation.sh` step runs under `timeout` (`KVX_STEP_TIMEOUT`,
    default 2400 s). Timed-out steps are recorded as such, and the GPU test steps print the running
    test's name.
  - `gpu_session.sh`:
    - per-stage limits (`STAGE_LIMIT_<stage>`; defaults 1–4 h), enforced by killing the stage's
      process tree, which is recorded as exit 124;
    - a session budget (`SESSION_BUDGET`, default 11 h, under Kaggle's 12 h), so the run always ends
      and keeps its output;
    - live progress lines, and a failure digest per failed stage;
    - Colab library paths;
    - clocks, power and platform recorded by `env`.
  - Checked locally: a hung stage was stopped and its tree left no process behind; failed and
    skipped stages were recorded.

### E52: cancelled runs keep their output; the kvx "hang" was a CPU reference; int8 KV error is the format's; repeated-context replay

**Cancelled Kaggle runs keep their files.**
- The run page says "Output 0 B", but the isolator record says otherwise (s22: 59,218,188 bytes,
  "Canceled by request").
- `https://www.kaggle.com/code/out/<run>?path=<file>` serves those files. The s21/s22 records are
  corrected from `test.log`, `kvx.log` and the KVCacheX step logs.

**The kvx stage never hung on the GPU.**
- In both sessions, every KVCacheX step through `bench-attention` passed, including
  `kernel-gpu-tests`. That makes the f16/int8 write, attention and long-context GPU tests (to
  65,537 positions) GPU-validated on a T4 at c949b89.
- `bench-formats` was the stalled step. s22 had finished `8b L16384 n1`; s21 was one case further.
  Both advanced at the same rate, about 0.5 TFLOP of CPU reference work per hour.
- Cause: `reference::dense_attention` read V one strided column per output element (4 KB jumps),
  and the bench checked all 512 rows of each prefill chunk for six arms.
- Fixed in KVCacheX b9cb059:
  - V is read row by row and rows are spread over threads; the values are unchanged, and a unit
    test keeps the old formulation;
  - the bench checks 64 spread rows per 512-row chunk;
  - every step has a time limit (7f56ad8).

**int8 KV: the E47 test fails on the format, not on a kernel.**
`cuda_int8_kv_cache_matches_f16_cache` failed identically in s21 and s22: Q8_0 weights, prompt 1,
max |Δlogit| 5.349 against the 3.0 bound fixed before any GPU run. The only argmax flip is at a
0.05 near-tie. Every other case passes, and the dequantized-weights mode passes.

New ignored CPU test `quant_noise::int8_kv_codec_error_on_the_cpu`: f32 K/V passed through the same
int8 codec on write, same prompts and forced tokens, f32 K/V as reference. Max |Δlogit|:

| weights | prompt | int8 per head vector (format) | per 32 values (q8_0 granularity) | per vector, first 4 positions exact |
|---|---|---|---|---|
| Q8_0 | 1 | 4.31 | 3.15 | 2.38 |
| Q8_0 | 17 | 1.15 | 1.00 | 0.98 |
| Q8_0 | 130 | 1.29 | 1.26 | 1.38 |
| exact | 1 | 1.59 | 0.67 | 1.54 |
| exact | 17 / 130 | 0.43 / 0.67 | 0.40 / 0.52 | 0.44 / 0.52 |

- The codec alone exceeds the bound at a 1-token prompt, before any CUDA kernel is involved.
  CUDA's 5.35 is that error, amplified a little more by its q8_1 activation path.
- The error concentrates where attention leans on the first tokens (the attention sink).
  Protecting 4 positions takes the worst case to 2.38. Finer groups help less.
- **Decision:** the test keeps its bound and keeps failing; the format is recorded as not meeting
  E47's short-context criterion with Q8_0 weights.
- Follow-up, prioritized: keep the first positions in f16 in both int8 paths (MiniInfer contiguous,
  KVCacheX pool). Real-model quality (perplexity, passkey with int8 KV against f16) decides whether
  it is worth the kernel work.

**Repeated-context replay (requirement 4).**
- `mininfer bench --scenario replay --workload F --arms no-reuse,lcp,kvcachex` replays a token-level
  workload file, request by request, through one session per arm.
- `scripts/eng/repeated_context.py`:
  - writes four workloads: shared system prompt, document rotation, branching conversation, and a
    coding-agent loop with compaction;
  - replays them through llama-server with its prompt caching on, reading `cache_n`, `prompt_n`
    and `prompt_ms` from the server, with peak VRAM sampled per process;
  - summarises both engines in one table.
- `gpu_session.sh repctx` runs all of it on the T4. llama.cpp runs two configurations: one slot
  plus the host-RAM prompt cache, and 4 slots on a unified KV the size of the KVCacheX pool.

First run, local and small (scale 256 tokens; MiniInfer on the M1 CPU, Homebrew llama-server 0.7.0
on Metal). Times are not comparable across those backends; only the token counts are:

| workload | MiniInfer no-reuse | MiniInfer lcp | MiniInfer KVCacheX | llama-server, 1 slot | llama-server, 4 slots |
|---|---|---|---|---|---|
| doc-rotation (recomputed / reused) | 2560 / 0 | 2560 / 0 | 1024 / 1536 | 1024 / 1536 | 1024 / 1536 |
| branching | 5248 / 0 | 3200 / 2048 | 1280 / 3968 | 1280 / 3968 | – |
| shared-system | 2240 / 0 | 448 / 1792 | 448 / 1792 | 448 / 1792 | – |

- **llama.cpp's built-in prompt caching avoids exactly the recompute KVCacheX avoids**, even with
  one slot: its host-RAM prompt cache restores earlier prompts. KVCacheX brings MiniInfer to parity
  here, not ahead.
- Where the two can still differ, to be measured on the T4:
  - restoring a cached prompt from host RAM over PCIe versus blocks already resident on the GPU;
  - holding twice as many contexts with int8 pools;
  - memory when concurrent sequences share a prefix.
- MiniInfer's KVCacheX arm matched the no-reuse arm's tokens in 7 of 8 requests (CPU, f32). The
  prompts are random tokens, so near-ties are common; this is reported, not asserted.

### E53: decode attention merges runs of tiles per partition (`MININFER_CUDA_DECODE_SPLITS`; default `auto` since s24)

**Why.** s20 has 8B decode at 0.95x of llama.cpp at 4K and 0.68x at 64K. The loss grows with
context, so it is in attention, not the weight GEMVs. The s23 nsys capture of 8B at 32K failed
because the model was missing, so this change comes from reading the kernel, not from a profile:
- The E36 grid has one partition per 64 positions of `max_ctx`, and the CUDA graph fixes it at
  capture.
- At 64K, 8B decode launches 1,025 partitions per KV head in each of 32 layers. Every partition
  writes G×D partial sums (2 KB for 8B).
- `mi_attn_combine` then runs one block per query head (32 blocks on a 40-SM GPU). Each thread
  loops over all 1,025 partitions in series, with an `expf` and a global load per step.
- Partitions past the context also wrote zeros, which matters for a long-`max_ctx` session serving
  short prompts.

**Change.**
- `mi_attn_part_vec` now takes a run of `tpb = ceil(tiles / n_part)` tiles per partition, computed
  on the device from `pos`, so a captured grid serves every length. It merges the run with an
  online softmax (running max and sum in shared memory, accumulators rescaled when the max grows).
- Partitions past the last run return without writing.
- The combine reads `mi_parts_used(len, n_part)` partitions.
- `MININFER_CUDA_DECODE_SPLITS` picks the grid:
  - `tiles` (default): the E36 grid. One tile per partition, so values are bit-identical to E36;
    the first tile's rescale is `exp(-inf) = 0` times zero accumulators.
  - `auto`: two waves of resident blocks, SMs × occupancy × 2 / KV heads (on a T4 for 8B, about
    40 × occupancy / 4).
  - `<n>`: n partitions.
- The scalar and int8 kernels are unchanged.

**Evidence so far.**
- CPU emulation (`emu_decode.cpp`): 526/526 cases pass, including 144 new ones: six head shapes,
  lengths 1-769, 1/2/3/5 partitions over 13 tiles, runs that end mid-tile, uneven last runs, empty
  partitions. Worst error 1.4e-7 against f64 (bound 2e-5).
- `cuda_vec_decode_attention_matches_f64_reference` now also runs 3-partition and `auto` grids on
  the GPU, with the same 2e-5 bound.
- New `bench --scenario decode-split-ab` (CUDA): one prefill per context, then every arm decodes
  from the same cache, arm order rotated. Runner stage `decsplitab`: 8B and 3B at 4K/16K/32K/64K,
  arms tiles, auto, 32, 128, max-ctx 65,664.
- **Decision rule, fixed now:** `auto` (or a count) becomes the default only if it beats `tiles` at
  32K and 64K on 8B without overlapping ranges, and loses nowhere by more than the run-to-run
  spread.

### E54: decode profile of 8B at 32K (s24, Colab T4); the norms take 1,024 threads per row

**Profile.** s24, Colab Tesla T4, MiniInfer 66a29a2, `nsys` with `--method marker` on
`mi_pos_inc`, Llama-3.1-8B Q4_K_M, f16 KV, 32,768-token prompt, 64 decoded tokens. Defaults: the
E36 tile grid and the CUDA graph decode. 124 decode steps measured, 521 kernels per token, 74.7 ms
GPU-busy per token, 2.2% idle.

| kernel | launches/token | ms/token | share |
|---|---|---|---|
| `mi_attn_part_vec_d128_g4` | 32 | 31.16 | 41.7% |
| `mmvq_gguf_q4_k` (Candle) | 128 | 25.27 | 33.8% |
| `mmvq_gguf_q6_k` (Candle) | 33 | 8.48 | 11.3% |
| `mi_attn_combine` | 32 | 5.85 | 7.8% |
| `mi_add_rmsnorm_f32` | 64 | 2.74 | 3.7% |
| `quantize_q8_1` | 161 | 0.68 | 0.9% |

How this compares with llama.cpp (s20: decode time grows 0.43 ms per 1K positions there, 0.76 here):
- **Attention is 37 ms per token here.** The partition kernel reads 4.29 GB of f16 KV in 31.2 ms,
  about 137 GB/s. The combine adds 5.9 ms. llama.cpp's implied attention cost at 32K is about
  14 ms (about 311 GB/s).
- **The weight GEMVs take 33.8 ms for about 4.9 GB, about 145 GB/s.** llama.cpp's
  context-independent cost is about 29.8 ms per token in total, so Candle's MMVQ kernels are
  roughly 15-25% slower. That is most of the gap at short context.
- **The norms took 43 µs per call for one 4,096-value row.** One block of 128 threads made 32
  serial passes over the row twice, the second reading the row back from global memory. That is
  2.7 ms per token, at every context length.

**E54 change.** `mi_rmsnorm_f32` and `mi_add_rmsnorm_f32` run one 1,024-thread block per row
(`MI_NORM_THREADS`). Each thread keeps up to 8 of its row's values in registers between the two
passes; longer rows than 8,192 values fall back to reloading. The block reduction is a 32-warp sum.
- Values change only by summation order.
- CPU emulation passes, now covering rows of 4,096, 8,192, 9,001 and 10,240 values; the worst error
  is 2.1e-7 against f64, the q8 copies included.
- Not yet GPU-run. `cuda_device_decode_matches_ordinary_decode` and the q8 GEMV tests cover the
  norms on the GPU.

### E53 result (s24, Colab T4): `auto` becomes the default

Record: `results/raw/colab-t4-2026-12-16/s24/`.
- **GPU correctness:** the decode-attention test passed on the T4 with the 3-partition and `auto`
  grids, at 2e-5 relative to f64.
- **A/B:** same session, one cache per context, greedy output identical in every arm. The `auto`
  grid's speedup over `tiles`, with no range overlap from 16K up:

| model | 4K | 16K | 32K | 64K |
|---|---|---|---|---|
| 8B | 1.01x | 1.04x | 1.11x | 1.17x |
| 3B | 1.04x | 1.07x | 1.12x | 1.18x |

- On this T4, `auto` = 50 partitions per KV head. A fixed 32 was 1–3% better still, and 128 was
  worse. The rule fixed before the run is met, so `auto` is now the default; `tiles` restores E36.
- What the gain recovers: the profile put the combine at 5.9 ms per token at 32K, and the
  partition kernel's fixed per-block work was spread over 513 blocks per KV head. E53 cuts both.
  The partition kernel's read bandwidth (about 137 GB/s at 32K) is what E55 targets.

### E55: prefetching loads in the decode attention kernel (`MININFER_CUDA_DECODE_LOADS`; default `prefetch` since s25)

Hypothesis: the E36 kernel loads one 16-byte row per lane and uses it before issuing the next
load, so each warp has one load in flight, and the shuffles and the softmax sit between loads. The
`_pf` instantiations instead:
- issue all of a lane's K rows for the tile (8 for d128, 4 for d64) before the scores;
- issue its V rows right after the scores, so they are in flight during both barriers and the
  softmax.

The arithmetic and its order are unchanged, so the values are the same. Raw 16-byte registers
(`mi_raw8`) hold the rows until they are converted. Evidence before the GPU:
- CPU emulation: 72 new `vec-pf` cases (E36 grid and 3 partitions).
- The GPU test adds prefetch arms on the tile grid and on 3 partitions.
- `decode-split-ab` accepts `<grid>+pf` arms.

Decision rule, fixed now: prefetch becomes the default only if `auto+pf` beats `auto` at 32K and 64K
on 8B without range overlap, and loses nowhere by more than the spread.

### E54 fix (s25): the norms reduce in Candle's exact order

- **What s25 found** (Colab T4, 49aa9fe). With Q8_0 weights, `cuda_device_decode_matches_ordinary_decode`
  and `cuda_q8_gemv_decode_matches_ordinary_decode` failed:

  ```
  Eager F32 diverged at step 42 with margin 0.069755554
  ```

  - With dequantized weights all 19 tests passed, including E55's prefetch arms.
  - A same-build A/B isolated the cause:
    - `MININFER_CUDA_DECODE_NORM=candle` (Candle's norms): passed;
    - E54 norms with `MININFER_CUDA_DECODE_SPLITS=tiles` or `auto`: failed identically.
  - So it is the norm, not the decode grid.
- **Cause.** E54 summed the squares in another order than Candle's rmsnorm, which the ordinary path
  uses. The resulting ulp-level differences in y pass through the q8 activation rounding of the
  E32 GEMV, and SmolLM2's greedy path then leaves the ordinary one at a 0.07 margin. The test
  accepts divergence only at near-ties (< 0.05), and that bound is kept.
- **Fix: match Candle bit for bit** (`mi_norm_sumsq`):
  - for n >= 1024, the per-thread strided sums, a xor butterfly in each warp, then a butterfly over
    the 32 warp partials;
  - for n < 1024, Candle's 32-thread stride-32 sums;
  - output `scale * x * w`.
- **Emulator.** It now requires bit-exact equality with a host model of Candle's order
  (`candle_sumsq`). The fixed kernels pass at every size; the s25 kernels fail 11 of 20 cases, so
  the check discriminates.
- **Cost.** For n < 1024 the sum runs on one warp, as in Candle. The 8B/3B rows (4096/3072) keep
  the 1024-thread path.

### E53/E55 results (s25, Colab T4, 31775d7)

Record: `results/raw/colab-t4-2026-12-16/s25/`. One 8B Q4_K_M session with f16 KV and max-ctx
65,664, one prefill per context, three rotated rounds after a discarded warm-up. Decode tok/s,
min–max over the three rounds:

| ctx | auto (50) | 16 | 24 | 32 | auto+pf | 32+pf |
|---|---|---|---|---|---|---|
| 4K | 21.34–23.57 | 21.69–25.11 | 21.82–24.89 | 21.44–24.63 | 21.32–24.22 | 21.34–24.09 |
| 16K | 18.77–19.24 | 19.21–19.46 | 18.95–19.39 | 19.22–19.49 | 19.01–19.39 | 19.07–19.43 |
| 32K | 15.73–15.77 | 15.81–15.90 | 15.75–15.82 | 16.06–16.15 | 15.81–15.88 | 15.89–15.96 |
| 64K | 11.72–11.75 | 11.83–11.92 | 11.74–11.81 | 12.03–12.06 | 11.89–11.92 | 12.05–12.09 |

Greedy output was identical in every row.
- 4K drifted down every round (23.6 → 21.3 for `auto`), most likely clocks or heat. The 4K
  ranges are too wide to separate arms.
- **E55 decision, by its rule:** `auto+pf` beats `auto` at 32K (+0.6%) and 64K (+1.5%) with no
  range overlap, and loses nowhere beyond the spread. Prefetch is now the default; `stream`
  restores E36's loads. The gain is small: the partition kernel is not limited mainly by loads in
  flight.
- **Partition count.** 32 again beats `auto`'s 50, by 2–3% at 32K/64K, as in s24.
  - Each partition's run of tiles comes from the current length on the device
    (`tpb = ceil(tiles(len) / n)`). So at every depth a count means that many partitions, each with
    about len/64/n tiles: at 32K, 16 / 24 / 32 / 50 give runs of 32 / 22 / 16 / 11 tiles.
  - The ordering is not monotone: 24 is no better than 50, while 16 and 32 both beat it. This
    is unexplained. Per KV head × partition the grids are 128 / 192 / 256 / 400 blocks, against
    200 resident slots (40 SMs × 5), so wave quantization is a candidate, untested.
  - A fixed 32 is a T4 measurement, not a rule, so `auto` stays the default. Tuning it per GPU
    (or moving to 1.25 waves) is follow-up work.

### s25 results: where 8B decode stands, quantized-KV quality, repeated context on the GPU

Record: `results/raw/colab-t4-2026-12-16/s25/`.

**8B decode vs llama.cpp (f16 KV)**, s23 → s25 (E53 + E54):

| | 4K | 16K | 32K | 64K |
|---|---|---|---|---|
| s23 | 0.916 | 1.010 | 0.750 | 0.697 |
| s25 | 0.894 | 0.966 | 0.839 | 0.810 |

Prefill: 0.854 / 0.950 / 0.887 / 0.937.

**What is left at 64K: 15.8 ms per token.**
- Context-independent: about 3.8 ms (intercepts ≈39 vs ≈35 ms).
- Attention: about 12 ms. The slope is 0.67 vs 0.49 ms per 1K positions, about 195 vs 268 GB/s of
  f16 K/V.
- The profile at 32K agrees:
  - attention is 21.5 ms (from 31.2) and the combine 0.7 ms (from 5.9);
  - Candle's GEMV kernels are now 36.6 ms of 60.1.
- The ≥0.9x target needs both closing the remaining attention-bandwidth gap (about 35% more
  effective bandwidth in the partition kernel) and a Q4_K/Q6_K GEMV on par with llama.cpp's.
  Neither is in this branch.

**Quantized-KV quality (GPU perplexity, same corpus and chunking as llama.cpp):**
- int8 costs +0.22% (1B), +0.28% (3B) and −0.09% (8B) against MiniInfer f16.
- llama.cpp's q8_0 costs −0.07% (3B) and −0.01% (8B) against its f16.
- All of it is far inside the ±5% standard error.
- KVCacheX pools match the contiguous cache exactly in both formats.
- int8 passkey: 27/27 (1B/3B/8B at 4K/16K/32K).

**Repeated context on the GPU (8B):**
- Branching: KVCacheX recomputes 1,280 tokens against llama-server's 3,200, and its summed TTFT is
  1.65x lower.
- Agent loop, document rotation and shared system prompt: the same recompute as llama-server,
  but 1.3–1.4x slower in time.

### Next (in order)

1. s23 on a T4, bounded (SESSION_BUDGET): the test stage with v2 as default plus the new format
   test; nsys of 8B decode at 32K with the fixed attribution; kvx with step limits, to name the
   hung step; the 8B/3B ladder against llama.cpp in the same session; int8 KV at 64K–128K against
   llama.cpp q8_0.
2. Decode at depth, from the profile: split-K partition size, combine traffic and the load path
   of `mi_attn_part_vec`. Screen in emulation and with a kernel microbenchmark before full models.
3. Repeated-context benchmarks with KVCacheX: shared system prompt, document chat, branching. Report
   TTFT and recompute avoided against MiniInfer without KVCacheX and llama.cpp with its prompt cache.
4. Colab (200 compute units/month, given 2026-12-16): only runs that already passed on Kaggle, and
   only for questions a T4 cannot answer (8B at 128K on a 24 GB L4; sm_80/sm_89 correctness). The
   runtime is released as soon as the results print.
5. M1: profile Metal decode (~0.8x llama.cpp at 8K and 32K depth, f16 KV both).
6. Weights on Metal/CPU are copied into anonymous memory while llama.cpp maps the GGUF; mmap +
   no-copy Metal buffers would cut resident memory on unified-memory machines (investigate).

## Session 9 (2026-12-17, Claude lead; Gemini independent audit; branch `eng/v0.5-phase3` from `eng/v0.4-longctx` `3a43085`)

Phase III ("competitive specialization, correctness and release qualification"). Full report:
`archive/reports/phase3-report.md`; correctness: `docs/correctness-report.md`; audit:
`archive/reports/audits/phase2-independent-audit.md`. **No GPU run this session**: the browser pane lost its
Kaggle and Google sign-ins, so every GPU item below is pending.

- **E56** int8 K/V differential study (CPU, machine-written, with an independent llama.cpp replay):
  away from position 0 the int8 format's error is close to llama.cpp q8_0. With Q8_0 weights most
  of the deviation is activation-quantization amplification (f16 rounding alone: median 0.436). The
  E47 failure is SmolLM2's attention sink (5.29 at chat n=1).
- **E58** sink protection: the first `MININFER_INT8_SINK` (default 4) positions are kept in f16;
  CPU 5.29 → 1.32. emu 26/26. The E47 test now runs every case under the unchanged 3.0 bound
  (sink 0 is printed for the record). New GPU test against an f64 reference.
- **E59** int8 on the graph-captured device decode step (`MININFER_CUDA_DECODE_INT8=off` disables
  it). emu: 0 failed, worst 6.66e-6.
- **E60** int8 prefill on the flash v2 kernel (follows `MININFER_CUDA_FLASH`). emu: v1 and v2 both
  worst 1.97e-4 (bound 2e-3 × max|V|).
- **E57** (subagent; reviewed and committed by the lead) Q4_K/Q6_K GEMV on the q8 input, 1/2/4 warps
  per row (`MININFER_CUDA_GEMV_K`, default `candle`). emu: 5,232 checks, 0 failures.
- **Harness** (subagent; reviewed): 5 reps, rotated, exact-PID VRAM, clocks, llama.cpp nsys/ncu,
  fair llama-server arms, manifests. Stage `p3ab` runs same-session A/Bs of E57/E59/E60.
- **E61** `bench --scenario concurrent` plus the llama-server concurrent harness
  (`scripts/eng/shared_prefix.py`, stage `sharedpfx`). CPU: 8 sessions sharing a 512-token prefix
  in a 48 MiB budget run all at once on the shared pool vs 2 at a time unshared, with makespan
  3.0 s vs 13.5–14.7 s. Exact mode gives identical tokens across arms.
- **E62** passkey with prose filler and decoys; stage at 64K/128K, int8 and f16.
- CI on the merged branch: build, clippy, feature and CUDA compile jobs green (Linux nvcc PTX of
  the new kernels, Windows CUDA build). **Correction (s26 day):** the `model` job (ignored model
  tests, three OSes) failed from 0b5f552 on: `int8_kv_differential_study` (E56) panicked without
  `MININFER_STUDY_OUT`. Earlier entries called CI all green; they missed that job. Fixed by
  defaulting the study's output to a temp folder.

### s26 (Kaggle commit run 384176891, T4, a50d06f)

Record: `results/raw/kaggle-t4-2026-12-17/s26` (49 report hashes match the run's manifest; the
summary is verbatim and recomputes exactly from the transcribed points).

- Tests, both weight modes: 22/23 and 21/23. Passed on a GPU for the first time: the int8 cache
  test that failed in Phase II (E58, every case, 3.0 bound), E59's graph-vs-eager int8 test, both
  E57 tests (quantized mode). Failures were test bugs: the int8 f64-reference test passed
  `(1, kvh, s, d)` K/V to `append` (never reached a kernel); the k-quant matmul test ran the T4 out
  of memory on the 3B head in dequantized mode. Both fixed in 5fadbf0; re-run pending.
- p3ab (3 rounds, rotated, one run per round):
  - E60 int8 prefill v2/v1: 8B x1.019 / 1.122 / 1.189 at 4K / 16K / 32K; 3B x1.002–1.029. Kept.
  - E59 int8 graph decode on/off: 3B x1.016 / 1.197, 8B x1.007 / 1.128 at 4K / 32K. Kept (default).
  - E57 vs Candle: nw1 x1.023–1.055, nw2 x1.006–1.013, nw4 x0.969–0.996. `nw1` became the
    default on cc 7.5 only (`GemvK::for_device`); `MININFER_CUDA_GEMV_K` still overrides.
  - Greedy tokens identical across arms in all 66 comparisons. Weak evidence: the filler prompt is
    repetitive and both models copy its pattern.
- nsys skipped: `SESSION_BUDGET=6600` was too small for a 4293 s p3ab stage.

### Next (in order)

1. ~~Owner sign-in~~; ~~s26~~ (above).
3. s27 (Kaggle quota resets Sat 2026-12-19): `test` (the two fixed tests), `ladder,int8ladder`
   8B/3B 5 reps, `passkey`, `sharedpfx`, `repctx`, `nsys` 8B 32K.
4. s28: KVCacheX `kvx` with `bench-formats`; commit its artifacts.
5. Fill measured results into archive/reports/phase3-report.md; fix the stale docs the audit listed.

## Phase IV (branch `eng/v0.6-phase4`; KVCacheX `kvx/v0.4-batched`) — durable state in archive/reports/phase4/

Started 2026-12-21 from 007fc67. Read archive/reports/phase4/STATE.md first; this log keeps only the narrative.

- **Pin audit.** Phase III pinned KVCacheX c949b89; the kvx stage tested 6064bdb. Their linked code
  is identical (empty diff over crates/, paged-attention, kernels). Phase IV re-pins to the
  `kvx/v0.4-batched` head (f36d8ee), and `gpu_session.sh` now defaults `KVX_REF` to the Cargo.toml pin.
- **P4-E63 batched paged decode** (KVCacheX `batch.rs`, `kernel_batch.cu`; MiniInfer `KvxBatch`,
  opt-in `MININFER_KVX_BATCH=on`): one CSR plan per step, one write + one split-K decode (+ combine)
  per layer for the whole batch, vector lane slices, optional seq-fastest block order. CPU emulation
  111/111 cases ok (worst 2.7e-5 rel); GPU validation in s29.
- **P4-E64** int8 KV in the batch engine with a KVCacheX CUDA pool (paged int8 has no sink protection).
- **P4-E65** native llama.cpp explicit-sharing harness (`scripts/eng/llama_shared.cpp`, C API,
  `llama_memory_seq_cp`); compiles against b12918 and b13552 headers.
- **C-1 (validity).** `mininfer perplexity` ignored `--cache`; the `kvxquality` stage's KVCacheX
  arms measured the contiguous cache. No published claim used them. Fixed in fe7d4ad, with a GPU test.
- **Harness.** sharedpfx control workload runs first; current llama.cpp via `LLAMA_TAG=b13552`
  (#32358 cross-slot sharing evidence recorded from the server log); xInfer arm (Rust, pinned
  e92d65f); mistral.rs rejected for T4 (upstream minimum is Ampere). lcppl takes a cache field; nsys
  profiles several depths per session with clocks/power logged.
- **GPU runs.** s29 (385660123): kvxbatch, tests, sharedpfx 8/16 + control. s30 (385667029, parallel):
  paged-int8 ppl, B5 nsys 4K/32K, llama.cpp b13552 + xInfer arms.
- **s29/s30 results (2026-12-21).**
  - Batched decode: ×1.8–2.5 attention-only (f16, 8K, B4–16). End to end at B=8, decode ×1.59 (227 → 142.5 ms/step) and makespan ×1.33 on shared-8.
  - Batched was faster than per-seq in 14/14 paired rounds.
  - CUDA tests: 24/24 with dequantization off. With it on, OOM in two tests and a hang in reference mode: open, s31 `dbg` stage.
  - Paged int8 at 8B 32K: ppl +0.058%, so no sink protection is needed.
  - B5: MiniInfer's GEMV takes 17% longer at 32K because the decode SM clock is 17% lower under the 70 W cap.
  - llama.cpp b13552 `kvu` is ×1.90 faster than MI per-seq on shared-8, so the E61 claim is scoped to b12918.
  - Harness bugs found: the native arm was never built (wrong stage), xInfer's dependencies drifted (lockfile pin), and the reference-mode test asked for f16/int8 pools.
  - Records: results/raw/kaggle-t4-2026-12-21/{s29,s30}.
- **s31/s32 (2026-12-21/22).**
  - s31 (386006657, 1.69 h): same-session shared-8/16 × 3 rounds. MI batched ×1.40 / ×1.53 slower than llama.cpp b13552; native C-API sharing = `kvu`. In dequantized mode the s29 OOMs were tests sharing one process, and the hang did not recur; the batched test fails only on the f16 pool (2.96e-3 > 1e-3).
  - s32 (386056504, 1.41 h): diagnostics show the f16 gap is rounding amplification (10–41% of each path's own f16 error; batched/per-seq error 0.90–1.19). The criterion is left to the owner. shared-8 repeat ×1.35. xInfer rejects 9k-token sessions (per-request cap = pool / max-num-seqs = 4456).
  - Records: results/raw/kaggle-t4-2026-12-21/{s31,s32}. Phase IV Kaggle total 10.39 GPU-h, Colab 0.
