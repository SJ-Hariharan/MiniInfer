# Engineering log: KVCacheX + MiniInfer (Claude lead, Codex partner)

Started 2026-12-07. Evidence labels: **MEASURED** (numbers below, raw files named),
**OBSERVED** (seen but not quantified), **UNTESTED** (not run). Append-only; newest entry last.
The resumable summary is [HANDOFF.md](HANDOFF.md).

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
Packet: `docs/dev-notes/codex-task-01-cache-decode-ab.md` on branch `eng/codex-cache-decode-ab`.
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

### Codex task 02: adversarial review of E24-E26 and K1 (read-only), `docs/dev-notes/codex-task-02-review.md`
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
