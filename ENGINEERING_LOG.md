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
