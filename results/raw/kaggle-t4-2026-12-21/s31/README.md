# s31: Kaggle T4, run 386006657 (notebook38ab00bb85 version 8), 2026-12-21

- Clone at start: `f0c9d3c`. Code is identical to 654bf93; the later commits change docs and records only.
- Stages: env, setup, build, dbg, sharedpfx.
- llama.cpp `b13552`; KVCacheX 8f7034e.
- "Successfully ran in 6092.1 s". Stage exits: env 0, setup 0, build 0, **dbg 1**, sharedpfx 0.
- The run manifest (`manifest.json`, written at the end) lists every output file with its sha256.
- Byte copies in this folder, each with a sha256 equal to the manifest's:

| file | bytes | sha256 |
|---|---|---|
| `sharedpfx_summary.txt` | 3143 | 7d9a8dde65ec08b039d166210e3db18baab66f5ee6590d882cd280bec5af4a28 |
| `dbg/batched_m1_default.log` | 4415 | 271b13f6c72845d861777fd2a28ac47d9020f141e50670a627179b7dfae57684 |
| `dbg/batched_m1_reference.log` | 2412 | 0c6bedc5ed22669591896cf4f39b8dddc91ae6265f873ba3d074c8cbaf17649e |
| `sharedpfx/xinfer_build.log` | 247 | a96bf18474bc74aaa584873de13befcaf953650a47b6fbcb5da743d4772e15d2 |
| `sharedpfx/llama_shared_build.log` | 140 | 7d7b4430a4fe87bbf513e2ce0c57bf8bc15738f313a0acdad7bb42c82910d8a3 |

These files were also verified against the manifest in the browser but not copied:

| file | sha256 |
|---|---|
| `dbg.log` | 9de51177… |
| `dbg/batched_m0_default.log` | fd9095f0… |
| `dbg/batched_m0_reference.log` | 5e81d0fb… |

Other numbers below are read from the run's files without a copy.

## dbg: the s29 dequantized-mode failures

The batched test (`kvx::cuda_kvcachex_batched_decode_matches_per_sequence`) was run alone, once per numeric and attention mode:

| spec | result |
|---|---|
| `CANDLE_DEQUANTIZE_ALL=0`, default kernels | pass (f32 / f16 / int8 pools; gaps 0.3–0.75 logits against a bound of 3; quantized activations amplify any difference) |
| `=0`, `MININFER_KVX_ATTN=reference` | pass (f32 pool only, since 654bf93) |
| `=1`, reference | **pass** (f32 pool; gap 2.2–3.1e-5 against 1e-3). The s29 1.5 h hang did not recur in its own process. |
| `=1`, default | **FAIL**: f32 pool gap 2.0–2.8e-5 (passes); **f16 pool, sequence 0: max \|Δlogit\| 2.958e-3 > 1e-3**, no argmax disagreement; the panic stops the test there |

The same test passes in the other three specs.

Every other `tests/cuda.rs` test, run in its own process with `CANDLE_DEQUANTIZE_ALL=1`, exits 0. That includes:
- `cuda_kquant_gemv_matches_candle_qmatmul`, which hit OOM in s29 when run in one process with the rest;
- `kvx::cuda_kvcachex_perplexity_uses_the_pool`, the C-1 test's first GPU run.

`cuda_kquant_gemv_decode_matches_candle` peaks at **14767 MiB** of the T4's 15 GB. So the s29 OOMs are explained by tests sharing one process: earlier fixtures stay resident while a later test needs ~14.8 GB. It is a harness limit, not a defect in the code under test.

### The f16 pool gap

KVCacheX's kernel-level test (s29 `batch_gpu`) puts f16 batched vs single-sequence at ≤ 1.2e-7. Both MiniInfer paths convert q/k/v to f32, write through bit-identical write kernels, and accumulate in f32.

The leading hypothesis: f16 storage rounding amplifies a ~1e-7 difference in the hidden state. Such a difference can flip the f16 rounding of a newly written K/V element (1 ulp ≈ 5e-4 relative), which moves later logits by ~1e-3. The f32 pool has no such rounding step.

This is unproven. MiniInfer 6e53ae5 adds diagnostics to the test (per-step gaps, and each path's distance to the f32-pool run) without changing the assertion. s32 runs it.

## sharedpfx: shared prefix, paired in one session (3 rounds each, arm order rotated)

Workload: 8B Q4_K_M, 8192-token shared prefix + 256 own tokens per session, 128 generated tokens, KV budget 49152 tokens. Medians [min–max]:

| sessions | arm | makespan ms | gen tok/s | TTFT p50 ms | TTFT p95 ms | VRAM MiB |
|---|---|---|---|---|---|---|
| 8 | MiniInfer per-seq | 46052 [42908–46109] | 22.2 | 13653 | 15261 | 11266 |
| 8 | MiniInfer batched | 35113 [34597–35279] | 29.2 | 13743 | 15378 | 11266 |
| 8 | llama.cpp `kvu` (b13552) | **25084** [25061–25882] | 40.8 | 10537 | 11297 | 10834 |
| 8 | llama.cpp native-share (C API, `llama_memory_seq_cp`) | 25852 [25824–26202] | 39.6 | 10736 | 11763 | 10936 |
| 16 | MiniInfer per-seq | 63252 [63210–63281] | 32.4 | 15134 | 18078 | 11266 |
| 16 | MiniInfer batched | 42170 [42062–42215] | 48.6 | 15243 | 18190 | 11266 |
| 16 | llama.cpp `kvu` | 27826 [27804–28115] | 73.6 | 12056 | 14246 | 10840 |
| 16 | llama.cpp native-share | **27534** [27500–28146] | 74.4 | 11996 | 14051 | 10940 |

- MiniInfer batched makespan relative to the best llama.cpp arm: **×1.40** at 8 sessions, **×1.53** at 16.
- MiniInfer per-seq: ×1.84 and ×2.30.
- Both llama.cpp arms reuse the same 57344 / 122880 prefix tokens as MiniInfer. Native sharing through the C API is no faster than llama-server's cross-slot copy.
- Batched decode, ms/step (`stats`, r1): 8 sessions 226.5 → 153.9 (×1.47); 16 sessions 346.9 → 179.7 (×1.93). Prefill is 13.8–18.5 s in both arms.
- Batched beat per-seq in every paired round (6/6).

### Output tokens

128 per request; batched r1 vs per-seq r1:

| sessions | identical sequences | where the others first differ |
|---|---|---|
| 8 | 6/8 | s0 and s2, at token 1 (as in s29) |
| 16 | 13/16 | s0 at 6, s2 at 3, s4 at 88 |

Each arm is identical across rounds (r2 = r1).

## xInfer

Not built: `rustup could not choose a version of cargo to run … no default is configured`. The VM has no default toolchain, and xinfer's checkout does not see MiniInfer's `rust-toolchain.toml`. Fixed in 6e53ae5 (`RUSTUP_TOOLCHAIN` taken from that file); re-run in s32.
