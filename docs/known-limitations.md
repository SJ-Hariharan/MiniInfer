# Known limitations

> CPU sections updated 2026-12-25 for the current CPU kernels. GPU sections are from `eng/v0.5-phase3` (s27, 2026-12-19) and
> `eng/v0.6-phase4`. The GPU tests ran again on a T4 on 2026-12-25 (`results/raw/colab-t4-2026-12-25b/`): all pass with quantized weights;
> with `f32` weights the `f16` batched-decode test misses its bound (docs/platform-support.md). That run also timed what changed; the other GPU speeds are older.

## Scope
- Three architectures: dense `llama`, `qwen2` (Qwen2.5) and `qwen3` GGUF. Gemma, MoE, RoPE
  scaling and partial RoPE are rejected at load time (docs/model-support.md). Mistral files that llama.cpp's converter marked as
  `llama` load but are untested; a sliding window would not be applied.
- Validated models:
  - `SmolLM2-360M-Instruct`: the reference Q8_0 file and a local Q4_K_M requantization (E16);
  - `Llama-3.2-1B-Instruct` Q8_0: perplexity agreement with llama.cpp, and tests in both numeric
    modes (E19);
  - `Llama-3.2-3B-Instruct` and `Llama-3.1-8B-Instruct` Q4_K_M: run on CUDA (T4) to 64K and, for
    8B, 128K, with retrieval checked at 64K/128K (s27). Perplexity against llama.cpp: 3B on the CPU
    +0.17% (below), 8B on CUDA +0.28% at 32K (s28, below).
  - `Qwen2.5-0.5B-Instruct` and `Qwen3-0.6B` Q8_0: perplexity against llama.cpp on the CPU, `verify-reuse`
    on x86 (`results/raw/m1-qwen-2026-12-25/`, `results/raw/colab-t4-qwen-2026-12-25/`). On the short text three of eight CPU comparisons
    missed our 0.15% limit (+0.23%, +0.23%, -0.27%); on the long one all are within it. With `f32` weights the engines agree to 0.002%, so the misses are rounding of the 8-bit
    products and of attention in both (`results/raw/m1-qwen-f32-2026-12-25/`; checked on the M1 only, while the -0.27% was on x86).
  - `Llama-3.2-3B-Instruct` Q4_K_M also misses the 0.15% limit with the current activation function: +0.17% on the short text, +0.12% before. Changing only the last digit of that function moves it from +0.01% to
    +0.25% (four tries), so the limit is smaller than the rounding noise on this text. All our values there are above llama.cpp's (`results/raw/m1-speed-2026-12-25/`). On the long text it is within the limit: +0.014%, with a standard error
    of 0.05% (`results/raw/m1-clean-base-2026-12-26/`).

  Other llama and Qwen GGUFs are accepted by the validator but untested.
- Q5_0-heavy files (such as that Q4_K_M) are slow: Candle has no repacked CPU kernel for Q5_0
  (CPU prefill ~41 tok/s in E16; the Q8_0 file now reaches about 1000), and llama.cpp was ~2x faster on Metal on that file.
- The server (`mininfer serve`) runs on one machine, with one API key at most and no TLS: between machines, put a tunnel or a reverse proxy in front ([server.md](server.md)). It has no tools, log
  probabilities or penalties. Answers in JSON parse, and fit their schema, unless `max_tokens`, the context limit or a stop string cuts them. Only a part of JSON Schema is understood: 4,550 of the 11,306 schemas
  of MaskBench. The others are refused, most often for `pattern`, `format`, `allOf` with several entries or a top that is not one object. With `--cache kvcachex`, a request with `cache_prompt: false` is kept apart
  from all others: it finds nothing in the cache and leaves nothing for them. Without a key, only requests whose `Host` is this machine are answered.
  A client must keep its side of the connection open until it has the answer: one that closes it is taken to have left, and its request is dropped. By default it answers one request after another and reuses the previous prompt. `--parallel N` answers N at once; only
  with `--cache kvcachex` do these reuse earlier prompts. One thread drives the engine. If the engine fails, every open request gets an
  error and the cache starts empty. Multi-sequence execution also exists as a library engine and the `batch` command (batched decode, requests join and leave between decode steps). By
  default a joining request's prefill runs whole and stalls decode; `--schedule chunked:N` or
  `mixed:N` interleaves it (lower tail inter-token latency, later first tokens; measured only
  on the M1 CPU). There is no preemption, no latency-targeted budget, and attention is computed
  per sequence (see docs/architecture.md section 11).
- Chat formatting: ChatML and Llama 3 templates are understood (no Jinja engine). Use `--raw` for
  other models. BOS follows llama.cpp: the GGUF's `add_bos_token`, else
  llama.cpp's per-vocabulary default.

## Numerics
- On the CPU, results do not depend on chunk size, batching, prefix reuse or threads (`mininfer verify-reuse`). This was
  checked with SmolLM2-360M Q8_0, Llama-3.2-1B Q8_0 and Llama-3.2-3B Q4_K_M on an M1 and on an
  AMD EPYC (AVX2, with the kernels of 23 December; the current ones were tested on x86 with the test suite only), and with a synthetic model on other x86 and Arm CPUs in CI. It holds on one machine and one version of its operating system: other CPU families give other bits,
  and so did the same program after an update of macOS, probably because the rotary table uses the system's `sin` and `cos` (`results/raw/m1-clean-base-2026-12-26/`).
- On Metal and CUDA this does not hold. With quantized weights, results depend on evaluation shape (chunk size, cache
  layout) at the 1e-1 to 1e0 logit level, and greedy outputs can differ at near-ties (experiment log E2).
- Greedy output can therefore differ from llama.cpp at near-tie steps (observed once, margin
  0.018 logits).
- CUDA with quantized weights (RTX 4070 Laptop GPU, E23): one CUDA-vs-CPU comparison reached
  3.32 logits against its pre-set 3.0 bound (the same test passed on the T4). Both sides quantize
  activations, differently (CPU int8, CUDA Q8_1), so this compares two approximations; with f32
  weights CUDA and CPU agree to 3e-4, and CUDA perplexity is within 0.038% of llama.cpp. The bound
  was not loosened; the test fails on that GPU.
- f16 KV cache: perplexity within 0.13% of f32 KV on the project-docs corpus (E17); no
  task-level evaluation.
- int8 KV on the CPU (`--cache kvcachex --kv-dtype int8`): no position is kept in f16, so SmolLM2's first position (see the next
  entry) is stored badly. After that one token, a logit moved by 4.4 against f32 K/V (f16: 2.0); after whole chat prompts by 1.5
  (f16: 1.1). Perplexity moved by at most 0.05% (`results/raw/m1-exact-2026-12-22/kv_error/`, `.../ppl/`).
- int8 KV cache on CUDA (`--kv-dtype int8`, one f32 scale per head vector): characterized only
  on SmolLM2-360M and the Llama-3 family (E56, CPU). SmolLM2's first position carries outlier
  channels (an attention sink) that a per-vector scale represents poorly, so the first
  `MININFER_INT8_SINK` positions (default 4, max 16) are kept in f16 (E58). Models with stronger or
  later sinks may need a larger value. E58, E59 (int8 graph decode) and E60 (int8 flash v2 prefill)
  pass their GPU tests on a T4 in both weight modes (s26, s27). Retrieval with int8 KV: 12/12 at
  64K and 128K on 8B (s27). There is no f16 reference at 128K, because f16 does not fit the T4.
  Long-context perplexity (s28, one run, 8B): int8 is −0.003% from f16 at 32K and +0.018% at 64K;
  at 128K there is an int8 value only. MiniInfer's CUDA f16 perplexity is 0.28% above llama.cpp's at
  32K, and the cause is unknown. The int8 tolerance policy
  awaits an owner decision. See docs/correctness-report.md.
- `MININFER_CUDA_GEMV_K` (E57, Q4_K/Q6_K GEMV) defaults to `nw1` on compute capability 7.5 (T4),
  where it measured 2–5.5% faster decode than Candle's GEMV; other architectures keep Candle's
  kernel because it was not measured there.

## Performance
- CPU, M1, 4 threads, `f16` K/V: prefill is 0.95x to 1.00x of llama.cpp's default speed (06a0bf6), medians of paired rounds on three models at 512 and 2048 tokens (Llama-3B at 512: 0.63x to 0.95x in three pairs); single rounds vary far more
  (`results/raw/m1-speed-2026-12-25/`). llama.cpp's results then depend on the chunk size.
- CPU, x86 with AVX2, 4 threads, with the kernels of 23 December (`results/raw/kaggle-cpu-2026-12-23/`; the later ones were not timed against llama.cpp there): faster than llama.cpp's defaults or even with them on two small Kaggle
  machines and on a hosted Xeon 8573C without visible AMX (`results/raw/hosted-cpu-2026-12-23/`). **Not measured with the current kernels:** CPUs with AMX, where llama.cpp is much faster, and more than two x86 cores. With the earlier kernels llama.cpp
  was far ahead on an i9 with 24 threads (see below).
- CPU, Arm Neoverse V3: llama.cpp built without SVE reads prompts 1.5x to 1.6x as fast as MiniInfer (SmolLM2, 512 and 2048 tokens, different runs on the same CPU model). Our comparison of 23 December
  used llama.cpp's native build, which is 2.1x to 3.6x slower there (`results/raw/llama-cpp-reuse-2026-12-24/hosted/`).
- Guessing ahead helps where an answer repeats earlier text, and does nothing for new text. On the CPU, how many guesses pay off was fitted to one M1 with one small model; elsewhere
  it may guess too much or too little. On CUDA it is decided from the times measured during the answer. Wrong guesses still cost time: chat with Llama-3.2-3B on a T4 was 0.98x as fast in the median and 0.88x in the
  worst pair (`results/raw/colab-t4-2026-12-25b/`). It never changes an answer. On CUDA only greedy answers are guessed, one request at a time, with the contiguous cache and `f32` or `f16` K/V; on Metal nothing is.
- Decoding from KVCacheX blocks on the CPU runs at 0.941x of the contiguous cache's speed after 512 tokens and at 0.872x after 2048 (idle M1, SmolLM2-360M, `f16` K/V: `results/raw/m1-clean-base-2026-12-26/`).
- Metal prefill uses Candle's fused `sdpa_full` kernel by default (`metal-sdpa`, E14). In a paired
  in-process A/B on one M1, prefill is 1.13x, 1.94x, 2.33x and 2.91x faster than with matmul
  attention at 64, 512, 1024 and 1984 tokens. In the slower GPU state (E14b), prefill is roughly
  flat at 906–950 tok/s from 128 to 1984 tokens, and llama.cpp is still 1.28–1.43x faster.
  In the like-for-like f16-KV run (E22, faster GPU state) MiniInfer prefill is 1471–1584 tok/s
  and llama.cpp is 1.29–1.40x faster; decode is within 10% either way.
  `--prefill-attention matmul` selects the matmul path.
- Candle 0.11.1's in-kernel causal masking (Metal `sdpa_full`) leaks future keys: reproduced on
  the M1 for 24 of 49 tested shapes, exactly when the key length is a multiple of the key block
  (32 at head_dim 64) and the query length modulo 32 is not 0 or 1, with errors up to 2.75
  (`examples/sdpa_causal_repro.rs`). Two causes: an unclamped key-block limit and a too-narrow
  masking window. Fixed upstream only in the open PR huggingface/candle#4062. MiniInfer passes an
  explicit causal mask on every shape that is not provably safe (E14, docs/upstream-candle.md).
- The fused prefill was measured on one M1, one model and f32 KV (for speed). f16 KV is checked
  for correctness only, not for speed.
- Metal decode attention defaults to Candle's fused SDPA kernel (`metal-sdpa`, E13b); grouped
  matmul remains available with `--decode-attention matmul`, and is used automatically for any
  step whose K/V layout the kernel cannot index. The gain (+4.9% to +21.0% decode from 64 to 1984
  tokens) was measured on one M1, one model and f32 KV only. The default adds a one-time SDPA
  pipeline compile to the warm-up (4.4 s cold in one run). Metal prefill also uses the fused kernel
  by default (see the bullet above).
- Metal requires row-major K (Candle's Metal matmul rejects the transposed prefix view), so
  the CPU layout optimisation does not apply there.
- Decode on the CPU slows with context (110 / 77 tok/s at 512 / 2048 tokens on the M1; 50 at 4096 with earlier kernels) as attention cost grows.
- On the Windows laptop (E23) llama.cpp is much faster. With CUDA, MiniInfer decodes at ~90 tok/s
  at every context length against llama.cpp's 327-376 (fixed per-token overhead: many small
  kernels and a host sync per token, no CUDA graphs). Its prefill peaks at 512 tokens and then
  falls, because CUDA attention is unfused matmul attention. On the i9-14900HX CPU with 24
  threads, llama.cpp prefills 4-5x and decodes 2-2.6x faster. MiniInfer's 24-thread decode there
  is slower than its 4-thread decode on the M1. Cause not isolated; a `--threads` sweep is the
  next step. Candle picks its AVX2 kernels at run time, so the build flags are not the cause.
- **Long context on a T4** (s27, 5 repetitions per side, Llama-3.1-8B / 3.2-3B Q4_K_M, against
  llama.cpp with flash attention):
  - **f16 KV decode:**
    - 8B: 1.01x / 0.90x / 0.87x / 0.84x of llama.cpp at 4K / 16K / 32K / 64K (4K: no difference
      established);
    - 3B: 0.90x / 0.81x / 0.94x / 0.84x.
    - Most of the per-token time is Q4_K GEMV (65%) and decode attention (32%). The gap to llama.cpp
      is 8.3 ms per token at 8B 32K; where it comes from is not established.
  - **f16 KV prefill:** 0.86–0.94x.
  - **int8 KV:**
    - against llama.cpp's q8_0 KV: decode 1.62x / 2.14x faster at 32K / 64K (2.90x at 128K, 3 reps),
      prefill 0.90–0.98x;
    - against llama.cpp's f16 KV, where it fits: 0.94–0.96x (cross-stage).
  - Both engines fit 8B at 128K with 8-bit KV on a 15 GiB T4.

  Details: `archive/reports/phase3-report.md` §4, `docs/competitive-analysis.md`.
- **KVCacheX against llama-server (8B, T4, s27; superseded for current llama.cpp, see below):**
  - **Won against b12918:** concurrent sessions sharing a long prefix, at an equal KV budget
    (0.61–0.71x makespan). **Does not hold against llama.cpp b13552:** with `--kv-unified` and
    cross-slot prefix copy (llama.cpp #32358), llama-server finishes 8 / 16 sessions 1.40x / 1.53x
    faster than MiniInfer's batched decode and 1.84x / 2.30x faster than its per-sequence decode
    (s31, same session, 3 rounds).
    `archive/reports/phase4/BENCHMARK_RESULTS.md`.
  - **Loses:** sequential repeated-context workloads (1.27–1.31x slower warm TTFT), except warm
    branching.
  - Paged attention without prefix sharing is slower than llama-server. Phase IV's batched paged
    decode (`MININFER_KVX_BATCH=on`) makes decode 1.59x faster at B=8 (s29), but prefill is
    unchanged and slower than llama.cpp's.
- On a Kaggle T4 with one GPU per engine (s19, 2026-12-12): decode is level with llama.cpp, and
  llama.cpp prefills 1024–2048-token prompts 1.27–1.29× faster (cause not isolated; MiniInfer's
  prefill rate falls after 512 tokens while llama.cpp's keeps rising to 1024). The default GEMV mode `auto`
  keeps a repacked copy of the Q8_0 weights when the GPU has room, so MiniInfer used 1.5–1.7× llama.cpp's
  GPU memory there; `MININFER_CUDA_GEMV=q8` drops the copy for 2.5–5.4% slower decode (E39). Only two small
  models (360M, 1B) on one GPU type were measured; earlier T4 llama.cpp comparisons (s13–s18) split
  llama.cpp over two GPUs (E38).
- Benchmarks on this machine are noisy (single passes of llama.cpp Metal ranged 437–1716
  tok/s); compare medians over rotated rounds only (docs/benchmark-methodology.md).
- Metal GPU performance states (E14b): each process ran in one of two states about 1.6x apart,
  affecting all engines alike (llama.cpp prefill about 2150 tok/s in the faster state, about 1230
  in the slower one). Compare medians over rounds, not single processes; the upper ends of ranges
  come from the faster state.

## Memory
- On the CPU, Q8_0, Q4_K, Q5_K and Q6_K weights are packed once for MiniInfer's kernels and the GGUF copy is dropped.
  For formats that Candle repacks itself (such as Q4_0), Candle 0.11.1 keeps both copies, and MiniInfer cannot free
  either (E15). The estimator accounts for that.
- Weights are read into memory (not memory-mapped) because Candle's quantized storage owns
  its buffers.
- With `CANDLE_DEQUANTIZE_ALL=1` on Metal, the three `tests/metal_prefill.rs` model tests each load
  two f32 copies of the model at once. Run in parallel on a 2026-12-10 M1 run, two of them failed
  with `kIOGPUCommandBufferCallbackErrorOutOfMemory`. Serially (`--test-threads=1`) all four pass. In
  f32 mode on Metal, run the suite with `--test-threads=1`.
- The KV cache reserves `max_ctx` up front by design (predictable peak); a short
  conversation in a large context still pays for the whole reservation.
- The KVCacheX cache stores f32, f16 or int8 K/V on the CPU and on CUDA (`--kv-dtype`; BF16 is rejected). On CUDA the
  default is f16, as for MiniInfer's own caches (f32 with `MININFER_KVX_ATTN=reference`). Up to 2d011f5 it was f32. Its pool is sized up front
  (`--kvx-pool-contexts` x `max_ctx` positions for a session). An f16 write of a value beyond
  +-65504 is rejected with an error, as in the native CPU cache.
- KVCacheX has no Metal storage: `--cache kvcachex` on the Metal backend is an error.

## Backends
- See docs/platform-support.md. macOS on Apple Silicon (CPU and Metal) is validated on one M1.
  Native Windows CPU and CUDA were validated and benchmarked on one laptop (i9-14900HX, RTX 4070
  Laptop GPU, CUDA 12.8; E23). Linux and Windows CPU are also tested by CI. WSL2 is untested and
  only a fallback.
- The first build downloads crates.io dependencies and the pinned public KVCacheX repository
  (Cargo resolves the optional dependency even when the `kvcachex` feature is off; it is compiled
  only with that feature).
- CUDA (`cuda`, `kvcachex-cuda`): compiled by CI in NVIDIA's Linux CUDA container without a
  GPU. Run and passing on the Tesla T4 on Kaggle and on Colab (Linux, sm_75; GPU_VALIDATION.md).
  The kernels need sm_75 or newer, and no sm_80+ GPU has been run. `cuda` (not
  `kvcachex-cuda`) also run on an RTX 4070 Laptop GPU on native Windows (E23). Not run on other
  GPUs.
- Do not share one CUDA device between threads that run forward passes at the same time. In E23,
  concurrent tests on one device gave NaN and wrong logits. The likely cause is a scratch buffer
  that Candle shares across per-thread streams (docs/upstream-candle.md, section 4). MiniInfer's
  commands use the GPU from one thread, and the CUDA tests hold a lock.
- Windows CUDA builds print MSVC `LNK4098` (static vs dynamic C runtime between Candle's CUDA
  kernel library and Rust). It was harmless in E23.
- Q8K / Q8_1 weights pass validation but Candle's Metal GEMM rejects them; untested.
- Metal first use compiles pipelines (~19 s on a cold first prefill without warm-up).
- Metal and llama.cpp runs need to run outside a restrictive sandbox (Metal device creation
  is blocked inside the development sandbox).
- Candle's `quantized_llama`, used as the independent reference in the tests, ignores
  `rope_freqs.weight`, so it is not a valid reference for Llama 3.1/3.2 files; for those the
  cross-check is perplexity agreement with llama.cpp (docs/upstream-candle.md).

## Testing
- Tests that need a downloaded model are `#[ignore]`d with a reason and fail if run without
  the files (`cargo test -- --ignored`); a fresh clone reports them as ignored, not passed. The
  model-independent suite (unit tests, a synthetic GGUF through the full forward pass against
  Candle's reference, CLI smoke tests) always runs.
- Perplexity is measured on two texts: this project's documentation (512 and 2048 tokens) and llama.cpp's (2048 tokens), and on CUDA with
  contexts up to 128K. It shows agreement with llama.cpp, not general model quality. No task-level evaluation. Long-context quality
  evidence is retrieval only: passkey with prose filler and decoys, 2 seeds per depth (s27).
- LM Studio and Ollama were not benchmarked (LM Studio is not installed; the Ollama server
  was not running and was not started). MLX-LM was compared on converted weights, not the
  same file.
