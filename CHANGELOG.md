# Changelog

Short form. Evidence for every performance claim: [BENCHMARKS.md](BENCHMARKS.md),
[ENGINEERING_LOG.md](ENGINEERING_LOG.md) (experiments E1–E62), [archive/reports/phase3-report.md](archive/reports/phase3-report.md)
and `results/raw/`.

## Unreleased

### Added
- **CPU results no longer depend on scheduling.** A position gets the same K/V, hidden states and logits, bit for bit, in
  a prefill chunk of any size, a decode step, a batch, a fork, after a prefix hit, after eviction to host memory, and with
  any number of threads. On one machine; other CPU families give other bits. (Eviction to host memory is a library
  feature; the CLI does not use it.)
- **`mininfer verify-reuse`** checks this for your model, including runs with one and three threads, and exits with an error if
  a bit differs.
- **On the CPU, inexact prefix reuse is refused.** The weight products are tested when the model loads. If one depends on
  the number of rows, a note says so and prefix reuse is an error unless `--allow-inexact-reuse` is given. The same holds for the
  baseline caches. Metal and CUDA are not refused: reuse there was never exact, and `batch --prefix-caching` says so.
- `mininfer serve`: `/v1/chat/completions` on 127.0.0.1 with streaming, sampling (`temperature`, `top_p`, `top_k`, `seed`), stop strings, `cache_prompt` and true cached-token
  counts, and `/v1/models`. Fields that are not supported are refused by name.
- `mininfer serve --parallel N` answers N requests at once: new ones join between two tokens of the others. The tests compare every answer given in company with the same one given alone.
- **Guessing ahead on the CPU** in `run`, `serve` and `batch`: a step also checks tokens copied from an earlier place in the text. The answers stay the same. On an M1, answers that repeat a passage or edit code
  are written 1.8x to 3.3x as fast, and nothing changes for chat and free text (`results/raw/m1-guessing-2026-12-25/`). `--no-guess` turns it off.
- **Guessing ahead on CUDA**, for greedy answers in `run` and `serve` (one request at a time, contiguous cache, `f32` or `f16` K/V). On a T4, answers that repeat a passage are written 1.8x to 2.4x as fast with
  Llama models and 1.1x with Qwen3, edits of code 1.0x to 2.1x; no answer changed. Wrong guesses cost time: chat with Llama-3.2-3B was 0.98x in the median and 0.88x in the worst pair (`results/raw/colab-t4-2026-12-25b/`).
- **`--tokenizer` is optional**: the tokenizer is built from the GGUF file for the pre-tokenizers of SmolLM2, Llama 3 and Qwen.
- `response_format` in requests to the server: only tokens that keep the answer a JSON object (`json_object`), or one that fits a schema (`json_schema`), are chosen.
  Keywords that are not understood are refused by name ([docs/server.md](docs/server.md)).
- `mininfer serve --host` and `--api-key-file` (or `MININFER_API_KEY`): it listens to other machines only with a key.
- `--no-think`, and `chat_template_kwargs: {"enable_thinking": false}` in requests to the server, for Qwen3.
- **Qwen2.5 and Qwen3** (dense `qwen2` and `qwen3` GGUF files). Perplexity against llama.cpp, including where it missed our limit: `results/raw/m1-qwen-2026-12-25/`.
- Library: `BatchEngine::outputs` and `cancel`, and `Request::namespace`, which keeps a request out of the shared prefix cache.
- `scripts/demo.sh`: the same questions cold and after a cache hit, in llama.cpp and MiniInfer. `studies/llama-cpp-cpu-reuse/`: why llama.cpp's answers can change.
- **Own CPU kernels** for Q8_0, Q4_K, Q5_K and Q6_K weights (NEON, AVX2, AVX-VNNI, AVX-512 VNNI) and for attention (NEON, AVX2+FMA).
- **Int8 K/V on the CPU** (`--cache kvcachex --kv-dtype int8`): 0.53x of the memory of `f16` blocks at the same speed.
  Perplexity moved by 0.02% (SmolLM2-360M) and 0.05% (Llama-3.2-1B). KVCacheX blocks have no f16 attention-sink positions,
  which CUDA's own int8 cache has, so very short prompts on SmolLM2 suffer: `results/raw/m1-exact-2026-12-22/kv_error/`.

### Changed
- **Qwen on CUDA** uses the fast decode step that Llama models have: on a T4, Qwen2.5-0.5B writes 1.56x and Qwen3-0.6B 1.49x as fast as before (`results/raw/colab-t4-2026-12-25b/`).
  On GPUs another way to compute rounds differently: 128 tokens of Qwen2.5 stayed the same, those of Qwen3 did not.
- **KVCacheX on CUDA** stores K/V as `f16` by default, like the other caches, and not as `f32`. On a T4 it reads prompts of SmolLM2 2.5x (512 tokens) and 5.8x (2048) as fast as with `f32`.
- Steps of 2 to 4 tokens on the CPU (M1, up to 1024 tokens of context) take about 23% less time: rotary embedding no longer wakes a second thread pool that competes with the first
  (`results/raw/m1-guessing-2026-12-25/`).
- The server answers only requests whose `Host`, and `Origin` if there is one, is this machine, so web pages of other hosts cannot use it.
- `<|endoftext|>` (ChatML) and `<|end_of_text|>` (Llama 3) also end an answer.
- `batch` puts the start token in front of prompts where `run` does.
- **CPU speed** against 0f916ba, the version before this work (SmolLM2-360M Q8_0, M1, 4 threads, `f16` K/V, 5 alternating rounds): prefill
  1.71x / 1.64x / 1.62x and decode 1.05x / 1.29x / 1.45x at 512 / 2048 / 4096 tokens (`results/raw/m1-exact-2026-12-22/speed/`).
  Against llama.cpp 06a0bf6 with default settings, three models: on the M1, before the changes of the next entry, prefill was 0.75x to 0.94x (0.71x in a later run) and decode 0.98x to 1.31x; on a 2-core Broadwell Xeon 1.00x to 1.34x and
  1.09x to 1.38x (`results/raw/m1-exact-2026-12-22/compare2/`, `results/raw/kaggle-cpu-2026-12-23/`).
- **The rest of a layer on the CPU** (quantizing, norms, activation, attention's score blocks) runs in our own kernels too. Against 2d011f5 on an M1, prompts of 512 tokens are read 1.32x (SmolLM2) and 1.16x (Llama-3.2-1B) as fast;
  against llama.cpp's defaults, reading is now 0.95x to 1.00x and writing 1.00x to 1.37x on three models (`results/raw/m1-speed-2026-12-25/`). The activation function is new and rounds differently, so results differ from
  earlier versions in the last digits; perplexity moved by up to 0.07%, and Llama-3.2-3B is now 0.17% above llama.cpp, past our limit of 0.15%.
- KVCacheX is pinned to 16aed11, a commit on its `main`.
- A model that overflows in its last layer is an error on the CPU, and a step that fails leaves every cache as it was.
- K/V with an infinite or NaN value is an error on the CPU. Before, an `f16` cache stored values above 65504 as infinity.
- `batch --prefix-caching` and `--kvx-pool-blocks` are errors without a KVCacheX cache, which they need.
- A KVCacheX sequence takes at a reserved position only the token it was reserved for; another one is an error. Before, a library caller that
  changed the last token of a cached prompt, or continued with another token after a failed batch step, got wrong logits, and
  later prompts could hit that K/V. The CLI, `Session` and `BatchEngine` never did this.
- A `KvxPool` serves one model; another one is an error. Before, a second model of the same shape could hit K/V of the first.
- `KvxPool::fork` works on a request whose whole prompt was cached, and `truncate(0)` drops positions that a failed step reserved.
- `verify-reuse` rejects `--max-ctx` and `--prefill-chunk`, which it ignored.
- `bench --with-kvcachex` includes the arm with gathered blocks only with `--allow-inexact-reuse`.

### Corrected
- Earlier versions of the README and the raw data called `-ub 60` an exact setting of llama.cpp. It is exact only with a unified cache, `q8_0` K/V or one thread; the first
  check used a unified cache and 200 tokens. Decode speeds measured for that "exact setting" are withdrawn (`studies/llama-cpp-cpu-reuse/`).
- Results do not always repeat on one machine: after an update of macOS the same program gave other last digits. Reuse is exact before and after it (`results/raw/m1-clean-base-2026-12-26/`).
- Decoding from KVCacheX blocks is not "about equal" to the contiguous cache at 512 tokens: on an idle M1 it is 0.941x, and 0.872x at 2048 (`results/raw/m1-clean-base-2026-12-26/`).
- Withdrawn: "faster than llama.cpp on Arm Neoverse V3". The llama.cpp build we compared with is slow on that CPU; built without SVE, it reads prompts faster than MiniInfer.

### Fixed
- `BatchEngine` counted a block that is only partly filled twice. With a small pool, a request that fits could be refused for ever, or end the run with an error.
- A default system prompt that contains braces was dropped (Qwen2.5-Math), and prompts for templates that open the answer with `<think>` (QwQ) lacked it.

### Removed
- The `accelerate` feature. It was never measured, and its kernels were not tested for exactness.
- The AVX2 prefill kernel of E41 and its switch `MININFER_CPU_Q8_GEMM`. The new kernels replace it.

## Unreleased (branch `eng/v0.5-phase3`)

Measured on a Tesla T4, 5 repetitions per side unless noted (s27, `results/raw/colab-t4-2026-12-17/s27`).
Details and targets: `archive/reports/phase3-report.md`.

### Added
- **Attention-sink protection for int8 K/V (E58).** The first `MININFER_INT8_SINK` positions (default
  4, max 16) stay in f16. It fixes the int8-vs-f16 logit test that failed in Phase II (5.35 > 3.0 on
  SmolLM2's first position); every case now passes at the unchanged 3.0 bound. The tolerance was not
  loosened.
- **int8 K/V on the graph-captured decode step (E59)** and **int8 prefill on flash v2 (E60).**
  Against llama.cpp's q8_0 KV on 8B, decode is 1.62x / 2.14x faster at 32K / 64K (2.90x at 128K,
  3 reps) and prefill is 0.90x / 0.92x / 0.98x. This is the nearest format, not identical (8.25 vs
  8.5 bits per value). llama.cpp's f16 KV still decodes 4–6% faster where it fits (32K/64K,
  cross-stage).
- **Q4_K/Q6_K GEMV on the producer-written q8 input (E57).** `MININFER_CUDA_GEMV_K=nw1|nw2|nw4`.
  The default is `nw1` on compute capability 7.5 only, 2.3–5.5% faster decode than Candle's GEMV
  (s26). Other GPUs keep Candle's kernel.
- **`bench --scenario concurrent` (E61).** N sessions sharing one prefix under a single KV budget.
  On 8B with an 8K prefix and a 6 GiB budget, KVCacheX finishes in 0.61x / 0.66x of llama-server's
  best working configuration at 4 / 8 sessions (0.71x at 16, 3 rounds). **No longer true:** that was llama.cpp b12918. Version b13552
  shares prefixes between slots and finishes 8 / 16 sessions 1.40x / 1.53x sooner than MiniInfer
  ([BENCHMARK_RESULTS.md](archive/reports/phase4/BENCHMARK_RESULTS.md)).
- **Long-context retrieval (E62).** `scripts/eval/passkey.py --filler corpus --distractors 4`, with
  prompts sized by MiniInfer's own token count. The same prompts run through llama.cpp. 8B int8:
  12/12 at 64K and 128K.

### Changed
- **f16 decode against llama.cpp, re-measured (s27, 5 reps).**
  - 8B: 1.01x / 0.90x / 0.87x / 0.84x at 4K / 16K / 32K / 64K;
  - 3B: 0.90x / 0.81x / 0.94x / 0.84x;
  - f16 prefill: 0.86–0.94x.

  These replace the Phase II single-run ratios.

### Fixed
- **Corrections to entries below:** E53's 3B 4K gain is +2.4% (the transcribed ratio was
  inconsistent). E55's gains are +0.8% / +1.6% at 32K / 64K, not +0.6% / +1.5%; on a fixed
  32-partition grid it was 1.2% slower at 32K.
- **Harness (s27):** the 128K prompt was off by one (1c74950). Passkey prompts were oversized, and
  errored cases counted as done (7063c6f). llama.cpp's echoed prompt was scored as its answer
  (2fa3bc6).

## Unreleased (branch `eng/v0.4-longctx`)

### Added
- **Decode attention grid (E53, default since s24).** Each decode-attention partition merges a run
  of 64-position tiles with an online softmax. The partition count defaults to `auto`: two waves of
  resident blocks, 50 per KV head for Llama-3 8B/3B on a T4. Same-session T4 A/B (s24): decode
  1.01/1.04/1.11/1.17x faster on 8B and 1.02/1.07/1.12/1.18x on 3B at 4K/16K/32K/64K, with
  identical greedy output. `MININFER_CUDA_DECODE_SPLITS=tiles` restores the E36 grid (one tile per
  partition, bit-identical to before); `=<n>` sets a count. Partitions past the context no longer
  write zeros. `bench --scenario decode-split-ab` compares grids from one cache.
- **Norms (E54).** `mi_rmsnorm_f32` / `mi_add_rmsnorm_f32` use 1,024 threads per row with the row
  held in registers. The 128-thread version took 43 µs per call, 2.7 ms per 8B token.
- **Prefetching decode attention loads (E55, default since s25).** Decode attention issues all of
  a tile's K loads before computing and the V loads before the softmax. Same values; on a T4 (8B,
  f16 KV, `auto` grid) +0.8% at 32K and +1.6% at 64K (1.2% slower at 32K on a fixed 32-partition grid). `MININFER_CUDA_DECODE_LOADS=stream` restores E36's loads.
- **Repeated-context replay (E52).** `bench --scenario replay` and `scripts/eng/repeated_context.py`
  replay the same token workloads through MiniInfer cache arms and llama-server with prompt caching.

### Changed (defaults)
- **CUDA flash prefill v2 (E50/E51).** `mi_flash2_prefill_f16_d{64,128}` is the default prefill
  attention for f16 KV with key-major K and at most 8 query heads per KV head. It serves one GQA
  group per block and uses 32-bit fragment loads (3 blocks per T4 SM at d128). Same-session T4 A/B:
  prefill 1.07–1.59x faster at 4K–32K on Llama-3.2-1B/3B and Llama-3.1-8B. `MININFER_CUDA_FLASH=v1`
  restores E34's kernel.

### Fixed
- **KVCacheX f32 pools (E51).** KVCacheX's paged flash prefill (E48) now runs only for f16 and int8
  pools. Over f32 pools it rounded K/V to f16, unlike MiniInfer's f32 contiguous cache (s22: prefix
  reuse moved logits by 4.9e-3 against the 1e-3 same-device bound).
- **nsys decode breakdown (E51).** Decode steps are found by the per-token `mi_pos_inc` kernel. The
  old idle-gap rule counted long-prompt prefill as decode.
- **GPU session runner (E51).** Stages have time limits and the session a budget, so a hung stage
  cannot consume a 12 h Kaggle run and its output. Failed stages print a failure digest.

## Unreleased (branch `eng/v0.3`)

### Fixed
- **Benchmark harness (E38).** On a two-GPU VM, `llama-bench` split the model over both GPUs while
  MiniInfer used one, and the VRAM sampler read only GPU 0, so the s13–s18 llama.cpp comparisons were
  not single-GPU and the "peak VRAM 2.7–3.5× llama.cpp" figure is withdrawn. `fair_bench.py
  --cuda-device` (default 0) now pins every engine to one GPU and records per-device and per-process
  VRAM; `gpu_session.sh` exports `CUDA_VISIBLE_DEVICES=0` by default; llama.cpp TTFT is labelled
  derived; MiniInfer bench reports record the CUDA kernel selections.
  Re-measured single-GPU in s19: decode level, llama.cpp 1.27–1.29× faster prefill at 1024–2048
  tokens (s18 said 1.2–2.0×), MiniInfer faster at ≤ 512.

### Changed (defaults)
- **CUDA GEMV `auto` (E39).** The E32 repacked Q8_0 weight copy is made only when at least half of
  the device stays free afterwards; otherwise the in-place q8 kernel runs. `MININFER_CUDA_GEMV=q8r`
  forces the copy (the 0.2.0 default), `q8` never makes it, `candle` uses Candle's kernels.
- **Batch admission (E40).** With KVCacheX, `mininfer batch` now admits requests by the blocks they
  would add, counting resident shared prefix blocks once (`--admission shared`, default);
  `--admission per-request` is the 0.2.0 policy. `--kv-dtype f16` is accepted by the batch engine.
- **x86 CPU prefill (E41).** On x86 CPUs with AVX2+FMA and without AVX-VNNI / AVX512-VNNI, multi-row
  Q8_0 projections run through MiniInfer's register-tiled AVX2 kernel instead of Candle's
  per-element fallback. `MININFER_CPU_Q8_GEMM=off` restores Candle; `all` also uses it for decode.
  Measured on a Kaggle Xeon (c2b): prefill 1.43–1.66× faster than Candle's fallback, tokens identical;
  bench records now carry `settings.cpu_q8_gemm` (mode and whether prefill / decode use the kernel).

## 0.2.0 (release candidate, 2026-12-11; not yet tagged)

Requires KVCacheX 0.2.0 (pinned by git revision `93099f3` in `Cargo.toml`).

### Added
- **KVCacheX integration.** A shared paged block pool (`--cache kvcachex`) with prefix reuse, CPU paged
  decode attention over KVCacheX block runs, and the KVCacheX CUDA paged-attention kernels.
- **Batching.** Batched multi-sequence decode (`BatchEngine`, `mininfer batch`). Chunked and mixed
  prefill/decode scheduling (`--schedule`, opt-in).
- **CUDA graph decode (E31).** Device-resident, graph-captured greedy decode with its own NVRTC kernels
  (RoPE inside the K/V write, grouped split-K attention, fused norms and SwiGLU).
- **Models.** Llama-3.2-1B support: llama3 RoPE frequencies and llama.cpp BOS defaults.
- **Native Windows.** Windows support (CPU and CUDA) with PowerShell scripts and CI.
- **Tooling.**
  - `scripts/fair_bench.py`: like-for-like llama.cpp comparison.
  - `scripts/kaggle/gpu_session.sh`: one-command GPU session.
  - nsys breakdown scripts.

### Changed (defaults)
- **CUDA:**
  - Graph decode is on; `MININFER_CUDA_DECODE=off` turns it off.
  - Fused QKV / gate-up projections are on; `MININFER_FUSED_PROJ=0` turns them off.
  - E32: the graph decode step runs its Q8_0 GEMVs with MiniInfer's own dp4a kernel over a repacked
    weight copy; activations are quantized inside the kernels that produce them.
    `MININFER_CUDA_GEMV=candle` restores Candle's kernels and frees the copy (as large as the Q8_0
    matrices).
  - KVCacheX split-K attention is used on the paged path; `MININFER_KVX_ATTN=reference` restores the
    old kernel.
  - E33: prefill attention scales, masks and normalises its scores in one kernel
    (`mi_causal_softmax_f32`) instead of three Candle ops. T4 prefill: 1.32–1.72× faster on SmolLM2-360M
    and 1.16–1.51× on Llama-3.2-1B at 512–2048 tokens. `MININFER_CUDA_PREFILL_SOFTMAX=candle` restores
    Candle's ops.
  - E34: with f16 K/V and head size 64 or 128 on sm_75+, prefill attention runs as one
    flash-attention kernel with tensor-core MMA (`mi_flash_prefill_f16_d{64,128}`). T4 (s15, same
    session): prefill 1.05–1.97× faster at 128–4096 tokens, peak VRAM −290 / −578 MiB.
    `MININFER_CUDA_PREFILL_ATTN=matmul` restores E33.
  - The KV cache defaults to f16 on CUDA with the native cache, so E34 runs without a flag; CPU,
    Metal and the KVCacheX cache keep f32. `--kv-dtype f32` restores the old default.
  - E36: with f16 K/V and head size 64 or 128, graph decode attention reads K/V rows with 16-byte
    loads. T4 (s17, same session, 3 rounds): decode 1.03–1.04× faster at 128 tokens up to 1.23–1.25×
    at 4096 on Llama-3.2-1B, and 1.12× up to 1.44–1.48× on SmolLM2-360M; peak RAM/VRAM unchanged.
    `MININFER_CUDA_DECODE_ATTN=scalar` restores the scalar kernel.
- **CPU:**
  - Native decode reads K/V in place through a split-K kernel (E27).
  - Paged decode runs on Candle's thread pool (E24).
  - E37: prefill attention runs in query-row tiles so one score tensor stays under 16 MiB. M1 (3
    rounds): peak memory footprint 0.79–0.90× at 2048–4096 tokens, tokens identical, speed within
    noise. `MININFER_CPU_PREFILL_TILE_MB=0` restores the single-tile path.
- **Metal:** unchanged.

### Fixed
- Non-finite logits are rejected instead of sampled.
- llama3 RoPE scaling was ignored before (`rope_freqs`).
- CRLF checkouts changed perplexity inputs; `.gitattributes` now pins LF.
- CUDA tests now run serialised.
- Chunked and mixed admission no longer defeats prefix reuse.

### Removed / reverted
- E30 f16-GEMM prefill: slower on Metal and CUDA.
- E35 block-parallel decode combine: neutral on the T4.

### Known limitations
- CUDA is experimental. It has been measured on one Kaggle Tesla T4 and, before these defaults, on one
  RTX 4070 laptop.
- Against llama.cpp b12918 on the T4 (formal record s18, release head):
  - decode: level on SmolLM2-360M (MiniInfer 1–2% ahead), llama.cpp 1.05× faster on Llama-3.2-1B;
  - prefill: llama.cpp 1.2–2.0× faster at 1024–2048 tokens; MiniInfer faster at 128–512 tokens.
- Peak VRAM on CUDA is 2.7–3.5× llama.cpp's (1063 vs 397 MiB on SmolLM2-360M, 2887 vs 821 MiB on
  Llama-3.2-1B). Part of this is the q8r weight copy, which `MININFER_CUDA_GEMV=candle` removes.
- KVCacheX CUDA storage is f32 only.
- On a 4-vCPU Kaggle CPU (record c1, release head), llama.cpp is 4.7–4.8× faster at prefill and
  1.9–2.2× faster at decode on SmolLM2-360M. The same record confirms E37 on Linux: the tiled default
  uses 0.71× the untiled peak RSS at 4096 tokens on both models, with identical tokens.
- The graph decode is greedy-only.

## 0.1.0
- Single-sequence Llama-family GGUF inference on CPU, Metal and CUDA (Candle 0.11.1), with a
  numerical-agreement test suite against llama.cpp.
