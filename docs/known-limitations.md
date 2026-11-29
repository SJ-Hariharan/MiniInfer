# Known limitations

## Scope
- One architecture: dense `llama` GGUF. Qwen, Mistral (sliding window), Gemma, MoE, RoPE
  scaling and partial RoPE are rejected at load time (docs/model-support.md).
- Only `SmolLM2-360M-Instruct` has been run: the reference Q8_0 file and a local Q4_K_M
  requantization of it (E16). Other llama GGUFs and other models are accepted by the validator
  but untested.
- Q5_0-heavy files (such as that Q4_K_M) are slow: Candle has no repacked CPU kernel for Q5_0
  (CPU prefill ~41 tok/s vs ~200 on Q8_0), and llama.cpp was ~2x faster on Metal on that file.
- No server and no multi-threaded serving. Multi-sequence execution exists as a library engine
  and the `batch` command (batched decode, requests join and leave between decode steps), but
  a joining request's prefill runs alone and stalls decode, there is no preemption, and
  attention is computed per sequence (see ARCHITECTURE.md).
- Chat formatting: only ChatML templates are understood (no Jinja engine). Use `--raw` for
  other models.

## Numerics
- With quantized weights, Candle's CPU matmul quantizes activations to int8. Results then
  depend on evaluation shape (chunk size, cache layout) at the 1e-1 to 1e0 logit level, and
  greedy outputs can differ at near-ties (experiment log E2). Exact equivalence is verified
  only with weights dequantized to f32 (`CANDLE_DEQUANTIZE_ALL=1`).
- Greedy output can therefore differ from llama.cpp at near-tie steps (observed once, margin
  0.018 logits).
- f16 KV cache: perplexity within 0.13% of f32 KV on the project-docs corpus (E17); no
  task-level evaluation.

## Performance
- CPU prefill is ~165–230 tok/s on M1 4 threads (Candle's NEON kernels; M1 has no i8mm).
- Metal prefill uses Candle's fused `sdpa_full` kernel by default (`metal-sdpa`, E14). In a paired
  in-process A/B on one M1, prefill is 1.13x, 1.94x, 2.33x and 2.91x faster than with matmul
  attention at 64, 512, 1024 and 1984 tokens. In the slower GPU state (E14b), prefill is roughly
  flat at 906–950 tok/s from 128 to 1984 tokens, and llama.cpp is still 1.28–1.43x faster.
  `--prefill-attention matmul` selects the matmul path.
- Candle 0.11.1's in-kernel causal masking is wrong on some shapes: the key-block limit is not
  clamped, so the diagonal block is left unmasked. A typical trigger is a query length that is not
  a multiple of 32 with a key length that is a multiple of 32. MiniInfer passes an explicit
  expanded causal mask on affected shapes and uses the in-kernel causal mask only where its
  predicate says it is safe (E14).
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
- Decode on CPU slows with context (81 → 36 tok/s from 64 to 1984 tokens) as attention cost
  grows; no fused attention kernel.
- Benchmarks on this machine are noisy (single passes of llama.cpp Metal ranged 437–1716
  tok/s); compare medians over rotated rounds only (docs/benchmark-methodology.md).
- Metal GPU performance states (E14b): each process ran in one of two states about 1.6x apart,
  affecting all engines alike (llama.cpp prefill about 2150 tok/s in the faster state, about 1230
  in the slower one). Compare medians over rounds, not single processes; the upper ends of ranges
  come from the faster state.

## Memory
- On CPU, Candle 0.11.1 keeps two copies of every Q8_0/Q4_0/K-quant weight (original +
  repacked), roughly doubling weight memory (+312 MiB for the Q8_0 file). MiniInfer cannot
  free either copy through Candle's public API (investigated in E15; needs an upstream change);
  the estimator accounts for it (as an upper bound: 105 MiB predicted vs 58 MiB measured on the
  Q4_K_M file).
- Weights are read into memory (not memory-mapped) because Candle's quantized storage owns
  its buffers.
- The KV cache reserves `max_ctx` up front by design (predictable peak); a short
  conversation in a large context still pays for the whole reservation.
- The KVCacheX cache stores f32 K/V only (`--kv-dtype f32`) and its pool is sized up front
  (`--kvx-pool-contexts` x `max_ctx` positions for a session).
- KVCacheX on the CPU: decode attention reads the blocks in place, but multi-token prefill
  steps still gather the sequence into dense tensors (an O(L) copy per layer per chunk).
- KVCacheX has no Metal storage: `--cache kvcachex` on the Metal backend is an error.

## Backends
- Validated: macOS on Apple Silicon (CPU and Metal), on one M1. Linux CPU is built and tested
  by CI (GitHub-hosted runners), not benchmarked. Native Windows is not supported by the
  scripts (Bash); WSL2 is untested.
- The first build downloads crates.io dependencies and the pinned public KVCacheX repository
  (Cargo resolves the optional dependency even when the `kvcachex` feature is off; it is compiled
  only with that feature).
- CUDA (`cuda`, `kvcachex-cuda`): compiled by CI in NVIDIA's CUDA container without a GPU;
  runtime validation only through the Kaggle notebook (GPU_VALIDATION.md). Until a run's
  results are committed under results/gpu-validation/, treat CUDA as implemented but not
  tested on target hardware.
- Q8K / Q8_1 weights pass validation but Candle's Metal GEMM rejects them; untested.
- Metal first use compiles pipelines (~19 s on a cold first prefill without warm-up).
- Metal and llama.cpp runs need to run outside a restrictive sandbox (Metal device creation
  is blocked inside the development sandbox).

## Testing
- Model-level tests need the downloaded model; without it they print `SKIP` and pass.
- Perplexity is measured only on a project-docs corpus at n_ctx 512 (E17); it shows agreement
  with llama.cpp, not general model quality. No task-level evaluation.
- LM Studio and Ollama were not benchmarked (LM Studio is not installed; the Ollama server
  was not running and was not started). MLX-LM was compared on converted weights, not the
  same file.
