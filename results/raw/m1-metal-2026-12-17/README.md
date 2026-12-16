# M1 Metal decode vs llama.cpp, 2026-12-17

**Setup:**
- MiniInfer `eng/v0.4-longctx` baa5c3b, `--features metal`, f16 KV, `bench --prompt-tokens N
  --gen-tokens G --runs 3 --warmup 1`.
- llama.cpp Homebrew 0.7.0 (build 11669, commit 620d2225c), `llama-bench -p 0 -n G -d N -fa 1 -r 3`.
- Apple M1, 8 GB. The two engines ran one after the other, never at the same time.
- Same GGUF files.

| model | layers | context | MiniInfer tok/s (min-max) | llama.cpp tok/s (± sd) | ratio |
|---|---|---|---|---|---|
| SmolLM2-360M Q8_0 | 32 | 128 | 89.10 (85.0-89.2) | 89.06 ± 1.03 | 1.00 |
| Llama-3.2-1B Q8_0 | 16 | 128 | 34.37 (34.3-34.6) | 38.12 ± 2.07 | 0.90 |
| Llama-3.2-3B Q4_K_M | 28 | 128 | 17.44 (16.6-17.8) | 17.91 ± 0.50 | 0.97 |
| Llama-3.2-1B Q8_0 | 16 | 8192 | 26.20 (23.0-26.4) | 32.02 ± 0.51 | 0.82 |

**Readings:**
- **Per-dispatch overhead is not the gap.** If it were, the model with the most layers and the
  least work per op (SmolLM2) would show the largest gap. It is at parity.
- **At short context, the remaining gap is specific to 1B Q8_0:** 2.9 ms per token. Candidates are
  the Q8_0 matvec at the 1B shapes and the 128K-vocabulary output projection. A Metal trace would
  separate them, but this machine has no Xcode (`xctrace` needs it).
- **Attention at depth is the larger gap on Metal, as it is on CUDA.**
  - From 128 to 8192 positions, MiniInfer's decode slows by 1.13 ms per 1K positions, against
    0.62 for llama.cpp.
  - Reading f16 KV, that is about 30 GB/s for MiniInfer and 54 GB/s for llama.cpp (the M1 peak is
    about 68).
