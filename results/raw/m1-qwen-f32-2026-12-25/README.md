# Why Qwen missed the perplexity limit: rounding, in both engines (Apple M1, 2026-12-25)

[An earlier comparison](../m1-qwen-2026-12-25/README.md) missed its limit of 0.15% against llama.cpp on a short text: +0.23% for Qwen2.5 and Qwen3 at 2048 tokens, and
-0.27% for Qwen3 at 512 tokens on x86. The limit and the misses stay as they were recorded. This is the check of what caused them.

Both engines ran the same text twice: with the Q8_0 weights as stored, and with the same weights expanded to `f32`, where neither engine rounds activations to 8 bits.

| case | blocks | MiniInfer, `f32` | llama.cpp, `f32` | difference | MiniInfer Q8_0, from `f32` | llama.cpp Q8_0, from `f32` |
|---|---|---|---|---|---|---|
| Qwen3-0.6B, 512 | 15 | 58.4925 | 58.4932 | **-0.001%** | -0.31% | -0.39% |
| Qwen3-0.6B, 2048 | 3 | 47.3172 | 47.3177 | **-0.001%** | -0.003% | -0.21% |
| Qwen2.5-0.5B, 2048 | 3 | 42.4503 | 42.4510 | **-0.002%** | +0.36% | +0.17% |

- **With full weights the engines agree to 0.002%.** So the Qwen forward pass, the tokenizer and the scoring are the same in both.
- **With Q8_0, each engine is up to 0.4% away from its own full-weight result**, in either direction, and neither is always closer. The gap between the engines is the difference of two such
  deviations, so a limit of 0.15% on this text could not be met reliably by two correct engines.
- The text is also too short for that limit. At 512 tokens the paired difference has a standard error of 0.15% on this machine (`pairs.txt`) and 0.13% in the x86 run.
- The `f32` runs differ in more than the weights: K/V is `f32` too, and llama.cpp ran without flash attention. So this does not say how much of a deviation comes from the 8-bit products and
  how much from attention. Flash attention alone moves llama.cpp by 0.25% for Qwen2.5 at 2048 tokens (see the earlier comparison).
- The miss at 512 tokens was on x86. This check ran on the M1 only.
- We did not look for the reason why Qwen reacts more strongly than SmolLM2 or Llama.

MiniInfer: 2d011f5 with the changes that were then uncommitted, `f32` K/V for the `f32` weights and `f16` for Q8_0. llama.cpp: 06a0bf6, CPU only, no BLAS, `-fa off` and `f32` K/V for the `f32`
weights, defaults and `f16` for Q8_0. Commands: `run.sh.txt`. The `f32` GGUF files for llama.cpp came from `llama-quantize --allow-requantize IN OUT F32`; MiniInfer expanded the Q8_0 file itself
(`CANDLE_DEQUANTIZE_ALL=1`). Do not use the running times: other work ran at the same time.
