# Model support

What MiniInfer v0.1 loads, what it refuses, and how. Source of truth: `src/config.rs`, `src/model.rs` and `src/tokenizer.rs`. Only the file tested in [experiment-log.md](experiment-log.md) has measurements.

## Supported architecture

The runtime accepts one family: `general.architecture = "llama"`, dense, with these properties:

- **Grouped-query attention.** `llama.attention.head_count_kv` may be smaller than `head_count`, and `head_count` must be divisible by it. If the key is absent, KV heads equal query heads.
- **Full RoPE with interleaved pairs.** `rope_dim` must equal `head_dim`, and `head_dim` must be even. The base comes from `llama.rope.freq_base` (default 10000). Interleaved rotation is `rope_interleaved_ref` in `model.rs`.
- **RMSNorm** with epsilon from `llama.attention.layer_norm_rms_epsilon`.
- **SwiGLU MLP**: `down(silu(gate(x)) * up(x))`.
- **Tied or untied output.** If `output.weight` is absent, the output projection reuses `token_embd.weight`. If present, its shape must be `[vocab, n_embd]`.
- **`rope_freqs.weight` is tolerated** and ignored (`IGNORABLE` in `model.rs`).

Required tensors, per layer `blk.N.*`: `attn_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_down`. Global: `token_embd.weight`, `output_norm.weight`. Shapes are checked against the config (`expected_shapes` in `model.rs`).

## Accepted GGUF tensor dtypes

From `is_supported_dtype` in `src/model.rs`:

`F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2K, Q3K, Q4K, Q5K, Q6K, Q8K`

Anything else is rejected, including Q8_1 and the IQ-family types. Acceptance is a loader check. It is not a test result. Only Q8_0 has been run end to end (see below).

## Rejected, and the error each produces

| condition | error | where |
|---|---|---|
| `general.architecture` is not `llama` | Unsupported | `config.rs` `from_gguf_metadata` |
| `llama.expert_count` > 1 (mixture of experts) | Unsupported | `config.rs` |
| `llama.rope.scaling.type` present and not `"none"` | Unsupported | `config.rs` |
| `rope_dim` != `head_dim` (partial RoPE) | Unsupported | `config.rs` `validate` |
| zero dimension, `n_embd` not divisible by `n_head`, `n_head` not divisible by `n_kv_head`, odd `head_dim` | Config | `config.rs` `validate` |
| a required metadata key is missing | Config, names the key | `config.rs` `get` |
| a required tensor is missing, or has the wrong shape | Weights, names the tensor and both shapes | `model.rs` `validate_tensors` |
| a tensor not in the expected set (other than `rope_freqs.weight`) | Unsupported, lists the names | `model.rs` `validate_tensors` |
| a tensor with a dtype outside the accepted list | Unsupported, names the tensor | `model.rs` `validate_tensors` |
| `tokenizer.json` disagrees with the GGUF vocabulary on any id | Tokenizer, gives the count and the first mismatch | `tokenizer.rs` `load` |
| no end-of-sequence id can be found | Tokenizer | `tokenizer.rs` `load` |
| prompt plus generation exceeds the context limit | ContextFull | `model.rs` `forward` |

Vocabulary size comes from `llama.vocab_size`, or from the length of `tokenizer.ggml.tokens` if that key is absent.

The unknown-tensor check is the main guard against silently running a variant with different weights (for example, a model with extra bias tensors). It is strict: any unlisted tensor stops the load.

## Chat templates

- **ChatML is detected** when `tokenizer.chat_template` contains both `<|im_start|>` and `<|im_end|>` (`detect_chat_format` in `tokenizer.rs`).
- **Default system prompt**: if the template contains a `<|im_start|>system` block, its text is used as the default. `--system` overrides it.
- **Prompt shape**: optional system turn, then the user turn, then an open assistant turn. Built by `chat_prompt()`.
- **Other templates are not rendered.** There is no Jinja engine. For a template that is not ChatML, `chat_prompt()` errors and asks for `--raw`. With `--raw` the prompt is used exactly as typed (`main.rs` line 229).
- **BOS**: `encode()` adds no special BOS token. The comment in `tokenizer.rs` says the template supplies it, but `chat_prompt()` writes no BOS text. BOS handling is not verified by any log entry.

## Stop tokens

- The GGUF `tokenizer.ggml.eos_token_id` is always a stop token.
- For ChatML models, the id of `<|im_end|>` is added as well. This is decided by the template, not by `--raw`, so a ChatML model run with `--raw` still stops at `<|im_end|>`.
- The list is sorted and deduplicated.

## Tested model

| item | value |
|---|---|
| file | `smollm2-360m-instruct-q8_0.gguf` (kept in `models/`) |
| source repo | `HuggingFaceTB/SmolLM2-360M-Instruct-GGUF`, https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF (URL built from the repo id in the log; not fetched) |
| sha256 | `48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201` (from the log; not re-hashed for this page) |
| size | 386,404,992 bytes |
| tensors | 225 Q8_0 and 65 F32, tied embeddings |
| tokenizer | `tokenizer.json` from `HuggingFaceTB/SmolLM2-360M-Instruct`, https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct (URL built from the repo id; not fetched) |
| test host | Apple M1, 8 GB unified memory, macOS 15.5, Candle 0.11.1 |

Headline results from the log (see experiment-log.md for conditions):

- E1, first CPU run, 8 threads: decode 46.35 tok/s, peak RSS 789.8 MiB.
- E2: prefill logits match Candle's `quantized_llama` with max absolute difference 0.0. With Q8_0 weights, different evaluation shapes differ in logits by up to about 1.1 but agree in argmax. With f32-dequantized weights the difference is 7.8e-5.
- E9, Metal: decode 79.9 tok/s at 64 tokens, 54.8 tok/s at 1984 tokens (contiguous cache); argmax agrees with CPU.

Tests that use this file: `tests/model_correctness.rs`, `tests/metal.rs`, `tests/kvcachex.rs`.

## Untested but expected to load

These are not verified. Treat them as "the loader should accept this file", not "this file works".

- **Other Llama-architecture GGUFs** with the same tensor layout (same names, shapes, and interleaved RoPE with full head dimension), using accepted dtypes and a tokenizer whose vocabulary matches the GGUF.
- **Other K-quant files** (for example, mixed Q4_K and Q6_K files). The dtypes are accepted. Only Q8_0 has been run.
- **Metal with dtypes other than Q8_0.** Candle's Metal GEMM path accepts F32 activations only and, per the competitor analysis, does not implement Q8_1 or Q8K. Q8K is accepted by the loader and has not been run on Metal.
- **Chat templates other than ChatML** load fine but need `--raw`. The prompt is then not formatted for the model, so output quality is not expected to match.

Expected to be rejected, to be checked from the file's metadata before running:

- any architecture other than `llama` (for example Qwen2, which also uses NEOX-style RoPE);
- mixture-of-experts files;
- files with a `rope.scaling.type` other than `"none"`;
- files with a partial rotary dimension;
- files with tensors outside the list above (for example, extra bias tensors).
