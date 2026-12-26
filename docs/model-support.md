# Model support

What MiniInfer loads, what it refuses, and how. Source of truth: `src/config.rs`, `src/model.rs` and `src/tokenizer.rs`. Only the files under [Tested models](#tested-models) have measurements.

## Supported architecture

The runtime accepts dense models with `general.architecture` = `llama`, `qwen2` (Qwen2.5) or `qwen3`. Metadata keys below are written with `llama.`; the other two use their
own name. Properties:

- **Grouped-query attention.** `llama.attention.head_count_kv` may be smaller than `head_count`, and `head_count` must be divisible by it. If the key is absent, KV heads equal query heads.
- **Full RoPE with interleaved pairs.** `rope_dim` must equal `head_dim`, and `head_dim` must be even. The base comes from `llama.rope.freq_base` (default 10000). Interleaved rotation is `rope_interleaved_ref` in `model.rs`.
- **Qwen** differs in three ways. Its files keep the rotary pairs as two halves (`i`, `i + d/2`), while llama.cpp's converter interleaves them for `llama`; the loader reorders the rows of Q and K once, so that one RoPE serves every path. `qwen2` has biases on Q, K and V. `qwen3` has an RMSNorm on each Q and K head, and may have a `head_dim` other than `n_embd / n_head` (`attention.key_length`).
- **RMSNorm** with epsilon from `llama.attention.layer_norm_rms_epsilon`.
- **SwiGLU MLP**: `down(silu(gate(x)) * up(x))`.
- **Tied or untied output.** If `output.weight` is absent, the output projection reuses `token_embd.weight`. If present, its shape must be `[vocab, n_embd]`.
- **`rope_freqs.weight` is applied** (Llama-3.1/3.2 "llama3" RoPE scaling as written by llama.cpp's converter, which does not set `llama.rope.scaling.type`): each frequency's angle is divided by its factor, as in llama.cpp's `ggml_rope_ext`. Its shape must be `[head_dim / 2]` and every factor positive and finite. (Before 2026-12-01 it was silently ignored, which mis-ran Llama 3.x files; E19.)

Required tensors, per layer `blk.N.*`: `attn_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_down`. Global: `token_embd.weight`, `output_norm.weight`. Shapes are checked against the config (`expected_shapes` in `model.rs`).

## Accepted GGUF tensor dtypes

From `is_supported_dtype` in `src/model.rs`:

`F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2K, Q3K, Q4K, Q5K, Q6K, Q8K`

Anything else is rejected, including Q8_1 and the IQ-family types. Acceptance is a loader check. It is not a test result. Q8_0 and Q4_K_M files have been run end to end (see below).

## Rejected, and the error each produces

| condition | error | where |
|---|---|---|
| `general.architecture` is not `llama`, `qwen2` or `qwen3` | Unsupported | `config.rs` `from_gguf_metadata` |
| `llama.expert_count` > 1 (mixture of experts) | Unsupported | `config.rs` |
| `llama.rope.scaling.type` present and not `"none"` | Unsupported | `config.rs` |
| `rope_dim` != `head_dim` (partial RoPE) | Unsupported | `config.rs` `validate` |
| no `attention.key_length`, and `n_embd` not divisible by `n_head` | Config | `config.rs` `from_gguf_metadata` |
| `attention.value_length` differs from `attention.key_length` | Unsupported | `config.rs` `from_gguf_metadata` |
| zero dimension, `n_head` not divisible by `n_kv_head`, odd `head_dim` | Config | `config.rs` `validate` |
| a required metadata key is missing | Config, names the key | `config.rs` `get` |
| a required tensor is missing, or has the wrong shape | Weights, names the tensor and both shapes | `model.rs` `validate_tensors` |
| a tensor not in the expected set | Unsupported, lists the names | `model.rs` `validate_tensors` |
| `rope_freqs.weight` with a shape other than `[head_dim / 2]`, or non-positive factors | Weights | `model.rs` |
| a tensor with a dtype outside the accepted list | Unsupported, names the tensor | `model.rs` `validate_tensors` |
| `tokenizer.json` disagrees with the GGUF vocabulary on any id | Tokenizer, gives the count and the first mismatch | `tokenizer.rs` `load` |
| no end-of-sequence id can be found | Tokenizer | `tokenizer.rs` `load` |
| prompt plus generation exceeds the context limit | ContextFull | `model.rs` `forward` |

Vocabulary size comes from `llama.vocab_size`, or from the length of `tokenizer.ggml.tokens` if that key is absent.

The unknown-tensor check is the main guard against silently running a variant with different weights (for example, a `llama` file with bias tensors). It is strict: any unlisted tensor stops the load.

## Chat templates

- **ChatML is detected** when `tokenizer.chat_template` contains both `<|im_start|>` and `<|im_end|>` (`detect_chat_format` in `tokenizer.rs`).
- **Default system prompt**: if the template contains a `<|im_start|>system` block, its text is used as the default. `--system` overrides it. Outside a string literal, a text with template code in it is not a default.
- **Prompt shape**: optional system turn, then the user turn, then an open assistant turn. Built by `chat_prompt()`.
- **Llama 3** is detected by its header tokens and written out as llama.cpp's built-in template does, without white space around the messages.
- **Qwen3**: like its template, earlier answers are sent without their `<think>…</think>` part. `--no-think`, or `"chat_template_kwargs": {"enable_thinking": false}` in a request, asks for an answer without one, with the text Qwen3's template writes. For a template without that switch it is an error.
- **Templates that open the answer with `<think>`** (QwQ): the prompt ends the same way.
- **Other templates are not rendered.** There is no Jinja engine. For any other template, `chat_prompt()` errors and asks for `--raw`. With `--raw` the prompt is used exactly as typed. `serve` does not start for such a model.
- **BOS**: `encode()` adds no special token. `run`, `batch`, `serve` and `perplexity` prepend BOS when llama.cpp would: the GGUF's `tokenizer.ggml.add_bos_token` if present, otherwise true for SentencePiece vocabularies (`tokenizer.ggml.model = "llama"`) and the Llama-3 BPE pre-tokenizers, false otherwise. Checked against `llama-tokenize`: SmolLM2 gets no BOS, Llama 3.2 gets 128000 (E19).

## Tokenizer

`--tokenizer FILE` uses a `tokenizer.json`. Without it, the tokenizer is built from the vocabulary and merges in the GGUF file, for files
whose `tokenizer.ggml.pre` is `smollm`, `qwen2`, `llama-bpe`, `llama3` or `llama-v3`; else a `tokenizer.json` beside the model is used. `tests/tokenizer.rs` compares it
with the official file of the four tested models on 705 texts (99,000 to 131,000 tokens each): the same tokens. One difference in showing them: the six Qwen
tokens that the GGUF marks as control tokens and `tokenizer.json` does not (`<|fim_prefix|>`, `<|file_sep|>`, …) are not shown.

## Stop tokens

- The GGUF `tokenizer.ggml.eos_token_id` is always a stop token.
- For ChatML models, `<|im_end|>` and `<|endoftext|>` are added if the vocabulary has them; for Llama 3 models `<|eot_id|>`, `<|eom_id|>` and `<|end_of_text|>`. This is decided by the template, not by `--raw`, so a ChatML model run with `--raw` still stops at `<|im_end|>`.
- The list is sorted and deduplicated.

## Tested models

### SmolLM2-360M-Instruct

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

Tests that use this file: `tests/model_correctness.rs`, `tests/metal.rs`, `tests/kvcachex.rs`, `tests/batch.rs`, `tests/metal_sdpa.rs`, `tests/metal_prefill.rs` (all `#[ignore]`, run with `-- --ignored`), plus `tests/cuda.rs` with `--features cuda`.

### Llama-3.2-1B-Instruct Q8_0 (E19)

| item | value |
|---|---|
| file | `Llama-3.2-1B-Instruct-Q8_0.gguf` from `bartowski/Llama-3.2-1B-Instruct-GGUF` (`scripts/fetch_model.sh llama32`) |
| sha256 | `432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3` (hashed locally) |
| tensors | 113 Q8_0, 34 F32 (including `rope_freqs.weight`), tied embeddings |
| config | 16 layers, 32 query / 8 KV heads (GQA 4), head_dim 64, rope theta 500000, vocab 128256, training context 131072 |
| tokenizer | `tokenizer.json` from `unsloth/Llama-3.2-1B-Instruct` (ungated mirror; every one of the 128256 GGUF vocabulary entries maps to the same id), sha256 `6b9e4e7f…` |
| chat template | Llama 3 |

Validation: perplexity agreement with llama.cpp on CPU and Metal (E19); `tests/second_model.rs` (incremental vs uncached decode, chunked vs single prefill, f16 KV, greedy completion). Candle's `quantized_llama` cannot serve as the reference for this file (it ignores `rope_freqs.weight`). In f32-weight mode (`CANDLE_DEQUANTIZE_ALL=1`, ~5 GB, slow on 8 GB because of swapping) incremental and chunked evaluation agree with the uncached path to < 5e-4.

### Llama-3.2-3B-Instruct and Llama-3.1-8B-Instruct, Q4_K_M (CUDA, T4; branch `eng/v0.5-phase3`)

These are mixed Q4_K/Q6_K files with the Llama 3 chat template. They ran on a Tesla T4:
- benchmarked against llama.cpp to 64K tokens (3B) and to 128K (8B, with the int8 KV cache);
- retrieval with prose filler and decoys, 8B at 64K and 128K;
- the k-quant GEMV tests against Candle's `QMatMul` on 3B (s27);
- 8B perplexity against llama.cpp at 32K (s28).

Records: `results/raw/colab-t4-2026-12-17/s27`, `archive/reports/phase3-report.md`. On the CPU, 3B was run for speed and perplexity
(+0.17% against llama.cpp, past our 0.15% limit, `results/raw/m1-speed-2026-12-25/`; +0.12% before the new activation function). Not run: 8B on the CPU, either file on Metal.

### Qwen2.5-0.5B-Instruct and Qwen3-0.6B, Q8_0

| item | Qwen2.5 | Qwen3 |
|---|---|---|
| file (`scripts/fetch_model.sh qwen2.5`, `qwen3`) | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` | `Qwen/Qwen3-0.6B-GGUF` |
| sha256 | `ca59ca7f…` | `9465e63a…` |
| config | 24 layers, 14 / 2 heads of 64 | 28 layers, 16 / 8 heads of 128 |

Perplexity against llama.cpp 06a0bf6 and its misses: `results/raw/m1-qwen-2026-12-25/README.md`. The default tests compare synthetic files of all three architectures with a forward pass
written separately for the tests, `qwen2` also with Candle's implementation. Candle's `quantized_qwen3` is not used as a reference: on the CPU it is up to 3e-3 away from that
forward pass at 45 tokens, MiniInfer 1e-4 at most. We do not know why.

## Untested but expected to load

These are not verified. Treat them as "the loader should accept this file", not "this file works".

- **Other Llama-architecture GGUFs** (for example TinyLlama 1.1B) with the same tensor layout (same names, shapes, and interleaved RoPE with full head dimension), using accepted dtypes and a tokenizer whose vocabulary matches the GGUF.
- **Other K-quant files.** The dtypes are accepted. Q8_0 has been run on every backend, and Q4_K_M (mixed Q4_K/Q6_K) on the CPU and on CUDA (the 3B/8B files above).
- **Metal with dtypes other than Q8_0.** Candle's Metal GEMM path accepts F32 activations only and, per the competitor analysis, does not implement Q8_1 or Q8K. Q8K is accepted by the loader and has not been run on Metal.
- **Chat templates other than ChatML and Llama 3** load fine but need `--raw`. The prompt is then not formatted for the model, so output quality is not expected to match.

Expected to be rejected, to be checked from the file's metadata before running:

- any architecture other than `llama`, `qwen2` and `qwen3`;
- mixture-of-experts files;
- files with a `rope.scaling.type` other than `"none"`;
- files with a partial rotary dimension;
- files with tensors outside the list above (for example, bias tensors in a `llama` file).
