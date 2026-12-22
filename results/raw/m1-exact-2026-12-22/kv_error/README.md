# How far K/V formats move the logits (M1, 2026-12-23)

`examples/kv_error.rs` on `eval/ppl_corpus_v1.txt`: 16 windows per prompt length, each a prompt of n tokens followed by 16 tokens fed one by one (272
compared steps). K/V in KVCacheX blocks as `f16` or int8, compared with the same run over `f32` blocks. Columns: median and largest over the steps of
max |dlogit|, mean KL divergence, and how often the most likely token is the same.

- `smollm2_q8.csv`, `llama1b_q8.csv`: windows of plain text.
- `*_start_token.csv`: the first token of every window is replaced by the token a real prompt starts with (`<|im_start|>` for SmolLM2-360M,
  `<|begin_of_text|>` for Llama-3.2-1B). SmolLM2 has unusually large values at that position.

`f16` K/V already moves the logits by a median of 0.2-0.5. Most of that is not the K/V format: with Q8_0 weights, activations are rounded to int8 before every
product, which amplifies tiny differences (`docs/correctness-report.md`).

An earlier study with an emulation of the int8 format (E56, `../../m1-cpu-2026-12-17/e56-int8-differential/`) found one case with an error of 5.3: SmolLM2, a prompt of
only the start token, followed by the model's own greedy tokens. The windows here did not reproduce an error of that size.
