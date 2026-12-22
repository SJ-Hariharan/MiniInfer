# How far K/V formats move the logits (M1, 2026-12-23)

`examples/kv_error.rs` on `eval/ppl_corpus_v1.txt`: 16 windows per prompt length, each a prompt of n tokens followed by 16 tokens fed one by one (272
compared steps). K/V in KVCacheX blocks as `f16` or int8, compared with the same run over `f32` blocks. Columns: median and largest over the steps of
max |dlogit|, mean KL divergence, and how often the most likely token is the same.

- `smollm2_q8.csv`, `llama1b_q8.csv`: windows of plain text.
- `*_start_token.csv`: the first token of every window is replaced by the token a real prompt starts with (`<|im_start|>` for SmolLM2-360M,
  `<|begin_of_text|>` for Llama-3.2-1B). SmolLM2 has unusually large values at that position.
- `smollm2_q8_chat.csv`: `eval/chat_questions.txt` with argument `chat`: the chat prompt of each of 12 questions, cut to its first 1-16 tokens or whole (row `0`),
  then the 16 tokens the model picks itself. The cut prompts are the same for all questions, so those rows are one run of 17 steps.
  This is the worst case found: **int8 moves a logit by 4.38 after the start token alone** (`f16`: 2.05), and by 1.45 after whole prompts (`f16`: 1.13).

`f16` K/V already moves the logits by a median of 0.2-0.5. Most of that is not the K/V format: with Q8_0 weights, activations are rounded to int8 before every
product, which amplifies tiny differences (`docs/correctness-report.md`).

The one-token case agrees with an earlier study that emulated the int8 format (E56, `../../m1-cpu-2026-12-17/e56-int8-differential/`): 5.3 between int8 and `f16`
there. The text windows alone do not show it: they reach 1.4.
