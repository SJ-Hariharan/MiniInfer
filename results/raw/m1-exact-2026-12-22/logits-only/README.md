# First path-invariance probes (M1, 2026-12-22): logits only, superseded

These runs compare **logits** bit for bit. That test can pass falsely: with int8-quantized activations, a small
difference in K/V or hidden state is often rounded away before it reaches the logits. Example: in
`probe_smollm2_q4km.txt` the f32 fork is EXACT although it sends rows through a Q6_K kernel that differs from the
reference's (`examples/row_invariance.rs`). Do not cite an EXACT line from this directory. A DIFFER line is valid.

- `probe_smollm2_q8.txt`: SmolLM2-360M Q8_0, 300 tokens, prefill `gather` (old path) and `paged`.
- `probe_smollm2_t1.txt` (1 thread), `probe_smollm2_q4km.txt`, `probe_llama1b_q8.txt`: 200 tokens, prefill `paged`.
- `probe_llamacpp_smollm2.txt`: llama.cpp build 11669, `scripts/eng/llama_path_invariance.cpp`, CPU and Metal.
- `metal_kv.txt`: `llama-bench`, f16 vs q8_0 KV on Metal, 2 repetitions.
- The times are from a loaded machine, several with two probes running at once. They are not benchmarks.
