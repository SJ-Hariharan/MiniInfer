# llama.cpp's `-ub 60` on longer texts (M1, 2026-12-24)

llama.cpp 06a0bf6, CPU build, SmolLM2-360M Q8_0. `probe2.cpp` is `scripts/eng/llama_path_invariance.cpp` with `n_batch` raised to n.
Run as `PROBE_UB=60 PROBE_THREADS=4 ./probe2 MODEL eval/ppl_corpus_v1.txt 0 1100`.

- `unified_kv_rows_on.txt`: `-ub 60` with 4 threads and 1 thread, then the default. With `-ub 60` no logits or hidden states differ.
- `unified_kv_rows_off.txt`: the same with `LLAMA_KV_ROWS_DISABLE=1`, 250 and 1100 tokens. **With `f16` K/V and 4 threads, one token at a time, 844 of 1100 positions
  differ.** With 1 thread, or `q8_0` K/V, none do.

"DIFFER shared prefix" with 0 differing logits is one byte per token in the saved state; hidden states and logits are equal. We take it for cell metadata and did not check.

Superseded by [`studies/llama-cpp-cpu-reuse`](../../../../studies/llama-cpp-cpu-reuse/README.md), whose probe also covers a true one-sequence cache.
