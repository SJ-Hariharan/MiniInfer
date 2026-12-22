# Strict path-invariance checks and first timings (M1, 2026-12-22)

`kv_*`: every path is compared with a cold run in chunks of 64: stored K/V of every layer and position, final hidden
states, and logits, bit for bit. MiniInfer: `examples/path_invariance.rs`; llama.cpp: `scripts/eng/llama_path_invariance.cpp`.
SmolLM2-360M, 160-200 tokens.

- `kv_llamacpp_cpu.txt` (build 11669, `-ngl 0` with the Metal device present), `kv_llamacpp_cpuonly.txt` (same build, no GPU
  device), `kv_llamacpp_metal.txt`, `kv_llamacpp_master.txt` (06a0bf6, CPU-only build).
- In the "shared prefix" rows, a difference of 161 bytes ending at offset 1932 is cell metadata, not K/V.

`gate2_*`: timings with 4 threads, `f16` K/V unless named. `gate2_mi_smollm2.csv` is the old split-K kernel, `_kernel1` the first
portable version of `src/exact_attention.rs`, `_neon` the NEON version, `gate2_llama_master.txt` llama.cpp 06a0bf6.
The machine was not idle (load average up to 20): use them for direction, not as published benchmarks.
