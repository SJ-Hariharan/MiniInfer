# E56: int8 K/V differential study (CPU, Apple M1), 2026-12-17

Machine-written records (no transcription). Produced by:

- MiniInfer `tests/quant_noise.rs::int8_kv_differential_study` (commit ea96a39 on `eng/v0.5-phase3`),
  `cargo test --release --test quant_noise -- int8_kv_differential_study --ignored --nocapture` with
  `MININFER_STUDY_OUT=<dir>` and, per directory:
  - `smollm2-q8`: SmolLM2-360M Q8_0, quantized weights (the E47 GPU test's setting), 8 prompts;
  - `smollm2-exact`: same, `MININFER_STUDY_EXACT=1` (dequantized f32 weights);
  - `llama1b-q8`: Llama-3.2-1B-Instruct Q8_0, quantized weights, `MININFER_STUDY_PROMPTS=5`.
- llama.cpp (Homebrew 0.7.0, CPU, `n_gpu_layers 0`, flash attention on, 4 threads) through
  `scripts/eng/kvlogits.c` replaying the exact token sequences (`seq_<prompt>_<n>.txt`) with K/V
  types f32, f16, q8_0 (`llamacpp.jsonl`; SmolLM2 and Llama-1B, quantized weights).

Each JSONL row: one teacher-forced step (prompt of n tokens, then 16 forced greedy tokens) of one
arm against one reference (f32 or f16 K/V of the same engine): max |dlogit|, mean |dlogit|,
KL(ref || arm) in nats, top-1 agreement, the reference's top-2 margin. Arms (MiniInfer): f32, f16
(round trip), `int8_head` (the int8-absmax-token-head format), `q8_0_emul` (group 32, f16 scale,
llama.cpp's q8_0 rule), `int8_head_sink4` (first 4 positions exact). `summary_vs_f16.txt` /
`summary_vs_f32.txt`: `scripts/eng/kv_study_summary.py`, excluding the chat n=1 sequence from the
distribution and reporting it separately (it is the E47 failing case).

Caveats:
- llama.cpp's "f32" K/V arm is bit-identical to its f16 arm on this build (CPU flash attention),
  so for llama.cpp only the f16 reference is meaningful.
- CPU only. The GPU's q8_1 activation path adds its own noise (the GPU test measured 5.35 where
  the CPU codec gives 5.29 against f16).
- One machine, deterministic: repetitions would give identical numbers.
