# F diagnosis: CPU quantized vs exact-weight logits, 2026-12-08

`cargo test --release --features kvcachex --test quant_noise -- --ignored --nocapture`
(commit in `commit.txt`; output in `output.txt`). SmolLM2-360M Q8_0 loaded twice on the CPU:
Candle's quantized matmuls vs the same weights dequantized to f32 (`LoadOptions::exact_weights`),
greedy-teacher-forced over 17 steps at prompt lengths 1, 17 and 130.

Max |dlogit| of the quantized CPU path against the exact model: 3.88 (prompt 1), 0.96 (17),
0.94 (130). The failing Windows check compares two quantized paths (CUDA vs CPU) with a 3.0
bound and saw 3.32; the CPU quantized path alone is 3.88 from the exact model at prompt 1. This
points at quantization noise of two implementations, not a CUDA bug; it is not a proof. The
deciding test (`tests/cuda.rs::cuda_quantized_is_as_accurate_as_cpu_quantized`) needs a GPU.
