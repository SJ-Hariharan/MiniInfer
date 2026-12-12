# Kaggle T4 session 1 (2026-12-08, 17:04–17:25 UTC)

**Provenance.** These are transcribed from the notebook cell output (read as screenshots in
the browser pane; the notebook output iframe is cross-origin, so its text could not be copied).
The raw per-stage logs and probe JSON are on the Kaggle VM at `/kaggle/working/s1/`
(`*.log`, `probe_*.json`, `decode.sqlite`) and were **not** downloaded into this repository.
Every number below was checked twice against the screenshot; treat the last digit as ±1.

| item | value |
|---|---|
| MiniInfer commit | `612ae5d` (eng/release-v0.2; before E30/E31) |
| GPU | Tesla T4 ×2 on the VM (device 0 used), sm_75, 15360 MiB |
| driver / toolkit | 580.178.04 / CUDA 13.0 (V13.0.88) |
| host | 4 vCPU, 31 GB RAM; rustc 1.99.1; cmake 3.31.10 |
| command | `bash scripts/kaggle/gpu_session.sh --stages setup,build,test,probe,nsys,llamacpp,kvx --out /kaggle/working/s1` |

## build / test

- `build`: exit 0 after 1011 s (`--release --features kvcachex-cuda`).
- `test`: exit 0 after 104 s. `tests/cuda.rs`, `--include-ignored --test-threads=1`: **9 passed, 0
  failed** for both `CANDLE_DEQUANTIZE_ALL=0` and `=1`; the `kvcachex` subset with
  `MININFER_KVX_ATTN=splitk`: 3 passed.

## probe (decode host/device split)

`bench --backend cuda --cache contiguous --kv-dtype f16 --gen-tokens 64 --runs 3 --warmup 1`.
Decode tok/s is the median of 3 runs. "host fwd %" is the median of
`decode_forward_ms / decode_ms`: the share of decode wall time spent inside `forward()`
(launch and graph construction) rather than in the sampling read-back that waits for the GPU.

| arm | ctx | decode tok/s | host fwd % | prefill tok/s |
|---|---:|---:|---:|---:|
| smol_contig (SmolLM2-360M Q8_0) | 128 | 148.1 | 95% | 6532 |
| smol_contig | 1024 | 149.9 | 95% | 5574 |
| smol_contig_fused (`MININFER_FUSED_PROJ=1`) | 128 | 167.0 | 94% | 7399 |
| smol_contig_fused | 1024 | 162.2 | 94% | 5388 |
| smol_contig_f32w (`CANDLE_DEQUANTIZE_ALL=1`) | 128 | 105.8 | 82% | 4871 |
| smol_contig_f32w | 1024 | 98.6 | 73% | 3598 |
| llama1b_contig (Llama-3.2-1B Q8_0) | 128 | 138.3 | 45% | 4633 |
| llama1b_contig | 1024 | 127.1 | 41% | 3790 |

The paged (KVCacheX) arms failed: `KVCacheX storage on Cuda ... cannot hold F16 K/V (host: f32
or f16; CUDA: f32)`. The probe requested f16 KV for every arm. That is a script error. The
KVCacheX CUDA storage is f32-only by design, and it is documented. Fixed in `8c96502`: the paged
arms now run at f32, next to a contiguous f32 arm.

**Reading.** Llama-3.2-1B has about 3× the weight bytes of SmolLM2-360M but half the layers (16 vs
32). It decodes only 7% slower at 128 tokens, and its forward share is 45% against 95%. So the
360M model's decode on the T4 is dominated by per-op host work, which is hypothesis H1, while the
1B model is closer to bandwidth-bound. Fusing the projections (fewer launches) gains 8–13%. The
nsys profile below bounds what host work alone can explain.

## nsys (SmolLM2-360M, prompt 512, gen 64; 16 s)

| metric | value |
|---|---|
| kernels per decode token | 920 |
| GPU busy per token | 5.837 ms |
| wall per token under nsys | 11.138 ms (89.8 tok/s; tracing overhead included) |
| idle fraction of the span | 0.476 |
| mean busy per kernel | 6.34 µs |

Top kernels by GPU time, decode runs (launches/token, µs/token):

| kernel | launches | µs |
|---|---:|---:|
| mmvq_gguf_q8_0_f32_plain_cuda1 | 223.3 | 1978.2 |
| rmsnorm_f32 | 66.0 | 895.3 |
| gemmSN_NN_kernel (cuBLAS, attention) | 32.0 | 405.2 |
| badd_f32 | 65.8 | 397.6 |
| mul_mat_q (prefill share) | 3.5 | 384.5 |
| mmvq_gguf_quantize_q8_1_f32 | 225.0 | 354.4 |
| softmax_f32 | 32.5 | 237.5 |
| gemmSN_TN_kernel (cuBLAS, attention) | 32.0 | 236.4 |
| rope_i_f32 | 65.0 | 125.4 |
| affine_f32 | 32.5 | 124.2 |
| bmul_f32 | 32.5 | 118.2 |
| copy2d_f32 | 65.0 | 98.3 |
| mul_mat_q_stream_k_fixup | 2.5 | 92.9 |
| usilu_f32 | 32.5 | 86.8 |
| volta_sgemm_64x64_nn | 0.5 | 78.2 |

**Reading.** Unprofiled decode runs at about 148 tok/s (6.76 ms per token), and the GPU is busy
for 5.84 ms of that, so the device is about 86% occupied. Removing every host gap, for example
with CUDA graphs, would therefore lift decode to at most about 171 tok/s with these kernels. The
rest of the gap to llama.cpp is kernel time:

- `rmsnorm_f32` takes 13.6 µs per call. Candle runs one warp per row when there are fewer than
  1024 columns.
- Attention through cuBLAS with softmax, scale and copies costs about 1.1 ms per token.
- The q8_0 matvecs take 1.98 ms per token, near the bandwidth floor for about 0.4 GB of weights
  at the T4's 320 GB/s.

These findings motivate E31: the split-K attention kernels, the one-block rmsnorm, and graph
replay.

## llamacpp

Failed at CMake configure after 10 s: `CUDA::cuda_driver ... target was not found` (FindCUDAToolkit
on Kaggle's CUDA 13 image does not locate libcuda). No llama.cpp numbers from this session. Fixed
in `8c96502` by passing `CUDA_cuda_driver_LIBRARY`.

## kvx

KVCacheX `kvx/release-v0.2` GPU validation (`run_gpu_validation.sh --full`) started at 17:25:27.
Its result is recorded separately once the stage finishes.
