# Kaggle T4 session 2 (2026-12-08, from 17:45 UTC)

**Provenance.** These numbers are transcribed from screenshots of the notebook output, as in
`../s1/README.md`. The raw logs and `probe_*.json` files are on the VM in `/kaggle/working/s2/` and
are not in this repository. The hardware and toolkit are the same as in session 1: one Tesla T4
(sm_75), driver 580.178.04, CUDA 13.0, 4 vCPU.

| item | value |
|---|---|
| MiniInfer commit | `a8340ab` (E31 with its own rmsnorm; without the fused add+norm `884cc23`) |
| command | `NSYS_ENV="MININFER_CUDA_DECODE=graph" bash scripts/kaggle/gpu_session.sh --stages env,build,test,probe,nsys,llamacpp --out /kaggle/working/s2` |
| stages | build 0 (482 s), test 1 (79 s), probe 0 (188 s), nsys 0 (10 s), llamacpp 1 (10 s) |

## test

| item | result |
|---|---|
| `tests/cuda.rs`, `CANDLE_DEQUANTIZE_ALL=0` | 9 passed, 1 failed |
| `tests/cuda.rs`, `CANDLE_DEQUANTIZE_ALL=1` | 9 passed, 1 failed |
| KVCacheX subset with split-K | 3 passed, twice |
| failing test, both modes | `cuda_device_decode_matches_ordinary_decode` |
| failure point | `tests/cuda.rs:149`, the `prompt()` precondition `ids.len() >= n` |
| cause | the fixture prompt has fewer than the 300 tokens the test requested |

No decode ran in the failing test, so this is a test bug and not a decode mismatch. It is fixed in
`9e42938` (128 prompt tokens). Token equivalence of the device path is therefore **not yet shown
on the GPU**.

## probe

All runs use `bench --cache contiguous|kvcachex --gen-tokens 64 --runs 3 --warmup 1`. Decode is
the median of the 3 runs. "fwd %" is `decode_forward_ms / decode_ms`.

### SmolLM2-360M Q8_0

| arm | KV | ctx 128: decode / fwd % / prefill | ctx 1024: decode / fwd % / prefill |
|---|---|---|---|
| contig | f16 | 145.9 / 94% / 6500 | 144.6 / 94% / 5552 |
| contig_f32kv | f32 | 176.1 / 93% / 6438 | 171.0 / 88% / 5538 |
| contig_fused (`MININFER_FUSED_PROJ=1`) | f16 | 173.9 / 93% / 7424 | 168.1 / 91% / 5238 |
| contig_f32w (`CANDLE_DEQUANTIZE_ALL=1`) | f16 | 105.8 / 74% / 4713 | 97.4 / 67% / 3453 |
| contig_f16gemm (E30) | f16 | 147.2 / 94% / 6260 | 150.2 / 93% / 5338 |
| **contig_eager** (E31) | f16 | **206.8** / 83% / 6285 | **166.7** / 70% / 5292 |
| **contig_graph** (E31) | f16 | **205.7** / 15% / 6229 | **166.8** / 13% / 5288 |
| contig_graph_cnorm (E31, Candle rmsnorm) | f16 | 189.3 / 12% / 6276 | 155.9 / 10% / 5253 |
| paged (KVCacheX, gather) | f32 | 191.1 / 82% / 4484 | 98.0 / 42% / 1361 |
| paged_splitk (KVCacheX split-K) | f32 | 197.5 / 85% / 5639 | 185.1 / 79% / 2924 |

`smol_contig_graph_fused` does not appear in the summary table; its log has not been read.

### Llama-3.2-1B-Instruct Q8_0

| arm | KV | ctx 128: decode / fwd % / prefill | ctx 1024: decode / fwd % / prefill |
|---|---|---|---|
| contig | f16 | 132.3 / 42% / 4400 | 120.5 / 40% / 3580 |
| contig_f32kv | f32 | 134.8 / 37% / 4286 | 121.6 / 34% / 3532 |
| contig_f16gemm (E30) | f16 | 127.2 / 48% / 2668 | 117.8 / 39% / 3184 |
| contig_eager (E31) | f16 | 128.9 / 31% / 4200 | 108.8 / 26% / 3495 |
| contig_graph (E31) | f16 | 128.8 / 4% / 4142 | 108.6 / 4% / 3482 |
| paged (KVCacheX, gather) | f32 | 129.3 / 31% / 3102 | 92.2 / 21% / 1130 |

## nsys: graph mode, SmolLM2, prompt 512, gen 64

| metric | value |
|---|---|
| kernels per token | 793.3 (session 1, ordinary path: 920) |
| GPU busy per token | 6.469 ms |
| wall per token under nsys | 7.187 ms (139.1 tok/s) |
| idle fraction of the span | 0.100 (session 1: 0.476) |
| mean busy per kernel | 8.15 µs |

Top kernels (launches per token, µs per token):

| kernel | launches | µs |
|---|---:|---:|
| mmvq_gguf_q8_0_f32_plain_cuda1 | 218.0 | 2257.1 |
| **mi_attn_part_f32** | 31.0 | **1967.5** |
| mmvq_gguf_quantize_q8_1_f32 | 218.0 | 502.6 |
| mi_rmsnorm_f32 | 63.0 | 390.1 |
| badd_f32 | 62.8 | 293.0 |
| mul_mat_q | 1.8 | 176.4 |
| rope_i_f32 | 62.5 | 168.3 |
| bmul_f32 | 31.2 | 118.9 |
| mi_attn_combine | 31.0 | 111.5 |
| usilu_f32 | 31.2 | 96.9 |
| mi_kv_write_f32 | 31.0 | 76.2 |
| softmax_f32 | 0.2 | 43.4 |
| fast_argmax_f32 | 1.0 | 43.2 |
| mul_mat_q_stream_k_fixup | 1.2 | 42.3 |
| volta_sgemm_64x64_nn | 0.2 | 35.5 |

## Reading

- **Device-resident decode removes the host bottleneck.** SmolLM2 at 128 tokens goes from 145.9 to
  206.8 tok/s, 1.42×. Graph replay adds nothing over eager mode (205.7 vs 206.8 tok/s). Once the
  token stays on the device, the CPU's launches keep ahead of the GPU and the GPU is busy 90% of
  the time. So the remaining gap is kernel time, which is hypothesis H2.
- **The new attention kernel was the problem at longer context and on the larger model.**
  `mi_attn_part_f32` took 63 µs per call: each block summed V over 256 positions serially on half
  its threads. That is why E31's gain shrinks at 1024 tokens (1.15×) and why it is slower than the
  ordinary path on Llama-3.2-1B. Rewritten in `9e42938` with 64-position partitions and a parallel
  V sum; session 3 measures it.
- **The one-block rmsnorm** improves decode by 8–9% at both context lengths: compare graph with
  graph_cnorm. It costs 6.2 µs per call, against 13.6 µs for Candle's.
- **f32 KV beats f16 KV on CUDA** for the ordinary path: 176 vs 146 tok/s for SmolLM2 at 128 tokens.
  Candle converts f16 KV with extra cast kernels. This matters for MiniInfer's CUDA default and
  for the fair comparison with KVCacheX, whose CUDA storage is f32.
- **KVCacheX with split-K beats MiniInfer's own contiguous cache at the same f32 KV:** 197.5 vs
  176.1 tok/s at 128 tokens (1.12×), and 185.1 vs 171.0 at 1024 (1.08×). This is the first GPU
  measurement where KVCacheX is the faster path. Prefill with KVCacheX is slower: 5639 vs 6438
  tok/s at 128 tokens and 2924 vs 5538 at 1024.
- **E30 (f16 GEMM prefill) also loses on CUDA:** 0.96–0.97× on SmolLM2 and 0.61–0.89× on Llama-1B.
  Reverted in `862986f`.
- **llama.cpp failed again.** CMake still found no libcuda: the stub path does not exist and
  `ldconfig` does not list the driver. The driver library is `/usr/local/nvidia/lib64/libcuda.so`
  (580.178.04), on `LD_LIBRARY_PATH`. Fixed in `9e42938`.
