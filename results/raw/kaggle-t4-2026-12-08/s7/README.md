# Kaggle T4 session 7 (2026-12-09, same VM as s4–s6, from 06:34 UTC): the new defaults

**Provenance.** Transcribed from compact notebook output (`awk` over `probe.log`; the fair-bench
rows of `llamacpp.log`). The VM files (`/kaggle/working/s7`, export sha256 `5eb473f6…2169bd`,
40,821 bytes) were not downloaded. Session 6 (`89e3682`) was stopped after its test stage, which
passed (10/10 and 3/3 under the graph/fused defaults); s7 supersedes it.

| item | value |
|---|---|
| MiniInfer commit | `6a28e7c`. Defaults on CUDA: graph decode, fused projections, KVCacheX split-K. Pins KVCacheX `e30eaca` |
| command | `bash scripts/kaggle/gpu_session.sh --stages build,test,probe,nsys,llamacpp --out /kaggle/working/s7` |
| stages | build 0 (479 s), test 0 (81 s), probe 0 (243 s), nsys 0 (9 s), llamacpp 0 (97 s; llama.cpp `b12918` already built) |

## test

`tests/cuda.rs`: **10 passed, 0 failed** in quantized and exact modes. These run under the new
defaults, so every CUDA generation test goes through the graph decode with fused projections.
KVCacheX subset: 3 passed in each mode, first with split-K (now the default), then with
`MININFER_KVX_ATTN=reference`.

## probe

Decode tok/s / fwd % / prefill tok/s; median of 3 runs, 64 generated tokens, `--max-ctx 2048`.
Every arm except `*_default` pins `MININFER_CUDA_DECODE` and `MININFER_FUSED_PROJ`. `*_default`
is what a user gets: f32 KV, graph decode, fused projections.

### SmolLM2-360M Q8_0

| arm | KV | ctx 128 | ctx 1024 |
|---|---|---|---|
| **default** | f32 | **255.7** / 13% / 7101 | **221.0** / 12% / 5299 |
| contig (old default path, f16 KV) | f16 | 154.0 / 94% / 6556 | 152.6 / 94% / 5476 |
| contig_f32kv (old CLI default) | f32 | 182.0 / 93% / 6466 | 172.4 / 84% / 5425 |
| contig_fused | f16 | 172.9 / 93% / 7418 | 169.2 / 91% / 5161 |
| contig_f32w | f16 | 105.6 / 72% / 4794 | 96.4 / 66% / 3319 |
| contig_eager | f16 | 223.1 / 74% / 6127 | 198.4 / 67% / 5252 |
| contig_graph | f16 | 224.8 / 15% / 6123 | 198.9 / 14% / 5215 |
| contig_graph_f32kv | f32 | 223.1 / 15% / 6054 | 194.2 / 13% / 5127 |
| contig_graph_cnorm | f16 | 202.2 / 11% / 6135 | 181.4 / 10% / 5136 |
| contig_graph_fused | f16 | 240.6 / 13% / 6612 | 212.3 / 12% / 4890 |
| paged (reference kernel) | f32 | 192.4 / 77% / 4464 | 98.4 / 40% / 1342 |
| paged_splitk | f32 | 197.3 / 81% / 5618 | 182.7 / 77% / 2870 |

### Llama-3.2-1B Q8_0

| arm | KV | ctx 128 | ctx 1024 |
|---|---|---|---|
| **default** | f32 | **133.8** / 3% / 4176 | **121.9** / 3% / 3274 |
| contig | f16 | 130.6 / 42% / 4253 | 119.5 / 39% / 3534 |
| contig_f32kv | f32 | 132.3 / 34% / 4119 | 119.2 / 31% / 3424 |
| contig_eager | f16 | 132.5 / 24% / 4159 | 122.8 / 22% / 3543 |
| contig_graph | f16 | 133.4 / 4% / 4212 | 122.9 / 4% / 3497 |
| contig_graph_f32kv | f32 | 131.2 / 4% / 4079 | 118.7 / 4% / 3409 |
| contig_graph_fused | f16 | 133.2 / 3% / 4080 | 122.4 / 3% / 3299 |
| paged (reference kernel) | f32 | 127.3 / 27% / 3031 | 91.0 / 19% / 1125 |
| paged_splitk | f32 | 127.1 / 28% / 3686 | 116.2 / 26% / 2225 |

**Reading (same session, same VM).**
- New default vs old default (`contig_f32kv`): SmolLM2 decode 1.40× / 1.28× at 128 / 1024,
  prefill 1.10× / 0.98×. Llama-3.2-1B decode 1.01× / 1.02×, prefill 1.01× / 0.96×.
- Fusion on top of graph decode:
  - f32 KV (`default` vs `contig_graph_f32kv`): SmolLM2 decode 1.15× / 1.14×, prefill
    1.17× / 1.03×; Llama 1.02× / 1.03×, prefill 1.02× / 0.96×.
  - f16 KV (`contig_graph_fused` vs `contig_graph`): SmolLM2 decode 1.07× / 1.07×, prefill
    1.08× / 0.94×; Llama 1.00× / 1.00×, prefill 0.97× / 0.94×.
  - So fusion helps SmolLM2 and is neutral to slightly negative for Llama-3.2-1B. The cost is in
    prefill at longer prompts.
- KVCacheX split-K vs reference kernel: SmolLM2 1.03× / 1.86× at 128 / 1024, Llama-3.2-1B
  1.00× / 1.28×; prefill at 1024 2.1× / 2.0×.

## llama.cpp vs MiniInfer defaults (`scripts/fair_bench.py`)

Same GGUF file, **f16 K/V in both** (`--kv-dtype f16`; the fair bench pins it, so MiniInfer here
is not at its f32-KV CLI default). Graph decode and fused projections are on (MiniInfer defaults),
all layers on the GPU, 64 generated tokens. Median (min–max).

### SmolLM2-360M Q8_0 (n = 6)

| prompt | engine | prefill tok/s | decode tok/s | TTFT ms | GPU util % |
|---:|---|---:|---:|---:|---:|
| 128 | llama.cpp | 4741.7 (4026.0–4750.5) | **279.38** (268.78–280.41) | 27.0 (26.9–31.8) | 46 |
| 128 | MiniInfer | **6734.6** (6635.4–6901.1) | 242.56 (239.74–244.63) | **19.0** (18.5–19.3) | 97 |
| 512 | llama.cpp | **8543.6** (7937.8–8984.2) | **273.50** (268.95–273.72) | **59.9** (57.0–64.5) | 46 |
| 512 | MiniInfer | 6328.1 (6207.6–6443.5) | 225.15 (221.54–228.20) | 80.9 (79.5–82.5) | 97 |
| 1024 | llama.cpp | **13185.3** (12141.6–16658.3) | **265.78** (261.40–266.17) | **77.9** (61.5–84.3) | 46 |
| 1024 | MiniInfer | 4898.4 (4819.4–5161.7) | 206.06 (203.36–209.95) | 209.1 (198.4–212.5) | 97 |
| 2048 | llama.cpp | **19304.6** (18982.2–19527.6) | **250.83** (247.78–251.40) | **106.1** (104.9–107.9) | 46 |
| 2048 | MiniInfer | 3383.4 (3331.4–3450.9) | 179.51 (177.27–182.49) | 605.5 (593.5–614.8) | 97 |

### Llama-3.2-1B Q8_0 (n = 3)

| prompt | engine | prefill tok/s | decode tok/s | TTFT ms | GPU util % |
|---:|---|---:|---:|---:|---:|
| 128 | llama.cpp | 3444.3 (3199.4–3448.1) | **164.95** (162.43–165.17) | 37.2 (37.1–40.0) | 37 |
| 128 | MiniInfer | **4188.6** (4143.0–4242.6) | 135.56 (134.21–135.66) | **30.6** (30.2–30.9) | 0 |
| 1024 | llama.cpp | **8932.0** (7292.8–9553.7) | **160.92** (160.23–160.94) | **114.6** (107.2–140.4) | 37 |
| 1024 | MiniInfer | 3343.1 (3331.2–3351.6) | 125.34 (124.43–125.57) | 306.3 (305.5–307.4) | 0 |

**Reading.**
- llama.cpp's decode lead on SmolLM2 fell from 1.80–1.90× (s4, ordinary decode) to 1.15× at 128,
  1.21× at 512, 1.29× at 1024 and 1.40× at 2048.
- On Llama-3.2-1B it is unchanged at 1.22× / 1.28×. That model is bound by the quantized GEMV
  kernels, which E31 does not touch.
- MiniInfer prefills faster only at 128 tokens (1.42×, 1.22×). At 1024–2048 llama.cpp prefills
  2.7–5.7× faster, so prefill is now the largest gap.
- MiniInfer's SmolLM2 prefill at 512–1024 is 13% below s4 (cross-session). The same-session probe
  attributes about 6% of that to fusion at f16 KV.
- GPU-util readings come from sampled `nvidia-smi` and are not comparable across engines (0 for
  the short Llama runs).
