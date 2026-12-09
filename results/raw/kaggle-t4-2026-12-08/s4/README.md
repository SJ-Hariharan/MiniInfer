# Kaggle T4 session 4 (2026-12-09, from 04:33 UTC)

**Provenance.** These numbers are transcribed from screenshots of the notebook output, as in `../s1`–`../s3`.
The browser pane stopped repainting while the summary was being read, so a few probe rows were
not read; they are marked. The VM files (`/kaggle/working/s4`, export sha256 `38c7e857…c0136a`,
48,476 bytes) were not downloaded. Hardware: Tesla T4 (sm_75), driver 580.178.04, CUDA 13.0,
4 vCPU.

| item | value |
|---|---|
| MiniInfer commit | `518eac2` (E31 with own rmsnorm, fused add+norm, SwiGLU kernel, offset views, RoPE inside the attention kernels, 64-position partitions with split head dims) |
| command | `NSYS_ENV="MININFER_CUDA_DECODE=graph" bash scripts/kaggle/gpu_session.sh --stages env,setup,build,test,probe,nsys,llamacpp --out /kaggle/working/s4` |
| stages | setup 0 (37 s), build 0 (1052 s, cold), test 0 (106 s), probe 0 (185 s), nsys 0 (11 s), llamacpp 0 (llama.cpp `b12918`, built from source; CMake found the driver's libcuda) |

## test

- `tests/cuda.rs`: **10 passed, 0 failed**, including `cuda_device_decode_matches_ordinary_decode`
  (off, eager and graph, with f32 and f16 KV).
- KVCacheX subset (`kvcachex-cuda`): 3 passed.

## probe

Decode tok/s / fwd % / prefill tok/s. Median of 3 runs, 64 generated tokens, `--max-ctx 2048`.

### SmolLM2-360M Q8_0

| arm | KV | ctx 128 | ctx 1024 |
|---|---|---|---|
| contig | f16 | 155.7 / 94% / 6530 | 152.8 / 94% / 5494 |
| contig_f32kv (CLI default) | f32 | 180.7 / 93% / 6486 | 172.2 / 86% / 5462 |
| contig_fused | f16 | 175.6 / 93% / 7444 | 170.3 / 91% / 5159 |
| contig_f32w | f16 | 105.8 / 73% / 4737 | 96.9 / 66% / 3359 |
| contig_eager (E31) | f16 | 226.4 / 76% / 6175 | 178.7 / 60% / 5275 |
| contig_graph (E31) | f16 | 227.2 / 15% / 6143 | 179.1 / 12% / 5296 |
| contig_graph_f32kv (E31) | f32 | not read | 175.8 / 12% / 5258 |
| contig_graph_cnorm (E31, Candle norms) | f16 | 207.4 / 11% / 6287 | 167.2 / 9% / not read |
| **contig_graph_fused (E31 + fused QKV / gate-up)** | f16 | **249.5** / 13% / 6844 | **192.7** / 10% / 5099 |
| paged (KVCacheX gather) | f32 | 193.0 / 78% / 4475 | 98.4 / 41% / 1347 |
| paged_splitk (KVCacheX split-K) | f32 | 197.8 / 83% / 5577 | 183.6 / 77% / 2890 |

`contig_graph_fused` ran for the first time (offset views, `4e7615d`): the best decode arm,
1.60× `contig` at 128 and 1.26× at 1024.

E31 loses 1.17 ms per token from context 128 to 1024 (`contig_graph`, 227.2 → 179.1), while
KVCacheX split-K loses 0.39 ms (197.8 → 183.6). The split-K kernel groups query heads per KV
head; `mi_attn_part` read K/V once per query head. Fixed in `d758262` (measured in `../s5`).

### Llama-3.2-1B Q8_0

| arm | KV | ctx 128 | ctx 1024 |
|---|---|---|---|
| contig, contig_f32kv, contig_eager, contig_graph | | not read | not read |
| contig_graph_f32kv (E31) | f32 | not read | 111.8 / 3% / 3580 |
| paged (KVCacheX gather) | f32 | 130.9 / 29% / 3099 | 93.7 / 20% / 1153 |

## nsys: graph mode, SmolLM2, prompt 512, f32 KV

| metric | s3 (`dc43d98`) | s4 (`518eac2`) |
|---|---:|---:|
| kernels per token | 731.3 | 638.3 |
| GPU busy per token | | 5.279 ms |
| wall per token (GPU span) | | 6.181 ms (161.8 tok/s) |
| idle fraction of span | | 0.146 |

Top kernels (µs per token, launches per token): `mmvq_gguf_q8_0_f32` 2172.7 (218);
`mi_attn_part_f32` **1224.2** (31); `mi_add_rmsnorm_f32` 483.1 (62); `mmvq_gguf_quantize_q8_1_f32`
482.5 (218); `mul_mat_q` 171.8; `mi_attn_combine` 122.0 (31); `badd_f32` 118.1; `mi_kv_write_f32` 82.2
(31); `mi_silu_mul_f32` 73.0 (31). The rewritten scores loop (`902c0e8`) did not reduce
`mi_attn_part` (s3: 1249 µs).

## llama.cpp baseline (first T4 numbers)

`scripts/fair_bench.py`: same GGUF file, f16 K/V cache in both engines (`--kv-dtype f16`,
`-ctk f16 -ctv f16`), all layers on the GPU (`-ngl 99`), 64 generated tokens, cooldown 5 s.
MiniInfer runs its **default (ordinary) decode**, not E31. Median (min–max).

### SmolLM2-360M Q8_0 (n = 6: 3 runs × 2 rounds)

| prompt | engine | prefill tok/s | decode tok/s | TTFT ms | peak RSS MiB | peak VRAM MiB | GPU util % |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | llama.cpp | 5044.6 (4226.3–5492.3) | **279.26** (270.02–280.09) | 25.4 (23.3–30.3) | 745 | 397 | 42 |
| 128 | MiniInfer | **6534.4** (6520.4–6549.0) | 147.32 (140.94–150.51) | **19.6** (19.5–19.6) | 522 | 927 | 82 |
| 512 | llama.cpp | **9028.6** (8406.8–9769.5) | **273.37** (268.56–273.75) | **56.7** (52.4–60.9) | 745 | 397 | 42 |
| 512 | MiniInfer | 7311.3 (7181.0–7646.1) | 148.34 (146.70–149.66) | 70.0 (67.0–71.3) | 522 | 927 | 82 |
| 1024 | llama.cpp | **13220.2** (11641.6–16844.4) | **265.73** (261.57–266.12) | **77.5** (60.8–88.0) | 745 | 397 | 42 |
| 1024 | MiniInfer | 5639.5 (5583.6–5693.3) | 147.29 (140.60–152.31) | 181.6 (179.9–183.4) | 522 | 927 | 82 |

The 2048-prompt rows were not read.

### Llama-3.2-1B Q8_0 (n = 3, 1 round)

| prompt | engine | prefill tok/s | decode tok/s | TTFT ms | peak RSS MiB | peak VRAM MiB | GPU util % |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | llama.cpp | 3455.1 (3286.9–3536.4) | **165.94** (163.69–166.15) | 37.0 (36.2–38.9) | 1690 | 821 | 33 |
| 128 | MiniInfer | **4741.9** (4740.8–4779.2) | 137.52 (137.12–137.65) | **27.0** (26.8–27.0) | 664 | 1791 | 0 |
| 1024 | llama.cpp | **8758.0** (6984.7–9577.6) | **161.66** (160.85–161.71) | **116.9** (106.9–146.6) | 1690 | 821 | 33 |
| 1024 | MiniInfer | 3855.8 (3842.4–3860.8) | 126.11 (125.98–126.63) | 265.6 (265.2–266.5) | 664 | 1791 | 0 |

**Reading.** On the T4, llama.cpp decodes SmolLM2 1.90× faster than MiniInfer's default path (1.80×
at 1024) and Llama-3.2-1B 1.21× faster (1.28× at 1024). MiniInfer prefills faster at 128 tokens
on both models (1.30×, 1.37×), slower from 512 on (prefill falls with length: Candle's attention
materialises the score matrix). The best E31 arm in the probe (249.5 tok/s, SmolLM2, 128) would
close most of the SmolLM2 decode gap, but the probe and `llama-bench` are different harnesses, so
that is an indication, not a measured ratio. MiniInfer uses about 2.2–2.3× the VRAM (927 vs 397 MiB, 1791 vs 821 MiB;
`--max-ctx 2048` cache preallocated). The GPU-utilisation column samples `nvidia-smi` and reads 0
for the short Llama runs; do not use it.
