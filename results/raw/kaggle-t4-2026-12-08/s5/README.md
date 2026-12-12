# Kaggle T4 session 5 (2026-12-09, same VM as s4, from about 05:58 UTC)

**Provenance.** Transcribed from the notebook output, which was printed compactly
(`awk '{print $1,$2,$3,$4,$5}'` over `probe.log`). The VM files (`/kaggle/working/s5`, export
sha256 `592035714a2c…ca12`, 22,480 bytes) were not downloaded. Same T4 as `../s4`.

| item | value |
|---|---|
| MiniInfer checkout | `d8eeaea` (= `d758262`, grouped `mi_attn_part`, plus the s4 results README) |
| binary check | `target/cuda/release/mininfer` built 06:04 UTC; it contains `MI_MAX_G` (17 matches), so the new kernel source is the one embedded |
| command | `NSYS_ENV="MININFER_CUDA_DECODE=graph" bash scripts/kaggle/gpu_session.sh --stages build,test,probe,nsys --out /kaggle/working/s5` |
| stages | build 0 (recorded as 0 s; the binaries were rebuilt by the test stage), test 0 (82 s), probe 0 (187 s), nsys 0 (9 s) |

Defaults at this commit: ordinary decode, unfused projections, KVCacheX reference kernel. Each
arm sets only what its name says.

## test

`tests/cuda.rs`: 10 passed, 0 failed, in both quantized and exact modes. KVCacheX subset with
split-K: 3 passed in both modes.

## probe

Decode tok/s / fwd % / prefill tok/s. Median of 3 runs, 64 generated tokens, `--max-ctx 2048`.

### SmolLM2-360M Q8_0

| arm | KV | ctx 128 | ctx 1024 | s4 ctx 1024 |
|---|---|---|---|---:|
| contig | f16 | 153.9 / 94% / 6437 | 146.2 / 93% / 5065 | 152.8 |
| contig_f32kv | f32 | 185.1 / 93% / 6157 | 162.9 / 81% / 4935 | 172.2 |
| contig_fused | f16 | 176.9 / 93% / 7306 | 167.9 / 90% / 4997 | 170.3 |
| contig_f32w | f16 | 103.7 / 74% / 4493 | 95.8 / 67% / 3251 | 96.9 |
| contig_eager (E31) | f16 | 220.6 / 77% / 6121 | 197.2 / 68% / 5178 | 178.7 |
| contig_graph (E31) | f16 | 223.6 / 14% / 6087 | **198.9** / 13% / 5185 | 179.1 |
| contig_graph_f32kv (E31) | f32 | 222.1 / 15% / 6003 | 193.0 / 13% / 5101 | 175.8 |
| contig_graph_cnorm (E31, Candle norms) | f16 | 201.1 / 11% / 6119 | 180.9 / 10% / 5117 | 167.2 |
| **contig_graph_fused (E31 + fused)** | f16 | **240.8** / 13% / 6661 | **211.0** / 12% / 4867 | 192.7 |
| paged (KVCacheX reference kernel) | f32 | 184.2 / 76% / 4217 | 97.0 / 40% / 1273 | 98.4 |
| paged_splitk (KVCacheX split-K) | f32 | 191.0 / 80% / 5353 | 177.1 / 75% / 2737 | 183.6 |

The grouped kernel took E31's 128 → 1024 decode loss from 1.17 ms per token (s4) to 0.56 ms
(`contig_graph` 223.6 → 198.9), against 0.41 ms for KVCacheX split-K. At 1024 tokens the E31
arms gain 10–11% over s4. Arms the change cannot affect (contig, fused, f32w, paged) moved by
−6% to +3% between the sessions, which is the cross-session noise to read these against.

### Llama-3.2-1B Q8_0

| arm | KV | ctx 128 | ctx 1024 |
|---|---|---|---|
| contig | f16 | 129.1 / 42% / 4241 | 118.5 / 39% / 3512 |
| contig_f32kv | f32 | 132.3 / 35% / 4174 | 119.3 / 32% / 3452 |
| contig_eager (E31) | f16 | 128.4 / 24% / 4083 | 120.1 / 22% / 3455 |
| contig_graph (E31) | f16 | 133.4 / 4% / 4218 | 122.8 / 4% / 3553 |
| contig_graph_f32kv (E31) | f32 | 131.7 / 4% / 4104 | 120.9 / 4% / 3454 |
| paged (KVCacheX reference kernel) | f32 | 127.2 / 27% / 2950 | 90.5 / 20% / 1119 |

Llama-3.2-1B (16 layers, 3× SmolLM2's weights) gains only 1.03–1.04× from E31: its decode is bound
by the quantized matmul kernels, not by launches.

## nsys: graph mode, SmolLM2, prompt 512, f32 KV

`mi_attn_part_f32` 1034.3 µs per token (s4: 1224.2), 31 launches. The other top kernels are
unchanged within 3%: `mmvq_gguf_q8_0_f32` (not re-read), `mmvq_gguf_quantize_q8_1_f32` 494.7,
`mi_add_rmsnorm_f32` 494.5, `mul_mat_q` 175.0, `mi_attn_combine` 123.5, `badd_f32` 121.0,
`mi_kv_write_f32` 84.5, `mi_silu_mul_f32` 75.0. Grouping cut K/V reads 3× but the kernel time only
16%, so at about 512 positions it is probably latency-bound rather than bandwidth-bound (not
confirmed with `ncu`).
