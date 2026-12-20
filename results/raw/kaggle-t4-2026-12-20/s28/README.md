# T4 session s28 (Kaggle commit run 385550222, 2026-12-20)

Long-context perplexity and int8-vs-f16 token agreement for MiniInfer (stage `lcppl`), and the
KVCacheX GPU validation with the KV-format kernel benchmark (stage `kvx`). Stages
`env,setup,build,lcppl,kvx`, all exit 0: env 5 s, setup 65 s, build 1057 s, lcppl 6582 s,
kvx 4820 s. Run time 12550 s.

- **Code:** MiniInfer f4db7e3 (`eng/v0.5-phase3`); KVCacheX 6064bdb (`kvx/v0.3-kv-formats`).
- **Machine:** Tesla T4 ×2 (cc 7.5, driver 580.178.04, CUDA 13.0, nvcc 13.0), 4 vCPU Xeon @ 2.00 GHz,
  31 GB RAM (33,658,150,912 bytes as recorded). One GPU per process.
- **Model:** Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
  `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c`.
- **Text:** Project Gutenberg #2600 (*War and Peace*), CRs stripped: `wp_lf.txt`, sha256
  `07e7d16c993ab0d37c346e88981748df836a64bb824af5df82fe0cb1c7fc3c74`, 775,709 tokens with BOS.
- **Archive:** the full output stays on Kaggle as `s28.tgz` (export sha256
  `592668156004e8a1d288b6f661bf9bde780c6f43c7672d93c76411110eb64136`, 4,592,995 bytes;
  `manifest.json` lists 73 files, 15,338,785 bytes).

## Files here, and how they were copied

Everything was read in the browser from the run's Output viewer. Only `lcppl/agree.txt` is a byte
copy. The rest are transcriptions; each table below names its source and that source's sha256 from
the run's `manifest.json`.

| file here | source in the run output | source sha256 (manifest) | how copied |
|---|---|---|---|
| `lcppl/agree.txt` | `lcppl/agree.txt` | `07a6334e…0922` | byte copy (sha256 equal) |
| `lcppl/agree_8b_32768.json` | `lcppl/agree_8b_32768.json` | `aea3a431…cd89` | values transcribed, all fields |
| `lcppl/agree_8b_65536.json` | `lcppl/agree_8b_65536.json` | `d3d8dc51…6313` | values transcribed, all fields |
| `lcppl/mi_reports.jsonl` | `lcppl/mi_8b_{f16,int8}_{32768,65536}.json`, `mi_8b_int8_131072.json` | `2d3f0d45…`, `bdb6d3e7…`, `81d24e45…`, `bf36d976…`, `2fd50cb1…` | the `report` fields including `running_ppl`; values exact (read via Kaggle's viewer API, which re-serializes JSON) |
| `lcppl/lcppl_summary.txt` | `lcppl.log`, `lcppl/ll_8b_{f16,q8_0}_32768.log` | `b0086e17…`, `4ac12e8c…`, `5c0929b4…` | result lines verbatim (llama.cpp build output left out) |
| `kvx/bench-formats.md` | `logs/bench-formats.log` (its table) | `c5bb7759…47a4` | 108 rows; sha256 of the row text equals that of the log's rows |
| `kvx/kvx_steps.md` | `benchmark-summary.md` | `6ab45651…ab41` | steps, accuracy, real-model and Benchmark C tables reformatted; every number checked against the source |

The per-position TSVs (`mi_*.tsv`: top-1 token and true-token logprob for every scored position) are
in the Kaggle archive only. They are 1–1.5 MB each.

## Method (stage `lcppl`)

This follows llama-perplexity. The text is cut into chunks of `n_ctx` tokens, BOS starts each
chunk, and the second half of each chunk is scored. MiniInfer prefills in 512-token pieces and keeps
all logits. The KV cache is f16 or int8 (E58: the first 4 positions stay f16). No prefill switch was set, so the code's defaults applied: CUDA flash prefill mode (`PrefillAttnMode`
defaults to flash) with the v2 kernel (`FlashKernel` defaults to v2). For f16 KV that is E50's
kernel. The int8 cache follows the same switch, giving E60's int8 copy. This comes from reading
the code; the run logs carry no kernel counters. The reports' `prefill_attention: "matmul"` label
comes from the Matmul/Metal-SDPA switch and does not show the CUDA path. `--dump-scored` writes one line per scored position. `ppl_agree.py`
pairs the f16 and int8 files for each context.

llama.cpp ran `llama-perplexity -c 32768 -b 2048 -ub 512 -ngl 99 -fa on` with f16 or q8_0 K/V on
the same file. 64K was not run with llama.cpp, because llama-perplexity keeps a whole chunk's logits
in host RAM (65,536 × 128,256 × 4 B = 33.6 GB, more than the VM has).

Each run was done once (one pass over the text). The `+/-` values are llama-perplexity-style
standard errors over the scored tokens, not run-to-run dispersion.

## Results

| engine | KV | n_ctx | chunks | scored | ppl ± se | seconds |
|---|---|---:|---:|---:|---|---:|
| MiniInfer | f16 | 32768 | 6 | 98,298 | 9.4985 ± 0.0764 | 381.5 |
| MiniInfer | int8 | 32768 | 6 | 98,298 | 9.4981 ± 0.0764 | 411.8 |
| llama.cpp | f16 | 32768 | 6 | (same rule) | 9.4720 ± 0.0761 | 383 |
| llama.cpp | q8_0 | 32768 | 6 | (same rule) | 9.4811 ± 0.0762 | 401 |
| MiniInfer | f16 | 65536 | 4 | 131,068 | 9.3661 ± 0.0656 | 705.0 |
| MiniInfer | int8 | 65536 | 4 | 131,068 | 9.3678 ± 0.0656 | 738.5 |
| MiniInfer | int8 | 131072 | 2 | 131,070 | 9.2392 ± 0.0642 | 1160.2 |

The llama.cpp seconds are its elapsed-time stamps.

Running perplexity after each chunk at 32K, f16:

| chunk | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| MiniInfer | 9.3688 | 9.4295 | 9.5874 | 9.6081 | 9.4937 | 9.4985 |
| llama.cpp | 9.3485 | 9.4022 | 9.5580 | 9.5829 | 9.4675 | 9.4720 |
| MiniInfer / llama.cpp | +0.22% | +0.29% | +0.31% | +0.26% | +0.28% | +0.28% |

Running perplexity at 32K, int8: 9.3844, 9.4328, 9.5834, 9.6063, 9.4923, 9.4981. That is within
±0.17% of f16 in every chunk. At 64K, f16: 9.4817, 9.4618, 9.4559, 9.3661; int8: 9.4858, 9.4603,
9.4588, 9.3678. At 128K, int8: 9.4844, 9.2392.

int8 vs f16 on the same positions (`ppl_agree.py`):

| n_ctx | positions | top-1 agreement | differ | mean / p50 / p99 / max \|Δ logprob\| | ppl change |
|---:|---:|---:|---:|---|---:|
| 32768 | 98,298 | 97.407% | 2,549 | 0.0457 / 0.0248 / 0.2762 / 3.858 | −0.003% |
| 65536 | 131,068 | 97.476% | 3,308 | 0.0455 / 0.0244 / 0.2774 / 3.305 | +0.018% |

## What this does and does not show

- **8-bit KV changes perplexity very little at 32K and 64K.** MiniInfer int8 is −0.003% (32K) and
  +0.018% (64K) from its own f16. llama.cpp q8_0 is +0.096% from its own f16 at 32K. This is one run
  on one text.
- **There is no noise floor for the agreement figure.** No f16-vs-f16 run with a different kernel or
  batch was made, so 97.4% top-1 agreement cannot be judged on its own. Prefer the perplexity
  change and the |Δ logprob| distribution.
- **128K has absolute perplexity only.** There is no f16 reference (f16 128K does not fit in a T4's
  VRAM), no llama.cpp reference and no token agreement. The run completed and its value is
  plausible. That is all it shows.
- **The 9.50 / 9.37 / 9.24 values across contexts were scored on different token sets** (6, 4
  and 2 chunks; second halves only). Lower perplexity at longer context is expected, but it is not a
  correctness test.
- **Open: MiniInfer f16 is 0.22–0.31% above llama.cpp f16 in every chunk at 32K on CUDA.** That is
  systematic, not one outlier chunk. What earlier runs show:
  - At 512 tokens on CPU and Metal (SmolLM2/1B files in `results/raw/perplexity/`), the engines
    agreed within about 0.1%, with mixed sign.
  - On CUDA at 512 tokens (s25, `results/raw/colab-t4-2026-12-16/s25`), this same 8B file was
    already +0.14% (27.8275 vs 27.7879); 3B was −0.03%.
  So part of the offset is there at short context on CUDA for this model. At 32K it roughly
  doubles. The cause is not established.
  - A code read rules out one candidate: MiniInfer applies Llama-3.1's RoPE scaling from the GGUF
    `rope_freqs.weight` tensor, as llama.cpp does.
  - The rope angles are formed differently. MiniInfer takes `p · inv_freq` in f32; llama.cpp
    forms them as an iterated f32 product. Rounding at large positions therefore differs, by up to
    about 2e-3 rad at 32K for the fastest frequency. That is a lead, untested.
  - Other candidates: the CUDA GEMV/flash numerics and the batch shape (512 vs llama's 2048/512).

## Stage `kvx` (KVCacheX 6064bdb, `scripts/run_gpu_validation.sh --full`)

Status PASS. All 22 steps exited 0. Tests: core CPU 103, CUDA storage 16, kernel reference 12,
kernel GPU 18, Candle CPU 14 (1 ignored), Candle CUDA 8 (1 ignored), real model 1; none failed.
Every paged-attention accuracy group passed, including `formats_long` and
`splitk_beyond_reference_limit` to 65,537 positions. `bench-formats` finished all 108 cases in
3430 s, against the 3600 s per-step limit. See `kvx/kvx_steps.md` and `kvx/bench-formats.md`.

The format benchmark shows **no decode speed gain from f16 or int8 pools**. At one query, f32 is the
fastest format at all 12 model × length points. Examples:

- 8B at 65,536 positions: f32 3794.6 µs, f16 4567.1, int8 4497.7.
- 1B at 65,536: f32 3351.8, f16 3550.5, int8 3996.3.

The stored-K/V rates for int8 (17–35 GB/s) are far below T4's ~320 GB/s, so these kernels are not
limited by bandwidth. Smaller pools save memory and cost time per step. At 512 queries, the flash
kernel is 17–48x faster than split-K, and int8 is 6.5–18.8% slower than f16 there. The `max abs err`
column compares each format against a reference built from its own stored values. It measures kernel
arithmetic, not quantization error.
