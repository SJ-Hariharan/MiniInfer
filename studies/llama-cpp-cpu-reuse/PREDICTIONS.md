# Predictions, written before the runs (24 December 2026)

llama.cpp 06a0bf6, CPU. The reference is a cold run of the whole text in one call; every row says what happens when the same
tokens are processed another way (`probe.cpp`). "Differs" means that at least one position has other logits.
These come from reading `ggml/src/ggml-cpu/ops.cpp`, `ggml-cpu.c` and `src/llama-kv-cache.cpp`, and from the first M1 measurements in
`results/raw/m1-exact-2026-12-22/llama_long/`. The table with the outcomes is in README.md. P1 to P18 are not edited after the first run; later additions are
below, with the commit that added them. The times are commit times, so `git log -p` on this file checks them.

**The three attention paths** (flash attention, the default):

- *tiled*: 64 or more tokens in the micro-batch. Scores and sums are computed in tiles, in another order.
- *split*: exactly one token, `f16`/`f32` K/V, at least 512 K/V cells, and no `kv_rows`. The positions are divided among the threads and the
  partial sums are added at the end. Cells are padded to 256, so it should start with the 257th token.
- *row by row*: everything else. One sum over the positions in order.

| # | setting | prediction |
|---|---|---|
| P1 | cold run repeated, any setting | never differs |
| P2 | default (`-ub 512`), Q8_0 weights, one token at a time | differs almost everywhere, from the first positions on (tiled against row) |
| P3 | `-ub 60`, separate cache, `f16`, 4 threads, one token at a time, 256 tokens | no difference |
| P4 | the same with 257 tokens or more | first difference at position 256 (the 257th token), and most after it |
| P5 | P4 with 1 thread | no difference |
| P6 | P4 with 2, 3 and 4 threads | each differs |
| P7 | P4 with `q8_0` K/V | no difference |
| P8 | P4 with the unified cache (`kv_rows` on) | no difference, also when the text lands in freed cells |
| P9 | `-ub 60`, separate cache, `f16`, 4 threads: a cache hit whose rest has 2 or more tokens | no difference |
| P10 | the same, but the whole prompt is cached and only its last token runs again | differs (one token, more than 256 cells) |
| P11 | the same, reusing a turn that was generated one token at a time | differs, also in the new text after it, because the stored K/V differ |
| P12 | Q4_K_M, `-ub 60`, unified cache, M1 | differs (repacked weights use other kernels for groups of 4 rows) |
| P13 | P12 with `--repack 0` | no difference |
| P14 | Q8_0 weights on x86 and Arm servers | as on the M1 |
| P15 | Q4_K_M on x86, `-ub 60`, unified cache, `--repack 0` | differs (the tiled K-quant matmul; #31504 lists more causes) |
| P16 | P15 with `GGML_CPU_TILED_MM=0` | uncertain: no difference if the tiled matmul is the only cause left |
| P17 | reference kernels (`ggml_backend_cpu_set_use_ref`) | no difference for Q8_0 |
| P18 | flash attention off (`-fa off`), `-ub 512`, Q8_0 | uncertain; it uses matmul kernels chosen by shape, so probably differs |

What would disprove the explanation: a difference in P3, P5, P7 or P8, a first difference anywhere but position 256 in P4, or a difference that stays when
every listed cause is switched off.

## P19 to P24: added before the main table and the patched runs (P19-P22 in d24695c, 21:33; P23 and P24 in eddc1a6, 21:38)

Known by then, from the first runs on the M1 with SmolLM2 Q8_0: P1, P4 (844 of 1100, first at 256), P8 (400 tokens) hold. **P10 was too strong:** one split step over an
unchanged cache changed the final bits of 51 of the 144 prompt lengths from 257 to 400, not of all. Q8_0 layers round their input to int8, which can remove a tiny difference.

| # | setting | prediction |
|---|---|---|
| P19 | patched build, tiled path off, `-ub 512`, `-np 1` | same counts as `-ub 60 -np 1` |
| P20 | patched build, split path off, `-ub 512`, `-np 1` | same counts as the default server (`kv_rows` on) |
| P21 | patched build, both off, `-ub 512`, `-np 1`, Q8_0 weights | no difference |
| P22 | the split path costs little to avoid: decode at 1024 tokens without it | within 10% of the default |
| P23 | prefix cached and 20 new tokens: default server | differs: row by row for the new part, tiled in the cold run |
| P24 | the same with `-ub 60 -np 1` | no difference: more than one token, so no split |

P23 was not blind: a trial of `scripts/demo.sh` with 3 prompts had already shown one changed answer in the default server after a cache hit.

## P25 and P26: added before the external judge ran on 100 conversations (c16b011, 21:51)

Known by then: a trial with the first 2 conversations on MiniInfer (0 differed). The same trial on llama-server had not finished.

| # | setting | prediction |
|---|---|---|
| P25 | `llm-cachecheck`, 100 conversations, SmolLM2 Q8_0, x86 and Arm: default server and `-np 1` | some answers differ |
| P26 | the same, `-ub 60 -kvu`, and MiniInfer | 0 differ |

## P27 and P28: added after an unexpected result (f637f55, 21:52)

On the M1, `--repack 0` with Q8_0 weights changes every position, with `-ub 60 -kvu` too. Nothing above predicted that. Source: without repacking, two or more tokens go to
`llamafile_sgemm` and one token to `ggml_vec_dot` (`sgemm.cpp`, `if (n < 2) return false`).

| # | setting | prediction |
|---|---|---|
| P27 | patched build, `--repack 0`, tiled and split off, Q8_0, M1 | differs only for one-token steps |
| P28 | P27 with `llamafile_sgemm` off as well | no difference |

## P29 to P31: added after a second unexpected result (the commit after f637f55)

P18 was wrong on the M1: `-fa off` alone, at the default `-ub 512`, gave no difference for a cached prefix, a whole cached prompt, a reused turn and one token at a time. But the
grid of 22 December (`results/raw/m1-exact-2026-12-22/strict/kv_llamacpp_master_grid.txt`, `fa=0`) has differences for a shared prefix and for batched decode, which that set left out.
No hosted result had been read when this was written.

| # | setting | prediction |
|---|---|---|
| P29 | M1, Q8_0, `-fa off`, every path | the copied prefix or batch 3 differs; everything with one sequence is equal |
| P30 | x86, Q8_0, `-fa off` | one token at a time differs: `llamafile_sgemm` takes `f16` K/V from 2 tokens on, one token goes to `ggml_vec_dot` |
| P31 | M1, `-fa off`, speed | slower prefill than the default |

## P32 and P33: added after P28 failed on a Neoverse N2 (before any run with the new switch)

On the N2, `--repack 0` with Q8_0 still differs with `llamafile_sgemm` off. Source (`ggml-cpu.c`, line 1577): on Arm CPUs with `i8mm`, a product handles two rows and two tokens at once
if the number of tokens is even. One token goes to the one-row kernel.

| # | setting | prediction |
|---|---|---|
| P32 | Neoverse, Q8_0, `-ub 60 -kvu --repack 0`, two-row product and `llamafile_sgemm` off | no difference |
| P33 | Neoverse, Llama-3.2-3B Q4_K_M, the same | no difference |

## P34 to P36: added after an independent review (before the new cases ran)

The review found that `hit` with `-ub 60` proves nothing, because its cut is a multiple of 60, that 20 new tokens leave no odd rows for kernels that take 2 or 4 at once, and that Q4_K_M had
not been run on every path. New probe cases: a cut 7 tokens later (`odd hit`) and 19 new tokens (`odd rest`).

| # | setting | prediction |
|---|---|---|
| P34 | Q8_0, `-ub 60 -kvu`, x86 and Arm, every path with the new cases | no difference |
| P35 | Q4_K_M, every path, with the setting that was clean on that CPU so far | uncertain; no difference if we know all causes |
| P36 | Neoverse, Q4_K_M, repacking on, two-row product off | differs: repacking alone is enough |
