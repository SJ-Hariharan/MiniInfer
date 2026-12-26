# T4: Qwen's fast decode step, guessing ahead on the GPU, KVCacheX prompts (25 and 26 December 2026)

Colab machines with a Tesla T4 (driver 580.82.07) and an Intel Xeon at 2.0 GHz with 8 virtual cores. Three runs, each with commit 2d011f5 plus a patch that was not committed yet. The first 16 digits of the
patch's SHA-256 are in the first lines of each `summary.txt`; the third patch is the code that this folder was committed with, except for documents and results.
The commands are in each folder's `run.sh.txt`.

## `speed/` (patch d3510043779d3710): before and after, in turns

"Before" is 2d011f5, "after" the patch. Ratios are medians of paired runs with their range. `summary.py` makes them from `sp_*.json`.

| decode, 128 tokens after a 512-token prompt | before | after | ratio | n | same tokens |
|---|---|---|---|---|---|
| Qwen2.5-0.5B Q8_0 | 170.9 | 267.5 tokens/s | 1.56x (1.55–1.58) | 4 | yes |
| Qwen3-0.6B Q8_0 | 150.7 | 224.3 tokens/s | 1.49x (1.47–1.51) | 4 | **no** (other rounding; results on a GPU are not exact) |
| SmolLM2-360M Q8_0 (had the fast step already) | | | 1.00x | 3 | yes |

| prompt reading with KVCacheX blocks, tokens/s | SmolLM2, 512 | SmolLM2, 2048 | Llama-3.2-1B, 2048 |
|---|---|---|---|
| `f32`, the old default | 4299 | 1539 | 1348 |
| `f16`, the new default | 10744 | 8940 | 4997 |
| `int8` | 10703 | 8858 | 4976 |
| contiguous cache, for comparison | | | 5202 |

n = 3 for SmolLM2 and 2 for Llama. Writing is still slower with blocks: 109 against 151 tokens/s for Llama-3.2-1B.

On this machine's CPU (x86, SmolLM2, 512 tokens, n = 4, same tokens) the patch reads prompts 1.25x (1.07–1.28) as fast as before and writes 1.05x (0.97–1.35).

**Tests:** 162 passed, 4 failed. None of the four was a fault in the program:
- `simd_tiles_equal_the_definition_bit_for_bit` asked the x86 kernels for 6 rows at once, which only the Arm kernel can do and nothing outside the test asks for. The test now asks each
  kernel for what it offers, and the function checks its argument.
- `cuda_qwen_device_step_matches_the_ordinary_path` missed its bound (3.57e-4 against 1e-4) because the path it compared with rounds K/V to `f16`. It now uses `f32` K/V for `f32` weights. The bound is the same.
- `cuda_kquant_gemv_*` (2) had no Q4_K_M model file on this machine.

`planted.log`: with Qwen's biases and norms left out on purpose, the Qwen test fails at its second case: Qwen2's logits are 0.43 off instead of 0.012 (bound 0.03). The unchanged code failed too, but only at the later
case above, and this run never came to Qwen3, whose norms the fault also removes. The run in `final/` repeats both faults one at a time.

## `guesses/` (patch 46d5e31851faf786): guessing ahead on the GPU

`scripts/guess_bench.py` asks two servers of the same build, one with `--no-guess`, 12 questions of four kinds in 3 rounds, up to 128 tokens each.
Median of the ratios of writing speed (range), n = 9 per cell. **No answer changed in any run.**

| up to 4 rows (the default) | repeat a passage | edit code | chat | new text |
|---|---|---|---|---|
| SmolLM2-360M Q8_0 | 2.19x (1.95–2.25) | 2.11x (1.85–2.27) | 1.27x (0.98–1.32) | 0.99x (0.97–1.01) |
| Llama-3.2-1B Q8_0 | 2.44x (2.35–2.45) | 1.54x (1.31–1.73) | 1.11x (0.97–1.77) | 1.00x (0.99–1.00) |
| Llama-3.2-3B Q4_K_M | 1.80x (1.64–1.82) | 1.26x (1.17–1.73) | 0.98x (0.88–1.06) | 1.00x (1.00–1.01) |
| Qwen3-0.6B Q8_0 | 1.11x (1.09–1.16) | 0.99x (0.97–1.00) | 1.08x (0.97–1.27) | 1.00x (1.00–1.01) |

| up to 8 rows (`MININFER_CUDA_GUESS_ROWS=8`) | repeat a passage | edit code | chat | new text |
|---|---|---|---|---|
| SmolLM2-360M Q8_0 | 2.71x (2.32–2.80) | 2.35x (2.07–2.59) | 1.01x (0.96–1.37) | 0.99x (0.95–1.05) |
| Llama-3.2-1B Q8_0 | 3.00x (2.86–3.19) | 1.65x (1.28–1.86) | 1.08x (0.98–2.47) | 1.00x (0.99–1.00) |
| Llama-3.2-3B Q4_K_M | 1.94x (1.72–1.97) | 1.24x (1.15–1.94) | 0.90x (0.73–1.06) | 1.00x (0.98–1.01) |
| Qwen3-0.6B Q8_0 | 1.06x (1.05–1.14) | 0.98x (0.93–0.99) | 1.00x (0.97–1.22) | 1.01x (0.97–1.03) |

Four rows stay the default: eight gain more when Llama models repeat a passage, but less with Qwen3, and in chat with the 3B model they cost 10% in the median and 27% in the worst pair. With four rows the worst pair is 0.88x
(3B, chat).
Three questions per kind are few, and they were written for this test, so read these as examples and not as an average of real use.

**Tests:** `tests_default.log` 172 passed, 0 failed. `tests_cuda_f32.log` (all weights expanded to `f32`) 27 passed, **1 failed**: `cuda_kvcachex_batched_decode_matches_per_sequence` with `f16` K/V,
up to 4.49e-3 against its bound of 1e-3 (it stops at the first sequence, 2.96e-3). That miss is known ([platform-support](../../../docs/platform-support.md)); the bound was not changed.

**Planted faults**, each caught: another order of rounding in the products over several rows (`planted_rows.log`), and guesses that are accepted without a check (`planted_guesses.log`).

## `final/` (patch f51504d717e772cf): the tests on the final code

No speeds were measured again. What changed on the GPU's path after `guesses/`: if a guessing step fails, the rest of the answer is written with plain steps; guesses are cut to the number that was asked for and to
tokens that exist; all ways to the output head use one function, which does the same work on a GPU as before; and a step is added to the cache after its logits and not before them.

- `tests_default.log`: 177 passed, 0 failed.
- `tests_cuda_f32.log`: 27 passed, **1 failed**, the known miss described above. The bound was not changed.
- `step_fails.log`: every guessing step was made to fail on purpose. The program went on with plain steps, and the test passed.
- `planted_no_bias.log`, `planted_no_norm.log`: Qwen's biases or norms left out in the GPU path only. Each is caught: the logits are off by 0.43 for Qwen2 without biases and for Qwen3 without norms.
