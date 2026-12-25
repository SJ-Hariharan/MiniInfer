# Qwen on x86 and CUDA, the server under load, and the test suite (Colab, Tesla T4, 2026-12-25)

Intel Xeon 2.00 GHz (8 virtual cores), Tesla T4, driver 580.82.07. MiniInfer 0f50e97 with work that was then uncommitted; llama.cpp 06a0bf6 on the CPU.

- `run2/`: patch `f27ca18b…` (`run2/mi2.patch.xz`), all commands in `run2/cloud2.sh`, all outcomes in `run2/summary.txt`.

Every number down to "Run 3" is from that patch.

## Perplexity against llama.cpp: one of four missed on the short text

Limit 0.15%, fixed before. `f16` K/V. The tables with the M1 are in [`../m1-qwen-2026-12-25/`](../m1-qwen-2026-12-25/README.md).

| model | context | MiniInfer, CPU | MiniInfer, CUDA | llama.cpp, CPU | CPU difference | CUDA difference |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 512 | 50.9370 | 50.9672 | 50.9806 | -0.09% | -0.03% |
| Qwen2.5-0.5B | 2048 | 42.6382 | 42.5968 | 42.6266 | +0.03% | -0.07% |
| Qwen3-0.6B | 512 | 58.2462 | 58.3386 | 58.4066 | **-0.27%, missed** | -0.12% |
| Qwen3-0.6B | 2048 | 47.2862 | 47.2976 | 47.2358 | +0.11% | +0.13% |

The miss is on the good side, and still a miss. We do not know the reason. On the long text (24 blocks of 2048 tokens) both are within the limit:

| model | MiniInfer, CPU | llama.cpp, CPU | difference | per token, in nats |
|---|---|---|---|---|
| Qwen2.5-0.5B | 3.8986 | 3.9018 | -0.083% | -0.00083 +/- 0.00028 |
| Qwen3-0.6B | 4.0992 | 4.0990 | +0.006% | +0.00006 +/- 0.00026 |

`mininfer verify-reuse` found no difference for either model with either cache (`*_verify_*.txt`, 15 ways each).

## The server under load (`load_*.json`)

`scripts/serve_load.py`: 8 requests with a shared beginning, SmolLM2-360M, up to 64 tokens each, first one after another, then all at once. CPU: 4 threads, KVCacheX, `f16`, two runs.

| | `--parallel` | time for all 8 | longest wait for the first text | answers changed by the company |
|---|---|---|---|---|
| CPU | 1 | 2.56 / 2.53 s | 2.27 / 2.24 s | 0 of 8 |
| CPU | 4 | 1.75 / 1.73 s | 1.14 / 1.09 s | 0 of 8 |
| CPU | 8 | 1.47 / 1.55 s | 0.38 / 0.43 s | 0 of 8 |
| CUDA | 1 | 0.62 s | 0.54 s | 0 of 8 |
| CUDA | 8 | 0.40 s | 0.09 s | **1 of 8** |

Results on CUDA depend on the other requests, as documented.

## An outside tool with other requests running: inconclusive, and what its raw data say

llm-cachecheck 0.12.0 asked `--parallel 4` its 100 conversations while other requests ran without a break. **Its own verdict is "inconclusive"** for all 100 (`judge_parallel4.json`, exit
code 2). It fills the cache with requests that carry `cache_prompt: false`. With `--cache kvcachex`, MiniInfer keeps those apart from all others, so the first follow-up found 16 cached tokens.
Its second follow-up, the same question again, found nearly the whole prompt, which the tool does not count either.

Those pairs can be compared without the tool (`python3 judge_pairs.py run2/judge_parallel4.json`): **0 of 100 warm answers differ from the cold one**, with 90% to 99% of the prompt from the
cache. The 868 rounds of the other requests (`judge_background.jsonl`) had no changed answer either. This is our reading of its data, not its verdict.

## Tests: 3 failures in run 2, none a wrong result

- `cuda_kquant_gemv_matches_candle_qmatmul`, `cuda_kquant_gemv_decode_matches_candle`: they need a Q4_K_M file that the script had not fetched, and fail without one before they compare
  anything. `scripts/gpu_validation.py` had the same gap and now fetches it.
- `every_weight_format_is_exact`: the program that writes the test's model made a matrix that K-quants cannot store. Fixed before run 3.

## Run 3: newer code (`run3/`, patch `b25c8f16…`, commands in `run3/cloud3.sh`)

Newer than run 2, but older than the last fixes of that day (a rare sampling error in JSON answers, white space in Llama 3 prompts, clients that leave), which ran only on the M1.

- **Default tests: 147 of 147 passed**, with the Q4_K_M file in place, so the three failures of run 2 are gone. Tests with real models: 22 of 22. (`tests_kquant.log` shows both K-quant
  tests; `summary.txt` counts 0 there because their output shares a line with the result.)
- Tokenizer tests: 3 of 4. The fourth, for Llama 3.2, stopped because its model file had not been fetched on that machine. It passes on the M1.
- Guessing tokens ahead, 8 threads, 3 rounds, median of the paired ratios. The machine was very noisy (single pairs from 0.36x to 10x), so take these as rough. No answer changed.

| | MiniInfer, SmolLM2 | MiniInfer, Qwen2.5 | llama.cpp `ngram-simple`, SmolLM2 | llama.cpp `ngram-simple`, Qwen2.5 |
|---|---|---|---|---|
| quote | 2.59x | 1.48x | 1.51x | 0.79x |
| edit | 2.36x | 2.07x | 1.63x | 1.46x |
| chat | 1.36x | 1.05x | 1.03x | 1.11x |
| free | 1.00x | 0.98x | 1.02x | 1.00x |

## Run 4: the pushed code against `main` (`run4/`, commit `6abdf71` against `0f50e97`, commands in `run4/cloud4.sh`)

A new machine of the same kind. The rule for merging was fixed before the run: every test passes, plain speed on the GPU is not below `main` beyond the noise, and guessing still
makes repeated text faster without changing an answer. All three were met.

- **Tests: 182 passed, 0 failed**: 150 default tests with CUDA, 30 with real models (SmolLM2, Llama 3.2 1B, both Qwen tokenizers), 2 for K-quants. The five studies in `tests/quant_noise.rs` ran only on the M1.
- **Plain speed**, branch / `main`, median of 6 paired rounds in alternating order (`run4/compare.py`). Every pair wrote the same tokens.

| | prompt | reading | writing |
|---|---:|---|---|
| T4, SmolLM2 | 512 | 1.001 (0.994-1.005) | 0.999 (0.995-1.004) |
| T4, SmolLM2 | 2048 | 1.000 (0.993-1.008) | 1.001 (0.999-1.001) |
| T4, SmolLM2, KVCacheX blocks | 512 | 1.000 (0.996-1.019) | 1.001 (0.992-1.014) |
| T4, SmolLM2, KVCacheX blocks | 2048 | 1.000 (0.992-1.010) | 1.001 (0.993-1.014) |
| T4, Llama 3.2 1B | 512 | 1.003 (0.995-1.014) | 1.002 (0.999-1.007) |
| T4, Llama 3.2 1B | 2048 | 1.007 (0.997-1.018) | 1.001 (1.000-1.008) |
| Xeon, 8 threads, SmolLM2 | 512 | 0.982 (0.968-1.019) | 1.002 (0.717-1.052) |

- **Guessing ahead** on the Xeon, 8 threads, 5 rounds: quote 2.52x (SmolLM2) and 1.79x (Qwen2.5), edit 2.31x and 2.07x, chat 1.34x and 1.00x, free 0.98x and 1.01x. No answer changed.
  Single pairs ranged from 0.24x to 9x, so the machine was noisy again. Guessing does not run on the GPU.
