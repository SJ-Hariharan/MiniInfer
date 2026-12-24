# Why a cached prompt can change llama.cpp's answer on a CPU

On a CPU, llama.cpp 06a0bf6 gives a token other logits depending on how the tokens before it were processed. This study finds which code does it, when that code runs, and what
avoiding it costs. That caches change answers is known ([CacheCheck](https://arxiv.org/abs/2609.04748), measured on NVIDIA GPUs); the CPU causes for attention are what we add.

## The cause

Attention adds up one weighted value for every earlier token. Floating-point addition rounds after each step, so the same numbers added in another order can give another
last bit. llama.cpp's CPU backend has three orders, and picks one by the shape of the call:

```
tokens in the micro-batch     path         how the sum over earlier tokens is made
64 or more                    tiled        in tiles, many tokens at once
2 to 63                       row by row   one token at a time, position 0, 1, 2, ... in order
1, and all of these:          split        each thread adds its own part of the positions,
  f16 or f32 K/V                           then the parts are added together:
  no kv_rows
  more than 256 cached tokens              [thread 0]   [thread 1]   [thread 2]   [thread 3]
  2 or more threads                              \____________\___+___/____________/
1, otherwise                  row by row
```

The choice is made in `ggml_compute_forward_flash_attn_ext_f16` ([split](https://github.com/ggml-org/llama.cpp/blob/06a0bf6714f1b4192af5a0e7e777dbedd699f95b/ggml/src/ggml-cpu/ops.cpp#L9628),
[tiled](https://github.com/ggml-org/llama.cpp/blob/06a0bf6714f1b4192af5a0e7e777dbedd699f95b/ggml/src/ggml-cpu/ops.cpp#L9689-L9694)). A cold prompt takes one path and a cache hit another:

- **Prefix cached, a few new tokens:** they run row by row. In a cold run the same tokens are part of a large batch and run tiled.
- **A generated answer is reused in the next turn:** it was computed one token at a time, by the row or the split path. A cold run computes it tiled.

`kv_rows` is a list of the cells of each sequence. It exists only with a unified cache. `llama-server` turns that on when you do not pass `-np`; with `-np 1`, and in `llama-bench`,
it is off. So `-np 1` adds the split path.

One such step often leaves the output unchanged, because Q8_0 layers round their input to 8 bits and can swallow a tiny difference. Once a stored K/V value differs, every later token differs.

## What we measured

Positions whose logits differ from a cold run, SmolLM2-360M Q8_0 on an Apple M1, 600 tokens, 4 threads, `f16` K/V. In brackets: how often the most likely token changed.
([data](../../results/raw/llama-cpp-reuse-2026-12-24/m1_smollm2_q8.jsonl))

| llama-server flags | prefix cached, 20 new tokens | whole prompt cached | generated turn reused | one token at a time |
|---|---|---|---|---|
| none (default) | **198 of 200** (3) | **353 of 599** (12) | **240 of 240** (7) | **597 of 600** (25) |
| `-np 1` | **198 of 200** (3) | **360 of 599** (13) | **240 of 240** (8) | **597 of 600** (25) |
| `-np 1 -ub 60` | 0 | **155 of 599** (3) | **238 of 240** (8) | **344 of 600** (11) |
| `-np 1 -ub 60 -t 1` | 0 | 0 | 0 | 0 |
| `-np 1 -ub 60 -ctk q8_0 -ctv q8_0` | 0 | 0 | 0 | 0 |
| `-ub 60 -kvu` | 0 | 0 | 0 | 0 |

A cached prefix with a long new part (240 tokens) never differed: both runs use the tiled path. With `-np 1 -ub 60`, the first difference is at position 256, the 257th token.

**Switching the paths off** in a patched build gives the same picture from the other side ([data](../../results/raw/llama-cpp-reuse-2026-12-24/m1_smollm2_q8_more.jsonl)): without the tiled path, all counts equal
those of `-np 1 -ub 60`; without the split path, those of the default; without both, every count is 0.

**Other CPUs, same model:** Neoverse V3 and N2, Xeon 6975P-C and 6973P-C, and EPYC 9V45 and 9V74 show the same pattern with slightly different counts. `-ub 60 -kvu` gave 0 differences on each of
them where we ran it ([data](../../results/raw/llama-cpp-reuse-2026-12-24/hosted/README.md)). On the x86 machines the first difference of the split path was at position 257 or 258: the first split step ran, but rounding hid it.

## Each cause, and what avoiding it costs

Each cause was switched off on its own, by a flag or in the patched build.

| cause | when it runs | seen on | how to avoid it |
|---|---|---|---|
| tiled attention | 64 or more tokens in a micro-batch, flash attention | every CPU, both models | `-ub 60` (or any value below 64) |
| attention split across threads | 1 token, more than 256 cached, `f16` or `f32` K/V, no `kv_rows`, 2 or more threads | every CPU, both models | `-kvu`, or do not pass `-np` |
| repacked weights | Q4_K_M: groups of 4 tokens use another kernel | M1, Neoverse, EPYC | `--repack 0` |
| two-row product | Arm with `i8mm`, weights not repacked, an even number of tokens | Neoverse V3, N2 | no flag; we patched it out |
| `llamafile_sgemm` | weights not repacked, Q8_0, 2 or more tokens | M1 | keep repacking on |
| tiled K-quant product (named in #31504) | x86, Q4_K_M, weights not repacked | Xeon, EPYC | `GGML_CPU_TILED_MM=0` |

`kv_rows` itself changes no bits; it only turns the split off. Row by row is the order that the other two are compared with.

So the flags without a difference in our tests depend on the machine:

| | Q8_0 (SmolLM2-360M; also Llama-3.2-1B on the M1) | Q4_K_M (Llama-3.2-3B) |
|---|---|---|
| Apple M1 | `-ub 60 -kvu` | `-ub 60 -kvu --repack 0` |
| Arm Neoverse V3, N2 | `-ub 60 -kvu` | only `-ub 1 -kvu` |
| Intel Xeon 6975P-C | `-ub 60 -kvu` | `-ub 60 -kvu` |
| AMD EPYC 9V74 | `-ub 60 -kvu` (run on a 9V45) | `-ub 60 -kvu --repack 0` with `GGML_CPU_TILED_MM=0` |

`-fa off` is not a substitute. It was clean for one conversation with Q8_0 on the M1 and the Neoverse, but on x86 it changed 538 of 600 positions one token at a time, and on every CPU we
tried it changed copied prefixes, reused cells and batches.

**Speed** relative to the default server (above 1x is faster; [data](../../results/raw/llama-cpp-reuse-2026-12-24/)):

| machine, model, prompt tokens | `-ub 60 -kvu`: reading / decoding | `-ub 60 -kvu --repack 0` | `-ub 1 -kvu` |
|---|---|---|---|
| Xeon 6975P-C, SmolLM2 Q8_0, 1024 | 0.48x / 0.96x | 0.26x / 0.80x | 0.10x / 0.98x |
| Xeon 6975P-C, Llama-3.2-3B Q4_K_M, 512 | 0.77x / 1.00x | 0.59x / 1.06x | 0.10x / 1.01x |
| EPYC 9V74, Llama-3.2-3B Q4_K_M, 512 | 0.86x / 1.02x | 1.33x / 1.00x | 0.32x / 1.01x |
| Neoverse V3, SmolLM2 Q8_0, 1024 | 1.26x / 1.01x (*) | 0.90x / 0.90x | 0.58x / 1.03x |
| Neoverse V3, Llama-3.2-3B Q4_K_M, 512 | 1.10x / 0.99x (*) | 0.72x / 0.73x | 0.60x / 0.95x |
| M1, SmolLM2 Q8_0, 1024 (**) | 0.50x / 1.01x | not usable | not usable |

Medians of 3 to 5 paired rounds; the ranges are in the output of `run.py table`. Small batches cost up to half of the prompt speed or more, and hardly change decoding. Avoiding only the split path costs
nothing we could measure: the default server decodes 0.99x to 1.10x as fast as `-np 1`. `GGML_CPU_TILED_MM=0` was not timed.

(**) The M1 slowed down during the run: over 5 rounds the first ratio ranged from 0.42x to 0.72x and the second from 0.69x to 1.28x. A steadier run with `-ub 60` read 512-token prompts at 590 tokens per
second against 926 ([data](../../results/raw/m1-exact-2026-12-22/compare2/README.md)). An earlier run with every setting was not usable at all (`m1_smollm2_q8_speed_warm.jsonl`).

(*) Do not read this as "small batches are faster on Arm". The native build of llama.cpp (with SVE) is slow on this CPU; a build without SVE read the same prompts 2.1x to 3.6x as fast
([data](../../results/raw/llama-cpp-reuse-2026-12-24/hosted/README.md)), and we did not test `-ub 60` with that build.

## Reproduce it

You need git, cmake, Python 3 and a C++ compiler. The build takes a few minutes, the main table less than 10.

```bash
./scripts/fetch_model.sh
python3 studies/llama-cpp-cpu-reuse/run.py build
python3 studies/llama-cpp-cpu-reuse/run.py main --model models/smollm2-360m-instruct-q8_0.gguf --out main.jsonl
python3 studies/llama-cpp-cpu-reuse/run.py table main.jsonl
```

`probe.cpp` uses only llama.cpp's public C API. It first runs the text twice cold and stops if those two runs differ. It then compares the logits and the last hidden state of every position, byte for byte.

## Who should not care

- **If you chat with a model or run an app on it:** both answers are correct to rounding. We did not measure quality.
- **If you want repeatable answers and can give up the cache:** `--no-cache-prompt` recomputes every prompt. In our tests, the same cold run gave the same bits each time.
- **If you sample at a normal temperature without a fixed seed:** your answers vary anyway.

It matters if you compare a cached run with an uncached one bit by bit: in tests, when you debug, or when you check a draft against the model.

## Limits

- One llama.cpp commit (06a0bf6), its CPU backend, built with the flags in the first line of each result file. No GPU.
- SmolLM2-360M Q8_0 everywhere, Llama-3.2-3B Q4_K_M almost everywhere (300 tokens), Llama-3.2-1B Q8_0 on the M1 only. One English text. No mixture-of-experts model.
- "0 differ" means that we found no difference on the paths we ran. It is tested, not proven.
- The attention path in the tables is derived from the shapes of each call with the rule in the source. The patched build, which switches one path off at a time, checks that rule.

## Credits

[#31504](https://github.com/ggml-org/llama.cpp/pull/31504) names the x86 matmul causes, [#32081](https://github.com/ggml-org/llama.cpp/pull/32081) adds a `--batch-invariant` switch for CUDA and
Metal, and [#25618](https://github.com/ggml-org/llama.cpp/issues/25618) collects the reports. [CacheCheck](https://arxiv.org/abs/2609.04748) measured the effect on NVIDIA GPUs.

## Predictions and what happened

[PREDICTIONS.md](PREDICTIONS.md) was committed before the runs. Of 33 predictions, these did not hold:

- **P4:** the first difference should be at position 256 exactly. True on the M1 with SmolLM2 and on the Neoverse; 257 or 258 on x86, and 258 on the M1 with Llama-3.2-1B, where rounding hid the first ones.
- **P10:** a full hit should always differ. It differs at some lengths and not at others.
- **P12** on Intel: Q4_K_M with `-ub 60 -kvu` was clean there. It was made for the M1, where it held.
- **P18:** `-fa off` should differ on the M1. It did not for one conversation.
- **P28** on the Neoverse: turning `llamafile_sgemm` off was not enough. That led to the two-row product (P32 and P33, which held).
