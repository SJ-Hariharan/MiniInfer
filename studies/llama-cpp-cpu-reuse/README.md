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

@@MAIN@@

## Each cause, and what avoiding it costs

@@CAUSES@@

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

- **If you chat with a model or run an app on it:** both answers are correct to rounding. We did not find or look for a quality loss.
- **If you want repeatable answers and can give up the cache:** `--no-cache-prompt` recomputes every prompt. In our tests, the same cold run gave the same bits each time.
- **If you sample at a normal temperature without a fixed seed:** your answers vary anyway.

It matters if you compare a cached run with an uncached one bit by bit: in tests, when you debug, or when you check a draft against the model.

## Limits

- One llama.cpp commit (06a0bf6), its CPU backend, built with the flags in the first line of each result file. No GPU.
- @@MODELS@@
- "0 differ" means that we found no difference on the paths we ran. It is tested, not proven.
- The attention path in the tables is derived from the shapes of each call with the rule in the source. The patched build, which switches one path off at a time, checks that rule.

## Credits

[#31504](https://github.com/ggml-org/llama.cpp/pull/31504) names the x86 matmul causes, [#32081](https://github.com/ggml-org/llama.cpp/pull/32081) adds a `--batch-invariant` switch for CUDA and
Metal, and [#25618](https://github.com/ggml-org/llama.cpp/issues/25618) collects the reports. [CacheCheck](https://arxiv.org/abs/2609.04748) measured the effect on NVIDIA GPUs.

## Predictions and what happened

[PREDICTIONS.md](PREDICTIONS.md) was committed before the runs. @@OUTCOMES@@
