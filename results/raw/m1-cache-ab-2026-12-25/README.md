# Decoding from KVCacheX blocks against the contiguous cache, in the real program (Apple M1, 2026-12-25)

SmolLM2-360M Q8_0, `f16` K/V, 4 threads, 200 generated tokens per run, the arms take turns in one process. MiniInfer 0f50e97 with the server and Qwen work that was then uncommitted.

```
mininfer bench --scenario cache-ab --model M --tokenizer T --prompt-tokens N --gen-tokens 200 --runs R --warmup 1 --kv-dtype f16 --threads 4 --max-ctx C --out X.json
```

Median of the paired ratios blocks / contiguous, with the range:

| file | tokens | rounds | prefill | decode |
|---|---|---|---|---|
| `512_a.json` | 512 | 5 | 0.91 (0.90-1.09) | 0.98 (0.92-1.05) |
| `512_b.json` | 512 | 7 | 0.99 (0.92-1.08) | 1.02 (0.94-1.23) |
| `2048.json` | 2048 | 5 | 0.96 (0.43-1.66) | 0.88 (0.40-0.96) |

**Noisy:** other programs used the machine at the same time. Read the ranges. **Repeated on an idle machine on 26 December**, with newer attention code: decode 0.941 at 512 tokens and 0.872 at 2048
(`../m1-clean-base-2026-12-26/`). Use those.

## This replaces 0.79x-0.89x and 0.69x

Those came from `examples/exact_bench.rs`. A second small example program written for this check gave 0.69 again (`example_program_2048.csv`, 16 rounds, 0.57-0.89) within minutes
of the runs above. With extra timers, whose output was not kept, finding the blocks took about 2 ms per token
in the second one; in the real program it takes 0.09 ms (`2048.json`). **We do not know why** the
same code is slower there. The other numbers from `exact_bench` that involve KVCacheX blocks may be too low for the same reason; those of the contiguous cache do not use that code.

## Tried and dropped

- Reading all heads of a position together instead of one head after another: no gain (`block_order_ab_rejected.txt`; the machine slowed down from heat during that run).
- Prefetching the rows of the next blocks: 1.04x in the example program (`example_program_2048.csv`, 0.98-1.18). Not worth unsafe code.
