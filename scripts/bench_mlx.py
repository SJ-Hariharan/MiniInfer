"""MLX-LM comparison benchmark (equivalent weights, NOT the same file as the GGUF).

Measures prefill (prompt) and decode throughput for prompts of exact token lengths,
greedy decoding, with warm-up and repeated runs. Writes raw per-run numbers as JSON.

Usage: python bench_mlx.py <mlx_model_dir> <out.json> [prompt_tokens=128,512,1024] [gen=64] [runs=5]
"""
import json
import platform
import statistics
import sys
import time

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

TEXT = (
    "The central processing unit fetches instructions from memory, decodes them and executes them in order. "
    "Caches keep recently used data close to the core so that later accesses avoid the long trip to main memory. "
    "When the working set exceeds the cache, misses dominate and throughput falls. "
    "Engineers therefore measure locality, prefetching and memory bandwidth. "
)


def prompt_ids(tok, n, salt):
    ids = tok.encode(salt, add_special_tokens=False)
    body = tok.encode(TEXT, add_special_tokens=False)
    while len(ids) < n:
        ids += body
    return ids[:n]


def main():
    model_dir, out = sys.argv[1], sys.argv[2]
    lengths = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "128,512,1024").split(",")]
    gen = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    runs = int(sys.argv[5]) if len(sys.argv) > 5 else 5
    t0 = time.perf_counter()
    model, tok = load(model_dir)
    load_s = time.perf_counter() - t0
    sampler = make_sampler(temp=0.0)
    cases = []
    for n in lengths:
        rows = []
        for i in range(runs + 1):  # first run is warm-up
            ids = prompt_ids(tok, n, f"Run {i}. ")
            last = None
            t = time.perf_counter()
            first = None
            count = 0
            for r in stream_generate(model, tok, ids, max_tokens=gen, sampler=sampler):
                if first is None:
                    first = time.perf_counter() - t
                count += 1
                last = r
            if i == 0:
                continue
            rows.append({
                "prompt_tokens": last.prompt_tokens, "generated": last.generation_tokens,
                "ttft_ms": first * 1e3, "prompt_tps": last.prompt_tps, "generation_tps": last.generation_tps,
                "peak_memory_gb": last.peak_memory,
            })
        med = lambda k: statistics.median(r[k] for r in rows)
        cases.append({"prompt_tokens": n, "runs": rows, "median_prompt_tps": med("prompt_tps"),
                      "median_generation_tps": med("generation_tps"), "median_ttft_ms": med("ttft_ms")})
        print(f"mlx-lm  prompt {n:5d}  prefill {med('prompt_tps'):8.1f} t/s  decode {med('generation_tps'):7.2f} t/s"
              f"  ttft {med('ttft_ms'):8.1f} ms  peak {max(r['peak_memory_gb'] for r in rows):.3f} GB")
    import mlx_lm
    json.dump({"engine": "mlx-lm", "mlx_lm_version": mlx_lm.__version__, "mlx_version": mx.__version__,
               "device": str(mx.default_device()), "model_dir": model_dir, "load_s": load_s,
               "gen_tokens": gen, "sampling": "greedy (temp 0)", "python": platform.python_version(),
               "cases": cases}, open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
