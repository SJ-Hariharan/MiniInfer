#!/usr/bin/env python3
"""Per-token CUDA decode breakdown from an Nsight Systems capture (step B of the 2026-12-08 plan).

Separates MiniInfer's CUDA decode time into GPU kernel time and everything else (launch overhead,
host work, synchronisation gaps), per generated token, from the GPU's own timestamps. A CPU timer
around an asynchronous launch is NOT kernel time; this reads the CUPTI kernel trace instead.

Capture (Windows PowerShell or Linux; same model/GGUF/KV dtype/context as the llama.cpp run):
  nsys profile --trace=cuda,osrt --sample=none --cuda-memory-usage=false -o mi_decode \\
    target/cuda/release/mininfer bench --backend cuda --model models/smollm2-360m-instruct-q8_0.gguf \\
    --scenario single --prompt-tokens 512 --gen-tokens 64 --runs 3 --warmup 1 --kv-dtype f16
  nsys export --type sqlite -o mi_decode.sqlite mi_decode.nsys-rep
  python3 scripts/eng/nsys_decode_breakdown.py mi_decode.sqlite --gen-tokens 64 --runs 4 > breakdown.txt

Method: the decode phase of each request is found as the longest run of kernels whose
inter-kernel gaps stay below --gap-ms (prefill and between-request idle break runs); the
report gives, over all decode steps found: kernels per token, GPU busy time per token (union of
kernel intervals), wall time per token (first kernel start to last kernel end / tokens), the
idle fraction, and the top kernels by total time with their launch counts. For llama.cpp, run
the same on its capture (llama-bench or llama-cli) to compare kernels per token and busy time.
"""
import argparse
import sqlite3
import sys
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    ap.add_argument("--gen-tokens", type=int, required=True, help="decode tokens per request")
    ap.add_argument("--runs", type=int, required=True, help="requests captured (warm-up included)")
    ap.add_argument("--gap-ms", type=float, default=5.0, help="idle gap that ends a decode run")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    db = sqlite3.connect(a.sqlite)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    rows = db.execute(
        "SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
    ).fetchall()
    if not rows:
        print("no kernels in the capture", file=sys.stderr)
        return 2
    gap = a.gap_ms * 1e6
    runs, cur = [], [rows[0]]
    for r in rows[1:]:
        if r[0] - cur[-1][1] > gap:
            runs.append(cur)
            cur = []
        cur.append(r)
    runs.append(cur)
    # The decode phase of a request is a long run; prefill runs are shorter in kernels per token.
    runs.sort(key=len, reverse=True)
    decode = sorted(runs[: a.runs], key=lambda r: r[0][0])
    per_kernel = defaultdict(lambda: [0, 0])
    tot_k = tot_busy = tot_wall = 0
    for run in decode:
        busy, s0, e0 = 0, run[0][0], run[0][1]
        for s, e, n in run:
            per_kernel[names.get(n, str(n))][0] += 1
            per_kernel[names.get(n, str(n))][1] += e - s
            if s > e0:
                busy += e0 - s0
                s0, e0 = s, e
            else:
                e0 = max(e0, e)
        busy += e0 - s0
        tot_k += len(run)
        tot_busy += busy
        tot_wall += run[-1][1] - run[0][0]
    toks = a.gen_tokens * len(decode)
    print(f"decode runs found: {len(decode)} (of {len(runs)} kernel runs); tokens {toks}")
    print(f"kernels per token:        {tot_k / toks:.1f}")
    print(f"GPU busy per token:       {tot_busy / toks / 1e6:.3f} ms")
    print(f"wall per token (GPU span):{tot_wall / toks / 1e6:.3f} ms  -> {1e9 * toks / tot_wall:.1f} tok/s")
    print(f"idle fraction of span:    {1 - tot_busy / tot_wall:.3f}")
    print(f"mean busy per kernel:     {tot_busy / tot_k / 1e3:.2f} us")
    print("\ntop kernels by GPU time (decode runs):")
    print(f"{'launches/token':>15} {'us/token':>10}  kernel")
    for name, (n, t) in sorted(per_kernel.items(), key=lambda kv: -kv[1][1])[: a.top]:
        print(f"{n / toks:>15.1f} {t / toks / 1e3:>10.1f}  {name[:90]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
