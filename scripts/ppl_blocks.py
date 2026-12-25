#!/usr/bin/env python3
"""Compare `mininfer perplexity --out a.json` with the output of llama-perplexity, block by block.

    python3 scripts/ppl_blocks.py mininfer.json llama-perplexity.txt

Prints the difference of the totals and the mean paired difference of the blocks (in nats per token) with its standard error.
"""
import json
import math
import re
import statistics as st
import sys


def blocks(running):
    total = [math.log(x) * i for i, x in enumerate(running, 1)]
    return [b - a for a, b in zip([0] + total, total)]


a = json.load(open(sys.argv[1]))["report"]["running_ppl"]
b = [float(x) for x in re.findall(r"\[\d+\]([\d.]+),", open(sys.argv[2]).read())]
if len(a) != len(b):
    sys.exit(f"{len(a)} blocks against {len(b)}")
d = [x - y for x, y in zip(blocks(a), blocks(b))]
print(f"blocks {len(d)}  MiniInfer {a[-1]:.4f}  llama.cpp {b[-1]:.4f}  difference {100 * (a[-1] / b[-1] - 1):+.3f} %  "
      f"per token {st.mean(d):+.5f}" + (f" +/- {st.stdev(d) / len(d) ** 0.5:.5f}" if len(d) > 1 else ""))
