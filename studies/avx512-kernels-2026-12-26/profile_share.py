#!/usr/bin/env python3
"""Share of samples per part of the program, from `perf script -F time,ip,sym` on stdin; only the second half of the recording, when loading is over."""
import collections
import re
import sys

rows = []
for line in sys.stdin:
    m = re.match(r"\s*([\d.]+):\s*[0-9a-f]+\s+(.*)", line)
    if m:
        rows.append((float(m[1]), re.sub(r"\+0x[0-9a-f]+$", "", m[2].strip()) or "[unknown]"))
if not rows:
    sys.exit("no samples")
middle = (rows[0][0] + rows[-1][0]) / 2
count = collections.Counter(sym for t, sym in rows if t >= middle)
total = sum(count.values())


def share(part):
    return sum(n for sym, n in count.items() if part in sym) / total


print(f"attention {share('exact_attention'):.1%}, weight products {share('packed'):.1%}, of {total} samples")
for sym, n in count.most_common(40):
    print(f"{n / total:7.2%}  {sym}")
