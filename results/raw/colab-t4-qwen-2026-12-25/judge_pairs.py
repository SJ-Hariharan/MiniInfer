#!/usr/bin/env python3
"""Counts warm answers that differ from cold ones in a record of llm-cachecheck, whatever the tool itself concluded.

    python3 judge_pairs.py run2/judge_parallel4.json
"""
import json
import sys

same = [0, 0]
cached = []
for p in json.load(open(sys.argv[1]))["probes"]:
    cold = {r["content"] for r in p["recompute_path"]}
    assert all(r["cached_tokens"] == 0 for r in p["recompute_path"]) and len(cold) == 1, p["probe_id"]
    warm = p["cache_path"][1]
    same[warm["content"] in cold] += 1
    cached.append((warm["cached_tokens"], warm["prompt_tokens"]))
share = sorted(c / n for c, n in cached)
print(f"{sum(same)} questions: {same[0]} warm answers differ from the cold one; from the cache came {min(cached)[0]} to {max(cached)[0]} tokens, "
      f"{100 * share[0]:.0f}% to {100 * share[-1]:.0f}% of the prompt")
