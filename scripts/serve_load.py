#!/usr/bin/env python3
"""Load test for `mininfer serve`: the same chat requests one after another, then all at once.

    python3 scripts/serve_load.py http://127.0.0.1:8080 [requests] [max_tokens]

Every request asks about the same text, so the prompts share a long beginning. Prints one JSON line per phase. Exits with an error
if a request gets another answer at once than it got alone (greedy).
"""
import concurrent.futures as cf
import json
import statistics
import sys
import time
import urllib.request

URL = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
MAX = int(sys.argv[3]) if len(sys.argv) > 3 else 64
TEXT = " ".join(
    f"Shelf {i} of the library holds {7 * i % 90 + 10} books about {t}."
    for i, t in enumerate(["rivers", "clocks", "bread", "birds", "maps", "glass", "tides", "bridges"] * 3, 1)
)


def ask(i):
    q = f"{TEXT}\n\nWhat does shelf {i + 1} hold? Explain in a few sentences."
    body = {"messages": [{"role": "user", "content": q}], "max_tokens": MAX, "stream": True,
            "stream_options": {"include_usage": True}}
    r = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, first, text, usage = time.time(), None, "", None
    with urllib.request.urlopen(r, timeout=900) as s:
        for line in s:
            if not line.startswith(b"data: {"):
                continue
            e = json.loads(line[6:])
            if "error" in e:
                sys.exit(f"request {i}: {e}")
            usage = e.get("usage") or usage
            for c in e["choices"]:
                if c["delta"].get("content"):
                    first = first or time.time() - t0
                    text += c["delta"]["content"]
    return text, usage["completion_tokens"], first or time.time() - t0, time.time() - t0


def phase(name, workers):
    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(ask, range(N)))
    wall = time.time() - t0
    print(json.dumps({
        "phase": name, "requests": N, "tokens": sum(o[1] for o in out), "seconds": round(wall, 2),
        "tokens_per_s": round(sum(o[1] for o in out) / wall, 1),
        "first_text_s_median": round(statistics.median(o[2] for o in out), 2),
        "first_text_s_max": round(max(o[2] for o in out), 2),
        "done_s_median": round(statistics.median(o[3] for o in out), 2),
    }), flush=True)
    return [o[0] for o in out]


ask(0)  # the shared beginning is in the cache for both phases
alone = phase("one after another", 1)
together = phase("all at once", N)
changed = sum(a != b for a, b in zip(alone, together))
print(json.dumps({"answers_changed": changed, "of": N}))
sys.exit(changed > 0)
