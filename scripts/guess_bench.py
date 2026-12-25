#!/usr/bin/env python3
"""What guessing tokens ahead does to speed and to answers, for any two servers with the OpenAI chat API.

    python3 scripts/guess_bench.py http://127.0.0.1:8091 http://127.0.0.1:8092 [rounds] [max_tokens] > out.jsonl

The first server guesses, the second one does not. Both get the same greedy requests, in turn; who goes first alternates. Four kinds
of work, fixed before the first measurement: `quote` repeats a passage, `edit` rewrites a function with one change, `chat` asks about
a text, `free` writes something new. Each prompt is sent once before the rounds, so that both servers have it in their cache.
Prints one line per request, then per kind the median of the paired ratios of the writing speed (tokens after the first one per
second), and how many answers were not the same.
"""
import json
import statistics
import sys
import time
import urllib.request

URLS = sys.argv[1:3]
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
MAX = int(sys.argv[4]) if len(sys.argv) > 4 else 128

PASSAGES = [
    "The town library of Marrow Hill opened in 1908 in a former wool mill beside the river. Its first librarian, Edith Crane, "
    "kept the mill's loading hoist and used it to lift crates of books to the upper floor. In 1931 a flood reached the third step "
    "of the main staircase, and a brass line still marks the height of the water.",
    "Sourdough bread rises because wild yeast and bacteria live together in the starter. The yeast makes the gas that lifts the "
    "dough, while the bacteria make the acids that give the bread its taste and keep it fresh for longer. A cold night in the "
    "refrigerator slows the yeast more than the bacteria, so the loaf becomes more sour.",
    "The ferry leaves the north pier at 7:10, 9:40 and 13:25 on weekdays, and only at 9:40 on Sundays. Bicycles travel free, but "
    "there is room for no more than twelve of them. If the wind is stronger than force seven, the crossing is cancelled and a bus "
    "drives around the bay instead, which takes about fifty minutes.",
]
CODE = [
    ("def total_price(items, tax):\n    total = 0\n    for item in items:\n        price = item['price'] * item['count']\n"
     "        if item.get('discount'):\n            price = price * (1 - item['discount'])\n        total += price\n"
     "    return round(total * (1 + tax), 2)", "Rename the function to order_total."),
    ("def read_scores(path):\n    scores = {}\n    with open(path) as f:\n        for line in f:\n            line = line.strip()\n"
     "            if not line or line.startswith('#'):\n                continue\n            name, value = line.split(',')\n"
     "            scores[name] = float(value)\n    return scores", "Use ';' instead of ',' as the separator."),
    ("def longest_word(text):\n    best = ''\n    for word in text.split():\n        word = word.strip('.,!?')\n"
     "        if len(word) > len(best):\n            best = word\n    return best", "Rename the variable best to longest."),
]
PROMPTS = (
    [("quote", f"Repeat this passage word for word:\n\n{p}") for p in PASSAGES]
    + [("edit", f"{c}\n\n{change} Answer with the whole function.") for c, change in CODE]
    + [("chat", f"{p}\n\n{q}") for p, q in zip(PASSAGES, [
        "Who was Edith Crane, and what did she do?", "Explain in your own words why the bread becomes more sour.",
        "I want to cross on a Sunday with my bicycle. What do I need to know?"])]
    + [("free", p) for p in [
        "Write a short story about a lighthouse keeper who finds a letter.", "Explain why the sky is blue to a child.",
        "Give me some advice for my first week in a new job."]]
)


def ask(url, prompt):
    body = {"model": "m", "messages": [{"role": "user", "content": prompt}], "max_tokens": MAX, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    r = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    first, text, usage = None, "", None
    with urllib.request.urlopen(r, timeout=900) as s:
        for line in s:
            if line.startswith(b"data: {"):
                e = json.loads(line[6:])
                usage = e.get("usage") or usage
                for c in e["choices"]:
                    if c["delta"].get("content"):
                        first = first or time.perf_counter()
                        text += c["delta"]["content"]
    end = time.perf_counter()
    n = usage["completion_tokens"]
    return {"tokens": n, "tokens_per_s": round((n - 1) / (end - (first or end)), 1) if n > 1 else 0, "text": text}


ratios, changed, speeds = {}, {}, {}
for prompt in PROMPTS:
    for u in URLS:
        ask(u, prompt[1])
for r in range(ROUNDS):
    for i, (kind, prompt) in enumerate(PROMPTS):
        out = [None, None]
        for k in ([0, 1] if (r + i) % 2 == 0 else [1, 0]):
            out[k] = ask(URLS[k], prompt)
        print(json.dumps({"round": r, "kind": kind, "prompt": i, "guessing": out[0], "plain": out[1]}), flush=True)
        if out[0]["tokens"] > 8 and out[1]["tokens"] > 8:
            ratios.setdefault(kind, []).append(out[0]["tokens_per_s"] / out[1]["tokens_per_s"])
            for k in (0, 1):
                speeds.setdefault((kind, k), []).append(out[k]["tokens_per_s"])
        changed.setdefault(kind, {}).setdefault(i, False)
        changed[kind][i] |= out[0]["text"] != out[1]["text"]
for kind, x in ratios.items():
    print(json.dumps({"kind": kind, "ratio_median": round(statistics.median(x), 2), "ratio_min": round(min(x), 2),
                      "ratio_max": round(max(x), 2), "n": len(x), "guessing_tokens_per_s": statistics.median(speeds[kind, 0]),
                      "plain_tokens_per_s": statistics.median(speeds[kind, 1]),
                      "answers_changed": sum(changed[kind].values()), "of": len(changed[kind])}))
