"""Answers in JSON from real models: python3 json_check.py URL > out.jsonl"""
import json, sys, time, urllib.request
URL = sys.argv[1]
ASK = ["Describe a cat as JSON with the fields name, age and colors.", "Give me three cities with their countries as JSON.",
       "Extract the order as JSON: Anna bought 2 lamps for 39.90 euros each on 3 May.", "Is water wet? Answer in JSON with the fields answer and reason.",
       "Write a JSON object that describes a small library with two books.", "What is a KV cache?"]
def ask(q, fmt, temp, seed):
    b = {"messages": [{"role": "user", "content": q}], "max_tokens": 200, "temperature": temp, "seed": seed}
    if fmt: b["response_format"] = {"type": "json_object"}
    t = time.perf_counter()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode()), timeout=300))
    return r["choices"][0], r["usage"]["completion_tokens"] / (time.perf_counter() - t)
def ok(t):
    try: return isinstance(json.loads(t), dict)
    except ValueError: return False
n = {True: [0, 0, 0], False: [0, 0, 0]}
for i, q in enumerate(ASK):
    for temp in (0, 0.8):
        for fmt in (True, False):
            c, speed = ask(q, fmt, temp, 7 + i)
            text, end = c["message"]["content"], c["finish_reason"]
            n[fmt][0] += 1; n[fmt][1] += ok(text); n[fmt][2] += end == "length"
            print(json.dumps({"question": q, "json": fmt, "temperature": temp, "parses": ok(text), "finish": end, "tokens_per_s": round(speed, 1), "text": text}), flush=True)
            assert not fmt or ok(text) or end == "length", text
for fmt in n: print(json.dumps({"json": fmt, "answers": n[fmt][0], "parse": n[fmt][1], "cut": n[fmt][2]}))
