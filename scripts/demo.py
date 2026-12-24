#!/usr/bin/env python3
"""Does a cache hit change the answer? Asks each question twice, cold and after a cache hit, in llama.cpp and in MiniInfer.

Called by scripts/demo.sh. The prompts are examples/demo/prompts.txt, in file order: one text, then a question about it. The text is the
cached prefix. Greedy sampling, 64 tokens, `f16` K/V, 4 threads (fewer if there are fewer cores), one
request at a time. A prompt counts only if the engine reports reused tokens.
"""
import argparse, json, os, platform, socket, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THREADS = str(min(4, os.cpu_count() or 4))
SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"  # the default in this model's chat template
LLAMA_ARMS = {
    "llama.cpp, default server": ["-np", "1", "-kvu"],  # one slot, but the cache layout that llama-server uses without -np
    "llama.cpp, -np 1": ["-np", "1"],
    "llama.cpp, -ub 60 -kvu": ["-np", "1", "-kvu", "-ub", "60"],
}


def post(port, path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))


def llama(a, prompts, flags):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [a.llama_server, "-m", a.model, "--host", "127.0.0.1", "--port", str(port), "-t", THREADS, "-c", "2048", "-ngl", "0", "--cache-ram", "0",
           "-ctk", "f16", "-ctv", "f16", "-fa", "on", *flags]
    log = tempfile.TemporaryFile("w+")
    server = subprocess.Popen(cmd, stdout=log, stderr=log)
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except OSError:
                if server.poll() is not None:
                    log.seek(0)
                    sys.exit("llama-server stopped:\n" + log.read()[-1500:])
                time.sleep(0.25)
        else:
            sys.exit("llama-server did not start within a minute")
        log.seek(0)
        want = f"kv_unified = '{'true' if '-kvu' in flags else 'false'}'"
        if want not in log.read():  # the arms are only what they are called if the server really uses this cache layout
            sys.exit(f"llama-server did not report {want}")

        def ask(question, cache, n):
            text = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
            r = post(port, "/completion", {"prompt": text, "n_predict": n, "temperature": 0, "top_k": 1, "cache_prompt": cache, "return_tokens": True})
            return {"tokens": r["tokens"], "text": r["content"], "reused": r["timings"]["cache_n"], "prompt": r["tokens_evaluated"]}

        cold = [ask(p, False, a.tokens) for p in prompts]
        ask(primer(prompts), False, 1)
        return cold, [ask(p, True, a.tokens) for p in prompts], cmd[1:]
    finally:
        server.terminate()
        server.wait()


def primer(prompts):  # puts the shared text into the cache
    return prompts[0].split(" Question: ")[0] + " Question: What is this text about?"


def mininfer(a, prompts, _):
    def go(ps, n, *extra):
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
            f.write("\n".join(ps) + "\n")
            f.flush()
            cmd = [a.mininfer, "batch", "--model", a.model, "--tokenizer", a.tokenizer, "--prompts-file", f.name, "--cache", "kvcachex", "--kv-dtype", "f16",
                   "--threads", THREADS, "--max-batch", "1", "--max-tokens", str(n), *extra]
            out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode:
            sys.exit("mininfer failed:\n" + out.stderr[-1500:])
        rows = sorted((json.loads(x) for x in out.stdout.splitlines() if x.startswith('{"id"')), key=lambda r: r["id"])
        return [{"tokens": r["result"]["tokens"], "text": r["text"], "reused": r["result"]["reused_tokens"], "prompt": r["result"]["prompt_tokens"]} for r in rows], cmd[1:]

    cold, _ = go(prompts, a.tokens)
    warm, cmd = go([primer(prompts), *prompts], a.tokens, "--prefix-caching")
    return cold, warm[1:], cmd


def show(cold, warm):
    a, b = cold["text"].split(), warm["text"].split()
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    for name, w in (("cold     ", a), ("cache hit", b)):
        line = w if a == b else [*w[:i], f">>{w[i]}<<" if i < len(w) else ">>(ends)<<", *w[i + 1:]]
        print(f"    {name}  " + " ".join(line))


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--model", required=True)
p.add_argument("--tokenizer", required=True)
p.add_argument("--mininfer", required=True)
p.add_argument("--llama-server", required=True)
p.add_argument("--all", action="store_true", help="all 100 prompts and every arm; about 20 minutes")
p.add_argument("--tokens", type=int, default=64)
p.add_argument("--out", help="write the results as JSON")
a = p.parse_args()
prompts = (ROOT / "examples/demo/prompts.txt").read_text().splitlines()[: None if a.all else 3]
arms = {n: (llama, f) for n, f in LLAMA_ARMS.items() if a.all or n != "llama.cpp, -np 1"} | {"MiniInfer": (mininfer, None)}
print(f"{len(prompts)} prompts, asked cold and again after a cache hit. >>word<< marks the first difference.\n")
result, summary = {"machine": platform.platform(), "tokens": a.tokens, "arms": {}}, []
for name, (engine, flags) in arms.items():
    start = time.time()
    cold, warm, cmd = engine(a, prompts, flags)
    hits = [i for i in range(len(prompts)) if warm[i]["reused"] > 0]
    changed = [i for i in hits if cold[i]["tokens"] != warm[i]["tokens"]]
    result["arms"][name] = {"command": [Path(x).name if os.path.isabs(x) else x for x in cmd], "cold": cold, "warm": warm, "counted": hits, "changed": changed}
    summary.append(f"  {name:<28} {len(changed)} of {len(hits)} answers changed" + (f" ({len(prompts) - len(hits)} without a cache hit left out)" if len(hits) < len(prompts) else ""))
    print(f"{name}  ({time.time() - start:.0f} s)")
    if not a.all:
        for i in range(len(prompts)):
            print(f"  {prompts[i].split(' Question: ')[1]}  [{warm[i]['reused']} of {warm[i]['prompt']} prompt tokens from the cache]")
            show(cold[i], warm[i])
        print()
print("\n" + "\n".join(summary))
if not a.all and not any(x["changed"] for n, x in result["arms"].items() if n != "MiniInfer"):
    print("\nThese 3 prompts show no difference. `./scripts/demo.sh --all` runs all 100.")
if a.out:
    Path(a.out).write_text(json.dumps(result) + "\n")
