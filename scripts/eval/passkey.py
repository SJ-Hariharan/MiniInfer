#!/usr/bin/env python3
"""Passkey retrieval at long context (the synthetic task of Mohtashami & Jaggi 2023,
"Landmark Attention"): a random 5-digit key is hidden at a chosen depth inside repeated filler
text; the model is asked for it with greedy decoding. A case passes if the first 5-digit number
in the answer is the key.

Engine-agnostic: `--engine mininfer` runs `mininfer run --prompt-file`, `--engine llamacpp`
runs `llama-completion`/`llama-cli` in single-turn mode. The same prompt text (chat template
applied by each engine from the GGUF) is used for both.

Resumable: every finished case is appended to --out as one JSON line (raw answer, timings and
the engine's stderr tail); cases already present are skipped, so a killed run (Kaggle idle
timeout) continues where it stopped.

Usage:
  scripts/eval/passkey.py --bin target/release/mininfer --model M.gguf --tokenizer T.json \\
      --backend metal --contexts 4096,8192,16384,32768 --depths 0.1,0.5,0.9 --seeds 1 \\
      --out results/passkey.jsonl [-- extra mininfer args]
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time

FILLER = ("The grass is green. The sky is blue. The sun is yellow. "
          "Here we go. There and back again. ")
TASK = ("There is an important piece of information hidden inside a lot of irrelevant text. "
        "Find it and memorize it. I will quiz you about it.\n\n")
QUESTION = "\n\nWhat is the pass key? Answer with the number only."


def needle(key):
    return f" The pass key is {key}. Remember it. {key} is the pass key. "


def build(n_filler, depth, key):
    at = int(round(n_filler * depth))
    return TASK + FILLER * at + needle(key) + FILLER * (n_filler - at) + QUESTION


def run_case(a, prompt, ctx, extra, max_tokens=None):
    path = os.path.join(a.workdir, "passkey_prompt.txt")
    with open(path, "w") as f:
        f.write(prompt)
    if a.engine == "mininfer":
        cmd = [a.bin, "run", "--model", a.model, "--backend", a.backend,
               "--max-ctx", str(ctx + a.margin), "--prompt-file", path,
               "--max-tokens", str(max_tokens or a.max_tokens), "--temperature", "0", "--json"]
        if a.tokenizer:
            cmd += ["--tokenizer", a.tokenizer]
    else:
        cmd = [a.bin, "-m", a.model, "-c", str(ctx + a.margin), "-f", path,
               "-n", str(max_tokens or a.max_tokens), "--temp", "0", "-no-cnv", "--no-warmup",
               "-ngl", "99" if a.backend != "cpu" else "0", "-fa", "on"]
    cmd += extra
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    return p, wall, cmd


def prompt_tokens(stderr):
    m = re.search(r'"prompt_tokens":\s*(\d+)', stderr)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["mininfer", "llamacpp"], default="mininfer")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer")
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--contexts", default="4096,8192,16384,32768")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--margin", type=int, default=64,
                    help="KV positions beyond the target prompt length")
    ap.add_argument("--tokens-per-filler", type=float, default=0,
                    help="tokens per FILLER repeat; 0 = calibrate with the engine once")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("extra", nargs="*", help="extra engine args after --")
    a = ap.parse_args()

    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            if r.get("kind") == "case":
                done.add((r["target_ctx"], r["depth"], r["seed"]))
            if r.get("kind") == "calibration" and not a.tokens_per_filler:
                a.tokens_per_filler = r["tokens_per_filler"]

    out = open(a.out, "a")
    if not a.tokens_per_filler:
        if a.engine != "mininfer":
            sys.exit("--tokens-per-filler is required for llamacpp (calibrate with mininfer)")
        n = 200
        p, _, _ = run_case(a, build(n, 0.5, 12345), 8192, a.extra, max_tokens=1)
        n_tok = prompt_tokens(p.stderr)
        p0, _, _ = run_case(a, build(0, 0.5, 12345), 8192, a.extra, max_tokens=1)
        n0 = prompt_tokens(p0.stderr)
        if n_tok is None or n0 is None:
            sys.exit("calibration failed:\n" + p.stderr[-2000:] + p0.stderr[-2000:])
        a.tokens_per_filler = (n_tok - n0) / n
        out.write(json.dumps({"kind": "calibration", "tokens_per_filler": a.tokens_per_filler,
                              "base_tokens": n0}) + "\n")
        out.flush()
        print(f"calibrated: {a.tokens_per_filler:.3f} tokens per filler, base {n0}", flush=True)

    base = 120  # task text, needle, question and chat template, ~generous
    for ctx in [int(x) for x in a.contexts.split(",")]:
        n_filler = max(0, int((ctx - base) / a.tokens_per_filler))
        for depth in [float(x) for x in a.depths.split(",")]:
            for seed in range(a.seeds):
                if (ctx, depth, seed) in done:
                    continue
                key = random.Random(ctx * 1000 + int(depth * 100) * 10 + seed).randint(10000, 99999)
                p, wall, cmd = run_case(a, build(n_filler, depth, key), ctx, a.extra)
                answer = p.stdout.strip()
                m = re.search(r"\d{5}", answer)
                rec = {
                    "kind": "case", "engine": a.engine, "backend": a.backend,
                    "model": os.path.basename(a.model), "target_ctx": ctx, "depth": depth,
                    "seed": seed, "key": key, "answer": answer[:200],
                    "pass": bool(m and int(m.group(0)) == key), "exit": p.returncode,
                    "prompt_tokens": prompt_tokens(p.stderr), "wall_s": round(wall, 2),
                    "stderr_tail": p.stderr[-1500:], "cmd": " ".join(cmd[1:]),
                }
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print(f"ctx {ctx} depth {depth} seed {seed}: "
                      f"{'PASS' if rec['pass'] else 'FAIL'} ({answer[:40]!r}, exit {p.returncode}, "
                      f"{rec['prompt_tokens']} tok, {wall:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
