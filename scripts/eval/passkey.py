#!/usr/bin/env python3
"""Passkey retrieval at long context (the synthetic task of Mohtashami & Jaggi 2023,
"Landmark Attention"): a random 5-digit key is hidden at a chosen depth inside repeated filler
text; the model is asked for it with greedy decoding. A case passes if the first 5-digit number
in the answer is the key.

Engine-agnostic: `--engine mininfer` runs `mininfer run --prompt-file`, `--engine llamacpp`
runs `llama-completion`/`llama-cli` in single-turn mode. The same prompt text (chat template
applied by each engine from the GGUF) is used for both.

Phase III variants (E62): `--filler corpus` replaces the repeated sentences with cycled natural
text from eval/ppl_corpus_v1.txt (repetition makes the needle stand out; prose does not), and
`--distractors K` hides K decoy 5-digit numbers in other phrasings ("The access code is N.") at
seeded depths; a case passes only on the real key, and an answer that names a decoy is recorded as
`decoy_hit`. Both are part of the resume key, so variants can share one --out file.
`--summary FILE` prints pass rates per (engine, model, kv, filler, distractors, ctx, depth).

Resumable: every finished case is appended to --out as one JSON line (raw answer, timings and
the engine's stderr tail); cases already present are skipped, so a killed run (Kaggle idle
timeout) continues where it stopped.

Usage:
  scripts/eval/passkey.py --bin target/release/mininfer --model M.gguf --tokenizer T.json \\
      --backend metal --contexts 4096,8192,16384,32768 --depths 0.1,0.5,0.9 --seeds 1 \\
      --out results/passkey.jsonl [-- extra mininfer args]
"""
import argparse
import hashlib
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


DECOYS = ["The access code is {}.", "Note: the locker number is {}.", "Order {} shipped today.",
          "The meeting room is {}.", "Reference number {} was archived."]


def needle(key):
    return f" The pass key is {key}. Remember it. {key} is the pass key. "


class Filler:
    """`n` filler units: the repeated FILLER sentences, or (corpus) the next len(FILLER) * n
    characters of the cycled corpus text, cut at a space."""

    def __init__(self, kind, corpus_path):
        self.kind = kind
        self.text = ""
        if kind == "corpus":
            with open(corpus_path) as f:
                self.text = " ".join(f.read().split())

    def get(self, start, n):
        if self.kind == "repeat":
            return FILLER * n
        u = len(FILLER)
        a, b = start * u, (start + n) * u
        t = self.text
        reps = b // len(t) + 2
        s = (t + " ") * reps
        return s[a:b]


def build(n_filler, depth, key, filler=None, decoys=()):
    """decoys: (depth, number) pairs, placed like the needle."""
    filler = filler or Filler("repeat", None)
    marks = sorted([(depth, needle(key))] + [(d, " " + DECOYS[i % len(DECOYS)].format(k) + " ")
                                             for i, (d, k) in enumerate(decoys)])
    out, pos = [TASK], 0
    for d, text in marks:
        at = int(round(n_filler * d))
        out.append(filler.get(pos, at - pos))
        out.append(text)
        pos = at
    out.append(filler.get(pos, n_filler - pos))
    out.append(QUESTION)
    return "".join(out)


def max_ctx_for(a, ctx):
    """KV positions for a case: ctx + margin, capped at the model's training context (s27: 128K cases
    asked for 131136 > 131072 and every one was refused before running)."""
    m = ctx + a.margin
    return min(m, a.max_ctx_cap) if a.max_ctx_cap else m


def run_case(a, prompt, ctx, extra, max_tokens=None, max_ctx=None):
    path = os.path.join(a.workdir, "passkey_prompt.txt")
    with open(path, "w") as f:
        f.write(prompt)
    mc = max_ctx or max_ctx_for(a, ctx)
    if a.engine == "mininfer":
        cmd = [a.bin, "run", "--model", a.model, "--backend", a.backend,
               "--max-ctx", str(mc), "--prompt-file", path,
               "--max-tokens", str(max_tokens or a.max_tokens), "--temperature", "0", "--json"]
        if a.tokenizer:
            cmd += ["--tokenizer", a.tokenizer]
    else:
        cmd = [a.bin, "-m", a.model, "-c", str(mc), "-f", path,
               "-n", str(max_tokens or a.max_tokens), "--temp", "0", "-no-cnv", "--no-warmup",
               "--no-display-prompt",  # s27: the echoed prompt was parsed as the answer
               "-ngl", "99" if a.backend != "cpu" else "0", "-fa", "on"]
    cmd += extra
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    return p, wall, cmd


def probe_tokens(a, prompt):
    """Exact prompt length in MiniInfer's own tokenization (chat template included): run with a
    16-position session, which fails right after tokenizing with "need N positions" (N = prompt +
    max-tokens), before any weights are used for prefill. Cheap (model load only)."""
    path = os.path.join(a.workdir, "passkey_probe.txt")
    with open(path, "w") as f:
        f.write(prompt)
    cmd = [a.probe_bin, "run", "--model", a.model, "--backend", a.probe_backend, "--max-ctx", "16",
           "--prompt-file", path, "--max-tokens", "1", "--temperature", "0", "--json"]
    if a.tokenizer:
        cmd += ["--tokenizer", a.tokenizer]
    p = subprocess.run(cmd, capture_output=True, text=True)
    m = re.search(r"need (\d+) positions", p.stderr)
    if not m:
        sys.exit("token probe failed (no 'need N positions'):\n" + p.stderr[-2000:])
    return int(m.group(1)) - 1


def size_prompt(a, ctx, depth, key, filler, decoys):
    """Largest prompt whose MiniInfer token count leaves room for --max-tokens inside the case's
    max-ctx. s27: a single tokens-per-filler ratio from 200 units at the start of the corpus
    under-counted a 64K prompt by about 1.7% (66672 positions asked of 65600). Start from the ratio,
    then shrink by the probed overshoot until it fits."""
    limit = max_ctx_for(a, ctx) - a.max_tokens - 4
    n = max(0, int((min(ctx, limit) - a.base_est) / a.tokens_per_filler))
    for _ in range(6):
        prompt = build(n, depth, key, filler, decoys)
        if not a.probe_bin:
            return prompt, n, None
        t = probe_tokens(a, prompt)
        if t <= limit:
            return prompt, n, t
        n -= int((t - limit) / a.tokens_per_filler) + 2
    sys.exit(f"could not size a prompt under {limit} tokens for ctx {ctx}")


def prompt_tokens(stderr):
    m = re.search(r'"prompt_tokens":\s*(\d+)', stderr)
    if m:
        return int(m.group(1))
    m = re.search(r"prompt eval time =.*?/\s*(\d+) tokens", stderr)  # llama.cpp perf line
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
    ap.add_argument("--max-ctx-cap", type=int, default=0,
                    help="cap on max-ctx (the model's training context); 0 = none")
    ap.add_argument("--probe-bin", default="",
                    help="MiniInfer binary for exact prompt sizing (default: --bin for mininfer)")
    ap.add_argument("--probe-backend", default="cpu")
    ap.add_argument("--prompts-from", default="",
                    help="MiniInfer case JSONL: reuse its n_filler per (ctx, depth, seed) so both "
                         "engines read the same prompt")
    ap.add_argument("--tokens-per-filler", type=float, default=0,
                    help="tokens per FILLER repeat; 0 = calibrate with the engine once")
    ap.add_argument("--filler", choices=["repeat", "corpus"], default="repeat")
    ap.add_argument("--corpus", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "..", "..", "eval", "ppl_corpus_v1.txt"))
    ap.add_argument("--distractors", type=int, default=0)
    ap.add_argument("--kv", default="", help="label of the KV format (recorded; pass the engine flag via extra args)")
    ap.add_argument("--summary", action="store_true", help="print pass rates of --out and exit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("extra", nargs="*", help="extra engine args after --")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    filler = Filler(a.filler, a.corpus)

    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            if r.get("kind") == "case" and r.get("exit") == 0:
                done.add((r["target_ctx"], r["depth"], r["seed"], r.get("filler", "repeat"),
                          r.get("distractors", 0), r.get("kv", "")))
            if (r.get("kind") == "calibration" and not a.tokens_per_filler
                    and r.get("filler", "repeat") == a.filler):
                a.tokens_per_filler = r["tokens_per_filler"]

    out = open(a.out, "a")
    if not a.tokens_per_filler:
        if a.engine != "mininfer":
            sys.exit("--tokens-per-filler is required for llamacpp (calibrate with mininfer)")
        n = 200
        p, _, _ = run_case(a, build(n, 0.5, 12345, filler), 8192, a.extra, max_tokens=1)
        n_tok = prompt_tokens(p.stderr)
        p0, _, _ = run_case(a, build(0, 0.5, 12345, filler), 8192, a.extra, max_tokens=1)
        n0 = prompt_tokens(p0.stderr)
        if n_tok is None or n0 is None:
            sys.exit("calibration failed:\n" + p.stderr[-2000:] + p0.stderr[-2000:])
        a.tokens_per_filler = (n_tok - n0) / n
        out.write(json.dumps({"kind": "calibration", "tokens_per_filler": a.tokens_per_filler,
                              "base_tokens": n0, "filler": a.filler}) + "\n")
        out.flush()
        print(f"calibrated: {a.tokens_per_filler:.3f} tokens per filler, base {n0}", flush=True)

    a.base_est = 120 + 16 * a.distractors  # task, needle, decoys, question, chat template; generous
    if not a.probe_bin and a.engine == "mininfer":
        a.probe_bin = a.bin
    reuse = {}
    if a.prompts_from:
        for line in open(a.prompts_from):
            r = json.loads(line)
            if r.get("kind") == "case" and r.get("n_filler") is not None and r.get("exit") == 0:
                reuse[(r["target_ctx"], r["depth"], r["seed"])] = (r["n_filler"], r.get("prompt_sha256"))
    errors = 0
    for ctx in [int(x) for x in a.contexts.split(",")]:
        for depth in [float(x) for x in a.depths.split(",")]:
            for seed in range(a.seeds):
                if (ctx, depth, seed, a.filler, a.distractors, a.kv) in done:
                    continue
                key = random.Random(ctx * 1000 + int(depth * 100) * 10 + seed).randint(10000, 99999)
                dr = random.Random(f"decoys-{ctx}-{depth}-{seed}")
                decoys = []
                while len(decoys) < a.distractors:
                    k = dr.randint(10000, 99999)
                    if k != key and k not in [x for _, x in decoys]:
                        decoys.append((round(dr.uniform(0.02, 0.98), 3), k))
                probed = None
                if (ctx, depth, seed) in reuse:
                    n_filler, want_sha = reuse[(ctx, depth, seed)]
                    prompt = build(n_filler, depth, key, filler, decoys)
                    if want_sha and hashlib.sha256(prompt.encode()).hexdigest() != want_sha:
                        sys.exit(f"prompt mismatch with --prompts-from at ctx {ctx} depth {depth} seed {seed}")
                elif a.prompts_from:
                    print(f"ctx {ctx} depth {depth} seed {seed}: SKIP (no successful MiniInfer case to reuse)",
                          flush=True)
                    continue
                else:
                    prompt, n_filler, probed = size_prompt(a, ctx, depth, key, filler, decoys)
                p, wall, cmd = run_case(a, prompt, ctx, a.extra)
                errors += p.returncode != 0
                answer = p.stdout.strip()
                if answer.startswith(prompt.strip()[:200]):  # an engine that echoes the prompt
                    answer = answer[len(prompt.strip()):].strip()
                m = re.search(r"\d{5}", answer)
                got = int(m.group(0)) if m else None
                rec = {
                    "kind": "case", "engine": a.engine, "backend": a.backend,
                    "model": os.path.basename(a.model), "target_ctx": ctx, "depth": depth,
                    "seed": seed, "key": key, "answer": answer[:200],
                    "filler": a.filler, "distractors": a.distractors, "kv": a.kv,
                    "decoys": decoys, "decoy_hit": got in [x for _, x in decoys],
                    "pass": got == key, "exit": p.returncode,
                    "prompt_tokens": prompt_tokens(p.stderr), "probed_prompt_tokens": probed,
                    "n_filler": n_filler, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "max_ctx": max_ctx_for(a, ctx), "wall_s": round(wall, 2),
                    "stderr_tail": p.stderr[-1500:], "cmd": " ".join(cmd[1:]),
                }
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print(f"ctx {ctx} depth {depth} seed {seed}: "
                      f"{'PASS' if rec['pass'] else 'FAIL'} ({answer[:40]!r}, exit {p.returncode}, "
                      f"{rec['prompt_tokens']} tok, {wall:.0f} s)", flush=True)
    if errors:
        print(f"{errors} case(s) exited nonzero", flush=True)
    return 1 if errors else 0


def summary(path):
    from collections import defaultdict
    agg = defaultdict(lambda: [0, 0, 0, 0])  # pass, decoy, error, total
    latest = {}  # a rerun appends; the last record of a case replaces earlier ones (s27 error rows)
    for line in open(path):
        r = json.loads(line)
        if r.get("kind") == "case":
            latest[(r["engine"], r["model"], r.get("kv", ""), r.get("filler", "repeat"),
                    r.get("distractors", 0), r["target_ctx"], r["depth"], r["seed"])] = r
    for r in latest.values():
        k = (r["engine"], r["model"], r.get("kv", ""), r.get("filler", "repeat"),
             r.get("distractors", 0), r["target_ctx"], r["depth"])
        v = agg[k]
        v[0] += r["pass"]
        v[1] += bool(r.get("decoy_hit"))
        v[2] += r["exit"] != 0
        v[3] += 1
    print(f"{'engine':9} {'model':34} {'kv':5} {'filler':7} {'dis':>3} {'ctx':>7} {'depth':>5} "
          f"{'pass':>6} {'decoy':>5} {'err':>4}")
    for k in sorted(agg):
        p, d, e, n = agg[k]
        print(f"{k[0]:9} {k[1][:34]:34} {k[2]:5} {k[3]:7} {k[4]:>3} {k[5]:>7} {k[6]:>5} "
              f"{p:>3}/{n:<2} {d:>5} {e:>4}")
    return 0


if __name__ == "__main__":
    main()
