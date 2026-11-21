"""Summarize raw competitor results (results/raw/competitors/round*/) into Markdown and CSV.

Every number is read from a raw JSON file; nothing is invented and missing engines are left
out. For each (engine, backend, prompt length) the per-round medians are combined into the
median over rounds plus the min-max range over rounds.
"""
import csv
import glob
import json
import os
import statistics
import sys

base = sys.argv[1] if len(sys.argv) > 1 else "results/raw/competitors"
acc = {}  # (engine, backend, n) -> {"pp": [], "tg": [], "ttft": [], "mem": [], "artifact": str}


def add(engine, backend, n, pp, tg, ttft, mem, artifact):
    a = acc.setdefault((engine, backend, n), {"pp": [], "tg": [], "ttft": [], "mem": [], "artifact": artifact})
    a["pp"].append(pp)
    a["tg"].append(tg)
    a["ttft"].append(ttft)
    if mem is not None:
        a["mem"].append(mem)


def load(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return None
    return json.load(open(p))


rounds = sorted(glob.glob(os.path.join(base, "round*")))
for d in rounds:
    for be in ("cpu", "metal"):
        for suffix in ("", "_matmul"):
            r = load(d, f"mininfer_{be}{suffix}.json")
            if r:
                st = r.get("settings", {})
                # newer runs record the attention paths; label them so default and baseline differ
                eng = "MiniInfer"
                if be == "metal" and "prefill_attention" in st:
                    eng = f"MiniInfer ({'default' if not suffix else 'baseline'}: prefill {st['prefill_attention']}, decode {st['decode_attention']})"
                for c in r["cases"]:
                    add(eng, be, c["prompt_tokens"], c["prefill_tok_s"]["median"], c["decode_tok_s"]["median"],
                        c["ttft_ms"]["median"], r["peak_rss_bytes"] / 2**20, "same GGUF")
        pp, tg = load(d, f"llamacpp_{be}_pp.json"), load(d, f"llamacpp_{be}_tg.json")
        if pp and tg:
            dec = {t["n_depth"]: t["avg_ts"] for t in tg}
            for t in pp:
                n = t["n_prompt"]
                add("llama.cpp", be, n, t["avg_ts"], dec.get(n, float("nan")), n / t["avg_ts"] * 1e3, None,
                    f"same GGUF (llama-bench, build {t.get('build_number')}, flash_attn={t.get('flash_attn')})")
    m = load(d, "mlx_metal.json")
    if m:
        for c in m["cases"]:
            add("MLX-LM", "metal", c["prompt_tokens"], c["median_prompt_tps"], c["median_generation_tps"],
                c["median_ttft_ms"], max(r["peak_memory_gb"] for r in c["runs"]) * 1024,
                f"MLX 8-bit g64, converted from HF bf16 (different file; mlx-lm {m['mlx_lm_version']})")


def fmt(v, digits=1):
    if not v:
        return "n/a"
    med = statistics.median(v)
    return f"{med:.{digits}f} ({min(v):.{digits}f}-{max(v):.{digits}f})" if len(v) > 1 else f"{med:.{digits}f}"


keys = sorted(acc, key=lambda k: (k[1], k[2], k[0]))
lines = [
    f"Rounds: {len(rounds)}. Cells: median over rounds (min-max over rounds) of each round's median.",
    "",
    "| backend | prompt | engine | prefill tok/s | decode tok/s | TTFT ms | peak mem MiB | weights |",
    "|---|---:|---|---:|---:|---:|---:|---|",
]
with open(os.path.join(base, "summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["engine", "backend", "prompt_tokens", "rounds", "prefill_median", "prefill_min", "prefill_max",
                "decode_median", "decode_min", "decode_max", "ttft_ms_median", "peak_mem_mib_max", "artifact"])
    for k in keys:
        a = acc[k]
        lines.append(f"| {k[1]} | {k[2]} | {k[0]} | {fmt(a['pp'])} | {fmt(a['tg'], 2)} | {fmt(a['ttft'])} | "
                     f"{max(a['mem']):.0f} | {a['artifact']} |" if a["mem"] else
                     f"| {k[1]} | {k[2]} | {k[0]} | {fmt(a['pp'])} | {fmt(a['tg'], 2)} | {fmt(a['ttft'])} | n/a | {a['artifact']} |")
        w.writerow([k[0], k[1], k[2], len(a["pp"]), statistics.median(a["pp"]), min(a["pp"]), max(a["pp"]),
                    statistics.median(a["tg"]), min(a["tg"]), max(a["tg"]), statistics.median(a["ttft"]),
                    max(a["mem"]) if a["mem"] else "", a["artifact"]])
open(os.path.join(base, "summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
