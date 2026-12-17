#!/usr/bin/env python3
"""Assemble one ladder point's result JSON from raw engine outputs (called by longctx_ladder.sh).

Everything in the result is machine-written from the engines' own JSON and the measured_run.py
records; nothing is transcribed. Per-repetition values are kept, with median/min/max/MAD.

  ladder_point.py --out RES.json --engine mininfer|llamacpp --model GGUF --model-sha SHA ...
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_lib as H  # noqa: E402


def load(path):
    try:
        return json.load(open(path))
    except Exception as e:  # noqa: BLE001 - recorded, never hidden
        return {"_error": repr(e)}


def merge_meas(meas):
    """Several processes (llama-bench pp + tg) -> one VRAM / clocks / RSS record."""
    peaks, dev, rss, wall, rcs, clocks, methods = [], [], [], 0.0, [], {}, set()
    for label, m in meas.items():
        v = m.get("vram", {})
        if v.get("peak_mib") is not None:
            peaks.append(v["peak_mib"])
        if v.get("device_peak_mib") is not None:
            dev.append(v["device_peak_mib"])
        methods.add(v.get("method"))
        rss.append(m.get("peak_rss_kib") or 0)
        wall += m.get("wall_s") or 0
        rcs.append(m.get("exit"))
        clocks[label] = m.get("clocks")
    # headline clock summary: the process with the most active samples
    best = max(clocks.values(), key=lambda c: (c or {}).get("n_active_samples", 0), default=None)
    kinds = {v.get("vram", {}).get("peak_kind") for v in meas.values()}
    return {
        "vram": {"peak_mib": max(peaks) if peaks else None, "peak_kind": ",".join(sorted(k for k in kinds if k)) or None,
                 "methods": sorted(x for x in methods if x),
                 "device_wide_peak_mib": max(dev) if dev else None,
                 "per_process": {l: m.get("vram") for l, m in meas.items()}},
        "clocks": best, "clocks_per_process": clocks,
        "peak_rss_mib": max(rss) // 1024 if rss else None, "wall_s": round(wall, 1), "exits": rcs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", required=True, choices=["mininfer", "llamacpp"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-sha", default=None)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--prompt-tokens", type=int, required=True)
    ap.add_argument("--gen", type=int, required=True, help="decode steps timed (GEN)")
    ap.add_argument("--reps", type=int, required=True)
    ap.add_argument("--warmup", type=int, required=True)
    ap.add_argument("--warmup-effective", default=None)
    ap.add_argument("--kv", required=True, help="KV type this engine used")
    ap.add_argument("--kv-requested", default=None)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--cooldown", type=int, default=0)
    ap.add_argument("--order", default="", help="engine order for this context, comma separated")
    ap.add_argument("--position", type=int, default=0)
    ap.add_argument("--build", default=None, help="engine commit / build string")
    ap.add_argument("--mi-args", default="")
    ap.add_argument("--mi-env", default="")
    ap.add_argument("--train-ctx", type=int, default=None)
    ap.add_argument("--base", required=True, help="path prefix of raw files for this point")
    ap.add_argument("--cmd", action="append", default=[], help="label=exact command line")
    ap.add_argument("--meas", action="append", default=[], help="label=measured_run json")
    ap.add_argument("--log", required=True)
    ap.add_argument("--gpu-id", default=None)
    a = ap.parse_args()

    meas = {}
    for s in a.meas:
        label, _, p = s.partition("=")
        if os.path.exists(p):
            meas[label] = load(p)
    m = merge_meas(meas) if meas else {"vram": {}, "clocks": None, "peak_rss_mib": None, "wall_s": None, "exits": []}
    exits = [e for e in m["exits"] if e is not None]
    rc = next((e for e in exits if e != 0), 0) if exits else 1
    txt = open(a.log, errors="replace").read() if os.path.exists(a.log) else ""
    r = {
        "schema": 2, "engine": a.engine, "model": os.path.basename(a.model), "model_sha256": a.model_sha,
        "ctx": a.ctx, "prompt_tokens": a.prompt_tokens, "gen_tokens": a.gen, "reps": a.reps,
        "warmup": a.warmup, "warmup_effective": a.warmup_effective or str(a.warmup),
        "exit": rc, "wall_s": m["wall_s"], "backend": a.backend,
        "kv": a.kv, "kv_requested": a.kv_requested or a.kv,
        "batch_sizes": {"n_batch": a.batch, "n_ubatch": a.ubatch}, "threads": a.threads,
        "train_ctx": a.train_ctx or None, "engine_build": a.build,
        "commands": dict(c.partition("=")[::2] for c in a.cmd),
        "gpu": H.gpu_info(a.gpu_id) if a.backend == "cuda" else None,
        "clocks": m["clocks"], "vram": m["vram"], "peak_rss_mib": m["peak_rss_mib"],
        "gpu_mib_peak": m["vram"].get("peak_mib"),
        "protocol": {"cooldown_s": a.cooldown, "engine_order": a.order.split(",") if a.order else [],
                     "position_in_order": a.position, "mi_args": a.mi_args or None, "mi_env": a.mi_env or None},
        "stderr_tail": txt[-2500:] if rc else txt[-600:],
    }
    mm = re.search(r"Maximum resident set size \(kbytes\): (\d+)", txt)
    if mm:
        r["peak_rss_mib"] = int(mm.group(1)) // 1024
    try:
        if a.engine == "mininfer":
            b = load(a.base + ".bench.json")
            if "_error" in b:
                raise RuntimeError(f"bench json: {b['_error']}")
            c = b["cases"][0] if "cases" in b else b
            runs = c.get("runs", [])
            pf = H.stats(x.get("prefill_tok_s") for x in runs)
            dc = H.stats(x.get("decode_tok_s") for x in runs)
            r["prefill_tok_s"], r["decode_tok_s"] = pf, dc
            r["ttft_ms"] = H.stats(x.get("ttft_ms") for x in runs)
            r["prompt_tokens_actual"] = c.get("prompt_tokens")
            r["decode_steps_timed_per_run"] = [max(0, (x.get("generated_tokens") or 0) - 1) for x in runs]
            r["per_run"] = [{k: x.get(k) for k in ("prefill_tok_s", "decode_tok_s", "ttft_ms", "prefill_ms",
                                                    "decode_ms", "generated_tokens", "prompt_tokens",
                                                    "kv_allocated_bytes")} for x in runs]
            st = b.get("settings", {})
            r["engine_settings"] = {k: st.get(k) for k in ("backend", "cache", "max_ctx", "prefill_chunk", "decode_attention",
                                                           "prefill_attention", "cuda_modes", "cuda_visible_devices",
                                                           "runs", "warmup", "gen_tokens") if k in st}
            r["kv_allocated_bytes"] = c.get("runs", [{}])[0].get("kv_allocated_bytes") if runs else None
            r["reps_complete"] = len(runs) == a.reps
            # kept for readers of the pre-schema-2 files
            r["mininfer"] = {"prefill_tok_s": pf, "decode_tok_s": dc, "ttft_ms": r["ttft_ms"],
                             "kv_allocated_bytes": r["kv_allocated_bytes"]}
        else:
            pp = load(a.base + ".pp.json")
            tg = load(a.base + ".tg.json")
            for nm, d in (("pp", pp), ("tg", tg)):
                if isinstance(d, dict) and "_error" in d:
                    raise RuntimeError(f"{nm} json: {d['_error']}")
            e_pp = next(e for e in pp if e.get("n_prompt", 0) > 0)
            e_tg = next(e for e in tg if e.get("n_gen", 0) > 0)
            pf, dc = H.stats(e_pp.get("samples_ts")), H.stats(e_tg.get("samples_ts"))
            r["prefill_tok_s"], r["decode_tok_s"] = pf, dc
            r["prompt_tokens_actual"] = e_pp.get("n_prompt")
            r["decode_depth"] = e_tg.get("n_depth")
            r["decode_steps_timed_per_run"] = [e_tg.get("n_gen")] * dc["n"]
            r["per_run"] = {"pp_samples_ns": e_pp.get("samples_ns"), "tg_samples_ns": e_tg.get("samples_ns")}
            r["engine_settings"] = {k: e_pp.get(k) for k in ("n_batch", "n_ubatch", "n_threads", "type_k", "type_v",
                                                              "flash_attn", "n_gpu_layers", "split_mode", "main_gpu",
                                                              "gpu_info", "cuda", "backends")}
            r["engine_build_json"] = {"build_commit": e_pp.get("build_commit"), "build_number": e_pp.get("build_number")}
            r["equal_work_check"] = {
                "threads_match": e_pp.get("n_threads") == a.threads,
                "ubatch_match": e_pp.get("n_ubatch") == a.ubatch,
                "prompt_tokens_match": e_pp.get("n_prompt") == a.prompt_tokens and e_tg.get("n_depth") == a.prompt_tokens,
                "gen_tokens_match": e_tg.get("n_gen") == a.gen,
            }
            r["reps_complete"] = pf["n"] == a.reps and dc["n"] == a.reps
            r["llamacpp"] = {"prefill_tok_s": pf["median"], "decode_tok_s": dc["median"],
                             "build": e_pp.get("build_commit"), "gpu_info": e_pp.get("gpu_info")}
    except Exception as e:  # noqa: BLE001 - keep the failure, do not hide it
        r["parse_error"] = repr(e)
    json.dump(r, open(a.out, "w"), indent=1)
    sm = (r.get("clocks") or {}).get("sm_mhz") or {}
    brief = {k: r.get(k) for k in ("engine", "model", "ctx", "exit", "gpu_mib_peak")}
    brief.update(prefill_med=(r.get("prefill_tok_s") or {}).get("median"), decode_med=(r.get("decode_tok_s") or {}).get("median"),
                 reps=(r.get("decode_tok_s") or {}).get("n"), sm_mhz_median=sm.get("median"))
    print(json.dumps(brief), "" if r["exit"] == 0 and "parse_error" not in r else r.get("parse_error") or r["stderr_tail"][-300:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
