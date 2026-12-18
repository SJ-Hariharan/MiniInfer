#!/usr/bin/env python3
"""Self-test of the Phase III harness on synthetic inputs (no GPU needed).

    python3 scripts/eng/selftest_harness.py

Builds, under $TMPDIR: nsys SQLite files with the CUPTI table shape, an ncu `--csv --page details`
sample, nvidia-smi sample lines, engine JSON for the ladder, repctx result files; runs the real
scripts on them (nsys_decode_breakdown.py, nsys_llamacpp_decode.py, ncu_summary.py, ladder_point.py,
summarize_ladder.py, repeated_context.py summary, measured_run.py, manifest.py, and the DRY_RUN of
longctx_ladder.sh) and checks the numbers against values computed by hand.
"""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness_lib as H  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  {detail}"))
    if not cond:
        FAILS.append(name)


def close(a, b, tol=1e-6):
    return a is not None and abs(a - b) <= tol * max(1.0, abs(b))


def py(script, *args, expect=0):
    r = subprocess.run([sys.executable, os.path.join(HERE, script), *args], capture_output=True, text=True)
    if r.returncode != expect:
        print(r.stdout, r.stderr)
    return r


def make_db(path, kernels):
    """kernels: [(start, end, name)] in launch order."""
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, shortName INTEGER, demangledName INTEGER)")
    ids = {}
    for _, _, n in kernels:
        if n not in ids:
            ids[n] = len(ids) + 1
            db.execute("INSERT INTO StringIds VALUES (?, ?)", (ids[n], n))
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?)",
                   [(s, e, ids[n], ids[n]) for s, e, n in kernels])
    db.commit()
    db.close()


class Clock:
    def __init__(self):
        self.t = 0

    def k(self, name, dur, gap=100):
        s = self.t
        self.t += dur + gap
        return (s, s + dur, name)


def test_grouping():
    g = H.kernel_group
    check("group attention", g("mi_attn_part_vec_d128_g4") == "attention" and g("flash_attn_ext_vec_f16") == "attention")
    check("group gemv", g("mul_mat_vec_q4_K_q8_1_cuda1") == "GEMV" and g("mi_gemv_q8r") == "GEMV")
    check("group quantize", g("quantize_q8_1") == "quantize")
    check("group rope before norm", g("rope_norm_f32") == "rope")
    check("group norm", g("rms_norm_f32") == "norm" and g("mi_add_rmsnorm_f32") == "norm")
    check("group other", g("mi_pos_inc") == "other" and g("k_get_rows_f32") == "other")


def test_nsys_marker(tmp):
    c = Clock()
    ks = []
    for req, attn_ns in ((0, 1000), (1, 2000)):  # request 0 is the warm-up, with a different attention time
        for _ in range(40):                       # prefill kernels (more than 1.5x the 7-kernel steps)
            ks.append(c.k("mi_flash_prefill_f16_d128", 5000))
        for _ in range(5):                        # 5 decode steps; the marker ends each
            ks += [c.k("mi_attn_part_vec_d128_g4", attn_ns), c.k("mi_gemv_q8r", 3000), c.k("mi_gemv_q8r", 3000),
                   c.k("quantize_q8_1", 500), c.k("mi_rmsnorm_f32", 300), c.k("mi_attn_combine", 400),
                   c.k("mi_pos_inc", 50)]
    db = os.path.join(tmp, "mi.sqlite")
    make_db(db, ks)
    js = os.path.join(tmp, "mi.json")
    r = py("nsys_decode_breakdown.py", db, "--gen-tokens", "5", "--runs", "2", "--warmup", "1", "--json", js)
    check("nsys marker: runs", r.returncode == 0, r.stderr)
    d = json.load(open(js))
    grp = {x["group"]: x["us_per_token"] for x in d["groups"]}
    check("nsys marker: warm-up excluded (attention 2.4 us = 2000 + 400 combine)", close(grp.get("attention"), 2.4), grp)
    check("nsys marker: 4 decode steps kept", d["decode_tokens"] == 4, d["decode_tokens"])
    check("nsys marker: GEMV 6.0 us, quantize 0.5 us", close(grp["GEMV"], 6.0) and close(grp["quantize"], 0.5), grp)
    r0 = py("nsys_decode_breakdown.py", db, "--gen-tokens", "5", "--runs", "2", "--json", js)
    d0 = json.load(open(js))
    grp0 = {x["group"]: x["us_per_token"] for x in d0["groups"]}
    check("nsys marker: --warmup 0 averages both requests (attention 1.9 us)", close(grp0["attention"], 1.9), grp0)
    check("nsys marker: grouped table printed", "kernel groups" in r.stdout and "requests found: 2" in r.stdout, r.stdout[-400:])


def test_nsys_llama(tmp):
    def capture(steps):
        c, ks = Clock(), []
        for _ in range(20):
            ks.append(c.k("flash_attn_ext_f16", 100000))   # depth prefill: identical in both captures
            ks.append(c.k("mul_mat_q4_K", 50000))
        for _ in range(steps):
            ks += [c.k("flash_attn_ext_vec_f16", 5000)] * 2
            ks += [c.k("mul_mat_vec_q4_K_q8_1", 4000)] * 3
            ks += [c.k("quantize_q8_1", 500), c.k("rms_norm_f32", 300), c.k("rms_norm_f32", 300),
                   c.k("rope_norm_f32", 200), c.k("k_get_rows_f32", 100)]
        return ks
    a, b = os.path.join(tmp, "n1.sqlite"), os.path.join(tmp, "n33.sqlite")
    make_db(a, capture(1))
    make_db(b, capture(33))
    js = os.path.join(tmp, "ll.json")
    r = py("nsys_llamacpp_decode.py", "--short", a, "--long", b, "--steps", "32", "--json", js)
    check("nsys llama diff: runs", r.returncode == 0, r.stderr)
    d = json.load(open(js))
    grp = {x["group"]: x["us_per_token"] for x in d["groups"]}
    exp = {"attention": 10.0, "GEMV": 12.0, "quantize": 0.5, "norm": 0.6, "rope": 0.2, "other": 0.1}
    check("nsys llama diff: per-token groups equal the hand values (prefill cancels)",
          all(close(grp.get(k), v) for k, v in exp.items()), grp)
    check("nsys llama diff: total 23.4 us", close(d["gpu_kernel_ms_per_token"] * 1e3, 23.4), d["gpu_kernel_ms_per_token"])


NCU_CSV = '''==PROF== Connected to process 1
"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","Device","CC","Section Name","Metric Name","Metric Unit","Metric Value"
"0","11","mininfer","h","mi_attn_part_vec_d128_g4","1","7","(128, 1, 1)","(32, 512, 1)","0","7.5","GPU Speed Of Light Throughput","Duration","usecond","1,234.50"
"0","11","mininfer","h","mi_attn_part_vec_d128_g4","1","7","(128, 1, 1)","(32, 512, 1)","0","7.5","GPU Speed Of Light Throughput","DRAM Throughput","%","71.25"
"0","11","mininfer","h","mi_attn_part_vec_d128_g4","1","7","(128, 1, 1)","(32, 512, 1)","0","7.5","Occupancy","Achieved Occupancy","%","48.10"
"0","11","mininfer","h","mi_attn_part_vec_d128_g4","1","7","(128, 1, 1)","(32, 512, 1)","0","7.5","Launch Statistics","Registers Per Thread","register/thread","64"
"0","11","mininfer","h","mi_attn_part_vec_d128_g4","1","7","(128, 1, 1)","(32, 512, 1)","0","7.5","","smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio","","3.5"
"0","11","mininfer","h","mi_attn_part_vec_d128_g4","1","7","(128, 1, 1)","(32, 512, 1)","0","7.5","","smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio","","0.9"
"0","11","mininfer","h","mi_attn_part_vec_d128_g4","1","7","(128, 1, 1)","(32, 512, 1)","0","7.5","","smsp__average_warps_issue_stalled_wait_per_issue_active.ratio","","1.2"
"0","11","mininfer","h","mi_attn_part_vec_d128_g4","1","7","(128, 1, 1)","(32, 512, 1)","0","7.5","","smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio","","0.2"
"1","11","mininfer","h","mul_mat_vec_q4_K_q8_1_cuda1","1","7","(32, 4, 1)","(4096, 1, 1)","0","7.5","GPU Speed Of Light Throughput","Duration","msecond","0.2"
"1","11","mininfer","h","mul_mat_vec_q4_K_q8_1_cuda1","1","7","(32, 4, 1)","(4096, 1, 1)","0","7.5","GPU Speed Of Light Throughput","DRAM Throughput","%","83.0"
'''


def test_ncu(tmp):
    rows = H.parse_ncu_csv(NCU_CSV)
    check("ncu: two launches parsed", len(rows) == 2, rows)
    a = rows[0]
    check("ncu: duration with thousands separator (1234.5 us)", close(a.get("duration_us"), 1234.5), a)
    check("ncu: DRAM / occupancy / registers", close(a.get("dram_pct"), 71.25) and close(a.get("occupancy_pct"), 48.1) and a.get("regs") == 64, a)
    check("ncu: top 3 stall reasons in order", [s["reason"] for s in a["top_stalls"]] == ["long_scoreboard", "wait", "barrier"], a["top_stalls"])
    check("ncu: msecond converted (200 us), missing fields stay absent", close(rows[1].get("duration_us"), 200.0) and "occupancy_pct" not in rows[1], rows[1])
    p = os.path.join(tmp, "ncu.csv")
    open(p, "w").write(NCU_CSV)
    r = py("ncu_summary.py", f"mininfer_attn={p}", "--json", os.path.join(tmp, "ncu.json"))
    check("ncu_summary: table prints stalls; the launch with no occupancy shows '-'",
          r.returncode == 0 and "long_scoreboard 3.50" in r.stdout and "mul_mat_vec_q4_K" in r.stdout
          and any("mul_mat_vec" in l and " - " in l for l in r.stdout.splitlines()), r.stdout)


def test_smi_parsers():
    clk = ["2026/12/17 10:00:00.1, 1590, 5001, 69.0, 61, 0x0000000000000001",
           "2026/12/17 10:00:00.6, 1590, 5001, 70.1, 62, 0x0000000000000000",
           "2026/12/17 10:00:01.1, 1380, 5001, 71.5, 66, 0x0000000000000004",
           "2026/12/17 10:00:01.6, 1005, 5001, 72.0, 68, 0x0000000000000004"]
    c = H.parse_clock_lines(clk)
    check("clocks: idle sample excluded from stats, 3 active", c["n_samples"] == 4 and c["n_active_samples"] == 3, c)
    check("clocks: min/median/max SM 1005/1380/1590", c["sm_mhz"] == {"min": 1005.0, "median": 1380.0, "max": 1590.0}, c["sm_mhz"])
    check("clocks: sw_power_cap reported", c["throttle_nonidle_reasons_seen"] == ["sw_power_cap"], c["throttle_nonidle_reasons_seen"])
    mine, seen = H.parse_apps_lines(["1234, 800", "99, 1500", "1234, 4100", "junk"], 1234)
    check("apps: peak for the engine pid only (4100), other pid seen", mine == 4100 and seen == {1234, 99}, (mine, seen))
    mine, _ = H.parse_apps_lines(["99, 1500"], 1234)
    check("apps: pid not listed -> None (never a silent device-wide number)", mine is None)
    s = H.stats([10, 12, 11, 30, 10.5])
    check("stats: median 11, min 10, max 30, MAD 1", s["median"] == 11 and s["min"] == 10 and s["max"] == 30 and s["mad"] == 1.0, s)


def test_measured_run(tmp):
    out = os.path.join(tmp, "p.meas.json")
    r = py("measured_run.py", "--out", out, "--log", os.path.join(tmp, "p.log"), "--", sys.executable, "-c", "import time; time.sleep(0.3); print(1)")
    d = json.load(open(out))
    check("measured_run: exit 0, pid recorded, rss", r.returncode == 0 and d["exit"] == 0 and d["engine_pid"] > 0 and d["peak_rss_kib"] > 0, d)
    check("measured_run: no nvidia-smi -> method says so, no number invented",
          d["vram"]["peak_mib"] is None and ("unavailable" in d["vram"]["method"] or "no samples" in d["vram"]["method"]), d["vram"])
    r2 = py("measured_run.py", "--out", out, "--no-gpu", "--", sys.executable, "-c", "import sys; sys.exit(3)", expect=3)
    check("measured_run: engine exit code propagates", r2.returncode == 3)


def mk_bench(path, prefill, decode, prompt):
    runs = [{"prefill_tok_s": p, "decode_tok_s": d, "ttft_ms": 1000 * prompt / p, "generated_tokens": 33,
             "prompt_tokens": prompt, "kv_allocated_bytes": 1 << 30, "prefill_ms": 1.0, "decode_ms": 1.0}
            for p, d in zip(prefill, decode)]
    json.dump({"settings": {"backend": "cuda", "max_ctx": prompt + 96, "prefill_chunk": 512},
               "cases": [{"prompt_tokens": prompt, "runs": runs}]}, open(path, "w"))


def mk_llama(path, key, samples, n_prompt, n_gen, depth):
    json.dump([{"build_commit": "abc123", "build_number": 12918, "n_batch": 512, "n_ubatch": 512, "n_threads": 4,
                "type_k": "f16", "type_v": "f16", "flash_attn": True, "gpu_info": "Tesla T4", "n_prompt": n_prompt,
                "n_gen": n_gen, "n_depth": depth, "samples_ts": samples, "samples_ns": [int(1e9 / x) for x in samples],
                "avg_ts": sum(samples) / len(samples)}], open(path, "w"))


def mk_meas(path, sm=1590):
    json.dump({"exit": 0, "wall_s": 12.0, "peak_rss_kib": 4096, "engine_pid": 1,
               "vram": {"peak_mib": 7000, "peak_kind": "process", "method": "compute-apps pid match", "device_peak_mib": 7400},
               "clocks": {"n_active_samples": 10, "sm_mhz": {"min": sm - 100, "median": sm, "max": sm},
                          "throttle_nonidle_reasons_seen": []}}, open(path, "w"))


def test_ladder(tmp):
    d = os.path.join(tmp, "lad")
    os.makedirs(d)
    cases = {  # ctx: (MI prefill, MI decode, LL prefill, LL decode)
        4096: ([800, 810, 790, 805, 795], [34, 34.5, 33.8, 34.2, 34.1], [900, 905, 898, 902, 899], [36, 36.2, 35.9, 36.1, 36.0]),
        8192: ([700, 705, 695, 702, 698], [30, 30.5, 29.5, 30.2, 30.1], [701, 699, 702, 700, 703], [30.3, 30.1, 30.4, 30.2, 30.0]),
    }
    for ctx, (mp, md, lp, ld) in cases.items():
        mt = f"m_mininfer_{ctx}"
        mk_bench(os.path.join(d, mt + ".bench.json"), mp, md, ctx)
        mk_meas(os.path.join(d, mt + ".mi.meas.json"))
        open(os.path.join(d, mt + ".log"), "w").write("ok\n")
        lt = f"m_llamacpp_{ctx}"
        mk_llama(os.path.join(d, lt + ".pp.json"), "pp", lp, ctx, 0, 0)
        mk_llama(os.path.join(d, lt + ".tg.json"), "tg", ld, 0, 32, ctx)
        mk_meas(os.path.join(d, lt + ".pp.meas.json"), 1500)
        mk_meas(os.path.join(d, lt + ".tg.meas.json"), 1500)
        open(os.path.join(d, lt + ".log"), "w").write("ok\n")
        for eng, meas in (("mininfer", [f"mi={d}/{mt}.mi.meas.json"]), ("llamacpp", [f"pp={d}/{lt}.pp.meas.json", f"tg={d}/{lt}.tg.meas.json"])):
            base = os.path.join(d, f"m_{eng}_{ctx}")
            args = ["--out", base + ".json", "--engine", eng, "--model", "/x/m.gguf", "--model-sha", "ab" * 32, "--ctx", str(ctx),
                    "--prompt-tokens", str(ctx), "--gen", "32", "--reps", "5", "--warmup", "1", "--kv", "f16", "--threads", "4",
                    "--batch", "512", "--ubatch", "512", "--backend", "cpu", "--base", base, "--log", base + ".log"]
            for m in meas:
                args += ["--meas", m]
            r = py("ladder_point.py", *args)
            check(f"ladder_point {eng} {ctx}", r.returncode == 0, r.stderr)
    one = json.load(open(os.path.join(d, "m_llamacpp_4096.json")))
    check("ladder_point: llama equal-work check all true", all(one["equal_work_check"].values()), one["equal_work_check"])
    check("ladder_point: 5 reps, per-rep values and MAD kept", one["decode_tok_s"]["n"] == 5 and one["decode_tok_s"]["mad"] is not None)
    check("ladder_point: VRAM method and device-wide number recorded", one["vram"]["methods"] == ["compute-apps pid match"] and one["vram"]["device_wide_peak_mib"] == 7400, one["vram"])
    js = os.path.join(tmp, "lad_summary.json")
    r = py("summarize_ladder.py", d, "--json", js)
    check("summarize_ladder: runs", r.returncode == 0, r.stderr)
    rows = {x["ctx"]: x for x in json.load(open(js))["rows"]}
    r4 = rows[4096]
    check("summarize: 4096 decode ratio of medians 34.1/36.0", close(r4["ratio_decode"]["median"], 34.1 / 36.0), r4["ratio_decode"])
    check("summarize: 4096 ranges disjoint -> overlap false", r4["ratio_decode"]["ranges_overlap"] is False and r4["ratio_prefill"]["ranges_overlap"] is False)
    check("summarize: 8192 prefill ranges overlap -> true", rows[8192]["ratio_prefill"]["ranges_overlap"] is True, rows[8192]["ratio_prefill"])
    check("summarize: conservative range lo/hi = min/max, max/min", close(r4["ratio_decode"]["lo"], 33.8 / 36.2) and close(r4["ratio_decode"]["hi"], 34.5 / 35.9), r4["ratio_decode"])
    check("summarize: table has overlap column and n", "dec overlap" in r.stdout and "| 5/5 |" in r.stdout, r.stdout[:600])
    # a 3-rep point is flagged not primary
    p = os.path.join(d, "m_llamacpp_8192.json")
    x = json.load(open(p))
    x["decode_tok_s"] = H.stats([30.3, 30.1, 30.4])
    json.dump(x, open(p, "w"))
    r = py("summarize_ladder.py", d)
    check("summarize: n<5 flagged not primary", "n=3<5: not primary" in r.stdout, r.stdout)


def test_repctx(tmp):
    import repeated_context as R
    rows = [{"index": i, "id": f"q{i}", "prefilled_tokens": 8000 if i == 0 else 64, "reused_tokens": 0 if i == 0 else 8000,
             "ttft_ms": 9000.0 if i == 0 else 150.0, "ttft_client_ms": 9100.0 if i == 0 else 400.0, "wall_ms": 9500.0} for i in range(4)]
    a0, a1 = R.aggregate(rows), R.aggregate(rows[1:])
    check("repctx aggregate: warmup0 includes the cold request", a0["recomputed_tokens"] == 8192 and close(a0["ttft_ms_sum"], 9450.0), a0)
    check("repctx aggregate: warmup1 excludes it, client TTFT kept", a1["recomputed_tokens"] == 192 and close(a1["ttft_client_ms_sum"], 1200.0), a1)
    check("repctx pinning: branching b2t1 -> session 2; doc-rotation d1q4 -> 1; agent -> 0; shared-system i=5 -> 5",
          R.session_of("branching", "b2t1", 4) == 2 and R.session_of("doc-rotation", "d1q4", 4) == 1
          and R.session_of("agent", "turn3", 3) == 0 and R.session_of("shared-system", "q5", 5) == 5)
    d = os.path.join(tmp, "rc")
    os.makedirs(d)
    for r_ in (1, 2, 3):
        json.dump({"engine": "llama.cpp", "arm": "np3-pinned", "workload": "branching", "round": r_, "requests": rows,
                   "peak_vram_mib": 9000 + r_}, open(os.path.join(d, f"llama_8b_branching_np3-pinned_r{r_}.json"), "w"))
        json.dump({"settings": {"warmup": 0}, "peak_vram_mib": 8000,
                   "extra": {"workload": {"name": "branching"}, "arms": [{"arm": "kvcachex", "requests": [
                       {"ttft_ms": 5000.0 if i == 0 else 100.0, "prefilled_tokens": 8000 if i == 0 else 64,
                        "reused_tokens": 0 if i == 0 else 8000} for i in range(4)]}]}},
                  open(os.path.join(d, f"mi_8b_branching_kvcachex_r{r_}.json"), "w"))
    json.dump({"engine": "llama.cpp", "arm": "np1-ram", "workload": "branching", "round": 1, "skipped": "llama-server lacks --cache-ram"},
              open(os.path.join(d, "llama_8b_branching_np1-ram_r1.json"), "w"))
    js = os.path.join(tmp, "rc.json")
    r = py("repeated_context.py", "summary", d, "--json", js)
    check("repctx summary: runs, both warmup tables, skipped arm named",
          r.returncode == 0 and "warmup=0" in r.stdout and "warmup=1" in r.stdout and "SKIPPED branching llama.cpp np1-ram" in r.stdout, r.stdout + r.stderr)
    out = json.load(open(js))
    w0 = [x for x in out["variants"]["warmup0"] if x["arm"] == "llama.cpp np3-pinned"][0]
    check("repctx summary: 3 rounds aggregated", w0["rounds"] == 3 and len(w0["vram_mib"]) == 3, w0)


def test_manifest_and_dry(tmp):
    d = os.path.join(tmp, "mf")
    os.makedirs(os.path.join(d, "sub"))
    open(os.path.join(d, "a.txt"), "w").write("hello")
    open(os.path.join(d, "sub", "b.txt"), "w").write("x")
    r = py("manifest.py", d)
    m = json.load(open(os.path.join(d, "manifest.json")))
    check("manifest: sizes + sha256 of every file",
          m["files"]["a.txt"] == {"bytes": 5, "sha256": "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"}
          and "sub/b.txt" in m["files"] and r.returncode == 0, m)
    env = dict(os.environ, DRY_RUN="1", OUT=os.path.join(tmp, "dry"), TRAIN_CTX_FORCE="131072", MODELS="m.gguf:t.json",
               CTXS="32768 131072", MINIINFER="mininfer", LLAMA_BENCH="llama-bench", THREADS="4")
    r = subprocess.run(["bash", os.path.join(HERE, "longctx_ladder.sh")], capture_output=True, text=True, env=env)
    o = r.stdout
    check("dry-run: exits 0, writes nothing", r.returncode == 0 and not os.path.exists(env["OUT"]), r.stderr)
    check("dry-run: MiniInfer --runs 5 --warmup 1 --gen-tokens 33 --prefill-chunk 512 --threads 4",
          "--runs 5 --warmup 1" in o and "--gen-tokens 33" in o and "--prefill-chunk 512" in o and "--threads 4" in o, o)
    check("dry-run: llama-bench -r 5 -b 512 -ub 512 -t 4 -o json, pp then tg at depth",
          "-r 5" in o and "-b 512 -ub 512 -t 4 -o json" in o and "-p 0 -n 32 -d 32768" in o, o)
    check("dry-run: 128K gets prompt/depth 131039 on BOTH engines (131039 + 33 generated fits 131072)", o.count("131039") >= 4 and "--prompt-tokens 131039" in o and "-d 131039" in o and "--gen-tokens 33" in o, o)
    check("dry-run: engine order rotates (A,B then B,A)", "order mininfer,llamacpp" in o and "order llamacpp,mininfer" in o, o)



def test_passkey_sizing():
    """s27: 128K passkey cases asked for --max-ctx 131136 > 131072, errored cases counted as done,
    and an all-error run exited 0."""
    import json as _j, tempfile, types
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
    import passkey as P
    a = types.SimpleNamespace(margin=64, max_ctx_cap=131072)
    check("passkey: 128K max-ctx capped at the training context", P.max_ctx_for(a, 131072) == 131072)
    check("passkey: 64K max-ctx keeps its margin", P.max_ctx_for(a, 65536) == 65600)
    a.max_ctx_cap = 0
    check("passkey: no cap leaves ctx + margin", P.max_ctx_for(a, 131072) == 131136)
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        base = {"kind": "case", "engine": "mininfer", "model": "m", "kv": "int8", "filler": "corpus",
                "distractors": 4, "target_ctx": 65536, "depth": 0.5, "seed": 0, "decoy_hit": False}
        f.write(_j.dumps({**base, "pass": False, "exit": 1}) + "\n")
        f.write(_j.dumps({**base, "pass": True, "exit": 0}) + "\n")
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        P.summary(f.name)
    out = buf.getvalue()
    check("passkey: summary keeps the latest record of a case (1/1, no error)",
          " 1/1 " in out and out.strip().splitlines()[-1].split()[-1] == "0", out)

def main():
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        test_grouping()
        test_smi_parsers()
        test_nsys_marker(tmp)
        test_nsys_llama(tmp)
        test_ncu(tmp)
        test_measured_run(tmp)
        test_ladder(tmp)
        test_repctx(tmp)
        test_manifest_and_dry(tmp)
        test_passkey_sizing()
    print(f"\n{'ALL PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
