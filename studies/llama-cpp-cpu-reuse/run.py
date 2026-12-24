#!/usr/bin/env python3
"""Which llama.cpp CPU settings give a token the same bits however the tokens before it were processed?

  run.py build [patched] [--dir DIR]                clone and build llama.cpp 06a0bf6 (CPU only) and probe.cpp; needs git, cmake, a C++ compiler.
                                                    `patched` adds a second build that can switch off one attention path (for `switches` and `speed`)
  run.py main  [--dir DIR] --model M.gguf --out F   the main table: about 5 minutes after the build with SmolLM2-360M on an M1
  run.py sets  [--dir DIR] --model M.gguf --out F SET...   other sets of cases: see SETS below
  run.py speed [--dir DIR] --model M.gguf --out F   what each setting costs (interleaved rounds)
  run.py table F...                                 print the tables of result files

Results are JSON lines from probe.cpp; the first line of a file names the machine, the build and the model.
"""
import argparse, json, os, platform, re, statistics, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT = HERE.parent.parent / "eval" / "ppl_corpus_v1.txt"
THREADS = min(4, os.cpu_count() or 4)  # llama.cpp's threads wait by spinning, so never ask for more than there are cores
COMMIT = "06a0bf6714f1b4192af5a0e7e777dbedd699f95b"
FLAGS = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_METAL=OFF", "-DGGML_BLAS=OFF", "-DGGML_ACCELERATE=OFF", "-DLLAMA_CURL=OFF",
         "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"]
FIVE = "hit,short rest,full hit,turn,chunk 1"


def case(label, only=FIVE, env=None, patched=False, **o):
    return {"label": label, "only": only, "env": env or {}, "patched": patched, "o": o}


SERVER = dict(unified=1)              # llama-server without -np
ONE = dict(unified=0)                 # llama-server -np 1; also llama-bench and the library's default
SETS = {
    "main": [
        case("default server", **SERVER),
        case("default, `-np 1`", **ONE),
        case("`-ub 60 -np 1`", ub=60, **ONE),
        case("`-ub 60 -np 1 -t 1`", ub=60, threads=1, **ONE),
        case("`-ub 60 -np 1`, `q8_0` K/V", ub=60, kv="q8_0", **ONE),
        case("`-ub 60 -kvu`", ub=60, **SERVER),
        case("`-ub 60 -kvu`, `q8_0` K/V", ub=60, kv="q8_0", **SERVER),
    ],
    # where the split starts, and with how many threads
    "edge": [case(f"`-ub 60 -np 1 -t {t}`, {n} tokens", "chunk 1,full hit", ub=60, threads=t, tokens=n, **ONE)
             for n, t in ((256, 4), (257, 4), (300, 1), (300, 2), (300, 3), (300, 4))],
    "every path": [case("`-ub 60 -kvu`, every path", "", ub=60, **SERVER)],
    "no flash": [case("`-fa off`, every path", "", fa=0, **SERVER), case("`-fa off -np 1`, every path", "", fa=0, **ONE)],
    "weights": [
        case("`-ub 60 -kvu --repack 0`", ub=60, repack=0, **SERVER),
        case("`--repack 0`", repack=0, **SERVER),
        case("`-fa off`", fa=0, **SERVER),
        case("`-fa off -ub 60`", fa=0, ub=60, **SERVER),
        case("`-ub 1 -kvu`", "chunk 1,hit", ub=1, **SERVER),
    ],
    # added after the review: uneven splits, and every path for the settings that had only been tried on some
    "gaps": [
        case("`-ub 60 -kvu`, all", "", ub=60, **SERVER),
        case("`-ub 60 -kvu --repack 0`, all", "", ub=60, repack=0, **SERVER),
        case("`-ub 60 -kvu --repack 0`, GGML_CPU_TILED_MM=0, all", "", ub=60, repack=0, env={"GGML_CPU_TILED_MM": "0"}, **SERVER),
        case("`-ub 1 -kvu`, all", "", ub=1, **SERVER),
        case("patched, `-ub 60 -kvu`, no two-row product, all", "", ub=60, patched=True, env={"STUDY_NO_2ROW": "1"}, **SERVER),
        case("patched, `-ub 60 -kvu --repack 0`, no two-row product, all", "", ub=60, repack=0, patched=True, env={"STUDY_NO_2ROW": "1"}, **SERVER),
    ],
    # x86: the tiled K-quant matmul of #33664 has a switch
    "tiled matmul off": [
        case("`-ub 60 -kvu`, GGML_CPU_TILED_MM=0", ub=60, env={"GGML_CPU_TILED_MM": "0"}, **SERVER),
        case("`-ub 60 -kvu --repack 0`, GGML_CPU_TILED_MM=0", ub=60, repack=0, env={"GGML_CPU_TILED_MM": "0"}, **SERVER),
    ],
    # one attention path switched off at a time, with the patched build
    "switches": [
        case("patched, all on, `-np 1`", patched=True, **ONE),
        case("patched, no tiled", patched=True, env={"STUDY_NO_TILED": "1"}, **ONE),
        case("patched, no split", patched=True, env={"STUDY_NO_SPLIT": "1"}, **ONE),
        case("patched, no tiled, no split", patched=True, env={"STUDY_NO_TILED": "1", "STUDY_NO_SPLIT": "1"}, **ONE),
        case("patched, `--repack 0`, no tiled, no split", patched=True, repack=0, env={"STUDY_NO_TILED": "1", "STUDY_NO_SPLIT": "1"}, **ONE),
        case("patched, `--repack 0`, no tiled, no split, no sgemm", patched=True, repack=0, env={"STUDY_NO_TILED": "1", "STUDY_NO_SPLIT": "1", "STUDY_NO_SGEMM": "1"}, **ONE),
        case("the same without the tiled matmul", patched=True, repack=0, env={"STUDY_NO_TILED": "1", "STUDY_NO_SPLIT": "1", "STUDY_NO_SGEMM": "1", "GGML_CPU_TILED_MM": "0"}, **ONE),
        case("patched, `-ub 60 -kvu --repack 0`, no two-row product", "chunk 1,chunk 7,full hit,turn,hit", ub=60, patched=True, repack=0, env={"STUDY_NO_2ROW": "1"}, **SERVER),
        case("the same, and no sgemm", "chunk 1,chunk 7,full hit,turn,hit", ub=60, patched=True, repack=0, env={"STUDY_NO_2ROW": "1", "STUDY_NO_SGEMM": "1"}, **SERVER),
        case("patched, reference kernels", patched=True, env={"STUDY_USE_REF": "1"}, **ONE),
    ],
}
SPEED = [
    case("default, `-np 1`", **ONE), case("default server", **SERVER), case("`-ub 60 -np 1`", ub=60, **ONE), case("`-ub 60 -kvu`", ub=60, **SERVER),
    case("`-ub 60 -kvu --repack 0`", ub=60, repack=0, **SERVER), case("`-ub 1 -kvu`", ub=1, **SERVER), case("`-fa off`", fa=0, **SERVER),
    case("patched, no tiled", patched=True, env={"STUDY_NO_TILED": "1"}, **ONE), case("patched, no split", patched=True, env={"STUDY_NO_SPLIT": "1"}, **ONE),
]


def sh(*cmd, **k):
    subprocess.run([str(c) for c in cmd], check=True, **k)


def replace(path, old, new):
    s = path.read_text()
    if s.count(old) != 1:
        sys.exit(f"{path}: expected exactly one match for {old!r}")
    path.write_text(s.replace(old, new))


def build(a):
    for name in ["llama.cpp"] + ["llama.cpp-patched"] * ("patched" in a.names):
        src = a.dir / name
        if not (src / ".git").exists():
            src.mkdir(parents=True)
            sh("git", "init", "-q", src)
            sh("git", "-C", src, "fetch", "-q", "--depth", "1", "https://github.com/ggml-org/llama.cpp", COMMIT)
            sh("git", "-C", src, "checkout", "-q", "FETCH_HEAD")
            if name.endswith("patched"):  # study only: environment variables that switch off one path at a time
                ops, cpu = src / "ggml/src/ggml-cpu/ops.cpp", src / "ggml/src/ggml-cpu/ggml-cpu.cpp"
                replace(ops, "const bool use_split_kv_path = !use_ref &&", 'const bool use_split_kv_path = !getenv("STUDY_NO_SPLIT") && !use_ref &&')
                replace(ops, "bool use_tiled = !use_ref &&", 'bool use_tiled = !getenv("STUDY_NO_TILED") && !use_ref &&')
                sgemm = src / "ggml/src/ggml-cpu/llamafile/sgemm.cpp"
                replace(src / "ggml/src/ggml-cpu/ggml-cpu.c", "if ((nr0 % 2 != 0) || (ne11 % 2 != 0)", 'if (getenv("STUDY_NO_2ROW") || (nr0 % 2 != 0) || (ne11 % 2 != 0)')
                replace(sgemm, "#include <array>\n", "#include <array>\n#include <cstdlib>\n")
                replace(sgemm, "    if (n < 2)\n        return false;", '    if (n < 2 || getenv("STUDY_NO_SGEMM"))\n        return false;')
                replace(cpu, "ctx->use_ref             = false;", 'ctx->use_ref             = getenv("STUDY_USE_REF") != nullptr;')
        out = src / "build"
        with open(a.dir / f"{name}.log", "w") as log:
            sh("cmake", "-S", src, "-B", out, *FLAGS, stdout=log, stderr=log)
            sh("cmake", "--build", out, "-j", os.cpu_count(), "--target", "llama", "llama-server", stdout=log, stderr=log)
        sh("c++", "-std=c++17", "-O2", "-I", src / "include", "-I", src / "ggml/include", HERE / "probe.cpp", "-o", out / "probe",
           "-L", out / "bin", f"-Wl,-rpath,{out / 'bin'}", "-lllama", "-lggml", "-lggml-cpu", "-lggml-base")
        print("built", out)


def cpu():
    if sys.platform == "darwin":
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    m = re.search(r"model name\s*:\s*(.*)|CPU part\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())
    named = subprocess.run("lscpu | sed -n 's/^Model name: *//p' | head -1", shell=True, capture_output=True, text=True).stdout.strip()
    return named or m[0]


def probe(a, c, *extra):
    o = {"tokens": a.tokens, "threads": THREADS, **c["o"]}
    exe = a.dir / ("llama.cpp-patched" if c["patched"] else "llama.cpp") / "build/probe"
    cmd = [exe, "--model", a.model, "--text", TEXT, *extra]
    for k, v in o.items():
        cmd += [f"--{k}", v]
    p = subprocess.run([str(x) for x in cmd], env={**os.environ, **c["env"]}, capture_output=True, text=True)
    if p.returncode:
        return [{"error": p.stderr.strip()[-300:]}]
    return [json.loads(x) for x in p.stdout.splitlines()]


def start(a):
    a.out.parent.mkdir(parents=True, exist_ok=True)
    f = open(a.out, "a")
    head = {"machine": cpu(), "arch": platform.machine(), "system": platform.system(), "llama.cpp": COMMIT[:7], "flags": " ".join(FLAGS), "model": a.model.name}
    f.write(json.dumps(head) + "\n")
    return f


def run(a, sets):
    with start(a) as f:
        for s in sets:
            for c in [c for c in SETS[s] if not a.label or c["label"] in a.label]:
                for r in probe(a, c, "--only", c["only"]):
                    f.write(json.dumps({"set": s, "label": c["label"], "env": c["env"], "patched": c["patched"], **r}) + "\n")
                f.flush()
                print("done:", c["label"], flush=True)
    show([a.out])


def mininfer(a, arm):  # f16 K/V, THREADS threads, the same prompt length and 32 decoded tokens
    out = subprocess.run([a.exact_bench, a.model, "1", str(a.tokens), arm], env={**os.environ, "RAYON_NUM_THREADS": str(THREADS)}, capture_output=True, text=True, check=True).stdout
    row = out.strip().splitlines()[-1].split(",")
    return [{"bench": 0, "prefill": float(row[3]), "decode": float(row[4]), "tokens": a.tokens}]


def speed(a):
    arms = SPEED + [case("MiniInfer"), case("MiniInfer, KVCacheX blocks")] * bool(a.exact_bench)
    arms = [c for c in arms if not a.names or c["label"] in a.names]
    with start(a) as f:
        for r in range(a.rounds):
            for i in range(len(arms)):  # rotate the order so that no setting always runs on the warmest machine
                c = arms[(i + r) % len(arms)]
                time.sleep(a.pause)
                for x in mininfer(a, "blocks-f16" if "blocks" in c["label"] else "exact") if "MiniInfer" in c["label"] else probe(a, c, "--bench", 1):
                    f.write(json.dumps({"set": "speed", "label": c["label"], "env": c["env"], "patched": c["patched"], **x, "round": r}) + "\n")
                f.flush()
    show([a.out])


def show(files, first=None):
    for path in files:
        head, rows, bench = {}, {}, {}
        for line in open(path):
            x = json.loads(line)
            if "machine" in x:
                head = x
            elif "error" in x:
                rows.setdefault((x["set"], x["label"]), {})["error"] = x["error"]
            elif "bench" in x:
                bench.setdefault(x["label"], []).append(x)
            else:
                rows.setdefault((x["set"], x["label"]), {})[x["scenario"]] = x
        print(f"\n**{head['model']} on {head['machine']}, llama.cpp {head['llama.cpp']}** (`{path}`)\n")
        if rows:
            names = [n for n in ("hit", "short rest", "full hit", "turn", "chunk 1") if any(n in v for v in rows.values())]
            other = lambda v: [k for k in v if k not in names and k not in ("cold again", "error")]
            print("| setting | tokens |", " | ".join({"hit": "prefix cached, long new part", "short rest": "prefix cached, 20 new tokens", "full hit": "whole prompt cached", "turn": "generated turn reused",
                  "chunk 1": "one token at a time"}[n] for n in names), "| attention paths one token at a time |")
            print("|---|---|" + "---|" * (len(names) + 1))
            for (_, label), v in rows.items():
                if "error" in v:
                    print(f"| {label} | | error: {v['error']} |")
                    continue
                cells = []
                for n in names:
                    r = v.get(n)
                    cells.append("" if r is None else "0 of %d" % r["rows"] if not r["logits_differ"] else
                                 "**%d of %d**, top-1 %d, first at %d" % (r["logits_differ"], r["rows"], r["top1_changed"], r["first"]))
                p = (v.get("chunk 1") or v["cold again"])["paths"]
                # the probe derives the path from the shapes, so it cannot see what the patched build switches off
                p = "see the label" if next(iter(v.values()))["env"] else ", ".join(p)
                print("|", label, "|", next(iter(v.values()))["tokens"], "|", " | ".join(cells), "|", p, "|")
                for n in other(v):
                    print(f"| — {n} | | {v[n]['logits_differ']} of {v[n]['rows']} differ |")
        if bench:
            base_label = first if first in bench else next(iter(bench))
            base = {x["round"]: x for x in bench[base_label]}
            print(f"| setting | tokens | prefill tok/s | decode tok/s | prefill / {base_label} | decode / {base_label} | rounds |")
            print("|---|---|---|---|---|---|---|")
            for label, xs in bench.items():
                med = lambda k: statistics.median(x[k] for x in xs)
                rel = lambda k: [x[k] / base[x["round"]][k] for x in xs]
                cell = lambda k: "%.2f (%.2f-%.2f)" % (statistics.median(rel(k)), min(rel(k)), max(rel(k)))
                print(f"| {label} | {xs[0]['tokens']} | {med('prefill'):.1f} | {med('decode'):.1f} | {cell('prefill')} | {cell('decode')} | {len(xs)} |")


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("command", choices=["build", "main", "sets", "speed", "table"])
p.add_argument("names", nargs="*", help="sets, result files for `table`, or labels for `speed` (default: all)")
p.add_argument("--dir", type=Path, default=HERE / "work", help="where llama.cpp is cloned and built (about 700 MB)")
p.add_argument("--model", type=Path)
p.add_argument("--tokens", type=int, default=600)
p.add_argument("--rounds", type=int, default=3)
p.add_argument("--pause", type=float, default=0, help="speed: seconds between runs, for machines that get warm")
p.add_argument("--exact-bench", type=Path, help="speed: also time MiniInfer with this build of examples/exact_bench.rs")
p.add_argument("--label", action="append", help="sets: run only the case with this label; can be repeated")
p.add_argument("--base", help="table: the setting that speeds are divided by (default: the first one)")
p.add_argument("--out", type=Path)
a = p.parse_intermixed_args()
a.dir = a.dir.resolve()
if a.command == "build":
    build(a)
elif a.command == "table":
    show(a.names, a.base)
elif not a.model or not a.out:
    sys.exit("needs --model and --out")
elif a.command == "speed":
    speed(a)
else:
    unknown = set(a.names) - set(SETS)
    if unknown:
        sys.exit(f"unknown sets {unknown}; there are {list(SETS)}")
    run(a, ["main"] if a.command == "main" else a.names)
