#!/usr/bin/env bash
# Context-length ladder, MiniInfer vs llama.cpp, one process per (engine, model, context), with
# each engine process's own GPU memory sampled by nvidia-smi every 100 ms (CUDA) or the peak
# footprint from /usr/bin/time -l (macOS). Resumable: a point whose result file exists is skipped,
# so a killed run (Kaggle idle timeout, OOM-killed VM) continues where it stopped.
#
#   OUT=dir BACKEND=cuda|metal|cpu MINIINFER=path LLAMA_BENCH=path \
#   MODELS="a.gguf:tok.json b.gguf:tok.json" CTXS="4096 8192 16384 32768 65536" \
#   [GEN=32] [KV=f16] [MI_ENV="VAR=VAL ..."] [MI_ARGS="--cache kvcachex"] [ENGINES="mininfer llamacpp"] \
#   scripts/eng/longctx_ladder.sh
# KV=int8 is MiniInfer's int8-absmax-token-head (one f32 scale per head_dim vector: 8.25 bits per
# value at d = 128). llama.cpp has no such format; LLAMA_KV=q8_0 (blocks of 32 with an f16 scale,
# 8.5 bits per value) is its nearest one. Such rows are a NEAREST-FORMAT comparison, not an
# identical one, and the result JSON records both formats.
#
# A point that fails is not retried at a smaller size and not hidden: its JSON records the exit
# code and the stderr tail (OOM, context limit, kernel error) so the failure mechanism is kept.
# Equivalence: same GGUF, same prompt length, f16 KV on both engines by default (KV=f16), flash
# attention on in llama.cpp (-fa 1), full offload (-ngl 99), one GPU (CUDA_VISIBLE_DEVICES).
set -uo pipefail
OUT="${OUT:?OUT=dir}"; BACKEND="${BACKEND:-cuda}"; GEN="${GEN:-32}"; KV="${KV:-f16}"; export KV
MINIINFER="${MINIINFER:-target/cuda/release/mininfer}"; LLAMA_BENCH="${LLAMA_BENCH:-llama-bench}"
CTXS="${CTXS:-4096 8192 16384 32768}"; ENGINES="${ENGINES:-mininfer llamacpp}"
mkdir -p "$OUT"
# Peak RSS of the engine process: GNU time -v (Linux) or BSD time -l (macOS), when installed.
TIMECMD=()
if [ -x /usr/bin/time ]; then
  if /usr/bin/time -v true >/dev/null 2>&1; then TIMECMD=(/usr/bin/time -v); else TIMECMD=(/usr/bin/time -l); fi
fi

sampler_start() { # file
  if [ "$BACKEND" = cuda ] && command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits -lms 100 >"$1" 2>/dev/null &
    echo $!
  else
    echo ""
  fi
}

peak_of() { # sampler file, pid -> MiB used by that pid (max over samples), else max over all
  python3 - "$1" "$2" <<'EOF'
import sys
f, pid = sys.argv[1], sys.argv[2]
mine, any_ = 0, 0
for line in open(f, errors="replace"):
    p = [x.strip() for x in line.split(",")]
    if len(p) != 2 or not p[1].isdigit():
        continue
    v = int(p[1]); any_ = max(any_, v)
    if p[0] == pid:
        mine = max(mine, v)
print(mine or any_)
EOF
}

run_point() { # engine model tok ctx
  local eng=$1 model=$2 tok=$3 ctx=$4 tag res log smp spid pid rc t0
  tag="$(basename "$model" .gguf)_${eng}_${ctx}"
  res="$OUT/$tag.json"; log="$OUT/$tag.log"; smp="$OUT/$tag.vram"
  [ -s "$res" ] && { echo "skip $tag (done)"; return 0; }
  spid=$(sampler_start "$smp")
  t0=$(date +%s)
  if [ "$eng" = mininfer ]; then
    local tokarg=(); [ -n "$tok" ] && tokarg=(--tokenizer "$tok")
    # shellcheck disable=SC2086
    # Positions: ctx + GEN plus a margin, capped at the training context (s20: 128K points asked
    # for 131168 > 131072 and failed). At the cap the prompt shrinks by GEN (32 of 131072
    # tokens); the bench JSON records prompt_tokens.
    local maxc=$((ctx + GEN + 64)) prompt=$ctx
    if [ -n "${TRAIN_CTX:-}" ] && [ "$maxc" -gt "$TRAIN_CTX" ]; then
      maxc=$TRAIN_CTX; [ $((prompt + GEN)) -gt "$maxc" ] && prompt=$((maxc - GEN))
    fi
    env ${MI_ENV:-} "${TIMECMD[@]}" "$MINIINFER" bench --model "$model" "${tokarg[@]}" --backend "$BACKEND" \
      --max-ctx "$maxc" --kv-dtype "$KV" --prompt-tokens "$prompt" --gen-tokens "$GEN" ${MI_ARGS:-} \
      --runs 1 --warmup 0 --out "$OUT/$tag.bench.json" >"$log" 2>&1 &
  else
    local ngl=99; [ "$BACKEND" = cpu ] && ngl=0
    local lkv="${LLAMA_KV:-$KV}"
    ( "$LLAMA_BENCH" -m "$model" -p "$ctx" -n 0 -r 1 -ngl $ngl -fa 1 -ctk "$lkv" -ctv "$lkv" -o json \
        >"$OUT/$tag.pp.json" &&
      "$LLAMA_BENCH" -m "$model" -p 0 -n "$GEN" -d "$ctx" -r 1 -ngl $ngl -fa 1 -ctk "$lkv" -ctv "$lkv" -o json \
        >"$OUT/$tag.tg.json" ) >"$log" 2>&1 &
  fi
  pid=$!
  wait $pid; rc=$?
  [ -n "$spid" ] && kill "$spid" 2>/dev/null
  local peak=""; [ -n "$spid" ] && peak=$(peak_of "$smp" "$pid")
  python3 - "$res" "$eng" "$model" "$ctx" "$rc" "$(( $(date +%s) - t0 ))" "${peak:-}" "$log" "$OUT/$tag" <<'EOF'
import json, sys, os, re
res, eng, model, ctx, rc, wall, peak, log, base = sys.argv[1:]
r = {"engine": eng, "model": os.path.basename(model), "ctx": int(ctx), "exit": int(rc),
     "wall_s": int(wall), "gpu_mib_peak": int(peak) if peak else None,
     "kv": ((os.environ.get("LLAMA_KV") or os.environ.get("KV", "f16")) if eng == "llamacpp"
            else os.environ.get("KV", "f16")),
     "mi_args": os.environ.get("MI_ARGS", "") if eng == "mininfer" else None}
txt = open(log, errors="replace").read()
r["stderr_tail"] = txt[-2500:] if int(rc) else txt[-600:]
m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", txt)
if m: r["peak_rss_mib"] = int(m.group(1)) // 1024
m = re.search(r"(\d+)\s+peak memory footprint", txt)
if m: r["peak_footprint_mib"] = int(m.group(1)) // (1 << 20)
try:
    if eng == "mininfer":
        b = json.load(open(base + ".bench.json"))
        c = b["cases"][0] if "cases" in b else b
        r["mininfer"] = {k: c.get(k) for k in ("ttft_ms", "prefill_tok_s", "decode_tok_s", "itl_ms",
                                                "kv_allocated_bytes", "peak_rss_bytes") if k in c}
        r["mininfer_raw"] = c
    else:
        pp = json.load(open(base + ".pp.json")); tg = json.load(open(base + ".tg.json"))
        r["llamacpp"] = {"prefill_tok_s": pp[0]["avg_ts"], "decode_tok_s": tg[0]["avg_ts"],
                         "build": pp[0].get("build_commit"), "gpu_info": pp[0].get("gpu_info")}
except Exception as e:  # keep the failure, do not hide it
    r["parse_error"] = repr(e)
json.dump(r, open(res, "w"), indent=1)
print(json.dumps({k: r.get(k) for k in ("engine", "model", "ctx", "exit", "gpu_mib_peak")}),
      r.get("mininfer") or r.get("llamacpp") or r["stderr_tail"][-300:])
EOF
}

for mt in $MODELS; do
  model="${mt%%:*}"; tok="${mt#*:}"; [ "$tok" = "$mt" ] && tok=""
  [ -f "$model" ] || { echo "missing $model"; continue; }
  TRAIN_CTX=""
  if [[ " $ENGINES " == *" mininfer "* ]]; then
    TRAIN_CTX=$("$MINIINFER" info --model "$model" 2>/dev/null |
      python3 -c "import json,sys; print(json.load(sys.stdin)['config']['train_ctx'])" 2>/dev/null || true)
    # Prime once per model (s20's first point ran while kernels JIT-compiled: 44.7 ms/token
    # decode against 8 ms at the next point). Not measured, not recorded as a point.
    tokarg=(); [ -n "$tok" ] && tokarg=(--tokenizer "$tok")
    # shellcheck disable=SC2086
    env ${MI_ENV:-} "$MINIINFER" bench --model "$model" "${tokarg[@]}" --backend "$BACKEND" --max-ctx 1024 \
      --kv-dtype "$KV" --prompt-tokens 512 --gen-tokens 8 ${MI_ARGS:-} --runs 1 --warmup 0 \
      --out "$OUT/.prime.json" >"$OUT/.prime_$(basename "$model" .gguf).log" 2>&1 || true
  fi
  for ctx in $CTXS; do
    for eng in $ENGINES; do run_point "$eng" "$model" "$tok" "$ctx"; done
  done
done
