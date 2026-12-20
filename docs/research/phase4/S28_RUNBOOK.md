# S28 RUNBOOK (T4 session; UNTESTED here: no GPU on the authoring machine; uses only stages/flags that exist in scripts/kaggle/gpu_session.sh at 091f3cd)

Rules from the s27 loss (cell D): **one workload per cell, each with its own `--out`, each ending with `EXPORT_PRINT=1`**, and paste the EXPORT block into a file before starting the next cell. Never chain multi-hour stages.
Order = priority (Opus review): A gates attribution, B gates the int8 claim, C/D harden the KVCacheX claim.
Common prefix (adapt WORK/branch as in s27): `cd /content/MiniInfer && git checkout eng/v0.5-phase3` then `export WORK=/content/w SESSION_BUDGET=36000 EXPORT_PRINT=1`.
Clock/power log for every cell: `nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv -l 1 > $OUT_DIR/clocks.csv & CLK=$!` before, `kill $CLK` after. (Not built into the stages; nsys cells in s27 had no clock log.)

## Cell A: attribute the long-context gap (~1 h)  [resolves the GEMV-vs-attention anomaly]
Same session, same build, both engines, both depths:
```
for P in 4096 32768; do
  NSYS_MODEL=8b NSYS_PROMPT=$P NSYS_MAXCTX=$((P+128)) NSYS_ARGS="--kv-dtype f16" \
    bash scripts/kaggle/gpu_session.sh --stages env,setup,build,nsys --out /content/s28a_mi_$P
  NSYSLL_MODEL=8b NSYSLL_CTX=$P NSYSLL_KV=f16 \
    bash scripts/kaggle/gpu_session.sh --stages nsysll --out /content/s28a_ll_$P
done
```
Then `ncu` stage at NCU_CTX=32768 if counters are accessible (`NCU_CTX=32768 ... --stages ncu`). Read: does MI GEMV ms/token differ between 4K and 32K? Does llama.cpp's? Does llama.cpp's kernel total ~ wall (54 ms at 32K)? If its total still sits 10 ms under wall, the diff method is undercounting: do not use it; use ncu per-kernel durations instead.
Also register/smem counts (needs only nvcc, no GPU; standard nvcc flags, command itself untested here): `nvcc -arch=sm_75 -cubin -Xptxas -v -o /dev/null src/cuda_decode/kernels.cu 2>&1 | grep -A2 mi_attn_part_vec`. (scripts/eng/cuda_typecheck.sh is a fake-nvcc type-check helper, not a ptxas tool.) Caveat: MiniInfer compiles with NVRTC at run time, so confirm the NVRTC options match.

## Cell B: int8 quality at long context (E62) + 128K ladder at 5 reps (~3-4 h; split into B1, B2)
B1: `PASSKEY_MODELS=8b PASSKEY_KV="int8 f16" PASSKEY_CTX=65536,131072 PASSKEY_SEEDS=3 PASSKEY_LLAMA=1 bash scripts/kaggle/gpu_session.sh --stages env,setup,build,passkey --out /content/s28b1`
B2: `LADDER_MODELS=8b LADDER_CTX=131072 REPS=5 bash scripts/kaggle/gpu_session.sh --stages env,setup,build,int8ladder --out /content/s28b2` (the s27 128K point had n=3 for both engines).
Perplexity f16 vs int8 at long context: no existing stage; `kvxquality` covers ctx 512 only. TODO (needs a harness change, not written).

## Cell C: E61 controls (~2 h)
`SHAREDPFX_MODEL=8b SHAREDPFX_SESSIONS=8 SHAREDPFX_CONTROL=8 SHAREDPFX_ROUNDS=5 bash scripts/kaggle/gpu_session.sh --stages env,setup,build,sharedpfx --out /content/s28c` -> produces the distinct-prefix control that never ran in s27.
Record who wins when sharing is impossible (expect no KVCacheX advantage).

## Cell D: llama-server kvu on a build with the preemption fix (~1.5 h)
`--llama-tag master` (clone --depth 1 --branch master; the stage prints the llama.cpp HEAD; record it) with `SHAREDPFX_SESSIONS=8 SHAREDPFX_ROUNDS=5`. **First read the diff of llama.cpp PR #33562 and confirm the merge commit is in that build** (the research agent only read the PR page; merge reported 2026-12-18). Do not mix this build with the 5-rep ladders from other cells: report it as a separate arm set with its own commit.
Also check (item 4 of review): whether vLLM or SGLang can serve Llama-3.1-8B Q4/AWQ with prefix caching inside 15 GB on a T4; if yes add a third engine arm (new harness work, not written).

## Not scheduled (blocked on A's result)
Any new attention kernel; INT4/Hadamard KV prototype; Rust toolchain install.
