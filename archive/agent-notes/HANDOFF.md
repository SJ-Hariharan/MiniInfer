# Handoff (keep current; either agent resumes from here)

Last updated: 2026-12-10 by Claude, in session 5 (T4 sessions s15–s16: E34 flash prefill, E35 reverted).
Plan: [RELEASE_PLAN.md](../reports/RELEASE_PLAN.md). Full record: [ENGINEERING_LOG.md](../../ENGINEERING_LOG.md).
Benchmarks: [BENCHMARKS.md](../../BENCHMARKS.md).

## State: v0.2 release candidate (not merged, not tagged)

| repo | branch | head | PR | pins |
|---|---|---|---|---|
| KVCacheX | `kvx/release-v0.2` | `c9ca09c` (0.2.0 + docs; code as `93099f3`) | SJ-Hariharan/KVCacheX#2 → `main` | — |
| MiniInfer | `eng/release-v0.2` | see `git log` (includes E34) | SJ-Hariharan/MiniInfer#1 → `main` | KVCacheX `93099f3` |

- **Merge order, owner only:**
  1. KVCacheX #2 first, as a merge commit and not a squash, so `93099f3` stays reachable from `main`.
  2. Then MiniInfer #1.
  3. Tags only with the owner's approval.
- Local branch `eng/e32-gemv` in `Desktop/claude/mininfer` tracks the same commits as
  `eng/release-v0.2`. Push with `git push origin eng/e32-gemv:eng/release-v0.2`.
- Feature branches `eng/e33-prefill-softmax` (worktree `Desktop/claude/mininfer-e33`) and
  `eng/e34-flash-prefill` are merged into `eng/e32-gemv` and can be deleted.
- Rules:
  - Never commit `portfolio-audit.md`.
  - Author `Hariharan <171236200+SJ-Hariharan@users.noreply.github.com>`, no co-author trailer.
  - No force-push. Never push `main`.
  - In KVCacheX, leave the untracked `docs/audit-2026-12-01.md` and `results/candle-kv-variants/raw/`
    alone.

## Defaults on CUDA (each measured on the T4, each with an off switch)
| change | switch to the old path | T4 effect |
|---|---|---|
| E31 graph decode step | `MININFER_CUDA_DECODE=off` | decode gap to llama.cpp 1.8–1.9× → 1.15–1.40× |
| fused QKV / gate-up projections | `MININFER_FUSED_PROJ=0` | part of E31 |
| KVCacheX split-K attention (paged path) | `MININFER_KVX_ATTN=reference` | paged attention, KVCacheX record |
| E32 own Q8_0 GEMV, repacked weights (`q8r`) | `MININFER_CUDA_GEMV=candle` (also frees the copy) | decode Llama-3.2-1B 1.04–1.10×, SmolLM2 neutral |
| E33 fused causal prefill softmax | `MININFER_CUDA_PREFILL_SOFTMAX=candle` | prefill 1.16–1.72× at 512–2048 tokens |
| E34 flash-attention prefill (tensor-core MMA; f16 KV, head dim 64/128, sm_75+) | `MININFER_CUDA_PREFILL_ATTN=matmul` | prefill over E33 1.17–1.97× at 512–4096 tokens; peak VRAM −290 / −578 MiB |
| f16 KV cache on CUDA (owner decision 2026-12-10), so E34 runs by default | `--kv-dtype f32` | as E34; KV memory halved |

Metal and CPU have no new defaults. E30 (f16-GEMM prefill) was reverted.
The f16 default applies to MiniInfer's own caches on CUDA; CPU, Metal and the KVCacheX caches
(f32-only CUDA storage) stay f32, and scenarios that compare a KVCacheX arm use f32 for every arm
unless `--kv-dtype` is given. On the GPU only the default `contiguous` cache has run with f16 KV.

## Where things stand against llama.cpp b12918 (T4, s16, f16 KV both, so E34 runs)
- Decode: llama.cpp is 1.11–1.28× faster on SmolLM2-360M and 1.10–1.14× on Llama-3.2-1B (as in s13).
- Prefill:
  - MiniInfer is faster at 128 tokens (1.75×, 1.62×) and at 512 tokens on SmolLM2 (1.41×).
  - llama.cpp is 1.14× faster at 1024 tokens on SmolLM2, 1.56× on Llama-1B, 1.99× at 2048 (s13:
    1.8–3.3× at 1024–2048).
- Peak VRAM: MiniInfer 1063 / 2887 MiB, llama.cpp 397 / 821.
- Raw data: `results/raw/kaggle-t4-2026-12-10/s16/README.md`; E34 A/B `.../s15/README.md`.

## Test status
- **T4, MiniInfer:**
  - s16 (`8b88026`, E34 default, E35 opt-in, env unset): 16/16 CUDA tests in both modes, including
    both E34 tests; KVCacheX subsets 3/3. E35 was then reverted (its test with it): 15 tests remain,
    and the revert only removes code. Not re-run on a GPU after the revert.
  - s12 (`9a683c3`, fused forced on): 13/13 CUDA tests in both `CANDLE_DEQUANTIZE_ALL` modes;
    KVCacheX reference subsets 3/3.
  - s14 (`ea0c4e8`, previous release head, env unset): 13/13 in both modes; KVCacheX
    subsets 3/3 (`results/raw/kaggle-t4-2026-12-09/s10-s12/README.md`).
- **T4, KVCacheX:** formal record PASS at `92dd8a0`, committed in `93099f3`:
  `results/gpu-validation/tesla-t4-20261209T185215Z-92dd8a05bb03/`.
- **M1, Metal + KVCacheX, `--include-ignored`, at `ea0c4e8`:**
  - Quantized mode: 101/101.
  - f32 mode: 101/101 with `--test-threads=1`.
  - Run in parallel, the f32 mode failed 2 of the `metal_prefill` model tests with Metal
    out-of-memory, because each test loads two f32 models (see `docs/known-limitations.md`).
    No Metal code changed in this session.
- **M1, CPU:** `cargo test --release --features kvcachex` 66/66, plus fmt, clippy and
  `scripts/eng/cuda_typecheck.sh`.
- **CI:**
  - Linux, Windows and cuda-compile jobs run on every push.
  - The macOS jobs were cancelled several times on 2026-12-09 for lack of a GitHub runner, an
    external capacity problem. Re-run them with `gh run rerun <id> --failed`.
- **Test change for the owner to review (E33):** the end-to-end `cuda_fused_prefill_softmax_matches_candle`
  first used a 1e-3 × max |logit| bound in both modes. It failed with quantized weights only (0.381).
  It now uses `tests/cuda.rs`'s pre-existing same-device policy: 1e-3 with f32 weights, 3.0 with
  quantized weights. A new kernel-level test holds the kernel to 2e-6; measured 3e-8. The reasoning is
  in ENGINEERING_LOG E33.

## Kaggle notebook (`sjhariharan27/miniinfer-kvcachex-gpu-session`)
- Cells run `scripts/kaggle/gpu_session.sh --stages "<stages>" --out /kaggle/working/sN`. The clone is
  in `/tmp/w/MiniInfer`.
- Stages:
  - `env setup build test probe llamacpp nsys kvx prefill prefillab flashab combineab`.
  - `prefillab` is the E33 A/B, `flashab` the E34 A/B, `combineab` the E35 A/B; each alternates the
    arm order over `*_ROUNDS` rounds (default 3) and samples VRAM with nvidia-smi every 100 ms.
  - `NSYS_PROMPT` / `NSYS_ARGS` set the nsys decode capture's context and flags; `PREFILL_ARGS` the
    prefill capture's.
- VM files vanish with the session. Results are transcribed into
  `results/raw/kaggle-t4-2026-12-{08,09,10}/`.
- The session stops after 40 minutes idle.
- The notebook is a cross-origin iframe, so read it with screenshots or zooms only. Scrolling it from
  the browser pane often times out: print compact summaries in a new cell instead, or set a tall
  viewport (800×2600) only to read, then reset it before typing (the tall viewport opens Kaggle's
  sidebar over the cells and keystrokes go nowhere). `Esc` then `b` inserts a cell below the
  selected one.
- Before typing, check that the click landed in a cell editor, not an output. Type `!` commands on
  one line.

## Exact next actions on Windows/NVIDIA (RTX 4070 laptop; not blocking the release)
The E23 Windows numbers predate E31–E35. In a Developer PowerShell (MSVC), with CUDA 12.4–12.6, 12.8
or 12.9 (not 12.7 or 13.x):
```
git fetch origin && git checkout eng/release-v0.2
powershell -ExecutionPolicy Bypass -File scripts\windows\fetch_model.ps1
powershell -ExecutionPolicy Bypass -File scripts\windows\build_test.ps1 -Cuda -WithModel
powershell -ExecutionPolicy Bypass -File scripts\windows\bench.ps1 -Cuda -LlamaBench C:\llama-cuda\llama-bench.exe
```
- `build_test.ps1 -Cuda` runs `tests/cuda.rs` in both modes. Expect 15/15 each (13 + the 2 E34
  tests).
- `bench.ps1` reruns the E23 fair bench under the new defaults.
- For per-change A/Bs, set the switch from the defaults table to its old value in the same session,
  alternating arm order. E34 on the 4070 (sm_89), f16 KV:
  ```
  $env:MININFER_CUDA_PREFILL_ATTN='matmul'; .\target\cuda\release\mininfer.exe bench --backend cuda --model models\smollm2-360m-instruct-q8_0.gguf --tokenizer models\tokenizer.json --prompt-tokens 128,512,1024,2048,4096 --gen-tokens 16 --runs 3 --warmup 1 --max-ctx 8192 --kv-dtype f16 --out matmul_r1.json
  $env:MININFER_CUDA_PREFILL_ATTN='flash';  (same command) --out flash_r1.json
  ```
  then r2 flash first, r3 matmul first. `Remove-Item Env:MININFER_CUDA_PREFILL_ATTN` afterwards.
- KVCacheX on the same machine: `scripts/run_gpu_validation.sh --full` (Git Bash or WSL). Commit
  `results/gpu-validation/<run>/` after reading it.

## Next engineering work (after the release)
1. **Decode attention at long context (next GPU experiment, E36).** nsys at 2048 tokens (s16):
   `mi_attn_part_f16` 1.75 ms/token, as much as the Q8_0 GEMV (1.78 ms), about a third of the step.
   It moves ~84 MB of K/V per token at ~48 GB/s (15% of the T4's bandwidth): latency-bound, scalar
   2-byte loads. Plan and decision criterion: ENGINEERING_LOG E35 "Next decode target". This is where
   the context-dependent decode gap to llama.cpp (1.11× at 128 → 1.28× at 2048) comes from.
2. **CUDA prefill at 2048 tokens** (llama.cpp 1.99× ahead after E34). Profile with
   `PREFILL_ARGS="--kv-dtype f16" --stages prefill`; after E34 the quantized matmuls (`mul_mat_q` +
   stream-K fixup, ~268 ms at 2048 before E34) are expected to dominate.
3. **VRAM:** 2.7–3.5× llama.cpp's. The q8r copy is 0.36 / 1.22 GiB; the rest is Candle's allocator
   pool.
4. **Stretch goals from the brief, not started:**
   - sampling inside the graph decode (it is greedy-only);
   - f16 storage for KVCacheX CUDA (it is f32-only).
5. **Metal prefill:** 1.29–1.40× behind llama.cpp on the M1.
