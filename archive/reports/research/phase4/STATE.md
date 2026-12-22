# STATE (durable; update before compaction / long runs)

Last updated: 2026-12-18. Orchestrator: Sonnet (Opus advisor consulted once, at orientation).

## Objective
Evidence-driven improvement of MiniInfer + KVCacheX. Research aggressively, implement selectively, benchmark rigorously, report truthfully.

## Environment (fixed constraints)
- Machine: Apple M1 Air, 8 GB RAM, ~10 GiB free disk (tierstore target 20). No NVIDIA GPU, no nvcc, **no Rust toolchain installed** (rustup present, no default toolchain).
- All T4 numbers require a Colab/Kaggle session run by the user. Output for GPU work = ready-to-run stage + "pending GPU" marker, never numbers.
- Sandbox blocks `git commit` in this worktree (`.git/worktrees/mininfer-hyg` read-only). The user declined an unsandboxed retry. **Nothing from this session is committed.** Files are on disk only.
- No merge to main, no force-push, no tags, no paid infra.

## Verified baseline
See CURRENT_BASELINE.md (s27, Colab T4). Key facts: 8B f16 decode 1.01x->0.84x of llama.cpp from 4K->64K; long-context KV-read cost per position ~1.38x llama.cpp's (wall-clock slopes, cell B; ~156 vs ~215 GB/s effective) and GEMV near parity at 4K (the nsys 1.85x attention figure is INVALID: llama.cpp figure implies 412 GB/s > T4 peak); int8 KV decode 1.6-2.9x faster than llama.cpp q8_0 at 32K-128K; E61 shared-prefix 1.4-1.64x tok/s over best llama-server arm; repeated-context sequential: llama.cpp faster; Phase II "branching 1.65x" unsupported.

## Branches
- MiniInfer `eng/v0.5-phase3` @ 091f3cd (worktree `~/Desktop/claude/mininfer-hyg`), 15 untracked s27 cell-F files (record files, uncommitted).
- KVCacheX `kvx/v0.3-kv-formats` @ 6064bdb (worktree `~/Desktop/claude/kvcachex-v03`), 1 untracked `scripts/__pycache__`.
- Other worktrees (mininfer-p3-*, -e33, -e36, -x86, kvcachex-codex/-hyg) are older; Phase III merged p3-harness/gemvk/sharedpfx into v0.5-phase3.

## Decisions
1. Baseline = s27 records, not Phase II (audit errata). 
2. P0 candidate = decode attention at long context. Evidence: parity at 4K, gap grows with context (wall-clock). Root cause NOT yet established (hypotheses in BOTTLENECK_ANALYSIS.md); next step is a same-method ncu/nsys profile of both engines on T4, not a rewrite.
3. Do not re-survey: archive/reports/research/phase3-upstream.md and docs/competitive-analysis.md are 1 day old. Research agents only for gaps.
4. KVCacheX specialization hypothesis (evidence-backed so far): shared-prefix concurrent serving under a fixed KV budget. Needs root-cause of llama `kvu` failures and a distinct-prefix control before claiming.

## Pending / blockers
- Commit s27 cell-F records + these docs (needs user OK to run git outside sandbox, or user commits).
- Install Rust toolchain (needs reserve_storage; ~1-2 GB + target dir) before any CPU-emulation kernel work.
- GPU: s28 stages: passkey 64K/128K (E62), distinct-16 control, KVCacheX `bench-formats`, branching repctx rerun, any new kernel A/B. Must copy results off VM per workload (cell D lesson).

## Agents
Haiku research agents (background): decode-attention sm_75 [DONE: nothing new for sm_75; kvasir PR#12 design matches ours at 77% peak on Ada], shared-prefix/llama-server kvu [DONE], KV-quant [DONE -> RESEARCH_DATABASE.*; nothing verified on T4].
FA_ALL_QUANTS concern (issue #24485) is LOW priority: q8_0-q8_0 FA is in the default build (phase3-upstream 1.2). Still true per the Phase II audit: the q8_0 baseline was never profiled; int8-vs-q8_0 stays 'nearest format'.
Shared-prefix finding: llama.cpp kvu arms failing at 8/16 sessions is expected (8 x ~8.6K cells = 68.6K > 49,152 pool, no cross-slot sharing) and pre-fix llama-server kills all active slots on exhaustion; PR #33562 (merged 2026-12-18, unverified) adds preemption. Rerun kvu on a build with it; np-fit remains the fair best arm meanwhile.

## Opus review (2026-12-18) outcomes
- GEMV-vs-attention attribution is OPEN (GEMV nsys time at 32K > whole 4K token). int8 claim narrowed (f16 wins where it fits; crossover ~175/153/44 tokens). E61 claim scoped (vs llama.cpp only). O3 (int8 quality at 64K+) first. S28_RUNBOOK.md written (untested). Rust install deferred.

## Resume
cd ~/Desktop/claude/mininfer-hyg && git status --short && cat archive/reports/research/phase4/STATE.md
