# Kaggle CPU session c1 (2026-12-11): the CPU record of the release head

- Notebook: Kaggle, CPU (no accelerator): 4 vCPUs, Intel Xeon @ 2.20 GHz (AVX2), 31 GB RAM
  (`c1/env.log`). Started from the notebook console as a detached background process:
  `MEMAB_ROUNDS=3 MEMAB_ARMS='untiled=MININFER_CPU_PREFILL_TILE_MB=0 default=' bash scripts/kaggle/cpu_session.sh --kvx-ref 9baf8767c4cf4de1e44db8599f20e99de7c97a61 --out /kaggle/working/c1`
  (default stages: env setup build test memab llamacpp kvx).
- Commits under test: MiniInfer `aac1c28d4ab7d5d37f9fecc8204b888ad6fb1f42` (`dirty=0`, `c1/env.log`),
  KVCacheX `9baf876` (`c1/kvx.log`); llama.cpp `509468d` (b12918, `c1/llamacpp.log`).
  Later MiniInfer commits on the release branch change documentation and records only.
- Every stage exited 0 (`c1/*.status`): build 758 s, test 1016 s, memab 21,385 s, llamacpp 2383 s, kvx 382 s.
  The kvx stage is KVCacheX's CPU test suite plus a reduced `kvx report` (synthetic scheduler simulation, labelled REDUCED in `c1/kvx_report/REPORT.md`).
- Transfer: on Kaggle, `sha256sum` of every file in `c1/` was written to `c1/ALLFILES.SHA256SUMS`, then
  `tar cJf c1.tar.xz c1` (nothing excluded), sha256 printed there
  (`9a544dcc79eb90acb194e882f0a314efe2eeb712be27f42080820d7ad5024823`, 45,648 bytes), printed as base64
  in the notebook console, read back as page text and decoded here. `shasum -a 256 c1.tar.xz` here gives
  the same digest, and all 117 files match `c1/ALLFILES.SHA256SUMS`. Nothing was transcribed by hand.
- Summaries: `python3 scripts/eng/summarize_mem_ab.py c1/memab_<model>` and `c1/fair_bench/*/summary.md`.
