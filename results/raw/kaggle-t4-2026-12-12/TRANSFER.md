# Kaggle T4 session s19 (2026-12-12): the first single-GPU record (E38–E40)

- Notebook: Kaggle, "GPU T4 x2" accelerator. Since E38 every engine runs with `CUDA_VISIBLE_DEVICES=0`
  (recorded in each `fair_bench*/fair_*/summary.md` and in each MiniInfer record's `settings`); llama.cpp
  reports `gpu_info: "Tesla T4"` (one device) in every record. Started from the notebook console as a
  detached background process:
  `git clone https://github.com/SJ-Hariharan/MiniInfer && git checkout 6945525cd438b17119bcb6cce62fa6c1f6c8cd66 && MEMAB_ARMS='auto= q8r=MININFER_CUDA_GEMV=q8r q8=MININFER_CUDA_GEMV=q8' bash scripts/kaggle/gpu_session.sh --stages 'env setup build test llamacpp memab kvx' --kvx-ref main --out /kaggle/working/s19`
- Commits under test: MiniInfer `6945525` (`dirty=0`, `s19/env.log`; it pins KVCacheX `93099f3`), and for
  the KVCacheX validation stage KVCacheX `main` = `f5d4523` (the v0.2 merge commit, clean tree,
  `s19/kvx/*/run-info.txt`). llama.cpp `509468d` (b12918, `s19/llamacpp.log`), the same build as s18.
  Later MiniInfer commits on `eng/v0.3` change tests, docs and records only.
- Environment (`s19/env.log`): 2× Tesla T4 (sm_75, 15360 MiB), driver 580.178.04, CUDA 13.0; the run uses GPU 0.
- A first launch of this session was started twice by mistake (a re-run cell); the second launch deleted
  the first one's work directory. All processes were stopped, `/kaggle/working/s19*` removed, and the
  session relaunched once; this record is that single relaunch.
- Every stage exited 0 (`s19/*.status`): build 1059 s, test 116 s, llamacpp 2268 s, memab 340 s, kvx 1330 s.
  CUDA tests: 17 + 3 passed in each of `CANDLE_DEQUANTIZE_ALL=0` and `=1`, including
  `gemv_auto_repacks_only_into_spare_memory`. KVCacheX `run_gpu_validation.sh --full`: **PASS**.
- Transfer: on Kaggle, `sha256sum` of every file in `s19/` was written to `s19/ALLFILES.SHA256SUMS`
  (189 files); then `tar cJf` of `s19/` **without** 12 raw KVCacheX files (`kvx/*/bench/*.json`,
  `benchmark-raw.json`, `kernel-accuracy.jsonl`); their summaries (`kvx/*/benchmark-summary.md`,
  `test-summary.json`, `logs/`) are included and their digests are in `ALLFILES.SHA256SUMS`.
  Archive sha256 on Kaggle `33b5153f23b4ff86fa2c7b647c3fd2319d5e0d576122af1a0580fcfd6470787e`,
  61,348 bytes; printed as base64 in the notebook console, read back as page text, decoded here. The
  digest here is identical and all 177 transferred files match `ALLFILES.SHA256SUMS`. Nothing was
  transcribed by hand. `s19.SHA256SUMS` lists every file as unpacked here.
- Summaries: `s19/fair_bench*/fair_*/summary.md` (MiniInfer vs llama.cpp, one GPU each),
  `s19/memab.log` (GEMV auto / q8r / q8 A/B, both models), `s19/kvx/*/benchmark-summary.md`.
