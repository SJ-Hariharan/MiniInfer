# Kaggle T4 session s17 (2026-12-11): how these files got here

- Notebook: Kaggle, "GPU T4 x2" accelerator (the run uses GPU 0), cell:
  `git clone -b eng/e36-decode-attn-vec … && MEMAB_ARMS="scalar=MININFER_CUDA_DECODE_ATTN=scalar vec=MININFER_CUDA_DECODE_ATTN=vec" bash scripts/kaggle/gpu_session.sh --stages "env setup build test decattnab memab" --out /kaggle/working/s17`
- Commit under test: `896b77c74ecd56171a0b499c7fad68d028cfa4fc`, clean tree (recorded by the script in `s17/env.log`).
- Transfer: `tar cJf s17.tar.xz s17` on Kaggle, sha256 printed there
  (`f129e533089c2c8fe2ff81326b657d3c545eae02482c52c01efbb6eac2639f5d`, 32,876 bytes), printed as base64 in
  the notebook console, read back as page text, decoded here. `shasum -a 256 s17.tar.xz` here gives the
  same digest, so the archive is byte-identical. Nothing was transcribed by hand.
- `s17/` is the unpacked archive; `s17.SHA256SUMS` lists every file.

# Kaggle T4 session s18 (2026-12-11): the formal record of the release head

- Notebook: Kaggle, "GPU T4 x2" accelerator (the run uses GPU 0), started from the notebook console
  as a detached background process:
  `git clone https://github.com/SJ-Hariharan/MiniInfer && git checkout aac1c28d4ab7d5d37f9fecc8204b888ad6fb1f42 && bash scripts/kaggle/gpu_session.sh --stages 'env setup build test probe llamacpp nsys kvx memab' --kvx-ref 9baf8767c4cf4de1e44db8599f20e99de7c97a61 --out /kaggle/working/s18`
- Commits under test: MiniInfer `aac1c28` (clean tree), KVCacheX `9baf876` (clean tree, `s18/kvx/*/run-info.txt`).
  Later MiniInfer commits on the release branch change documentation only.
- Environment (`s18/env.log`): Tesla T4 (sm_75, 15360 MiB), driver 580.178.04, CUDA 13.0, nvcc 13.0.88;
  llama.cpp tag b12918 at `509468d5aa49609466d9e05e660d8c98c6d07b12` (`s18/llamacpp.log`).
- A first attempt at the same commits was lost when the Kaggle session stopped on its idle timeout
  before any file was copied; s18 is the complete second run.
- Every stage exited 0 (`s18/*.status`); KVCacheX `run_gpu_validation.sh --full`: **PASS**.
- Transfer: on Kaggle, `sha256sum` of every file in `s18/` was written to `s18/ALLFILES.SHA256SUMS`;
  then `tar cJf` of `s18/` **without** 13 large raw files: `decode.sqlite` (nsys export, 8.4 MB), the
  KVCacheX `benchmark-raw.json`, `kernel-accuracy.jsonl` and the 10 per-benchmark JSONs in
  `kvx/*/bench/`. Their summaries (`nsys.log`, `kvx/*/benchmark-summary.md`, `kvx/*/test-summary.json`,
  `kvx/*/logs/`) are included, and their sha256 values are in `s18/ALLFILES.SHA256SUMS`.
  Archive sha256 on Kaggle `e574ce2f197b4e4dfd6d17361d78e0fa3b5880e8a15395d6e7cce413e6e119b4`,
  75,580 bytes; printed as base64 in the console, read back as page text, decoded here; the digest
  here is identical, and every transferred file matches `ALLFILES.SHA256SUMS`. Nothing was transcribed.
