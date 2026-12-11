# Kaggle T4 session s17 (2026-12-11): how these files got here

- Notebook: Kaggle, "GPU T4 x2" accelerator (the run uses GPU 0), cell:
  `git clone -b eng/e36-decode-attn-vec … && MEMAB_ARMS="scalar=MININFER_CUDA_DECODE_ATTN=scalar vec=MININFER_CUDA_DECODE_ATTN=vec" bash scripts/kaggle/gpu_session.sh --stages "env setup build test decattnab memab" --out /kaggle/working/s17`
- Commit under test: `896b77c74ecd56171a0b499c7fad68d028cfa4fc`, clean tree (recorded by the script in `s17/env.log`).
- Transfer: `tar cJf s17.tar.xz s17` on Kaggle, sha256 printed there
  (`f129e533089c2c8fe2ff81326b657d3c545eae02482c52c01efbb6eac2639f5d`, 32,876 bytes), printed as base64 in
  the notebook console, read back as page text, decoded here. `shasum -a 256 s17.tar.xz` here gives the
  same digest, so the archive is byte-identical. Nothing was transcribed by hand.
- `s17/` is the unpacked archive; `s17.SHA256SUMS` lists every file.
