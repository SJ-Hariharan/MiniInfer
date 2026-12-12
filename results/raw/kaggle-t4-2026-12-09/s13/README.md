# Kaggle T4 session s13 (2026-12-09 20:45 UTC): llama.cpp fair bench after E32 + E33

Same VM as s9-s12 (Tesla T4, CUDA 13.0, driver 580.178.04). Transcribed from the notebook output;
VM files were not downloaded.

- MiniInfer `9a683c3` with `MININFER_CUDA_PREFILL_SOFTMAX=fused` set. That is the CUDA default from
  `cb457b9`; the code is otherwise the same as the release head. Other settings were the CUDA defaults:
  graph decode, fused projections, q8r GEMV.
- llama.cpp `b12918` (`509468d5aa49609466d9e05e660d8c98c6d07b12`), built with CUDA.
- Command (`gpu_session.sh --stages llamacpp`): `scripts/fair_bench.py --prompts 128,512,1024,2048
  --gen 64 --runs 3 --rounds 2 --cooldown 5`. Llama-3.2-1B ran with `--prompts 128,1024 --rounds 1`.
  Both engines used f16 KV.
- Cells: median (min-max) over n runs.

| model | prompt | engine | n | prefill tok/s | decode tok/s | TTFT ms | peak RSS MiB | peak VRAM MiB | GPU util % |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-360M | 128 | llama.cpp | 6 | 4863.8 (4072.5-5142.8) | 279.52 (273.07-280.16) | 26.3 (24.9-31.4) | 745 | 397 | 45 |
| SmolLM2-360M | 128 | MiniInfer | 6 | 7622.2 (7525.2-7645.5) | 251.46 (250.41-251.62) | 16.8 (16.7-17.0) | 532 | 1161 | 97 |
| SmolLM2-360M | 512 | llama.cpp | 6 | 8677.4 (8336.1-8768.0) | 273.11 (270.24-273.41) | 59.0 (58.4-61.4) | 745 | 397 | 45 |
| SmolLM2-360M | 512 | MiniInfer | 6 | 9150.9 (9069.5-9210.9) | 235.37 (233.10-236.06) | 56.0 (55.6-56.5) | 532 | 1161 | 97 |
| SmolLM2-360M | 1024 | llama.cpp | 6 | 13894.3 (11369.4-15787.4) | 265.39 (261.82-266.02) | 73.7 (64.9-90.1) | 745 | 397 | 45 |
| SmolLM2-360M | 1024 | MiniInfer | 6 | 7831.6 (7757.7-7911.9) | 219.56 (218.72-220.29) | 130.8 (129.4-132.0) | 532 | 1161 | 97 |
| SmolLM2-360M | 2048 | llama.cpp | 6 | 20564.8 (19558.3-21240.1) | 250.21 (244.12-250.80) | 99.6 (96.4-104.7) | 745 | 397 | 45 |
| SmolLM2-360M | 2048 | MiniInfer | 6 | 6308.8 (6236.0-6414.9) | 194.76 (193.93-195.18) | 324.6 (319.3-328.4) | 532 | 1161 | 97 |
| Llama-3.2-1B | 128 | llama.cpp | 3 | 3422.2 (3195.2-3432.9) | 166.04 (164.41-166.06) | 37.4 (37.3-40.1) | 1691 | 821 | 36 |
| Llama-3.2-1B | 128 | MiniInfer | 3 | 5257.2 (5225.2-5306.7) | 150.64 (150.16-150.69) | 24.3 (24.1-24.5) | 672 | 2953 | 0 |
| Llama-3.2-1B | 1024 | llama.cpp | 3 | 9491.8 (7392.0-10198.8) | 161.69 (160.84-161.77) | 107.9 (100.4-138.5) | 1691 | 821 | 36 |
| Llama-3.2-1B | 1024 | MiniInfer | 3 | 4770.9 (4757.0-4772.7) | 140.92 (140.88-141.27) | 214.6 (214.6-215.3) | 672 | 2953 | 0 |

- **Ratios, llama.cpp / MiniInfer:**
  - decode: 1.11, 1.16, 1.21, 1.28 (SmolLM2) and 1.10, 1.15 (Llama). These match s9b, as expected,
    since E33 does not touch decode.
  - prefill: SmolLM2 0.64, 0.95, 1.77, 3.26; Llama 0.65, 1.99. MiniInfer is ahead at 128 tokens, and at
    512 tokens on SmolLM2.
  - s9b, before E33: llama.cpp was 1.2× at 512 and 2.4-5.5× at 1024-2048.
- **Peak VRAM:** 1161 / 2953 MiB, against 1321 / 3145 in s9b. This is consistent with the fused kernel
  no longer allocating the scaled, masked and softmax copies of the score tensor. Not profiled.
- **GPU util:** the 0 for MiniInfer on Llama is what the utilisation sampler recorded. It has not been
  investigated, and no claim is made from it.
