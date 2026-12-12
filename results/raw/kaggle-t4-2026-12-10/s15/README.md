# Kaggle T4 session s15 (2026-12-10): E34 flash prefill attention A/B

Kaggle "GPU T4 x2" VM, one Tesla T4 used (`CUDA_VISIBLE_DEVICES` unset → device 0), CUDA 13.0 image.
**Transcribed from the notebook output; the VM files (`/kaggle/working/s15/`, `s15.tgz`) were not
downloaded.** This is a transcribed record, not a formal one.

- MiniInfer `8622fed` (branch `eng/e34-flash-prefill`), built by `gpu_session.sh --stages build`.
  Defaults otherwise: graph decode, fused projections, q8r GEMV, fused prefill softmax (the matmul
  arm uses it).
- Command: `scripts/kaggle/gpu_session.sh --stages "build test flashab" --out /kaggle/working/s15`.
- `flashab` = `env_ab fab MININFER_CUDA_PREFILL_ATTN "matmul flash"`: for each of 3 rounds, both
  models, both arms, one `mininfer bench --backend cuda --prompt-tokens 128,512,1024,2048,4096
  --gen-tokens 16 --runs 3 --warmup 1 --max-ctx 8192 --kv-dtype f16` process per arm. Arm order is
  matmul→flash in rounds 1 and 3 and flash→matmul in round 2. Prefill runs in 512-token chunks.
- Cells: (prefill tok/s, TTFT ms, decode tok/s), each the median of 3 runs, per round r1 / r2 / r3.
- Peak VRAM: max of `nvidia-smi --query-gpu=memory.used -lms 100` over the process, max over rounds.
  The 4096-token case sets it.

## Tests (stage `test`, both modes of the script)

- `cuda_flash_prefill_kernel_matches_host_reference ... ok` in both modes.
- `cuda_flash_prefill_matches_matmul_prefill ... FAILED` in both modes: the panic was the
  `assert!(ids.len() >= n)` in the test's `prompt()` helper (n = 200; the fixture prompt has ~150
  tokens). That is a bug in the test, not a numerical failure. Fixed in `8b88026` (140 tokens,
  chunks 80 + 60); re-run in s16.
- 14 passed, 1 failed per mode; the KVCacheX subset passed 3/3 per mode.

## SmolLM2-360M (Q8_0)

| prompt | flash r1 / r2 / r3 | matmul r1 / r2 / r3 |
|---:|---|---|
| 128 | (8064, 15.9, 229.5) (7611, 16.8, 220.5) (7589, 16.9, 222.2) | (7529, 17.0, 232.8) (6958, 18.4, 221.8) (5954, 21.5, 205.0) |
| 512 | (11893, 43.1, 211.2) (11735, 43.6, 207.0) (11312, 45.3, 199.2) | (8954, 57.2, 209.4) (8692, 58.9, 203.9) (8365, 61.2, 201.3) |
| 1024 | (10641, 96.2, 194.9) (10383, 98.6, 192.4) (9858, 103.9, 187.1) | (7564, 135.4, 197.2) (7260, 141.0, 192.4) (7056, 145.1, 186.0) |
| 2048 | (9640, 212.4, 176.3) (9470, 216.3, 173.8) (8937, 229.2, 168.3) | (6095, 336.0, 176.8) (5871, 348.8, 171.1) (5690, 359.9, 168.1) |
| 4096 | (8507, 481.5, 137.7) (8270, 495.3, 135.6) (7836, 522.7, 130.5) | (4399, 931.0, 139.1) (4206, 973.9, 134.2) (4073, 1005.8, 132.1) |

Peak VRAM: flash 1287 MiB, matmul 1577 MiB.

## Llama-3.2-1B-Instruct (Q8_0)

| prompt | flash r1 / r2 / r3 | matmul r1 / r2 / r3 |
|---:|---|---|
| 128 | (5561, 23.0, 143.0) (5377, 23.8, 141.3) (5153, 24.8, 140.3) | (5230, 24.5, 144.1) (4947, 25.9, 141.4) (4885, 26.2, 140.0) |
| 512 | (5940, 86.2, 137.6) (5635, 90.9, 135.7) (5438, 94.2, 133.1) | (5069, 101.0, 138.0) (4772, 107.3, 135.6) (4592, 111.5, 133.9) |
| 1024 | (5592, 183.1, 131.2) (5340, 191.8, 129.6) (5195, 197.1, 128.0) | (4578, 223.7, 131.6) (4353, 235.3, 129.2) (4221, 242.6, 127.3) |
| 2048 | (5314, 385.4, 120.8) (5073, 403.7, 118.7) (4910, 417.1, 117.5) | (3988, 513.6, 121.2) (3777, 542.2, 118.5) (3660, 559.6, 116.6) |
| 4096 | (4863, 842.4, 105.3) (4655, 879.9, 103.3) (4551, 900.1, 101.2) | (3122, 1311.9, 106.4) (2964, 1381.9, 102.7) (2844, 1440.2, 100.8) |

Peak VRAM: flash 3111 MiB, matmul 3689 MiB.

## Same-round ratios, flash / matmul (r1 / r2 / r3)

| model | prompt | prefill tok/s | TTFT (matmul / flash) | decode tok/s |
|---|---:|---|---|---|
| SmolLM2 | 128 | 1.07 / 1.09 / 1.27 | 1.07 / 1.10 / 1.27 | 0.986 / 0.994 / 1.084 |
| SmolLM2 | 512 | 1.33 / 1.35 / 1.35 | 1.33 / 1.35 / 1.35 | 1.009 / 1.015 / 0.990 |
| SmolLM2 | 1024 | 1.41 / 1.43 / 1.40 | 1.41 / 1.43 / 1.40 | 0.988 / 1.000 / 1.006 |
| SmolLM2 | 2048 | 1.58 / 1.61 / 1.57 | 1.58 / 1.61 / 1.57 | 0.997 / 1.016 / 1.001 |
| SmolLM2 | 4096 | 1.93 / 1.97 / 1.92 | 1.93 / 1.97 / 1.92 | 0.990 / 1.010 / 0.988 |
| Llama-1B | 128 | 1.06 / 1.09 / 1.05 | 1.07 / 1.09 / 1.06 | 0.992 / 0.999 / 1.002 |
| Llama-1B | 512 | 1.17 / 1.18 / 1.18 | 1.17 / 1.18 / 1.18 | 0.997 / 1.001 / 0.994 |
| Llama-1B | 1024 | 1.22 / 1.23 / 1.23 | 1.22 / 1.23 / 1.23 | 0.997 / 1.003 / 1.005 |
| Llama-1B | 2048 | 1.33 / 1.34 / 1.34 | 1.33 / 1.34 / 1.34 | 0.997 / 1.002 / 1.008 |
| Llama-1B | 4096 | 1.56 / 1.57 / 1.60 | 1.56 / 1.57 / 1.60 | 0.990 / 1.006 / 1.004 |

## Reading

- Flash wins prefill in every round at every length ≥ 512 on both models, by more than the
  round-to-round spread (which is ≤ 10%, and moves both arms together). The gain grows with
  context because the matmul path's score tensor grows as O(s·L) per head and flash does not
  materialise it: SmolLM2 1.33× → 1.93-1.97×, Llama-1B 1.17× → 1.56-1.60×.
- At 128 tokens the gain is small (1.05-1.09×); SmolLM2 r3's 1.27× comes from a slow matmul run
  (5954 vs 6958-7529 in the other rounds), so it is not counted.
- Decode is unchanged (ratios 0.986-1.016 except the same noisy SmolLM2-128 r3), as expected: E34
  only replaces the s > 1 attention path.
- Peak VRAM falls by 290 MiB (SmolLM2) and 578 MiB (Llama-1B) at the 4096-token peak.
- Both arms slow down from r1 to r3 (thermal or clock drift on the shared VM). Comparisons are
  within a round only.
- Scope: one T4, two small Q8_0 models, f16 KV only (flash needs f16 KV; with the CLI default
  `--kv-dtype f32` the matmul path still runs). Not a general claim about other GPUs or models.
