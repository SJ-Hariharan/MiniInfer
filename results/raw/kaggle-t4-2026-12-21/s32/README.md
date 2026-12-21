# s32: Kaggle T4, run 386056504 (notebook38ab00bb85 version 9), 2026-12-21

- Clone at start: `9ace97e`. Code is identical to 6e53ae5; 9ace97e changes records only.
- Stages: env, setup, build, dbg, sharedpfx.
- "Successfully ran in 5060.2 s". Stage exits: env 0, setup 0, build 0 (1082 s), **dbg 1**, **sharedpfx 1** (the xInfer arm failed).
- Byte copies in this folder, each with a sha256 equal to the run manifest's:

| file | bytes | sha256 |
|---|---|---|
| `sharedpfx_summary.txt` | 1545 | b9edb4ea06a81cdea78f785d29cfe5ac71b9498bb6e7019b35d30a3ef57ee84e |
| `dbg/batched_m1_default.log` | 8078 | f4ba99bbace2027d2215bd1fa0d59b1309d32bbaab92bcbd23cccd3d83806e43 |

These files were verified against the manifest in the browser but not copied:

| file | bytes | sha256 |
|---|---|---|
| `dbg/batched_m0_default.log` | 11861 | cdb2fe443edebb542585bc8c8c5017558c01ebb21f3f04831b6f3eca6c7fd0a7 |
| `sharedpfx/xinfer_shared-8_xinfer_r1.server.log` | 18021 | c685fbff79e2d545b112505e8dba581208d32414c3ff342f0654adae4245b95a |

## dbg: the f16 pool gap, with diagnostics

Test: `kvx::cuda_kvcachex_batched_decode_matches_per_sequence` with `CANDLE_DEQUANTIZE_ALL=1`, default kernels. The assertion is unchanged, and the test fails again on F16 sequence 0: 2.958e-3 > 1e-3.

The new per-step diagnostics cover every f16 sequence. The table gives the maximum over 7 steps. "ref" is the f32-pool per-sequence run of the same prompts and tokens.

| f16 seq | \|batched − per-seq\| | \|batched − ref\| | \|per-seq − ref\| | batched/per-seq error | gap / per-seq error |
|---|---|---|---|---|---|
| 0 | 2.96e-3 | 1.30e-2 | 1.44e-2 | 0.90 | 0.21 |
| 1 | 3.88e-3 | 1.70e-2 | 1.43e-2 | 1.19 | 0.27 |
| 2 | 3.01e-3 | 1.09e-2 | 1.18e-2 | 0.92 | 0.26 |
| 3 | 1.66e-3 | 1.68e-2 | 1.65e-2 | 1.02 | 0.10 |
| 4 | 4.49e-3 | 1.12e-2 | 1.10e-2 | 1.02 | 0.41 |
| 5 | 2.61e-3 | 1.06e-2 | 1.10e-2 | 0.96 | 0.24 |
| 6 | 1.54e-3 | 1.13e-2 | 1.15e-2 | 0.98 | 0.13 |

**Reading:**
- Storing K/V in f16 moves the logits by 0.5–1.7e-2 on either path.
- The batched-vs-per-seq gap is 10–41% of that.
- The batched path is no farther from the f32 result than the per-sequence path: ratio 0.90–1.19.
- The gap grows over the steps (seq 0: 4.5e-4 → 3.0e-3). That fits small differences being re-rounded into the f16 cache at every step.
- The f32 pool has no rounding step. There the gap is 1.1–2.8e-5 at every step.
- So the 1e-3 bound is tighter than f16 storage's own error. The evidence points to rounding amplification, not a kernel defect.
- An E34-style criterion (batched error vs the reference ≤ 1.5 × per-seq error + bound) would pass all seven sequences. **That change is the owner's decision and is not made.** The int8 pool did not run in this mode because the test panics first.

`CANDLE_DEQUANTIZE_ALL=0`, default kernels: pass. All three pools, gaps 0–0.75 against a bound of 3. Argmax disagreements only at near-ties (margins 0.098, 0.0075, 7.8e-5).

## sharedpfx: shared-8, 3 rounds, rotated arm order

| arm | makespan ms | gen tok/s | TTFT p50 | TTFT p95 | VRAM MiB |
|---|---|---|---|---|---|
| MiniInfer batched | 33801 [32045–34499] | 30.3 | 13072 | 14661 | 11266 |
| llama.cpp `kvu` b13552 | **25020** [21950–25060] | 40.9 | 10519 | 11286 | 10834 |
| xInfer | — (0/8 completed) | — | — | — | 12324 |

- MiniInfer batched is ×1.35 slower than llama.cpp. s31 gave ×1.40 for the same arms in another session.

### xInfer: does not run this workload on a T4

The build and model load now work (toolchain fix 6e53ae5). Every request was rejected with HTTP 422: `Inputs token length 9129 exceed max_model_len 4456`. The server log shows why:
- It gives the KV cache 4.35 GB = 35648 tokens.
- It caps each request at pool / `max-num-seqs` = 35648 / 8 = 4456 tokens, so the per-request cap does not account for prefix sharing.
- The 8448-token sessions were also re-tokenized by xInfer's chat template to about 9120 tokens.

With the model resident, 7.89 GB of the T4 is free. So eight 9k-token sessions cannot be admitted at any `--kv-fraction`, and fewer concurrent sequences would change the workload. This arm is closed for this workload.
