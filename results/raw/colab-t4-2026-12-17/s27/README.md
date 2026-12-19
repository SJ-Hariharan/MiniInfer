# s27: Colab T4 session, 2026-12-17 to 2026-12-19 (Phase III re-measurement)

Google Colab, Tesla T4 High-RAM runtime (sm_75, 15360 MiB, driver 580.82.07, 8 vCPU, 50 GB RAM).
MiniInfer `eng/v0.5-phase3` at b5d01e0 (cells A-C), 1c74950 (cell C second pass, D, F), 7063c6f and
2fa3bc6 (cell H). llama.cpp at the harness's pinned commit, `-fa 1`, built in the session. Model GGUFs
are the same files for both engines (sha256 in every point record).

Two runtimes were used. The first was reclaimed during cell D, and nothing from cell D is reported
(`cellD_lost.md`). After that, each stage ran in the background (nohup), and a poller cell copied
results off the VM about every 18 minutes. Each poll is transcribed here, with file sha256 prefixes.
The second runtime was released after the last extraction. The VM's raw per-point files no longer
exist. What is here is the record.

| file | contents |
|---|---|
| `cellA_notes.txt` | stages env/setup/build/test/nsys: `tests/cuda.rs` 23/23 in both weight modes (includes `cuda_int8_kv_kernels_match_f64_reference`), KVCacheX 4/4 + 4/4, MiniInfer nsys 8B 32K f16 decode breakdown |
| `cellB_ladder_summary.md`, `ladder_points.jsonl` | f16 ladder, 8B and 3B, 4K-64K, 5 reps each engine, rotated; llama.cpp nsys by difference at 8B 32K |
| `cellC_int8ladder_summary.md`, `int8ladder_points.jsonl` | int8 (MiniInfer) vs q8_0 (llama.cpp) ladder, 8B, 32K/64K (5 reps) and 128K (3 reps), including the 128K off-by-one harness failure and its rerun |
| `cellD_lost.md` | the lost first attempt at sharedpfx/repctx |
| `cellF_sharedpfx_poll*.txt`, `sharedpfx_shared{4,8,16}_final.txt` | E61 concurrent shared-prefix, 8B, 6 GiB KV budget; shared-4/8 5 rounds, shared-16 3 rounds (stage limit); distinct-N control not run |
| `cellF_repctx_poll*.txt`, `repctx_*_final.txt` | repeated-context workloads (shared-system, doc-rotation, branching, agent), 8B, 5 rounds each |
| `passkey_poll1.jsonl`, `passkey_final.md` | E62 retrieval, 8B, 64K/128K, int8 and f16, 3 depths x 2 seeds, 4 decoys; all 36 valid case records, plus notes on the excluded invalid attempts |

Harness bugs that s27 found, each fixed before the affected numbers were taken:
- 1c74950: at the 128K cap, MiniInfer's prompt + GEN + 1 exceeded max-ctx.
- 7063c6f: passkey prompt sizing overshot 64K, 128K asked for more than the training context, and errored cases counted as done.
- 2fa3bc6: llama-completion echoed the prompt, so the parser scored the echo.

Failed attempts are kept in the record and excluded from the results.
