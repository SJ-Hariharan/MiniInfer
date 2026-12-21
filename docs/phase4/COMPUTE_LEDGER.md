# Phase IV compute ledger

Hard cap for this assignment: **140 Colab compute units** (subject to the live balance), plus whatever
Kaggle GPU quota remains (weekly quota; resets Saturdays). No paid services. Never invent usage:
every row below is either read from the provider or a conservative bound stated as such.

| # | date (UTC) | provider | session / run id | GPU | driver / toolkit / cc | duration | balance start → end | units / hours used | experiments | artifacts recovered | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|
| — | 2026-12-21 | — | — | — | — | — | — | **0** | — | — | Before sign-in: no GPU session (browser pane was signed out; no Kaggle/Colab CLI or token). |
| s29 | 2026-12-20 20:34 start | Kaggle (Save & Run All commit) | notebook38ab00bb85 v6, run 385660123 | T4 ("GPU T4 x2"; device 0) | Tesla T4 cc 7.5 | **19149 s (5.32 h)**, ended "Canceled by request. Exit code 137" (not cancelled by me; cause unknown) | Kaggle weekly quota | **5.32 GPU-h** | P4-E63 kvxbatch (done), test (4 passes, done), sharedpfx distinct-8 + shared-8 (3 rounds, done), shared-16 (round 1 partial) | results/raw/kaggle-t4-2026-12-21/s29 (README + byte copy of batch_bench.log, sha256 matches the run manifest) | First GPU validation of batched paged decode. |
| s30 | 2026-12-20 21:01 start | Kaggle (Save & Run All commit, parallel with s29) | notebook38ab00bb85 v7, run 385667029 | T4 ("GPU T4 x2"; device 0) | Tesla T4 cc 7.5 | **7101 s (1.97 h)**, "Successfully ran" | Kaggle weekly quota | **1.97 GPU-h** | P2 paged-int8 ppl, B5 nsys 4K+32K with clock log, sharedpfx shared-8 vs llama.cpp b13552 | results/raw/kaggle-t4-2026-12-21/s30 (README, transcribed) | Independent of s29. |
| s31 | 2026-12-21 start | Kaggle (Save & Run All commit) | notebook38ab00bb85 v8, run 386006657 | T4 ("GPU T4 x2"; device 0) | on completion | running | Kaggle weekly quota | pending | dbg (s29 hang/OOM: batched test per mode under 900 s timeout + gdb, every cuda test alone in dequantized mode), sharedpfx 8/16 sessions × 3 rounds: MI kvcachex + kvcachex-batch, llama.cpp b13552 kvu, native-share, xInfer | pending | MiniInfer 654bf93. SESSION_BUDGET 21600 s (6 h cap). |

Totals: Colab units used **0 / 140**. Kaggle GPU-hours used in Phase IV: **7.29 h completed (s29 5.32 + s30 1.97)**, s31 running.
Before Phase IV, s28 used ~3.5 h of the Kaggle week that started Sat 2026-12-19. The remaining weekly quota is not shown on any page I read, so it is not recorded here.

Reserve rule: keep >= 20 CU until the principal candidates (batched paged decode, int8 concurrent,
native-sharing comparison) are ready for final validation.
