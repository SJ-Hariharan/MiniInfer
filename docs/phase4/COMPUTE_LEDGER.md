# Phase IV compute ledger

Hard cap for this assignment: **140 Colab compute units** (subject to the live balance), plus whatever
Kaggle GPU quota remains (weekly quota; resets Saturdays). No paid services. Never invent usage:
every row below is either read from the provider or a conservative bound stated as such.

| # | date (UTC) | provider | session / run id | GPU | driver / toolkit / cc | duration | balance start → end | units / hours used | experiments | artifacts recovered | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|
| — | 2026-12-21 | — | — | — | — | — | — | **0** | — | — | Before sign-in: no GPU session (browser pane was signed out; no Kaggle/Colab CLI or token). |
| s29 | 2026-12-20 20:34 start | Kaggle (Save & Run All commit) | notebook38ab00bb85 v6, run 385660123 | T4 (accelerator "GPU T4 x2"; scripts use device 0) | recorded from env stage on completion | running | Kaggle weekly quota (read on completion) | pending | P4-E63/E64/E65 (kvxbatch, cuda tests, sharedpfx control + 8/16 sessions, native llama.cpp arm) | pending | First GPU validation of batched paged decode and native prefix sharing. SESSION_BUDGET 25200 s (7 h cap). |
| s30 | 2026-12-20 21:01 start | Kaggle (Save & Run All commit, parallel with s29) | notebook38ab00bb85 v7, run 385667029 | T4 ("GPU T4 x2"; device 0) | on completion | running | Kaggle weekly quota | pending | P2 paged-int8 ppl (lcppl kvx), B5 nsys 8B 4K+32K, sharedpfx shared-8: MI kvcachex, llama-server b13552 kvu/np-fit, native-share, xInfer | pending | Independent of s29's batched-decode outcome; SESSION_BUDGET 21600 s (6 h cap). |

Totals: Colab units used **0 / 140**; Kaggle GPU hours used in Phase IV **0 completed; s29 + s30 running** (weekly quota state
unknown until signed in; Phase III's s28 used ~3.5 h of the week starting Sat 2026-12-19).

Reserve rule: keep >= 20 CU until the principal candidates (batched paged decode, int8 concurrent,
native-sharing comparison) are ready for final validation.
