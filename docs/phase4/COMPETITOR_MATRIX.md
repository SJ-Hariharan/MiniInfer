# Competitor matrix (T4 / shared-long-context lens)

Grades: **M** = measured by us on T4 with a committed record; **S** = read in source; **R** = read in
docs/README/PR text only (*unverified*); **—** = not checked. A row is a lead until it is M.

| engine | licence | runs on T4? | paged KV | prefix sharing across concurrent requests | quantized KV | batched paged decode | grade | Phase IV plan |
|---|---|---|---|---|---|---|---|---|
| llama.cpp (llama-bench / perplexity) b12918 | MIT | yes | ring/unified cells | n/a | q8_0, q4_0 | yes (one graph per ubatch) | M (s27, s28) | baseline for single-stream + ppl |
| llama-server b12918 `np-fit` / `kvu` | MIT | yes | unified (`--kv-unified`) | partial reuse per slot; kvu exhausted at 8/16 sessions | q8_0 | yes | M (s27) | kept as arm for continuity |
| llama-server ≥ b13552 (#32358 shared prefix across slots, #33562 pause+recompute) | MIT | expected | unified | **yes (R)** | q8_0 | yes | R | arm I — strongest server baseline; build at a pinned SHA |
| llama.cpp C API, explicit sharing (`llama_memory_seq_cp`) — our `scripts/eng/llama_shared.cpp` | MIT (our code) | expected | unified | yes (explicit, prefix prefilled once) | f16/q8_0 | yes | S (syntax-checked) | arm J (s29) |
| vLLM | Apache-2.0 | T4 supported historically (xformers backend), V1 status — | yes | APC + cascade (≥256 prefix, ≥8 reqs) | fp8 (not on sm_75) | yes | R | not run: no GGUF Q4_K_M 8B fit at 15 GB with our workload established |
| SGLang | Apache-2.0 | — | yes | RadixAttention | fp8 | yes | R | not run (same reason) |
| mistral.rs | MIT | **no (official)**: hardware reference lists Ampere (cc 8.0) as the minimum; prebuilt CUDA artifacts for cc 80/86/89/90/100/120 only; sm_75 "source build, untested, unsupported" (https://ericlbuehler.github.io/mistral.rs/reference/hardware-support/, read 2026-12-21) | yes | prefix caching | — | yes | R | **not run**: an unsupported build would not be a fair arm (REJECTED_APPROACHES) |
| xInfer / vLLM.rs (github.com/guoqingbao/xinfer, pinned e92d65f) | MIT | sm_70/75 build documented (drop flashinfer/cutlass features); upstream T4 runs not shown | yes (block 64) | prefix cache reuses blocks of **finished** sequences only (docs/prefix-cache.md), so simultaneous requests do not share | fp8 / turbo4 (not int8) | yes (continuous batching) | S (README, docs, server request structs read) | arm `xi:xinfer` / `xi:xinfer-noprefix` in sharedpfx, time-boxed build; chat API only (text), so prompts are re-tokenized and KV is sized by --kv-fraction — not budget-matched |
| attention.rs | MIT | SM75 FP16 path (R) | yes | n/a (library) | fp8, no int8 | yes (one launch) | R | design reference only (not a runtime) |
| FlashInfer cascade | Apache-2.0 | sm_75 "not all features" (R) | yes | compute reuse (cascade) | — | yes | R | design reference for P5 |

Durability risks: llama.cpp GQA-packed quantized-KV attention in vec FA (fork PR attn-04) would close
the int8 decode gap; #32358 may close the shared-prefix concurrency gap — this is why arm I matters.
