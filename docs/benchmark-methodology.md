# Benchmark methodology

## What `mininfer bench` measures

For each prompt length N, using exactly N prompt tokens and G generated tokens:

| metric | definition |
|---|---|
| load time | GGUF header read + weight read + validation (`LoadReport.load_time_ms`) |
| warm-up | one-time first-use cost (CPU weight repacking / Metal pipeline compilation), timed separately |
| TTFT | request start → first generated token selected (includes prefill; the device is synchronised because the logits are copied to the host) |
| prefill tok/s | prefilled tokens / TTFT (reused prefix tokens are not counted as prefilled) |
| decode tok/s | (generated − 1) / time of the decode loop; the first token comes from prefill |
| total | TTFT + decode |
| KV cache | bytes reserved (`allocated_bytes`) and bytes holding positions (`used_bytes`) |
| peak RSS | maximum resident set size of the whole process (`getrusage` on macOS/Linux, peak working set from `K32GetProcessMemoryInfo` on Windows) |
| CPU utilisation | process CPU time / wall time over the measured runs |

Rules:
- Greedy decoding and **EOS ignored**, so every run decodes exactly G tokens.
- Warm-up runs (`--warmup`, default 1) are executed and discarded; then `--runs` measured runs.
- Every run uses a different prompt (a salt prefix plus a fixed English passage) and the cache
  is reset between runs in the `single` scenario, so no state leaks between runs.
- Median, p90 (nearest rank), min and max are reported. With 3–5 runs, p90 is close to the max
  and should be read as such.
- The JSON output records the host (OS, CPU, cores, memory, threads, build features), the model
  (file name, sha256, config, load report), the settings (backend, cache, KV dtype, chunk,
  context, sampling) and every run's raw stats. Nothing is uploaded.

## Scenarios
- `single`: independent requests.
- `prefix-reuse`: a shared N-token prefix plus a distinct 16-token question per request.
  Arms (no reuse, in-session LCP reuse, with `--with-kvcachex` also KVCacheX, and with `--allow-inexact-reuse` KVCacheX
  blocks gathered into dense tensors) alternate **request by request**.
- `alternating`: two different N-token prefixes take turns; same interleaving.
- `cache-decode-ab`: paired CPU comparison of contiguous and KVCacheX decode with one persistent
  session per arm. Each prompt is first prefilled once (untimed); subsequent identical requests must reuse
  exactly N−1 positions, recompute the final prompt token, and generate the requested tokens.
  KVCacheX publishes full blocks to its prefix index, so N must be one past a block boundary
  (currently N % 16 = 1; for example 129 or 513). Invalid lengths report the nearest valid values.
  Arm order rotates each round. Raw JSON includes warm-up and measured round records; summaries use
  measured rounds only. Generated-token equality is checked within each arm across rounds and
  between the native and paged arms is reported. Throughput is G / request wall time: a warm request
  runs G forwards (the recomputed prompt token, then G - 1 decode steps; the last token is
  sampled, not fed back). Per-token latency p50/p90 pool the real step times
  of all measured requests (timestamps at every generated token; the first step includes the
  request's prefix lookup), recorded per request as `step_latencies_ms`.

Interleaving matters on this fanless, 8 GB machine. A first non-interleaved prefix-reuse run
made the second arm look 23% slower at decode; interleaving removed the gap (experiment log
E10).

## Like-for-like comparison with llama.cpp (`scripts/fair_bench.py`, from 2026-12-01)

`scripts/fair_bench.py` (Python standard library only; macOS, Windows, Linux;
`scripts\windows\bench.ps1` wraps it on Windows) replaces the earlier comparisons for any
speed claim. It fixes the main unfairness of E12/E14b, where MiniInfer used an **f32** KV cache
and llama.cpp an **f16** one:

| setting | MiniInfer | llama.cpp (`llama-bench`) |
|---|---|---|
| model | same GGUF file (sha256 recorded) | same |
| KV cache | `--kv-dtype f16` | `-ctk f16 -ctv f16` |
| physical batch | `--prefill-chunk 512` | `-ub 512 -b 2048` |
| prompt lengths | 128, 512, 1024, 2048 | `-p` same |
| decode | 64 tokens after an N-token prompt | `tg64` at depth N (`-d N`) |
| sampling | greedy, EOS ignored | n/a (llama-bench does not sample) |
| CPU threads | `--threads T` | `-t T -ngl 0 -dev none` |
| GPU | `--backend metal` / `cuda` | `-ngl 99`, flash attention at its default (auto; recorded) |
| GPU device (CUDA) | `CUDA_VISIBLE_DEVICES=<--cuda-device>` (default 0) | same variable: one visible GPU |
| repetitions | 1 warm-up + 5 measured, per engine call | 5 measured (`-r 5`; llama-bench warms up itself) |

Every engine call is repeated in each **round** with the engine order rotated; the summary is
the median over all measured repetitions with the min-max range and every individual value in
the raw JSON. The script records the environment before and after (OS, CPU, memory, swap,
memory pressure, thermal state where the OS reports it, `nvidia-smi` state), the peak RSS of
each engine process, and on NVIDIA machines peak VRAM and GPU utilisation sampled every 200 ms
(utilisation near zero during a `cuda` run would reveal a CPU fallback). Results go to
`results/raw/<env>/fair_<UTC time>/` with `<env>` one of `macos_m1`, `windows_cpu`,
`windows_cuda`, `wsl2_cuda`; nothing is overwritten.

**One GPU per engine (since E38, 2026-12-12).** On a machine with several GPUs, `llama-bench` by
default splits the model over every visible device (`-sm layer`, `-dev auto`) and pipelines prompt
micro-batches across them, while MiniInfer uses one device. The s13–s18 Kaggle T4 comparisons ran
that way on a two-T4 VM, and the VRAM sampler read only the first `nvidia-smi` line, so their
llama.cpp VRAM figures and long-prompt prefill ratios are not single-GPU numbers. `fair_bench.py`
now sets `CUDA_VISIBLE_DEVICES` for every engine process (`--cuda-device`, default the inherited
value or 0; `all` disables pinning), keeps every device's `nvidia-smi` line (`peak_vram_mib` is
their sum, `peak_vram_mib_per_device` each), and records the engine process's own memory from
`--query-compute-apps` (`peak_process_vram_mib`, preferred in summaries; it excludes other
processes and driver overhead outside the process). Check `gpu_info` in llama.cpp's raw output
names one GPU.

Remaining differences, stated rather than hidden: prompt token ids differ (MiniInfer: fixed
English text with a salt; llama-bench: random ids), which does not change the work of a dense
model; TTFT for llama.cpp is derived as N / prefill rate (labelled `ttft_kind: derived` in the raw JSON); MiniInfer's CPU attention is matmul
based while llama.cpp may use flash attention on CPU; peak RSS of llama-bench is the larger of
its two processes (prefill and decode runs).

Never compare a CPU result with a GPU result as an engine comparison, and never compare
results from different machines or environments (native Windows vs WSL2) as if they were one.

## Phase III CUDA protocol (`longctx_ladder.sh`, `gpu_session.sh`; from 2026-12-17)

The independent audit of Phase II (`neon-audit-report.md` sections 3, 6, 7) found that the T4 ladder
compared one MiniInfer run with one llama.cpp run per point, with unequal work and a fixed engine order.
Every CUDA MiniInfer-vs-llama.cpp comparison from Phase III on follows this protocol; the Phase II
ladder numbers (s20-s25) are single runs and are not primary evidence.

**Repetitions and warm-up.** `REPS` (default 5) measured repetitions per (engine, model, context) and
`WARMUP` (default 1) unmeasured runs, for both engines. MiniInfer runs `bench --runs REPS --warmup
WARMUP` in one process and every run's prefill/decode tok/s, TTFT and KV bytes are kept. llama.cpp runs
`llama-bench -r REPS -o json` (prefill: `-p N -n 0`; decode: `-p 0 -n GEN -d N`, two processes) and its
raw `samples_ts` / `samples_ns` are kept; llama-bench always warms up once itself, so
`warmup_effective` is recorded (`--no-warmup` is used for `WARMUP=0` when the build has it). Note
that for `-d N` llama-bench prefills the depth on the first repetition and restores that state for
later ones, outside the timer: the decode figure is pure decode over a filled cache, like MiniInfer's.
`REPS_OVERRIDE="ctx:reps"` may lower the repetitions of the longest points (a 128K 8B prefill takes about
12 minutes per repetition); such a point is flagged `n<5: not primary` by the summariser.

**Equal work.** Same GGUF file (sha256 computed once per model and written into every point). Same prompt
length and depth N. MiniInfer is given `--gen-tokens GEN+1` because it counts decode tokens after the
first (the first comes from prefill), so GEN decode steps are timed on both sides. `--prefill-chunk 512`
against `-b 512 -ub 512`. The same thread count on both (`--threads` / `-t`, default `nproc`; recorded and
cross-checked against the thread count llama-bench reports). KV f16 on both unless the run is a labelled
nearest-format comparison (MiniInfer int8-absmax-token-head, 8.25 bits per value at d = 128, against llama.cpp
q8_0, 8.5; both formats are written into the JSON). Flash attention on in llama.cpp (`-fa 1`), full offload,
one GPU (`CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`). At the training-context cap (128K) both
engines get prompt/depth N - GEN - 1 (131039; MiniInfer runs GEN + 1 tokens and must fit max-ctx, which s27 found off by one at 131040) and the JSON records the prompt actually used. The point JSON
carries an `equal_work_check` (threads, ubatch, prompt, gen) that the summary flags if false.

**Order, cooldown.** The engine order rotates per context (A,B for the first, B,A for the next), and
`COOLDOWN` seconds (default 20) are slept before every engine process but the first, so thermal state and
session drift do not favour one engine. Both are recorded in each point (`protocol`). A MiniInfer priming
run per model absorbs kernel JIT compilation and is not a point.

**VRAM.** The engine is started directly by `scripts/eng/measured_run.py` (its pid is the engine's), and
nvidia-smi is queried for that one GPU only (`-i` = the first entry of `CUDA_VISIBLE_DEVICES`), every
100 ms: (1) the engine's own memory from `--query-compute-apps` matched on its pid (headline when
available), (2) the device-wide `memory.used` peak and the idle baseline taken just before the start.
`vram.method` states which produced `gpu_mib_peak`; if the pid is not listed (container PID namespace) the
headline becomes the device delta over the baseline and says so, and if nothing was sampled the field is
null. Nothing falls back silently. Raw sampler lines are kept next to each point (`.vram`, `.gpumem`).

**Clocks and thermals.** During every process nvidia-smi samples `clocks.sm, clocks.mem, power.draw,
temperature.gpu` and the throttle-reason mask (`clocks_throttle_reasons.active`, or
`clocks_event_reasons.active` on newer drivers) every 500 ms. The point JSON stores min/median/max over the
active samples (those without the `gpu_idle` bit) and every throttle mask with its decoded reasons; any
non-idle reason (SW power cap, thermal) is flagged in the summary. A Tesla T4 normally runs at the power cap
under load, so a SM clock that differs between the two engines' points is part of the result and is shown
beside it (`SM MHz mi/ll`).

**Statistics reported.** Per engine and metric: every repetition, median, min, max and MAD (median absolute
deviation). `summarize_ladder.py` prints, per (model, context, KV), the ratio of MEDIANS MiniInfer/llama.cpp,
the conservative ratio range (min/max to max/min), and a **ranges overlap** flag: yes when the engines' min-max
intervals intersect, in which case these repetitions do not establish a difference. It also writes a JSON
summary. Ratios are only formed inside one session (one output directory).

**What counts as a primary claim.** A comparison between engines or configurations is a primary claim only
if all of these hold: at least 5 measured repetitions per side; medians reported with min-max (and the
ranges do not overlap, or the claim is "no difference established"); both sides measured in the same
session, same GPU and same GGUF (sha256 equal) with the equal-work check true; no unexplained throttle
difference; the raw machine-written JSON and `manifest.json` exported. Single runs, transcribed numbers and
cross-session ratios are exploratory and are labelled so.

**Kernel attribution.** MiniInfer: `nsys_decode_breakdown.py` (marker kernel `mi_pos_inc`; with `--warmup
N` the capture's warm-up request is left out, and the decode steps per request are printed). llama.cpp:
`nsys_llamacpp_decode.py` by difference of two captures (`-n 1` and `-n 33` at the same depth; the depth
prefill and warm-up cancel; the 32 extra steps remain). Both print the same groups (attention, GEMV,
quantize, norm, rope, other) in microseconds per token. `ncu` (stage `ncu`) profiles a few launches of the hot
kernels with SpeedOfLight, Occupancy, LaunchStats, MemoryWorkloadAnalysis and WarpStateStats; it
replays kernels, so MiniInfer runs with `MININFER_CUDA_DECODE=eager`. Cloud VMs often block GPU performance
counters; the stage then records that instead of a table.

**Repeated-context workloads (`repctx`).** Every request is kept: the cold first request is included in the
`warmup=0` summary and left out of `warmup=1`, and both are always printed. llama-server TTFT is reported
two ways: the server's `timings.prompt_ms` and the client-side time from sending the request to the first
streamed token (the like-for-like figure against MiniInfer's TTFT; `prompt_ms` excludes a host-RAM
prompt-cache restore and HTTP). llama-server configurations: `np1` and `np4` (defaults), `np3-pinned` (`-np 3
--cache-ram 0`, `id_slot` = the branch for the branching workload, the document for doc-rotation, one slot for
the agent loop, round-robin for shared-system) and `np1-ram` (`-np 1 --cache-ram 16384 -sps 0`); exact flags
are written into each result. `ROUNDS` (default 3) rounds with the arm order rotated each round and `COOLDOWN`
between arms; summaries are medians over rounds with min-max.

**Persistence.** `manifest.json` (every file, size, sha256) is rewritten in the output directory after every
stage and before the archive; with `EXPORT_PRINT=1` the archive is also printed as base64. Result tables are
printed whole in the final summary (no `tail`/`head` cuts; the Phase II 1B llama.cpp f16 perplexity row was
lost to one). Check the harness without a GPU with `python3 scripts/eng/selftest_harness.py` and
`DRY_RUN=1 scripts/eng/longctx_ladder.sh`.

## Earlier comparisons (`scripts/bench_competitors.sh`, E12/E14b; superseded)
- Same GGUF file for MiniInfer and llama.cpp. MLX-LM uses an 8-bit (group 64, 8.501 bits per
  weight) conversion of the official bf16 weights. It is labelled as a different artifact, and
  its results are only directionally comparable.
- CPU is compared with CPU and Metal with Metal. llama.cpp CPU runs use `-ngl 0 -dev none` and
  the same thread count (4 = performance cores).
- llama.cpp prefill = `ppN` at depth 0. llama.cpp decode = `tgG` **at depth N** (`-d N`), so
  that it measures decode after an N-token context, as MiniInfer does.
- llama.cpp ran with `flash_attn` at its default (auto) and an f16 KV cache, while these runs
  gave MiniInfer an **f32** KV cache: not like-for-like (see the section above). MiniInfer on
  Metal uses Candle's fused SDPA kernels for prefill and decode by default (E13b, E14);
  MiniInfer on CPU uses matmul attention.
- Attention-path A/Bs on Metal are paired in-process (`--scenario decode-ab`, `--scenario
  prefill-ab`; scripts/bench_decode_ab.sh, scripts/bench_prefill_ab.sh), because separate
  processes can start in different GPU performance states (E13b, E14b).
- Engines run sequentially, never concurrently, with a 20 s cool-down between engines. The
  full set is repeated in **3 rounds with the engine order rotated**. Each cell reports the
  median over rounds of each round's median, with the min–max range over rounds.
- Why rounds: single passes varied up to ~4x (llama.cpp Metal pp128: 437 tok/s inside one
  sequence vs 1075–1716 tok/s standalone). During the runs the machine had other
  applications open and 1.5 GB of swap in use. Treat differences smaller than the observed
  ranges as noise.

## Reproducing
```bash
cargo build --release
cargo build --release --features metal --target-dir target/metal
./target/release/mininfer bench --model models/smollm2-360m-instruct-q8_0.gguf \
  --prompt-tokens 128,512,1024 --gen-tokens 64 --runs 5 --warmup 1 --out results/raw/my_run.json
python3 scripts/fair_bench.py --env macos_m1 --threads 4 \
  --engine mininfer:cpu:target/release/mininfer --engine llamacpp:cpu:llama-bench \
  --engine mininfer:metal:target/metal/release/mininfer --engine llamacpp:metal:llama-bench \
  --llama-cpu-dev-none
```
On Windows: `scripts\windows\bench.ps1 [-Cuda] -LlamaBench <path to llama-bench.exe>`.
Microbenchmarks: `examples/attn_bench.rs` (attention layouts), `examples/mem_phases.rs`
(peak RSS per phase), `examples/margins.rs` (per-step top-2 margins, for telling near-ties
from real divergences).

## Concurrent shared-prefix workload (E61)
Question: N sessions (agents, chats over one document) share one long prefix and are all active at
once, under the same KV memory. This is harness description only; no result is stated here.

Workload: `scripts/eng/shared_prefix.py make` writes `shared-N.json` (one seeded random-token prefix,
default 8192 tokens, plus a distinct 256-token suffix per request, 128 generated tokens each) and a
control `distinct-N.json` with identical lengths and no shared prefix. Both engines read the same
token files (replay format). Token content does not change attention or GEMM cost.

Fairness rules:
- Same KV cell budget. T cells (default 49152 = 6 GiB of f16 KV for Llama-3.1-8B at 128 KiB/token).
  MiniInfer gets `--kv-budget-mib` = T x bytes/token / 2^20 (KVCacheX pool, or per-sequence native caches
  of `--max-ctx` for `contiguous`); llama-server gets T cells (`-c T` unified, or `-np K -c K*S`).
  Weights, compute buffers and (for llama.cpp) host RAM caches are outside the budget; peak VRAM per
  process (exact PID, `nvidia-smi` at 100 ms) is reported so any difference in total footprint is visible.
- Same requests, greedy decoding (temperature 0, top_k 1), EOS ignored so every request generates
  exactly `gen` tokens, f16 KV on both sides, 512-token prefill chunks (`-b 512 -ub 512`).
- All requests are submitted at t = 0 (one client thread each for llama-server). TTFT is the time from
  that common t = 0 to the first streamed token and completion is the time to the last token, so queueing
  caused by limited concurrency is included, as in `bench --scenario concurrent`. Makespan is the
  latest completion; generated tok/s is the sum of generated tokens over the makespan.
- Rounds with the engine/arm order rotated each round, one process per arm, COOLDOWN between processes.
  MiniInfer runs one uncounted warm-up round inside its process; llama-server gets one small priming
  request (8 tokens) before t = 0 and `--no-warmup` where the build has it. Results are medians with
  min-max over rounds; the summary also prints each arm's ratio to the best llama-server arm (lowest
  median makespan among arms that completed every request).
- Failures are data. A llama-server request the server rejects (for example not enough cells) is
  recorded with the server's error and excluded from makespan and tok/s; the table shows completed/total.

What llama-server can and cannot share. Slots are separate sequences with separate KV cells; a prompt
cache hit reuses cells only inside the slot that holds the prefix, and host-RAM prompt-cache entries are
restored into a slot (they are copied, not shared). Cells are shared between sequences only for the
parent/child sequences of one request (`n_cmpl`, via `seq_cp`), which independent sessions do not use.
So the prefix occupies cells once per active session, and concurrency is capacity-bound. KVCacheX stores
a resident prefix once as shared blocks, so N sessions cost one prefix plus N suffixes and generations.

Arms. `np-fit` (`-np K -c K*S`, K = floor(T/S), S = longest prompt + gen) is the conventional deployment:
K slots, each reserving S cells, the rest queue. `kvu` (`-np N --kv-unified -c T`) puts all slots on one
buffer of T cells, so nothing is reserved per slot and concurrency is limited only by the cells the active
requests actually occupy. It was expected to be the strongest llama-server configuration for this
workload. **s27 showed the opposite.**
- At 4 sessions it was 1.32x slower than `np-fit`.
- At 8 and 16 sessions it failed every request. llama-server admits up to `-np` sessions without
  reserving their growth, and does not preempt. Once the admitted sessions outgrow the buffer
  (8 × 8,576 > 49,152), decode fails ("failed to find free space in the KV cache", then "Context size
  has been exceeded").

Ratios are therefore always reported against the best llama-server arm that completed every
request. In s27 that was `np-fit` at every N. `kvu-ram` adds `--cache-ram 16384` (host RAM prompt cache; extra memory outside the
device budget). The other arms run with `--cache-ram 0` so the RAM cache is an explicit ablation.
Concurrency is observed by polling `/slots` (slots with `is_processing`) every 100 ms and cross-checked
by the overlap of the requests' first-token..finish intervals. A MiniInfer arm's peak concurrency is the
batch engine's `max_active`.

Limits. The flags are detected from `llama-server --help` of the pinned build and recorded in each
result; an arm whose flag is missing is skipped with the reason, not approximated. The synthetic prefix
is random tokens: outputs are compared only within an engine (MiniInfer reports whether its arms agree).
Self-test: `python3 scripts/eng/selftest_sharedpfx.py` (fake llama-server, no GPU).

Equal budget, checked. The KVCacheX pool is `floor(budget / (16 × bytes per position))` blocks. For 8B
at 49,152 cells that is exactly 6144 MiB, the same cells as `kvu`'s `-c 49152`.

Process VRAM is reported because it differs:
- KVCacheX 11,266 MiB vs `kvu` ~10,840 MiB at equal KV. The gap is MiniInfer's fixed overhead.
  The same scenario's `contiguous` arm confirms it: 10,468 MiB minus 5 × 1,072 MiB of KV leaves
  ~5,108 MiB, against KVCacheX's 11,266 − 6,144 = ~5,122 MiB. The pool adds essentially nothing
  beyond its KV.
- `np-fit` 10,102 MiB, because it rounds down to whole slots (5 × 8,576 cells).

## Long-context retrieval (E62, `scripts/eval/passkey.py`, stage `passkey`)

Prompts: one key sentence ("The pass key is NNNNN") at depth d of prose filler
(`eval/ppl_corpus_v1.txt`), plus 4 decoy sentences carrying other 5-digit numbers, then a question.
The case passes if the first 5-digit number in the answer is the key. If that number is a decoy, it
is recorded as a decoy hit.

**Sizing.**
- The prompt for MiniInfer is sized by MiniInfer's own token count: a model-load-only probe with
  `--max-ctx 16 --max-tokens 1`, which reports the positions it would need.
- It is shrunk until it fits `max-ctx - max-tokens - 4`.
- `max-ctx` is `ctx + margin`, capped at the model's training context (131,072 for Llama-3.1).
- Every record carries the probed token count, the filler count and the prompt's sha256.

**Same prompts for both engines.** llama.cpp reuses MiniInfer's filler count per (ctx, depth, seed)
(`--prompts-from`, sha checked). It runs `llama-completion -fa on -no-cnv --no-display-prompt`, so
it sees the same text but without the chat template: about 9 fewer tokens. `--no-display-prompt` is
required, because without it the echoed prompt is parsed as the answer (s27, fixed in 2fa3bc6).

**Done and failed cases.**
- Only cases with exit 0 count as done.
- An errored case is retried on resume.
- The script exits non-zero if any case errored.

## Persistence on preemptible notebooks (from s27)

A Colab runtime can be reclaimed without warning. s27 lost one multi-hour stage that way
(`results/raw/colab-t4-2026-12-17/s27/cellD_lost.md`). Since then:
- every multi-hour stage runs detached (`nohup`), so the notebook kernel stays free;
- a poller cell prints new per-case records with file sha256 about every 18 minutes;
- each poll is transcribed into the repository before the next one;
- the runtime is released only after the last extraction.

A Kaggle commit run keeps its outputs and does not need this.
