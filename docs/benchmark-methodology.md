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
  Arms (no reuse, in-session LCP reuse, optionally KVCacheX) alternate **request by request**.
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
