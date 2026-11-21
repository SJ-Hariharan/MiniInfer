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
| peak RSS | `getrusage` maximum resident set size of the whole process |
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

Interleaving matters on this fanless, 8 GB machine. A first non-interleaved prefix-reuse run
made the second arm look 23% slower at decode; interleaving removed the gap (experiment log
E10).

## Comparisons against other runtimes (`scripts/bench_competitors.sh`)
- Same GGUF file for MiniInfer and llama.cpp. MLX-LM uses an 8-bit (group 64, 8.501 bits per
  weight) conversion of the official bf16 weights. It is labelled as a different artifact, and
  its results are only directionally comparable.
- CPU is compared with CPU and Metal with Metal. llama.cpp CPU runs use `-ngl 0 -dev none` and
  the same thread count (4 = performance cores).
- llama.cpp prefill = `ppN` at depth 0. llama.cpp decode = `tgG` **at depth N** (`-d N`), so
  that it measures decode after an N-token context, as MiniInfer does.
- llama.cpp ran with `flash_attn` at its default (auto) and an f16 KV cache. MiniInfer on Metal
  uses Candle's fused SDPA kernels for prefill and decode by default (E13b, E14) with an f32 KV
  cache; MiniInfer on CPU uses matmul attention. The attention implementations differ.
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
source ./env.sh
cargo build --release
cargo build --release --features metal --target-dir target/metal
./target/release/mininfer bench --model models/smollm2-360m-instruct-q8_0.gguf \
  --prompt-tokens 128,512,1024 --gen-tokens 64 --runs 5 --warmup 1 --out results/raw/my_run.json
scripts/bench_competitors.sh 128,512,1024 64 5 3
```
Microbenchmarks: `examples/attn_bench.rs` (attention layouts), `examples/mem_phases.rs`
(peak RSS per phase), `examples/margins.rs` (per-step top-2 margins, for telling near-ties
from real divergences).
