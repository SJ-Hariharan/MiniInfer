# W4: shared-prefix batch on the M1 CPU (2026-12-12, E40)

- Binary: MiniInfer `6945525` (branch `eng/v0.3`), `--features kvcachex`, release, aarch64 macOS 15.5.
- Machine: Apple M1, 8 GB, 4 performance cores (default threads). **Not idle**: iCloud sync (`bird`),
  `fseventsd` and the macOS storage service used about 2.5 cores throughout (load average 7–10).
  Timings are therefore indicative; admission concurrency, reused tokens and generated tokens do not
  depend on load.
- Model: SmolLM2-360M-Instruct Q8_0, `--max-ctx 1280 --max-tokens 32 --max-batch 8 --raw`,
  serial schedule.
- Workloads: `shared16.txt`, 16 prompts of 1163 tokens sharing a ~1150-token prefix (project
  documentation) with a different final question; `unique16.txt`, 16 prompts of ~1150 tokens with no
  common prefix beyond a few tokens (control).
- Arms (`scripts/drive.sh`), interleaved in every repetition (3 reps shared16, 2 reps unique16):
  `contig` (contiguous caches, no cross-request reuse), `kvx-default` (KVCacheX, prefix caching,
  default pool = 8 × 1280 positions), `kvx-pr-240` / `kvx-sh-240` (240-block pool = 3 worst-case
  requests, per-request vs shared admission), `kvx-sh-240-f16` (as before, f16 KV).
- Per run: `<label>.jsonl` (per-request results incl. tokens and timestamps), `<label>.err`
  (`/usr/bin/time -l`), one line in `results/summary.jsonl`; `summary.md` = `scripts/analyze.py`.
- `exact/`: 4 unique prompts, 24 tokens, `CANDLE_DEQUANTIZE_ALL=1` (f32 weights): contiguous, KVCacheX
  shared and per-request produce identical tokens.
- Paths in `scripts/` were replaced by placeholders. `SHA256SUMS` lists every file.
