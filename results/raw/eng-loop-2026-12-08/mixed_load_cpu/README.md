# CPU mixed-load scheduling (E29), 2026-12-08

M1 (4P+4E), macOS 15.5, idle apart from the Claude desktop app (`machine_*.txt`). Binary
`mininfer-mixfix2` (sha256 in `binary.sha256`): `eng/perf-2026-12-08` after `04d535f` plus the
mixed-load reuse fix and the backlog-gated admission (committed together with this directory).

    B=target/eng-bins/mininfer-mixfix2
    common=(--model models/smollm2-360m-instruct-q8_0.gguf --scenario mixed-load --prompt-tokens 256,768
      --gen-tokens 96 --decoders 4 --arrivals 4 --arrival-gap-ms 500 --runs 3 --warmup 1 --max-ctx 1024
      --kv-dtype f16 --schedules serial,chunked:32,chunked:128,mixed:32,mixed:128)
    $B bench "${common[@]}" --out unique_contiguous.json
    $B bench "${common[@]}" --cache kvcachex --shared-prefix --out shared_kvcachex.json

Workload: 4 decoders (256-token prompts, 96 generated tokens each) start at t = 0; 4 arrivals
(768-token prompts, 16 generated tokens) come at 500, 1000, 1500, 2000 ms. With
`--shared-prefix` the arrivals share their first 736 prompt tokens (46 blocks of 16). Schedules
rotate per round inside the process; median (min-max) over 3 measured rounds. "decoder gap" is
the time between consecutive tokens of the decoders (inter-token latency), "arrival TTFT" from
arrival to first token, "generated tok/s" all generated tokens over wall time, "reused" prompt
tokens served from the KVCacheX prefix cache.

Unique prompts, contiguous cache (`unique_contiguous.txt`):

| schedule | decoder gap p50 ms | decoder gap p99 ms | arrival TTFT p50 ms | generated tok/s |
|---|---|---|---|---|
| serial | 22.7 (22.7-22.8) | 2211 (2205-2326) | 7812 (7694-7830) | 28.3 (27.9-28.4) |
| chunked:32 | 139.1 (138.5-142.2) | 184 (182-193) | 14540 (14401-15227) | 22.1 (21.3-22.2) |
| chunked:128 | 24.4 (24.0-26.1) | 503 (482-511) | 9989 (9812-9994) | 27.7 (27.6-28.0) |
| mixed:32 | 138.9 (135.0-152.9) | 196 (181-200) | 14404 (14335-16190) | 22.2 (20.4-22.2) |
| mixed:128 | 24.8 (24.7-25.3) | 506 (476-527) | 10045 (9658-10361) | 27.5 (26.8-28.3) |

Shared prefix, KVCacheX with prefix caching (`shared_kvcachex.txt`):

| schedule | decoder gap p50 ms | decoder gap p99 ms | arrival TTFT p50 ms | generated tok/s | reused |
|---|---|---|---|---|---|
| serial | 24.1 (24.0-24.2) | 2236 (2203-2242) | 2968 (2968-2984) | 51.0 (50.9-51.1) | 2208 |
| chunked:32 | 54.2 (54.2-54.5) | 250 (243-252) | 7267 (7194-7298) | 42.4 (42.3-42.6) | 2208 |
| chunked:128 | 24.5 (24.3-24.6) | 509 (502-554) | 5244 (5202-5398) | 49.0 (48.0-49.2) | 2176 |
| mixed:32 | 53.3 (52.3-53.6) | 222 (212-222) | 7011 (6965-7034) | 44.0 (43.8-44.3) | 2208 |
| mixed:128 | 24.5 (24.4-24.7) | 506 (500-507) | 5176 (5132-5207) | 49.5 (49.4-49.8) | 2176 |

Greedy tokens identical across schedules and rounds in both runs.

`before_admission_fix/` keeps the two earlier runs: `shared_kvcachex_reuse_off.*` (the bench
passed `prefix_caching = false`, so nothing was reused: a benchmark bug) and
`shared_kvcachex.*` (reuse on, but chunked and mixed admitted each arrival before the previous
arrival's shared blocks were computed: reused 0 tokens, TTFT p50 about 9.5 s, 27.7 tok/s for
chunked:128). The fix gates admission on the prefill backlog (`BatchEngine::prefill_backlog`);
`tests/batch.rs::shared_prefixes_are_reused_under_every_schedule` fails without it.
