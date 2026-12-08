# Idle-machine paired CPU decode A/B (E24-E26 decision), 2026-12-08 10:17-10:31

M1 (4P+4E), macOS 15.5, nothing else heavy running (Claude desktop app only; load
`machine_before.txt` / `machine_after.txt`). `ROUNDS=3 GEN=64 scripts/eng/bench_paged_decode_ab.sh`,
configs rotated per round; each process runs `--scenario cache-decode-ab --prompt-tokens
513,1025,1985 --gen-tokens 64 --runs 3 --warmup 1` (native contiguous vs KVCacheX paged,
alternating inside the process). Summary: `SUMMARY.md` (median [min-max] over 9 pairs).

| arm | binary (sha256 in `binaries.sha256`) | env | KV |
|---|---|---|---|
| base | `tmp/bench-e24` @ 39ad4de (pre-E25 lookups) | `MININFER_PAGED_POOL=rayon` (pre-E24) | f32 |
| rayon | `eng/kvx-decode-2026-12-07` @ 821f6dd | `MININFER_PAGED_POOL=rayon` | f32 |
| candle | same | `MININFER_PAGED_POOL=candle` (E24) | f32 |
| candle16 | same | `candle` | f16 (E26) |

Decision: E24 kept (paged/native 1.23-1.29 vs 0.84-0.90, ranges disjoint at every context);
the switch was removed afterwards. Tokens: paged = native in all 36 (process, context) pairs.
