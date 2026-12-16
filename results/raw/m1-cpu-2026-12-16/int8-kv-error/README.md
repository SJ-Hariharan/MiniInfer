# int8 KV error by layer, head and position (CPU, M1, 2026-12-16)

- **Code:** MiniInfer `eng/v0.4-longctx` at 66a29a2 plus the two ignored tests in
  `tests/quant_noise.rs`, committed together with this record.
- **Codec:** KVCacheX's `int8-absmax-token-head`, which `--kv-dtype int8` uses on both cache paths.
  One f32 scale per (position, KV head) vector: s = max|x| / 127, q = round(x / s).
- **Models:** SmolLM2-360M Q8_0; Llama-3.2-1B Q8_0; Llama-3.2-3B Q4_K_M. All run with exact
  (dequantized) weights, so only the KV codec contributes error.

**Error by layer, head and position:** `int8_kv_error_by_layer_head_and_position`.
- K and V vectors of a real chat prompt (430–451 tokens), stored unquantized.
- Each vector's round-trip error is recorded as relative L2 error, together with its crest factor
  max|x| / rms. The codec's error is about crest / 440.
- Files: `smollm2-360m.txt`, `Llama-3.2-1B-Instruct-Q8_0.txt`, `Llama-3.2-3B-Instruct-Q4_K_M.txt`.

**Effect on logits:** `int8_kv_codec_error_on_the_cpu`, in `logit-effect-smollm2-360m.txt`.
- The K/V stored are the int8 round trip.
- Prompts and forced tokens are those of the CUDA test `cuda_int8_kv_cache_matches_f16_cache`.
- Max |Δlogit| is measured against f32 K/V, for groups of one head vector and of 32 values, and with
  the first 4 positions kept exact.

Summary:

| model | K error (mean, all positions) | V error, position 0 | V error, positions ≥ 1 | V crest at position 0 / elsewhere |
|---|---|---|---|---|
| SmolLM2-360M | 0.011 | 0.0129 | 0.0067–0.0071 | 5.8 / 3.0 |
| Llama-3.2-1B | 0.009 | 0.0146 | 0.0066–0.0072 | 6.5 / 3.1 |
| Llama-3.2-3B | 0.012 | 0.0214 | 0.0080–0.0084 | 9.5 / 3.6 |

- Position 0 is the attention sink: the first token, which receives a large share of attention. Its
  V vector carries 2–2.6x the error of every other position, because its crest factor is 2–2.6x.
- K error is flat across positions and layers (0.7–1.5% mean). The worst heads stay below 2%.
- At a 1-token prompt with Q8_0 weights, the codec alone moves the logits by up to 4.31 (bound 3.0).
  Keeping positions 0–3 exact lowers that to 2.38; a finer 32-value group lowers it to 3.15. At 17
  and 130 tokens every variant stays within 1.4.
