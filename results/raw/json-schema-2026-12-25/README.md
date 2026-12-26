# JSON schemas against MaskBench (Apple M1, 2026-12-25)

[MaskBench](https://github.com/guidance-ai/jsonschemabench) at `9a94995b9279ae3af3aed4b2629172790b968d14`, directory `maskbench/data`: 11,306 schemas, each with documents that fit it or do not.
MiniInfer: 2d011f5 with the changes that this folder was committed with, one thread.

```bash
cargo run --release --locked --example schema_bench -- jsonschemabench/maskbench/data models/qwen3-tokenizer.json models/qwen3-0.6b-q8_0.gguf
```

| | Qwen3 (`qwen3.txt`) | SmolLM2 (`smollm2.txt`) |
|---|---|---|
| schemas understood | 4,550 of 11,306 | the same |
| documents that these forbid: let through | **0** of 6,717 | the same |
| documents that they allow: taken | 5,537 of 5,733 | the same |
| reading a schema, median / 99% | 9 / 112 µs | 9 / 111 µs |
| choosing the possible tokens, median / 99% / longest | 0.21 / 0.36 / 2.4 ms | 0.07 / 0.08 / 1.0 ms |

- The other 6,756 schemas are refused with a reason, not misread. The files list the most frequent reasons.
- A document that fits can be refused because the rule is "narrow, never widen" ([docs/server.md](../../../docs/server.md)): it was tried as it stands and with its names in the order of the schema.
- This checks the matcher, not a model. Other programs understand more of these schemas; we did not run them here.
