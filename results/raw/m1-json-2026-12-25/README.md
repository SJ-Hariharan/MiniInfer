# Answers in JSON from real models (Apple M1, 4 threads, 2026-12-25)

Six questions, greedy and at temperature 0.8, up to 200 tokens, with and without `"response_format": {"type": "json_object"}`. MiniInfer 0f50e97 with work that was then uncommitted.

```
mininfer serve --model M --cache kvcachex --kv-dtype f16 --threads 4 --max-ctx 1024
python3 json_check.py http://127.0.0.1:8080
```

| | answers that parse as a JSON object, with it | without it |
|---|---|---|
| SmolLM2-360M Q8_0 | 12 of 12 | 6 of 12 |
| Qwen3-0.6B Q8_0 | 12 of 12 | 0 of 12 |

Without it, Qwen3 thinks first, and the limit cut 11 of its 12 answers; with it, the server asks for an answer without thoughts. One of the six questions does not ask for JSON at all.
**The format is guaranteed, the content is not:** asked for three cities with their countries, SmolLM2 wrote valid JSON with nonsense in it.
