# The server: access and answers in JSON

`mininfer serve` answers `/v1/chat/completions` in OpenAI's format. This page covers who may use it and what a request may ask of an answer.

## Who may use it

By default it listens on 127.0.0.1 and needs no key. Requests whose `Host` or `Origin` is another machine are refused, so web pages cannot use it.

To let other machines in, give it a key and an address:

```bash
openssl rand -hex 32 > key.txt && chmod 600 key.txt
```

```bash
mininfer serve --model model.gguf --host 0.0.0.0 --api-key-file key.txt
```

- Without a key it refuses to listen on any address but this machine's.
- Clients send `Authorization: Bearer <key>`, as OpenAI's libraries do. A request without the key gets status 401 before its body is read. `/health` needs no key.
- The key can also be in the environment variable `MININFER_API_KEY`. It is never an argument, because other users of the machine can see those. It needs at
  least 16 visible characters.
- A client has 10 seconds to send the headers and 60 more for the body, without a pause of 10 seconds. After the answer it has 10 seconds to close the connection, and 60 to take what is left of a long one, again without a pause of 10 seconds.
- At most 128 connections are open at a time; more get status 503, also for `/health`. Strangers count too, for up to 20 seconds each. So somebody who can reach the port can keep others out, without a key as
  well: open it to a network you trust, or put a proxy in front that limits connections per address.
- There is one key, and no users, limits per user or log of who asked what.

**There is no TLS.** Without it, the key and the text can be read on the way. Between machines, use a tunnel (`ssh -L 8080:127.0.0.1:8080 server`, which needs neither key nor
`--host`) or a reverse proxy that speaks TLS, such as Caddy or nginx, on the same machine. We leave TLS to them on purpose: certificates and their renewal are
their work, and a small server should not have its own version of it.

## Answers in JSON

`"response_format": {"type": "json_object"}` asks for any JSON object. `json_schema` asks for one that fits a schema:

```json
{"type": "json_schema", "json_schema": {"name": "person", "schema": {
  "type": "object",
  "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}},
  "required": ["name", "age"], "additionalProperties": false}}}
```

At each step only tokens that can still lead to such a document may be chosen. An answer that ends by itself therefore always parses and fits. One that `max_tokens`, the context
limit or a stop string cuts off does not. The form is guaranteed, the content is not.

Understood: `type` (also a list), `properties`, `required`, `additionalProperties`, `items`, `minItems`, `maxItems`, `minLength`, `maxLength`, `minimum`, `maximum`,
`exclusiveMinimum`, `exclusiveMaximum`, `enum`, `const`, `anyOf`, `oneOf` if its alternatives exclude each other, `allOf` with one entry, and `$ref` inside the schema, also
recursive. Notes such as `title`, `description`, `default` and `x-…` are skipped.

The rule is **narrow, never widen**:

- Any other keyword (`pattern`, `format`, `patternProperties`, `uniqueItems`, `not`, …) is refused by name and place with status 400. Skipping it would let through what the
  schema forbids.
- Some documents that fit are never written: names come in the order of the schema, and once a schema lists
  `properties`, other names come only where `additionalProperties` is given.
- At most 32 alternatives of the same type fit in one place; constants of that type beside them count as one. Where such places lie inside each other and begin alike, 32 ways to read an answer are followed at a time, in the
  order of the schema, and the others cannot be written.
- A schema may have 50,000 values, 20,000 places, names of 512 bytes and 20,000 pairs of `oneOf` alternatives. What it holds once every `$ref` is followed is limited too. Larger ones are refused.
- In `oneOf`, give each alternative a `type`: without one, a schema for objects also allows every other value, so the alternatives do not exclude each other.
- Numbers have at most 20 digits before and after the point. Whole numbers, and numbers with bounds, have at most 18 before it, 9 decimals and no exponent; bounds are read to 9 decimals. Nesting ends at 64 levels.
- A keyword of a type that `type` does not name (`minLength` beside `"type": "integer"`) says nothing, as in JSON Schema.

`stop` takes up to 16 strings with 4096 bytes together.

### How this was checked

- The tests write thousands of random documents for some thirty schemas, by letting only the tokens through that the matcher allows, and check each with a validator that shares no code
  with it (`src/json.rs`). In 8 of the 120 documents per schema, every step also compares the choice of tokens with trying each token alone.
- `examples/schema_bench.rs` reads [MaskBench](https://github.com/guidance-ai/jsonschemabench), 11,306 schemas with documents that fit or do not. MiniInfer understands 4,550 of them. Of the
  6,717 documents that these forbid, it let none through; of the 5,733 that they allow, it took 5,537: the rest are of the kinds listed above.
- The choice costs little: with Qwen3's 151,936 tokens 0.2 ms per token (median, M1; 99% under 0.5 ms; the longest of 44,909 took 2.4 ms), and reading a schema 9 µs ([data](../results/raw/json-schema-2026-12-25/)).
