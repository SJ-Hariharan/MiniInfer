//! `mininfer serve` on a synthetic model: true token counts, a cache that can be switched off, the same answer either way.

mod common;

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};

use candle_core::quantized::{gguf_file::Value as Gguf, GgmlDType};
use candle_core::{DType, Device};
use common::{tiny_gguf, tiny_tokenizer, TinySpec};
use mininfer::generate::{Session, SessionConfig};
use mininfer::kv_cache::CacheKind;
use mininfer::model::LlamaModel;
use mininfer::tokenizer::Tokenizer;
use serde_json::{json, Value};

fn send(at: SocketAddr, raw: &str) -> (u16, Value) {
    let mut s = TcpStream::connect(at).unwrap();
    s.write_all(raw.as_bytes()).unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    let (head, body) = r.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    (status, serde_json::from_str(body).unwrap())
}

fn chat(at: SocketAddr, body: Value) -> (u16, Value) {
    let b = body.to_string();
    let head = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:1\r\ncontent-length:";
    send(at, &format!("{head} {}\r\n\r\n{b}", b.len()))
}

/// The events of a streamed answer, and whether the end mark came last.
fn stream(at: SocketAddr, body: Value) -> (Vec<Value>, bool) {
    let b = body.to_string();
    let mut s = TcpStream::connect(at).unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{b}",
        b.len()
    )
    .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    let (head, body) = r.split_once("\r\n\r\n").unwrap();
    assert!(
        head.starts_with("HTTP/1.1 200") && head.contains("text/event-stream"),
        "{head}"
    );
    let mut data: Vec<_> = body
        .split("\n\n")
        .filter_map(|e| e.strip_prefix("data: "))
        .collect();
    let done = data.last() == Some(&"[DONE]");
    data.retain(|d| *d != "[DONE]");
    (
        data.iter()
            .map(|d| serde_json::from_str(d).unwrap())
            .collect(),
        done,
    )
}

/// The words of the test tokenizer, or the tokens of a tokenizer that works on bytes.
#[derive(Clone, Copy, PartialEq)]
enum Text {
    Words,
    Bytes,
}

fn load(text: Text) -> (LlamaModel, Tokenizer) {
    let spec = TinySpec {
        vocab: match text {
            Text::Words => TinySpec::default().vocab,
            Text::Bytes => 270,
        },
        ..Default::default()
    };
    let model = LlamaModel::load(&tiny_gguf(spec, GgmlDType::Q8_0), &Device::Cpu).unwrap();
    let mut md = HashMap::from([
        ("tokenizer.ggml.eos_token_id".to_string(), Gguf::U32(2)),
        (
            "tokenizer.chat_template".to_string(),
            Gguf::String("<|im_start|><|im_end|>".into()),
        ),
    ]);
    if text == Text::Words {
        let tok = Tokenizer::load(&tiny_tokenizer(spec.vocab), &md).unwrap();
        return (model, tok);
    }
    // As in GPT-2: a byte that cannot be seen is written as one of the characters from 256 on.
    let visible = |b: u32| matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
    let hidden = (0..256u32)
        .filter(|b| !visible(*b))
        .zip(256..)
        .map(|(_, c)| c);
    let mut tokens: Vec<String> = ["<|im_start|>", "<|im_end|>", "<|end|>"]
        .map(String::from)
        .into();
    let bytes = (0..256).filter(|b| visible(*b)).chain(hidden);
    tokens.extend(bytes.map(|c| char::from_u32(c).unwrap().to_string()));
    tokens.extend(
        [
            "{\"", "\":", "\"}", "{}", ",\"", "tr", "ue", ":[", "]}", "1}", "\"a",
        ]
        .map(String::from),
    );
    assert_eq!(tokens.len(), 270);
    let types = (0..270)
        .map(|i| Gguf::I32(if i < 3 { 3 } else { 1 }))
        .collect();
    let text = |t: &str| Gguf::String(t.into());
    md.extend([
        ("tokenizer.ggml.model".to_string(), text("gpt2")),
        ("tokenizer.ggml.pre".to_string(), text("smollm")),
        (
            "tokenizer.ggml.tokens".to_string(),
            Gguf::Array(tokens.iter().map(|t| text(t)).collect()),
        ),
        ("tokenizer.ggml.token_type".to_string(), Gguf::Array(types)),
        ("tokenizer.ggml.merges".to_string(), Gguf::Array(vec![])),
    ]);
    (model, Tokenizer::from_gguf(&md).unwrap())
}

/// Starts a server that never returns. It runs beside the test, so that a failed check ends the test at once.
fn start(
    text: Text,
    run: impl FnOnce(TcpListener, LlamaModel, std::sync::Arc<Tokenizer>) + Send + 'static,
) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let at = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        let (model, tok) = load(text);
        run(listener, model, std::sync::Arc::new(tok));
    });
    at
}

fn one_at_a_time() -> SocketAddr {
    one_at_a_time_with(CacheKind::Contiguous, Text::Words)
}

fn one_at_a_time_with(cache: CacheKind, text: Text) -> SocketAddr {
    let cfg = SessionConfig {
        max_ctx: 200,
        cache,
        kv_dtype: DType::F16,
        prefill_chunk: 512,
        reuse_prefix: true,
        kvx_pool_contexts: 2,
    };
    start(text, move |listener, model, tok| {
        let mut session = Session::new(&model, cfg).unwrap();
        assert!(session.set_drafter(Some(Box::<mininfer::draft::Lookup>::default())));
        mininfer::serve::serve(&listener, &mut session, &tok, None, "tiny", None).unwrap();
    })
}

#[cfg(feature = "kvcachex")]
fn several_at_a_time() -> SocketAddr {
    several_at_a_time_with(Text::Words)
}

#[cfg(feature = "kvcachex")]
fn several_at_a_time_with(text: Text) -> SocketAddr {
    use mininfer::batch::{BatchConfig, BatchEngine, BatchOptions, CacheSource, Schedule};
    let cfg = BatchConfig {
        max_batch: 3,
        max_ctx: 200,
        prefill_chunk: 512,
        schedule: Schedule::Chunked { budget: 16 },
    };
    start(text, move |listener, model, tok| {
        let engine = || {
            let geom = model.kv_geometry(200, DType::F16);
            let pool = mininfer::kvx_adapter::KvxPool::new(geom, &Device::Cpu, 4, 150, true)?;
            let source = CacheSource::Kvx {
                pool,
                gather_only: false,
            };
            let opts = BatchOptions {
                kv_dtype: DType::F16,
                ..Default::default()
            };
            let mut e = BatchEngine::with_options(&model, cfg, source, opts)?;
            let new =
                || Box::<mininfer::draft::Lookup>::default() as Box<dyn mininfer::draft::Drafter>;
            assert!(e.set_drafter(Some(std::rc::Rc::new(new)))?);
            Ok(e)
        };
        mininfer::serve::serve_batch(&listener, engine, &tok, None, "tiny", None).unwrap();
    })
}

#[test]
fn a_second_turn_reuses_the_first_and_gives_the_same_answer() {
    check(one_at_a_time());
}

/// Here a prompt can be found in the cache although other requests came between.
#[cfg(feature = "kvcachex")]
#[test]
fn a_block_cache_behind_one_request_at_a_time_can_be_bypassed_too() {
    check(one_at_a_time_with(CacheKind::Kvcachex, Text::Words));
}

#[test]
fn what_is_not_for_this_server_is_refused_and_clients_that_misbehave_harm_nobody() {
    let at = one_at_a_time();
    let body =
        json!({"messages": [{"role": "user", "content": "t5"}], "max_tokens": 2}).to_string();
    let with = |headers: &str, body: &str| {
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\n{headers}Content-Length: {}\r\n\r\n",
            body.len()
        );
        let (status, v) = send(at, &(head + body));
        (
            status,
            v["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
        )
    };
    // A web page of another host, by its own name or by one that was made to point here.
    for (headers, want) in [
        ("Host: localhost:8080\r\n", 200),
        ("Host: [::1]:8080\r\n", 200),
        ("Host: 127.0.0.1\r\nOrigin: http://localhost:3000\r\n", 200),
        ("Host: evil.example:8080\r\n", 403),
        ("Host: localhost.evil.example\r\n", 403),
        (
            "Host: 127.0.0.1:8080\r\nOrigin: https://evil.example\r\n",
            403,
        ),
        ("Host: 127.0.0.1:8080\r\nOrigin: null\r\n", 403),
    ] {
        assert_eq!(with(headers, &body).0, want, "{headers}");
    }
    // The answer arrives although the client was still sending.
    let (status, why) = with("", &"x".repeat(5 << 20));
    assert!(status == 413 && why.contains("4 MiB"), "{status} {why}");
    // What the model would not see is refused by name; what is empty is not.
    let message = |extra: Value| {
        let mut m = json!({"role": "user", "content": "t5"});
        m.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        chat(at, json!({"messages": [m], "max_tokens": 2}))
    };
    assert_eq!(message(json!({"tool_calls": [], "refusal": null})).0, 200);
    let (status, v) = message(json!({"name": "Bob"}));
    assert!(status == 400 && v.to_string().contains("'name'"), "{v}");
    let ask = |extra: Value| {
        let mut q: Value = serde_json::from_str(&body).unwrap();
        q.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        chat(at, q).0
    };
    // This model has no such switch.
    assert_eq!(
        ask(json!({"chat_template_kwargs": {"enable_thinking": false}})),
        400
    );
    assert_eq!(
        ask(json!({"chat_template_kwargs": {"enable_thinking": true}})),
        200
    );
    assert_eq!(ask(json!({"chat_template_kwargs": {"other": 1}})), 400);
    // Every stop string is searched for after every token.
    assert_eq!(ask(json!({"stop": vec!["~"; 16]})), 200);
    assert_eq!(ask(json!({"stop": vec!["~"; 17]})), 400);
    assert_eq!(ask(json!({"stop": "~".repeat(5000)})), 400);
    // A header may hold any bytes.
    let mut s = TcpStream::connect(at).unwrap();
    s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nX-Name: caf\xe9\r\n\r\n")
        .unwrap();
    let mut told = String::new();
    s.read_to_string(&mut told).unwrap();
    assert!(told.starts_with("HTTP/1.1 200"), "{told}");
    // More connections than it takes: the ones too many are told so, and then all is as before.
    let silent: Vec<_> = (0..140).map(|_| TcpStream::connect(at).unwrap()).collect();
    std::thread::sleep(std::time::Duration::from_millis(300));
    let mut s = TcpStream::connect(at).unwrap();
    let mut told = String::new();
    s.read_to_string(&mut told).unwrap();
    assert!(told.starts_with("HTTP/1.1 503"), "{told}");
    drop(silent);
    std::thread::sleep(std::time::Duration::from_millis(300));
    assert_eq!(with("", &body).0, 200);
}

/// With an API key, only a request that shows it gets an answer, and none gets to know the key.
#[test]
fn with_a_key_strangers_get_nothing() {
    let key = || Some(mininfer::access::ApiKey::new("correct-horse-battery").unwrap());
    let at = start(Text::Words, move |listener, model, tok| {
        let cfg = SessionConfig {
            max_ctx: 200,
            cache: CacheKind::Contiguous,
            kv_dtype: DType::F16,
            prefill_chunk: 512,
            reuse_prefix: true,
            kvx_pool_contexts: 2,
        };
        let mut session = Session::new(&model, cfg).unwrap();
        mininfer::serve::serve(&listener, &mut session, &tok, None, "tiny", key()).unwrap();
    });
    let body =
        json!({"messages": [{"role": "user", "content": "t5"}], "max_tokens": 2}).to_string();
    let ask = |what: &str, headers: &str, body: &str| {
        let n = body.len();
        send(
            at,
            &format!("{what} HTTP/1.1\r\n{headers}Content-Length: {n}\r\n\r\n{body}"),
        )
    };
    let chat = "POST /v1/chat/completions";
    for headers in [
        "",
        "Host: 127.0.0.1\r\n",
        "Authorization: Bearer correct-horse-batterY\r\n",
        "Authorization: Bearer correct-horse\r\n",
        "Authorization: correct-horse-battery\r\n",
        "X-Authorization: Bearer correct-horse-battery\r\n",
    ] {
        for (what, body) in [(chat, &body[..]), ("GET /v1/models", ""), ("GET /x", "")] {
            let (status, v) = ask(what, headers, body);
            assert_eq!(status, 401, "{what} {headers}");
            assert!(!v.to_string().contains("horse"), "{v}");
        }
    }
    // A machine may be called anything once there is a key; web pages of others stay out.
    let good = "Host: gpu-box.lan:8080\r\nauthorization: Bearer correct-horse-battery\r\n";
    assert_eq!(ask(chat, good, &body).0, 200);
    assert_eq!(ask("GET /v1/models", good, "").0, 200);
    let page = format!("{good}Origin: https://evil.example\r\n");
    assert_eq!(ask(chat, &page, &body).0, 403);
    assert_eq!(ask("GET /health", "", "").0, 200);
    // A stranger's body is not even read: the answer comes although it never does.
    let mut s = TcpStream::connect(at).unwrap();
    write!(s, "{chat} HTTP/1.1\r\nContent-Length: 4000000\r\n\r\n").unwrap();
    let mut told = String::new();
    s.set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    s.read_to_string(&mut told).unwrap();
    assert!(told.starts_with("HTTP/1.1 401") && told.contains("WWW-Authenticate: Bearer"));
}

/// A client that has its answer and goes on sending, a little at a time, must not keep its connection: there are only 128.
#[test]
fn a_client_that_never_stops_sending_is_let_go() {
    let at = one_at_a_time();
    // One has its answer, the other never ends its headers.
    let clients = [
        &b"GET /x HTTP/1.1\r\nHost: localhost\r\n\r\n"[..],
        b"GET /x HTTP/1.1\r\nX: ",
    ];
    let clients = clients.map(|begin| {
        std::thread::spawn(move || {
            let mut s = std::net::TcpStream::connect(at).unwrap();
            s.write_all(begin).unwrap();
            let start = std::time::Instant::now();
            // The first byte after the server has closed is answered with a reset, and the next one fails.
            while s.write_all(b"x").is_ok() {
                assert!(start.elapsed().as_secs() < 15, "still connected");
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
            assert!(start.elapsed().as_secs() >= 5, "it had no time");
        })
    });
    for c in clients {
        c.join().unwrap();
    }
}

#[test]
fn without_a_key_other_machines_cannot_be_served() {
    let (model, tok) = load(Text::Words);
    let cfg = SessionConfig {
        max_ctx: 200,
        cache: CacheKind::Contiguous,
        kv_dtype: DType::F16,
        prefill_chunk: 512,
        reuse_prefix: true,
        kvx_pool_contexts: 2,
    };
    let mut session = Session::new(&model, cfg).unwrap();
    let l = TcpListener::bind("0.0.0.0:0").unwrap();
    let tok = std::sync::Arc::new(tok);
    let why = mininfer::serve::serve(&l, &mut session, &tok, None, "tiny", None).unwrap_err();
    assert!(why.to_string().contains("API key"), "{why}");
}

/// With `response_format`, an answer is a JSON object, or the beginning of one if the limit cuts it. The model here is random: it
/// would not write one by itself.
#[test]
fn answers_in_json() {
    let ask = |at: SocketAddr, seed: u64, json: bool| {
        let mut q = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 40, "seed": seed, "temperature": (seed % 3)});
        if json {
            q["response_format"] = json!({"type": "json_object"});
        }
        let (status, r) = chat(at, q);
        assert_eq!(status, 200, "{r}");
        let c = &r["choices"][0];
        (
            c["message"]["content"].as_str().unwrap().to_string(),
            c["finish_reason"].clone(),
        )
    };
    let parses = |t: &str| serde_json::from_str::<serde_json::Map<String, Value>>(t).is_ok();
    let alone = one_at_a_time_with(CacheKind::Contiguous, Text::Bytes);
    let answers: Vec<_> = (0..40).map(|seed| ask(alone, seed, true)).collect();
    let mut whole = 0;
    for (text, reason) in &answers {
        if reason == "stop" {
            assert!(parses(text), "{text}");
            whole += 1;
        } else {
            let mut j = mininfer::json::Json::default();
            // The cut may go through a character.
            let text = text.trim_end_matches('\u{fffd}');
            assert!(
                text.bytes().all(|b| j.push(b)) && !j.is_complete(),
                "{text}"
            );
        }
    }
    assert!(whole > 2 && whole < 40, "{whole}");
    assert!(!(0..10).any(|seed| parses(&ask(alone, seed, false).0)));
    #[cfg(feature = "kvcachex")]
    {
        let together = several_at_a_time_with(Text::Bytes);
        std::thread::scope(|s| {
            for (seed, want) in answers.iter().enumerate() {
                s.spawn(move || assert_eq!(&ask(together, seed as u64, true), want, "seed {seed}"));
            }
        });
    }
    let refused = |at: SocketAddr, format: Value| {
        let q = json!({"messages": [{"role": "user", "content": "t5"}], "max_tokens": 2, "response_format": format});
        let (status, v) = chat(at, q);
        assert_eq!(status, 400);
        v["error"]["message"].as_str().unwrap().to_string()
    };
    let schema = |schema: Value| json!({"type": "json_schema", "json_schema": {"name": "n", "strict": true, "schema": schema}});
    let why = refused(
        alone,
        schema(json!({"type": "object", "properties": {"zip": {"pattern": "a"}}})),
    );
    assert!(why.contains("'pattern' at #/properties/zip"), "{why}");
    for (format, word) in [
        (json!({"type": "json_schema", "json_schema": {}}), "schema"),
        (json!({"type": "json_schema"}), "json_schema"),
        (json!({"type": "json_object", "schema": {}}), "'schema'"),
        (json!({"type": "xml"}), "type"),
        (json!("json"), "object"),
    ] {
        let why = refused(alone, format);
        assert!(
            why.contains(word) && why.contains("response_format"),
            "{why}"
        );
    }
    // The names come in the order of the schema, which `json!` would sort. An answer that fits is always short enough here.
    let body = r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 80, "temperature": 1, "seed": SEED, "response_format":
        {"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object", "properties": {
            "why": {"type": "string", "maxLength": 8}, "answer": {"enum": ["yes", "no"]}, "n": {"type": "integer", "minimum": 1, "maximum": 40}},
            "required": ["why", "answer", "n"]}}}}"#;
    let ask = |at: SocketAddr, seed: usize| {
        let b = body.replace("SEED", &seed.to_string());
        let head = "POST /v1/chat/completions HTTP/1.1\r\ncontent-length:";
        let (status, r) = send(at, &format!("{head} {}\r\n\r\n{b}", b.len()));
        assert_eq!(status, 200, "{r}");
        let c = &r["choices"][0];
        (
            c["message"]["content"].as_str().unwrap().to_string(),
            c["finish_reason"].clone(),
        )
    };
    let answers: Vec<_> = (0..20).map(|seed| ask(alone, seed)).collect();
    let whole: Vec<_> = answers.iter().filter(|a| a.1 == "stop").collect();
    assert!(whole.len() > 2, "{answers:?}");
    for (text, _) in whole {
        let v: Value = serde_json::from_str(text).unwrap();
        assert!(
            ["yes", "no"].contains(&v["answer"].as_str().unwrap()),
            "{text}"
        );
        assert!((1..=40).contains(&v["n"].as_i64().unwrap()), "{text}");
        assert!(v["why"].as_str().unwrap().chars().count() <= 8, "{text}");
        assert!(text.find("\"why\"") < text.find("\"answer\""), "{text}");
    }
    #[cfg(feature = "kvcachex")]
    {
        let together = several_at_a_time_with(Text::Bytes);
        std::thread::scope(|s| {
            for (seed, want) in answers.iter().enumerate() {
                s.spawn(move || assert_eq!(&ask(together, seed), want, "seed {seed}"));
            }
        });
    }
    // A tokenizer that only knows whole words cannot do it, and says so.
    assert!(refused(one_at_a_time(), json!({"type": "json_object"})).contains("bytes"));
}

#[cfg(feature = "kvcachex")]
#[test]
fn a_huge_limit_is_only_a_limit() {
    let q =
        json!({"messages": [{"role": "user", "content": "t5"}], "max_tokens": u64::MAX, "seed": 1});
    let (alone, together) = (
        chat(one_at_a_time(), q.clone()),
        chat(several_at_a_time(), q),
    );
    assert_eq!((alone.0, together.0), (200, 200));
    assert_eq!(alone.1["choices"], together.1["choices"]);
}

#[cfg(feature = "kvcachex")]
#[test]
fn the_server_for_several_requests_passes_the_same_checks() {
    check(several_at_a_time());
}

/// If the engine fails, everybody who waits is told so, and the next request is answered by a new engine.
#[cfg(feature = "kvcachex")]
#[test]
fn the_server_goes_on_after_the_engine_failed() {
    use mininfer::batch::{BatchConfig, BatchEngine, CacheSource, Schedule};
    use mininfer::kv_cache::KvCache;
    let at = start(Text::Words, |listener, model, tok| {
        let first = std::cell::Cell::new(true);
        let engine = || {
            let geom = model.kv_geometry(64, DType::F32);
            let pool = mininfer::kvx_adapter::KvxPool::new(geom, &Device::Cpu, 4, 16, true)?;
            if first.replace(false) {
                // Somebody else holds every block of the first pool, for ever.
                let mut other = pool.sequence(false);
                other.start_request(&[5; 64])?;
                std::mem::forget(other);
            }
            let source = CacheSource::Kvx {
                pool,
                gather_only: false,
            };
            let cfg = BatchConfig {
                max_batch: 2,
                max_ctx: 64,
                prefill_chunk: 512,
                schedule: Schedule::Chunked { budget: 16 },
            };
            BatchEngine::new(&model, cfg, source)
        };
        mininfer::serve::serve_batch(&listener, engine, &tok, None, "tiny", None).unwrap();
    });
    let q = json!({"messages": [{"role": "user", "content": "t5"}], "max_tokens": 3});
    let (status, r) = chat(at, q.clone());
    assert_eq!((status, &r["error"]["type"]), (500, &json!("server_error")));
    assert_eq!(chat(at, q).0, 200);
}

/// Answers given at the same time are the answers given alone, a short one does not wait for a long one, and a client that does
/// not read its answer holds up nobody.
#[cfg(feature = "kvcachex")]
#[test]
fn several_requests_are_answered_at_the_same_time() {
    let (alone, together) = (one_at_a_time(), several_at_a_time());
    let ask = |i: usize| {
        let turns = json!([{"role": "user", "content": format!("t5 t6 t7 t{}", 10 + i)}]);
        json!({"messages": turns, "max_tokens": 10 + 9 * (i % 4), "temperature": (i % 2) * 2, "seed": i})
    };
    let text = |r: (u16, Value)| {
        assert_eq!(r.0, 200, "{}", r.1);
        r.1["choices"][0]["message"]["content"].clone()
    };
    let want: Vec<_> = (0..8).map(|i| text(chat(alone, ask(i)))).collect();
    let long = json!({"messages": [{"role": "user", "content": "t5 t6 t9"}], "max_tokens": 150, "stream": true});
    let whole = stream(alone, long.clone());
    let write = |q: &Value| {
        let b = q.to_string();
        let mut s = TcpStream::connect(together).unwrap();
        let head = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length:";
        write!(s, "{head} {}\r\n\r\n{b}", b.len()).unwrap();
        s
    };
    let _never_read = write(&long);
    let mut slow = write(&long);
    slow.read_exact(&mut [0; 20]).unwrap();
    std::thread::scope(|s| {
        for (i, want) in want.iter().enumerate() {
            s.spawn(move || assert_eq!(&text(chat(together, ask(i))), want, "request {i}"));
        }
    });
    let content = |(events, done): (Vec<Value>, bool)| {
        assert!(done);
        let parts = events.iter().map(|e| &e["choices"][0]["delta"]["content"]);
        parts.filter_map(Value::as_str).collect::<String>()
    };
    assert_eq!(content(stream(together, long)), content(whole));
    // A short answer that starts after a long one ends before it. (With most seeds, the model ends its answer early.)
    let long = |seed: u64| json!({"messages": [{"role": "user", "content": "t8 t9"}], "max_tokens": 170, "temperature": 2, "seed": seed});
    let full = |seed: &u64| chat(alone, long(*seed)).1["usage"]["completion_tokens"] == 170;
    let mut long = long((0..200).find(full).unwrap());
    long["stream"] = json!(true);
    let short_is_first = |_: &usize| {
        let (tell, order) = std::sync::mpsc::channel();
        let mut answer = write(&long);
        // It has started. A fixed pause does not work here: the whole answer takes about 5 ms.
        answer.read_exact(&mut [0; 20]).unwrap();
        std::thread::scope(|s| {
            let done = tell.clone();
            s.spawn(move || {
                let mut rest = String::new();
                answer.read_to_string(&mut rest).unwrap();
                assert!(rest.contains("[DONE]"));
                done.send("long").unwrap();
            });
            let mut q = ask(0);
            q["max_tokens"] = json!(1);
            assert_eq!(chat(together, q).0, 200);
            tell.send("short").unwrap();
        });
        order.recv().unwrap() == "short"
    };
    // The system can pause this thread for longer than the long answer takes, so one lost race proves nothing. A server that
    // answers one request after another loses all five.
    let won = (0..5).filter(short_is_first).count();
    assert!(won >= 3, "the short answer was first in {won} of 5");
}

fn check(at: SocketAddr) {
    assert_eq!(send(at, "GET /health HTTP/1.1\r\n\r\n").0, 200);
    assert_eq!(send(at, "GET /else HTTP/1.1\r\n\r\n").0, 404);
    assert_eq!(send(at, "nonsense\r\n\r\n").0, 400);
    let user = |t: &str| json!({"role": "user", "content": t});
    let (_, one) = chat(
        at,
        json!({"messages": [user("t5 t6 t7")], "max_tokens": 12}),
    );
    let u = &one["usage"];
    assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 0);
    let first = u["prompt_tokens"].as_u64().unwrap();
    let written = first + u["completion_tokens"].as_u64().unwrap() - 1;

    let answer = &one["choices"][0]["message"];
    let turns = [user("t5 t6 t7"), answer.clone(), user("t8 t9")];
    let ask = |cache: bool| {
        let q = json!({"messages": turns, "max_tokens": 12, "cache_prompt": cache, "temperature": 0, "seed": 1, "model": "x"});
        let (status, r) = chat(at, q);
        assert_eq!(status, 200, "{r}");
        (
            r["choices"][0]["message"]["content"].clone(),
            r["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64(),
        )
    };
    let (hit, cached) = ask(true);
    assert!(
        cached > Some(first) && cached <= Some(written),
        "{cached:?} of {written}"
    );
    assert_eq!(ask(false), (hit, Some(0)));

    for (key, value) in [
        ("temperature", json!(3)),
        ("top_p", json!(0)),
        ("n", json!(2)),
        ("stop", json!("")),
        ("logit_bias", json!({"5": 1})),
        ("frequency_penalty", json!(0.5)),
    ] {
        let mut q = json!({"messages": [user("t5")]});
        q[key] = value;
        assert_eq!(chat(at, q).0, 400, "{key} must be refused");
    }
    assert_eq!(chat(at, json!({"messages": []})).0, 400);
    assert_eq!(
        chat(at, json!({"messages": [user("t5")], "max_tokens": 0})).0,
        400
    );

    let text = |r: &Value| {
        r["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let q = |extra: Value| {
        let mut q = json!({"messages": [user("t5 t6 t7")], "max_tokens": 12});
        q.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        q
    };
    let whole = text(&one);

    // Streamed: the same text in pieces, then the reason, the usage and the end mark.
    let (events, done) = stream(
        at,
        q(json!({"stream": true, "stream_options": {"include_usage": true}})),
    );
    assert!(done);
    let (usage, chunks) = events.split_last().unwrap();
    assert_eq!(usage["usage"]["completion_tokens"], u["completion_tokens"]);
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let pieces: Vec<_> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(pieces.concat(), whole);
    assert!(pieces.len() > 3, "{pieces:?}");
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        one["choices"][0]["finish_reason"]
    );

    // A stop string ends the answer before it, streamed or not.
    let stop = whole.split(' ').nth(3).unwrap();
    let before = &whole[..whole.find(stop).unwrap()];
    let (_, cut) = chat(at, q(json!({"stop": stop})));
    assert_eq!(
        (text(&cut).as_str(), &cut["choices"][0]["finish_reason"]),
        (before, &json!("stop"))
    );
    let (events, _) = stream(at, q(json!({"stop": [stop], "stream": true})));
    let pieces: Vec<_> = events
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(pieces.concat(), before);

    // Sampling: the seed decides, and top_k 1 is greedy.
    let hot = |seed: u64| text(&chat(at, q(json!({"temperature": 2, "seed": seed}))).1);
    assert_eq!(hot(1), hot(1));
    assert_ne!(hot(1), hot(2));
    assert_eq!(
        text(&chat(at, q(json!({"temperature": 2, "top_k": 1}))).1),
        whole
    );

    // What ordinary clients send: text parts, neutral fields, the newer length field.
    let parts = json!([{"role": "user", "content": [{"type": "text", "text": "t5 t6 t7"}]}]);
    let (status, r) = chat(
        at,
        json!({"messages": parts, "max_completion_tokens": 12, "presence_penalty": 0, "tools": [], "logprobs": null}),
    );
    assert_eq!((status, text(&r)), (200, whole.clone()));
    assert_eq!(
        send(at, "GET /v1/models HTTP/1.1\r\n\r\n").1["data"][0]["id"],
        "tiny"
    );

    // A client that leaves in the middle of a streamed answer does not change the next one.
    let turns = json!([user("t5 t6 t7"), {"role": "assistant", "content": whole}, user("t9 t4")]);
    let b = json!({"messages": turns, "max_tokens": 60, "stream": true}).to_string();
    let mut gone = TcpStream::connect(at).unwrap();
    write!(
        gone,
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{b}",
        b.len()
    )
    .unwrap();
    gone.read_exact(&mut [0; 20]).unwrap();
    drop(gone);
    let after = |cache: bool| {
        let q = json!({"messages": turns, "max_tokens": 12, "cache_prompt": cache});
        text(&chat(at, q).1)
    };
    assert_eq!(after(true), after(false));

    // A client that connects and says nothing does not hold up the others.
    let silent = TcpStream::connect(at).unwrap();
    let t = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| assert_eq!(text(&chat(at, q(json!({}))).1), whole));
        }
    });
    assert!(t.elapsed().as_secs() < 8, "{:?}", t.elapsed());
    drop(silent);
    assert_eq!(chat(at, q(json!({}))).0, 200);
}
