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
    let head = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\ncontent-length:";
    send(at, &format!("{head} {}\r\n\r\n{b}", b.len()))
}

#[test]
fn a_second_turn_reuses_the_first_and_gives_the_same_answer() {
    let spec = TinySpec::default();
    let model = LlamaModel::load(&tiny_gguf(spec, GgmlDType::Q8_0), &Device::Cpu).unwrap();
    let md = HashMap::from([
        ("tokenizer.ggml.eos_token_id".to_string(), Gguf::U32(2)),
        (
            "tokenizer.chat_template".to_string(),
            Gguf::String("<|im_start|><|im_end|>".into()),
        ),
    ]);
    let tok = Tokenizer::load(&tiny_tokenizer(spec.vocab), &md).unwrap();
    let cfg = SessionConfig {
        max_ctx: 200,
        cache: CacheKind::Contiguous,
        kv_dtype: DType::F16,
        prefill_chunk: 512,
        reuse_prefix: true,
        kvx_pool_contexts: 1,
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let at = listener.local_addr().unwrap();
    let client = std::thread::spawn(move || {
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
            ("stream", json!(true)),
            ("temperature", json!(0.7)),
            ("n", json!(2)),
            ("stop", json!(["t5"])),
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
    });
    let mut session = Session::new(&model, cfg).unwrap();
    mininfer::serve::serve(&listener, &mut session, &tok, None, "tiny", Some(12)).unwrap();
    client.join().unwrap();
}
