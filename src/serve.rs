//! `mininfer serve`: the smallest HTTP server that a cache checker can talk to. One thread, one request at a time, greedy
//! sampling, no streaming. `POST /v1/chat/completions` reads `messages`, `max_tokens` and `cache_prompt`, and reports the true
//! number of prompt tokens whose K/V came from the previous request. Fields that make no difference to greedy sampling are
//! accepted (`HARMLESS`), every other field is refused by name. It is a test tool: no TLS, no authentication, and the command binds to 127.0.0.1 only.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::error::{MiError, Result};
use crate::generate::{Session, StopReason};
use crate::sampling::{Sampler, SamplingParams};
use crate::tokenizer::Tokenizer;

const MAX_BODY: usize = 1 << 20;

#[derive(Deserialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<Message>,
    max_tokens: Option<usize>,
    /// llama-server's name for it: `false` computes the whole prompt again.
    cache_prompt: Option<bool>,
    temperature: Option<f64>,
    stream: Option<bool>,
    n: Option<usize>,
    #[serde(flatten)]
    other: serde_json::Map<String, Value>,
}

const HARMLESS: [&str; 5] = ["model", "seed", "top_k", "top_p", "user"];

/// Serves requests one after another, for ever or until `max_requests` connections were handled (for tests). `bos` is put
/// in front of prompts that do not start with it.
pub fn serve(
    listener: &TcpListener,
    session: &mut Session,
    tok: &Tokenizer,
    bos: Option<u32>,
    model: &str,
    max_requests: Option<usize>,
) -> Result<()> {
    for (i, stream) in listener.incoming().enumerate() {
        // A client that goes away must not stop the server.
        if let Err(e) = stream.and_then(|s| connection(s, session, tok, bos, model)) {
            eprintln!("connection: {e}");
        }
        if max_requests.is_some_and(|m| i + 1 >= m) {
            break;
        }
    }
    Ok(())
}

fn connection(
    stream: TcpStream,
    session: &mut Session,
    tok: &Tokenizer,
    bos: Option<u32>,
    model: &str,
) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut r = BufReader::new(stream);
    let (status, body) = match read_request(&mut r)? {
        Err(why) => ("400 Bad Request", error(&why)),
        Ok((method, path, body)) => match (method.as_str(), path.as_str()) {
            ("GET", "/health") => ("200 OK", json!({"status": "ok"})),
            ("POST", "/v1/chat/completions") => match chat(&body, session, tok, bos, model) {
                Ok(v) => ("200 OK", v),
                Err(e) => ("400 Bad Request", error(&e.to_string())),
            },
            _ => (
                "404 Not Found",
                error("only GET /health and POST /v1/chat/completions exist"),
            ),
        },
    };
    let body = body.to_string();
    let mut s = r.into_inner();
    write!(
        s,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    s.flush()
}

fn error(why: &str) -> Value {
    json!({"error": {"message": why, "type": "invalid_request_error"}})
}

type Request = (String, String, Vec<u8>);

/// Method, path and body. The inner error is a request this server does not understand.
fn read_request(r: &mut impl BufRead) -> std::io::Result<std::result::Result<Request, String>> {
    let mut head = Read::by_ref(r).take(16 << 10);
    let mut line = String::new();
    head.read_line(&mut line)?;
    let mut words = line.split_whitespace().map(str::to_string);
    let (Some(method), Some(path)) = (words.next(), words.next()) else {
        return Ok(Err("not an HTTP request".into()));
    };
    let mut len = 0;
    loop {
        let mut h = String::new();
        if head.read_line(&mut h)? == 0 {
            return Ok(Err(
                "the headers are incomplete or larger than 16 KiB".into()
            ));
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        let (name, value) = h.split_once(':').unwrap_or((h, ""));
        if name.eq_ignore_ascii_case("content-length") {
            match value.trim().parse() {
                Ok(n) if n <= MAX_BODY => len = n,
                _ => return Ok(Err("Content-Length must be a number up to 1 MiB".into())),
            }
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            return Ok(Err("send Content-Length, not Transfer-Encoding".into()));
        }
    }
    let mut body = vec![0; len];
    r.read_exact(&mut body)?;
    Ok(Ok((method, path, body)))
}

fn chat(
    body: &[u8],
    session: &mut Session,
    tok: &Tokenizer,
    bos: Option<u32>,
    model: &str,
) -> Result<Value> {
    let bad = |why: &str| MiError::Config(why.into());
    let q: ChatRequest = serde_json::from_slice(body).map_err(|e| bad(&format!("request: {e}")))?;
    if let Some((name, _)) = q
        .other
        .iter()
        .find(|(k, v)| !v.is_null() && !HARMLESS.contains(&k.as_str()))
    {
        return Err(bad(&format!("the field '{name}' is not supported")));
    }
    if q.stream == Some(true) || q.n.is_some_and(|n| n != 1) {
        return Err(bad("streaming and n > 1 are not supported"));
    }
    if q.temperature.is_some_and(|t| t != 0.0) {
        return Err(bad("only temperature 0 is supported"));
    }
    let messages: Vec<_> = q
        .messages
        .iter()
        .map(|m| (m.role.as_str(), m.content.as_str()))
        .collect();
    let mut ids = tok.encode(&tok.chat_messages(&messages)?)?;
    if bos.is_some() && ids.first() != bos.as_ref() {
        ids.splice(0..0, bos);
    }
    if q.cache_prompt == Some(false) {
        session.reset()?;
    }
    let mut greedy = Sampler::new(SamplingParams::default());
    let (out, stats) = session.generate(
        &ids,
        q.max_tokens.unwrap_or(256),
        &mut greedy,
        |_| Ok(true),
        |id| tok.is_stop(id),
    )?;
    let text: Vec<u32> = out.iter().copied().filter(|&id| !tok.is_stop(id)).collect();
    Ok(json!({
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": tok.decode(&text)?},
            "finish_reason": if matches!(stats.stop, StopReason::Eos) { "stop" } else { "length" },
        }],
        "usage": {
            "prompt_tokens": ids.len(),
            "completion_tokens": out.len(),
            "total_tokens": ids.len() + out.len(),
            "prompt_tokens_details": {"cached_tokens": stats.reused_tokens},
        },
    }))
}
