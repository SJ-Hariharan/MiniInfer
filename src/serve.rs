//! `mininfer serve`: a small HTTP server with the OpenAI chat API, for one machine. `POST /v1/chat/completions` (streaming or
//! not) and `GET /v1/models`, `/health`. Clients may connect at the same time; their requests are read in parallel. [`serve`]
//! answers them one after another, in the order in which they arrived; [`serve_batch`] answers several at once.
//! Greedy sampling is the default, so an answer can be repeated. The usage reports the true number of prompt tokens whose K/V
//! was already there. A field that would change the answer and is not supported is refused by name.
//! It is reachable from this machine only, unless it has an API key ([`ApiKey`]). There is no TLS: over a network, put it behind a
//! reverse proxy or an SSH tunnel, or the key and the texts travel in the clear.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{json, Value};

use crate::access::ApiKey;
use crate::batch::{BatchEngine, Request, RequestResult};
use crate::error::{MiError, Result};
use crate::generate::{Session, StopReason};
use crate::json::{Json, Tokens};
use crate::sampling::{Sampler, SamplingParams};
use crate::schema::{Schema, Tree};
use crate::tokenizer::{TokenStream, Tokenizer};

const MAX_BODY: usize = 4 << 20;
const TIMEOUT: Duration = Duration::from_secs(10);
/// For a whole request after its headers, and for the rest of an answer when the model is done, so that a client cannot hold a
/// connection by sending or taking a byte now and then. The headers have `TIMEOUT`.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// Requests that were read and wait for the model. More clients wait in their connection.
pub const QUEUE: usize = 64;
/// Connections open at the same time. More are turned away: the system limits files and threads.
const CONNECTIONS: usize = 128;
/// Stop strings of a request, and their bytes together: all are searched for after every token.
const STOPS: usize = 16;
const STOPS_LEN: usize = 4096;

#[derive(Deserialize)]
struct Message {
    role: String,
    content: Content,
    #[serde(flatten)]
    other: serde_json::Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
struct Part {
    r#type: String,
    text: Option<String>,
    #[serde(flatten)]
    other: serde_json::Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
}

/// As llama-server and vLLM take them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TemplateSwitches {
    /// `false`: a model that can think first answers at once.
    enable_thinking: Option<bool>,
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<Message>,
    max_tokens: Option<usize>,
    /// The newer name of `max_tokens`.
    max_completion_tokens: Option<usize>,
    /// llama-server's name for it: `false` computes the whole prompt again.
    cache_prompt: Option<bool>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    seed: Option<i64>,
    stop: Option<Stop>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    n: Option<usize>,
    chat_template_kwargs: Option<TemplateSwitches>,
    /// Kept in order, because the names in an answer come in the order of the schema.
    response_format: Option<Tree>,
    #[serde(flatten)]
    other: serde_json::Map<String, Value>,
}

/// Accepted with any value, because they do not change the answer.
const HARMLESS: [&str; 2] = ["model", "user"];

/// Fields of the API that are not implemented, but mean nothing with this value. Clients send them.
fn is_neutral(name: &str, v: &Value) -> bool {
    if v.is_null() {
        return true;
    }
    match name {
        "frequency_penalty" | "presence_penalty" | "min_p" => v.as_f64() == Some(0.0),
        "logprobs" => v == &json!(false),
        "tools" => v == &json!([]),
        _ => HARMLESS.contains(&name),
    }
}

/// One of the `CONNECTIONS`, held by whoever still has to do with it.
type Place = Arc<Arc<()>>;

/// What the connection threads need to know.
struct Front {
    tok: Arc<Tokenizer>,
    /// Put in front of prompts that do not start with it.
    bos: Option<u32>,
    models: Value,
    key: Option<ApiKey>,
    /// For answers in JSON; made when the first is asked for.
    json: OnceLock<std::result::Result<Arc<Tokens>, String>>,
}

impl Front {
    fn json(&self) -> Result<Arc<Tokens>> {
        let new = || self.tok.json_tokens().map(Arc::new);
        let tokens = self.json.get_or_init(|| new().map_err(|e| e.to_string()));
        tokens.clone().map_err(MiError::Config)
    }
}

/// A valid question, and the client that waits for the answer.
struct Asked {
    q: Question,
    to: TcpStream,
    gone: Arc<AtomicBool>,
    /// Counts as an open connection until the answer is written.
    open: Place,
}

impl Asked {
    fn gone(&self) -> bool {
        self.gone.load(Ordering::Relaxed)
    }
}

/// Accepts connections for ever. Each has a thread, which reads the request, answers what needs no model, and refuses what is
/// not valid. So neither a client that sends nothing nor one that sends a book holds up the model.
fn accept(
    listener: &TcpListener,
    tok: &Arc<Tokenizer>,
    bos: Option<u32>,
    model: &str,
    key: Option<ApiKey>,
) -> Result<Receiver<Asked>> {
    if key.is_none() && !listener.local_addr()?.ip().is_loopback() {
        return Err(MiError::Config(
            "without an API key, the server may only listen on 127.0.0.1 or ::1".into(),
        ));
    }
    let listener = listener.try_clone()?;
    let front = Arc::new(Front {
        tok: tok.clone(),
        bos,
        key,
        json: OnceLock::new(),
        models: json!({"object": "list", "data": [{"id": model, "object": "model", "owned_by": "local"}]}),
    });
    let (send, requests) = mpsc::sync_channel(QUEUE);
    // Its copies count the open connections.
    let open = Arc::new(());
    let accept = move || {
        for s in listener.incoming() {
            // Without files or threads left, wait for connections to end instead of trying again at once.
            let failed = |e: std::io::Error| {
                eprintln!("connection: {e}");
                std::thread::sleep(Duration::from_millis(100));
            };
            let mut s = match s {
                Ok(s) => s,
                Err(e) => {
                    failed(e);
                    continue;
                }
            };
            if Arc::strong_count(&open) > CONNECTIONS {
                let _ = s.set_write_timeout(Some(Duration::from_millis(100)));
                let _ = respond(&mut s, BUSY, &error("too many open connections"));
                continue;
            }
            let (open, front, send) = (Arc::new(open.clone()), front.clone(), send.clone());
            let serve_one = move || {
                if let Err(e) = connection(s, &front, &send, &open) {
                    eprintln!("connection: {e}");
                }
            };
            if let Err(e) = std::thread::Builder::new().spawn(serve_one) {
                failed(e);
            }
        }
    };
    std::thread::Builder::new().spawn(accept)?;
    Ok(requests)
}

/// Reads until a point in time, and waits at most `TIMEOUT` for the next byte.
struct Until {
    from: TcpStream,
    end: Instant,
}

impl Read for Until {
    fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
        let left = self.end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        self.from.set_read_timeout(Some(left.min(TIMEOUT)))?;
        self.from.read(to)
    }
}

fn connection(
    mut s: TcpStream,
    front: &Front,
    send: &mpsc::SyncSender<Asked>,
    open: &Place,
) -> std::io::Result<()> {
    s.set_write_timeout(Some(TIMEOUT))?;
    let mut r = BufReader::new(Until {
        from: s.try_clone()?,
        end: Instant::now() + TIMEOUT,
    });
    let request = read_request(&mut r, front.key.as_ref())?;
    let gone = Arc::new(AtomicBool::new(false));
    let (status, body) = match request {
        Err((status, why)) => (status, error(&why)),
        Ok((method, path, body)) => match (method.as_str(), path.as_str()) {
            ("GET", "/health") => (OK, json!({"status": "ok"})),
            ("GET", "/v1/models") => (OK, front.models.clone()),
            ("POST", "/v1/chat/completions") => {
                match Question::parse(&body, front) {
                    Err(why) => describe(&why),
                    Ok(q) => {
                        // Fails only when the server has stopped.
                        let _ = send.send(Asked {
                            q,
                            to: s,
                            gone: gone.clone(),
                            open: open.clone(),
                        });
                        watch(r.into_inner().from, gone);
                        return Ok(());
                    }
                }
            }
            _ => (
                "404 Not Found",
                error("only GET /health, GET /v1/models and POST /v1/chat/completions exist"),
            ),
        },
    };
    respond(&mut s, status, &body)?;
    s.shutdown(Shutdown::Write)?;
    watch(r.into_inner().from, gone);
    Ok(())
}

/// Reads and drops what the client still sends, until it closes the connection: then `gone` is set. A client that only
/// stops sending looks the same, so it must keep its side open until it has the answer. Closing first, with data unread, could cost
/// the client the answer. Once nobody else needs `gone`, the client has `TIMEOUT` to close, whatever it sends: it must not keep
/// one of the `CONNECTIONS` for longer.
fn watch(mut s: TcpStream, gone: Arc<AtomicBool>) {
    /// How often it looks whether the answer is done.
    const LOOK: Duration = Duration::from_secs(1);
    use std::io::ErrorKind::{Interrupted, TimedOut, WouldBlock};
    let (mut dropped, mut end) = (0, None);
    while dropped < 4 * MAX_BODY {
        let mut wait = LOOK;
        if Arc::strong_count(&gone) == 1 {
            let end: Instant = *end.get_or_insert_with(|| Instant::now() + TIMEOUT);
            wait = end.saturating_duration_since(Instant::now());
        }
        if wait.is_zero() {
            return;
        }
        if s.set_read_timeout(Some(wait)).is_err() {
            break; // macOS refuses it once the client has reset the connection
        }
        match s.read(&mut [0; 4096]) {
            Ok(0) => break,
            Ok(n) => dropped += n,
            Err(e) if [Interrupted, TimedOut, WouldBlock].contains(&e.kind()) => {}
            Err(_) => break,
        }
    }
    gone.store(true, Ordering::Relaxed);
}

const OK: &str = "200 OK";
const BAD: &str = "400 Bad Request";
const UNAUTHORIZED: &str = "401 Unauthorized";
const FORBIDDEN: &str = "403 Forbidden";
const TOO_LARGE: &str = "413 Content Too Large";
const FAILED: &str = "500 Internal Server Error";
const BUSY: &str = "503 Service Unavailable";

fn respond(to: &mut impl Write, status: &str, body: &Value) -> std::io::Result<()> {
    let body = body.to_string();
    let asks = match status {
        UNAUTHORIZED => "WWW-Authenticate: Bearer\r\n",
        _ => "",
    };
    write!(
        to,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n{asks}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    to.flush()
}

/// Answers one request after another, for ever. `bos` is put in front of prompts that do not start with it. With a `key`, only
/// requests that show it are answered; without one, `listener` must be bound to this machine.
pub fn serve(
    listener: &TcpListener,
    session: &mut Session,
    tok: &Arc<Tokenizer>,
    bos: Option<u32>,
    model: &str,
    key: Option<ApiKey>,
) -> Result<()> {
    for (i, asked) in accept(listener, tok, bos, model, key)?.iter().enumerate() {
        if asked.gone() {
            continue;
        }
        let done = Outbox::new(asked.to, asked.open)
            .map_err(MiError::from)
            .and_then(|to| {
                let mut reply = Reply::new(to, i, model);
                chat(&asked.q, session, tok, i, &asked.gone, &mut reply).or_else(|e| reply.fail(&e))
            });
        // A client that goes away must not stop the server.
        if let Err(e) = done {
            eprintln!("connection: {e}");
        }
    }
    Ok(())
}

fn chat(
    q: &Question,
    session: &mut Session,
    tok: &Tokenizer,
    number: usize,
    gone: &AtomicBool,
    reply: &mut Reply<Outbox>,
) -> Result<()> {
    if !q.cache {
        session.reset()?;
    }
    session.set_namespace(namespace(q, number));
    let mut answer = Answer::new(q, tok);
    let (out, stats) = session.generate(
        &q.prompt,
        q.max_new,
        &mut q.sampler(),
        |id| Ok(answer.push(id, reply)? && !gone.load(Ordering::Relaxed)),
        |id| tok.is_stop(id),
    )?;
    if gone.load(Ordering::Relaxed) {
        // Broken off: what there is must not look like an answer.
        return Ok(());
    }
    let ended = matches!(stats.stop, StopReason::Eos);
    answer.finish(out.len(), stats.reused_tokens, ended, reply)
}

/// All questions share cached prompts, but one that must be computed in full gets a namespace of its own: it finds nothing.
fn namespace(q: &Question, number: usize) -> u64 {
    if q.cache {
        0
    } else {
        1 + number as u64
    }
}

/// Hands what is written to a thread that writes it to the client, so that a slow client does not hold up the others.
struct Outbox {
    send: mpsc::Sender<Vec<u8>>,
    part: Vec<u8>,
    /// When the last part was handed over: from then on the client has `REQUEST_TIMEOUT` to take what is left.
    done: Arc<OnceLock<Instant>>,
}

impl Drop for Outbox {
    fn drop(&mut self) {
        let _ = self.done.set(Instant::now());
    }
}

impl Outbox {
    /// `open` is the client's place among the open connections. It is free when all is written.
    fn new(mut to: TcpStream, open: Place) -> std::io::Result<Self> {
        let (send, parts) = mpsc::channel::<Vec<u8>>();
        let done = Arc::new(OnceLock::<Instant>::new());
        let ended = done.clone();
        let write = move || {
            let _open = open;
            let mut all = |mut p: &[u8]| {
                while !p.is_empty() {
                    if (ended.get()).is_some_and(|t| t.elapsed() > REQUEST_TIMEOUT) {
                        return Err(std::io::ErrorKind::TimedOut.into());
                    }
                    match to.write(p) {
                        Ok(0) => return Err(std::io::ErrorKind::WriteZero.into()),
                        Ok(n) => p = &p[n..],
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(e) => return Err(e),
                    }
                }
                Ok(())
            };
            for p in parts {
                if let Err(e) = all(&p) {
                    eprintln!("connection: {e}");
                    break;
                }
            }
            // Dropping it is not enough: `watch` has it open too.
            let _ = to.shutdown(Shutdown::Write);
        };
        std::thread::Builder::new().spawn(write)?;
        Ok(Self {
            send,
            part: Vec::new(),
            done,
        })
    }
}

impl Write for Outbox {
    fn write(&mut self, part: &[u8]) -> std::io::Result<usize> {
        self.part.extend_from_slice(part);
        Ok(part.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        // The thread is gone once a write to the client has failed.
        let gone = |_| std::io::Error::from(std::io::ErrorKind::BrokenPipe);
        self.send.send(std::mem::take(&mut self.part)).map_err(gone)
    }
}

/// Answers several requests at the same time, for ever: new ones join between two tokens of the others. `engine` makes a new
/// engine; it is called again if a step fails, because the state of the old one is then unknown.
pub fn serve_batch<'m>(
    listener: &TcpListener,
    engine: impl Fn() -> Result<BatchEngine<'m>>,
    tok: &Arc<Tokenizer>,
    bos: Option<u32>,
    model: &str,
    key: Option<ApiKey>,
) -> Result<()> {
    let requests = accept(listener, tok, bos, model, key)?;
    let mut e = engine()?;
    let mut open: HashMap<usize, (Answer, Reply<Outbox>, Arc<AtomicBool>)> = HashMap::new();
    let mut next = 0;
    loop {
        // Wait only if there is nothing to do. Clients over the limit wait in their connection.
        while open.len() < QUEUE {
            let read = match open.is_empty() {
                true => requests.recv().map_err(|_| TryRecvError::Disconnected),
                false => requests.try_recv(),
            };
            let asked = match read {
                Ok(r) => r,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Ok(()),
            };
            if asked.gone() {
                continue;
            }
            let id = next;
            next += 1;
            let mut reply = match Outbox::new(asked.to, asked.open) {
                Ok(to) => Reply::new(to, id, model),
                Err(why) => {
                    eprintln!("connection: {why}");
                    continue;
                }
            };
            let answer = Answer::new(&asked.q, tok);
            let sampler = asked.q.sampler();
            let r = Request {
                id,
                namespace: namespace(&asked.q, id),
                prompt: asked.q.prompt,
                max_new: asked.q.max_new,
                sampling: asked.q.sampling,
            };
            match e.submit_with(r, sampler) {
                Ok(()) => {
                    open.insert(id, (answer, reply, asked.gone));
                }
                // The client may have gone away already; there is nobody else to tell.
                Err(why) => drop(reply.fail(&why)),
            }
        }
        if let Err(why) = e.step(&|t| tok.is_stop(t)) {
            eprintln!("the engine failed and starts again: {why}");
            for (_, (_, mut reply, _)) in open.drain() {
                let _ = reply.fail(&why);
            }
            // The old one goes first: there may not be room for two.
            drop(e);
            let mut tries = 0;
            e = loop {
                match engine() {
                    Err(why) if tries < 5 => {
                        eprintln!("the engine does not start: {why}");
                        std::thread::sleep(Duration::from_secs(1));
                        tries += 1;
                    }
                    started => break started?,
                }
            };
            continue;
        }
        let mut leaving = Vec::new();
        // Nobody waits for these any more, whether they were streamed or not.
        let gone = open.iter().filter(|(_, o)| o.2.load(Ordering::Relaxed));
        leaving.extend(gone.map(|(id, _)| *id));
        for (id, out) in e.outputs() {
            if let Some((answer, reply, _)) = open.get_mut(&id) {
                if !answer.push_new(out, reply).unwrap_or(false) {
                    leaving.push(id);
                }
            }
        }
        let mut ended = e.take_finished();
        ended.extend(leaving.into_iter().filter_map(|id| e.cancel(id)));
        for r in ended {
            if let Some((answer, mut reply, gone)) = open.remove(&r.id) {
                if gone.load(Ordering::Relaxed) {
                    continue;
                }
                if let Err(why) = answer.end(&r, &mut reply) {
                    eprintln!("connection: {why}");
                }
            }
        }
    }
}

/// The parts that every message about one answer repeats, and the event stream if the client asked for one.
struct Reply<'a, W> {
    to: W,
    id: String,
    created: u64,
    model: &'a str,
    started: bool,
}

impl<'a, W: Write> Reply<'a, W> {
    fn new(to: W, number: usize, model: &'a str) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let created = now.map_or(0, |d| d.as_secs());
        Self {
            to,
            id: format!("chatcmpl-{created}-{number}"),
            created,
            model,
            started: false,
        }
    }

    fn object(&self, kind: &str, choices: Value) -> Value {
        json!({"id": self.id, "object": kind, "created": self.created, "model": self.model, "choices": choices})
    }

    fn event(&mut self, v: &Value) -> std::io::Result<()> {
        write!(self.to, "data: {v}\n\n")?;
        self.to.flush()
    }

    /// Reports an error: as the response, or as an event if the answer has begun.
    fn fail(&mut self, why: &MiError) -> Result<()> {
        let (status, v) = describe(why);
        match self.started {
            true => self.event(&v)?,
            false => respond(&mut self.to, status, &v)?,
        }
        Ok(())
    }

    /// One piece of the answer. The first one is preceded by the HTTP header and the role.
    fn delta(&mut self, delta: Value, finish: Option<&str>) -> std::io::Result<()> {
        if !self.started {
            self.started = true;
            write!(
                self.to,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
            )?;
            self.delta(json!({"role": "assistant", "content": ""}), None)?;
        }
        let choice = json!([{"index": 0, "delta": delta, "finish_reason": finish}]);
        let v = self.object("chat.completion.chunk", choice);
        self.event(&v)
    }
}

/// Ends the text before the first stop string. Text that could be the start of one is held back until that is decided.
struct StopText {
    stops: Vec<String>,
    held: String,
    hit: bool,
}

impl StopText {
    /// The text that is now certain to belong to the answer.
    fn push(&mut self, text: &str) -> String {
        self.held.push_str(text);
        if let Some(i) = self.stops.iter().filter_map(|s| self.held.find(s)).min() {
            self.hit = true;
            self.held.truncate(i);
            return std::mem::take(&mut self.held);
        }
        let undecided = |i: &usize| self.stops.iter().any(|s| s.starts_with(&self.held[*i..]));
        let mut starts = self.held.char_indices().map(|(i, _)| i);
        let keep = starts.find(undecided).unwrap_or(self.held.len());
        let rest = self.held.split_off(keep);
        std::mem::replace(&mut self.held, rest)
    }
}

/// Status and message for an error: the request is at fault, or the server.
fn describe(why: &MiError) -> (&'static str, Value) {
    use MiError::{Config, ContextFull, Tokenizer, Unsupported};
    match why {
        // Its own text speaks of the model's configuration.
        Config(w) => (BAD, error(w)),
        ContextFull { .. } | Tokenizer(_) | Unsupported(_) => (BAD, error(&why.to_string())),
        _ => {
            let mut v = error(&why.to_string());
            v["error"]["type"] = json!("server_error");
            (FAILED, v)
        }
    }
}

fn error(why: &str) -> Value {
    json!({"error": {"message": why, "type": "invalid_request_error"}})
}

type Http = (String, String, Vec<u8>);

/// Whether a `Host` header, or an `Origin` without its scheme, names this machine.
fn is_local(host: &str) -> bool {
    let name = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next(),
        None => host.split(':').next(),
    };
    name.is_some_and(|n| {
        let ip = n.parse::<std::net::IpAddr>();
        n.eq_ignore_ascii_case("localhost") || ip.is_ok_and(|ip| ip.is_loopback())
    })
}

/// Method, path and body. With a `key`, only `/health` is open to a request that does not show it. The inner error is the status and the reason for a request that is refused.
fn read_request(
    r: &mut BufReader<Until>,
    key: Option<&ApiKey>,
) -> std::io::Result<std::result::Result<Http, (&'static str, String)>> {
    let mut head = Read::by_ref(r).take(16 << 10);
    // A header may hold bytes that are not UTF-8. None that matters here does.
    let mut next = || {
        let mut line = Vec::new();
        head.read_until(b'\n', &mut line)
            .map(|_| String::from_utf8_lossy(&line).into_owned())
    };
    let line = next()?;
    let mut words = line.split_whitespace().map(str::to_string);
    let (Some(method), Some(path)) = (words.next(), words.next()) else {
        return Ok(Err((BAD, "not an HTTP request".into())));
    };
    let (mut len, mut allowed) = (0, key.is_none());
    loop {
        let h = next()?;
        if h.is_empty() {
            let why = "the headers are incomplete or larger than 16 KiB";
            return Ok(Err((BAD, why.into())));
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        let (name, value) = h.split_once(':').unwrap_or((h, ""));
        if name.eq_ignore_ascii_case("content-length") {
            match value.trim().parse() {
                Ok(n) if n <= MAX_BODY => len = n,
                Ok(_) => return Ok(Err((TOO_LARGE, "a request may have up to 4 MiB".into()))),
                Err(_) => return Ok(Err((BAD, "Content-Length must be a number".into()))),
            }
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            let why = "send Content-Length, not Transfer-Encoding";
            return Ok(Err((BAD, why.into())));
        } else if name.eq_ignore_ascii_case("authorization") {
            allowed |= key.is_some_and(|key| key.opens(value));
        } else if key.is_none() && name.eq_ignore_ascii_case("host") && !is_local(value.trim()) {
            // A browser sends the name that the page used. A page whose name was made to point here must not read answers.
            let why = "the Host header must be 127.0.0.1 or localhost";
            return Ok(Err((FORBIDDEN, why.into())));
        } else if name.eq_ignore_ascii_case("origin")
            && !value
                .trim()
                .split_once("://")
                .is_some_and(|(_, host)| is_local(host))
        {
            let why = "requests from web pages of other hosts are refused";
            return Ok(Err((FORBIDDEN, why.into())));
        }
    }
    if !allowed && method == "GET" && path == "/health" {
        return Ok(Ok((method, path, Vec::new())));
    }
    if !allowed {
        // Before the body is read: strangers get no memory.
        let why = "the header 'Authorization: Bearer' with the API key of this server is missing or wrong";
        return Ok(Err((UNAUTHORIZED, why.into())));
    }
    let mut body = vec![0; len];
    r.get_mut().end = Instant::now() + REQUEST_TIMEOUT;
    r.read_exact(&mut body)?;
    Ok(Ok((method, path, body)))
}

/// What `response_format` asks for: any text (`None`), any JSON object, or the documents of a schema.
fn answer_format(f: &Tree) -> Result<Option<Schema>> {
    let bad = |why: &str| MiError::Config(format!("response_format: {why}"));
    let fields = |t: &Tree, known: &[&str]| match t {
        Tree::Object(v) => match v.iter().find(|(k, _)| !known.contains(&k.as_str())) {
            Some((k, _)) => Err(bad(&format!("the field '{k}' is not supported"))),
            None => Ok(()),
        },
        _ => Err(bad("must be an object")),
    };
    if *f == Tree::Null {
        return Ok(None);
    }
    match f.get("type").and_then(Tree::text) {
        Some("text") => fields(f, &["type"]).map(|()| None),
        Some("json_object") => fields(f, &["type"]).map(|()| Some(Schema::any_object())),
        Some("json_schema") => {
            fields(f, &["type", "json_schema"])?;
            let Some(s) = f.get("json_schema") else {
                return Err(bad("'json_schema' is missing"));
            };
            // `strict` is accepted with either value: the answer always fits the schema.
            fields(s, &["name", "description", "schema", "strict"])?;
            match s.get("schema") {
                Some(schema) => Schema::new(schema).map(Some),
                None => Err(bad("'json_schema.schema' is missing")),
            }
        }
        _ => Err(bad("'type' must be 'text', 'json_object' or 'json_schema'")),
    }
}

fn sampling(q: &ChatRequest) -> Result<SamplingParams> {
    let bad = |why: &str| MiError::Config(why.into());
    let temperature = q.temperature.unwrap_or(0.0);
    if !(0.0..=2.0).contains(&temperature) {
        return Err(bad("temperature must be between 0 and 2"));
    }
    let top_p = q.top_p.unwrap_or(1.0);
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err(bad("top_p must be above 0 and at most 1"));
    }
    // Without a seed, two requests with a temperature should differ.
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let seed = q
        .seed
        .map_or_else(|| now.map_or(1, |d| d.as_nanos() as u64), |s| s as u64);
    Ok(SamplingParams {
        temperature,
        top_p,
        top_k: q.top_k.unwrap_or(0),
        seed,
    })
}

/// A chat request in the terms of the engine.
struct Question {
    prompt: Vec<u32>,
    max_new: usize,
    sampling: SamplingParams,
    /// The answer must be a JSON document of this schema.
    json: Option<(Arc<Tokens>, Arc<Schema>)>,
    stops: Vec<String>,
    cache: bool,
    stream: bool,
    usage: bool,
}

impl Question {
    fn sampler(&self) -> Sampler {
        let s = Sampler::new(self.sampling);
        match &self.json {
            Some((tokens, schema)) => s.json(tokens.clone(), Json::new(schema.clone())),
            None => s,
        }
    }

    fn parse(body: &[u8], front: &Front) -> Result<Self> {
        let (tok, bos) = (&front.tok, front.bos);
        let bad = |why: &str| MiError::Config(why.into());
        let q: ChatRequest =
            serde_json::from_slice(body).map_err(|e| bad(&format!("request: {e}")))?;
        let schema = match &q.response_format {
            None => None,
            Some(f) => answer_format(f)?,
        };
        let json = schema.is_some();
        if let Some((name, _)) = q.other.iter().find(|(k, v)| !is_neutral(k, v)) {
            return Err(bad(&format!("the field '{name}' is not supported")));
        }
        if q.n.is_some_and(|n| n != 1) {
            return Err(bad("n > 1 is not supported"));
        }
        let sampling = sampling(&q)?;
        let stops = match q.stop {
            None => vec![],
            Some(Stop::One(s)) => vec![s],
            Some(Stop::Many(v)) => v,
        };
        if stops.iter().any(String::is_empty) {
            return Err(bad("a stop string must not be empty"));
        }
        if stops.len() > STOPS || stops.iter().map(String::len).sum::<usize>() > STOPS_LEN {
            return Err(bad(&format!(
                "up to {STOPS} stop strings with {STOPS_LEN} bytes together are supported"
            )));
        }
        let mut texts = Vec::new();
        for m in &q.messages {
            // Clients send back what they got, with fields that hold nothing.
            let empty = |v: &Value| v.is_null() || v == &json!([]) || v == &json!("");
            let parts = match &m.content {
                Content::Text(_) => &[][..],
                Content::Parts(parts) => parts,
            };
            let mut others = m.other.iter().chain(parts.iter().flat_map(|p| &p.other));
            if let Some((name, _)) = others.find(|(_, v)| !empty(v)) {
                return Err(bad(&format!("the message field '{name}' is not supported")));
            }
            texts.push(match &m.content {
                Content::Text(t) => t.clone(),
                Content::Parts(parts) => parts
                    .iter()
                    .map(|p| p.text.as_deref().filter(|_| p.r#type == "text"))
                    .collect::<Option<String>>()
                    .ok_or_else(|| bad("only text content is supported"))?,
            });
        }
        let messages: Vec<_> = q
            .messages
            .iter()
            .zip(&texts)
            .map(|(m, t)| (m.role.as_str(), t.as_str()))
            .collect();
        let think = q.chat_template_kwargs.and_then(|k| k.enable_thinking);
        if json && (think == Some(true) || tok.always_thinks()) {
            return Err(bad("an answer in JSON cannot begin with thoughts"));
        }
        let skip = think == Some(false) || json && tok.can_skip_thinking();
        let text = tok.chat_messages_thinking(&messages, !skip)?;
        let mut prompt = tok.encode(&text)?;
        if bos.is_some() && prompt.first() != bos.as_ref() {
            prompt.splice(0..0, bos);
        }
        Ok(Self {
            prompt,
            max_new: q.max_completion_tokens.or(q.max_tokens).unwrap_or(256),
            sampling,
            json: match schema {
                Some(schema) => Some((front.json()?, Arc::new(schema))),
                None => None,
            },
            stops,
            cache: q.cache_prompt != Some(false),
            stream: q.stream == Some(true),
            usage: q.stream_options.and_then(|o| o.include_usage) == Some(true),
        })
    }
}

/// An answer that is being written: tokens go in, text goes to the client, at once or at the end.
struct Answer<'t> {
    tok: &'t Tokenizer,
    pieces: TokenStream<'t>,
    until: StopText,
    content: String,
    stream: bool,
    usage: bool,
    prompt_tokens: usize,
    /// Tokens taken from the engine so far.
    seen: usize,
}

impl<'t> Answer<'t> {
    fn new(q: &Question, tok: &'t Tokenizer) -> Self {
        Self {
            tok,
            pieces: TokenStream::new(tok),
            until: StopText {
                stops: q.stops.clone(),
                held: String::new(),
                hit: false,
            },
            content: String::new(),
            stream: q.stream,
            usage: q.usage,
            prompt_tokens: q.prompt.len(),
            seen: 0,
        }
    }

    fn emit(&mut self, text: String, reply: &mut Reply<impl Write>) -> Result<()> {
        if self.stream && !text.is_empty() {
            // A client that has gone away ends the generation here.
            reply.delta(json!({"content": text}), None)?;
        }
        self.content.push_str(&text);
        Ok(())
    }

    /// Takes one token; `false` if the answer ends with it.
    fn push(&mut self, id: u32, reply: &mut Reply<impl Write>) -> Result<bool> {
        self.seen += 1;
        if !self.tok.is_stop(id) {
            if let Some(text) = self.pieces.push(id)? {
                let text = self.until.push(&text);
                self.emit(text, reply)?;
            }
        }
        Ok(!self.until.hit)
    }

    /// Takes the tokens of `out` that it has not seen yet, up to the one that ends the answer.
    fn push_new(&mut self, out: &[u32], reply: &mut Reply<impl Write>) -> Result<bool> {
        for &id in out.get(self.seen..).unwrap_or_default() {
            if !self.push(id, reply)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The end of a request in the batch engine, by itself or because it was cancelled.
    fn end(mut self, r: &RequestResult, reply: &mut Reply<impl Write>) -> Result<()> {
        if !self.until.hit {
            self.push_new(&r.tokens, reply)?;
        }
        let seen = self.seen;
        let ended = r.stop == StopReason::Eos;
        self.finish(seen, r.reused_tokens, ended, reply)
    }

    fn finish(
        mut self,
        tokens: usize,
        cached: usize,
        ended: bool,
        reply: &mut Reply<impl Write>,
    ) -> Result<()> {
        if !self.until.hit {
            let last = self.pieces.finish()?.unwrap_or_default();
            let mut text = self.until.push(&last);
            if !self.until.hit {
                text.push_str(&self.until.held);
            }
            self.emit(text, reply)?;
        }
        let finish = if self.until.hit || ended {
            "stop"
        } else {
            "length"
        };
        let usage = json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": tokens,
            "total_tokens": self.prompt_tokens + tokens,
            "prompt_tokens_details": {"cached_tokens": cached},
        });
        if self.stream {
            reply.delta(json!({}), Some(finish))?;
            if self.usage {
                let mut v = reply.object("chat.completion.chunk", json!([]));
                v["usage"] = usage;
                reply.event(&v)?;
            }
            write!(reply.to, "data: [DONE]\n\n")?;
            reply.to.flush()?;
            return Ok(());
        }
        let message = json!({"role": "assistant", "content": self.content});
        let mut v = reply.object(
            "chat.completion",
            json!([{"index": 0, "message": message, "finish_reason": finish}]),
        );
        v["usage"] = usage;
        respond(&mut reply.to, OK, &v)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_client_that_closes_the_connection_is_noticed() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let s = l.accept().unwrap().0;
        s.set_read_timeout(Some(Duration::from_millis(20))).unwrap();
        let gone = Arc::new(AtomicBool::new(false));
        let watching = {
            let (s, gone) = (s.try_clone().unwrap(), gone.clone());
            std::thread::spawn(move || watch(s, gone))
        };
        std::thread::sleep(Duration::from_millis(100));
        assert!(!watching.is_finished() && !gone.load(Ordering::Relaxed));
        drop(client);
        watching.join().unwrap();
        assert!(gone.load(Ordering::Relaxed));
        // With a client that stays, it ends when the answer is given.
        let _client = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let s = l.accept().unwrap().0;
        s.set_read_timeout(Some(Duration::from_millis(20))).unwrap();
        watch(s, Arc::new(AtomicBool::new(false)));
    }

    #[test]
    fn only_this_machine_is_local() {
        for h in [
            "127.0.0.1",
            "127.0.0.1:80",
            "LocalHost:8080",
            "[::1]",
            "[::1]:9",
        ] {
            assert!(is_local(h), "{h}");
        }
        for h in [
            "",
            "evil.example",
            "127.0.0.1.evil.example",
            "localhost.evil.example:80",
            "[::2]",
        ] {
            assert!(!is_local(h), "{h}");
        }
    }

    #[test]
    fn text_before_a_stop_string_is_kept_however_it_is_cut() {
        let run = |pieces: &[&str]| {
            let mut u = StopText {
                stops: vec!["END".into(), "\n\n".into()],
                held: String::new(),
                hit: false,
            };
            let mut shown = String::new();
            for p in pieces {
                shown += &u.push(p);
                if u.hit {
                    return (shown, true);
                }
            }
            (shown + &u.held, false)
        };
        for cut in [
            &["héllo END x"][..],
            &["héllo E", "N", "D x"],
            &["hé", "llo ", "END"],
        ] {
            assert_eq!(run(cut), ("héllo ".into(), true), "{cut:?}");
        }
        assert_eq!(
            run(&["a\n", "b", " EN", "TER"]),
            ("a\nb ENTER".into(), false)
        );
        assert_eq!(run(&["a\n", "\nEND"]), ("a".into(), true));
        assert_eq!(run(&["ends with EN"]), ("ends with EN".into(), false));
    }
}
