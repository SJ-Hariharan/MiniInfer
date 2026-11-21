use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use candle_core::DType;
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::Serialize;

use mininfer::device::{self, Backend};
use mininfer::generate::{GenStats, Session, SessionConfig};
use mininfer::kv_cache::CacheKind;
use mininfer::memory::{self, mib};
use mininfer::model::{self, LlamaModel};
use mininfer::sampling::{Sampler, SamplingParams};
use mininfer::sysinfo::{sha256_file, HostInfo};
use mininfer::tokenizer::{TokenStream, Tokenizer};

#[derive(Parser)]
#[command(
    name = "mininfer",
    version,
    about = "Memory-aware single-user LLM inference runtime"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate text from a prompt, streaming tokens to stdout.
    Run(RunArgs),
    /// Print model metadata, tensor inventory and a memory estimate (no weights loaded).
    Info(ModelArgs),
    /// Run a reproducible benchmark and write JSON results.
    Bench(BenchArgs),
}

#[derive(Args, Clone)]
struct ModelArgs {
    /// GGUF model file.
    #[arg(long)]
    model: PathBuf,
    /// tokenizer.json belonging to the model.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "cpu")]
    backend: Backend,
    /// KV cache capacity in positions (memory is reserved up front).
    #[arg(long, default_value_t = 2048)]
    max_ctx: usize,
    #[arg(long, value_enum, default_value = "contiguous")]
    cache: CacheKind,
    #[arg(long, value_enum, default_value = "f32")]
    kv_dtype: KvDtype,
    /// Max tokens per prefill forward (bounds activation memory).
    #[arg(long, default_value_t = 512)]
    prefill_chunk: usize,
    /// Memory budget for the pre-flight check; default is 50% of physical memory.
    #[arg(long)]
    mem_budget_mb: Option<usize>,
    /// CPU threads. Default: performance cores on Apple Silicon (E-cores slow down decode,
    /// see docs/benchmark-methodology.md), else all logical cores. RAYON_NUM_THREADS overrides.
    #[arg(long)]
    threads: Option<usize>,
    /// KVCacheX pool size in multiples of --max-ctx (how many contexts of prefixes it can hold).
    #[arg(long, default_value_t = 2)]
    kvx_pool_contexts: usize,
    /// Skip the load-time warm-up (the first request then pays repacking/shader compilation).
    #[arg(long)]
    no_warmup: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum KvDtype {
    F32,
    F16,
}

impl From<KvDtype> for DType {
    fn from(k: KvDtype) -> Self {
        match k {
            KvDtype::F32 => DType::F32,
            KvDtype::F16 => DType::F16,
        }
    }
}

#[derive(Args)]
struct RunArgs {
    #[command(flatten)]
    m: ModelArgs,
    #[arg(long)]
    prompt: String,
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,
    /// Use the prompt verbatim instead of applying the model's chat template.
    #[arg(long)]
    raw: bool,
    /// System prompt (default: the template's own default).
    #[arg(long)]
    system: Option<String>,
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Print statistics as JSON on stderr instead of text.
    #[arg(long)]
    json: bool,
}

#[derive(Clone, Copy, ValueEnum, Serialize, PartialEq)]
#[serde(rename_all = "kebab-case")]
enum Scenario {
    /// Independent requests with synthetic prompts of exact token lengths.
    Single,
    /// Requests sharing a long prefix, with in-session prefix reuse on and off.
    PrefixReuse,
    /// Two different long prefixes alternate; in-session LCP reuse cannot help, a prefix cache can.
    Alternating,
}

#[derive(Args)]
struct BenchArgs {
    #[command(flatten)]
    m: ModelArgs,
    #[arg(long, value_enum, default_value = "single")]
    scenario: Scenario,
    /// Prompt lengths in tokens (comma separated).
    #[arg(long, value_delimiter = ',', default_value = "128")]
    prompt_tokens: Vec<usize>,
    /// Tokens to generate (greedy; EOS is ignored so every run decodes exactly this many).
    #[arg(long, default_value_t = 64)]
    gen_tokens: usize,
    #[arg(long, default_value_t = 5)]
    runs: usize,
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    /// Write JSON results here (stdout gets a summary table).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Add a KVCacheX arm to prefix-reuse/alternating (needs `--features kvcachex`).
    #[arg(long)]
    with_kvcachex: bool,
    /// Free-form label stored with the results.
    #[arg(long, default_value = "")]
    label: String,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let threads = match &cli.cmd {
        Cmd::Run(a) => a.m.threads,
        Cmd::Info(m) => m.threads,
        Cmd::Bench(a) => a.m.threads,
    };
    configure_threads(threads);
    match cli.cmd {
        Cmd::Run(a) => run(a),
        Cmd::Info(a) => info(a),
        Cmd::Bench(a) => bench(a),
    }
}

/// Size Candle's rayon pool before any tensor work starts.
fn configure_threads(explicit: Option<usize>) {
    let n = match (explicit, std::env::var("RAYON_NUM_THREADS").ok()) {
        (Some(n), _) => n,
        (None, Some(_)) => return,
        (None, None) => mininfer::sysinfo::default_threads(),
    };
    // Edition 2021: set_var is safe; called before any other thread exists.
    std::env::set_var("RAYON_NUM_THREADS", n.max(1).to_string());
}

fn session_cfg(m: &ModelArgs, reuse_prefix: bool) -> SessionConfig {
    SessionConfig {
        max_ctx: m.max_ctx,
        cache: m.cache,
        kv_dtype: m.kv_dtype.into(),
        prefill_chunk: m.prefill_chunk,
        reuse_prefix,
        kvx_pool_contexts: m.kvx_pool_contexts,
    }
}

fn repack_bytes(m: &ModelArgs, ct: &candle_core::quantized::gguf_file::Content) -> usize {
    if m.backend == Backend::Cpu {
        model::cpu_repack_bytes(ct)
    } else {
        0
    }
}

/// Pre-flight memory check from the header alone; returns the estimate.
fn preflight(m: &ModelArgs) -> Result<memory::MemoryEstimate> {
    let ct = model::read_gguf_header(&m.model)?;
    let cfg = mininfer::config::LlamaConfig::from_gguf_metadata(&ct.metadata)?;
    model::validate_tensors(&ct, &cfg)?;
    let geom = mininfer::kv_cache::KvGeometry {
        n_layer: cfg.n_layer,
        n_kv_head: cfg.n_kv_head,
        head_dim: cfg.head_dim,
        max_ctx: m.max_ctx,
        dtype: m.kv_dtype.into(),
    };
    let est = memory::estimate(
        &cfg,
        model::weight_bytes(&ct),
        repack_bytes(m, &ct),
        &geom,
        m.prefill_chunk,
    );
    let budget = match m.mem_budget_mb {
        Some(mb) => mb << 20,
        None => memory::physical_memory()
            .map(|b| (b / 2) as usize)
            .unwrap_or(4 << 30),
    };
    memory::check_budget(&est, budget)?;
    Ok(est)
}

fn load(m: &ModelArgs) -> Result<(LlamaModel, Tokenizer)> {
    let dev = device::open(m.backend)?;
    let mut model = LlamaModel::load(&m.model, &dev)
        .with_context(|| format!("loading {}", m.model.display()))?;
    if !m.no_warmup {
        model.warmup()?;
    }
    let tok_path = match &m.tokenizer {
        Some(p) => p.clone(),
        None => m.model.with_file_name("tokenizer.json"),
    };
    let ct = model::read_gguf_header(&m.model)?;
    let tok = Tokenizer::load(&tok_path, &ct.metadata)?;
    Ok((model, tok))
}

fn run(a: RunArgs) -> Result<()> {
    let est = preflight(&a.m)?;
    let (model, tok) = load(&a.m)?;
    let prompt_text = if a.raw {
        a.prompt.clone()
    } else {
        tok.chat_prompt(&a.prompt, a.system.as_deref())?
    };
    let ids = tok.encode(&prompt_text)?;
    let mut session = Session::new(&model, session_cfg(&a.m, false))?;
    let mut sampler = Sampler::new(SamplingParams {
        temperature: a.temperature,
        top_p: a.top_p,
        seed: a.seed,
    });
    let mut stream = TokenStream::new(&tok);
    let mut stdout = std::io::stdout();
    let (_, stats) = session.generate(
        &ids,
        a.max_tokens,
        &mut sampler,
        |id| {
            if !tok.is_stop(id) {
                if let Some(t) = stream.push(id)? {
                    print!("{t}");
                    stdout.flush()?;
                }
            }
            Ok(true)
        },
        |id| tok.is_stop(id),
    )?;
    if let Some(t) = stream.finish()? {
        print!("{t}");
    }
    println!();
    let rss = memory::peak_rss().unwrap_or(0) as usize;
    if a.json {
        let v = serde_json::json!({
            "load_ms": model.report.load_time_ms, "stats": stats, "peak_rss_bytes": rss, "estimate": est,
        });
        eprintln!("{}", serde_json::to_string_pretty(&v)?);
    } else {
        eprintln!(
            "\n--- load {:.0} ms (+ warm-up {:.0} ms) | prompt {} tok, prefill {:.1} ms ({:.1} tok/s) | TTFT {:.1} ms | \
             decode {} tok at {:.2} tok/s | stop: {:?}",
            model.report.load_time_ms,
            model.report.warmup_ms.unwrap_or(0.0),
            stats.prompt_tokens,
            stats.prefill_ms,
            stats.prefill_tok_s,
            stats.ttft_ms,
            stats.generated_tokens.saturating_sub(1),
            stats.decode_tok_s,
            stats.stop
        );
        eprintln!(
            "--- KV cache {} used / {} reserved | peak RSS {} | estimate {}",
            mib(stats.kv_used_bytes),
            mib(stats.kv_allocated_bytes),
            mib(rss),
            mib(est.total)
        );
    }
    Ok(())
}

fn info(m: ModelArgs) -> Result<()> {
    let ct = model::read_gguf_header(&m.model)?;
    let cfg = mininfer::config::LlamaConfig::from_gguf_metadata(&ct.metadata)?;
    let tied = model::validate_tensors(&ct, &cfg)?;
    let mut dtypes = std::collections::BTreeMap::<String, usize>::new();
    for t in ct.tensor_infos.values() {
        *dtypes.entry(format!("{:?}", t.ggml_dtype)).or_default() += 1;
    }
    let geom = mininfer::kv_cache::KvGeometry {
        n_layer: cfg.n_layer,
        n_kv_head: cfg.n_kv_head,
        head_dim: cfg.head_dim,
        max_ctx: m.max_ctx,
        dtype: m.kv_dtype.into(),
    };
    let est = memory::estimate(
        &cfg,
        model::weight_bytes(&ct),
        repack_bytes(&m, &ct),
        &geom,
        m.prefill_chunk,
    );
    let v = serde_json::json!({
        "config": cfg, "tensors": ct.tensor_infos.len(), "dtypes": dtypes, "tied_embeddings": tied,
        "kv_bytes_per_position": geom.bytes_per_position(), "estimate": est,
        "chat_template": ct.metadata.get("tokenizer.chat_template").and_then(|v| v.to_string().ok()),
    });
    println!("{}", serde_json::to_string_pretty(&v)?);
    Ok(())
}

// ---------------------------------------------------------------- benchmark

#[derive(Serialize)]
struct Summary {
    median: f64,
    p90: f64,
    min: f64,
    max: f64,
    n: usize,
}

fn summarize(v: &[f64]) -> Summary {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let q = |p: f64| {
        // nearest-rank percentile
        let r = ((p * s.len() as f64).ceil() as usize).clamp(1, s.len());
        s[r - 1]
    };
    let median = if s.len() % 2 == 1 {
        s[s.len() / 2]
    } else {
        (s[s.len() / 2 - 1] + s[s.len() / 2]) / 2.0
    };
    Summary {
        median,
        p90: q(0.9),
        min: s[0],
        max: s[s.len() - 1],
        n: s.len(),
    }
}

#[derive(Serialize)]
struct CaseResult {
    case: String,
    /// Cache/reuse configuration of this arm.
    arm: String,
    prompt_tokens: usize,
    reuse_prefix: bool,
    runs: Vec<GenStats>,
    ttft_ms: Summary,
    prefill_tok_s: Summary,
    decode_tok_s: Summary,
    total_ms: Summary,
    cpu_utilization: f64,
    output_tokens_first_run: Vec<u32>,
}

/// Exactly `n` tokens drawn from a fixed English passage (repeated as needed).
fn synthetic_prompt(tok: &Tokenizer, n: usize, salt: &str) -> Result<Vec<u32>> {
    const TEXT: &str = "The central processing unit fetches instructions from memory, decodes them and \
        executes them in order. Caches keep recently used data close to the core so that later accesses \
        avoid the long trip to main memory. When the working set exceeds the cache, misses dominate and \
        throughput falls. Engineers therefore measure locality, prefetching and memory bandwidth. ";
    let mut ids = tok.encode(salt)?;
    let body = tok.encode(TEXT)?;
    while ids.len() < n {
        ids.extend_from_slice(&body);
    }
    ids.truncate(n);
    Ok(ids)
}

fn run_case(
    session: &mut Session,
    prompts: &[Vec<u32>],
    gen: usize,
    warmup: usize,
    reset_each: bool,
) -> Result<(Vec<GenStats>, f64, Vec<u32>)> {
    let mut stats = Vec::new();
    let mut first_out = Vec::new();
    let (mut cpu, mut wall) = (0.0, 0.0);
    for (i, p) in prompts.iter().enumerate() {
        if reset_each {
            session.reset()?;
        }
        let mut sampler = Sampler::new(SamplingParams::default());
        let c0 = memory::cpu_time_s().unwrap_or(0.0);
        let w0 = Instant::now();
        let (out, s) = session.generate(p, gen, &mut sampler, |_| Ok(true), |_| false)?;
        if i >= warmup {
            cpu += memory::cpu_time_s().unwrap_or(0.0) - c0;
            wall += w0.elapsed().as_secs_f64();
            if first_out.is_empty() {
                first_out = out;
            }
            stats.push(s);
        }
    }
    Ok((stats, if wall > 0.0 { cpu / wall } else { 0.0 }, first_out))
}

fn bench(a: BenchArgs) -> Result<()> {
    if a.runs == 0 {
        bail!("--runs must be > 0");
    }
    let est = preflight(&a.m)?;
    let model_sha = sha256_file(&a.m.model)?;
    let (model, tok) = load(&a.m)?;
    let mut cases = Vec::new();
    for &n in &a.prompt_tokens {
        if n + a.gen_tokens > a.m.max_ctx {
            bail!(
                "prompt {n} + gen {} exceeds --max-ctx {}",
                a.gen_tokens,
                a.m.max_ctx
            );
        }
        match a.scenario {
            Scenario::Single => {
                let mut session = Session::new(&model, session_cfg(&a.m, false))?;
                // distinct prompts per run so no state can leak between them
                let prompts: Vec<Vec<u32>> = (0..a.warmup + a.runs)
                    .map(|i| synthetic_prompt(&tok, n, &format!("Run {i}. ")))
                    .collect::<Result<_>>()?;
                let (runs, util, out) =
                    run_case(&mut session, &prompts, a.gen_tokens, a.warmup, true)?;
                let mut c = case("single", n, false, runs, util, out);
                c.arm = format!("{:?}", a.m.cache).to_lowercase();
                cases.push(c);
            }
            Scenario::PrefixReuse | Scenario::Alternating => {
                // PrefixReuse: one shared n-token prefix + a distinct 16-token question.
                // Alternating: two different n-token prefixes take turns (A, B, A, B, ...).
                let pa = synthetic_prompt(&tok, n, "System A: ")?;
                let pb =
                    synthetic_prompt(&tok, n, "Different system prompt B, about other things: ")?;
                let prompts: Vec<Vec<u32>> = (0..a.warmup + a.runs)
                    .map(|i| {
                        let mut p = if a.scenario == Scenario::Alternating && i % 2 == 1 {
                            pb.clone()
                        } else {
                            pa.clone()
                        };
                        p.extend(
                            synthetic_prompt(&tok, 16, &format!(" Question {i}: why? "))
                                .unwrap_or_default(),
                        );
                        p
                    })
                    .collect();
                // Arms alternate request by request so thermal drift cannot bias one arm.
                let mut arm_cfgs = vec![
                    ("no-reuse", session_cfg(&a.m, false)),
                    ("lcp-reuse", session_cfg(&a.m, true)),
                ];
                if a.with_kvcachex {
                    let mut c = session_cfg(&a.m, true);
                    c.cache = CacheKind::Kvcachex;
                    arm_cfgs.push(("kvcachex", c));
                    c.cache = CacheKind::KvcachexGather;
                    arm_cfgs.push(("kvx-gather", c));
                }
                let mut sessions: Vec<Session> = arm_cfgs
                    .iter()
                    .map(|(_, c)| Session::new(&model, *c))
                    .collect::<std::result::Result<_, _>>()?;
                let mut arms: Vec<(Vec<GenStats>, f64, f64, Vec<u32>)> =
                    vec![Default::default(); sessions.len()];
                // warm-up runs feed every arm's cache (they are part of the workload history)
                for (i, p) in prompts.iter().enumerate() {
                    for (k, sess) in sessions.iter_mut().enumerate() {
                        let reset = !arm_cfgs[k].1.reuse_prefix;
                        let (st, util, out) =
                            run_case(sess, std::slice::from_ref(p), a.gen_tokens, 0, reset)?;
                        if i >= a.warmup {
                            let arm = &mut arms[k];
                            arm.0.extend(st);
                            arm.1 += util;
                            arm.2 += 1.0;
                            if arm.3.is_empty() {
                                arm.3 = out;
                            }
                        }
                    }
                }
                let name = if a.scenario == Scenario::Alternating {
                    "alternating"
                } else {
                    "prefix-reuse"
                };
                for (k, (runs, util, cnt, out)) in arms.into_iter().enumerate() {
                    let mut c = case(
                        name,
                        n,
                        arm_cfgs[k].1.reuse_prefix,
                        runs,
                        util / cnt.max(1.0),
                        out,
                    );
                    c.arm = arm_cfgs[k].0.to_string();
                    cases.push(c);
                }
            }
        }
    }
    println!(
        "{:<13} {:<10} {:>7} {:>8} {:>10} {:>10} {:>12} {:>11} {:>6}",
        "case",
        "arm",
        "prompt",
        "reused",
        "TTFT p50",
        "TTFT p90",
        "prefill t/s",
        "decode t/s",
        "cpu"
    );
    for c in &cases {
        let reused = c.runs.iter().map(|r| r.reused_tokens).sum::<usize>() as f64
            / c.runs.len().max(1) as f64;
        println!(
            "{:<13} {:<10} {:>7} {:>8.0} {:>8.1}ms {:>8.1}ms {:>12.1} {:>11.2} {:>5.1}x",
            c.case,
            c.arm,
            c.prompt_tokens,
            reused,
            c.ttft_ms.median,
            c.ttft_ms.p90,
            c.prefill_tok_s.median,
            c.decode_tok_s.median,
            c.cpu_utilization
        );
    }
    let rss = memory::peak_rss().unwrap_or(0);
    println!(
        "peak RSS {} | KV reserved {} | load {:.0} ms | warm-up {:.0} ms",
        mib(rss as usize),
        mib(est.kv_cache),
        model.report.load_time_ms,
        model.report.warmup_ms.unwrap_or(0.0)
    );
    let report = serde_json::json!({
        "label": a.label,
        "timestamp_unix": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs(),
        "host": HostInfo::collect(),
        "model": {
            "path": a.m.model.file_name().map(|s| s.to_string_lossy().to_string()),
            "sha256": model_sha,
            "name": model.cfg.model_name,
            "config": model.cfg,
            "load": model.report,
        },
        "settings": {
            "backend": a.m.backend, "scenario": a.scenario, "session": session_cfg(&a.m, false),
            "gen_tokens": a.gen_tokens, "runs": a.runs, "warmup": a.warmup,
            "sampling": SamplingParams::default(), "eos_ignored": true,
        },
        "estimate": est,
        "peak_rss_bytes": rss,
        "cases": cases,
    });
    if let Some(p) = &a.out {
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(p, serde_json::to_string_pretty(&report)?)?;
        println!("wrote {}", p.display());
    }
    Ok(())
}

fn case(
    name: &str,
    n: usize,
    reuse: bool,
    runs: Vec<GenStats>,
    util: f64,
    out: Vec<u32>,
) -> CaseResult {
    let f = |g: fn(&GenStats) -> f64| summarize(&runs.iter().map(g).collect::<Vec<_>>());
    CaseResult {
        case: name.into(),
        arm: if reuse {
            "lcp-reuse".into()
        } else {
            "no-reuse".into()
        },
        prompt_tokens: runs.first().map(|r| r.prompt_tokens).unwrap_or(n),
        reuse_prefix: reuse,
        ttft_ms: f(|r| r.ttft_ms),
        prefill_tok_s: f(|r| r.prefill_tok_s),
        decode_tok_s: f(|r| r.decode_tok_s),
        total_ms: f(|r| r.total_ms),
        cpu_utilization: util,
        output_tokens_first_run: out,
        runs,
    }
}
