use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use candle_core::DType;
use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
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
    /// Perplexity of a text file, using llama.cpp's `llama-perplexity` chunking and scoring.
    Perplexity(PplArgs),
    /// Check on this machine that reusing K/V (chunked prefill, resumed caches, batching, and with
    /// KVCacheX forks and prefix hits) gives bit-identical K/V, hidden states and logits. Exits
    /// with status 1 if anything differs.
    VerifyReuse(VerifyArgs),
    /// Generate for several prompts at once (one per line of --prompts-file) with batched
    /// decode and iteration-level scheduling; prints a JSON result per request.
    Batch(BatchCmdArgs),
    /// Answer `POST /v1/chat/completions`, with streaming and sampling, on 127.0.0.1, or with an API key on the address given by --host. Requests wait for one another
    /// unless `--parallel` is given. `"cache_prompt": false` recomputes the prompt, and the answer reports how many prompt tokens came from the cache.
    Serve(ServeArgs),
}

#[derive(Args)]
struct ServeArgs {
    #[command(flatten)]
    m: ModelArgs,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Address to listen on. Others than 127.0.0.1 and ::1 need an API key. There is no TLS: over a network, use a reverse
    /// proxy or an SSH tunnel.
    #[arg(long, default_value = "127.0.0.1")]
    host: std::net::IpAddr,
    /// File with the key that requests must send as `Authorization: Bearer KEY`. Without it, the environment variable
    /// MININFER_API_KEY is used if it is set.
    #[arg(long)]
    api_key_file: Option<PathBuf>,
    /// Requests answered at the same time. More than one needs memory for as many contexts (--max-ctx each). Use it with
    /// `--cache kvcachex`: the other caches then compute every prompt in full.
    #[arg(long, default_value_t = 1)]
    parallel: usize,
    #[command(flatten)]
    guess: GuessArgs,
}

#[derive(Args, Clone, Copy)]
struct GuessArgs {
    /// Compute one token at a time. Otherwise a step also checks a few guessed tokens, copied from the last place where the
    /// text went the same way. That is faster when an answer repeats parts of the prompt, and never changes the answer. On
    /// CUDA only greedy answers are guessed, one request at a time, with the contiguous cache and f32 or f16 K/V. On Metal, and with
    /// caches whose results depend on the step size, nothing is.
    #[arg(long)]
    no_guess: bool,
}

impl GuessArgs {
    fn drafter(self) -> Option<Box<dyn mininfer::draft::Drafter>> {
        (!self.no_guess).then(|| Box::<mininfer::draft::Lookup>::default() as _)
    }

    fn for_batch(self) -> Option<std::rc::Rc<mininfer::batch::NewDrafter>> {
        if self.no_guess {
            return None;
        }
        let new =
            || -> Box<dyn mininfer::draft::Drafter> { Box::<mininfer::draft::Lookup>::default() };
        Some(std::rc::Rc::new(new))
    }
}

#[derive(Args)]
struct VerifyArgs {
    #[command(flatten)]
    m: ModelArgs,
    /// UTF-8 text to use; default: a fixed pseudo-random token sequence.
    #[arg(long)]
    file: Option<PathBuf>,
    /// Number of tokens.
    #[arg(long, default_value_t = 200)]
    tokens: usize,
    /// Print the reports as JSON.
    #[arg(long)]
    json: bool,
    /// Only print the digest of the cold run (the command runs itself with this for other thread counts).
    #[arg(long, hide = true)]
    digest_only: bool,
}

#[derive(Args)]
struct BatchCmdArgs {
    #[command(flatten)]
    m: ModelArgs,
    /// UTF-8 file with one prompt per line (empty lines are skipped).
    #[arg(long)]
    prompts_file: PathBuf,
    /// Maximum concurrently decoding sequences.
    #[arg(long, default_value_t = 4)]
    max_batch: usize,
    #[arg(long, default_value_t = 64)]
    max_tokens: usize,
    /// Use the prompts verbatim instead of applying the chat template.
    #[arg(long)]
    raw: bool,
    /// KVCacheX pool size in blocks (16 positions each); default: room for --max-batch
    /// sequences of --max-ctx positions. Only with --cache kvcachex / kvcachex-gather.
    #[arg(long)]
    kvx_pool_blocks: Option<usize>,
    /// Enable KVCacheX prefix caching across requests (only with a KVCacheX cache).
    #[arg(long)]
    prefix_caching: bool,
    /// How prefill shares time with decode: `serial` (a joining prompt is prefilled whole,
    /// stalling decode), `chunked:<budget>` or `mixed:<budget>` (at most about <budget> prompt
    /// tokens between decode steps: lower tail inter-token latency, later first tokens).
    #[arg(long, default_value = "serial")]
    schedule: String,
    /// KVCacheX admission: `shared` (resident prefix blocks counted once) or `per-request`
    /// (each request reserves its worst case, shared blocks included; the pre-0.3 policy).
    #[arg(long, default_value = "shared")]
    admission: String,
    #[command(flatten)]
    guess: GuessArgs,
}

#[derive(Args)]
struct PplArgs {
    #[command(flatten)]
    m: ModelArgs,
    /// UTF-8 text file to evaluate.
    #[arg(long)]
    file: PathBuf,
    /// Tokens per chunk (llama-perplexity `-c`).
    #[arg(long, default_value_t = 512)]
    ctx: usize,
    /// Maximum number of chunks (llama-perplexity `--chunks`).
    #[arg(long)]
    chunks: Option<usize>,
    /// Write the token ids used (one per line), for comparison with `llama-tokenize --ids`.
    #[arg(long)]
    dump_tokens: Option<PathBuf>,
    /// Write one line per scored position, `top1<TAB>logprob` (the model's top-1 token and the
    /// log-probability of the actual next token), for token-agreement comparisons between runs
    /// (`scripts/eng/ppl_agree.py`).
    #[arg(long)]
    dump_scored: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args, Clone)]
struct ModelArgs {
    /// GGUF model file.
    #[arg(long)]
    model: PathBuf,
    /// tokenizer.json belonging to the model. Default: built from the GGUF file.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "cpu")]
    backend: Backend,
    /// KV cache capacity in positions (memory is reserved up front).
    #[arg(long, default_value_t = 2048)]
    max_ctx: usize,
    #[arg(long, value_enum, default_value = "contiguous")]
    cache: CacheKind,
    /// KV cache element type. Default: f16 on CUDA (enables the flash-attention prefill, E34 and E48; llama.cpp's default
    /// too), f32 on the CPU and Metal. The KVCacheX caches also take int8.
    #[arg(long, value_enum)]
    kv_dtype: Option<KvDtype>,
    /// Max tokens per prefill forward (bounds activation memory).
    #[arg(long, default_value_t = 512)]
    prefill_chunk: usize,
    /// Memory budget for the pre-flight check. Default: half of the physical memory on the CPU, the recommended working set on
    /// Metal, the free device memory on CUDA.
    #[arg(long)]
    mem_budget_mb: Option<usize>,
    /// CPU threads. Default: performance cores on Apple Silicon (E-cores slow down decode,
    /// see docs/benchmark-methodology.md), else all logical cores. RAYON_NUM_THREADS overrides.
    #[arg(long)]
    threads: Option<usize>,
    /// KVCacheX pool size in multiples of --max-ctx (how many contexts of prefixes it can hold).
    #[arg(long, default_value_t = 2)]
    kvx_pool_contexts: usize,
    /// Single-token decode attention override. Default: metal-sdpa on Metal (fused kernel, E13b). On the CPU, the default
    /// caches always use MiniInfer's exact kernel, whatever is given here. metal-sdpa on a non-Metal backend is an error.
    #[arg(long, value_enum)]
    decode_attention: Option<model::DecodeAttention>,
    /// Multi-token (prefill) attention override. Default: metal-sdpa on Metal (fused kernel, E14). On the CPU as for
    /// --decode-attention. metal-sdpa on a non-Metal backend is an error.
    #[arg(long, value_enum)]
    prefill_attention: Option<model::PrefillAttention>,
    /// Allow prefix reuse on a CPU where the load-time check found that reused K/V would not match
    /// recomputed K/V (otherwise prefix reuse is an error there; see `mininfer verify-reuse`).
    #[arg(long)]
    allow_inexact_reuse: bool,
    /// Skip the load-time warm-up (the first request then pays repacking/shader compilation).
    #[arg(long)]
    no_warmup: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum KvDtype {
    F32,
    F16,
    /// One signed byte per value and one scale per head vector: ~0.53x the bytes of f16. With
    /// `--cache kvcachex` (CPU, CUDA), or the contiguous cache on CUDA.
    Int8,
}

impl From<KvDtype> for DType {
    fn from(k: KvDtype) -> Self {
        match k {
            KvDtype::F32 => DType::F32,
            KvDtype::F16 => DType::F16,
            KvDtype::Int8 => mininfer::kv_cache::KV_INT8,
        }
    }
}

/// Name of a KV dtype in reports (`int8` for KVCacheX's int8 format, which Candle has no dtype for).
fn kv_label(d: DType) -> &'static str {
    if d == mininfer::kv_cache::KV_INT8 {
        "int8"
    } else {
        d.as_str()
    }
}

impl ModelArgs {
    /// `--kv-dtype`, or the backend's default (`kv_cache::default_kv_dtype`).
    fn kv_dtype(&self) -> DType {
        self.kv_dtype
            .map(DType::from)
            .unwrap_or_else(|| mininfer::kv_cache::default_kv_dtype(self.backend, self.cache))
    }

    /// One KV dtype for scenarios that compare several caches in a session: `--kv-dtype`, else
    /// f16 only if every arm's default is f16.
    fn kv_dtype_for_arms(&self, arms: &[CacheKind]) -> DType {
        self.kv_dtype.map(DType::from).unwrap_or_else(|| {
            let all_f16 = arms
                .iter()
                .all(|&c| mininfer::kv_cache::default_kv_dtype(self.backend, c) == DType::F16);
            if all_f16 {
                DType::F16
            } else {
                DType::F32
            }
        })
    }
}

#[derive(Args)]
struct RunArgs {
    #[command(flatten)]
    m: ModelArgs,
    #[arg(
        long,
        required_unless_present = "prompt_file",
        conflicts_with = "prompt_file"
    )]
    prompt: Option<String>,
    /// Read the prompt from a file (long-context prompts exceed the 128 KiB limit Linux puts on
    /// one command-line argument).
    #[arg(long)]
    prompt_file: Option<PathBuf>,
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,
    /// Use the prompt verbatim instead of applying the model's chat template.
    #[arg(long)]
    raw: bool,
    /// System prompt (default: the template's own default).
    #[arg(long)]
    system: Option<String>,
    /// Ask for an answer without a `<think>` part first (Qwen3).
    #[arg(long)]
    no_think: bool,
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Print statistics as JSON on stderr instead of text.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    guess: GuessArgs,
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
    /// Metal only: paired in-process A/B of single-token decode attention (matmul vs
    /// metal-sdpa). Per context the prompt is prefilled once; every measured request then
    /// reuses all but the last prompt token (recomputed as one single-token step) and decodes
    /// `--gen-tokens`, so both arms do identical work from an identical cache. `--runs` = pairs;
    /// the first arm alternates per pair; `--warmup` pairs are discarded.
    DecodeAb,
    /// CUDA only (E53): paired in-process A/B of the device decode step's attention grid, one arm
    /// per `--splits` value (`MININFER_CUDA_DECODE_SPLITS` spellings: tiles, auto, a count; `+pf`
    /// adds E55's prefetching loads, `MININFER_CUDA_DECODE_LOADS=prefetch`). Per
    /// context the prompt is prefilled once; every measured request then reuses all but the last
    /// prompt token and decodes `--gen-tokens` from the same cache, so the arms differ only in the
    /// grid. Arm order rotates per round; `--warmup` rounds are discarded; `--runs` = rounds.
    DecodeSplitAb,
    /// Metal only: paired in-process A/B of multi-token prefill attention (matmul vs
    /// metal-sdpa). Every request prefills the whole prompt into a fresh, equivalent cache
    /// (new Session, no prefix reuse, `--prefill-chunk` chunks) and samples the first token;
    /// `--gen-tokens` is ignored (1 token). `--runs` = pairs; the first arm alternates per pair;
    /// `--warmup` pairs are discarded. Timing ends after the first token is sampled on the host
    /// (a device sync), so prefill time = TTFT here.
    PrefillAb,
    /// Paired in-process comparison of KV caches: native contiguous vs KVCacheX (paged decode)
    /// vs KVCacheX gather-every-step. Every round runs one fresh request per arm, in an order
    /// rotated per round, on the same prompt (no prefix reuse). Needs `--features kvcachex`.
    CacheAb,
    /// CPU decode-only comparison of contiguous and KVCacheX caches. Prompt lengths must be
    /// one past a KVCacheX block boundary so prefix reuse retains exactly n-1 positions.
    CacheDecodeAb,
    /// Multi-sequence throughput: `--batch-requests` requests of `--prompt-tokens[0]` tokens
    /// through the batch engine for each `--batch-sizes` value (order rotated per round), with
    /// the cache chosen by `--cache`.
    Batch,
    /// Mixed load through the batch engine, per `--schedules` value (order rotated per round):
    /// `--decoders` requests with `--prompt-tokens[0]`-token prompts decode `--gen-tokens`
    /// each, while `--arrivals` requests with `--prompt-tokens[1]`-token prompts arrive every
    /// `--arrival-gap-ms` (from t = gap) and generate 16 tokens. Reports decoder inter-token
    /// gaps, arrival time-to-first-token, generated tok/s over the wall time, and whether every
    /// schedule produced the same tokens. `--shared-prefix`: arrivals share all but their last
    /// 32 prompt tokens (prefix reuse with `--cache kvcachex`).
    MixedLoad,
    /// Repeated-context replay: the requests of `--workload FILE` (token ids and generated
    /// lengths, written by `scripts/eng/repeated_context.py`) run in file order through one
    /// session per `--arms` value: `no-reuse` (contiguous cache, every prompt recomputed),
    /// `lcp` (contiguous cache, longest-common-prefix reuse from the previous request) and
    /// `kvcachex` (KVCacheX pool: block-level prefix cache over every earlier request, sized by
    /// `--kvx-pool-contexts`). Arms take turns request by request, order rotated per request.
    /// The first `--warmup` requests run but are not measured. Reports per request: reused and
    /// recomputed prompt tokens, TTFT, decode speed and KV bytes; and whether each arm produced
    /// the first arm's tokens. The same file replays through llama-server for the comparison.
    Replay,
    /// Concurrent requests under one KV memory budget (E61): every request of `--workload FILE`
    /// is submitted at t = 0 to the batch engine (serial prefill admission, batched decode), once
    /// per `--arms` value, order rotated per round: `kvcachex` (one KVCacheX pool of
    /// `--kv-budget-mib`, block prefix cache on, shared-block admission: a prefix resident once
    /// serves every request), `kvcachex-noshare` (the same pool, prefix cache off) and
    /// `contiguous` (a native cache of `--max-ctx` positions per running sequence, so at most
    /// budget / (max-ctx x bytes per position) run at once). `--batch-sizes[0]` caps concurrency
    /// for every arm. Per request: TTFT and completion time from submission (queueing
    /// included), reused prompt tokens; per arm: makespan, generated tok/s, TTFT p50/p95, peak
    /// concurrency, KV bytes, and whether its tokens equal the first arm's. `--runs` rounds
    /// after `--warmup` rounds. KV dtype f16 or f32.
    Concurrent,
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
    /// Add a KVCacheX arm to prefix-reuse/alternating (needs `--features kvcachex`); with
    /// `--allow-inexact-reuse`, also one that gathers its blocks into dense tensors.
    #[arg(long)]
    with_kvcachex: bool,
    /// Free-form label stored with the results.
    #[arg(long, default_value = "")]
    label: String,
    /// `--scenario batch`: maximum batch sizes to compare (comma separated).
    #[arg(long, value_delimiter = ',', default_value = "1,2,4,8")]
    batch_sizes: Vec<usize>,
    /// `--scenario batch`: requests per measured run.
    #[arg(long, default_value_t = 8)]
    batch_requests: usize,
    /// `--scenario mixed-load`: schedules to compare: `serial`, `chunked:<budget>`, `mixed:<budget>`.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "serial,chunked:128,mixed:128"
    )]
    schedules: Vec<String>,
    /// `--scenario mixed-load`: long-running decoding requests.
    #[arg(long, default_value_t = 4)]
    decoders: usize,
    /// `--scenario mixed-load`: long-prompt requests arriving during decode.
    #[arg(long, default_value_t = 4)]
    arrivals: usize,
    /// `--scenario mixed-load`: milliseconds between arrivals.
    #[arg(long, default_value_t = 400.0)]
    arrival_gap_ms: f64,
    /// `--scenario mixed-load`: arrivals share their prompt prefix.
    #[arg(long)]
    shared_prefix: bool,
    /// `--scenario replay`: the workload file (JSON: `name`, `requests` of `id`, `tokens`, `gen`).
    #[arg(long)]
    workload: Option<PathBuf>,
    /// `--scenario decode-split-ab`: decode attention grids (comma separated): tiles, auto, <n>,
    /// each optionally `+pf` (E55 prefetching loads, the default since s25); an arm without `+pf`
    /// runs E36's streaming loads.
    #[arg(long, value_delimiter = ',', default_value = "tiles,auto")]
    splits: Vec<String>,
    /// `--scenario replay`: cache arms (comma separated): no-reuse, lcp, kvcachex.
    /// `--scenario concurrent`: kvcachex, kvcachex-noshare, contiguous.
    #[arg(long, value_delimiter = ',', default_value = "lcp")]
    arms: Vec<String>,
    /// `--scenario concurrent`: KV memory budget in MiB shared by every arm.
    #[arg(long, default_value_t = 0)]
    kv_budget_mib: usize,
}

fn main() -> Result<()> {
    let given = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&given).unwrap_or_else(|e| e.exit());
    if let Some(m) = given.subcommand_matches("verify-reuse") {
        for (id, flag) in [
            ("max_ctx", "--max-ctx"),
            ("prefill_chunk", "--prefill-chunk"),
        ] {
            if m.value_source(id) == Some(clap::parser::ValueSource::CommandLine) {
                bail!("verify-reuse chooses its own chunk sizes and context length: {flag} has no effect");
            }
        }
    }
    let threads = match &cli.cmd {
        Cmd::Run(a) => a.m.threads,
        Cmd::Info(m) => m.threads,
        Cmd::Bench(a) => a.m.threads,
        Cmd::Perplexity(a) => a.m.threads,
        Cmd::VerifyReuse(a) => a.m.threads,
        Cmd::Batch(a) => a.m.threads,
        Cmd::Serve(a) => a.m.threads,
    };
    configure_threads(threads);
    match cli.cmd {
        Cmd::Run(a) => run(a),
        Cmd::Info(a) => info(a),
        Cmd::Bench(a) => bench(a),
        Cmd::Perplexity(a) => perplexity(a),
        Cmd::VerifyReuse(a) => verify_reuse(a),
        Cmd::Batch(a) => batch_cmd(a),
        Cmd::Serve(a) => serve(a),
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
        kv_dtype: m.kv_dtype(),
        prefill_chunk: m.prefill_chunk,
        reuse_prefix,
        kvx_pool_contexts: m.kvx_pool_contexts,
    }
}

/// The CUDA kernel selections in effect (env defaults and overrides), recorded in bench
/// reports so a result names the configuration it measured; `null` off CUDA.
fn cuda_modes(m: &ModelArgs) -> serde_json::Value {
    #[cfg(feature = "cuda")]
    if matches!(m.backend, Backend::Cuda) {
        use mininfer::cuda_decode as cd;
        return serde_json::json!({
            "decode": format!("{:?}", cd::DecodeMode::from_env()),
            "gemv": format!("{:?}", cd::GemvMode::from_env()),
            // The selection a CUDA model on device 0 gets (E57 depends on the architecture).
            "gemv_k": format!(
                "{:?}",
                candle_core::Device::new_cuda(0)
                    .map(|d| cd::GemvK::for_device(&d))
                    .unwrap_or_else(|_| cd::GemvK::from_env())
            ),
            "decode_attn": format!("{:?}", cd::DecodeAttnMode::from_env()),
            "prefill_attn": format!("{:?}", cd::PrefillAttnMode::from_env()),
            "flash_kernel": format!("{:?}", cd::FlashKernel::from_env()),
            "decode_splits": cd::DecodeSplits::from_env().map(|v| v.label()).unwrap_or_else(|e| e.to_string()),
            "decode_loads": format!("{:?}", cd::DecodeLoads::from_env()),
            "prefill_softmax": format!("{:?}", cd::PrefillSoftmaxMode::from_env()),
            "fused_proj_env": std::env::var("MININFER_FUSED_PROJ").ok(),
            "kvx_attn_env": std::env::var("MININFER_KVX_ATTN").ok(),
            "kvx_prefill_env": std::env::var("MININFER_KVX_PREFILL").ok(),
            "decode_int8_env": std::env::var("MININFER_CUDA_DECODE_INT8").ok(),
            "int8_sink_positions": cd::int8::sink_positions(),
        });
    }
    let _ = m;
    serde_json::Value::Null
}

/// Bytes of the repacked GEMV copy this model made (E32 `q8r`; `Some(0)` = in-place weights);
/// `None` off CUDA.
fn cuda_q8_repacked_bytes(model: &model::LlamaModel) -> Option<usize> {
    #[cfg(feature = "cuda")]
    if model.device.is_cuda() {
        return Some(model.q8_extra_bytes());
    }
    let _ = model;
    None
}

fn repack_bytes(m: &ModelArgs, ct: &candle_core::quantized::gguf_file::Content) -> usize {
    match m.backend {
        Backend::Cpu => model::cpu_repack_bytes(ct),
        #[cfg(feature = "cuda")]
        Backend::Cuda
            if mininfer::cuda_decode::DecodeMode::from_env()
                != mininfer::cuda_decode::DecodeMode::Off
                && mininfer::cuda_decode::GemvMode::from_env()
                    == mininfer::cuda_decode::GemvMode::Q8Repacked =>
        {
            model::q8_0_matrix_bytes(ct)
        }
        _ => 0,
    }
}

/// The prefill score model for this backend and configuration (E43): which attention path a
/// prefill chunk takes decides whether a `(n_head, chunk, max_ctx)` score tensor exists.
fn score_memory(m: &ModelArgs, head_dim: usize) -> Result<memory::ScoreMemory> {
    use memory::ScoreMemory::{Fused, Materialized, Tiled};
    let forced_matmul = m.prefill_attention == Some(model::PrefillAttention::Matmul);
    Ok(match m.backend {
        Backend::Cpu => Tiled {
            budget_bytes: model::cpu_prefill_tile_bytes_from_env(),
        },
        Backend::Metal
            if !forced_matmul && model::metal_sdpa_prefill_supported(head_dim, m.kv_dtype()) =>
        {
            Fused
        }
        #[cfg(feature = "cuda")]
        Backend::Cuda => {
            use mininfer::cuda_decode::{flash_prefill_supported, PrefillAttnMode};
            let dev = device::open(Backend::Cuda)?;
            // E47: the int8 cache always prefills with its own flash kernel (no matmul fallback).
            let int8_contiguous = m.kv_dtype() == mininfer::kv_cache::KV_INT8
                && m.cache != CacheKind::Kvcachex
                && m.cache != CacheKind::KvcachexGather;
            if int8_contiguous
                || (PrefillAttnMode::from_env() == PrefillAttnMode::Flash
                    && flash_prefill_supported(&dev, head_dim, m.kv_dtype()))
            {
                Fused
            } else {
                Materialized
            }
        }
        _ => Materialized,
    })
}

/// The default pre-flight budget and where it comes from (E43). It used to be half of the
/// host's physical memory on every backend, which is the wrong memory on a discrete GPU.
fn default_budget(backend: Backend) -> Result<(usize, &'static str)> {
    let host_half = || {
        memory::physical_memory()
            .map(|b| (b / 2) as usize)
            .unwrap_or(4 << 30)
    };
    Ok(match backend {
        Backend::Cpu => (host_half(), "50% of physical memory"),
        #[cfg(feature = "metal")]
        Backend::Metal => match device::open(Backend::Metal)? {
            candle_core::Device::Metal(d) => (
                d.device().recommended_max_working_set_size(),
                "the Metal device's recommended working set",
            ),
            _ => (host_half(), "50% of physical memory"),
        },
        #[cfg(feature = "cuda")]
        Backend::Cuda => {
            let dev = device::open(Backend::Cuda)?;
            (
                mininfer::cuda_decode::device_mem_info(&dev)?.0,
                "free CUDA device memory",
            )
        }
        #[allow(unreachable_patterns)]
        _ => (host_half(), "50% of physical memory"),
    })
}

/// E48: the KVCacheX pool holds `--kvx-pool-contexts` full contexts of blocks (default 2); the
/// estimate used to count one, under-stating KVCacheX memory by up to that factor.
fn add_kvx_pool(m: &ModelArgs, est: &mut memory::MemoryEstimate) {
    if matches!(m.cache, CacheKind::Kvcachex | CacheKind::KvcachexGather) {
        let extra = est.kv_cache * (m.kvx_pool_contexts.max(1) - 1);
        est.kv_cache += extra;
        est.total += extra;
    }
}

/// Pre-flight memory check from the header alone; returns the estimate.
fn preflight(m: &ModelArgs) -> Result<memory::MemoryEstimate> {
    preflight_for(m, 1)
}

/// As [`preflight`], for `caches` separate K/V caches.
fn preflight_for(m: &ModelArgs, caches: usize) -> Result<memory::MemoryEstimate> {
    let ct = model::read_gguf_header(&m.model)?;
    let cfg = mininfer::config::LlamaConfig::from_gguf_metadata(&ct.metadata)?;
    model::validate_tensors(&ct, &cfg)?;
    let geom = mininfer::kv_cache::KvGeometry {
        n_layer: cfg.n_layer,
        n_kv_head: cfg.n_kv_head,
        head_dim: cfg.head_dim,
        max_ctx: m.max_ctx,
        dtype: m.kv_dtype(),
    };
    if m.max_ctx > cfg.train_ctx {
        bail!(
            "--max-ctx {} exceeds the model's training context {} (llama.context_length)",
            m.max_ctx,
            cfg.train_ctx
        );
    }
    let mut est = memory::estimate(
        &cfg,
        model::weight_bytes(&ct),
        repack_bytes(m, &ct),
        &geom,
        m.prefill_chunk,
        score_memory(m, cfg.head_dim)?,
    );
    add_kvx_pool(m, &mut est);
    let more = est.kv_cache * (caches - 1);
    est.kv_cache += more;
    est.total += more;
    let (budget, source) = match m.mem_budget_mb {
        Some(mb) => (mb << 20, "--mem-budget-mb"),
        None => default_budget(m.backend)?,
    };
    memory::check_budget(&est, budget).with_context(|| format!("budget source: {source}"))?;
    Ok(est)
}

fn load(m: &ModelArgs) -> Result<(LlamaModel, Tokenizer)> {
    let dev = device::open(m.backend)?;
    let mut model = LlamaModel::load(&m.model, &dev)
        .with_context(|| format!("loading {}", m.model.display()))?;
    if let Some(a) = m.decode_attention {
        model.set_decode_attention(a)?;
    }
    if let Some(a) = m.prefill_attention {
        model.set_prefill_attention(a)?;
    }
    model.allow_inexact_reuse = m.allow_inexact_reuse;
    if !model.report.batch_dependent_formats.is_empty() {
        eprintln!(
            "note: products with {} weights depend on the batch on this CPU, so chunking, batching and prefix \
             reuse can change the output slightly",
            model.report.batch_dependent_formats.join(", ")
        );
    }
    if !m.no_warmup {
        model.warmup()?;
    }
    let ct = model::read_gguf_header(&m.model)?;
    let beside = m.model.with_file_name("tokenizer.json");
    let tok = match (&m.tokenizer, Tokenizer::from_gguf(&ct.metadata)) {
        (Some(p), _) => Tokenizer::load(p, &ct.metadata)?,
        (None, Ok(t)) => t,
        (None, Err(_)) if beside.exists() => Tokenizer::load(&beside, &ct.metadata)?,
        (None, Err(e)) => return Err(e.into()),
    };
    Ok((model, tok))
}

/// Whether llama.cpp would prepend BOS when tokenizing for this GGUF: the explicit
/// `tokenizer.ggml.add_bos_token` when present; otherwise llama.cpp's per-vocabulary default,
/// which is true for SentencePiece (`tokenizer.ggml.model = "llama"`) and for the Llama-3 BPE
/// pre-tokenizers, false otherwise. Checked with `llama-tokenize` (build 11669): SmolLM2
/// (add_bos_token = false) gets no BOS; Llama-3.2 (no key, pre = "llama-bpe") gets BOS 128000.
fn add_bos_token(ct: &candle_core::quantized::gguf_file::Content) -> bool {
    let md = &ct.metadata;
    if let Some(v) = md
        .get("tokenizer.ggml.add_bos_token")
        .and_then(|v| v.to_bool().ok())
    {
        return v;
    }
    let s = |k: &str| md.get(k).and_then(|v| v.to_string().ok()).cloned();
    matches!(
        (
            s("tokenizer.ggml.model").as_deref(),
            s("tokenizer.ggml.pre").as_deref(),
        ),
        (Some("llama"), _) | (Some("gpt2"), Some("llama3" | "llama-v3" | "llama-bpe"))
    )
}

fn api_key(file: Option<&Path>) -> Result<Option<mininfer::access::ApiKey>> {
    let text = match file {
        Some(f) => {
            std::fs::read_to_string(f).with_context(|| format!("API key in {}", f.display()))?
        }
        None => match std::env::var("MININFER_API_KEY") {
            Ok(k) => k,
            Err(std::env::VarError::NotPresent) => return Ok(None),
            // The error itself would show the value.
            Err(std::env::VarError::NotUnicode(_)) => bail!("MININFER_API_KEY is not text"),
        },
    };
    Ok(Some(mininfer::access::ApiKey::new(&text)?))
}

fn serve(mut a: ServeArgs) -> Result<()> {
    use mininfer::batch::{BatchConfig, BatchEngine, BatchOptions, Schedule};
    if a.parallel == 0 {
        bail!("--parallel must be at least 1");
    }
    if a.parallel > mininfer::serve::QUEUE {
        bail!("--parallel can be at most {}", mininfer::serve::QUEUE);
    }
    let key = api_key(a.api_key_file.as_deref())?;
    if key.is_none() && !a.host.is_loopback() {
        bail!("--host {} can be reached from other machines, so it needs --api-key-file or MININFER_API_KEY", a.host);
    }
    let shared = matches!(a.m.cache, CacheKind::Kvcachex | CacheKind::KvcachexGather);
    if shared {
        a.m.kvx_pool_contexts = a.m.kvx_pool_contexts.max(a.parallel);
    }
    preflight_for(&a.m, if shared { 1 } else { a.parallel })?;
    let (model, tok) = load(&a.m)?;
    let bos = add_bos_token(&model::read_gguf_header(&a.m.model)?);
    let bos = model.cfg.bos_token_id.filter(|_| bos);
    let name = a.m.model.file_name().unwrap_or_default().to_string_lossy();
    if tok.chat_format().is_none() {
        bail!("the chat template of this model is not supported, so it cannot be served (`run --raw` and `batch --raw` work)");
    }
    let tok = std::sync::Arc::new(tok);
    let open = || -> Result<_> {
        let l = std::net::TcpListener::bind((a.host, a.port))?;
        eprintln!("listening on http://{}", l.local_addr()?);
        Ok(l)
    };
    if a.parallel == 1 {
        let mut session = Session::new(&model, session_cfg(&a.m, true))?;
        session.set_drafter(a.guess.drafter());
        mininfer::serve::serve(&open()?, &mut session, &tok, bos, &name, key)?;
        return Ok(());
    }
    if !shared {
        eprintln!("note: with --parallel, only --cache kvcachex reuses earlier prompts; every prompt is computed in full");
    }
    let cfg = BatchConfig {
        max_batch: a.parallel,
        max_ctx: a.m.max_ctx,
        prefill_chunk: a.m.prefill_chunk,
        // An answer in progress waits for at most this many prompt tokens of a new request per token.
        schedule: Schedule::Chunked { budget: 64 },
    };
    let engine = || {
        let blocks = a.m.kvx_pool_contexts * a.m.max_ctx.div_ceil(16);
        let source = batch_source(&a.m, &model, a.parallel, shared.then_some(blocks), shared)
            .map_err(|e| mininfer::error::MiError::Config(format!("{e:#}")))?;
        let opts = BatchOptions {
            kv_dtype: a.m.kv_dtype(),
            ..Default::default()
        };
        let mut e = BatchEngine::with_options(&model, cfg, source, opts)?;
        e.require_exact()?;
        e.set_drafter(a.guess.for_batch())?;
        Ok(e)
    };
    // Before the port opens: a wrong option must end the program, not the first request.
    engine()?;
    mininfer::serve::serve_batch(&open()?, engine, &tok, bos, &name, key)?;
    Ok(())
}

fn run(a: RunArgs) -> Result<()> {
    let est = preflight(&a.m)?;
    let (model, tok) = load(&a.m)?;
    let prompt = match (&a.prompt, &a.prompt_file) {
        (Some(p), _) => p.clone(),
        (None, Some(f)) => {
            std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?
        }
        (None, None) => bail!("--prompt or --prompt-file is required"),
    };
    let prompt_text = if a.raw {
        prompt
    } else {
        let system = a.system.as_deref().map(|s| ("system", s));
        let messages: Vec<_> = system.into_iter().chain([("user", &*prompt)]).collect();
        tok.chat_messages_thinking(&messages, !a.no_think)?
    };
    let mut ids = tok.encode(&prompt_text)?;
    // Honour the GGUF's add_bos_token flag, as `perplexity` does (Llama-2/3 files set it; the
    // chat templates of models that need BOS already start with it, so never add it twice).
    let ct = model::read_gguf_header(&a.m.model)?;
    if let (Some(bos), true) = (model.cfg.bos_token_id, add_bos_token(&ct)) {
        if ids.first() != Some(&bos) {
            ids.insert(0, bos);
        }
    }
    let mut session = Session::new(&model, session_cfg(&a.m, false))?;
    session.set_drafter(a.guess.drafter());
    let mut sampler = Sampler::new(SamplingParams {
        temperature: a.temperature,
        top_p: a.top_p,
        seed: a.seed,
        ..Default::default()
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
             decode {} tok at {:.2} tok/s ({} of {} guesses right) | stop: {:?}",
            model.report.load_time_ms,
            model.report.warmup_ms.unwrap_or(0.0),
            stats.prompt_tokens,
            stats.prefill_ms,
            stats.prefill_tok_s,
            stats.ttft_ms,
            stats.generated_tokens.saturating_sub(1),
            stats.decode_tok_s,
            stats.right_guesses,
            stats.guessed_tokens,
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

/// Digests of the cold run in new processes with other thread counts (Candle sizes its pools once).
fn digests_at(threads: &[usize]) -> Result<Vec<(usize, String)>> {
    let mut args: Vec<std::ffi::OsString> = Vec::new();
    let mut given = std::env::args_os().skip(1);
    while let Some(x) = given.next() {
        match x.to_str() {
            Some("--threads") => drop(given.next()),
            Some(s) if s.starts_with("--threads=") => {}
            _ => args.push(x),
        }
    }
    let mut out = Vec::new();
    for &n in threads {
        let run = std::process::Command::new(std::env::current_exe()?)
            .args(&args)
            .args(["--digest-only", "--threads", &n.to_string()])
            .stderr(std::process::Stdio::inherit())
            .output()?;
        if !run.status.success() {
            bail!("the run with {n} threads failed");
        }
        out.push((n, String::from_utf8(run.stdout)?.trim().to_string()));
    }
    Ok(out)
}

fn verify_reuse(a: VerifyArgs) -> Result<()> {
    match a.m.cache {
        CacheKind::Contiguous => {}
        CacheKind::Kvcachex if cfg!(feature = "kvcachex") => {}
        CacheKind::Kvcachex => {
            bail!("this build has no KVCacheX support; rebuild with `--features kvcachex`")
        }
        other => bail!(
            "the {} cache is a comparison baseline whose results depend on the chunk size: nothing to verify",
            other.to_possible_value().expect("not skipped").get_name()
        ),
    }
    let (model, tok) = load(&a.m)?;
    let mut ids = match &a.file {
        Some(f) => tok.encode(&std::fs::read_to_string(f)?)?,
        None => {
            let v = model.cfg.vocab_size as u64;
            (0..a.tokens as u64)
                .map(|i| ((i * i * 7919 + i * 104_729 + 11) % v) as u32)
                .collect()
        }
    };
    ids.truncate(a.tokens);
    if ids.is_empty() {
        bail!(
            "no tokens to compare (--file is read once per thread count, so it cannot be a pipe)"
        );
    }
    if a.digest_only {
        println!(
            "{}",
            mininfer::reuse::cold_digest(&model, &ids, a.m.kv_dtype())?
        );
        return Ok(());
    }
    let v = mininfer::reuse::verify(&model, &ids, a.m.kv_dtype())?;
    let on_cpu = model.device.is_cpu();
    drop(model); // the runs with other thread counts load it again
    let threads = candle_core::utils::get_num_threads();
    let others: Vec<usize> = [1, 3].into_iter().filter(|&n| n != threads).collect();
    let others = if on_cpu {
        digests_at(&others)?
    } else {
        Vec::new()
    };
    let wrong_threads = others.iter().filter(|(_, d)| *d != v.digest).count();
    let differ = v.paths.iter().filter(|r| !r.exact()).count() + wrong_threads;
    let total = v.paths.len() + others.len();
    if a.json {
        let mut j = serde_json::to_value(&v)?;
        j["threads"] = threads.into();
        j["other_thread_counts"] = (others.iter())
            .map(|(n, d)| serde_json::json!({"threads": n, "exact": *d == v.digest}))
            .collect();
        println!("{}", serde_json::to_string_pretty(&j)?);
    } else {
        println!(
            "{} tokens, backend {:?}, K/V {}, compared with one cold run in chunks of 64 (rows that differ / rows)",
            ids.len(),
            a.m.backend,
            kv_label(a.m.kv_dtype())
        );
        v.paths.iter().for_each(|r| println!("{r}"));
        for (n, d) in &others {
            let verdict = if *d == v.digest { "exact " } else { "DIFFER" };
            println!(
                "{verdict} cold run with {n} instead of {threads} threads (all bits, by digest)"
            );
        }
        if !cfg!(feature = "kvcachex") {
            println!("not checked: block storage, forks, prefix hits and eviction (this build has no `kvcachex` feature)");
        }
        println!(
            "sha256 of the cold run's K/V, hidden states and logits: {}",
            v.digest
        );
    }
    if differ > 0 {
        bail!("{differ} of {total} runs differ from the cold run");
    }
    Ok(())
}

fn perplexity(a: PplArgs) -> Result<()> {
    let (model, tok) = load(&a.m)?;
    let text = std::fs::read_to_string(&a.file)
        .with_context(|| format!("reading {}", a.file.display()))?;
    if text.contains("\r\n") {
        // The bytes are tokenized as they are. llama-perplexity on Windows reads in text mode
        // (CRLF becomes LF), so the two engines would score different token streams.
        eprintln!(
            "warning: {} has CRLF line endings; they are tokenized as-is, so results are not \
             comparable with an LF copy or with llama-perplexity on Windows",
            a.file.display()
        );
    }
    let mut ids = tok.encode(&text)?;
    // llama-perplexity tokenizes the whole text with BOS (when the vocabulary adds one), so the
    // chunk boundaries are counted from that BOS; eval then also puts BOS at every chunk start.
    let ct = model::read_gguf_header(&a.m.model)?;
    let bos = if add_bos_token(&ct) {
        model.cfg.bos_token_id
    } else {
        None
    };
    if let Some(b) = bos {
        if ids.first() != Some(&b) {
            ids.insert(0, b);
        }
    }
    if let Some(p) = &a.dump_tokens {
        std::fs::write(
            p,
            ids.iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )?;
    }
    // The cache named by --cache, fresh per chunk (before 2026-12-21 this always used the
    // contiguous cache, so `--cache kvcachex` perplexity silently measured the contiguous one).
    let geom = model.kv_geometry(a.ctx, a.m.kv_dtype());
    let opts = mininfer::kv_cache::CacheOptions {
        prefix_caching: false,
        block_size: 16,
        pool_contexts: 1,
    };
    let r = mininfer::eval::perplexity_with(
        &model,
        &ids,
        a.ctx,
        a.m.prefill_chunk,
        bos,
        a.chunks,
        &mut || mininfer::kv_cache::build_cache_with(a.m.cache, geom, &model.device, opts),
    )?;
    println!(
        "ppl {:.4} +/- {:.4} | {} chunks x {} tokens, {} scored | cache {:?} | kv {:?} | backend {:?} | {:.1} s",
        r.ppl,
        r.ppl_uncertainty,
        r.n_chunks,
        r.n_ctx,
        r.scored_tokens,
        a.m.cache,
        a.m.kv_dtype(),
        a.m.backend,
        r.seconds
    );
    if let Some(p) = &a.dump_scored {
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut s = String::with_capacity(r.scored.len() * 16);
        for (t, lp) in &r.scored {
            s.push_str(&format!("{t}\t{lp:.6}\n"));
        }
        std::fs::write(p, s)?;
    }
    if let Some(p) = &a.out {
        let v = serde_json::json!({
            "report": r,
            "file": a.file.file_name().map(|s| s.to_string_lossy().to_string()),
            "file_sha256": sha256_file(&a.file)?,
            "model": { "path": a.m.model.file_name().map(|s| s.to_string_lossy().to_string()), "sha256": sha256_file(&a.m.model)? },
            "settings": { "backend": a.m.backend, "cache": format!("{:?}", a.m.cache), "kv_dtype": kv_label(a.m.kv_dtype()), "batch": a.m.prefill_chunk,
                          "prefill_attention": model.prefill_attention(), "decode_attention": model.decode_attention() },
            "host": HostInfo::collect(),
        });
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(p, serde_json::to_string_pretty(&v)?)?;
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
        dtype: m.kv_dtype(),
    };
    let mut est = memory::estimate(
        &cfg,
        model::weight_bytes(&ct),
        repack_bytes(&m, &ct),
        &geom,
        m.prefill_chunk,
        score_memory(&m, cfg.head_dim)?,
    );
    add_kvx_pool(&m, &mut est);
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
    if a.scenario == Scenario::DecodeAb {
        return bench_decode_ab(&a, &model, &tok, model_sha);
    }
    if a.scenario == Scenario::PrefillAb {
        return bench_prefill_ab(&a, &model, &tok, model_sha);
    }
    if a.scenario == Scenario::DecodeSplitAb {
        return bench_decode_split_ab(&a, &model, &tok, model_sha);
    }
    if a.scenario == Scenario::CacheAb {
        return bench_cache_ab(&a, &model, &tok, model_sha);
    }
    if a.scenario == Scenario::CacheDecodeAb {
        return bench_cache_decode_ab(&a, &model, &tok, model_sha);
    }
    if a.scenario == Scenario::MixedLoad {
        return bench_mixed_load(&a, &model, &tok, model_sha);
    }
    if a.scenario == Scenario::Batch {
        return bench_batch(&a, &model, &tok, model_sha);
    }
    if a.scenario == Scenario::Replay {
        return bench_replay(&a, &model, model_sha);
    }
    if a.scenario == Scenario::Concurrent {
        return bench_concurrent(&a, &model, model_sha);
    }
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
            Scenario::DecodeAb => unreachable!("handled by bench_decode_ab"),
            Scenario::PrefillAb => unreachable!("handled by bench_prefill_ab"),
            Scenario::DecodeSplitAb => unreachable!("handled by bench_decode_split_ab"),
            Scenario::CacheAb
            | Scenario::CacheDecodeAb
            | Scenario::Batch
            | Scenario::MixedLoad
            | Scenario::Replay
            | Scenario::Concurrent => {
                unreachable!("handled above")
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
                    let kv = a.m.kv_dtype_for_arms(&[a.m.cache, CacheKind::Kvcachex]);
                    for (_, c) in arm_cfgs.iter_mut() {
                        c.kv_dtype = kv;
                    }
                    let mut c = session_cfg(&a.m, true);
                    c.kv_dtype = kv;
                    c.cache = CacheKind::Kvcachex;
                    arm_cfgs.push(("kvcachex", c));
                    // Its results depend on the chunk size, so it is refused without the flag.
                    if a.m.allow_inexact_reuse {
                        c.cache = CacheKind::KvcachexGather;
                        arm_cfgs.push(("kvx-gather", c));
                    }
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
            "decode_attention": model.decode_attention(),
            "fused_decode_layer_calls": model.fused_decode_calls(),
            "prefill_attention": model.prefill_attention(),
            "fused_prefill_layer_calls": model.fused_prefill_calls(),
            "cuda_modes": cuda_modes(&a.m),
            "cuda_q8_repacked_bytes": cuda_q8_repacked_bytes(&model),
            "cuda_visible_devices": std::env::var("CUDA_VISIBLE_DEVICES").ok(),
            "cpu_isa": matches!(a.m.backend, Backend::Cpu).then(|| format!("{:?}", mininfer::packed::Isa::current())),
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

/// Paired in-process A/B of decode attention; see [`Scenario::DecodeAb`].
fn bench_decode_ab(
    a: &BenchArgs,
    model: &LlamaModel,
    tok: &Tokenizer,
    model_sha: String,
) -> Result<()> {
    use model::DecodeAttention::{Matmul, MetalSdpa};
    if a.m.backend != Backend::Metal {
        bail!("--scenario decode-ab compares Metal decode paths; use --backend metal");
    }
    // Both arms' kernels (incl. the two-pass SDPA kernel from 1024 keys) are compiled by the
    // per-context warm-up decodes below, before any measured pair.
    let restore = model.decode_attention();
    let mut records = Vec::new();
    println!(
        "{:>6} {:>5} {:>7} {:>10} {:>10} {:>7} {:>6}",
        "ctx", "pair", "first", "matmul t/s", "sdpa t/s", "ratio", "fused"
    );
    for &n in &a.prompt_tokens {
        if n + a.gen_tokens > a.m.max_ctx {
            bail!(
                "prompt {n} + gen {} exceeds --max-ctx {}",
                a.gen_tokens,
                a.m.max_ctx
            );
        }
        let prompt = synthetic_prompt(tok, n, "Paired decode prompt. ")?;
        let mut session = Session::new(model, session_cfg(&a.m, true))?;
        // initial full prefill (not measured), then one decode per arm at this context length
        for arm in [Matmul, MetalSdpa] {
            model.set_decode_attention(arm)?;
            let mut sampler = Sampler::new(SamplingParams::default());
            session.generate(&prompt, a.gen_tokens, &mut sampler, |_| Ok(true), |_| false)?;
        }
        let mut first_out: Option<Vec<u32>> = None;
        for p in 0..a.warmup + a.runs {
            let order = if p % 2 == 0 {
                [Matmul, MetalSdpa]
            } else {
                [MetalSdpa, Matmul]
            };
            let mut row = serde_json::Map::new();
            for (pos, arm) in order.into_iter().enumerate() {
                model.set_decode_attention(arm)?;
                let c0 = model.fused_decode_calls();
                let mut sampler = Sampler::new(SamplingParams::default());
                let (out, st) = session.generate(
                    &prompt,
                    a.gen_tokens,
                    &mut sampler,
                    |_| Ok(true),
                    |_| false,
                )?;
                let fused = model.fused_decode_calls() - c0;
                if st.reused_tokens != n - 1 {
                    bail!(
                        "pair {p}: expected {} reused tokens, got {}",
                        n - 1,
                        st.reused_tokens
                    );
                }
                let same_output = match &first_out {
                    None => {
                        first_out = Some(out.clone());
                        true
                    }
                    Some(f) => *f == out,
                };
                let key = if arm == Matmul { "matmul" } else { "sdpa" };
                row.insert(
                    key.into(),
                    serde_json::json!({
                        "position": pos, "decode_tok_s": st.decode_tok_s, "decode_ms": st.decode_ms,
                        "step1_ms": st.ttft_ms, "generated": st.generated_tokens,
                        "fused_layer_calls": fused, "same_output_as_first_request": same_output,
                    }),
                );
            }
            let f = |k: &str| row[k]["decode_tok_s"].as_f64().unwrap_or(0.0);
            let (mt, sd) = (f("matmul"), f("sdpa"));
            let first = if p % 2 == 0 { "matmul" } else { "sdpa" };
            let measured = p >= a.warmup;
            println!(
                "{n:>6} {p:>5} {first:>7} {mt:>10.2} {sd:>10.2} {:>7.3} {:>6}{}",
                sd / mt,
                row["sdpa"]["fused_layer_calls"],
                if measured {
                    ""
                } else {
                    "  (warm-up, discarded)"
                }
            );
            row.insert("context".into(), n.into());
            row.insert("pair".into(), p.into());
            row.insert("first".into(), first.into());
            row.insert("measured".into(), measured.into());
            records.push(serde_json::Value::Object(row));
        }
    }
    model.set_decode_attention(restore)?;
    let report = serde_json::json!({
        "label": a.label,
        "timestamp_unix": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs(),
        "host": HostInfo::collect(),
        "model": {
            "path": a.m.model.file_name().map(|s| s.to_string_lossy().to_string()),
            "sha256": model_sha, "load": model.report,
        },
        "settings": {
            "scenario": "decode-ab", "backend": a.m.backend, "session": session_cfg(&a.m, true),
            "gen_tokens": a.gen_tokens, "pairs": a.runs, "warmup_pairs": a.warmup,
            "sampling": SamplingParams::default(), "eos_ignored": true,
            "method": "one loaded model, one session per context; prompt prefilled once; every request reuses n-1 prompt tokens, recomputes 1 as a single-token step, then decodes gen_tokens; arm order alternates per pair",
        },
        "peak_rss_bytes": memory::peak_rss().unwrap_or(0),
        "pairs": records,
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

/// Paired in-process A/B of the CUDA decode attention grid; see [`Scenario::DecodeSplitAb`].
fn bench_decode_split_ab(
    a: &BenchArgs,
    model: &LlamaModel,
    tok: &Tokenizer,
    model_sha: String,
) -> Result<()> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (a, model, tok, model_sha);
        bail!("--scenario decode-split-ab needs a CUDA build (`--features cuda`)");
    }
    #[cfg(feature = "cuda")]
    {
        use mininfer::cuda_decode::{DecodeLoads, DecodeSplits};
        if a.m.backend != Backend::Cuda {
            bail!("--scenario decode-split-ab compares CUDA decode grids; use --backend cuda");
        }
        // An arm is a grid, optionally `+pf` for the E55 prefetching loads.
        #[derive(Clone, Copy)]
        struct Arm {
            splits: DecodeSplits,
            loads: DecodeLoads,
        }
        impl Arm {
            fn label(self) -> String {
                match self.loads {
                    DecodeLoads::Stream => self.splits.label(),
                    DecodeLoads::Prefetch => format!("{}+pf", self.splits.label()),
                }
            }
            fn apply(self) {
                DecodeSplits::set_override(Some(self.splits));
                DecodeLoads::set_override(Some(self.loads));
            }
        }
        let arms = a
            .splits
            .iter()
            .map(|v| {
                let (g, loads) = match v.strip_suffix("+pf") {
                    Some(g) => (g, DecodeLoads::Prefetch),
                    None => (v.as_str(), DecodeLoads::Stream),
                };
                Ok(Arm {
                    splits: DecodeSplits::parse(Some(g)).map_err(anyhow::Error::from)?,
                    loads,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if arms.len() < 2 {
            bail!("--splits needs at least two arms");
        }
        let mut records = Vec::new();
        print!("{:>6} {:>5}", "ctx", "round");
        for arm in &arms {
            print!(" {:>12}", format!("{} t/s", arm.label()));
        }
        println!(" {:>6}", "same");
        let result = (|| -> Result<()> {
            for &n in &a.prompt_tokens {
                if n + a.gen_tokens + 1 > a.m.max_ctx {
                    bail!(
                        "prompt {n} + gen {} exceeds --max-ctx {}",
                        a.gen_tokens,
                        a.m.max_ctx
                    );
                }
                let prompt = synthetic_prompt(tok, n, "Paired decode prompt. ")?;
                let mut session = Session::new(model, session_cfg(&a.m, true))?;
                // Unmeasured: the prefill, then one request per arm (kernel compile, graph capture).
                for &arm in &arms {
                    arm.apply();
                    let mut sampler = Sampler::new(SamplingParams::default());
                    session.generate(
                        &prompt,
                        a.gen_tokens,
                        &mut sampler,
                        |_| Ok(true),
                        |_| false,
                    )?;
                }
                let mut first_out: Option<Vec<u32>> = None;
                for round in 0..a.warmup + a.runs {
                    let measured = round >= a.warmup;
                    let mut row = serde_json::Map::new();
                    let mut rates = vec![0f64; arms.len()];
                    let mut same_all = true;
                    for j in 0..arms.len() {
                        let k = (j + round) % arms.len();
                        arms[k].apply();
                        let mut sampler = Sampler::new(SamplingParams::default());
                        let (out, st) = session.generate(
                            &prompt,
                            a.gen_tokens,
                            &mut sampler,
                            |_| Ok(true),
                            |_| false,
                        )?;
                        if st.reused_tokens != n - 1 {
                            bail!(
                                "round {round}: expected {} reused tokens, got {}",
                                n - 1,
                                st.reused_tokens
                            );
                        }
                        let same = match &first_out {
                            None => {
                                first_out = Some(out.clone());
                                true
                            }
                            Some(f) => *f == out,
                        };
                        same_all &= same;
                        rates[k] = st.decode_tok_s;
                        row.insert(
                            arms[k].label(),
                            serde_json::json!({
                                "position": j, "decode_tok_s": st.decode_tok_s,
                                "decode_ms": st.decode_ms, "step1_ms": st.ttft_ms,
                                "generated": st.generated_tokens,
                                "same_output_as_first_request": same,
                            }),
                        );
                    }
                    print!("{n:>6} {round:>5}");
                    for r in &rates {
                        print!(" {r:>12.2}");
                    }
                    println!(
                        " {:>6}{}",
                        same_all,
                        if measured {
                            ""
                        } else {
                            "  (warm-up, discarded)"
                        }
                    );
                    row.insert("context".into(), n.into());
                    row.insert("round".into(), round.into());
                    row.insert("measured".into(), measured.into());
                    records.push(serde_json::Value::Object(row));
                }
            }
            Ok(())
        })();
        DecodeSplits::set_override(None);
        DecodeLoads::set_override(None);
        result?;
        let report = serde_json::json!({
            "label": a.label,
            "timestamp_unix": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs(),
            "host": HostInfo::collect(),
            "model": {
                "path": a.m.model.file_name().map(|s| s.to_string_lossy().to_string()),
                "sha256": model_sha, "load": model.report,
            },
            "settings": {
                "scenario": "decode-split-ab", "backend": a.m.backend, "session": session_cfg(&a.m, true),
                "arms": arms.iter().map(|x| x.label()).collect::<Vec<_>>(),
                "gen_tokens": a.gen_tokens, "rounds": a.runs, "warmup_rounds": a.warmup,
                "sampling": SamplingParams::default(), "eos_ignored": true,
                "cuda_modes": cuda_modes(&a.m),
                "method": "one loaded model, one session per context; prompt prefilled once; every request reuses n-1 prompt tokens, recomputes 1, then decodes gen_tokens with the arm's grid; arm order rotates per round",
            },
            "peak_rss_bytes": memory::peak_rss().unwrap_or(0),
            "rounds": records,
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
}

/// Paired in-process A/B of prefill attention; see [`Scenario::PrefillAb`].
fn bench_prefill_ab(
    a: &BenchArgs,
    model: &LlamaModel,
    tok: &Tokenizer,
    model_sha: String,
) -> Result<()> {
    use model::PrefillAttention::{Matmul, MetalSdpa};
    if a.m.backend != Backend::Metal {
        bail!("--scenario prefill-ab compares Metal prefill paths; use --backend metal");
    }
    let restore = model.prefill_attention();
    let cfg = session_cfg(&a.m, false);
    let mut records = Vec::new();
    println!(
        "{:>6} {:>5} {:>7} {:>11} {:>11} {:>7} {:>6}",
        "ctx", "pair", "first", "matmul ms", "sdpa ms", "speedup", "fused"
    );
    for &n in &a.prompt_tokens {
        if n + 1 > a.m.max_ctx {
            bail!("prompt {n} + 1 exceeds --max-ctx {}", a.m.max_ctx);
        }
        let prompt = synthetic_prompt(tok, n, "Paired prefill prompt. ")?;
        let mut first_out: Option<u32> = None;
        // one unmeasured request per arm at this length compiles every pipeline variant
        // (block alignment differs with chunk/offset), before the warm-up pairs
        for arm in [Matmul, MetalSdpa] {
            model.set_prefill_attention(arm)?;
            let mut s = Session::new(model, cfg)?;
            s.generate(
                &prompt,
                1,
                &mut Sampler::new(SamplingParams::default()),
                |_| Ok(true),
                |_| false,
            )?;
        }
        for p in 0..a.warmup + a.runs {
            let order = if p % 2 == 0 {
                [Matmul, MetalSdpa]
            } else {
                [MetalSdpa, Matmul]
            };
            let mut row = serde_json::Map::new();
            for (pos, arm) in order.into_iter().enumerate() {
                model.set_prefill_attention(arm)?;
                // fresh, equivalent cache for every request (allocation is outside the timing)
                let mut session = Session::new(model, cfg)?;
                model.device.synchronize()?;
                let c0 = model.fused_prefill_calls();
                let mut sampler = Sampler::new(SamplingParams::default());
                let (out, st) =
                    session.generate(&prompt, 1, &mut sampler, |_| Ok(true), |_| false)?;
                let fused = model.fused_prefill_calls() - c0;
                if st.prefilled_tokens != n || st.reused_tokens != 0 {
                    bail!(
                        "pair {p}: expected a full {n}-token prefill, got {} (+{} reused)",
                        st.prefilled_tokens,
                        st.reused_tokens
                    );
                }
                let same = match first_out {
                    None => {
                        first_out = Some(out[0]);
                        true
                    }
                    Some(f) => f == out[0],
                };
                let key = if arm == Matmul { "matmul" } else { "sdpa" };
                row.insert(
                    key.into(),
                    serde_json::json!({
                        "position": pos, "prefill_ms": st.prefill_ms, "prefill_tok_s": st.prefill_tok_s,
                        "ttft_ms": st.ttft_ms, "first_token": out[0], "fused_layer_calls": fused,
                        "same_first_token_as_first_request": same,
                    }),
                );
            }
            let f = |k: &str| row[k]["prefill_ms"].as_f64().unwrap_or(0.0);
            let (mm, sd) = (f("matmul"), f("sdpa"));
            let first = if p % 2 == 0 { "matmul" } else { "sdpa" };
            let measured = p >= a.warmup;
            println!(
                "{n:>6} {p:>5} {first:>7} {mm:>11.1} {sd:>11.1} {:>7.3} {:>6}{}",
                mm / sd,
                row["sdpa"]["fused_layer_calls"],
                if measured {
                    ""
                } else {
                    "  (warm-up, discarded)"
                }
            );
            row.insert("context".into(), n.into());
            row.insert("pair".into(), p.into());
            row.insert("first".into(), first.into());
            row.insert("measured".into(), measured.into());
            records.push(serde_json::Value::Object(row));
        }
    }
    model.set_prefill_attention(restore)?;
    let report = serde_json::json!({
        "label": a.label,
        "timestamp_unix": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs(),
        "host": HostInfo::collect(),
        "model": {
            "path": a.m.model.file_name().map(|s| s.to_string_lossy().to_string()),
            "sha256": model_sha, "load": model.report,
        },
        "settings": {
            "scenario": "prefill-ab", "backend": a.m.backend, "session": cfg,
            "decode_attention": model.decode_attention(),
            "pairs": a.runs, "warmup_pairs": a.warmup,
            "sampling": SamplingParams::default(),
            "method": "one loaded model; per request a new Session (fresh preallocated cache, no prefix reuse) prefills the whole prompt in prefill_chunk chunks and samples one token (host sync); prefill_ms = ttft_ms; arm order alternates per pair",
        },
        "peak_rss_bytes": memory::peak_rss().unwrap_or(0),
        "pairs": records,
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

// ------------------------------------------------------- cache A/B and multi-sequence

/// Builds the batch engine's cache source from the CLI cache choice.
fn batch_source(
    m: &ModelArgs,
    model: &LlamaModel,
    max_batch: usize,
    pool_blocks: Option<usize>,
    prefix_caching: bool,
) -> Result<mininfer::batch::CacheSource> {
    use mininfer::batch::CacheSource;
    match m.cache {
        CacheKind::Kvcachex | CacheKind::KvcachexGather => {
            #[cfg(feature = "kvcachex")]
            {
                let geom = model.kv_geometry(m.max_ctx, m.kv_dtype());
                let blocks = pool_blocks.unwrap_or(max_batch * m.max_ctx.div_ceil(16));
                let pool = mininfer::kvx_adapter::KvxPool::new(
                    geom,
                    &model.device,
                    16,
                    blocks,
                    prefix_caching,
                )?;
                Ok(CacheSource::Kvx {
                    pool,
                    gather_only: m.cache == CacheKind::KvcachexGather,
                })
            }
            #[cfg(not(feature = "kvcachex"))]
            {
                let _ = (model, max_batch, pool_blocks, prefix_caching);
                bail!("this build has no KVCacheX support; rebuild with `--features kvcachex`")
            }
        }
        kind => {
            if prefix_caching || pool_blocks.is_some() {
                bail!("--prefix-caching and --kvx-pool-blocks need --cache kvcachex");
            }
            let _ = max_batch;
            Ok(CacheSource::Native {
                kind,
                device: model.device.clone(),
            })
        }
    }
}

fn batch_cmd(a: BatchCmdArgs) -> Result<()> {
    use mininfer::batch::{Admission, BatchConfig, BatchEngine, BatchOptions, Request};
    let admission = match a.admission.as_str() {
        "shared" => Admission::Shared,
        "per-request" => Admission::PerRequest,
        other => bail!("--admission: expected shared or per-request, got '{other}'"),
    };
    let kv_dtype = a.m.kv_dtype();
    let schedule = mininfer::batch::Schedule::parse(&a.schedule)
        .with_context(|| format!("--schedule: bad value '{}'", a.schedule))?;
    let (model, tok) = load(&a.m)?;
    let text = std::fs::read_to_string(&a.prompts_file)
        .with_context(|| format!("reading {}", a.prompts_file.display()))?;
    let source = batch_source(
        &a.m,
        &model,
        a.max_batch,
        a.kvx_pool_blocks,
        a.prefix_caching,
    )?;
    if a.prefix_caching && !model.device.is_cpu() {
        eprintln!("note: on this backend a cached prefix can change the output slightly (exact reuse is CPU only)");
    }
    let cfg = BatchConfig {
        max_batch: a.max_batch,
        max_ctx: a.m.max_ctx,
        prefill_chunk: a.m.prefill_chunk,
        schedule,
    };
    let mut engine = BatchEngine::with_options(
        &model,
        cfg,
        source,
        BatchOptions {
            kv_dtype,
            admission,
        },
    )?;
    engine.set_drafter(a.guess.for_batch())?;
    // As `run` and `serve` do.
    let bos = add_bos_token(&model::read_gguf_header(&a.m.model)?);
    let bos = model.cfg.bos_token_id.filter(|_| bos);
    let mut n = 0;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let p = if a.raw {
            line.to_string()
        } else {
            tok.chat_prompt(line, None)?
        };
        let mut prompt = tok.encode(&p)?;
        if bos.is_some() && prompt.first() != bos.as_ref() {
            prompt.splice(0..0, bos);
        }
        engine.submit(Request {
            id: n,
            prompt,
            max_new: a.max_tokens,
            sampling: SamplingParams::default(),
            namespace: 0,
        })?;
        n += 1;
    }
    if n == 0 {
        bail!("{} contains no prompts", a.prompts_file.display());
    }
    let t0 = Instant::now();
    let stop = |t: u32| tok.is_stop(t);
    let mut results = engine.run(&stop)?;
    let wall = t0.elapsed().as_secs_f64();
    results.sort_by_key(|r| r.id);
    for r in &results {
        let v = serde_json::json!({ "id": r.id, "text": tok.decode(&r.tokens)?, "result": r });
        println!("{}", serde_json::to_string(&v)?);
    }
    let st = engine.stats();
    eprintln!(
        "{} requests, max batch {} (peak {}), {} decode steps, {:.1} decode tok/s aggregate, {:.2} s wall",
        n,
        a.max_batch,
        st.max_active,
        st.decode_forwards,
        (st.decode_rows + st.right_guesses) as f64 / (st.decode_ms / 1e3).max(1e-9),
        wall
    );
    Ok(())
}

/// Paired in-process cache comparison; see [`Scenario::CacheAb`].
fn bench_cache_ab(
    a: &BenchArgs,
    model: &LlamaModel,
    tok: &Tokenizer,
    model_sha: String,
) -> Result<()> {
    if !cfg!(feature = "kvcachex") {
        bail!("--scenario cache-ab compares KVCacheX arms; rebuild with `--features kvcachex`");
    }
    // Dense gathers exist for host storage only, so the gather arm runs on the CPU only.
    let mut arms = vec![CacheKind::Contiguous, CacheKind::Kvcachex];
    if model.device.is_cpu() {
        arms.push(CacheKind::KvcachexGather);
    }
    let mut cases = Vec::new();
    let mut raw = Vec::new();
    println!(
        "{:>6} {:<16} {:>9} {:>11} {:>11} {:>13} {:>14}",
        "prompt",
        "arm",
        "TTFT ms",
        "prefill t/s",
        "decode t/s",
        "decode (min-max)",
        "gathered MiB/tok"
    );
    let per_tok = |r: &GenStats, key: &str| -> f64 {
        r.cache_stats["adapter"][key].as_f64().unwrap_or(0.0) / r.generated_tokens.max(1) as f64
    };
    for &n in &a.prompt_tokens {
        if n + a.gen_tokens > a.m.max_ctx {
            bail!(
                "prompt {n} + gen {} exceeds --max-ctx {}",
                a.gen_tokens,
                a.m.max_ctx
            );
        }
        let mut per_arm: Vec<Vec<GenStats>> = vec![Vec::new(); arms.len()];
        for round in 0..a.warmup + a.runs {
            let prompt = synthetic_prompt(tok, n, &format!("Round {round}. "))?;
            for j in 0..arms.len() {
                let k = (j + round) % arms.len();
                let mut c = session_cfg(&a.m, false);
                c.cache = arms[k];
                c.kv_dtype = a.m.kv_dtype_for_arms(&arms);
                c.kvx_pool_contexts = 1;
                let mut session = Session::new(model, c)?;
                let mut sampler = Sampler::new(SamplingParams::default());
                let (_, st) = session.generate(
                    &prompt,
                    a.gen_tokens,
                    &mut sampler,
                    |_| Ok(true),
                    |_| false,
                )?;
                if round >= a.warmup {
                    raw.push(
                        serde_json::json!({"prompt_tokens": n, "round": round, "position": j,
                        "arm": arms[k], "stats": st}),
                    );
                    per_arm[k].push(st);
                }
            }
        }
        for (k, runs) in per_arm.into_iter().enumerate() {
            let gathered: Vec<f64> = runs
                .iter()
                .map(|r| {
                    r.cache_stats["adapter"]["gathered_bytes"]
                        .as_f64()
                        .unwrap_or(0.0)
                        / r.generated_tokens.max(1) as f64
                        / (1024.0 * 1024.0)
                })
                .collect();
            let attn_ms: Vec<f64> = runs
                .iter()
                .map(|r| per_tok(r, "paged_attention_ns") / 1e6)
                .collect();
            let gather_ms: Vec<f64> = runs.iter().map(|r| per_tok(r, "gather_ns") / 1e6).collect();
            let lookup_ms: Vec<f64> = runs
                .iter()
                .map(|r| per_tok(r, "slot_lookup_ns") / 1e6)
                .collect();
            let mut c = case("cache-ab", n, false, runs, 0.0, Vec::new());
            c.arm = format!("{:?}", arms[k]).to_lowercase();
            println!(
                "{:>6} {:<16} {:>9.1} {:>11.1} {:>11.2} {:>6.2}-{:<6.2} {:>14.2}  paged-attn {:.2} ms/tok (lookup {:.2}), gather {:.2} ms/tok",
                n,
                c.arm,
                c.ttft_ms.median,
                c.prefill_tok_s.median,
                c.decode_tok_s.median,
                c.decode_tok_s.min,
                c.decode_tok_s.max,
                summarize(&gathered).median,
                summarize(&attn_ms).median,
                summarize(&lookup_ms).median,
                summarize(&gather_ms).median
            );
            cases.push(c);
        }
    }
    write_report(
        a,
        model,
        model_sha,
        cases,
        serde_json::json!({ "raw": raw }),
    )
}

/// Paired decode comparison using the block-aligned prefix hit required by KVCacheX.
fn bench_cache_decode_ab(
    a: &BenchArgs,
    model: &LlamaModel,
    tok: &Tokenizer,
    model_sha: String,
) -> Result<()> {
    if !cfg!(feature = "kvcachex") {
        bail!("--scenario cache-decode-ab requires KVCacheX; rebuild with `--features kvcachex`");
    }
    let mut block_size = 0usize;
    let arms = [CacheKind::Contiguous, CacheKind::Kvcachex];
    let mut cases = Vec::new();
    let mut raw = Vec::new();
    let mut summaries = Vec::new();
    println!(
        "{:>6} {:<12} {:>12} {:>18} {:>16} {:>25}",
        "prompt", "arm", "decode tok/s", "tok/s (min-max)", "lat p50/p90 ms", "attn/lookup ns/tok"
    );
    for &n in &a.prompt_tokens {
        if n + a.gen_tokens > a.m.max_ctx {
            bail!(
                "prompt {n} + gen {} exceeds --max-ctx {}",
                a.gen_tokens,
                a.m.max_ctx
            );
        }
        let prompt = synthetic_prompt(tok, n, "Paired cache decode prompt. ")?;
        let mut sessions = Vec::new();
        for arm in arms {
            let mut cfg = session_cfg(&a.m, true);
            cfg.cache = arm;
            cfg.kv_dtype = a.m.kv_dtype_for_arms(&arms);
            cfg.kvx_pool_contexts = 1;
            sessions.push(Session::new(model, cfg)?);
        }
        block_size = sessions[1].cache().stats_json()["block_size"]
            .as_u64()
            .context("KVCacheX did not report its block size")? as usize;
        if n % block_size != 1 {
            let lower = n.saturating_sub(1) / block_size * block_size + 1;
            let upper = lower + block_size;
            bail!("prompt length {n} is invalid for cache-decode-ab: KVCacheX block size is {block_size}; nearest valid lengths are {lower} and {upper} (n % {block_size} must equal 1)");
        }
        // Seed both caches with the same full prompt. Later prefix hits retain n-1 tokens.
        for session in &mut sessions {
            session.generate(
                &prompt,
                a.gen_tokens,
                &mut Sampler::new(SamplingParams::default()),
                |_| Ok(true),
                |_| false,
            )?;
        }
        let mut first_output: [Option<Vec<u32>>; 2] = [None, None];
        let mut speeds: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        let mut arm_stats: [Vec<GenStats>; 2] = [Vec::new(), Vec::new()];
        let mut latencies: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        for round in 0..a.warmup + a.runs {
            let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
            for (position, arm_idx) in order.into_iter().enumerate() {
                let t0 = Instant::now();
                let counters_before = sessions[arm_idx].cache().stats_json();
                // One timestamp per generated token: step latencies are real per-token times
                // (the first one is the request start + the recomputed prompt token's step).
                let mut stamps = Vec::with_capacity(a.gen_tokens);
                let (out, st) = sessions[arm_idx].generate(
                    &prompt,
                    a.gen_tokens,
                    &mut Sampler::new(SamplingParams::default()),
                    |_| {
                        stamps.push(Instant::now());
                        Ok(true)
                    },
                    |_| false,
                )?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let counter_delta = |key: &str| -> f64 {
                    let before = counters_before["adapter"][key].as_f64().unwrap_or(0.0);
                    let after = st.cache_stats["adapter"][key].as_f64().unwrap_or(0.0);
                    (after - before).max(0.0)
                };
                if st.reused_tokens != n - 1 {
                    bail!(
                        "round {round}, arm {:?}: expected {} reused tokens, got {}",
                        arms[arm_idx],
                        n - 1,
                        st.reused_tokens
                    );
                }
                let same_arm = match &first_output[arm_idx] {
                    None => {
                        first_output[arm_idx] = Some(out.clone());
                        true
                    }
                    Some(first) => *first == out,
                };
                if !same_arm {
                    bail!("round {round}, arm {:?}: generated tokens differ from that arm's first round", arms[arm_idx]);
                }
                if round >= a.warmup {
                    // Forwards in a warm request: the recomputed last prompt token, then one per
                    // generated token except the last (it is sampled, never fed back): G in all.
                    let work_tokens = out.len() as f64;
                    let tok_s = work_tokens / (wall_ms / 1000.0);
                    speeds[arm_idx].push(tok_s);
                    arm_stats[arm_idx].push(st.clone());
                    let mut prev = t0;
                    for &t in &stamps {
                        latencies[arm_idx].push((t - prev).as_secs_f64() * 1000.0);
                        prev = t;
                    }
                    raw.push(serde_json::json!({"prompt_tokens": n, "round": round, "position": position,
                        "arm": arms[arm_idx], "measured": true, "reused_tokens": st.reused_tokens,
                        "decode_tok_s": tok_s, "decode_latency_ms_per_token": wall_ms / work_tokens,
                        "step_latencies_ms": stamps.iter().scan(t0, |p, &t| { let d = (t - *p).as_secs_f64() * 1000.0; *p = t; Some(d) }).collect::<Vec<f64>>(),
                        "adapter_counter_delta_ns": {"paged_attention_ns": counter_delta("paged_attention_ns"), "slot_lookup_ns": counter_delta("slot_lookup_ns")},
                        "generated_tokens": out, "same_output_as_first_round": same_arm, "stats": st}));
                } else {
                    raw.push(serde_json::json!({"prompt_tokens": n, "round": round, "position": position,
                        "arm": arms[arm_idx], "measured": false, "reused_tokens": st.reused_tokens,
                        "adapter_counter_delta_ns": {"paged_attention_ns": counter_delta("paged_attention_ns"), "slot_lookup_ns": counter_delta("slot_lookup_ns")},
                        "generated_tokens": out, "same_output_as_first_round": same_arm, "stats": st}));
                }
            }
        }
        let native_match = first_output[0] == first_output[1];
        println!("prompt {n}: paged tokens equal native: {native_match}");
        for i in 0..arms.len() {
            let speed = summarize(&speeds[i]);
            let latency = summarize(&latencies[i]);
            let arm = format!("{:?}", arms[i]).to_lowercase();
            let counter_per_token = |key: &str| -> f64 {
                let values: Vec<f64> = runs_for_arm(&raw, n, arms[i])
                    .iter()
                    .map(|r| {
                        r["adapter_counter_delta_ns"][key].as_f64().unwrap_or(0.0)
                            / a.gen_tokens.max(1) as f64
                    })
                    .collect();
                summarize(&values).median
            };
            let paged_attention_ns_per_token = counter_per_token("paged_attention_ns");
            let slot_lookup_ns_per_token = counter_per_token("slot_lookup_ns");
            println!(
                "{n:>6} {arm:<12} {:>12.2} {:>8.2}-{:>8.2} {:>7.3}/{:<7.3} {:>10.1}/{:<10.1}",
                speed.median,
                speed.min,
                speed.max,
                latency.median,
                latency.p90,
                paged_attention_ns_per_token,
                slot_lookup_ns_per_token
            );
            summaries.push(serde_json::json!({
                "prompt_tokens": n,
                "arm": arm,
                "decode_tok_s": speed,
                "decode_latency_ms_per_token": {"p50": latency.median, "p90": latency.p90, "pooled_tokens": latencies[i].len()},
                "adapter_counters_ns_per_token": {
                    "paged_attention_ns": paged_attention_ns_per_token,
                    "slot_lookup_ns": slot_lookup_ns_per_token,
                },
                "native_tokens_equal_paged": native_match,
            }));
            let mut c = case(
                "cache-decode-ab",
                n,
                true,
                arm_stats[i].clone(),
                0.0,
                first_output[i].clone().unwrap_or_default(),
            );
            c.arm = arm;
            cases.push(c);
        }
        for rec in raw.iter_mut().filter(|r| r["prompt_tokens"] == n) {
            rec["native_tokens_equal_paged"] = native_match.into();
        }
    }
    write_report(
        a,
        model,
        model_sha,
        cases,
        serde_json::json!({"raw": raw, "summaries": summaries, "block_size": block_size,
        "method": "one persistent session per arm; initial full prompt seeds prefix cache; each request must reuse n-1 prompt tokens"}),
    )
}

fn runs_for_arm(
    raw: &[serde_json::Value],
    prompt: usize,
    arm: CacheKind,
) -> Vec<serde_json::Value> {
    raw.iter()
        .filter(|r| {
            r["prompt_tokens"] == prompt
                && r["arm"] == serde_json::json!(arm)
                && r["measured"] == true
        })
        .cloned()
        .collect()
}

/// Multi-sequence throughput; see [`Scenario::Batch`].
fn bench_batch(
    a: &BenchArgs,
    model: &LlamaModel,
    tok: &Tokenizer,
    model_sha: String,
) -> Result<()> {
    use mininfer::batch::{BatchConfig, BatchEngine, Request};
    let n = *a
        .prompt_tokens
        .first()
        .context("--prompt-tokens is empty")?;
    if n + a.gen_tokens > a.m.max_ctx {
        bail!(
            "prompt {n} + gen {} exceeds --max-ctx {}",
            a.gen_tokens,
            a.m.max_ctx
        );
    }
    if a.batch_sizes.is_empty() || a.batch_sizes.contains(&0) || a.batch_requests == 0 {
        bail!("--batch-sizes must be non-zero values and --batch-requests > 0");
    }
    let mut raw = Vec::new();
    let mut per_size: Vec<Vec<(f64, f64, f64)>> = vec![Vec::new(); a.batch_sizes.len()];
    for round in 0..a.warmup + a.runs {
        let reqs: Vec<Request> = (0..a.batch_requests)
            .map(|i| -> Result<Request> {
                Ok(Request {
                    id: i,
                    prompt: synthetic_prompt(tok, n, &format!("Round {round}, request {i}. "))?,
                    max_new: a.gen_tokens,
                    sampling: SamplingParams::default(),
                    namespace: 0,
                })
            })
            .collect::<Result<_>>()?;
        for j in 0..a.batch_sizes.len() {
            let k = (j + round) % a.batch_sizes.len();
            let bsz = a.batch_sizes[k];
            let source = batch_source(&a.m, model, bsz, None, false)?;
            let cfg = BatchConfig {
                max_batch: bsz,
                max_ctx: a.m.max_ctx,
                prefill_chunk: a.m.prefill_chunk,
                schedule: mininfer::batch::Schedule::Serial,
            };
            let mut e = BatchEngine::new(model, cfg, source)?;
            for r in &reqs {
                e.submit(r.clone())?;
            }
            let t0 = Instant::now();
            let res = e.run(&|_| false)?;
            let wall = t0.elapsed().as_secs_f64();
            let st = e.stats();
            let decode_tok_s = st.decode_rows as f64 / (st.decode_ms / 1e3);
            let total_tok_s = res.iter().map(|r| r.tokens.len()).sum::<usize>() as f64 / wall;
            let mean_ttft = res.iter().map(|r| r.first_token_ms).sum::<f64>() / res.len() as f64;
            if round >= a.warmup {
                per_size[k].push((decode_tok_s, total_tok_s, mean_ttft));
                raw.push(serde_json::json!({"round": round, "position": j, "max_batch": bsz,
                    "wall_s": wall, "stats": st, "decode_tok_s": decode_tok_s,
                    "generated_tok_s": total_tok_s, "mean_first_token_ms": mean_ttft, "requests": res}));
            }
        }
    }
    println!(
        "{:>9} {:>18} {:>22} {:>20}",
        "max_batch", "decode tok/s (agg)", "generated tok/s (wall)", "mean first-token ms"
    );
    let mut summary = Vec::new();
    for (k, v) in per_size.iter().enumerate() {
        let d = summarize(&v.iter().map(|x| x.0).collect::<Vec<_>>());
        let t = summarize(&v.iter().map(|x| x.1).collect::<Vec<_>>());
        let f = summarize(&v.iter().map(|x| x.2).collect::<Vec<_>>());
        println!(
            "{:>9} {:>11.1} ({:.0}-{:.0}) {:>14.1} ({:.0}-{:.0}) {:>20.0}",
            a.batch_sizes[k], d.median, d.min, d.max, t.median, t.min, t.max, f.median
        );
        summary.push(
            serde_json::json!({"max_batch": a.batch_sizes[k], "decode_tok_s": d,
            "generated_tok_s": t, "mean_first_token_ms": f}),
        );
    }
    write_report(
        a,
        model,
        model_sha,
        Vec::new(),
        serde_json::json!({ "batch_summary": summary, "raw": raw, "prompt_tokens": n,
            "batch_requests": a.batch_requests }),
    )
}

fn quantile(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn bench_mixed_load(
    a: &BenchArgs,
    model: &LlamaModel,
    tok: &Tokenizer,
    model_sha: String,
) -> Result<()> {
    use mininfer::batch::{BatchConfig, BatchEngine, Request, Schedule};
    let (Some(&n_dec), Some(&n_arr)) = (a.prompt_tokens.first(), a.prompt_tokens.get(1)) else {
        bail!("--scenario mixed-load needs --prompt-tokens <decoder prompt>,<arrival prompt>");
    };
    let arr_gen = 16usize;
    if n_dec + a.gen_tokens > a.m.max_ctx || n_arr + arr_gen > a.m.max_ctx {
        bail!(
            "prompts + generated tokens exceed --max-ctx {}",
            a.m.max_ctx
        );
    }
    let schedules = a
        .schedules
        .iter()
        .map(|s| Schedule::parse(s).with_context(|| format!("--schedules: bad value '{s}'")))
        .collect::<Result<Vec<_>>>()?;
    let max_batch = a.decoders + a.arrivals;
    let mut raw = Vec::new();
    // Per schedule: (decoder gap p50, p99, max, arrival TTFT p50, max, generated tok/s,
    // prompt tokens served from the prefix cache).
    let mut per: Vec<Vec<[f64; 7]>> = vec![Vec::new(); schedules.len()];
    let mut tokens_by_schedule: Vec<Option<Vec<Vec<u32>>>> = vec![None; schedules.len()];
    let mut tokens_equal = true;
    for round in 0..a.warmup + a.runs {
        let mut reqs: Vec<(f64, Request)> = Vec::new();
        for i in 0..a.decoders {
            reqs.push((
                0.0,
                Request {
                    id: i,
                    prompt: synthetic_prompt(tok, n_dec, &format!("Decoder {i}. "))?,
                    max_new: a.gen_tokens,
                    sampling: SamplingParams::default(),
                    namespace: 0,
                },
            ));
        }
        let shared = synthetic_prompt(tok, n_arr, "Shared context. ")?;
        for j in 0..a.arrivals {
            let prompt = if a.shared_prefix {
                let mut p = shared[..n_arr.saturating_sub(32)].to_vec();
                let tail = synthetic_prompt(tok, 64, &format!("Question {j}. "))?;
                p.extend_from_slice(&tail[..n_arr - p.len()]);
                p
            } else {
                synthetic_prompt(tok, n_arr, &format!("Arrival {j}. "))?
            };
            reqs.push((
                a.arrival_gap_ms * (j + 1) as f64,
                Request {
                    id: a.decoders + j,
                    prompt,
                    max_new: arr_gen,
                    sampling: SamplingParams::default(),
                    namespace: 0,
                },
            ));
        }
        for jj in 0..schedules.len() {
            let k = (jj + round) % schedules.len();
            let sched = schedules[k];
            // --shared-prefix enables KVCacheX prefix caching (built-in caches have none).
            let source = batch_source(&a.m, model, max_batch, None, a.shared_prefix)?;
            let cfg = BatchConfig {
                max_batch,
                max_ctx: a.m.max_ctx,
                prefill_chunk: a.m.prefill_chunk,
                schedule: sched,
            };
            let mut e = BatchEngine::new(model, cfg, source)?;
            let t0 = Instant::now();
            let mut pending: std::collections::VecDeque<(f64, Request)> =
                reqs.iter().cloned().collect();
            let mut arrived_ms = vec![0f64; reqs.len()];
            let mut res = Vec::new();
            loop {
                let now = model::dur_ms(t0.elapsed());
                while pending.front().is_some_and(|(t, _)| *t <= now) {
                    let (_, r) = pending.pop_front().context("pending")?;
                    arrived_ms[r.id] = model::dur_ms(t0.elapsed());
                    e.submit(r)?;
                }
                if !e.step(&|_| false)? {
                    match pending.front() {
                        None => break,
                        Some((t, _)) => {
                            let wait = (t - model::dur_ms(t0.elapsed())).max(0.0);
                            std::thread::sleep(std::time::Duration::from_secs_f64(wait / 1e3));
                        }
                    }
                }
                res.extend(e.take_finished());
            }
            let wall = t0.elapsed().as_secs_f64();
            // The engine clock starts at BatchEngine::new, microseconds before t0 (ignored).
            res.sort_by_key(|r| r.id);
            let mut gaps = Vec::new();
            for r in res.iter().filter(|r| r.id < a.decoders) {
                gaps.extend(r.token_ms.windows(2).map(|w| w[1] - w[0]));
            }
            let ttft: Vec<f64> = res
                .iter()
                .filter(|r| r.id >= a.decoders)
                .map(|r| r.first_token_ms - arrived_ms[r.id])
                .collect();
            let generated = res.iter().map(|r| r.tokens.len()).sum::<usize>() as f64 / wall;
            let reused: usize = res.iter().map(|r| r.reused_tokens).sum();
            let toks: Vec<Vec<u32>> = res.iter().map(|r| r.tokens.clone()).collect();
            if round >= a.warmup {
                match &tokens_by_schedule[0] {
                    Some(t0k) if *t0k != toks => tokens_equal = false,
                    None => tokens_by_schedule[0] = Some(toks.clone()),
                    _ => {}
                }
                tokens_by_schedule[k] = Some(toks);
                per[k].push([
                    quantile(&gaps, 0.5),
                    quantile(&gaps, 0.99),
                    quantile(&gaps, 1.0),
                    quantile(&ttft, 0.5),
                    quantile(&ttft, 1.0),
                    generated,
                    reused as f64,
                ]);
                raw.push(
                    serde_json::json!({"round": round, "position": jj, "schedule": sched.label(),
                    "wall_s": wall, "stats": e.stats(), "arrived_ms": arrived_ms,
                    "decoder_gap_ms": gaps, "arrival_ttft_ms": ttft, "generated_tok_s": generated,
                    "reused_prompt_tokens": reused,
                    "requests": res}),
                );
            }
        }
    }
    println!(
        "{:>14} {:>24} {:>24} {:>24} {:>22} {:>8}",
        "schedule",
        "decoder gap p50 ms",
        "decoder gap p99 ms",
        "arrival TTFT p50 ms",
        "generated tok/s",
        "reused"
    );
    let mut summary = Vec::new();
    for (k, v) in per.iter().enumerate() {
        let col = |i: usize| summarize(&v.iter().map(|x| x[i]).collect::<Vec<_>>());
        let (g50, g99, gmax, t50, tmax, gen) = (col(0), col(1), col(2), col(3), col(4), col(5));
        let reused = col(6);
        println!(
            "{:>14} {:>8.1} ({:.1}-{:.1}) {:>10.1} ({:.1}-{:.1}) {:>10.0} ({:.0}-{:.0}) {:>8.1} ({:.1}-{:.1}) {:>8.0}",
            schedules[k].label(),
            g50.median, g50.min, g50.max, g99.median, g99.min, g99.max, t50.median, t50.min, t50.max,
            gen.median, gen.min, gen.max, reused.median
        );
        summary.push(
            serde_json::json!({"schedule": schedules[k].label(), "decoder_gap_p50_ms": g50,
            "decoder_gap_p99_ms": g99, "decoder_gap_max_ms": gmax, "arrival_ttft_p50_ms": t50,
            "arrival_ttft_max_ms": tmax, "generated_tok_s": gen, "reused_prompt_tokens": reused}),
        );
    }
    println!("greedy tokens identical across schedules and rounds: {tokens_equal}");
    write_report(
        a,
        model,
        model_sha,
        Vec::new(),
        serde_json::json!({ "mixed_load_summary": summary, "tokens_equal": tokens_equal, "raw": raw,
            "decoder_prompt": n_dec, "arrival_prompt": n_arr, "decoders": a.decoders,
            "arrivals": a.arrivals, "arrival_gap_ms": a.arrival_gap_ms, "arrival_gen": arr_gen,
            "shared_prefix": a.shared_prefix }),
    )
}

/// One request of a `--scenario replay` workload file.
#[derive(serde::Deserialize)]
struct ReplayRequest {
    id: String,
    tokens: Vec<u32>,
    gen: usize,
}

#[derive(serde::Deserialize)]
struct ReplayWorkload {
    name: String,
    requests: Vec<ReplayRequest>,
}

/// `--scenario replay`; see [`Scenario::Replay`].
fn bench_replay(a: &BenchArgs, model: &LlamaModel, model_sha: String) -> Result<()> {
    let path = a
        .workload
        .as_ref()
        .context("--scenario replay needs --workload FILE")?;
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let workload_sha = sha256_file(path)?;
    let w: ReplayWorkload = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing workload {}", path.display()))?;
    if w.requests.len() <= a.warmup {
        bail!(
            "workload {} has {} requests; --warmup {} leaves none to measure",
            w.name,
            w.requests.len(),
            a.warmup
        );
    }
    let vocab = model.cfg.vocab_size;
    for r in &w.requests {
        if r.tokens.is_empty() || r.gen == 0 {
            bail!("request {}: empty prompt or gen = 0", r.id);
        }
        if let Some(t) = r.tokens.iter().find(|&&t| t as usize >= vocab) {
            bail!(
                "request {}: token id {t} is outside the vocabulary ({vocab})",
                r.id
            );
        }
        if r.tokens.len() + r.gen > a.m.max_ctx {
            bail!(
                "request {}: {} prompt + {} generated tokens exceed --max-ctx {}",
                r.id,
                r.tokens.len(),
                r.gen,
                a.m.max_ctx
            );
        }
    }
    if a.arms.is_empty() {
        bail!("--arms is empty");
    }
    let mut cfgs: Vec<(String, SessionConfig)> = Vec::new();
    for arm in &a.arms {
        let mut c = session_cfg(&a.m, true);
        match arm.as_str() {
            "no-reuse" => {
                c.cache = CacheKind::Contiguous;
                c.reuse_prefix = false;
            }
            "lcp" => c.cache = CacheKind::Contiguous,
            "kvcachex" => {
                if !cfg!(feature = "kvcachex") {
                    bail!("the kvcachex arm needs a build with `--features kvcachex`");
                }
                c.cache = CacheKind::Kvcachex;
            }
            other => bail!("unknown --arms value {other}: expected no-reuse, lcp or kvcachex"),
        }
        cfgs.push((arm.clone(), c));
    }
    let mut sessions: Vec<Session> = cfgs
        .iter()
        .map(|(_, c)| Session::new(model, *c))
        .collect::<std::result::Result<_, _>>()?;
    // Prime each arm (kernel compilation, allocator) on a short prompt that is not part of the
    // workload: 8 tokens, below any KVCacheX block, so no block of it stays cached.
    let prime: Vec<u32> = (100..108).collect();
    for s in &mut sessions {
        s.generate(
            &prime,
            2,
            &mut Sampler::new(SamplingParams::default()),
            |_| Ok(true),
            |_| false,
        )?;
        s.reset()?;
    }
    let n_arms = sessions.len();
    let mut records: Vec<Vec<serde_json::Value>> = vec![Vec::new(); n_arms];
    let mut ttft: Vec<Vec<f64>> = vec![Vec::new(); n_arms];
    let mut sums = vec![(0usize, 0usize, 0.0f64, 0usize); n_arms];
    let mut equal_to_first = vec![0usize; n_arms];
    for (i, r) in w.requests.iter().enumerate() {
        let mut outs: Vec<Option<Vec<u32>>> = vec![None; n_arms];
        for j in 0..n_arms {
            let k = (i + j) % n_arms;
            if !cfgs[k].1.reuse_prefix {
                sessions[k].reset()?;
            }
            let t0 = Instant::now();
            let (out, st) = sessions[k].generate(
                &r.tokens,
                r.gen,
                &mut Sampler::new(SamplingParams::default()),
                |_| Ok(true),
                |_| false,
            )?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if i >= a.warmup {
                ttft[k].push(st.ttft_ms);
                let s = &mut sums[k];
                s.0 += st.prefilled_tokens;
                s.1 += st.reused_tokens;
                s.2 += st.ttft_ms;
                s.3 = s.3.max(st.kv_allocated_bytes);
                records[k].push(serde_json::json!({
                    "id": r.id, "prompt_tokens": st.prompt_tokens, "reused_tokens": st.reused_tokens,
                    "prefilled_tokens": st.prefilled_tokens, "ttft_ms": st.ttft_ms,
                    "prefill_ms": st.prefill_ms, "decode_tok_s": st.decode_tok_s, "wall_ms": wall_ms,
                    "kv_allocated_bytes": st.kv_allocated_bytes, "kv_used_bytes": st.kv_used_bytes,
                }));
            }
            outs[k] = Some(out);
        }
        if i >= a.warmup {
            for k in 0..n_arms {
                if outs[k] == outs[0] {
                    equal_to_first[k] += 1;
                }
            }
        }
    }
    let measured = w.requests.len() - a.warmup;
    println!(
        "workload {} ({} requests, {} measured)",
        w.name,
        w.requests.len(),
        measured
    );
    println!(
        "{:<10} {:>11} {:>11} {:>11} {:>10} {:>10} {:>10} {:>9}",
        "arm", "recomputed", "reused", "TTFT sum", "TTFT p50", "TTFT p90", "KV MiB", "same out"
    );
    let mut arms_json = Vec::new();
    for k in 0..n_arms {
        let sm = summarize(&ttft[k]);
        let (pre, reu, tsum, kv) = sums[k];
        println!(
            "{:<10} {:>11} {:>11} {:>9.1}ms {:>8.1}ms {:>8.1}ms {:>10.0} {:>5}/{}",
            cfgs[k].0,
            pre,
            reu,
            tsum,
            sm.median,
            sm.p90,
            kv as f64 / (1u64 << 20) as f64,
            equal_to_first[k],
            measured
        );
        arms_json.push(serde_json::json!({
            "arm": cfgs[k].0, "session": cfgs[k].1, "recomputed_tokens": pre, "reused_tokens": reu,
            "ttft_ms_sum": tsum, "ttft_ms": sm, "kv_allocated_bytes_max": kv,
            "outputs_equal_to_first_arm": equal_to_first[k], "requests": records[k],
        }));
    }
    write_report(
        a,
        model,
        model_sha,
        Vec::new(),
        serde_json::json!({
            "workload": { "name": w.name, "file": path.file_name().map(|f| f.to_string_lossy().to_string()),
                "sha256": workload_sha, "requests": w.requests.len(), "measured": measured },
            "cuda_modes": cuda_modes(&a.m),
            "arms": arms_json,
        }),
    )
}

/// `--scenario concurrent`; see [`Scenario::Concurrent`].
fn bench_concurrent(a: &BenchArgs, model: &LlamaModel, model_sha: String) -> Result<()> {
    use mininfer::batch::{
        Admission, BatchConfig, BatchEngine, BatchOptions, CacheSource, Request,
    };
    let path = a
        .workload
        .as_ref()
        .context("--scenario concurrent needs --workload FILE")?;
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let workload_sha = sha256_file(path)?;
    let w: ReplayWorkload = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing workload {}", path.display()))?;
    if w.requests.is_empty() || a.arms.is_empty() || a.runs == 0 {
        bail!("--scenario concurrent needs requests, --arms and --runs > 0");
    }
    let vocab = model.cfg.vocab_size;
    for r in &w.requests {
        if r.tokens.is_empty() || r.gen == 0 {
            bail!("request {}: empty prompt or gen = 0", r.id);
        }
        if let Some(t) = r.tokens.iter().find(|&&t| t as usize >= vocab) {
            bail!(
                "request {}: token id {t} is outside the vocabulary ({vocab})",
                r.id
            );
        }
        if r.tokens.len() + r.gen > a.m.max_ctx {
            bail!(
                "request {}: {} prompt + {} generated tokens exceed --max-ctx {}",
                r.id,
                r.tokens.len(),
                r.gen,
                a.m.max_ctx
            );
        }
    }
    let kv_dtype = a.m.kv_dtype.map(DType::from).unwrap_or(DType::F16);
    let int8 = kv_dtype == mininfer::kv_cache::KV_INT8;
    if !matches!(kv_dtype, DType::F16 | DType::F32) && !int8 {
        bail!("--scenario concurrent: KV dtype f16, f32 or int8 (int8: KVCacheX arms)");
    }
    if int8 && a.arms.iter().any(|x| x == "contiguous") {
        bail!("--scenario concurrent: int8 KV has no native batch cache; drop the contiguous arm");
    }
    if a.kv_budget_mib == 0 {
        bail!("--scenario concurrent needs --kv-budget-mib");
    }
    let budget = a.kv_budget_mib << 20;
    let cap = a.batch_sizes.first().copied().unwrap_or(0);
    if cap == 0 {
        bail!("--batch-sizes[0] (the concurrency cap) must be > 0");
    }
    let geom = model.kv_geometry(a.m.max_ctx, kv_dtype);
    let per_pos = geom.bytes_per_position();
    const BLOCK: usize = 16;
    let pool_blocks = budget / (BLOCK * per_pos);
    let native_slots = budget / (a.m.max_ctx * per_pos);
    for arm in &a.arms {
        match arm.as_str() {
            "kvcachex" | "kvcachex-noshare" | "kvcachex-batch" | "kvcachex-noshare-batch"
                if !cfg!(feature = "kvcachex") =>
            {
                bail!("arm {arm} needs a build with `--features kvcachex`")
            }
            "kvcachex-batch" | "kvcachex-noshare-batch" if !cfg!(feature = "kvcachex-cuda") => {
                bail!("arm {arm} (batched paged decode) needs `--features kvcachex-cuda`")
            }
            "kvcachex"
            | "kvcachex-noshare"
            | "kvcachex-batch"
            | "kvcachex-noshare-batch"
            | "contiguous" => {}
            other => bail!(
                "unknown --arms value {other}: expected kvcachex, kvcachex-noshare, \
                 kvcachex-batch, kvcachex-noshare-batch or contiguous"
            ),
        }
    }
    if a.arms.iter().any(|x| x == "contiguous") && native_slots == 0 {
        bail!(
            "--kv-budget-mib {} holds no {}-position native cache ({} bytes each)",
            a.kv_budget_mib,
            a.m.max_ctx,
            a.m.max_ctx * per_pos
        );
    }
    let reqs: Vec<Request> = w
        .requests
        .iter()
        .enumerate()
        .map(|(i, r)| Request {
            id: i,
            prompt: r.tokens.clone(),
            max_new: r.gen,
            sampling: SamplingParams::default(),
            namespace: 0,
        })
        .collect();
    let n_arms = a.arms.len();
    let mut raw = Vec::new();
    let mut per_arm: Vec<Vec<serde_json::Value>> = vec![Vec::new(); n_arms];
    let mut equal = vec![0usize; n_arms];
    for round in 0..a.warmup + a.runs {
        let mut round_outs: Vec<Option<Vec<Vec<u32>>>> = vec![None; n_arms];
        for j in 0..n_arms {
            let k = (j + round) % n_arms;
            let arm = a.arms[k].as_str();
            #[cfg(feature = "kvcachex")]
            let mut pool_handle: Option<mininfer::kvx_adapter::KvxPool> = None;
            let (source, max_batch, kv_bytes) = match arm {
                "contiguous" => (
                    CacheSource::Native {
                        kind: CacheKind::Contiguous,
                        device: model.device.clone(),
                    },
                    cap.min(native_slots),
                    0usize,
                ),
                _ => {
                    #[cfg(feature = "kvcachex")]
                    {
                        let pool = mininfer::kvx_adapter::KvxPool::new(
                            geom,
                            &model.device,
                            BLOCK,
                            pool_blocks,
                            arm == "kvcachex" || arm == "kvcachex-batch",
                        )?;
                        // `*-batch` arms: batched paged decode (Phase IV); the plain arms keep
                        // the per-sequence path whatever MININFER_KVX_BATCH says, so one process
                        // runs a paired A/B.
                        pool.set_batched(arm.ends_with("-batch"));
                        pool_handle = Some(pool.clone());
                        (
                            CacheSource::Kvx {
                                pool,
                                gather_only: false,
                            },
                            cap,
                            pool_blocks * BLOCK * per_pos,
                        )
                    }
                    #[cfg(not(feature = "kvcachex"))]
                    unreachable!("checked above")
                }
            };
            let cfg = BatchConfig {
                max_batch,
                max_ctx: a.m.max_ctx,
                prefill_chunk: a.m.prefill_chunk,
                schedule: mininfer::batch::Schedule::Serial,
            };
            let opts = BatchOptions {
                kv_dtype,
                admission: Admission::Shared,
            };
            let mut e = BatchEngine::with_options(model, cfg, source, opts)?;
            for r in &reqs {
                e.submit(r.clone())?;
            }
            let t0 = Instant::now();
            let mut res = e.run(&|_| false)?;
            let wall_s = t0.elapsed().as_secs_f64();
            res.sort_by_key(|r| r.id);
            let st = e.stats();
            let outs: Vec<Vec<u32>> = res.iter().map(|r| r.tokens.clone()).collect();
            #[cfg(feature = "kvcachex")]
            let kvx_launch = pool_handle
                .as_ref()
                .map(|p| p.launch_counters())
                .unwrap_or(serde_json::Value::Null);
            #[cfg(not(feature = "kvcachex"))]
            let kvx_launch = serde_json::Value::Null;
            let gen: usize = outs.iter().map(Vec::len).sum();
            let ttft: Vec<f64> = res.iter().map(|r| r.first_token_ms).collect();
            let fin: Vec<f64> = res.iter().map(|r| r.finished_ms).collect();
            let reused: usize = res.iter().map(|r| r.reused_tokens).sum();
            let kv_bytes = if arm == "contiguous" {
                st.max_active * a.m.max_ctx * per_pos
            } else {
                kv_bytes
            };
            round_outs[k] = Some(outs);
            if round >= a.warmup {
                let row = serde_json::json!({
                    "round": round, "position": j, "arm": arm, "max_batch": max_batch, "wall_s": wall_s,
                    "makespan_ms": fin.iter().cloned().fold(0.0, f64::max),
                    "generated_tokens": gen, "generated_tok_s": gen as f64 / wall_s,
                    "ttft_ms": summarize(&ttft), "ttft_p95_ms": quantile(&ttft, 0.95),
                    "completion_ms": summarize(&fin), "reused_tokens": reused,
                    "kv_bytes": kv_bytes, "stats": st, "kv_dtype": format!("{kv_dtype:?}"),
                    "kvx_launch": kvx_launch,
                    "requests": res.iter().map(|r| serde_json::json!({
                        "id": w.requests[r.id].id, "prompt_tokens": r.prompt_tokens,
                        "reused_tokens": r.reused_tokens, "admitted_ms": r.admitted_ms,
                        "first_token_ms": r.first_token_ms, "finished_ms": r.finished_ms,
                        "generated": r.tokens.len(), "stop": r.stop, "tokens": r.tokens,
                    })).collect::<Vec<_>>(),
                });
                per_arm[k].push(row.clone());
                raw.push(row);
            }
        }
        if round >= a.warmup {
            for k in 0..n_arms {
                if round_outs[k] == round_outs[0] {
                    equal[k] += 1;
                }
            }
        }
    }
    println!(
        "workload {} ({} requests, budget {} MiB = {} blocks of {BLOCK} / {} native slots of {})",
        w.name,
        w.requests.len(),
        a.kv_budget_mib,
        pool_blocks,
        native_slots,
        a.m.max_ctx
    );
    println!(
        "{:<17} {:>9} {:>12} {:>11} {:>11} {:>11} {:>10} {:>9}",
        "arm", "peak act", "makespan ms", "gen tok/s", "TTFT p50", "TTFT p95", "reused", "same out"
    );
    let mut arms_json = Vec::new();
    for k in 0..n_arms {
        let f = |key: &str| -> Vec<f64> {
            per_arm[k]
                .iter()
                .map(|r| r[key].as_f64().unwrap_or(f64::NAN))
                .collect()
        };
        let mk = summarize(&f("makespan_ms"));
        let tps = summarize(&f("generated_tok_s"));
        let p50 = summarize(
            &per_arm[k]
                .iter()
                .map(|r| r["ttft_ms"]["median"].as_f64().unwrap_or(f64::NAN))
                .collect::<Vec<_>>(),
        );
        let p95 = summarize(&f("ttft_p95_ms"));
        let act = per_arm[k]
            .iter()
            .map(|r| r["stats"]["max_active"].as_u64().unwrap_or(0))
            .max()
            .unwrap_or(0);
        let reu = per_arm[k]
            .first()
            .map_or(0, |r| r["reused_tokens"].as_u64().unwrap_or(0));
        println!(
            "{:<17} {:>9} {:>12.0} {:>11.1} {:>11.0} {:>11.0} {:>10} {:>6}/{}",
            a.arms[k], act, mk.median, tps.median, p50.median, p95.median, reu, equal[k], a.runs
        );
        arms_json.push(serde_json::json!({
            "arm": a.arms[k], "peak_active": act, "makespan_ms": mk, "generated_tok_s": tps,
            "ttft_p50_ms": p50, "ttft_p95_ms": p95, "outputs_equal_to_first_arm": equal[k],
        }));
    }
    write_report(
        a,
        model,
        model_sha,
        Vec::new(),
        serde_json::json!({
            "workload": { "name": w.name, "file": path.file_name().map(|f| f.to_string_lossy().to_string()),
                "sha256": workload_sha, "requests": w.requests.len() },
            "kv_dtype": format!("{kv_dtype:?}"), "kv_budget_mib": a.kv_budget_mib,
            "bytes_per_position": per_pos, "pool_blocks": pool_blocks, "block_size": BLOCK,
            "native_slots": native_slots, "concurrency_cap": cap,
            "cuda_modes": cuda_modes(&a.m),
            "method": "all requests submitted at t=0; serial prefill admission, batched decode; times from submission; arm order rotated per round",
            "arms": arms_json, "raw": raw,
        }),
    )
}

/// Writes the common report envelope plus `extra` to `--out`.
fn write_report(
    a: &BenchArgs,
    model: &LlamaModel,
    model_sha: String,
    cases: Vec<CaseResult>,
    extra: serde_json::Value,
) -> Result<()> {
    let report = serde_json::json!({
        "label": a.label,
        "timestamp_unix": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs(),
        "host": HostInfo::collect(),
        "build": { "features": enabled_features(), "kvcachex_rev": KVCACHEX_REV },
        "model": {
            "path": a.m.model.file_name().map(|s| s.to_string_lossy().to_string()),
            "sha256": model_sha, "name": model.cfg.model_name, "config": model.cfg, "load": model.report,
        },
        "settings": {
            "backend": a.m.backend, "scenario": a.scenario, "cache": a.m.cache, "max_ctx": a.m.max_ctx,
            "prompt_tokens": a.prompt_tokens, "gen_tokens": a.gen_tokens, "runs": a.runs, "warmup": a.warmup,
            "prefill_chunk": a.m.prefill_chunk, "sampling": SamplingParams::default(), "eos_ignored": true,
            "decode_attention": model.decode_attention(), "prefill_attention": model.prefill_attention(),
        },
        "peak_rss_bytes": memory::peak_rss().unwrap_or(0),
        "cases": cases,
        "extra": extra,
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

/// KVCacheX commit this build pins (kept in sync with Cargo.toml by a unit test).
const KVCACHEX_REV: &str = "16aed112f050ca273f9d10af3ed2c0ebccc542e1";

fn enabled_features() -> Vec<&'static str> {
    let mut f = Vec::new();
    if cfg!(feature = "metal") {
        f.push("metal");
    }
    if cfg!(feature = "cuda") {
        f.push("cuda");
    }
    if cfg!(feature = "kvcachex") {
        f.push("kvcachex");
    }
    if cfg!(feature = "kvcachex-cuda") {
        f.push("kvcachex-cuda");
    }
    f
}

#[cfg(test)]
mod rev_tests {
    #[test]
    fn kvcachex_rev_matches_cargo_toml() {
        let toml = include_str!("../Cargo.toml");
        let n = toml.matches(super::KVCACHEX_REV).count();
        assert_eq!(
            n, 2,
            "Cargo.toml must pin kvcachex and kvx-paged-attention to KVCACHEX_REV"
        );
    }
}
