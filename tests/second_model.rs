//! Second validated model: Llama-3.2-1B-Instruct Q8_0 (GQA 32/8, tied embeddings, rope theta
//! 500000, llama3-style `rope_freqs.weight`, 128k BPE vocabulary). Opt-in (`#[ignore]`):
//!
//!     scripts/fetch_model.sh llama32
//!     cargo test --release --test second_model -- --ignored --test-threads 1
//!
//! Every test name starts with `llama32_`, so a run of the other ignored (SmolLM2) tests can
//! exclude them with `-- --ignored --skip llama32_` (what CI does: it downloads only SmolLM2).
//! `MININFER_MODEL2` / `MININFER_TOKENIZER2` override the paths. Missing files fail the tests.
//! The bounds are the quantized-mode ones from tests/model_correctness.rs; they also hold, far
//! more tightly, with `CANDLE_DEQUANTIZE_ALL=1` (~5 GB of f32 weights; slow on an 8 GB machine). Candle's
//! `quantized_llama` is NOT a valid reference for this model (it ignores `rope_freqs.weight`);
//! the cross-implementation check is perplexity agreement with llama.cpp
//! (scripts/eval_perplexity.sh, docs/model-support.md).

use std::path::PathBuf;
use std::sync::OnceLock;

use candle_core::{DType, Device, Tensor};
use mininfer::generate::{Session, SessionConfig, StopReason};
use mininfer::kv_cache::{build_cache, CacheKind};
use mininfer::model::{LlamaModel, Logits};
use mininfer::sampling::{argmax, Sampler, SamplingParams};
use mininfer::tokenizer::Tokenizer;

const TOL: f32 = 3.0;

fn fixture() -> &'static (LlamaModel, Tokenizer) {
    static F: OnceLock<(LlamaModel, Tokenizer)> = OnceLock::new();
    F.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let m = std::env::var_os("MININFER_MODEL2")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("models").join("Llama-3.2-1B-Instruct-Q8_0.gguf"));
        let t = std::env::var_os("MININFER_TOKENIZER2")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("models").join("llama-3.2-tokenizer.json"));
        assert!(
            m.exists() && t.exists(),
            "{} / {} not found: run scripts/fetch_model.sh llama32",
            m.display(),
            t.display()
        );
        let model = LlamaModel::load(&m, &Device::Cpu).unwrap();
        // Tokenizer::load fails unless all 128256 GGUF vocabulary entries map to the same ids.
        let tok =
            Tokenizer::load(&t, &mininfer::model::read_gguf_header(&m).unwrap().metadata).unwrap();
        (model, tok)
    })
}

fn ids(tok: &Tokenizer, text: &str) -> Vec<u32> {
    let mut v = vec![128000]; // BOS, as llama.cpp adds for this vocabulary
    v.extend(tok.encode(text).unwrap());
    v
}

fn max_abs(a: &Tensor, b: &Tensor) -> f32 {
    (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
}

fn cfg(max_ctx: usize, chunk: usize, kv: DType) -> SessionConfig {
    SessionConfig {
        max_ctx,
        cache: CacheKind::Contiguous,
        kv_dtype: kv,
        prefill_chunk: chunk,
        reuse_prefix: false,
        kvx_pool_contexts: 2,
    }
}

const TEXT: &str = "Memory hierarchies exist because fast storage is small and expensive. \
    Caches keep recently used data close to the core, so later accesses avoid main memory. \
    A key-value cache in a transformer plays the same role for attention.";

#[test]
#[ignore = "needs models/Llama-3.2-1B-Instruct-Q8_0.gguf (scripts/fetch_model.sh llama32)"]
fn llama32_config_and_tokenizer() {
    let (m, tok) = fixture();
    let c = &m.cfg;
    assert_eq!(
        (c.n_layer, c.n_head, c.n_kv_head, c.head_dim),
        (16, 32, 8, 64)
    );
    assert_eq!(c.rope_theta, 500_000.0);
    assert!(m.report.tied_embeddings);
    let t = "Hello, world! Ünïcödé and code: fn main() {}";
    assert_eq!(tok.decode(&tok.encode(t).unwrap()).unwrap(), t);
    assert!(tok.is_stop(128009), "<|eot_id|> is the GGUF eos");
}

#[test]
#[ignore = "needs models/Llama-3.2-1B-Instruct-Q8_0.gguf (scripts/fetch_model.sh llama32)"]
fn llama32_incremental_decode_matches_uncached() {
    let (m, tok) = fixture();
    let ids = ids(tok, TEXT);
    let reference = m.forward_uncached(&ids).unwrap();
    let mut cache = build_cache(
        CacheKind::Contiguous,
        m.kv_geometry(256, DType::F32),
        &Device::Cpu,
    )
    .unwrap();
    let split = ids.len() - 10;
    m.forward(&ids[..split], cache.as_mut(), Logits::Last)
        .unwrap();
    let (mut worst, mut agree, mut near_ties) = (0f32, 0, 0);
    for (i, &t) in ids[split..].iter().enumerate() {
        let l = m
            .forward(&[t], cache.as_mut(), Logits::Last)
            .unwrap()
            .unwrap();
        let r = reference.get(split + i).unwrap();
        worst = worst.max(max_abs(&l, &r));
        let (lv, rv): (Vec<f32>, Vec<f32>) = (l.to_vec1().unwrap(), r.to_vec1().unwrap());
        if argmax(&lv) == argmax(&rv) {
            agree += 1;
        } else {
            let mut s = rv.clone();
            s.sort_by(|a, b| b.total_cmp(a));
            near_ties += usize::from(s[0] - s[1] < TOL);
        }
    }
    eprintln!("llama3.2 incremental vs uncached: max |dlogit| {worst:.3}, argmax agree {agree}/10");
    assert!(worst < TOL, "{worst}");
    assert_eq!(agree + near_ties, 10);
}

#[test]
#[ignore = "needs models/Llama-3.2-1B-Instruct-Q8_0.gguf (scripts/fetch_model.sh llama32)"]
fn llama32_chunked_prefill_and_f16_kv() {
    let (m, tok) = fixture();
    let ids = ids(tok, TEXT);
    let run = |chunk: usize, kv: DType| {
        let mut c =
            build_cache(CacheKind::Contiguous, m.kv_geometry(256, kv), &Device::Cpu).unwrap();
        let mut last = None;
        for p in ids.chunks(chunk) {
            last = m.forward(p, c.as_mut(), Logits::Last).unwrap();
        }
        last.unwrap()
    };
    let a = run(512, DType::F32);
    let d_chunk = max_abs(&a, &run(7, DType::F32));
    let d_f16 = max_abs(&a, &run(512, DType::F16));
    eprintln!("llama3.2 chunked(7) {d_chunk:.3}, f16 KV {d_f16:.3}");
    assert!(d_chunk < TOL && d_f16 < TOL, "{d_chunk} {d_f16}");
}

#[test]
#[ignore = "needs models/Llama-3.2-1B-Instruct-Q8_0.gguf (scripts/fetch_model.sh llama32)"]
fn llama32_greedy_completion_is_sensible_and_respects_eos() {
    let (m, tok) = fixture();
    let p = ids(tok, "The capital of France is");
    let mut s = Session::new(m, cfg(128, 512, DType::F16)).unwrap();
    let mut sampler = Sampler::new(SamplingParams::default());
    let (out, st) = s
        .generate(&p, 12, &mut sampler, |_| Ok(true), |t| tok.is_stop(t))
        .unwrap();
    let text = tok.decode(&out).unwrap();
    eprintln!("completion: {text:?}");
    assert!(text.trim_start().starts_with("Paris"), "{text}");
    assert!(matches!(st.stop, StopReason::MaxTokens | StopReason::Eos));
}
