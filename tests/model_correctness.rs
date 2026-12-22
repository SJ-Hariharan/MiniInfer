//! Model-level correctness tests against the real checkpoint.
//!
//! Needs `MININFER_MODEL` (GGUF) and optionally `MININFER_TOKENIZER`; defaults to
//! `models/smollm2-360m-instruct-q8_0.gguf` and `models/tokenizer.json`. Every test is
//! `#[ignore]`d so a fresh clone reports them as ignored, not passed; run them with
//! `cargo test --release -- --ignored`, which fails if the files are missing.
//! Model-independent coverage of the same properties is in `tests/fixture_model.rs`.

mod common;

use std::path::PathBuf;
use std::sync::OnceLock;

use candle_core::{DType, Device, Tensor};
use mininfer::generate::{Session, SessionConfig, StopReason};
use mininfer::kv_cache::{build_cache, CacheKind};
use mininfer::model::{LlamaModel, Logits};
use mininfer::sampling::{argmax, Sampler, SamplingParams};
use mininfer::tokenizer::Tokenizer;

fn paths() -> (PathBuf, PathBuf) {
    common::model_paths()
}

struct Fixture {
    model: LlamaModel,
    tok: Tokenizer,
    path: PathBuf,
}

fn fixture() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let (m, t) = paths();
        let model = LlamaModel::load(&m, &Device::Cpu).expect("load model");
        let ct = mininfer::model::read_gguf_header(&m).unwrap();
        let tok = Tokenizer::load(&t, &ct.metadata).expect("load tokenizer");
        Fixture {
            model,
            tok,
            path: m,
        }
    })
}

fn cfg(max_ctx: usize, cache: CacheKind, chunk: usize) -> SessionConfig {
    SessionConfig {
        max_ctx,
        cache,
        kv_dtype: DType::F32,
        prefill_chunk: chunk,
        reuse_prefix: false,
        kvx_pool_contexts: 2,
    }
}

/// Weights dequantized to f32 (`CANDLE_DEQUANTIZE_ALL=1`): every matmul is plain f32, so
/// different evaluation orders must agree to ~1e-4. With Q8_0 weights Candle quantizes the
/// activations to int8 per block, and an f32 rounding difference of 1e-7 can flip an int8
/// rounding step; across 32 layers this amplifies to O(1) logit noise, so quantized mode
/// checks argmax agreement (except near-ties) with a loose bound instead.
fn exact_mode() -> bool {
    std::env::var("CANDLE_DEQUANTIZE_ALL")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false)
}

fn tol() -> f32 {
    if exact_mode() {
        1e-3
    } else {
        3.0
    }
}

/// Top-1 minus top-2 logit.
fn margin(l: &[f32]) -> f32 {
    let mut v = l.to_vec();
    v.sort_by(|a, b| b.total_cmp(a));
    v[0] - v[1]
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

fn prompt_ids(f: &Fixture) -> Vec<u32> {
    let p = f
        .tok
        .chat_prompt(
            "What is the capital of France? Answer in one sentence.",
            None,
        )
        .unwrap();
    f.tok.encode(&p).unwrap()
}

fn greedy(f: &Fixture, ids: &[u32], n: usize, c: SessionConfig) -> (Vec<u32>, StopReason) {
    let mut s = Session::new(&f.model, c).unwrap();
    let mut sampler = Sampler::new(SamplingParams::default());
    let (out, st) = s
        .generate(ids, n, &mut sampler, |_| Ok(true), |_| false)
        .unwrap();
    (out, st.stop)
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn tokenizer_roundtrip_and_special_tokens() {
    let f = fixture();
    let text = "Hello, world! Ünïcödé and code: fn main() {}";
    let ids = f.tok.encode(text).unwrap();
    assert_eq!(f.tok.decode(&ids).unwrap(), text);
    let chat = f.tok.chat_prompt("hi", None).unwrap();
    let ids = f.tok.encode(&chat).unwrap();
    assert_eq!(ids[0], 1, "<|im_start|> is a single special token");
    assert!(f.tok.is_stop(2), "<|im_end|> (GGUF eos) stops generation");
    assert_eq!(f.tok.vocab_size(), f.model.cfg.vocab_size);
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn incremental_decode_matches_uncached_full_sequence() {
    let f = fixture();
    let mut ids = prompt_ids(f);
    // extend with greedy tokens so decode steps (not only prefill) are covered
    let (gen, _) = greedy(f, &ids, 12, cfg(256, CacheKind::Contiguous, 512));
    ids.extend_from_slice(&gen[..11]);
    let reference = f.model.forward_uncached(&ids).unwrap(); // (s, vocab)

    let geom = f.model.kv_geometry(256, DType::F32);
    let mut cache = build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap();
    let split = ids.len() - 11;
    let pre = f
        .model
        .forward(&ids[..split], cache.as_mut(), Logits::All)
        .unwrap()
        .unwrap();
    let mut worst = max_abs(&pre, &reference.narrow(0, 0, split).unwrap());
    let mut agree = 0;
    for (i, &t) in ids[split..].iter().enumerate() {
        let pos = split + i;
        let l = f
            .model
            .forward(&[t], cache.as_mut(), Logits::Last)
            .unwrap()
            .unwrap();
        let r = reference.get(pos).unwrap();
        worst = worst.max(max_abs(&l, &r));
        agree += (argmax(&l.to_vec1().unwrap()) == argmax(&r.to_vec1().unwrap())) as usize;
    }
    eprintln!("incremental vs uncached: max |dlogit| = {worst:.2e}, argmax agree {agree}/11");
    assert!(worst < tol(), "max abs logit diff {worst}");
    assert_eq!(agree, 11);
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn chunked_prefill_matches_single_shot() {
    let f = fixture();
    let ids = prompt_ids(f);
    let geom = f.model.kv_geometry(256, DType::F32);
    let mut c1 = build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap();
    let a = f
        .model
        .forward(&ids, c1.as_mut(), Logits::Last)
        .unwrap()
        .unwrap();
    let mut c2 = build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap();
    let mut b = None;
    for ch in ids.chunks(7) {
        b = f.model.forward(ch, c2.as_mut(), Logits::Last).unwrap();
    }
    let d = max_abs(&a, &b.unwrap());
    eprintln!("chunked(7) vs single prefill: max |dlogit| = {d:.2e}");
    assert!(d < tol(), "{d}");
    if exact_mode() {
        let (g1, _) = greedy(f, &ids, 24, cfg(256, CacheKind::Contiguous, 512));
        let (g2, _) = greedy(f, &ids, 24, cfg(256, CacheKind::Contiguous, 5));
        assert_eq!(g1, g2);
    }
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn cache_implementations_agree() {
    let f = fixture();
    let ids = prompt_ids(f);
    let (a, _) = greedy(f, &ids, 32, cfg(256, CacheKind::Contiguous, 512));
    for kind in [CacheKind::Concat, CacheKind::ContiguousRowK] {
        let (b, _) = greedy(f, &ids, 32, cfg(256, kind, 512));
        if exact_mode() {
            assert_eq!(a, b, "{kind:?}");
        } else {
            // different matmul shapes => different f32 rounding => int8 activation noise
            let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
            eprintln!("{kind:?}: first {same}/32 greedy tokens identical");
            assert!(same >= 8, "{kind:?}: {same}");
        }
    }
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn greedy_answer_is_sensible() {
    let f = fixture();
    let ids = prompt_ids(f);
    let mut s = Session::new(&f.model, cfg(256, CacheKind::Contiguous, 512)).unwrap();
    let mut sampler = Sampler::new(SamplingParams::default());
    let (out, st) = s
        .generate(&ids, 64, &mut sampler, |_| Ok(true), |t| f.tok.is_stop(t))
        .unwrap();
    let text = f.tok.decode(&out).unwrap();
    eprintln!("answer: {text:?} ({:?})", st.stop);
    assert!(text.contains("Paris"), "{text}");
    assert_eq!(
        st.stop,
        StopReason::Eos,
        "a one-sentence answer ends with <|im_end|>"
    );
    assert!(f.tok.is_stop(*out.last().unwrap()));
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn context_limit_stops_generation() {
    let f = fixture();
    let ids = prompt_ids(f);
    let max_ctx = ids.len() + 5;
    let (out, stop) = greedy(f, &ids, 100, cfg(max_ctx, CacheKind::Contiguous, 512));
    assert_eq!(stop, StopReason::ContextFull);
    assert_eq!(
        out.len(),
        6,
        "5 decode positions + the token chosen from prefill"
    );
    // a prompt longer than the context is a clear error
    let mut s = Session::new(&f.model, cfg(8, CacheKind::Contiguous, 512)).unwrap();
    let mut sampler = Sampler::new(SamplingParams::default());
    let e = s
        .generate(&ids, 4, &mut sampler, |_| Ok(true), |_| false)
        .err()
        .unwrap();
    assert!(e.to_string().contains("context limit"), "{e}");
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn prefix_reuse_matches_fresh_session_and_skips_work() {
    let f = fixture();
    let sys = "You are a terse assistant. Always answer with a short factual sentence.";
    let q1 = f
        .tok
        .encode(
            &f.tok
                .chat_prompt("Name a primary color.", Some(sys))
                .unwrap(),
        )
        .unwrap();
    let q2 = f
        .tok
        .encode(&f.tok.chat_prompt("Name a planet.", Some(sys)).unwrap())
        .unwrap();
    let mut c = cfg(512, CacheKind::Contiguous, 512);
    c.reuse_prefix = true;
    let mut s = Session::new(&f.model, c).unwrap();
    let mut sampler = Sampler::new(SamplingParams::default());
    s.generate(&q1, 16, &mut sampler, |_| Ok(true), |_| false)
        .unwrap();
    let (out2, st2) = s
        .generate(&q2, 16, &mut sampler, |_| Ok(true), |_| false)
        .unwrap();
    let common = q1.iter().zip(&q2).take_while(|(a, b)| a == b).count();
    assert_eq!(st2.reused_tokens, common);
    assert_eq!(st2.prefilled_tokens, q2.len() - common);
    let (fresh, _) = greedy(f, &q2, 16, cfg(512, CacheKind::Contiguous, 512));
    assert_eq!(
        out2, fresh,
        "reused-prefix output must equal a fresh session's"
    );
    // identical prompt again: everything but the last token is reused
    let (out3, st3) = s
        .generate(&q2, 16, &mut sampler, |_| Ok(true), |_| false)
        .unwrap();
    assert_eq!(st3.prefilled_tokens, 1);
    assert_eq!(out3, fresh);
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn f16_kv_cache_stays_close() {
    let f = fixture();
    let ids = prompt_ids(f);
    let g32 = f.model.kv_geometry(256, DType::F32);
    let g16 = f.model.kv_geometry(256, DType::F16);
    let mut a = build_cache(CacheKind::Contiguous, g32, &Device::Cpu).unwrap();
    let mut b = build_cache(CacheKind::Contiguous, g16, &Device::Cpu).unwrap();
    let la = f
        .model
        .forward(&ids, a.as_mut(), Logits::Last)
        .unwrap()
        .unwrap();
    let lb = f
        .model
        .forward(&ids, b.as_mut(), Logits::Last)
        .unwrap()
        .unwrap();
    let d = max_abs(&la, &lb);
    eprintln!("f16 vs f32 KV prefill logits: max |d| = {d:.3e}");
    assert!(d < if exact_mode() { 0.5 } else { tol() }, "{d}");
    assert_eq!(b.allocated_bytes() * 2, a.allocated_bytes());
}

/// Cross-implementation check against Candle's own `quantized_llama` (an independent,
/// widely used implementation of the same GGUF architecture, same weights, same precision).
#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn matches_candle_quantized_llama_reference() {
    let f = fixture();
    use candle_transformers::models::quantized_llama::ModelWeights;
    let mut file = std::fs::File::open(&f.path).unwrap();
    let ct = candle_core::quantized::gguf_file::Content::read(&mut file).unwrap();
    let mut reference = ModelWeights::from_gguf(ct, &mut file, &Device::Cpu).unwrap();

    let ids = prompt_ids(f);
    let input = Tensor::new(ids.as_slice(), &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let r_logits = reference.forward(&input, 0).unwrap().squeeze(0).unwrap();
    let geom = f.model.kv_geometry(256, DType::F32);
    // Matmul attention runs the reference's own ops (unless the weights are packed), so it must agree
    // closely. The default attention sums in another order: with f32 weights (CANDLE_DEQUANTIZE_ALL=1) it must still agree to
    // rounding, while quantized activations turn a last-bit change into a different code.
    let same_ops = f.model.report.packed_matrices == 0;
    for (kind, tol) in [
        (
            CacheKind::ContiguousMatmul,
            if same_ops { 1e-4 } else { tol() },
        ),
        (CacheKind::Contiguous, tol()),
    ] {
        let mut cache = build_cache(kind, geom, &Device::Cpu).unwrap();
        let m_logits = f
            .model
            .forward(&ids, cache.as_mut(), Logits::Last)
            .unwrap()
            .unwrap();
        let d = max_abs(&r_logits, &m_logits);
        eprintln!("{kind:?} vs candle quantized_llama prefill logits: max |d| = {d:.2e}");
        assert!(
            d < if exact_mode() { tol.max(1e-3) } else { tol },
            "{kind:?}: {d}"
        );
    }

    // 32 greedy tokens from MiniInfer, then teacher-forced through the reference: each step's
    // reference argmax must equal ours, except at near-ties in quantized mode.
    let (ours, _) = greedy(f, &ids, 32, cfg(256, CacheKind::Contiguous, 512));
    let mut l = r_logits;
    let mut disagreements = Vec::new();
    for (i, &t) in ours.iter().enumerate() {
        let v: Vec<f32> = l.to_vec1().unwrap();
        if argmax(&v) != t {
            disagreements.push((i, margin(&v)));
        }
        let x = Tensor::new(&[t], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        l = reference
            .forward(&x, ids.len() + i)
            .unwrap()
            .squeeze(0)
            .unwrap();
    }
    eprintln!("teacher-forced disagreements (step, ref top-2 margin): {disagreements:?}");
    if exact_mode() {
        assert!(disagreements.is_empty());
    } else {
        assert!(
            disagreements.len() <= 2 && disagreements.iter().all(|d| d.1 < 1.0),
            "{disagreements:?}"
        );
    }
}
