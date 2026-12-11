//! Model-independent correctness tests. They run by default (no download): each builds a tiny
//! deterministic random-weight Llama GGUF (`common::tiny_gguf`) and checks MiniInfer's loader,
//! forward pass, caches and session logic against
//!   * Candle's independent `quantized_llama` implementation (same file, same weights), and
//!   * MiniInfer's own uncached reference path.
//!
//! With F32 weights every matmul is plain f32, so the comparisons are tight (1e-4). The Q8_0
//! variant exercises the quantized kernels; only equal-shape computations are compared there
//! (Candle quantizes activations to int8 per block, so different shapes round differently).

mod common;

use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device, Tensor};
use common::{max_abs, tiny_gguf, TinySpec};
use mininfer::generate::{Session, SessionConfig, StopReason};
use mininfer::kv_cache::{build_cache, CacheKind};
use mininfer::model::{LlamaModel, Logits};
use mininfer::sampling::{argmax, Sampler, SamplingParams};

const TOL: f32 = 1e-4;

fn load(spec: TinySpec, dtype: GgmlDType) -> (LlamaModel, std::path::PathBuf) {
    let p = tiny_gguf(spec, dtype);
    (LlamaModel::load(&p, &Device::Cpu).expect("load fixture"), p)
}

fn f32_model() -> LlamaModel {
    load(TinySpec::default(), GgmlDType::F32).0
}

/// A fixed "prompt" that avoids the fixture's eos id (2).
fn prompt(n: usize) -> Vec<u32> {
    (0..n).map(|i| 3 + ((i * 37 + 11) % 90) as u32).collect()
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

fn greedy(m: &LlamaModel, ids: &[u32], n: usize, c: SessionConfig) -> (Vec<u32>, StopReason) {
    let mut s = Session::new(m, c).unwrap();
    let mut sampler = Sampler::new(SamplingParams::default());
    let (out, st) = s
        .generate(ids, n, &mut sampler, |_| Ok(true), |_| false)
        .unwrap();
    (out, st.stop)
}

#[test]
fn loads_and_parses_config() {
    let m = f32_model();
    let c = &m.cfg;
    assert_eq!((c.n_layer, c.n_embd, c.n_head, c.n_kv_head), (2, 64, 4, 2));
    assert_eq!((c.head_dim, c.gqa_groups(), c.kv_dim()), (16, 2, 32));
    assert_eq!(c.vocab_size, 96);
    assert_eq!(c.eos_token_id, Some(2));
    assert_eq!(m.max_positions(), 256);
}

/// Prefill logits at every position, then teacher-forced decode, against Candle's own
/// `quantized_llama` on the same file. This checks RoPE (interleaved, absolute positions),
/// GQA head mapping, causal masking and the final norm/projection independently of
/// MiniInfer's own reference path.
fn check_against_candle_reference(dtype: GgmlDType, spec: TinySpec) {
    use candle_transformers::models::quantized_llama::ModelWeights;
    let (m, path) = load(spec, dtype);
    let mut file = std::fs::File::open(&path).unwrap();
    let ct = candle_core::quantized::gguf_file::Content::read(&mut file).unwrap();
    let mut reference = ModelWeights::from_gguf(ct, &mut file, &Device::Cpu).unwrap();

    // 45 tokens: crosses a 32-token boundary with a ragged tail.
    let ids = prompt(45);
    let input = Tensor::new(ids.as_slice(), &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let r = reference.forward(&input, 0).unwrap().squeeze(0).unwrap();
    let mut cache = build_cache(
        CacheKind::Contiguous,
        m.kv_geometry(128, DType::F32),
        &Device::Cpu,
    )
    .unwrap();
    let ours = m
        .forward(&ids, cache.as_mut(), Logits::Last)
        .unwrap()
        .unwrap();
    let d = max_abs(&r, &ours);
    assert!(d < TOL, "{dtype:?} prefill vs candle quantized_llama: {d}");

    // teacher-forced decode: both see the same tokens, single-token shapes on both sides
    for (i, t) in prompt(20).into_iter().enumerate() {
        let x = Tensor::new(&[t], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let r = reference
            .forward(&x, ids.len() + i)
            .unwrap()
            .squeeze(0)
            .unwrap();
        let o = m
            .forward(&[t], cache.as_mut(), Logits::Last)
            .unwrap()
            .unwrap();
        let d = max_abs(&r, &o);
        assert!(d < TOL, "{dtype:?} decode step {i} vs reference: {d}");
    }
}

#[test]
fn matches_candle_reference_f32() {
    check_against_candle_reference(GgmlDType::F32, TinySpec::default());
}

#[test]
fn matches_candle_reference_q8_0() {
    check_against_candle_reference(GgmlDType::Q8_0, TinySpec::default());
}

#[test]
fn matches_candle_reference_tied_embeddings() {
    let spec = TinySpec {
        tied: true,
        ..TinySpec::default()
    };
    check_against_candle_reference(GgmlDType::F32, spec);
}

#[test]
fn matches_candle_reference_mha_no_gqa() {
    let spec = TinySpec {
        n_kv_head: 4,
        ..TinySpec::default()
    };
    check_against_candle_reference(GgmlDType::F32, spec);
}

#[test]
fn incremental_decode_matches_uncached() {
    let m = f32_model();
    let ids = prompt(70);
    let reference = m.forward_uncached(&ids).unwrap();
    let mut cache = build_cache(
        CacheKind::Contiguous,
        m.kv_geometry(128, DType::F32),
        &Device::Cpu,
    )
    .unwrap();
    let split = 33;
    let pre = m
        .forward(&ids[..split], cache.as_mut(), Logits::All)
        .unwrap()
        .unwrap();
    let mut worst = max_abs(&pre, &reference.narrow(0, 0, split).unwrap());
    for (i, &t) in ids[split..].iter().enumerate() {
        let l = m
            .forward(&[t], cache.as_mut(), Logits::Last)
            .unwrap()
            .unwrap();
        worst = worst.max(max_abs(&l, &reference.get(split + i).unwrap()));
    }
    assert!(worst < TOL, "{worst}");
}

#[test]
fn chunked_prefill_matches_single_shot_all_caches() {
    let m = f32_model();
    let ids = prompt(77);
    for kind in [
        CacheKind::Contiguous,
        CacheKind::Concat,
        CacheKind::ContiguousRowK,
    ] {
        let geom = m.kv_geometry(128, DType::F32);
        let mut c1 = build_cache(kind, geom, &Device::Cpu).unwrap();
        let a = m.forward(&ids, c1.as_mut(), Logits::Last).unwrap().unwrap();
        for chunk in [1usize, 3, 7, 31, 32, 33] {
            let mut c2 = build_cache(kind, geom, &Device::Cpu).unwrap();
            let mut b = None;
            for ch in ids.chunks(chunk) {
                b = m.forward(ch, c2.as_mut(), Logits::Last).unwrap();
            }
            let d = max_abs(&a, &b.unwrap());
            assert!(d < TOL, "{kind:?} chunk {chunk}: {d}");
        }
    }
}

#[test]
fn caches_and_chunk_sizes_give_identical_greedy_tokens() {
    let m = f32_model();
    let ids = prompt(40);
    let (a, _) = greedy(&m, &ids, 40, cfg(128, CacheKind::Contiguous, 512));
    for (kind, chunk) in [
        (CacheKind::Contiguous, 5),
        (CacheKind::Concat, 512),
        (CacheKind::ContiguousRowK, 9),
    ] {
        let (b, _) = greedy(&m, &ids, 40, cfg(128, kind, chunk));
        assert_eq!(a, b, "{kind:?} chunk {chunk}");
    }
}

#[test]
fn prefix_reuse_matches_fresh_session() {
    let m = f32_model();
    let base = prompt(50);
    let mut q1 = base[..30].to_vec();
    q1.extend([4, 5, 6]);
    let mut q2 = base[..30].to_vec();
    q2.extend([7, 8, 9, 10]);
    let mut c = cfg(256, CacheKind::Contiguous, 512);
    c.reuse_prefix = true;
    let mut s = Session::new(&m, c).unwrap();
    let mut sampler = Sampler::new(SamplingParams::default());
    s.generate(&q1, 8, &mut sampler, |_| Ok(true), |_| false)
        .unwrap();
    let (out2, st2) = s
        .generate(&q2, 8, &mut sampler, |_| Ok(true), |_| false)
        .unwrap();
    assert_eq!(st2.reused_tokens, 30);
    assert_eq!(st2.prefilled_tokens, q2.len() - 30);
    let (fresh, _) = greedy(&m, &q2, 8, cfg(256, CacheKind::Contiguous, 512));
    assert_eq!(out2, fresh);
    // the same prompt again: all but the last token reused
    let (out4, st4) = s
        .generate(&q2, 8, &mut sampler, |_| Ok(true), |_| false)
        .unwrap();
    assert_eq!(st4.prefilled_tokens, 1);
    assert_eq!(out4, fresh);
    // a prompt that is a strict prefix of the cached history
    let short = q2[..20].to_vec();
    let (out3, st3) = s
        .generate(&short, 8, &mut sampler, |_| Ok(true), |_| false)
        .unwrap();
    assert!(st3.reused_tokens <= 19, "{}", st3.reused_tokens);
    let (fresh3, _) = greedy(&m, &short, 8, cfg(256, CacheKind::Contiguous, 512));
    assert_eq!(out3, fresh3);
}

#[test]
fn f16_kv_cache_is_close_and_half_the_size() {
    let m = f32_model();
    let ids = prompt(60);
    let mut a = build_cache(
        CacheKind::Contiguous,
        m.kv_geometry(128, DType::F32),
        &Device::Cpu,
    )
    .unwrap();
    let mut b = build_cache(
        CacheKind::Contiguous,
        m.kv_geometry(128, DType::F16),
        &Device::Cpu,
    )
    .unwrap();
    let la = m.forward(&ids, a.as_mut(), Logits::Last).unwrap().unwrap();
    let lb = m.forward(&ids, b.as_mut(), Logits::Last).unwrap().unwrap();
    let d = max_abs(&la, &lb);
    // f16 storage of K/V: relative error ~1e-3 on O(1) values.
    assert!(d < 2e-2, "{d}");
    assert!(d > 0.0, "f16 cache should not be bit-identical to f32");
    assert_eq!(b.allocated_bytes() * 2, a.allocated_bytes());
    // 2 layers x (K+V) x 128 positions x 32 kv dims x 4 bytes
    assert_eq!(a.allocated_bytes(), 2 * 2 * 128 * 32 * 4);
}

#[test]
fn context_limit_and_eos() {
    let m = f32_model();
    let ids = prompt(20);
    let (out, stop) = greedy(&m, &ids, 100, cfg(25, CacheKind::Contiguous, 512));
    assert_eq!(stop, StopReason::ContextFull);
    assert_eq!(
        out.len(),
        6,
        "5 decode positions + the token chosen from prefill"
    );
    let mut s = Session::new(&m, cfg(8, CacheKind::Contiguous, 512)).unwrap();
    let mut sampler = Sampler::new(SamplingParams::default());
    let e = s
        .generate(&ids, 4, &mut sampler, |_| Ok(true), |_| false)
        .err()
        .unwrap();
    assert!(e.to_string().contains("context limit"), "{e}");
    // max_ctx beyond the model's training context is rejected
    assert!(Session::new(&m, cfg(257, CacheKind::Contiguous, 512)).is_err());

    // EOS: stop as soon as is_stop() fires; the stop token is returned
    let (free, _) = greedy(&m, &ids, 10, cfg(128, CacheKind::Contiguous, 512));
    let stop_tok = free[3];
    let mut s = Session::new(&m, cfg(128, CacheKind::Contiguous, 512)).unwrap();
    let mut sampler = Sampler::new(SamplingParams::default());
    let (out, st) = s
        .generate(&ids, 10, &mut sampler, |_| Ok(true), |t| t == stop_tok)
        .unwrap();
    let first = free.iter().position(|&t| t == stop_tok).unwrap();
    assert_eq!(out, free[..=first].to_vec());
    assert_eq!(st.stop, StopReason::Eos);
}

#[test]
fn seeded_sampling_is_reproducible() {
    let m = f32_model();
    let ids = prompt(16);
    let run = |seed: u64| {
        let mut s = Session::new(&m, cfg(128, CacheKind::Contiguous, 512)).unwrap();
        let mut sampler = Sampler::new(SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            seed,
        });
        s.generate(&ids, 24, &mut sampler, |_| Ok(true), |_| false)
            .unwrap()
            .0
    };
    assert_eq!(run(7), run(7));
    assert_ne!(
        run(7),
        run(8),
        "different seeds should diverge on 24 tokens"
    );
    let (g, _) = greedy(&m, &ids, 24, cfg(128, CacheKind::Contiguous, 512));
    // greedy is argmax of the uncached logits
    let mut all = ids.clone();
    all.extend_from_slice(&g[..23]);
    let r = m.forward_uncached(&all).unwrap();
    for (i, &t) in g.iter().enumerate() {
        let v: Vec<f32> = r.get(ids.len() - 1 + i).unwrap().to_vec1().unwrap();
        assert_eq!(argmax(&v), t, "step {i}");
    }
}

#[test]
fn validator_rejects_bad_files() {
    use candle_core::quantized::gguf_file::Content;
    let p = tiny_gguf(TinySpec::default(), GgmlDType::F32);
    let mut ct = mininfer::model::read_gguf_header(&p).unwrap();
    let c = mininfer::config::LlamaConfig::from_gguf_metadata(&ct.metadata).unwrap();
    assert!(
        !mininfer::model::validate_tensors(&ct, &c).unwrap(),
        "untied output"
    );
    let info = ct.tensor_infos.remove("blk.1.ffn_up.weight").unwrap();
    let e = mininfer::model::validate_tensors(&ct, &c).unwrap_err();
    assert!(e.to_string().contains("blk.1.ffn_up.weight"), "{e}");
    ct.tensor_infos.insert("blk.1.ffn_up.weight".into(), info);
    let bogus = ct.tensor_infos.remove("output_norm.weight").unwrap();
    ct.tensor_infos.insert("output_norm.weight".into(), bogus);
    let extra = ct.tensor_infos.remove("blk.0.ffn_norm.weight").unwrap();
    // an unknown tensor name (e.g. an attention bias) means an unsupported variant
    ct.tensor_infos.insert("blk.0.attn_q.bias".into(), extra);
    assert!(mininfer::model::validate_tensors(&ct, &c).is_err());
    let _ = Content::read::<std::fs::File>;
}

/// llama3-style `rope_freqs.weight` (the exact per-frequency angles are unit-tested in
/// `model::tests`): factors of 1 change nothing, and other factors must change the output
/// (before the fix the tensor was silently ignored).
#[test]
fn rope_freq_factors_are_applied() {
    let ids = prompt(40);
    let run = |rope_factor: Option<f32>| {
        let spec = TinySpec {
            rope_factor,
            ..TinySpec::default()
        };
        let (m, _) = load(spec, GgmlDType::F32);
        m.forward_uncached(&ids).unwrap()
    };
    let base = run(None);
    assert_eq!(max_abs(&base, &run(Some(1.0))), 0.0);
    let d = max_abs(&base, &run(Some(4.0)));
    assert!(d > 1e-2, "rope_freqs.weight was ignored: {d}");
}

fn load_opts(dtype: GgmlDType, fuse: bool) -> LlamaModel {
    let p = tiny_gguf(TinySpec::default(), dtype);
    LlamaModel::load_with(
        &p,
        &Device::Cpu,
        mininfer::model::LoadOptions {
            fuse_projections: fuse,
            exact_weights: false,
        },
    )
    .expect("load fixture")
}

/// Logits of a 9-token prefill followed by 6 forced decode steps.
fn prefill_decode_logits(m: &LlamaModel) -> Vec<Vec<f32>> {
    let mut c = build_cache(
        CacheKind::Contiguous,
        m.kv_geometry(32, DType::F32),
        &Device::Cpu,
    )
    .unwrap();
    let p = prompt(9);
    let mut out = vec![m
        .forward(&p, c.as_mut(), Logits::Last)
        .unwrap()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()];
    for t in prompt(15)[9..].iter() {
        out.push(
            m.forward(&[*t], c.as_mut(), Logits::Last)
                .unwrap()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
        );
    }
    out
}

#[test]
fn fused_projections_match_separate_projections() {
    for dtype in [GgmlDType::F32, GgmlDType::Q8_0] {
        let fused = load_opts(dtype, true);
        let split = load_opts(dtype, false);
        assert_eq!(fused.report.fused_projection_layers, fused.cfg.n_layer);
        assert_eq!(split.report.fused_projection_layers, 0);
        let (a, b) = (prefill_decode_logits(&fused), prefill_decode_logits(&split));
        let worst = a
            .iter()
            .zip(&b)
            .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
            .fold(0f32, f32::max);
        eprintln!("{dtype:?}: fused vs separate projections, max |dlogit| {worst:e}");
        // Every output element is the same dot product over the same (quantized) input row.
        assert!(worst <= TOL, "{dtype:?}: {worst}");
    }
}

#[test]
fn forward_mixed_matches_per_sequence_forwards() {
    use mininfer::model::MixedSegment;
    for dtype in [GgmlDType::F32, GgmlDType::Q8_0] {
        let m = load(TinySpec::default(), dtype).0;
        let geom = m.kv_geometry(48, DType::F32);
        let new = || build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap();
        // Sequence A has a 10-token prompt and decodes one token; B prefills a 7-token chunk
        // after a 5-token prefix; C prefills its first 4 tokens (no logits wanted).
        let pa = prompt(11);
        let pb = prompt(12)[..].iter().rev().copied().collect::<Vec<_>>();
        let pc: Vec<u32> = prompt(4).iter().map(|t| t + 1).collect();
        let (mut a1, mut b1, mut c1) = (new(), new(), new());
        let (mut a2, mut b2, mut c2) = (new(), new(), new());
        for (c, p) in [
            (&mut a1, &pa[..10]),
            (&mut a2, &pa[..10]),
            (&mut b1, &pb[..5]),
            (&mut b2, &pb[..5]),
        ] {
            m.forward(p, c.as_mut(), Logits::None).unwrap();
        }
        let want_a = m
            .forward(&pa[10..], a1.as_mut(), Logits::Last)
            .unwrap()
            .unwrap();
        let want_b = m
            .forward(&pb[5..], b1.as_mut(), Logits::Last)
            .unwrap()
            .unwrap();
        m.forward(&pc, c1.as_mut(), Logits::None).unwrap();
        let mut segs = vec![
            MixedSegment {
                tokens: &pa[10..],
                cache: a2.as_mut(),
                want_logits: true,
            },
            MixedSegment {
                tokens: &pb[5..],
                cache: b2.as_mut(),
                want_logits: true,
            },
            MixedSegment {
                tokens: &pc,
                cache: c2.as_mut(),
                want_logits: false,
            },
        ];
        let got = m.forward_mixed(&mut segs).unwrap();
        assert!(got[2].is_none());
        let da = max_abs(got[0].as_ref().unwrap(), &want_a);
        let db = max_abs(got[1].as_ref().unwrap(), &want_b);
        eprintln!("{dtype:?}: forward_mixed vs per-sequence forward: A {da:e}, B {db:e}");
        assert!(da <= TOL && db <= TOL, "{dtype:?}: {da} {db}");
        // The caches advanced identically: one more decode step agrees too.
        assert_eq!((a2.len(), b2.len(), c2.len()), (11, 12, 4));
        let t = [5u32];
        let x = m.forward(&t, a1.as_mut(), Logits::Last).unwrap().unwrap();
        let y = m.forward(&t, a2.as_mut(), Logits::Last).unwrap().unwrap();
        assert!(max_abs(&x, &y) <= TOL);
        let x = m.forward(&t, c1.as_mut(), Logits::Last).unwrap().unwrap();
        let y = m.forward(&t, c2.as_mut(), Logits::Last).unwrap().unwrap();
        assert!(max_abs(&x, &y) <= TOL);
    }
}

/// E27: single-token steps of the contiguous CPU cache through the in-place split-K kernel give
/// the same logits as matmul attention over the same f32 cache, in both K layouts and across the
/// kernel's 64-position chunk boundary. With half-precision KV the two paths round differently
/// (the kernel accumulates in f32), so there the kernel must be at least as close to the f32-KV
/// result as matmul attention over the same half-precision cache is.
#[test]
fn contiguous_span_decode_matches_matmul_decode() {
    use mininfer::kv_cache::{ContiguousKvCache, KvCache};
    let m = f32_model();
    let ids = prompt(140);
    for kt in [true, false] {
        let mk = |dtype: DType, span: bool| -> Box<dyn KvCache> {
            Box::new(
                ContiguousKvCache::with_layout(m.kv_geometry(160, dtype), &Device::Cpu, kt)
                    .unwrap()
                    .with_span_decode(span),
            )
        };
        // Logits after a 60-token prefill and each of 80 single-token steps (positions 60-139).
        let run = |mut c: Box<dyn KvCache>| -> Vec<Tensor> {
            std::iter::once(&ids[..60])
                .chain(ids[60..].chunks(1))
                .map(|chunk| m.forward(chunk, c.as_mut(), Logits::Last).unwrap().unwrap())
                .collect()
        };
        let worst = |a: &[Tensor], b: &[Tensor]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| max_abs(x, y))
                .fold(0f32, f32::max)
        };
        let reference = run(mk(DType::F32, false));
        let span32 = run(mk(DType::F32, true));
        let e32 = worst(&reference, &span32);
        eprintln!("f32 KV, k_transposed={kt}: span vs matmul decode, max |dlogit| {e32:e}");
        assert!(e32 < TOL, "k_transposed={kt}: {e32}");
        for (x, y) in reference.iter().zip(&span32) {
            assert_eq!(
                argmax(&x.to_vec1::<f32>().unwrap()),
                argmax(&y.to_vec1::<f32>().unwrap())
            );
        }
        for dtype in [DType::F16, DType::BF16] {
            let (e_mm, e_span) = (
                worst(&reference, &run(mk(dtype, false))),
                worst(&reference, &run(mk(dtype, true))),
            );
            eprintln!(
                "{dtype:?} KV, k_transposed={kt}: max |dlogit| vs f32 KV: matmul {e_mm:e}, span {e_span:e}"
            );
            assert!(
                e_span <= e_mm,
                "{dtype:?} k_transposed={kt}: {e_span} > {e_mm}"
            );
        }
    }
}

/// E37: the CPU prefill attention split into query-row tiles (budgets of 1 row, a few rows and a
/// whole step) gives the same logits as one untiled tile, at every position, with a chunked
/// prefill (offset > 0) and then decode steps, for f32 and Q8_0 weights.
#[test]
fn cpu_prefill_tiles_match_untiled_attention() {
    for dtype in [GgmlDType::F32, GgmlDType::Q8_0] {
        let m = load(TinySpec::default(), dtype).0;
        let ids = prompt(77);
        let run = |budget: usize| -> Vec<Vec<f32>> {
            m.set_cpu_prefill_tile_bytes(budget);
            let mut c = build_cache(
                CacheKind::Contiguous,
                m.kv_geometry(128, DType::F32),
                &Device::Cpu,
            )
            .unwrap();
            let mut out = Vec::new();
            for ch in ids.chunks(33) {
                let l = m.forward(ch, c.as_mut(), Logits::All).unwrap().unwrap();
                out.extend(l.to_vec2::<f32>().unwrap());
            }
            for t in prompt(85)[77..].iter() {
                let l = m.forward(&[*t], c.as_mut(), Logits::Last).unwrap().unwrap();
                out.push(l.to_vec1::<f32>().unwrap());
            }
            out
        };
        let untiled = run(0);
        // One row of 4 heads x up to 77 keys x 4 bytes is at most 1232 bytes.
        for budget in [1usize, 4096, 1 << 20] {
            let tiled = run(budget);
            assert_eq!(tiled.len(), untiled.len());
            let worst = tiled
                .iter()
                .zip(&untiled)
                .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
                .fold(0f32, f32::max);
            eprintln!("{dtype:?} budget {budget}: tiled vs untiled, max |dlogit| {worst:e}");
            assert!(worst <= TOL, "{dtype:?} budget {budget}: {worst}");
        }
        m.set_cpu_prefill_tile_bytes(mininfer::model::cpu_prefill_tile_bytes_from_env());
    }
}
