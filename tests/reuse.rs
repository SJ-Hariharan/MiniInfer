//! Reusing K/V never changes a bit on the CPU: `mininfer::reuse::verify` on synthetic models, for every
//! weight format and K/V format. No download; runs on every platform in CI.

mod common;

use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device};
use common::{tiny_gguf, TinySpec};
use mininfer::kv_cache::KV_INT8;
use mininfer::model::LlamaModel;
use mininfer::reuse::verify;

fn check(spec: TinySpec, weights: GgmlDType) {
    let m = LlamaModel::load(&tiny_gguf(spec, weights), &Device::Cpu).expect("load fixture");
    let tokens: Vec<u32> = (0..150).map(|i| 3 + (i * i * 37 + 11) % 90).collect();
    let int8 = cfg!(feature = "kvcachex").then_some(KV_INT8);
    for kv in [DType::F32, DType::F16].into_iter().chain(int8) {
        let v = verify(&m, &tokens, kv).unwrap();
        assert!(v.paths.len() >= 8);
        assert_eq!(
            v.digest,
            mininfer::reuse::cold_digest(&m, &tokens, kv).unwrap()
        );
        eprintln!("{weights:?} weights, {kv:?} K/V: digest {}", v.digest);
        for r in v.paths {
            assert!(r.kv.rows > 0 && r.logits.rows > 0, "nothing compared: {r}");
            assert!(r.exact(), "{spec:?} {weights:?} weights, {kv:?} K/V: {r}");
        }
    }
}

/// Widths the K-quants accept (multiples of 256).
#[test]
fn every_weight_format_is_exact() {
    use GgmlDType::*;
    let spec = TinySpec {
        n_embd: 256,
        n_ff: 512,
        ..TinySpec::default()
    };
    for t in [F32, F16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4K, Q5K, Q6K] {
        check(spec, t);
    }
}

/// Output widths that are not whole tiles, a head size that is not whole vectors, tied embeddings.
#[test]
fn odd_shapes_are_exact() {
    for tied in [false, true] {
        for t in [GgmlDType::F32, GgmlDType::Q8_0] {
            let spec = TinySpec {
                n_embd: 96,
                n_head: 8,
                n_kv_head: 1,
                n_ff: 160,
                vocab: 101,
                tied,
                ..TinySpec::default()
            };
            check(spec, t);
        }
    }
}

/// Where the load-time check found batch-dependent products, prefix reuse is an error unless the
/// caller accepts it; without reuse nothing is refused.
#[test]
fn inexact_reuse_is_refused() {
    use mininfer::generate::{Session, SessionConfig};
    use mininfer::kv_cache::CacheKind;
    let path = tiny_gguf(TinySpec::default(), GgmlDType::Q8_0);
    let mut m = LlamaModel::load(&path, &Device::Cpu).expect("load fixture");
    assert_eq!(m.report.batch_dependent_formats, Vec::<String>::new());
    let cfg = |reuse_prefix| SessionConfig {
        max_ctx: 64,
        cache: CacheKind::Contiguous,
        kv_dtype: DType::F32,
        prefill_chunk: 32,
        reuse_prefix,
        kvx_pool_contexts: 1,
    };
    assert!(Session::new(&m, cfg(true)).is_ok());
    // The matmul baselines are not exact on any CPU.
    for cache in [
        CacheKind::ContiguousMatmul,
        CacheKind::ContiguousRowK,
        CacheKind::Concat,
    ] {
        let c = SessionConfig { cache, ..cfg(true) };
        assert!(Session::new(&m, c).is_err(), "{cache:?}");
    }
    #[cfg(feature = "kvcachex")]
    for (cache, ok) in [
        (CacheKind::Kvcachex, true),
        (CacheKind::KvcachexGather, false),
    ] {
        let c = SessionConfig { cache, ..cfg(true) };
        assert_eq!(Session::new(&m, c).is_ok(), ok, "{cache:?}");
    }
    m.report.batch_dependent_formats = vec!["Q8_0".into()];
    let e = Session::new(&m, cfg(true)).err().expect("refused");
    assert!(e.to_string().contains("Q8_0"), "{e}");
    assert!(Session::new(&m, cfg(false)).is_ok());
    #[cfg(feature = "kvcachex")]
    for prefix_caching in [true, false] {
        use mininfer::batch::{BatchConfig, BatchEngine, CacheSource, Schedule};
        use mininfer::kvx_adapter::KvxPool;
        let geom = m.kv_geometry(64, DType::F32);
        let pool = KvxPool::new(geom, &Device::Cpu, 16, 8, prefix_caching).unwrap();
        let source = CacheSource::Kvx {
            pool,
            gather_only: false,
        };
        let cfg = BatchConfig {
            max_batch: 2,
            max_ctx: 64,
            prefill_chunk: 32,
            schedule: Schedule::Serial,
        };
        let refused = BatchEngine::new(&m, cfg, source).is_err();
        assert_eq!(refused, prefix_caching);
    }
    m.allow_inexact_reuse = true;
    assert!(Session::new(&m, cfg(true)).is_ok());
}

/// A K or V value that does not fit the format is an error, not an infinity that `0 * inf` would carry to
/// earlier positions.
#[test]
fn values_beyond_the_kv_format_are_an_error() {
    use candle_core::Tensor;
    use mininfer::kv_cache::{build_cache, CacheKind, KvGeometry};
    let kinds = [CacheKind::Contiguous].into_iter();
    #[cfg(feature = "kvcachex")]
    let kinds = kinds.chain([CacheKind::Kvcachex]);
    for kind in kinds {
        for (dtype, value, ok) in [
            (DType::F16, 65_504f32, true),
            (DType::F16, 7e4, false),
            (DType::F32, 7e4, true),
            (DType::F32, f32::INFINITY, false),
            (DType::F32, f32::NAN, false),
        ] {
            let g = KvGeometry {
                n_layer: 1,
                n_kv_head: 1,
                head_dim: 8,
                max_ctx: 32,
                dtype,
            };
            let mut c = build_cache(kind, g, &Device::Cpu).unwrap();
            c.begin_step(&[1, 2]).unwrap();
            let zeros = Tensor::zeros((1, 2, 8), DType::F32, &Device::Cpu).unwrap();
            let mut v = vec![0f32; 16];
            v[13] = value;
            let v = Tensor::from_vec(v, (1, 2, 8), &Device::Cpu).unwrap();
            assert_eq!(
                c.append(0, &zeros, &v).is_ok(),
                ok,
                "{kind:?} {dtype:?} {value}"
            );
        }
    }
}

/// A model that overflowed must not answer: the products of quantized weights would make logits of zero from it.
#[test]
fn a_hidden_state_that_is_not_finite_is_an_error() {
    use candle_core::Tensor;
    for w in [GgmlDType::Q8_0, GgmlDType::F32] {
        let m = LlamaModel::load(&tiny_gguf(TinySpec::default(), w), &Device::Cpu).expect("load");
        for (x, ok) in [(1f32, true), (f32::INFINITY, false), (f32::NAN, false)] {
            let mut h = vec![0.5; 2 * m.cfg.n_embd];
            h[m.cfg.n_embd + 3] = x;
            let h = Tensor::from_vec(h, (2, m.cfg.n_embd), &Device::Cpu).unwrap();
            assert_eq!(m.project(&h).is_ok(), ok, "{w:?} {x}");
        }
    }
}

/// Two models of one shape must not share a pool: a prompt would hit K/V that the other model computed.
#[cfg(feature = "kvcachex")]
#[test]
fn a_pool_serves_one_model() {
    use mininfer::kvx_adapter::KvxPool;
    use mininfer::model::Logits;
    let load =
        |w| LlamaModel::load(&tiny_gguf(TinySpec::default(), w), &Device::Cpu).expect("load");
    let (a, b) = (load(GgmlDType::Q8_0), load(GgmlDType::F32));
    let geom = a.kv_geometry(64, DType::F32);
    let pool = KvxPool::new(geom, &Device::Cpu, 16, 8, true).unwrap();
    let tokens: Vec<u32> = (3..36).collect();
    a.forward(&tokens, &mut pool.sequence(false), Logits::None)
        .unwrap();
    let mut c = pool.sequence(false);
    assert_eq!(
        mininfer::kv_cache::KvCache::start_request(&mut c, &tokens).unwrap(),
        Some(32)
    );
    let e = b.forward(&tokens[32..], &mut c, Logits::Last).unwrap_err();
    assert!(e.to_string().contains("another model"), "{e}");
    a.forward(&tokens[32..], &mut c, Logits::Last).unwrap();
}

/// A copy of the tiny model whose last MLP writes values `scale` times as large, so that nothing but the last hidden state overflows.
fn loud(scale: f64) -> LlamaModel {
    use candle_core::quantized::{gguf_file, QTensor};
    let from = tiny_gguf(TinySpec::default(), GgmlDType::F32);
    let mut f = std::fs::File::open(&from).unwrap();
    let c = gguf_file::Content::read(&mut f).unwrap();
    let last = format!("blk.{}.ffn_down.weight", TinySpec::default().n_layer - 1);
    let tensors: Vec<(String, QTensor)> = c
        .tensor_infos
        .keys()
        .map(|name| {
            let mut t = c.tensor(&mut f, name, &Device::Cpu).unwrap();
            if *name == last {
                let d = t.dequantize(&Device::Cpu).unwrap();
                let v: Vec<f32> = d.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let v: Vec<f32> = v.iter().map(|x| (f64::from(*x) * scale) as f32).collect();
                assert!(v.iter().all(|x| x.is_finite()));
                let d = candle_core::Tensor::from_vec(v, d.shape(), &Device::Cpu).unwrap();
                t = QTensor::quantize(&d, GgmlDType::F32).unwrap();
            }
            (name.clone(), t)
        })
        .collect();
    let to = from.with_extension(format!("loud-{}-{scale:e}.gguf", std::process::id()));
    let meta: Vec<(&str, &gguf_file::Value)> =
        c.metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    gguf_file::write(&mut std::fs::File::create(&to).unwrap(), &meta, &refs).unwrap();
    let m = LlamaModel::load(&to, &Device::Cpu).unwrap();
    std::fs::remove_file(&to).unwrap();
    m
}

/// A step that fails because a guess overflows must leave nothing behind, also for the other sequences of the step: the engine
/// runs it again without guesses, and a token that was stored already would be stored twice.
#[test]
fn a_step_that_overflows_leaves_the_caches_as_they_were() {
    use mininfer::kv_cache::{build_cache, CacheKind, KvCache};
    use mininfer::model::{Logits, MixedSegment};
    let (a, b) = ([3u32, 9, 4, 11], [5u32, 7, 2]);
    // How loud the last row of each sequence is. At this scale the MLP drowns the rest.
    let probe = loud(1e10);
    let peak = |tokens: &[u32]| -> f64 {
        let mut cache = build_cache(
            CacheKind::Contiguous,
            probe.kv_geometry(16, DType::F32),
            &Device::Cpu,
        )
        .unwrap();
        let h = probe
            .forward(tokens, cache.as_mut(), Logits::Hidden)
            .unwrap()
            .unwrap();
        let h = h
            .get(tokens.len() - 1)
            .unwrap()
            .abs()
            .unwrap()
            .max(0)
            .unwrap();
        f64::from(h.to_scalar::<f32>().unwrap()) / 1e10
    };
    let with = |head: &[u32], t: u32| peak(&[head, &[t]].concat());
    let vocab = TinySpec::default().vocab;
    let quiet = |head: &[u32]| {
        (0..vocab)
            .map(|t| (with(head, t), t))
            .min_by(|x, y| x.0.total_cmp(&y.0))
            .unwrap()
    };
    let ((pt, t), (pu, u)) = (quiet(&a), quiet(&b));
    let at = [&a[..], &[t]].concat();
    let (pg, guess) = (0..vocab)
        .map(|g| (with(&at, g), g))
        .max_by(|x, y| x.0.total_cmp(&y.0))
        .unwrap();
    let low = pt.max(pu);
    assert!(
        pg > 1.5 * low,
        "no guess is louder than the rest: {pg} {low}"
    );
    let m = loud(f64::from(f32::MAX) / (pg * low).sqrt());

    let mut kinds = vec![CacheKind::Contiguous, CacheKind::Concat];
    if cfg!(feature = "kvcachex") {
        kinds.push(CacheKind::Kvcachex);
    }
    for kind in kinds {
        let fill = |tokens: &[u32]| -> Box<dyn KvCache> {
            let mut c = build_cache(kind, m.kv_geometry(16, DType::F32), &Device::Cpu).unwrap();
            m.forward(tokens, c.as_mut(), Logits::None).unwrap();
            c
        };
        let (mut ca, mut cb, mut cc) = (fill(&a), fill(&b), fill(&b));
        let (guesses, plain) = ([t, guess], [u]);
        let step = m.forward_mixed(&mut [
            MixedSegment {
                tokens: &guesses,
                cache: ca.as_mut(),
                want_logits: true,
                guesses: true,
            },
            MixedSegment {
                tokens: &plain,
                cache: cb.as_mut(),
                want_logits: true,
                guesses: false,
            },
            MixedSegment {
                tokens: &plain,
                cache: cc.as_mut(),
                want_logits: false,
                guesses: false,
            },
        ]);
        assert!(step.is_err());
        assert_eq!((ca.len(), cb.len(), cc.len()), (a.len(), b.len(), b.len()));
        // What the engine does next.
        let again = m
            .forward_decode_batch(&[t, u], &mut [ca.as_mut(), cb.as_mut()])
            .unwrap();
        let (mut fa, mut fb) = (fill(&a), fill(&b));
        let fresh = m
            .forward_decode_batch(&[t, u], &mut [fa.as_mut(), fb.as_mut()])
            .unwrap();
        let all = |t: &candle_core::Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(all(&again), all(&fresh), "{kind:?}");
        assert_eq!((ca.len(), cb.len()), (a.len() + 1, b.len() + 1));
        // The two other ways to run a step.
        assert!(m
            .forward_decode_batch(&[guess, u], &mut [ca.as_mut(), cc.as_mut()])
            .is_err());
        assert_eq!((ca.len(), cc.len()), (a.len() + 1, b.len()));
        assert!(m.forward(&[guess], ca.as_mut(), Logits::Last).is_err());
        assert_eq!(ca.len(), a.len() + 1);
    }
}
