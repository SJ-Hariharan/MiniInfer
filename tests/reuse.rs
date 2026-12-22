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
        assert!(v.paths.len() >= 7);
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
