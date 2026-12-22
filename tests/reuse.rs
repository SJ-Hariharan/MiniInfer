//! Reusing K/V never changes a bit on the CPU: `mininfer::reuse::verify` on synthetic models, for every
//! weight format and K/V type. No download; runs on every platform in CI.

mod common;

use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device};
use common::{tiny_gguf, TinySpec};
use mininfer::model::LlamaModel;
use mininfer::reuse::verify;

fn check(spec: TinySpec, weights: GgmlDType) {
    let m = LlamaModel::load(&tiny_gguf(spec, weights), &Device::Cpu).expect("load fixture");
    let tokens: Vec<u32> = (0..150).map(|i| 3 + (i * i * 37 + 11) % 90).collect();
    for kv in [DType::F32, DType::F16] {
        let reports = verify(&m, &tokens, kv).unwrap();
        assert!(reports.len() >= 7);
        for r in reports {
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
