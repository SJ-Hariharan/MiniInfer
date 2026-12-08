//! Size of the quantized-weight path's numerical error against the same model with exact
//! (dequantized f32) weights, on the CPU, for the prompts and forced tokens that
//! `tests/cuda.rs::cuda_native_cache_matches_cpu_teacher_forced` uses. Context for that test's
//! cross-device bound (3.0 logits): two quantized implementations (CPU Q8_0 x Q8_0 vec-dot,
//! CUDA q8_1 MMVQ / dequantize + cuBLAS) each carry their own error against exact weights, so
//! their difference from each other can approach the sum of the two. Needs the model files;
//! run with `--ignored --nocapture`.
//!
//! Asserted (bounds fixed before measuring, from tests/cuda.rs and tests/model_correctness.rs):
//! finite logits, and argmax agreement wherever the exact model's top-2 margin exceeds 3.0.
//! Everything else is printed for the record.

mod common;

use candle_core::{DType, Device};
use mininfer::kv_cache::{build_cache, CacheKind, KvCache};
use mininfer::model::{LlamaModel, LoadOptions, Logits};
use mininfer::sampling::argmax;
use mininfer::tokenizer::Tokenizer;

fn margin(l: &[f32]) -> f32 {
    let mut v = l.to_vec();
    v.sort_by(|a, b| b.total_cmp(a));
    v[0] - v[1]
}

fn forced(model: &LlamaModel, cache: &mut dyn KvCache, p: &[u32], forced: &[u32]) -> Vec<Vec<f32>> {
    let mut out = vec![model
        .forward(p, cache, Logits::Last)
        .unwrap()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()];
    for &t in forced {
        out.push(
            model
                .forward(&[t], cache, Logits::Last)
                .unwrap()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
        );
    }
    out
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn quantized_cpu_error_against_exact_weights() {
    let (m, t) = common::model_paths();
    let opts = |exact| LoadOptions {
        exact_weights: exact,
        ..LoadOptions::default()
    };
    let q = LlamaModel::load_with(&m, &Device::Cpu, opts(false)).unwrap();
    let x = LlamaModel::load_with(&m, &Device::Cpu, opts(true)).unwrap();
    let tok =
        Tokenizer::load(&t, &mininfer::model::read_gguf_header(&m).unwrap().metadata).unwrap();
    let ids = tok
        .encode(
            &tok.chat_prompt(&"Describe the water cycle in detail. ".repeat(20), None)
                .unwrap(),
        )
        .unwrap();
    for n in [1usize, 17, 130] {
        let p = &ids[..n];
        // Forced tokens: greedy on the quantized CPU model, as in tests/cuda.rs.
        let geom = q.kv_geometry(n + 17, DType::F32);
        let mut c = build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap();
        let mut l = q.forward(p, c.as_mut(), Logits::Last).unwrap().unwrap();
        let mut toks = Vec::new();
        for _ in 0..16 {
            let tk = argmax(&l.to_vec1::<f32>().unwrap());
            toks.push(tk);
            l = q.forward(&[tk], c.as_mut(), Logits::Last).unwrap().unwrap();
        }
        let mut cq = build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap();
        let mut cx = build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap();
        let lq = forced(&q, cq.as_mut(), p, &toks);
        let lx = forced(&x, cx.as_mut(), p, &toks);
        let mut per_step = Vec::new();
        let mut flips = Vec::new();
        for (s, (a, b)) in lq.iter().zip(&lx).enumerate() {
            assert!(
                a.iter().all(|v| v.is_finite()),
                "prompt {n} step {s}: non-finite"
            );
            let d = a
                .iter()
                .zip(b)
                .map(|(u, v)| (u - v).abs())
                .fold(0f32, f32::max);
            per_step.push(d);
            if argmax(a) != argmax(b) {
                flips.push((s, margin(b)));
                assert!(
                    margin(b) <= 3.0,
                    "prompt {n} step {s}: confident argmax differs"
                );
            }
        }
        let worst = per_step.iter().copied().fold(0f32, f32::max);
        let mean = per_step.iter().sum::<f32>() / per_step.len() as f32;
        eprintln!(
            "prompt {n}: CPU quantized vs exact weights: max |dlogit| {worst:.3} (mean of per-step max {mean:.3}); \
             per step {per_step:.2?}; argmax flips (step, exact margin) {flips:?}"
        );
    }
}
