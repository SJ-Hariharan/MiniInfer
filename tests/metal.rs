//! Metal backend correctness (only built with `--features metal`). Fails rather than skips when
//! no Metal device can be opened, so a passing run proves the GPU path executed.
//! Needs the model files (see model_correctness.rs); skips only when they are missing.
#![cfg(feature = "metal")]

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use mininfer::generate::{Session, SessionConfig};
use mininfer::kv_cache::{build_cache, CacheKind};
use mininfer::model::{LlamaModel, Logits};
use mininfer::sampling::{argmax, Sampler, SamplingParams};
use mininfer::tokenizer::Tokenizer;

fn model_path() -> Option<(PathBuf, PathBuf)> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let m = std::env::var_os("MININFER_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("models/smollm2-360m-instruct-q8_0.gguf"));
    let t = std::env::var_os("MININFER_TOKENIZER")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("models/tokenizer.json"));
    if m.exists() && t.exists() {
        Some((m, t))
    } else {
        eprintln!("SKIP: model files not found");
        None
    }
}

fn max_abs(a: &Tensor, b: &Tensor) -> f32 {
    let a = a.to_device(&Device::Cpu).unwrap();
    let b = b.to_device(&Device::Cpu).unwrap();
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

#[test]
fn metal_matches_cpu_and_incremental_matches_uncached() {
    let Some((m, t)) = model_path() else { return };
    let metal = Device::new_metal(0).expect("a Metal device is required for this test");
    let gpu = LlamaModel::load(&m, &metal).unwrap();
    let cpu = LlamaModel::load(&m, &Device::Cpu).unwrap();
    let tok =
        Tokenizer::load(&t, &mininfer::model::read_gguf_header(&m).unwrap().metadata).unwrap();
    let ids = tok
        .encode(
            &tok.chat_prompt("What is the capital of France?", None)
                .unwrap(),
        )
        .unwrap();

    let mut cg = build_cache(
        CacheKind::Contiguous,
        gpu.kv_geometry(256, DType::F32),
        &metal,
    )
    .unwrap();
    let mut cc = build_cache(
        CacheKind::Contiguous,
        cpu.kv_geometry(256, DType::F32),
        &Device::Cpu,
    )
    .unwrap();
    let lg = gpu
        .forward(&ids, cg.as_mut(), Logits::Last)
        .unwrap()
        .unwrap();
    let lc = cpu
        .forward(&ids, cc.as_mut(), Logits::Last)
        .unwrap()
        .unwrap();
    let d = max_abs(&lg, &lc);
    let (ag, ac) = (
        argmax(&lg.to_vec1().unwrap()),
        argmax(&lc.to_vec1().unwrap()),
    );
    eprintln!("metal vs cpu prefill logits: max |d| = {d:.3}, argmax {ag} vs {ac}");
    assert_eq!(ag, ac);
    assert!(d < 3.0, "{d}");

    // incremental decode on Metal vs the uncached full-sequence path on Metal
    let mut seq = ids.clone();
    let mut l = lg;
    for _ in 0..8 {
        let next = argmax(&l.to_vec1().unwrap());
        seq.push(next);
        l = gpu
            .forward(&[next], cg.as_mut(), Logits::Last)
            .unwrap()
            .unwrap();
    }
    let full = gpu.forward_uncached(&seq).unwrap();
    let d2 = max_abs(&l, &full.get(seq.len() - 1).unwrap());
    eprintln!("metal incremental vs uncached (last pos): max |d| = {d2:.3}");
    assert_eq!(
        argmax(&l.to_vec1().unwrap()),
        argmax(&full.get(seq.len() - 1).unwrap().to_vec1().unwrap())
    );

    // end-to-end answer through a Session on Metal
    let cfg = SessionConfig {
        max_ctx: 256,
        cache: CacheKind::Contiguous,
        kv_dtype: DType::F32,
        prefill_chunk: 512,
        reuse_prefix: false,
        kvx_pool_contexts: 2,
    };
    let answer = |model: &LlamaModel| {
        let mut s = Session::new(model, cfg).unwrap();
        let mut sampler = Sampler::new(SamplingParams::default());
        s.generate(&ids, 32, &mut sampler, |_| Ok(true), |t| tok.is_stop(t))
            .unwrap()
            .0
    };
    let (out, out_cpu) = (answer(&gpu), answer(&cpu));
    let text = tok.decode(&out).unwrap();
    eprintln!("metal answer: {text:?}");
    // Model-independent: Metal and CPU greedy answers agree (quantized-mode rule used across the
    // suite: CPU int8 activation noise may flip a later near-tie, so >= 8 leading tokens).
    let same = out.iter().zip(&out_cpu).take_while(|(a, b)| a == b).count();
    eprintln!(
        "metal vs cpu greedy: first {same}/{} tokens identical",
        out.len()
    );
    assert!(same >= 8.min(out.len()), "{same}");
    // Model-specific sanity check, only for the reference Q8_0 file the suite was written for
    // (a Q4_K_M requantization of it answers this prompt with a refusal on every engine,
    // llama.cpp included; docs/experiment-log.md E16).
    const REFERENCE_Q8_0: &str = "48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201";
    if mininfer::sysinfo::sha256_file(&m).unwrap() == REFERENCE_Q8_0 {
        assert!(text.contains("Paris"), "{text}");
    }
}

/// Batched decode on Metal (one forward for several sequences at different positions, fused
/// SDPA decode per sequence) against single-sequence Metal decode of the same tokens.
#[test]
fn metal_batched_decode_matches_single_sequence() {
    let Some((m, t)) = model_path() else { return };
    let metal = Device::new_metal(0).expect("a Metal device is required for this test");
    let gpu = LlamaModel::load(&m, &metal).unwrap();
    let tok =
        Tokenizer::load(&t, &mininfer::model::read_gguf_header(&m).unwrap().metadata).unwrap();
    let prompts: Vec<Vec<u32>> = [
        "Hi",
        "Name three rivers in Europe.",
        "What is two plus two?",
    ]
    .iter()
    .map(|q| tok.encode(&tok.chat_prompt(q, None).unwrap()).unwrap())
    .collect();
    let geom = gpu.kv_geometry(128, DType::F32);
    let mut batch: Vec<Box<dyn mininfer::kv_cache::KvCache>> = Vec::new();
    let mut single: Vec<Box<dyn mininfer::kv_cache::KvCache>> = Vec::new();
    let mut toks = Vec::new();
    for p in &prompts {
        let mut a = build_cache(CacheKind::Contiguous, geom, &metal).unwrap();
        let mut b = build_cache(CacheKind::Contiguous, geom, &metal).unwrap();
        let l = gpu.forward(p, a.as_mut(), Logits::Last).unwrap().unwrap();
        gpu.forward(p, b.as_mut(), Logits::Last).unwrap();
        toks.push(argmax(
            &l.to_device(&Device::Cpu).unwrap().to_vec1::<f32>().unwrap(),
        ));
        batch.push(a);
        single.push(b);
    }
    let fused_before = gpu.fused_decode_calls();
    let out = {
        let mut refs: Vec<&mut (dyn mininfer::kv_cache::KvCache + 'static)> =
            batch.iter_mut().map(|c| c.as_mut()).collect();
        gpu.forward_decode_batch(&toks, &mut refs).unwrap()
    };
    // every sequence's every layer took the fused Metal decode kernel
    assert_eq!(
        gpu.fused_decode_calls() - fused_before,
        prompts.len() * gpu.cfg.n_layer
    );
    let mut worst = 0f32;
    for (i, c) in single.iter_mut().enumerate() {
        let l = gpu
            .forward(&[toks[i]], c.as_mut(), Logits::Last)
            .unwrap()
            .unwrap();
        worst = worst.max(max_abs(&l, &out.get(i).unwrap()));
    }
    eprintln!("Metal batched vs single decode logits: max abs {worst:.3e}");
    // same kernels on the same device; quantized matmul over 3 rows vs 1 row may differ in
    // accumulation order, so allow the quantized-mode bound used across this suite
    assert!(worst <= 3.0, "{worst}");
}
