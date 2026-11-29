//! Fused Metal SDPA decode path vs the matmul reference (only with `--features metal`).
//! Fails rather than skips without a Metal device; model tests skip only without model files.
#![cfg(feature = "metal")]

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use mininfer::generate::{Session, SessionConfig};
use mininfer::kv_cache::{build_cache, CacheKind, ContiguousKvCache, KvCache};
use mininfer::model::{DecodeAttention, LlamaModel, Logits};
use mininfer::sampling::{argmax, Sampler, SamplingParams};
use mininfer::tokenizer::Tokenizer;

fn metal() -> Device {
    Device::new_metal(0).expect("a Metal device is required for this test")
}

fn max_abs(a: &Tensor, b: &Tensor) -> f32 {
    let a = a
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    let b = b
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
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

fn vec1(t: &Tensor) -> Vec<f32> {
    t.to_device(&Device::Cpu).unwrap().to_vec1().unwrap()
}

/// Top-1 minus top-2 logit.
fn margin(l: &[f32]) -> f32 {
    let mut v = l.to_vec();
    v.sort_by(|a, b| b.total_cmp(a));
    v[0] - v[1]
}

/// Op level, SmolLM2 geometry (5 kv heads x 3 groups, d = 64): the fused kernel reading the
/// strided prefix views of MiniInfer's preallocated cache must equal grouped-matmul attention,
/// for lengths below and above Candle's two-pass threshold (1024 keys).
#[test]
fn sdpa_on_cache_views_equals_grouped_matmul() {
    let dev = metal();
    let (kvh, g, d, max_ctx) = (5usize, 3usize, 64usize, 2048usize);
    let geom = mininfer::kv_cache::KvGeometry {
        n_layer: 1,
        n_kv_head: kvh,
        head_dim: d,
        max_ctx,
        dtype: DType::F32,
    };
    for &l in &[1usize, 7, 1023, 1024, 1500, 2048] {
        let mut cache = ContiguousKvCache::with_layout(geom, &dev, false).unwrap();
        let k = Tensor::randn(0f32, 1., (kvh, l, d), &dev).unwrap();
        let v = Tensor::randn(0f32, 1., (kvh, l, d), &dev).unwrap();
        let view = cache.append(0, &k, &v).unwrap().dense().unwrap();
        assert_eq!(
            view.k.layout().stride(),
            &[max_ctx * d, d, 1],
            "cache view is strided, not a copy"
        );
        let q = Tensor::randn(0f32, 1., (1, kvh * g, 1, d), &dev).unwrap();
        let scale = 1.0 / (d as f64).sqrt();
        let fused = candle_nn::ops::sdpa(
            &q,
            &view.k.unsqueeze(0).unwrap(),
            &view.v.unsqueeze(0).unwrap(),
            None,
            false,
            scale as f32,
            1.0,
        )
        .unwrap();
        // reference: MiniInfer's grouped matmul (head h -> kv head h / g)
        let qg = q.reshape((kvh, g, d)).unwrap();
        let att = (qg.matmul(&view.k_t().unwrap()).unwrap() * scale).unwrap();
        let att = candle_nn::ops::softmax_last_dim(&att).unwrap();
        let reference = att
            .matmul(&view.v)
            .unwrap()
            .reshape((1, kvh * g, 1, d))
            .unwrap();
        // and the explicitly replicated form, to pin the GQA mapping independently
        let idx = Tensor::new(
            (0..kvh * g)
                .map(|h| (h / g) as u32)
                .collect::<Vec<_>>()
                .as_slice(),
            &dev,
        )
        .unwrap();
        let kr = view.k.contiguous().unwrap().index_select(&idx, 0).unwrap();
        let vr = view.v.contiguous().unwrap().index_select(&idx, 0).unwrap();
        let att2 = (q.squeeze(0).unwrap().matmul(&kr.t().unwrap()).unwrap() * scale).unwrap();
        let rep = candle_nn::ops::softmax_last_dim(&att2)
            .unwrap()
            .matmul(&vr)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let (d1, d2) = (max_abs(&fused, &reference), max_abs(&fused, &rep));
        eprintln!("L={l:5}: |fused - grouped| = {d1:.2e}, |fused - replicated| = {d2:.2e}");
        assert!(d1 < 1e-4 && d2 < 1e-4, "L={l}: {d1} {d2}");
    }
}

fn model_files() -> Option<(PathBuf, PathBuf)> {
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

fn long_prompt(tok: &Tokenizer, n: usize) -> Vec<u32> {
    let body = tok.encode("Caches keep recently used data close to the core so that later accesses avoid main memory. ").unwrap();
    let mut ids = tok
        .encode(
            &tok.chat_prompt("Summarise the following notes.", None)
                .unwrap(),
        )
        .unwrap();
    while ids.len() < n {
        ids.extend_from_slice(&body);
    }
    ids.truncate(n);
    ids
}

/// Model level: identical token sequence fed to both paths (teacher forcing), per decode step.
/// Both run on Metal in f32 (Metal's quantized matmul does not quantize activations), so they
/// differ only in reduction order. Bound: max |dlogit| < 0.1 (the existing Metal
/// incremental-vs-uncached check measured 0.012) and argmax agreement except at near-ties
/// (top-2 margin < 0.1), as elsewhere in the suite.
#[test]
fn fused_decode_matches_matmul_decode_and_uncached_reference() {
    let Some((m, t)) = model_files() else { return };
    let dev = metal();
    let fused = LlamaModel::load(&m, &dev).unwrap();
    fused
        .set_decode_attention(DecodeAttention::MetalSdpa)
        .unwrap();
    let plain = LlamaModel::load(&m, &dev).unwrap();
    // the reference arm; Metal's default is now MetalSdpa
    plain.set_decode_attention(DecodeAttention::Matmul).unwrap();
    let tok =
        Tokenizer::load(&t, &mininfer::model::read_gguf_header(&m).unwrap().metadata).unwrap();

    for &(n, steps) in &[(48usize, 16usize), (1100, 12)] {
        let ids = long_prompt(&tok, n);
        for dtype in [DType::F32, DType::F16] {
            let geom = plain.kv_geometry(n + steps + 1, dtype);
            let mut ca = build_cache(CacheKind::Contiguous, geom, &dev).unwrap();
            let mut cb = build_cache(CacheKind::Contiguous, geom, &dev).unwrap();
            let la = plain
                .forward(&ids, ca.as_mut(), Logits::Last)
                .unwrap()
                .unwrap();
            let lb = fused
                .forward(&ids, cb.as_mut(), Logits::Last)
                .unwrap()
                .unwrap();
            assert_eq!(
                max_abs(&la, &lb),
                0.0,
                "both arms share the same (default) prefill path; only decode differs"
            );
            let calls0 = fused.fused_decode_calls();
            let (mut worst, mut seq, mut l) = (0f32, ids.clone(), la);
            let mut ties = Vec::new();
            for _ in 0..steps {
                let next = argmax(&vec1(&l));
                seq.push(next);
                let a = plain
                    .forward(&[next], ca.as_mut(), Logits::Last)
                    .unwrap()
                    .unwrap();
                let b = fused
                    .forward(&[next], cb.as_mut(), Logits::Last)
                    .unwrap()
                    .unwrap();
                worst = worst.max(max_abs(&a, &b));
                let (va, vb) = (vec1(&a), vec1(&b));
                if argmax(&va) != argmax(&vb) {
                    ties.push(margin(&va));
                }
                l = a;
            }
            assert_eq!(
                fused.fused_decode_calls() - calls0,
                steps * fused.cfg.n_layer,
                "fused kernel ran every decode layer-step"
            );
            eprintln!("n={n} {dtype:?}: fused vs matmul decode max |dlogit| = {worst:.2e}, argmax disagreements at margins {ties:?}");
            let tol = if dtype == DType::F32 { 0.1 } else { 0.5 };
            assert!(worst < tol, "{worst}");
            assert!(ties.iter().all(|&m| m < 0.1), "{ties:?}");
            if dtype == DType::F32 {
                // last fused step vs the uncached full-sequence reference
                let full = plain.forward_uncached(&seq[..seq.len() - 1]).unwrap();
                let r = full.get(seq.len() - 2).unwrap();
                let mut cc = build_cache(
                    CacheKind::Contiguous,
                    plain.kv_geometry(n + steps + 1, dtype),
                    &dev,
                )
                .unwrap();
                fused
                    .forward(&seq[..seq.len() - 2], cc.as_mut(), Logits::None)
                    .unwrap();
                let f = fused
                    .forward(
                        &seq[seq.len() - 2..seq.len() - 1],
                        cc.as_mut(),
                        Logits::Last,
                    )
                    .unwrap()
                    .unwrap();
                let d = max_abs(&f, &r);
                eprintln!("n={n}: fused decode vs uncached reference max |dlogit| = {d:.2e}");
                assert!(d < 0.1, "{d}");
                assert_eq!(argmax(&vec1(&f)), argmax(&vec1(&r)));
            }
        }
    }
}

/// End to end: greedy generation through a Session is the same with both paths.
#[test]
fn fused_decode_greedy_tokens_agree() {
    let Some((m, t)) = model_files() else { return };
    let dev = metal();
    let fused = LlamaModel::load(&m, &dev).unwrap();
    fused
        .set_decode_attention(DecodeAttention::MetalSdpa)
        .unwrap();
    let plain = LlamaModel::load(&m, &dev).unwrap();
    // the reference arm; Metal's default is now MetalSdpa
    plain.set_decode_attention(DecodeAttention::Matmul).unwrap();
    let tok =
        Tokenizer::load(&t, &mininfer::model::read_gguf_header(&m).unwrap().metadata).unwrap();
    let cfg = SessionConfig {
        max_ctx: 2048,
        cache: CacheKind::Contiguous,
        kv_dtype: DType::F32,
        prefill_chunk: 512,
        reuse_prefix: false,
        kvx_pool_contexts: 2,
    };
    let gen = |model: &LlamaModel, ids: &[u32]| {
        let mut s = Session::new(model, cfg).unwrap();
        s.generate(
            ids,
            48,
            &mut Sampler::new(SamplingParams::default()),
            |_| Ok(true),
            |t| tok.is_stop(t),
        )
        .unwrap()
        .0
    };
    let short = tok
        .encode(
            &tok.chat_prompt(
                "What is the capital of France? Answer in one sentence.",
                None,
            )
            .unwrap(),
        )
        .unwrap();
    let (a, b) = (gen(&plain, &short), gen(&fused, &short));
    eprintln!("short: {:?}", tok.decode(&b).unwrap());
    assert_eq!(a, b);
    let long = long_prompt(&tok, 1500);
    let (a, b) = (gen(&plain, &long), gen(&fused, &long));
    let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    eprintln!(
        "long (1500): first {same}/{} greedy tokens identical",
        a.len()
    );
    assert_eq!(a, b);
}

/// The fused path never runs on CPU and is refused there; with Matmul selected it never runs.
#[test]
fn fused_path_is_gated() {
    let Some((m, _)) = model_files() else { return };
    let cpu = LlamaModel::load(&m, &Device::Cpu).unwrap();
    // per-device defaults: matmul on CPU (unchanged), fused on Metal
    assert_eq!(cpu.decode_attention(), DecodeAttention::Matmul);
    assert_eq!(
        LlamaModel::load(&m, &metal()).unwrap().decode_attention(),
        DecodeAttention::MetalSdpa
    );
    let mut cc = build_cache(
        CacheKind::Contiguous,
        cpu.kv_geometry(16, DType::F32),
        &Device::Cpu,
    )
    .unwrap();
    cpu.forward(&[1, 2, 3], cc.as_mut(), Logits::Last).unwrap();
    cpu.forward(&[4], cc.as_mut(), Logits::Last).unwrap();
    assert_eq!(
        cpu.fused_decode_calls(),
        0,
        "CPU never runs the fused kernel"
    );
    assert!(cpu
        .set_decode_attention(DecodeAttention::MetalSdpa)
        .is_err());
    let dev = metal();
    let plain = LlamaModel::load(&m, &dev).unwrap();
    // the reference arm; Metal's default is now MetalSdpa
    plain.set_decode_attention(DecodeAttention::Matmul).unwrap();
    let mut c = build_cache(
        CacheKind::Contiguous,
        plain.kv_geometry(16, DType::F32),
        &dev,
    )
    .unwrap();
    plain.forward(&[1, 2, 3], c.as_mut(), Logits::Last).unwrap();
    plain.forward(&[4], c.as_mut(), Logits::Last).unwrap();
    assert_eq!(plain.fused_decode_calls(), 0);
    // a cache whose K view the kernel cannot index (transposed K) falls back to matmul
    let fused = LlamaModel::load(&m, &dev).unwrap();
    fused
        .set_decode_attention(DecodeAttention::MetalSdpa)
        .unwrap();
    let mut ct =
        ContiguousKvCache::with_layout(fused.kv_geometry(16, DType::F32), &dev, true).unwrap();
    // (on Metal even the prefill matmul rejects this view, experiment log E9; ignore results)
    let _ = fused.forward(&[1, 2, 3], &mut ct, Logits::Last);
    let r = fused.forward(&[4], &mut ct, Logits::Last);
    // Candle's Metal matmul rejects the transposed view (experiment log E9); either way the
    // fused kernel must not have been used on a layout it cannot index.
    assert_eq!(
        fused.fused_decode_calls(),
        0,
        "fallback taken (matmul result: {:?})",
        r.as_ref().map(|_| ()).map_err(|e| e.to_string())
    );
}
