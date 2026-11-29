//! Fused Metal SDPA prefill path (s > 1) vs the matmul reference (only with `--features metal`).
//! Fails rather than skips without a Metal device; model tests skip only without model files.
#![cfg(feature = "metal")]

use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use mininfer::generate::{Session, SessionConfig};
use mininfer::kv_cache::{build_cache, CacheKind, ContiguousKvCache, KvCache, KvGeometry};
use mininfer::model::{
    causal_mask, in_kernel_causal_is_safe, LlamaModel, Logits, PrefillAttention,
};
use mininfer::sampling::{argmax, Sampler, SamplingParams};
use mininfer::tokenizer::Tokenizer;

fn metal() -> Device {
    Device::new_metal(0).expect("a Metal device is required for this test")
}

fn max_abs(a: &Tensor, b: &Tensor) -> f32 {
    let f = |t: &Tensor| {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
    };
    (f(a) - f(b))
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

fn rows(t: &Tensor) -> Vec<Vec<f32>> {
    let t = t.to_device(&Device::Cpu).unwrap();
    if t.rank() == 1 {
        vec![t.to_vec1().unwrap()]
    } else {
        t.to_vec2().unwrap()
    }
}

/// Top-1 minus top-2 logit.
fn margin(l: &[f32]) -> f32 {
    let mut v = l.to_vec();
    v.sort_by(|a, b| b.total_cmp(a));
    v[0] - v[1]
}

/// Compare two logit tensors (`(vocab,)` or `(s, vocab)`): max |d| and the margins of any
/// rows whose argmax differs.
fn compare(a: &Tensor, b: &Tensor) -> (f32, Vec<f32>) {
    let d = max_abs(a, b);
    let ties = rows(a)
        .iter()
        .zip(rows(b).iter())
        .filter(|(x, y)| argmax(x) != argmax(y))
        .map(|(x, _)| margin(x))
        .collect();
    (d, ties)
}

/// Op level, SmolLM2 geometry (5 kv heads x 3 groups, d = 64), on the strided prefix views of
/// MiniInfer's preallocated cache: fused full SDPA with in-kernel causal masking must equal
/// (a) MiniInfer's grouped matmul + `causal_mask(s, offset)` and (b) the same kernel given the
/// explicitly expanded additive mask `(1, H, s, offset + s)` (a broadcast view of the
/// `(s, L)` mask, so causal meaning is unchanged). Shapes cover full prefill (offset 0),
/// chunks after a nonzero offset, block-aligned and unaligned q/k lengths, f32 and f16.
#[test]
fn sdpa_full_on_cache_views_equals_grouped_matmul() {
    let dev = metal();
    let (kvh, g, d, max_ctx) = (5usize, 3usize, 64usize, 2048usize);
    let h = kvh * g;
    let scale = 1.0 / (d as f64).sqrt();
    let cases = [
        (2usize, 0usize),
        (7, 0),
        (32, 0),
        (64, 0),
        (100, 0),
        (512, 0),
        (2, 5),
        (33, 512),
        (512, 512),
        (100, 1000),
        (512, 1472),
        (64, 1984),
        // unaligned q with block-aligned k: Candle's in-kernel causal masking is wrong here
        // (see `in_kernel_causal_is_safe`); MiniInfer passes the expanded mask instead
        (100, 700),
        (4, 28),
        (76, 948),
        (2, 30),
    ];
    let (mut unsafe_seen, mut wrong_unsafe) = (0, 0);
    for dtype in [DType::F32, DType::F16] {
        let tol = if dtype == DType::F32 { 1e-4 } else { 1e-2 };
        for &(s, off) in &cases {
            let geom = KvGeometry {
                n_layer: 1,
                n_kv_head: kvh,
                head_dim: d,
                max_ctx,
                dtype,
            };
            let mut cache = ContiguousKvCache::with_layout(geom, &dev, false).unwrap();
            let l = off + s;
            let kall = Tensor::randn(0f32, 1., (kvh, l, d), &dev).unwrap();
            let vall = Tensor::randn(0f32, 1., (kvh, l, d), &dev).unwrap();
            if off > 0 {
                cache.begin_step(&vec![0u32; off]).unwrap();
                cache
                    .append(
                        0,
                        &kall.narrow(1, 0, off).unwrap().contiguous().unwrap(),
                        &vall.narrow(1, 0, off).unwrap().contiguous().unwrap(),
                    )
                    .unwrap();
                cache.commit(off).unwrap();
            }
            cache.begin_step(&vec![0u32; s]).unwrap();
            let view = cache
                .append(
                    0,
                    &kall.narrow(1, off, s).unwrap().contiguous().unwrap(),
                    &vall.narrow(1, off, s).unwrap().contiguous().unwrap(),
                )
                .unwrap()
                .dense()
                .unwrap();
            assert_eq!(view.k.dims(), &[kvh, l, d]);
            assert_eq!(
                view.k.layout().stride(),
                &[max_ctx * d, d, 1],
                "strided view"
            );
            let q = Tensor::randn(0f32, 1., (1, h, s, d), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let k4 = view.k.unsqueeze(0).unwrap();
            let v4 = view.v.unsqueeze(0).unwrap();
            let fused = candle_nn::ops::sdpa(&q, &k4, &v4, None, true, scale as f32, 1.0).unwrap();
            // (b) explicit expanded mask, same meaning as MiniInfer's (s, L) causal mask
            let m2 = causal_mask(s, off, &dev).unwrap();
            let m4 = m2
                .to_dtype(dtype)
                .unwrap()
                .reshape((1, 1, s, l))
                .unwrap()
                .broadcast_as((1, h, s, l))
                .unwrap();
            let masked =
                candle_nn::ops::sdpa(&q, &k4, &v4, Some(&m4), false, scale as f32, 1.0).unwrap();
            // (a) reference: grouped matmul in f32, mask (s, L) broadcast over (kvh, g)
            let kf = view.k.to_dtype(DType::F32).unwrap();
            let vf = view.v.to_dtype(DType::F32).unwrap();
            let qg = q
                .to_dtype(DType::F32)
                .unwrap()
                .reshape((kvh, g * s, d))
                .unwrap();
            let att = (qg.matmul(&kf.t().unwrap()).unwrap() * scale)
                .unwrap()
                .reshape((kvh, g, s, l))
                .unwrap()
                .broadcast_add(&m2)
                .unwrap();
            let att = candle_nn::ops::softmax_last_dim(&att)
                .unwrap()
                .reshape((kvh, g * s, l))
                .unwrap();
            let reference = att.matmul(&vf).unwrap().reshape((1, h, s, d)).unwrap();
            let (d1, d2) = (max_abs(&fused, &reference), max_abs(&masked, &reference));
            let safe = in_kernel_causal_is_safe(s, l, d);
            eprintln!(
                "{dtype:?} s={s:4} offset={off:4} in-kernel causal {}: |causal - grouped| = {d1:.2e}, |expanded mask - grouped| = {d2:.2e}",
                if safe { "safe  " } else { "UNSAFE" }
            );
            // the expanded mask is exact everywhere; the in-kernel causal path wherever the
            // predicate says so (the model uses exactly this choice)
            assert!(d2 < tol, "{dtype:?} s={s} off={off}: expanded mask {d2}");
            if safe {
                assert!(d1 < tol, "{dtype:?} s={s} off={off}: in-kernel causal {d1}");
            } else {
                unsafe_seen += 1;
                if d1 > 1e-2 {
                    wrong_unsafe += 1;
                }
            }
        }
    }
    eprintln!("in-kernel causal wrong on {wrong_unsafe}/{unsafe_seen} predicted-unsafe cases");
    assert!(unsafe_seen > 0, "the unsafe shape class is exercised");
    // predicate spot checks (d = 64: BQ = BK = 32)
    assert!(!in_kernel_causal_is_safe(100, 800, 64));
    assert!(!in_kernel_causal_is_safe(100, 1100, 64)); // conservative: kernel happens to be right here
    assert!(in_kernel_causal_is_safe(64, 1100, 64));
    assert!(in_kernel_causal_is_safe(512, 512, 64));
    assert!(in_kernel_causal_is_safe(448, 1984, 64));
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
    let body = tok
        .encode("Caches keep recently used data close to the core so that later accesses avoid main memory. ")
        .unwrap();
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

fn models(m: &Path, dev: &Device) -> (LlamaModel, LlamaModel) {
    let plain = LlamaModel::load(m, dev).unwrap();
    plain
        .set_prefill_attention(PrefillAttention::Matmul)
        .unwrap();
    let fused = LlamaModel::load(m, dev).unwrap();
    fused
        .set_prefill_attention(PrefillAttention::MetalSdpa)
        .unwrap();
    // decode attention stays at its per-device default in both; only prefill differs
    assert_eq!(plain.decode_attention(), fused.decode_attention());
    (plain, fused)
}

/// Model level, teacher forced: identical tokens through both prefill paths, chunk by chunk,
/// including chunks after a nonzero cache offset, f32 and f16 KV. Bounds follow the decode
/// SDPA suite: f32 max |dlogit| < 0.1, f16 < 0.5, argmax agreement except at near-ties
/// (top-2 margin < 0.1). f32 is also checked against the uncached full-sequence reference.
#[test]
fn fused_prefill_matches_matmul_prefill_full_and_chunked() {
    let Some((m, t)) = model_files() else { return };
    let dev = metal();
    let (plain, fused) = models(&m, &dev);
    let tok =
        Tokenizer::load(&t, &mininfer::model::read_gguf_header(&m).unwrap().metadata).unwrap();
    let nl = plain.cfg.n_layer;
    // (prompt length, chunk size, logits for every position?)
    let cases = [
        (48usize, 48usize, true), // full prefill, single chunk, every position
        (200, 64, true),          // 4 chunks at offsets 0/64/128/192, every position
        (1100, 512, false),       // 512 + 512 + 76 (last chunk unaligned, offset 1024)
        (1984, 512, false),       // benchmark shape: 3 x 512 + 448
        (1500, 100, false),       // small chunks, many offsets
    ];
    for &(n, chunk, all) in &cases {
        let ids = long_prompt(&tok, n);
        for dtype in [DType::F32, DType::F16] {
            let geom = plain.kv_geometry(n + 1, dtype);
            let mut ca = build_cache(CacheKind::Contiguous, geom, &dev).unwrap();
            let mut cb = build_cache(CacheKind::Contiguous, geom, &dev).unwrap();
            let calls0 = fused.fused_prefill_calls();
            let (mut worst, mut ties, mut nchunks) = (0f32, Vec::new(), 0);
            let mode = if all { Logits::All } else { Logits::Last };
            let mut last_b = None;
            for c in ids.chunks(chunk) {
                let la = plain.forward(c, ca.as_mut(), mode).unwrap().unwrap();
                let lb = fused.forward(c, cb.as_mut(), mode).unwrap().unwrap();
                let (d, t) = compare(&la, &lb);
                worst = worst.max(d);
                ties.extend(t);
                nchunks += 1;
                last_b = Some(lb);
            }
            let expect_calls = ids.chunks(chunk).filter(|c| c.len() > 1).count() * nl;
            assert_eq!(
                fused.fused_prefill_calls() - calls0,
                expect_calls,
                "fused kernel ran every multi-token layer-step"
            );
            assert_eq!(
                plain.fused_prefill_calls(),
                0,
                "baseline never runs the fused path"
            );
            eprintln!(
                "n={n} chunk={chunk} ({nchunks} chunks) {dtype:?}: fused vs matmul prefill max |dlogit| = {worst:.2e}, argmax disagreements at margins {ties:?}"
            );
            let tol = if dtype == DType::F32 { 0.1 } else { 0.5 };
            assert!(worst < tol, "{worst}");
            assert!(ties.iter().all(|&m| m < 0.1), "{ties:?}");
            if dtype == DType::F32 && n <= 1100 {
                let full = plain.forward_uncached(&ids).unwrap();
                let r = full.get(n - 1).unwrap();
                let lb = last_b.unwrap();
                let f = if all {
                    lb.get(lb.dim(0).unwrap() - 1).unwrap()
                } else {
                    lb
                };
                let (d, t) = compare(&f, &r);
                eprintln!("n={n} chunk={chunk}: fused prefill last position vs uncached reference max |dlogit| = {d:.2e}");
                assert!(d < 0.1, "{d}");
                assert!(t.is_empty(), "argmax differs from the uncached reference");
            }
        }
    }
}

/// End to end: greedy generation through a Session (chunk 512) is the same with both prefill
/// paths, f32 and f16 KV, short and long prompts.
#[test]
fn fused_prefill_greedy_tokens_agree() {
    let Some((m, t)) = model_files() else { return };
    let dev = metal();
    let (plain, fused) = models(&m, &dev);
    let tok =
        Tokenizer::load(&t, &mininfer::model::read_gguf_header(&m).unwrap().metadata).unwrap();
    let short = tok
        .encode(
            &tok.chat_prompt(
                "What is the capital of France? Answer in one sentence.",
                None,
            )
            .unwrap(),
        )
        .unwrap();
    let long = long_prompt(&tok, 1500);
    for kv_dtype in [DType::F32, DType::F16] {
        let cfg = SessionConfig {
            max_ctx: 2048,
            cache: CacheKind::Contiguous,
            kv_dtype,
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
        let c0 = fused.fused_prefill_calls();
        let (a, b) = (gen(&plain, &short), gen(&fused, &short));
        assert!(fused.fused_prefill_calls() > c0);
        eprintln!("{kv_dtype:?} short: {:?}", tok.decode(&b).unwrap());
        assert_eq!(a, b);
        let (a, b) = (gen(&plain, &long), gen(&fused, &long));
        let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
        eprintln!(
            "{kv_dtype:?} long (1500): first {same}/{} greedy tokens identical",
            a.len()
        );
        assert_eq!(a, b);
    }
}

/// Gating: CPU refuses the fused prefill and never runs it; single-token steps never use it;
/// a K layout the kernel cannot index falls back.
#[test]
fn fused_prefill_is_gated() {
    let Some((m, _)) = model_files() else { return };
    let cpu = LlamaModel::load(&m, &Device::Cpu).unwrap();
    assert_eq!(
        cpu.prefill_attention(),
        PrefillAttention::default_for(&Device::Cpu)
    );
    assert_eq!(cpu.prefill_attention(), PrefillAttention::Matmul);
    assert!(cpu
        .set_prefill_attention(PrefillAttention::MetalSdpa)
        .is_err());
    // Metal default is the fused prefill (E14); matmul stays selectable
    assert_eq!(
        LlamaModel::load(&m, &metal()).unwrap().prefill_attention(),
        PrefillAttention::MetalSdpa
    );
    let mut cc = build_cache(
        CacheKind::Contiguous,
        cpu.kv_geometry(16, DType::F32),
        &Device::Cpu,
    )
    .unwrap();
    cpu.forward(&[1, 2, 3], cc.as_mut(), Logits::Last).unwrap();
    assert_eq!(cpu.fused_prefill_calls(), 0);

    let dev = metal();
    let fused = LlamaModel::load(&m, &dev).unwrap();
    fused
        .set_prefill_attention(PrefillAttention::MetalSdpa)
        .unwrap();
    let mut c = build_cache(
        CacheKind::Contiguous,
        fused.kv_geometry(16, DType::F32),
        &dev,
    )
    .unwrap();
    fused.forward(&[1, 2, 3], c.as_mut(), Logits::Last).unwrap();
    assert_eq!(fused.fused_prefill_calls(), fused.cfg.n_layer);
    fused.forward(&[4], c.as_mut(), Logits::Last).unwrap();
    assert_eq!(
        fused.fused_prefill_calls(),
        fused.cfg.n_layer,
        "decode steps never use it"
    );
    let before = fused.fused_prefill_calls();
    let mut ct =
        ContiguousKvCache::with_layout(fused.kv_geometry(16, DType::F32), &dev, true).unwrap();
    let _ = fused.forward(&[1, 2, 3], &mut ct, Logits::Last); // matmul may reject this view (E9)
    assert_eq!(
        fused.fused_prefill_calls(),
        before,
        "transposed K falls back"
    );
}
