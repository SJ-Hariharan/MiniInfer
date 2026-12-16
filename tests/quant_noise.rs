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

/// Contiguous cache whose `append` stores K/V after an int8 absmax round trip in groups of
/// `group` values along head_dim (`group == head_dim`: KVCacheX's int8-absmax-token-head, the
/// format of `--kv-dtype int8`; 32: the granularity of llama.cpp's q8_0, with f32 scales here).
/// Same arithmetic as `QuantizedKvStorage::quantize_into`: s = max|x| / 127,
/// q = clamp(round(x * (127 / max|x|)), -127, 127), x' = q * s; all-zero groups stay zero.
struct FakeInt8 {
    inner: Box<dyn KvCache>,
    group: usize,
    /// Positions below this are stored unquantized (attention-sink protection).
    keep_first: usize,
}

impl FakeInt8 {
    fn round_trip(&self, x: &candle_core::Tensor) -> candle_core::Tensor {
        let dims = x.dims().to_vec();
        let (s, hd) = (dims[1], dims[2]);
        let pos0 = self.inner.len();
        let mut v = x
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for (gi, g) in v.chunks_mut(self.group).enumerate() {
            // Element index gi * group lies at position pos0 + (index / hd) % s.
            if pos0 + (gi * self.group / hd) % s < self.keep_first {
                continue;
            }
            let amax = g.iter().fold(0f32, |m, x| m.max(x.abs()));
            if amax == 0.0 {
                continue;
            }
            let (inv, s) = (127.0 / amax, amax / 127.0);
            for x in g.iter_mut() {
                *x = (*x * inv).round().clamp(-127.0, 127.0) * s;
            }
        }
        candle_core::Tensor::from_vec(v, dims, x.device())
            .unwrap()
            .to_dtype(x.dtype())
            .unwrap()
    }
}

impl KvCache for FakeInt8 {
    fn geometry(&self) -> mininfer::kv_cache::KvGeometry {
        self.inner.geometry()
    }
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn append(
        &mut self,
        layer: usize,
        k: &candle_core::Tensor,
        v: &candle_core::Tensor,
    ) -> mininfer::error::Result<mininfer::kv_cache::KvAccess> {
        let (k, v) = (self.round_trip(k), self.round_trip(v));
        self.inner.append(layer, &k, &v)
    }
    fn attend(
        &mut self,
        layer: usize,
        q: &candle_core::Tensor,
        scale: f32,
    ) -> mininfer::error::Result<candle_core::Tensor> {
        self.inner.attend(layer, q, scale)
    }
    fn commit(&mut self, s: usize) -> mininfer::error::Result<()> {
        self.inner.commit(s)
    }
    fn truncate(&mut self, len: usize) -> mininfer::error::Result<()> {
        self.inner.truncate(len)
    }
    fn allocated_bytes(&self) -> usize {
        self.inner.allocated_bytes()
    }
    fn name(&self) -> &'static str {
        "fake-int8"
    }
}

/// E52: how far int8 K/V moves the logits, on the CPU, isolated from any CUDA kernel: the
/// prompts and forced tokens of `tests/cuda.rs::cuda_int8_kv_cache_matches_f16_cache` (whose
/// fixed bound is 3.0 logits), f32 K/V as the reference, both weight modes, two group sizes.
/// Prints everything; asserts only finiteness (this is a measurement of the format).
#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored --nocapture"]
fn int8_kv_codec_error_on_the_cpu() {
    let (m, t) = common::model_paths();
    let tok =
        Tokenizer::load(&t, &mininfer::model::read_gguf_header(&m).unwrap().metadata).unwrap();
    let ids = tok
        .encode(
            &tok.chat_prompt(&"Describe the water cycle in detail. ".repeat(20), None)
                .unwrap(),
        )
        .unwrap();
    for exact in [false, true] {
        let model = LlamaModel::load_with(
            &m,
            &Device::Cpu,
            LoadOptions {
                exact_weights: exact,
                ..LoadOptions::default()
            },
        )
        .unwrap();
        let hd = model.cfg.head_dim;
        for n in [1usize, 17, 130] {
            let p = &ids[..n];
            let geom = model.kv_geometry(n + 17, DType::F32);
            let mut c = build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap();
            let mut l = model.forward(p, c.as_mut(), Logits::Last).unwrap().unwrap();
            let mut toks = Vec::new();
            for _ in 0..16 {
                let tk = argmax(&l.to_vec1::<f32>().unwrap());
                toks.push(tk);
                l = model
                    .forward(&[tk], c.as_mut(), Logits::Last)
                    .unwrap()
                    .unwrap();
            }
            let mut base = build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap();
            let want = forced(&model, base.as_mut(), p, &toks);
            for (group, keep_first) in [(hd, 0), (32, 0), (hd, 4)] {
                let mut fq = FakeInt8 {
                    inner: build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap(),
                    group,
                    keep_first,
                };
                let got = forced(&model, &mut fq, p, &toks);
                let per_step: Vec<f32> = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| {
                        assert!(a.iter().all(|x| x.is_finite()));
                        a.iter()
                            .zip(b)
                            .map(|(u, v)| (u - v).abs())
                            .fold(0f32, f32::max)
                    })
                    .collect();
                let flips: Vec<(usize, f32)> = got
                    .iter()
                    .zip(&want)
                    .enumerate()
                    .filter(|(_, (a, b))| argmax(a) != argmax(b))
                    .map(|(s, (_, b))| (s, margin(b)))
                    .collect();
                eprintln!(
                    "{} weights, prompt {n}, int8 group {group}, first {keep_first} exact: max |dlogit| {:.3}; per step {per_step:.2?}; flips (step, margin) {flips:?}",
                    if exact { "exact" } else { "Q8_0" },
                    per_step.iter().copied().fold(0f32, f32::max)
                );
            }
        }
    }
}

/// Contiguous cache that stores K/V unchanged and records, for every appended (layer, kv head,
/// position) vector, the relative L2 error of the int8-absmax-token-head round trip and the
/// vector's crest factor (max|x| / rms; the codec's error grows with it, about crest / 440).
/// (layer, is_v, kv head, position, relative error, crest factor)
type ErrRow = (usize, bool, usize, usize, f64, f64);

struct Int8ErrorRecorder {
    inner: Box<dyn KvCache>,
    rows: Vec<ErrRow>,
}

impl KvCache for Int8ErrorRecorder {
    fn geometry(&self) -> mininfer::kv_cache::KvGeometry {
        self.inner.geometry()
    }
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn append(
        &mut self,
        layer: usize,
        k: &candle_core::Tensor,
        v: &candle_core::Tensor,
    ) -> mininfer::error::Result<mininfer::kv_cache::KvAccess> {
        let pos0 = self.inner.len();
        for (is_v, x) in [(false, k), (true, v)] {
            let (h, s, d) = x.dims3().unwrap();
            let vals = x
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for hh in 0..h {
                for p in 0..s {
                    let row = &vals[(hh * s + p) * d..(hh * s + p + 1) * d];
                    let amax = row.iter().fold(0f32, |m, x| m.max(x.abs()));
                    let rms =
                        (row.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / d as f64).sqrt();
                    if amax == 0.0 || rms == 0.0 {
                        continue;
                    }
                    let (inv, sc) = (127.0 / amax, amax / 127.0);
                    let err2: f64 = row
                        .iter()
                        .map(|x| {
                            let q = (x * inv).round().clamp(-127.0, 127.0) * sc;
                            ((q - x) as f64).powi(2)
                        })
                        .sum();
                    let rel = (err2 / d as f64).sqrt() / rms;
                    self.rows
                        .push((layer, is_v, hh, pos0 + p, rel, amax as f64 / rms));
                }
            }
        }
        self.inner.append(layer, k, v)
    }
    fn attend(
        &mut self,
        layer: usize,
        q: &candle_core::Tensor,
        scale: f32,
    ) -> mininfer::error::Result<candle_core::Tensor> {
        self.inner.attend(layer, q, scale)
    }
    fn commit(&mut self, s: usize) -> mininfer::error::Result<()> {
        self.inner.commit(s)
    }
    fn truncate(&mut self, len: usize) -> mininfer::error::Result<()> {
        self.inner.truncate(len)
    }
    fn allocated_bytes(&self) -> usize {
        self.inner.allocated_bytes()
    }
    fn name(&self) -> &'static str {
        "int8-error-recorder"
    }
}

/// Requirement "quantization error by layer, head and position": the int8-absmax-token-head
/// codec's relative error on the K/V vectors a real prompt produces (a 520-token chat prompt,
/// exact weights, CPU), by layer, by position bucket and worst heads, with crest factors. A
/// measurement only (asserts finiteness); MININFER_MODEL picks the model.
#[test]
#[ignore = "needs models/; run with --ignored --nocapture"]
fn int8_kv_error_by_layer_head_and_position() {
    let (m, t) = common::model_paths();
    let tok =
        Tokenizer::load(&t, &mininfer::model::read_gguf_header(&m).unwrap().metadata).unwrap();
    let ids = tok
        .encode(
            &tok.chat_prompt(&"Describe the water cycle in detail. ".repeat(60), None)
                .unwrap(),
        )
        .unwrap();
    let n = ids.len().min(520);
    let model = LlamaModel::load_with(
        &m,
        &Device::Cpu,
        LoadOptions {
            exact_weights: true,
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let geom = model.kv_geometry(n + 1, DType::F32);
    let mut rec = Int8ErrorRecorder {
        inner: build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap(),
        rows: Vec::new(),
    };
    model.forward(&ids[..n], &mut rec, Logits::Last).unwrap();
    let rows = rec.rows;
    assert!(rows.iter().all(|r| r.4.is_finite() && r.5.is_finite()));
    let stat = |sel: &dyn Fn(&ErrRow) -> bool| {
        let v: Vec<_> = rows.iter().filter(|r| sel(r)).collect();
        let mean = v.iter().map(|r| r.4).sum::<f64>() / v.len().max(1) as f64;
        let max = v.iter().map(|r| r.4).fold(0f64, f64::max);
        let crest = v.iter().map(|r| r.5).sum::<f64>() / v.len().max(1) as f64;
        (mean, max, crest, v.len())
    };
    eprintln!(
        "model {}, {n} prompt tokens, exact weights; int8 per head vector: rel L2 error mean / max (mean crest)",
        m.file_name().unwrap().to_string_lossy()
    );
    let n_layer = rows.iter().map(|r| r.0).max().unwrap() + 1;
    for l in 0..n_layer {
        let (km, kx, kc, _) = stat(&|r| r.0 == l && !r.1);
        let (vm, vx, vc, _) = stat(&|r| r.0 == l && r.1);
        eprintln!("layer {l:>2}: K {km:.4} / {kx:.4} ({kc:.1})   V {vm:.4} / {vx:.4} ({vc:.1})");
    }
    for (lo, hi) in [
        (0, 1),
        (1, 2),
        (2, 4),
        (4, 16),
        (16, 128),
        (128, usize::MAX),
    ] {
        let (km, kx, kc, cnt) = stat(&|r| !r.1 && r.3 >= lo && r.3 < hi);
        let (vm, vx, vc, _) = stat(&|r| r.1 && r.3 >= lo && r.3 < hi);
        eprintln!(
            "positions {lo}..{}: K {km:.4} / {kx:.4} ({kc:.1})   V {vm:.4} / {vx:.4} ({vc:.1})   [{cnt} K vectors]",
            if hi == usize::MAX { "end".to_string() } else { hi.to_string() }
        );
    }
    let n_kvh = rows.iter().map(|r| r.2).max().unwrap() + 1;
    let mut heads: Vec<(f64, usize, usize, bool)> = Vec::new();
    for l in 0..n_layer {
        for h in 0..n_kvh {
            for is_v in [false, true] {
                heads.push((stat(&|r| r.0 == l && r.2 == h && r.1 == is_v).0, l, h, is_v));
            }
        }
    }
    heads.sort_by(|a, b| b.0.total_cmp(&a.0));
    eprintln!(
        "worst (layer, kv head, K/V) by mean error: {:?}",
        heads
            .iter()
            .take(6)
            .map(|(e, l, h, v)| format!("L{l} h{h} {} {e:.4}", if *v { "V" } else { "K" }))
            .collect::<Vec<_>>()
    );
}

/// int8 KV's effect on perplexity, isolated on the CPU: the E44 corpus and chunking
/// (`eval/ppl_corpus_v1.txt`, n_ctx 512, 15 chunks, as `mininfer perplexity --ctx 512 --chunks
/// 15`), exact weights, f32 K/V vs the int8-absmax-token-head round trip, a 32-value group, and the
/// head-vector codec with the first 4 positions of each chunk kept exact. Llama-3 vocabularies
/// put BOS at every chunk start (llama-perplexity's method). A measurement; asserts finiteness.
#[test]
#[ignore = "needs models/ and eval/; run with --ignored --nocapture"]
fn int8_kv_perplexity_on_the_cpu() {
    let (m, t) = common::model_paths();
    let header = mininfer::model::read_gguf_header(&m).unwrap();
    let tok = Tokenizer::load(&t, &header.metadata).unwrap();
    // MININFER_PPL_EXACT=0 keeps the quantized weights (both arms share them), for models whose
    // f32 weights do not fit in memory.
    let exact = std::env::var("MININFER_PPL_EXACT").as_deref() != Ok("0");
    let model = LlamaModel::load_with(
        &m,
        &Device::Cpu,
        LoadOptions {
            exact_weights: exact,
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(root.join("eval/ppl_corpus_v1.txt")).unwrap();
    let mut ids = tok.encode(&text).unwrap();
    let add_bos = header
        .metadata
        .get("tokenizer.ggml.add_bos_token")
        .and_then(|v| v.to_bool().ok())
        .unwrap_or(false);
    let bos = if add_bos {
        model.cfg.bos_token_id
    } else {
        None
    };
    if let Some(b) = bos {
        if ids.first() != Some(&b) {
            ids.insert(0, b);
        }
    }
    let (n_ctx, chunks) = (512usize, 15usize);
    let geom = model.kv_geometry(n_ctx, DType::F32);
    let mut results = Vec::new();
    for (label, group, keep_first) in [
        ("f32 K/V", 0usize, 0usize),
        ("int8 per head vector (format)", model.cfg.head_dim, 0),
        ("int8 per 32 values", 32, 0),
        ("int8 per head vector, first 4 exact", model.cfg.head_dim, 4),
    ] {
        let r = mininfer::eval::perplexity_with(
            &model,
            &ids,
            n_ctx,
            512,
            bos,
            Some(chunks),
            &mut || {
                let inner = build_cache(CacheKind::Contiguous, geom, &Device::Cpu)?;
                Ok(if group == 0 {
                    inner
                } else {
                    Box::new(FakeInt8 {
                        inner,
                        group,
                        keep_first,
                    }) as Box<dyn KvCache>
                })
            },
        )
        .unwrap();
        assert!(r.ppl.is_finite());
        results.push((label, r.ppl, r.ppl_uncertainty, r.mean_nll));
    }
    let base = results[0].3;
    eprintln!(
        "model {}, corpus eval/ppl_corpus_v1.txt, ctx {n_ctx}, {chunks} chunks, {} weights, CPU",
        m.file_name().unwrap().to_string_lossy(),
        if exact { "exact" } else { "quantized" }
    );
    for (label, ppl, unc, nll) in &results {
        eprintln!(
            "{label:<38} ppl {ppl:.4} +/- {unc:.4}   mean NLL {nll:.6} (delta {:+.6})",
            nll - base
        );
    }
}
