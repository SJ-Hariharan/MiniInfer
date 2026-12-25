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

/// Logits of the last of `tokens` at a position, from another implementation.
type Reference = Box<dyn FnMut(&Tensor, usize) -> candle_core::Result<Tensor>>;

/// Prefill logits at every position, then teacher-forced decode, against Candle's own
/// model of the same architecture on the same file. This checks RoPE (interleaved, absolute positions),
/// GQA head mapping, causal masking and the final norm/projection independently of
/// MiniInfer's own reference path.
fn check_against_candle_reference(dtype: GgmlDType, spec: TinySpec) {
    use candle_transformers::models::{quantized_llama, quantized_qwen2};
    let (m, path) = load(spec, dtype);
    let mut file = std::fs::File::open(&path).unwrap();
    let ct = candle_core::quantized::gguf_file::Content::read(&mut file).unwrap();
    let cpu = Device::Cpu;
    let mut reference: Reference = match spec.arch {
        "qwen2" => {
            let mut m = quantized_qwen2::ModelWeights::from_gguf(ct, &mut file, &cpu).unwrap();
            Box::new(move |x, pos| m.forward(x, pos))
        }
        _ => {
            let mut m = quantized_llama::ModelWeights::from_gguf(ct, &mut file, &cpu).unwrap();
            Box::new(move |x, pos| m.forward(x, pos))
        }
    };

    // 45 tokens: crosses a 32-token boundary with a ragged tail.
    let ids = prompt(45);
    let input = Tensor::new(ids.as_slice(), &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let r = reference(&input, 0).unwrap().squeeze(0).unwrap();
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
    assert!(d < TOL, "{} {dtype:?} prefill vs Candle: {d}", spec.arch);

    // teacher-forced decode: both see the same tokens, single-token shapes on both sides
    for (i, t) in prompt(20).into_iter().enumerate() {
        let x = Tensor::new(&[t], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let r = reference(&x, ids.len() + i).unwrap().squeeze(0).unwrap();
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

/// Logits of every position, written from the definitions and sharing nothing with `mininfer::model`: the file's own row
/// order, repeated K/V heads, no cache.
fn textbook_forward(path: &std::path::Path, ids: &[u32]) -> candle_core::Result<Tensor> {
    let cpu = Device::Cpu;
    let mut file = std::fs::File::open(path)?;
    let ct = candle_core::quantized::gguf_file::Content::read(&mut file)?;
    let arch = ct.metadata["general.architecture"].to_string()?.clone();
    let get = |k: &str| ct.metadata.get(&format!("{arch}.{k}"));
    let (heads, kv_heads) = (
        get("attention.head_count").unwrap().to_u32()? as usize,
        get("attention.head_count_kv").unwrap().to_u32()? as usize,
    );
    let layers = get("block_count").unwrap().to_u32()?;
    let eps = get("attention.layer_norm_rms_epsilon").unwrap().to_f32()? as f64;
    let theta = get("rope.freq_base").unwrap().to_f32()?;
    let mut t = |name: &str| ct.tensor(&mut file, name, &cpu)?.dequantize(&cpu);
    let norm = |x: &Tensor, w: &Tensor| {
        let rms = (x.sqr()?.mean_keepdim(candle_core::D::Minus1)? + eps)?.sqrt()?;
        x.broadcast_div(&rms)?.broadcast_mul(w)
    };
    let s = ids.len();
    let d = t("blk.0.attn_q.weight")?.dim(0)? / heads;
    let angle = |p: usize, i: usize| p as f32 / theta.powf(2.0 * i as f32 / d as f32);
    let rotate = |x: &Tensor| -> candle_core::Result<Tensor> {
        let mut out = x.to_vec3::<f32>()?;
        for row in out.iter_mut() {
            for (p, v) in row.iter_mut().enumerate() {
                let old = v.clone();
                for i in 0..d / 2 {
                    let (a, b) = match arch.as_str() {
                        "llama" => (2 * i, 2 * i + 1),
                        _ => (i, i + d / 2),
                    };
                    let (sin, cos) = angle(p, i).sin_cos();
                    v[a] = old[a] * cos - old[b] * sin;
                    v[b] = old[a] * sin + old[b] * cos;
                }
            }
        }
        Tensor::new(out, &cpu)
    };
    let mask: Vec<f32> = (0..s * s)
        .map(|i| {
            if i % s > i / s {
                f32::NEG_INFINITY
            } else {
                0.0
            }
        })
        .collect();
    let mask = Tensor::from_vec(mask, (s, s), &cpu)?;
    let ids = Tensor::new(ids, &cpu)?;
    let mut x = t("token_embd.weight")?.index_select(&ids, 0)?;
    for l in 0..layers {
        let mut w = |n: &str| t(&format!("blk.{l}.{n}"));
        let h = norm(&x, &w("attn_norm.weight")?)?;
        let mut project = |p: &str, n: usize| -> candle_core::Result<Tensor> {
            let mut y = h.matmul(&w(&format!("attn_{p}.weight"))?.t()?)?;
            if arch == "qwen2" {
                y = y.broadcast_add(&w(&format!("attn_{p}.bias"))?)?;
            }
            let mut y = y.reshape((s, n, d))?;
            if arch == "qwen3" && p != "v" {
                y = norm(&y, &w(&format!("attn_{p}_norm.weight"))?)?;
            }
            let y = y.transpose(0, 1)?.contiguous()?;
            let y = if p == "v" { y } else { rotate(&y)? };
            let from: Vec<u32> = (0..heads).map(|h| (h * n / heads) as u32).collect();
            y.index_select(&Tensor::new(from, &cpu)?, 0)
        };
        let (q, k, v) = (
            project("q", heads)?,
            project("k", kv_heads)?,
            project("v", kv_heads)?,
        );
        let scores = (q.matmul(&k.t()?.contiguous()?)? / (d as f64).sqrt())?;
        let p = candle_nn::ops::softmax(&scores.broadcast_add(&mask)?, 2)?;
        let y = p.matmul(&v)?.transpose(0, 1)?.reshape((s, heads * d))?;
        x = (x + y.matmul(&w("attn_output.weight")?.t()?)?)?;
        let h = norm(&x, &w("ffn_norm.weight")?)?;
        let gate = h.matmul(&w("ffn_gate.weight")?.t()?)?.silu()?;
        let y = (gate * h.matmul(&w("ffn_up.weight")?.t()?)?)?;
        x = (x + y.matmul(&w("ffn_down.weight")?.t()?)?)?;
    }
    norm(&x, &t("output_norm.weight")?)?.matmul(&t("output.weight")?.t()?)
}

/// Every architecture against [`textbook_forward`], at every position.
#[test]
fn matches_the_textbook_forward() {
    for (arch, own_head_dim) in [("llama", 16), ("qwen2", 16), ("qwen3", 16), ("qwen3", 32)] {
        let spec = TinySpec {
            arch,
            own_head_dim,
            ..TinySpec::default()
        };
        let (m, path) = load(spec, GgmlDType::F32);
        let ids = prompt(45);
        let want = textbook_forward(&path, &ids).unwrap();
        let mut cache = build_cache(
            CacheKind::Contiguous,
            m.kv_geometry(128, DType::F32),
            &Device::Cpu,
        )
        .unwrap();
        let ours = m
            .forward(&ids, cache.as_mut(), Logits::All)
            .unwrap()
            .unwrap();
        let d = max_abs(&want, &ours);
        assert!(d < TOL, "{arch} with {own_head_dim} per head: {d}");
    }
}

/// Candle's `quantized_qwen3` is no reference on the CPU: here it differs from [`textbook_forward`] by up to 3e-3, while
/// MiniInfer agrees with it.
#[test]
fn matches_candle_reference_qwen2() {
    for dtype in [GgmlDType::F32, GgmlDType::Q8_0] {
        let spec = TinySpec {
            arch: "qwen2",
            ..TinySpec::default()
        };
        check_against_candle_reference(dtype, spec);
    }
}

/// A caller that gives up in the middle of an answer (a client that went away) must not spoil the reused K/V.
#[test]
fn a_failed_callback_leaves_the_session_usable() {
    let m = f32_model();
    let c = SessionConfig {
        reuse_prefix: true,
        ..cfg(200, CacheKind::Contiguous, 16)
    };
    let mut s = Session::new(&m, c).unwrap();
    let mut sampler = Sampler::new(SamplingParams::default());
    let ids = prompt(40);
    let mut seen = Vec::new();
    let r = s.generate(
        &ids,
        20,
        &mut sampler,
        |t| {
            seen.push(t);
            if seen.len() == 7 {
                return Err(mininfer::error::MiError::Config("gone".into()));
            }
            Ok(true)
        },
        |_| false,
    );
    assert!(r.is_err());
    let next = [ids, seen, prompt(9)].concat();
    let (out, st) = s
        .generate(&next, 12, &mut sampler, |_| Ok(true), |_| false)
        .unwrap();
    assert!(st.reused_tokens >= 40, "{}", st.reused_tokens);
    let fresh = greedy(&m, &next, 12, cfg(200, CacheKind::Contiguous, 512));
    assert_eq!(out, fresh.0);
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
            ..Default::default()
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
                guesses: false,
            },
            MixedSegment {
                tokens: &pb[5..],
                cache: b2.as_mut(),
                want_logits: true,
                guesses: false,
            },
            MixedSegment {
                tokens: &pc,
                cache: c2.as_mut(),
                want_logits: false,
                guesses: false,
            },
        ];
        let got = m.forward_mixed(&mut segs).unwrap();
        assert!(got[2].is_none());
        let da = max_abs(got[0].as_ref().unwrap(), &want_a);
        let db = max_abs(got[1].as_ref().unwrap(), &want_b);
        eprintln!("{dtype:?}: forward_mixed vs per-sequence forward: A {da:e}, B {db:e}");
        assert!(da == 0.0 && db == 0.0, "{dtype:?}: {da} {db}");
        // The caches advanced identically: one more decode step agrees too.
        assert_eq!((a2.len(), b2.len(), c2.len()), (11, 12, 4));
        let t = [5u32];
        let x = m.forward(&t, a1.as_mut(), Logits::Last).unwrap().unwrap();
        let y = m.forward(&t, a2.as_mut(), Logits::Last).unwrap().unwrap();
        assert_eq!(max_abs(&x, &y), 0.0);
        let x = m.forward(&t, c1.as_mut(), Logits::Last).unwrap().unwrap();
        let y = m.forward(&t, c2.as_mut(), Logits::Last).unwrap().unwrap();
        assert_eq!(max_abs(&x, &y), 0.0);
    }
}

/// In-place attention over the contiguous CPU cache gives the logits of matmul attention over the same
/// f32 cache, for a prefill and single-token steps across a 64-position chunk boundary. With
/// half-precision KV the two round differently (in-place attention accumulates in f32), so there it
/// must be at least as close to the f32-KV result as matmul attention is.
#[test]
fn in_place_attention_matches_matmul_attention() {
    use mininfer::kv_cache::{ContiguousKvCache, KvCache};
    let m = f32_model();
    let ids = prompt(140);
    let mk = |dtype: DType, in_place: bool| -> Box<dyn KvCache> {
        let g = m.kv_geometry(160, dtype);
        let c = ContiguousKvCache::with_layout(g, &Device::Cpu, false).unwrap();
        Box::new(c.with_in_place_attention(in_place))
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
    let e32 = worst(&reference, &run(mk(DType::F32, true)));
    eprintln!("f32 KV: in-place vs matmul attention, max |dlogit| {e32:e}");
    assert!(e32 < TOL, "{e32}");
    for dtype in [DType::F16, DType::BF16] {
        let (mm, ip) = (
            worst(&reference, &run(mk(dtype, false))),
            worst(&reference, &run(mk(dtype, true))),
        );
        eprintln!("{dtype:?} KV: max |dlogit| vs f32 KV: matmul {mm:e}, in place {ip:e}");
        assert!(ip <= mm, "{dtype:?}: {ip} > {mm}");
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
                CacheKind::ContiguousMatmul,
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
