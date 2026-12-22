//! KVCacheX integration correctness against the native cache and the uncached reference
//! (only with `--features kvcachex`). Needs the model files; skips with a message when they
//! are missing.
//!
//! Two numerical regimes (see tests/model_correctness.rs):
//! * `CANDLE_DEQUANTIZE_ALL=1` (f32 weights): every matmul is plain f32, so the paged, gather
//!   and native paths must produce **identical greedy tokens** and logits within 1e-3.
//! * default (Q8_0 weights): Candle quantizes activations to int8 per block, which amplifies
//!   f32 rounding differences between attention implementations into O(1) logit noise. There,
//!   free-running greedy outputs may diverge, but **only at a step where the reference's top-2
//!   margin is below the logit tolerance** (a near-tie); a divergence at a confident step fails.
#![cfg(feature = "kvcachex")]

mod common;

use std::sync::OnceLock;

use candle_core::{DType, Device, Tensor};
use mininfer::generate::{Session, SessionConfig, StopReason};
use mininfer::kv_cache::{
    build_cache, build_cache_with, CacheKind, CacheOptions, ContiguousKvCache, KvCache,
};
use mininfer::kvx_adapter::KvxPool;
use mininfer::model::{LlamaModel, Logits};
use mininfer::sampling::{argmax, Sampler, SamplingParams};
use mininfer::tokenizer::Tokenizer;

fn fixture() -> &'static (LlamaModel, Tokenizer) {
    static F: OnceLock<(LlamaModel, Tokenizer)> = OnceLock::new();
    F.get_or_init(|| {
        let (m, t) = common::model_paths();
        let model = LlamaModel::load(&m, &Device::Cpu).unwrap();
        let tok =
            Tokenizer::load(&t, &mininfer::model::read_gguf_header(&m).unwrap().metadata).unwrap();
        (model, tok)
    })
}

fn exact_mode() -> bool {
    std::env::var("CANDLE_DEQUANTIZE_ALL")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false)
}

/// Logit tolerance, the same as tests/model_correctness.rs.
fn tol() -> f32 {
    if exact_mode() {
        1e-3
    } else {
        3.0
    }
}

fn margin(l: &[f32]) -> f32 {
    let mut v = l.to_vec();
    v.sort_by(|a, b| b.total_cmp(a));
    v[0] - v[1]
}

fn cfg(cache: CacheKind, reuse: bool) -> SessionConfig {
    SessionConfig {
        max_ctx: 512,
        cache,
        kv_dtype: DType::F32,
        prefill_chunk: 512,
        reuse_prefix: reuse,
        kvx_pool_contexts: 2,
    }
}

fn run(s: &mut Session, ids: &[u32]) -> (Vec<u32>, mininfer::generate::GenStats) {
    let mut sampler = Sampler::new(SamplingParams::default());
    s.generate(ids, 24, &mut sampler, |_| Ok(true), |_| false)
        .unwrap()
}

fn same_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Top-2 margin of the native cache's next-token logits after `prompt ++ generated`.
fn reference_margin(model: &LlamaModel, prompt: &[u32], generated: &[u32]) -> f32 {
    let mut ids = prompt.to_vec();
    ids.extend_from_slice(generated);
    let geom = model.kv_geometry(ids.len(), DType::F32);
    let mut c = build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap();
    let l = model
        .forward(&ids, c.as_mut(), Logits::Last)
        .unwrap()
        .unwrap();
    margin(&l.to_vec1::<f32>().unwrap())
}

/// `a` is the reference output (native cache), `b` the output under test, both greedy for
/// `prompt`. Exact mode: identical. Quantized mode: identical up to a near-tie of the reference.
fn assert_equivalent(model: &LlamaModel, prompt: &[u32], a: &[u32], b: &[u32], what: &str) {
    let n = same_prefix(a, b);
    if exact_mode() {
        eprintln!("{what}: {n}/{} greedy tokens identical", a.len());
        assert_eq!(a, b, "{what}");
        return;
    }
    if n == a.len().min(b.len()) {
        eprintln!("{what}: {n}/{} greedy tokens identical", a.len());
        return;
    }
    let m = reference_margin(model, prompt, &a[..n]);
    eprintln!(
        "{what}: {n}/{} greedy tokens identical; diverged at a reference margin of {m:.3} (tolerance {})",
        a.len(),
        tol()
    );
    assert!(
        m < tol(),
        "{what}: diverged at step {n} where the reference margin is {m} >= {}",
        tol()
    );
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn kvcachex_matches_native_without_reuse() {
    let (model, tok) = fixture();
    let ids = tok
        .encode(
            &tok.chat_prompt("Explain what a KV cache is.", None)
                .unwrap(),
        )
        .unwrap();
    let (a, _) = run(
        &mut Session::new(model, cfg(CacheKind::Contiguous, false)).unwrap(),
        &ids,
    );
    for kind in [CacheKind::Kvcachex, CacheKind::KvcachexGather] {
        let (b, st) = run(&mut Session::new(model, cfg(kind, false)).unwrap(), &ids);
        assert_equivalent(model, &ids, &a, &b, &format!("{kind:?} vs native"));
        assert_eq!(st.reused_tokens, 0);
        assert!(st.cache_stats["adapter"]["written_bytes"].as_u64().unwrap() > 0);
    }
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn kvcachex_prefix_hits_are_exact_and_survive_alternation() {
    let (model, tok) = fixture();
    let sys_a =
        "You are a careful assistant who explains computer architecture to students. ".repeat(4);
    let sys_b =
        "You are a cheerful assistant who writes short poems about the ocean and ships. ".repeat(4);
    let p = |sys: &str, q: &str| tok.encode(&tok.chat_prompt(q, Some(sys)).unwrap()).unwrap();
    let reqs = [
        p(&sys_a, "What is a cache line?"),
        p(&sys_b, "Write two lines."),
        p(&sys_a, "What is a TLB?"),
        p(&sys_b, "Write one line."),
    ];

    let mut kvx = Session::new(model, cfg(CacheKind::Kvcachex, true)).unwrap();
    let mut gather = Session::new(model, cfg(CacheKind::KvcachexGather, true)).unwrap();
    let mut lcp = Session::new(model, cfg(CacheKind::Contiguous, true)).unwrap();
    for (i, r) in reqs.iter().enumerate() {
        let (out_k, st_k) = run(&mut kvx, r);
        let (out_g, st_g) = run(&mut gather, r);
        assert_eq!(st_g.reused_tokens, st_k.reused_tokens);
        let (out_l, st_l) = run(&mut lcp, r);
        let (fresh, _) = run(
            &mut Session::new(model, cfg(CacheKind::Contiguous, false)).unwrap(),
            r,
        );
        eprintln!(
            "req {i}: prompt {} | kvcachex reused {} | in-session LCP reused {}",
            r.len(),
            st_k.reused_tokens,
            st_l.reused_tokens
        );
        assert_equivalent(
            model,
            r,
            &fresh,
            &out_k,
            "kvcachex paged, prefix hits vs fresh",
        );
        assert_equivalent(
            model,
            r,
            &fresh,
            &out_g,
            "kvcachex gather, prefix hits vs fresh",
        );
        assert_equivalent(model, r, &fresh, &out_l, "LCP reuse vs fresh");
        if i >= 2 {
            // the prefix seen two requests ago is still cached in KVCacheX, but not by LCP reuse
            assert!(
                st_k.reused_tokens >= 32,
                "block-granular hit expected: {}",
                st_k.reused_tokens
            );
            assert!(st_k.reused_tokens > st_l.reused_tokens);
        }
    }
}

/// Errors of one cache's logits against the reference, over teacher-forced steps.
#[derive(Default, Debug)]
struct Err {
    max_abs: f32,
    sum_abs: f64,
    n: usize,
    max_rel: f32,
    argmax_agree: usize,
    argmax_checked: usize,
    non_finite: usize,
}

impl Err {
    fn add(&mut self, got: &[f32], want: &[f32]) {
        let mut num = 0f32;
        let mut den = 0f32;
        for (a, b) in got.iter().zip(want) {
            if !a.is_finite() {
                self.non_finite += 1;
            }
            let d = (a - b).abs();
            self.max_abs = self.max_abs.max(d);
            self.sum_abs += d as f64;
            num = num.max(d);
            den = den.max(b.abs());
        }
        self.n += got.len();
        self.max_rel = self.max_rel.max(num / den.max(1e-6));
        if margin(want) >= tol() {
            self.argmax_checked += 1;
            if argmax(got) == argmax(want) {
                self.argmax_agree += 1;
            }
        }
    }
    fn mean_abs(&self) -> f64 {
        self.sum_abs / self.n.max(1) as f64
    }
}

/// Prefill `prompt` then teacher-force `forced` through `cache`; logits after every step.
fn forced_logits(
    model: &LlamaModel,
    cache: &mut dyn KvCache,
    prompt: &[u32],
    forced: &[u32],
) -> Vec<Vec<f32>> {
    let mut out = Vec::new();
    let l = model.forward(prompt, cache, Logits::Last).unwrap().unwrap();
    out.push(l.to_vec1::<f32>().unwrap());
    for &t in forced {
        let l = model.forward(&[t], cache, Logits::Last).unwrap().unwrap();
        out.push(l.to_vec1::<f32>().unwrap());
    }
    out
}

/// Paged decode, per-step gather and native cache against the uncached full-sequence
/// reference, teacher-forced on the same tokens, for prompt lengths around block boundaries
/// (block size 16) including a single-token prompt. Also checks the K/V KVCacheX stored.
#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn teacher_forced_logits_and_kv_contents_match_the_reference() {
    let (model, tok) = fixture();
    let text = tok
        .encode(
            &tok.chat_prompt(
                &"Tell me about rivers, mountains and the sea. ".repeat(14),
                None,
            )
            .unwrap(),
        )
        .unwrap();
    assert!(text.len() > 130);
    let steps = 20;
    for plen in [1usize, 15, 16, 17, 47, 130] {
        let prompt = &text[..plen];
        let max_ctx = plen + steps + 1;
        let geom = model.kv_geometry(max_ctx, DType::F32);
        // forced tokens: greedy continuation under the native cache
        let mut native = ContiguousKvCache::new(geom, &Device::Cpu).unwrap();
        let mut forced = Vec::new();
        let mut l = model
            .forward(prompt, &mut native, Logits::Last)
            .unwrap()
            .unwrap();
        for _ in 0..steps {
            let t = argmax(&l.to_vec1::<f32>().unwrap());
            forced.push(t);
            l = model
                .forward(&[t], &mut native, Logits::Last)
                .unwrap()
                .unwrap();
        }
        // uncached reference over the whole sequence
        let mut all = prompt.to_vec();
        all.extend_from_slice(&forced);
        let reference = model.forward_uncached(&all).unwrap(); // (L, vocab)
        let want: Vec<Vec<f32>> = (plen - 1..all.len())
            .map(|p| reference.get(p).unwrap().to_vec1::<f32>().unwrap())
            .collect();

        let pool = KvxPool::new(geom, &Device::Cpu, 16, max_ctx.div_ceil(16) * 2, false).unwrap();
        let mut paged = pool.sequence(false);
        let mut gather = pool.sequence(true);
        let mut native2 = build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap();
        let caches: [(&str, &mut dyn KvCache); 3] = [
            ("paged", &mut paged),
            ("gather", &mut gather),
            ("native", native2.as_mut()),
        ];
        let mut all_logits = Vec::new();
        for (name, c) in caches {
            let got = forced_logits(model, c, prompt, &forced);
            let mut e = Err::default();
            for (g, w) in got.iter().zip(&want) {
                e.add(g, w);
            }
            eprintln!(
                "prompt {plen:>3} {name:>6} vs uncached: max_abs {:.2e} mean_abs {:.2e} max_rel {:.2e} \
                 argmax {}/{} non-finite {}",
                e.max_abs,
                e.mean_abs(),
                e.max_rel,
                e.argmax_agree,
                e.argmax_checked,
                e.non_finite
            );
            assert_eq!(e.non_finite, 0);
            assert!(
                e.max_abs <= tol(),
                "{name} prompt {plen}: max abs {} > {}",
                e.max_abs,
                tol()
            );
            assert_eq!(e.argmax_agree, e.argmax_checked, "{name} prompt {plen}");
            all_logits.push(got);
        }
        // One attention kernel over both storages: block and contiguous caches agree bit for bit.
        assert!(
            all_logits[0] == all_logits[2],
            "paged != native, prompt {plen}"
        );
        // K/V stored by KVCacheX equal the native cache's (same token sequence), all layers.
        let n = all.len();
        assert_eq!(paged.len(), n);
        let kv_tol = if exact_mode() { 1e-3 } else { 1.0 };
        let mut worst = 0f32;
        for layer in 0..model.cfg.n_layer {
            let (nk, nv) = native.committed(layer).unwrap(); // (h, n, d)
            for pos in [0, n / 2, n - 1] {
                let (pk, pv) = pool.read_position(&paged, pos, layer).unwrap();
                let rows = |t: &Tensor| -> Vec<f32> {
                    t.narrow(1, pos, 1)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                };
                for (a, b) in rows(&nk).iter().zip(&pk).chain(rows(&nv).iter().zip(&pv)) {
                    worst = worst.max((a - b).abs());
                }
            }
        }
        eprintln!("prompt {plen:>3} stored K/V vs native cache: max abs {worst:.2e}");
        assert!(worst <= kv_tol, "stored K/V differ by {worst}");
        // the paged sequence attended in place on every step; the gather sequence never did
        let c = pool.counters();
        assert_eq!(
            c.paged_attention_calls as usize,
            (steps + 1) * model.cfg.n_layer
        );
        drop((paged, gather));
        assert_eq!(pool.stats().used_blocks, 0);
        pool.check_invariants().unwrap();
    }
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn context_boundary_and_invalid_input() {
    let (model, tok) = fixture();
    let ids = tok
        .encode(
            &tok.chat_prompt("Count from one to one hundred.", None)
                .unwrap(),
        )
        .unwrap();
    let max_ctx = ids.len() + 5;
    let c = SessionConfig {
        max_ctx,
        ..cfg(CacheKind::Kvcachex, false)
    };
    let mut s = Session::new(model, c).unwrap();
    let mut sampler = Sampler::new(SamplingParams::default());
    let (out, st) = s
        .generate(&ids, 100, &mut sampler, |_| Ok(true), |_| false)
        .unwrap();
    assert_eq!(st.stop, StopReason::ContextFull);
    assert_eq!(s.cache().len(), max_ctx);
    assert_eq!(out.len(), 6); // 1 from prefill + 5 decode steps fill the context
                              // over-long prompt, empty prompt, out-of-vocabulary token: errors, not panics
    let long: Vec<u32> = ids.iter().cycle().take(max_ctx + 1).copied().collect();
    assert!(s
        .generate(&long, 4, &mut sampler, |_| Ok(true), |_| false)
        .is_err());
    assert!(s
        .generate(&[], 4, &mut sampler, |_| Ok(true), |_| false)
        .is_err());
    let oov = model.cfg.vocab_size as u32;
    assert!(s
        .generate(&[1, oov], 4, &mut sampler, |_| Ok(true), |_| false)
        .is_err());
    // the session still works afterwards
    let (out2, _) = s
        .generate(&ids, 3, &mut sampler, |_| Ok(true), |_| false)
        .unwrap();
    assert_eq!(out2.len(), 3);
    // a pool too small for the prompt reports exhaustion, not a panic
    let geom = model.kv_geometry(512, DType::F32);
    let small = build_cache_with(
        CacheKind::Kvcachex,
        geom,
        &Device::Cpu,
        CacheOptions {
            prefix_caching: false,
            block_size: 16,
            pool_contexts: 1,
        },
    );
    assert!(small.is_ok());
    let pool = KvxPool::new(geom, &Device::Cpu, 16, 1, false).unwrap();
    let mut seq = pool.sequence(false);
    let e = seq.start_request(&ids).unwrap_err();
    assert!(matches!(e, mininfer::MiError::OutOfMemory(_)), "{e}");
}

/// f16 KV storage in KVCacheX (paged decode over f16 rows) against the native f16 cache, both
/// teacher-forced on the same tokens and measured against the f32 native cache. f16 KV is an
/// approximation of f32 KV, so the claim tested is: the KVCacheX f16 path is **no worse an
/// approximation** than the native f16 path (it rounds the same K/V values to f16; it computes
/// attention in f32 over them while the native path multiplies in f16), and it produces no
/// non-finite logits.
#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn f16_kvcachex_is_as_accurate_as_native_f16() {
    let (model, tok) = fixture();
    let text = tok
        .encode(
            &tok.chat_prompt(
                &"Tell me about rivers, mountains and the sea. ".repeat(14),
                None,
            )
            .unwrap(),
        )
        .unwrap();
    let steps = 20;
    for plen in [17usize, 130] {
        let prompt = &text[..plen];
        let max_ctx = plen + steps + 1;
        let g32 = model.kv_geometry(max_ctx, DType::F32);
        let g16 = model.kv_geometry(max_ctx, DType::F16);
        let mut native32 = build_cache(CacheKind::Contiguous, g32, &Device::Cpu).unwrap();
        let mut forced = Vec::new();
        let mut l = model
            .forward(prompt, native32.as_mut(), Logits::Last)
            .unwrap()
            .unwrap();
        let mut reference = vec![l.to_vec1::<f32>().unwrap()];
        for _ in 0..steps {
            let t = argmax(reference.last().unwrap());
            forced.push(t);
            l = model
                .forward(&[t], native32.as_mut(), Logits::Last)
                .unwrap()
                .unwrap();
            reference.push(l.to_vec1::<f32>().unwrap());
        }
        let mut native16 = build_cache(CacheKind::Contiguous, g16, &Device::Cpu).unwrap();
        let n16 = forced_logits(model, native16.as_mut(), prompt, &forced);
        let pool = KvxPool::new(g16, &Device::Cpu, 16, max_ctx.div_ceil(16), false).unwrap();
        let mut kvx16 = pool.sequence(false);
        let k16 = forced_logits(model, &mut kvx16, prompt, &forced);
        let (mut en, mut ek) = (Err::default(), Err::default());
        for i in 0..reference.len() {
            en.add(&n16[i], &reference[i]);
            ek.add(&k16[i], &reference[i]);
        }
        eprintln!(
            "prompt {plen}: vs f32 KV, native f16 max {:.4} mean {:.5}; kvcachex f16 max {:.4} mean {:.5}; argmax agree {}/{} and {}/{}",
            en.max_abs,
            en.mean_abs(),
            ek.max_abs,
            ek.mean_abs(),
            en.argmax_agree,
            en.argmax_checked,
            ek.argmax_agree,
            ek.argmax_checked
        );
        assert_eq!(ek.non_finite, 0);
        // "No worse": within 1.25x of the native f16 error, plus an absolute floor for the case
        // where both are tiny. An indexing or format bug gives O(1)-O(10) errors.
        // The max bound is checked in exact mode only. With quantized weights, both max errors
        // are about 1.0 and set by Q8 activation-quantization noise (a 1e-6 change in an
        // activation can flip a rounding step), so their ratio does not measure KV precision:
        // on 2026-12-08, after native decode moved to the same split-K kernel (E27), quantized
        // mode gave max 0.89 native vs 1.27 KVCacheX at equal means (0.1011 vs 0.1009), while
        // exact mode gave 0.117 vs 0.019 (KVCacheX 6x closer). See ENGINEERING_LOG.md E27.
        if exact_mode() {
            assert!(
                ek.max_abs <= 1.25 * en.max_abs + 0.05,
                "kvcachex f16 max error {} vs native f16 {}",
                ek.max_abs,
                en.max_abs
            );
        }
        assert_eq!(
            ek.argmax_agree, ek.argmax_checked,
            "kvcachex f16 changed an argmax"
        );
        assert!(ek.mean_abs() <= 1.25 * en.mean_abs() + 0.005);
        assert_eq!(
            ek.argmax_agree, ek.argmax_checked,
            "confident argmax changed"
        );
    }
}
