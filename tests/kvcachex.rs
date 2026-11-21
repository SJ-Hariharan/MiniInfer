//! KVCacheX adapter correctness against the native cache (only with `--features kvcachex`).
//! Needs the model files; skips with a message when they are missing.
#![cfg(feature = "kvcachex")]

use std::path::PathBuf;
use std::sync::OnceLock;

use candle_core::{DType, Device};
use mininfer::generate::{Session, SessionConfig};
use mininfer::kv_cache::CacheKind;
use mininfer::model::LlamaModel;
use mininfer::sampling::{Sampler, SamplingParams};
use mininfer::tokenizer::Tokenizer;

fn fixture() -> Option<&'static (LlamaModel, Tokenizer)> {
    static F: OnceLock<Option<(LlamaModel, Tokenizer)>> = OnceLock::new();
    F.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let m = std::env::var_os("MININFER_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("models/smollm2-360m-instruct-q8_0.gguf"));
        let t = std::env::var_os("MININFER_TOKENIZER")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("models/tokenizer.json"));
        if !(m.exists() && t.exists()) {
            eprintln!("SKIP: model files not found");
            return None;
        }
        let model = LlamaModel::load(&m, &Device::Cpu).unwrap();
        let tok =
            Tokenizer::load(&t, &mininfer::model::read_gguf_header(&m).unwrap().metadata).unwrap();
        Some((model, tok))
    })
    .as_ref()
}

fn exact_mode() -> bool {
    std::env::var("CANDLE_DEQUANTIZE_ALL")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false)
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

fn assert_equivalent(a: &[u32], b: &[u32], what: &str) {
    let n = same_prefix(a, b);
    eprintln!("{what}: {n}/{} greedy tokens identical", a.len());
    if exact_mode() {
        assert_eq!(a, b, "{what}");
    } else {
        assert!(n >= 8, "{what}: {n}");
    }
}

#[test]
fn kvcachex_matches_native_without_reuse() {
    let Some((model, tok)) = fixture() else {
        return;
    };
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
        assert_equivalent(&a, &b, &format!("{kind:?} vs native"));
        assert_eq!(st.reused_tokens, 0);
    }
}

#[test]
fn kvcachex_prefix_hits_are_exact_and_survive_alternation() {
    let Some((model, tok)) = fixture() else {
        return;
    };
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
        assert_equivalent(&out_k, &out_g, "mirror vs gather");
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
        assert_equivalent(&fresh, &out_k, "kvcachex with prefix hits vs fresh");
        assert_equivalent(&fresh, &out_l, "LCP reuse vs fresh");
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
