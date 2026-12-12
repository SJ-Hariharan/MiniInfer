//! Multi-sequence execution against independent single-sequence runs. Needs the model files;
//! skips with a message when they are missing.
//!
//! Greedy outputs of a request must not depend on which other requests share its decode
//! batches. Batched rows go through the same per-row kernels (quantized matmul quantizes and
//! dots each activation row on its own; attention is per sequence), so outputs are compared for
//! equality in both numerical modes; logits of a batched decode step are compared with the
//! single-sequence forward within the mode's tolerance.

mod common;

use std::sync::OnceLock;

use candle_core::{DType, Device};
use mininfer::batch::{BatchConfig, BatchEngine, BatchOptions, CacheSource, Request, Schedule};
use mininfer::generate::{Session, SessionConfig};
use mininfer::kv_cache::{build_cache, CacheKind, KvCache};
use mininfer::model::{LlamaModel, Logits};
use mininfer::sampling::{Sampler, SamplingParams};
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

fn prompts(tok: &Tokenizer) -> Vec<Vec<u32>> {
    [
        "What is the capital of France?",
        "Write a haiku about autumn leaves falling into a quiet river.",
        "List three prime numbers.",
        "Explain, in two sentences, why the sky looks blue during the day and red at sunset.",
        "Hi",
        "Name a colour.",
    ]
    .iter()
    .map(|q| tok.encode(&tok.chat_prompt(q, None).unwrap()).unwrap())
    .collect()
}

fn requests(ps: &[Vec<u32>]) -> Vec<Request> {
    ps.iter()
        .enumerate()
        .map(|(i, p)| Request {
            id: i,
            prompt: p.clone(),
            max_new: 6 + 5 * (i % 3), // different budgets: sequences leave at different steps
            sampling: SamplingParams::default(),
        })
        .collect()
}

/// Each request alone through a Session with the native cache.
fn singles(model: &LlamaModel, tok: &Tokenizer, reqs: &[Request]) -> Vec<Vec<u32>> {
    singles_kv(model, tok, reqs, DType::F32)
}

fn singles_kv(model: &LlamaModel, tok: &Tokenizer, reqs: &[Request], kv: DType) -> Vec<Vec<u32>> {
    reqs.iter()
        .map(|r| {
            let mut s = Session::new(
                model,
                SessionConfig {
                    max_ctx: 256,
                    cache: CacheKind::Contiguous,
                    kv_dtype: kv,
                    prefill_chunk: 512,
                    reuse_prefix: false,
                    kvx_pool_contexts: 1,
                },
            )
            .unwrap();
            let mut sm = Sampler::new(r.sampling);
            s.generate(
                &r.prompt,
                r.max_new,
                &mut sm,
                |_| Ok(true),
                |t| tok.is_stop(t),
            )
            .unwrap()
            .0
        })
        .collect()
}

fn run_engine(
    model: &LlamaModel,
    tok: &Tokenizer,
    reqs: &[Request],
    max_batch: usize,
    source: CacheSource,
) -> Vec<Vec<u32>> {
    run_engine_with(model, tok, reqs, max_batch, source, Schedule::Serial)
}

fn run_engine_with(
    model: &LlamaModel,
    tok: &Tokenizer,
    reqs: &[Request],
    max_batch: usize,
    source: CacheSource,
    schedule: Schedule,
) -> Vec<Vec<u32>> {
    let cfg = BatchConfig {
        max_batch,
        max_ctx: 256,
        prefill_chunk: 512,
        schedule,
    };
    let mut e = BatchEngine::new(model, cfg, source).unwrap();
    for r in reqs {
        e.submit(r.clone()).unwrap();
    }
    let stop = |t: u32| tok.is_stop(t);
    let mut res = e.run(&stop).unwrap();
    let st = e.stats();
    eprintln!("max_batch {max_batch}: {st:?}");
    assert!(st.max_active <= max_batch);
    if max_batch > 1 {
        assert!(st.max_active > 1, "no step ran more than one sequence");
    }
    assert_eq!(res.len(), reqs.len());
    res.sort_by_key(|r| r.id);
    // requests joined after others had started (iteration-level admission)
    if max_batch < reqs.len() {
        assert!(res.iter().any(|r| r.admitted_step > 0));
    }
    res.into_iter().map(|r| r.tokens).collect()
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn batched_native_matches_single_sequence_runs() {
    let (model, tok) = fixture();
    let reqs = requests(&prompts(tok));
    let want = singles(model, tok, &reqs);
    for max_batch in [1, 3, 6] {
        let got = run_engine(
            model,
            tok,
            &reqs,
            max_batch,
            CacheSource::Native {
                kind: CacheKind::Contiguous,
                device: Device::Cpu,
            },
        );
        assert_eq!(got, want, "max_batch {max_batch}");
    }
}

/// f16 KV in the batch engine (2026-12-12): batched decode over f16 caches gives each request
/// exactly the tokens of its own single-sequence f16 run.
#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn batched_f16_kv_matches_single_sequence_f16_runs() {
    let (model, tok) = fixture();
    let reqs = requests(&prompts(tok));
    let want = singles_kv(model, tok, &reqs, DType::F16);
    let cfg = BatchConfig {
        max_batch: 3,
        max_ctx: 256,
        prefill_chunk: 512,
        schedule: Schedule::Serial,
    };
    let opts = BatchOptions {
        kv_dtype: DType::F16,
        ..BatchOptions::default()
    };
    let source = CacheSource::Native {
        kind: CacheKind::Contiguous,
        device: Device::Cpu,
    };
    let mut e = BatchEngine::with_options(model, cfg, source, opts).unwrap();
    for r in &reqs {
        e.submit(r.clone()).unwrap();
    }
    let mut res = e.run(&|t| tok.is_stop(t)).unwrap();
    res.sort_by_key(|r| r.id);
    let got: Vec<Vec<u32>> = res.into_iter().map(|r| r.tokens).collect();
    assert_eq!(got, want);
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn chunked_and_mixed_schedules_match_serial() {
    // Small budgets force multi-chunk prefill interleaved with decode; prompts are chunked
    // differently from the serial schedule's one-shot prefill. In exact mode (f32 weights) every
    // request must generate exactly the serial tokens. In quantized mode the CPU Q8 matmul
    // picks its kernel by row count (Candle's repacked path), so a chunked prompt rounds
    // differently and greedy tokens may diverge (as for Session chunking; see
    // model_correctness::chunked_prefill_matches_single_shot): there the test checks that every
    // request completes with its full budget or a stop token, and prints agreement.
    let (model, tok) = fixture();
    let reqs = requests(&prompts(tok));
    let native = || CacheSource::Native {
        kind: CacheKind::Contiguous,
        device: Device::Cpu,
    };
    let want = run_engine_with(model, tok, &reqs, 3, native(), Schedule::Serial);
    for schedule in [
        Schedule::Chunked { budget: 8 },
        Schedule::Mixed { budget: 8 },
        Schedule::Mixed { budget: 64 },
    ] {
        let got = run_engine_with(model, tok, &reqs, 3, native(), schedule);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let n = g.iter().zip(w).take_while(|(a, b)| a == b).count();
            eprintln!(
                "{schedule:?} request {i}: {n}/{} tokens identical to serial",
                w.len()
            );
        }
        if exact_mode() {
            assert_eq!(got, want, "{schedule:?}");
        } else {
            for (i, (g, r)) in got.iter().zip(&reqs).enumerate() {
                let ends_early = g.last().is_some_and(|&t| tok.is_stop(t));
                assert!(
                    g.len() == r.max_new || ends_early,
                    "{schedule:?} request {i}: {} of {} tokens",
                    g.len(),
                    r.max_new
                );
            }
        }
    }
}

#[test]
#[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
fn batched_decode_logits_match_single_forward() {
    let (model, tok) = fixture();
    let ps = prompts(tok);
    let geom = model.kv_geometry(256, DType::F32);
    let mk = || build_cache(CacheKind::Contiguous, geom, &Device::Cpu).unwrap();
    let mut batch_caches: Vec<Box<dyn KvCache>> = Vec::new();
    let mut single_caches: Vec<Box<dyn KvCache>> = Vec::new();
    let mut toks = Vec::new();
    for p in &ps {
        let (mut a, mut b) = (mk(), mk());
        let la = model.forward(p, a.as_mut(), Logits::Last).unwrap().unwrap();
        model.forward(p, b.as_mut(), Logits::Last).unwrap();
        toks.push(mininfer::sampling::argmax(&la.to_vec1::<f32>().unwrap()));
        batch_caches.push(a);
        single_caches.push(b);
    }
    let batched = {
        let mut refs: Vec<&mut (dyn KvCache + 'static)> =
            batch_caches.iter_mut().map(|c| c.as_mut()).collect();
        model.forward_decode_batch(&toks, &mut refs).unwrap()
    };
    let tol = if exact_mode() { 1e-3 } else { 3.0 };
    let mut worst = 0f32;
    for (i, c) in single_caches.iter_mut().enumerate() {
        let l = model
            .forward(&[toks[i]], c.as_mut(), Logits::Last)
            .unwrap()
            .unwrap();
        let a = l.to_vec1::<f32>().unwrap();
        let b = batched.get(i).unwrap().to_vec1::<f32>().unwrap();
        let d = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        worst = worst.max(d);
        assert_eq!(batch_caches[i].len(), c.len(), "positions advanced equally");
    }
    eprintln!("batched vs single decode logits: max abs {worst:.3e}");
    assert!(worst <= tol, "{worst}");
    // invalid batches are rejected without touching any cache
    let lens: Vec<usize> = batch_caches.iter().map(|c| c.len()).collect();
    let mut refs: Vec<&mut (dyn KvCache + 'static)> =
        batch_caches.iter_mut().map(|c| c.as_mut()).collect();
    assert!(model.forward_decode_batch(&toks[..2], &mut refs).is_err());
    let mut bad = toks.clone();
    bad[1] = model.cfg.vocab_size as u32;
    assert!(model.forward_decode_batch(&bad, &mut refs).is_err());
    drop(refs);
    let after: Vec<usize> = batch_caches.iter().map(|c| c.len()).collect();
    assert_eq!(lens, after);
}

#[cfg(feature = "kvcachex")]
mod kvx {
    use super::*;
    use mininfer::batch::Admission;
    use mininfer::kvx_adapter::KvxPool;

    /// Requests that share a long prompt prefix reuse KVCacheX prefix blocks under every
    /// schedule. Chunked and mixed admission must wait until the earlier prompt's blocks are
    /// computed; before that rule they reused nothing (ENGINEERING_LOG.md E29).
    #[test]
    #[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
    fn shared_prefixes_are_reused_under_every_schedule() {
        let (model, tok) = fixture();
        let doc = "The quick brown fox jumps over the lazy dog near the river bank. ".repeat(8);
        let reqs: Vec<Request> = ["Who jumps?", "Where is the dog?", "What colour is the fox?"]
            .iter()
            .enumerate()
            .map(|(i, q)| Request {
                id: i,
                prompt: tok
                    .encode(&tok.chat_prompt(&format!("{doc}\n{q}"), None).unwrap())
                    .unwrap(),
                max_new: 4,
                sampling: SamplingParams::default(),
            })
            .collect();
        let shared = reqs[0]
            .prompt
            .iter()
            .zip(&reqs[1].prompt)
            .take_while(|(a, b)| a == b)
            .count();
        assert!(shared >= 64, "fixture prompts share only {shared} tokens");
        let geom = model.kv_geometry(256, DType::F32);
        for schedule in [
            Schedule::Serial,
            Schedule::Chunked { budget: 32 },
            Schedule::Mixed { budget: 32 },
        ] {
            let pool = KvxPool::new(geom, &Device::Cpu, 16, 64, true).unwrap();
            let cfg = BatchConfig {
                max_batch: 3,
                max_ctx: 256,
                prefill_chunk: 512,
                schedule,
            };
            let mut e = BatchEngine::new(
                model,
                cfg,
                CacheSource::Kvx {
                    pool: pool.clone(),
                    gather_only: false,
                },
            )
            .unwrap();
            for r in &reqs {
                e.submit(r.clone()).unwrap();
            }
            let mut res = e.run(&|t| tok.is_stop(t)).unwrap();
            res.sort_by_key(|r| r.id);
            let reused: Vec<usize> = res.iter().map(|r| r.reused_tokens).collect();
            eprintln!("{schedule:?}: shared {shared} tokens, reused {reused:?}");
            assert_eq!(reused[0], 0);
            for (i, &n) in reused.iter().enumerate().skip(1) {
                // whole blocks of the shared prefix
                assert!(
                    n >= shared / 16 * 16 - 16,
                    "{schedule:?} request {i} reused {n}"
                );
            }
            drop(e);
            pool.check_invariants().unwrap();
        }
    }

    #[test]
    #[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
    fn batched_kvcachex_matches_native_and_reclaims_blocks() {
        let (model, tok) = fixture();
        let reqs = requests(&prompts(tok));
        let want = run_engine(
            model,
            tok,
            &reqs,
            3,
            CacheSource::Native {
                kind: CacheKind::Contiguous,
                device: Device::Cpu,
            },
        );
        // The gather arm runs matmul attention over exactly what a native cache holds, so it
        // must be bit-identical to the native cache with matmul decode in both modes. The
        // paged arm runs the same split-K kernel as native decode (E27) over a different
        // layout (different f32 summation order inside the dot products).
        let want_matmul = run_engine(
            model,
            tok,
            &reqs,
            3,
            CacheSource::Native {
                kind: CacheKind::ContiguousMatmul,
                device: Device::Cpu,
            },
        );
        let geom = model.kv_geometry(256, DType::F32);
        for gather_only in [true, false] {
            let pool = KvxPool::new(geom, &Device::Cpu, 16, 64, false).unwrap();
            let got = run_engine(
                model,
                tok,
                &reqs,
                3,
                CacheSource::Kvx {
                    pool: pool.clone(),
                    gather_only,
                },
            );
            if gather_only {
                assert_eq!(got, want_matmul, "gather vs native matmul decode");
            }
            if exact_mode() {
                assert_eq!(got, want, "gather_only {gather_only}");
            } else {
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    let n = g.iter().zip(w).take_while(|(a, b)| a == b).count();
                    eprintln!(
                        "request {i}: paged {n}/{} tokens identical to native",
                        w.len()
                    );
                }
            }
            assert_eq!(pool.stats().used_blocks, 0, "blocks leaked");
            assert_eq!(pool.num_sequences(), 0);
            pool.check_invariants().unwrap();
        }
    }

    #[test]
    #[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
    fn small_pool_queues_requests_instead_of_failing() {
        let (model, tok) = fixture();
        let reqs = requests(&prompts(tok));
        let geom = model.kv_geometry(256, DType::F32);
        // Room for about two requests' worst case at a time.
        let need: Vec<usize> = reqs
            .iter()
            .map(|r| (r.prompt.len() + r.max_new).div_ceil(16))
            .collect();
        let mut sorted = need.clone();
        sorted.sort_unstable();
        let blocks = sorted[sorted.len() - 1] + sorted[sorted.len() - 2];
        let pool = KvxPool::new(geom, &Device::Cpu, 16, blocks, false).unwrap();
        let cfg = BatchConfig {
            max_batch: 6,
            max_ctx: 256,
            prefill_chunk: 512,
            schedule: mininfer::batch::Schedule::Serial,
        };
        let mut e = BatchEngine::new(
            model,
            cfg,
            CacheSource::Kvx {
                pool: pool.clone(),
                gather_only: false,
            },
        )
        .unwrap();
        for r in &reqs {
            e.submit(r.clone()).unwrap();
        }
        // A request that can never fit is rejected at submission.
        let huge = Request {
            id: 99,
            prompt: vec![1; 200],
            max_new: 56,
            sampling: SamplingParams::default(),
        };
        assert!(matches!(
            e.submit(huge),
            Err(mininfer::MiError::OutOfMemory(_))
        ));
        let stop = |t: u32| tok.is_stop(t);
        let mut peak_blocks = 0;
        while e.step(&stop).unwrap() {
            peak_blocks = peak_blocks.max(pool.stats().used_blocks as usize);
            assert!(pool.stats().used_blocks as usize <= blocks);
            pool.check_invariants().unwrap();
        }
        let res = e.take_finished();
        assert_eq!(res.len(), reqs.len());
        assert!(
            e.stats().max_active < reqs.len(),
            "pool limit did not constrain admission"
        );
        eprintln!(
            "pool {blocks} blocks: peak used {peak_blocks}, max active {}",
            e.stats().max_active
        );
        assert_eq!(pool.stats().used_blocks, 0);
    }

    /// Shared admission (2026-12-12): in a pool with room for about two requests' worst case,
    /// requests that share a long prefix run more at once than under per-request reservation,
    /// the pool never runs out mid-decode (a failed allocation is an error from `step`), and
    /// every request gets the same tokens under both policies.
    #[test]
    #[ignore = "needs models/ (scripts/fetch_model.sh or .ps1); run with --ignored"]
    fn shared_admission_runs_more_sharing_requests_in_the_same_pool() {
        let (model, tok) = fixture();
        let doc = "The quick brown fox jumps over the lazy dog near the river bank. ".repeat(12);
        let reqs: Vec<Request> = (0..6)
            .map(|i| Request {
                id: i,
                prompt: tok
                    .encode(
                        &tok.chat_prompt(&format!("{doc}\nQuestion {i}: who jumps?"), None)
                            .unwrap(),
                    )
                    .unwrap(),
                max_new: 8,
                sampling: SamplingParams::default(),
            })
            .collect();
        let worst = (reqs[0].prompt.len() + 8).div_ceil(16);
        let blocks = 2 * worst + 2;
        let geom = model.kv_geometry(256, DType::F32);
        let mut outs = Vec::new();
        let mut actives = Vec::new();
        for admission in [Admission::PerRequest, Admission::Shared] {
            let pool = KvxPool::new(geom, &Device::Cpu, 16, blocks, true).unwrap();
            let cfg = BatchConfig {
                max_batch: 6,
                max_ctx: 256,
                prefill_chunk: 512,
                schedule: Schedule::Serial,
            };
            let mut e = BatchEngine::with_options(
                model,
                cfg,
                CacheSource::Kvx {
                    pool: pool.clone(),
                    gather_only: false,
                },
                BatchOptions {
                    admission,
                    ..BatchOptions::default()
                },
            )
            .unwrap();
            for r in &reqs {
                e.submit(r.clone()).unwrap();
            }
            let stop = |t: u32| tok.is_stop(t);
            while e.step(&stop).unwrap() {
                assert!(pool.stats().used_blocks as usize <= blocks);
                pool.check_invariants().unwrap();
            }
            let mut res = e.take_finished();
            assert_eq!(res.len(), reqs.len());
            res.sort_by_key(|r| r.id);
            eprintln!(
                "{admission:?}: pool {blocks} blocks, max active {}",
                e.stats().max_active
            );
            actives.push(e.stats().max_active);
            outs.push(res.into_iter().map(|r| r.tokens).collect::<Vec<_>>());
            assert_eq!(pool.stats().used_blocks, 0, "blocks leaked");
        }
        assert!(
            actives[1] > actives[0],
            "shared admission ran at most {} at once, per-request {}",
            actives[1],
            actives[0]
        );
        assert_eq!(outs[0], outs[1]);

        // Chunked and mixed schedules admit requests while others are still prefilling (Codex
        // review, 2026-12-12). KVCacheX `create_sequence` takes all of a prompt's blocks at
        // admission, so a prefilling sequence's prompt blocks are already in `used_blocks`;
        // `step` returns an error if any allocation fails, and the pool must never overflow.
        for schedule in [
            Schedule::Chunked { budget: 32 },
            Schedule::Mixed { budget: 32 },
        ] {
            let pool = KvxPool::new(geom, &Device::Cpu, 16, blocks, true).unwrap();
            let cfg = BatchConfig {
                max_batch: 6,
                max_ctx: 256,
                prefill_chunk: 512,
                schedule,
            };
            let mut e = BatchEngine::with_options(
                model,
                cfg,
                CacheSource::Kvx {
                    pool: pool.clone(),
                    gather_only: false,
                },
                BatchOptions::default(),
            )
            .unwrap();
            for r in &reqs {
                e.submit(r.clone()).unwrap();
            }
            let stop = |t: u32| tok.is_stop(t);
            while e.step(&stop).unwrap() {
                assert!(pool.stats().used_blocks as usize <= blocks);
                pool.check_invariants().unwrap();
            }
            assert_eq!(e.take_finished().len(), reqs.len());
            eprintln!("Shared, {schedule:?}: max active {}", e.stats().max_active);
            assert_eq!(pool.stats().used_blocks, 0, "blocks leaked");
        }
    }
}
