//! An answer must not depend on who else is being answered: requests that arrive at different times, share the beginning of
//! their prompts, use random sampling or leave early, against the same requests alone. On synthetic models of every architecture.
#![cfg(feature = "kvcachex")]

mod common;

use std::collections::HashMap;

use candle_core::quantized::GgmlDType;
use candle_core::{DType, Device};
use common::{tiny_gguf, TinySpec};
use mininfer::batch::{BatchConfig, BatchEngine, BatchOptions, CacheSource, Request, Schedule};
use mininfer::generate::{Session, SessionConfig, StopReason};
use mininfer::kv_cache::CacheKind;
use mininfer::kvx_adapter::KvxPool;
use mininfer::model::LlamaModel;
use mininfer::sampling::{Sampler, SamplingParams};

const CTX: usize = 96;
const BLOCK: usize = 8;

fn alone(model: &LlamaModel, r: &Request, kv_dtype: DType) -> Vec<u32> {
    let cfg = SessionConfig {
        max_ctx: CTX,
        cache: CacheKind::Contiguous,
        kv_dtype,
        prefill_chunk: 512,
        reuse_prefix: false,
        kvx_pool_contexts: 1,
    };
    let mut s = Session::new(model, cfg).unwrap();
    let mut sampler = Sampler::new(r.sampling);
    s.generate(&r.prompt, r.max_new, &mut sampler, |_| Ok(true), |_| false)
        .unwrap()
        .0
}

/// Twelve requests: a shared beginning of 40 tokens (five blocks) for most, lengths on and off a block boundary, every second
/// one with a temperature, every fifth one outside the shared cache.
fn requests(vocab: u32) -> Vec<Request> {
    let shared: Vec<u32> = (0..40).map(|i| 3 + (i * 7) % (vocab - 3)).collect();
    (0..12)
        .map(|id| {
            let own = (0..[0, 1, 8, 13][id % 4]).map(|i| 3 + (i * 5 + id as u32) % (vocab - 3));
            let mut prompt: Vec<u32> = shared[..if id % 6 == 5 { 9 } else { 40 }].to_vec();
            prompt.extend(own);
            Request {
                id,
                prompt,
                max_new: 5 + 7 * (id % 3),
                sampling: SamplingParams {
                    temperature: if id % 2 == 1 { 1.5 } else { 0.0 },
                    seed: id as u64,
                    ..Default::default()
                },
                namespace: if id % 5 == 4 { 1 + id as u64 } else { 0 },
            }
        })
        .collect()
}

#[test]
fn company_does_not_change_an_answer() {
    for (arch, own_head_dim) in [("llama", 0), ("qwen2", 0), ("qwen3", 32)] {
        let spec = TinySpec {
            arch,
            own_head_dim,
            ..TinySpec::default()
        };
        let model = LlamaModel::load(&tiny_gguf(spec, GgmlDType::Q8_0), &Device::Cpu).unwrap();
        let reqs = requests(spec.vocab);
        for kv_dtype in [DType::F16, DType::F32] {
            let want: Vec<_> = reqs.iter().map(|r| alone(&model, r, kv_dtype)).collect();
            for schedule in [
                Schedule::Serial,
                Schedule::Chunked { budget: 16 },
                Schedule::Mixed { budget: 16 },
            ] {
                // 40 blocks: enough for three or four of these requests, so the others wait and blocks are used again.
                let geom = model.kv_geometry(CTX, kv_dtype);
                let pool = KvxPool::new(geom, &Device::Cpu, BLOCK, 40, true).unwrap();
                let cfg = BatchConfig {
                    max_batch: 4,
                    max_ctx: CTX,
                    prefill_chunk: 512,
                    schedule,
                };
                let source = CacheSource::Kvx {
                    pool: pool.clone(),
                    gather_only: false,
                };
                let opts = BatchOptions {
                    kv_dtype,
                    ..Default::default()
                };
                let mut e = BatchEngine::with_options(&model, cfg, source, opts).unwrap();
                let what = format!("{arch} {kv_dtype:?} {}", schedule.label());
                let mut waiting = reqs.iter().cloned();
                let mut seen: HashMap<usize, Vec<u32>> = HashMap::new();
                let mut step = 0;
                // Two new requests every third step; 2 leaves while it is answered, 7 as soon as it was accepted.
                loop {
                    if step % 3 == 0 {
                        for r in waiting.by_ref().take(2) {
                            let id = r.id;
                            e.submit(r).unwrap();
                            if id == 7 {
                                let r = e.cancel(7).unwrap();
                                assert_eq!((r.stop, r.tokens.len()), (StopReason::Cancelled, 0));
                            }
                        }
                    }
                    let more = e.step(&|_| false).unwrap();
                    pool.check_invariants().unwrap();
                    for (id, out) in e.outputs() {
                        let had = seen.entry(id).or_default();
                        assert!(
                            out.starts_with(had),
                            "{what}: request {id} took back tokens"
                        );
                        *had = out.to_vec();
                    }
                    if seen.get(&2).is_some_and(|o| o.len() == 3) {
                        assert_eq!(e.cancel(2).unwrap().tokens, want[2][..3], "{what}");
                        assert!(e.cancel(2).is_none());
                        seen.insert(2, vec![]);
                    }
                    step += 1;
                    if !more && waiting.len() == 0 {
                        break;
                    }
                }
                let done = e.take_finished();
                assert_eq!(done.len(), reqs.len() - 2, "{what}");
                for r in &done {
                    assert_eq!(r.tokens, want[r.id], "{what}: request {}", r.id);
                    assert!(seen.get(&r.id).is_none_or(|s| r.tokens.starts_with(s)));
                    if reqs[r.id].namespace != 0 {
                        assert_eq!(r.reused_tokens, 0, "{what}: request {}", r.id);
                    }
                }
                assert!(done.iter().any(|r| r.reused_tokens >= 40 - BLOCK), "{what}");
                assert!(e.stats().max_active > 1, "{what}");
                assert_eq!(pool.used_blocks(), 0, "{what}: blocks were not given back");
            }
        }
    }
}

/// A request that leaves in the middle of its prompt must not leave half-computed blocks for the next one to find.
#[test]
fn leaving_while_the_prompt_is_read_does_not_spoil_the_shared_cache() {
    let spec = TinySpec::default();
    let model = LlamaModel::load(&tiny_gguf(spec, GgmlDType::Q8_0), &Device::Cpu).unwrap();
    let mut r = requests(spec.vocab).swap_remove(3);
    let want = alone(&model, &r, DType::F16);
    let geom = model.kv_geometry(CTX, DType::F16);
    let pool = KvxPool::new(geom, &Device::Cpu, BLOCK, 24, true).unwrap();
    let cfg = BatchConfig {
        max_batch: 2,
        max_ctx: CTX,
        prefill_chunk: 512,
        schedule: Schedule::Chunked { budget: 20 },
    };
    let source = CacheSource::Kvx {
        pool: pool.clone(),
        gather_only: false,
    };
    let opts = BatchOptions {
        kv_dtype: DType::F16,
        ..Default::default()
    };
    let mut e = BatchEngine::with_options(&model, cfg, source, opts).unwrap();
    e.submit(r.clone()).unwrap();
    e.step(&|_| false).unwrap();
    assert_eq!((e.prefilling(), e.active()), (1, 0));
    assert_eq!(e.cancel(r.id).unwrap().stop, StopReason::Cancelled);
    assert_eq!(pool.used_blocks(), 0);
    r.id = 99;
    e.submit(r).unwrap();
    let done = e.run(&|_| false).unwrap();
    assert_eq!(done[0].tokens, want);
    // Two whole blocks of the 20 tokens that were computed, not the five that were reserved.
    assert_eq!(done[0].reused_tokens, 16);
}

/// Admission counts every block once: a request that fits is admitted, whatever the pool did before.
#[test]
fn what_fits_the_pool_is_admitted() {
    let spec = TinySpec::default();
    let model = LlamaModel::load(&tiny_gguf(spec, GgmlDType::Q8_0), &Device::Cpu).unwrap();
    let engine = |blocks: usize, max_batch: usize, max_ctx: usize| {
        let pool = KvxPool::new(
            model.kv_geometry(CTX, DType::F32),
            &Device::Cpu,
            BLOCK,
            blocks,
            true,
        )
        .unwrap();
        let cfg = BatchConfig {
            max_batch,
            max_ctx,
            prefill_chunk: 512,
            schedule: Schedule::Serial,
        };
        let source = CacheSource::Kvx {
            pool: pool.clone(),
            gather_only: false,
        };
        (BatchEngine::new(&model, cfg, source).unwrap(), pool)
    };
    let ask = |id: usize, n: u32, max_new: usize| Request {
        id,
        prompt: (0..n)
            .map(|i| 3 + (i * 7 + id as u32 / 10) % (spec.vocab - 3))
            .collect(),
        max_new,
        sampling: SamplingParams::default(),
        namespace: 0,
    };
    // The same prompt of whole blocks twice, in a pool with room for one request: the second finds all of it in the cache.
    let (mut e, pool) = engine(4, 1, 4 * BLOCK);
    for id in 0..2 {
        e.submit(ask(id, BLOCK as u32, 3 * BLOCK)).unwrap();
    }
    let done = e.run(&|_| false).unwrap();
    assert_eq!(done[0].tokens, done[1].tokens);
    assert_eq!((done.len(), pool.used_blocks()), (2, 0));
    // Three requests of up to three blocks each in nine blocks run together, whatever their length is now.
    let (mut e, pool) = engine(9, 3, 3 * BLOCK);
    for id in 0..3 {
        e.submit(ask(10 * id, 3 + id as u32, 99)).unwrap();
        e.step(&|_| false).unwrap();
        pool.check_invariants().unwrap();
    }
    assert_eq!(e.active(), 3);
    let done = e.run(&|_| false).unwrap();
    assert!(done.iter().all(|r| r.stop == StopReason::ContextFull));
    assert_eq!(pool.used_blocks(), 0);
}
